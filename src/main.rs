mod api;
mod cache;
mod cartridge;
mod lookup;
mod prompt;
use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Value};
use std::{
    env,
    ffi::{c_void, CString},
    ptr::NonNull,
    time::Instant,
};
type Handle = *mut c_void;
extern "C" {
    fn gr_open(
        path: *const i8,
        context: u32,
        batch: u32,
        q4: i32,
        draft: i32,
        outputs: i32,
    ) -> Handle;
    fn gr_close(b: Handle);
    fn gr_tokens(b: Handle, s: *const u8, len: i32, ids: *mut i32, cap: i32) -> i32;
    fn gr_piece(b: Handle, id: i32, s: *mut u8, cap: i32) -> i32;
    fn gr_eval(b: Handle, ids: *const i32, n: i32, pos: i32, all: i32) -> i32;
    fn gr_draft(
        b: Handle,
        ids: *const i32,
        n: i32,
        last: i32,
        out: *mut i32,
        max: i32,
        first: i32,
    ) -> i32;
    fn gr_accept(b: Handle, n: i32);
    fn gr_next(b: Handle, index: i32) -> i32;
    fn gr_stop(b: Handle, id: i32) -> i32;
    fn gr_clear(b: Handle);
    fn gr_rewind(b: Handle, pos: i32) -> i32;
    fn gr_trim(b: Handle, pos: i32) -> i32;
}
pub struct Engine {
    backend: NonNull<c_void>,
    pub context: usize,
    batch: usize,
    history: Vec<i32>,
    draft: usize,
    lookup_limit: usize,
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { gr_close(self.backend.as_ptr()) }
    }
}
fn shared(a: &[i32], b: &[i32]) -> usize {
    // At least one token must run to refresh the final logits.
    a.iter()
        .zip(b)
        .take_while(|(x, y)| x == y)
        .count()
        .min(b.len().saturating_sub(1))
}
impl Engine {
    fn new(vocab_only: bool) -> Result<Self> {
        let path = CString::new(
            env::var("MODEL")
                .unwrap_or_else(|_| "weights/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into()),
        )?;
        let mut context: usize = env::var("CONTEXT").unwrap_or("8192".into()).parse()?;
        let batch: usize = env::var("BATCH").unwrap_or("512".into()).parse()?;
        ensure!(
            (128..=1048576).contains(&context) && (32..=4096).contains(&batch),
            "Invalid context or batch"
        );
        if vocab_only {
            context = 0;
        }
        let draft: usize = env::var("DRAFT").unwrap_or("0".into()).parse()?;
        ensure!(draft <= 15, "DRAFT must be 0..15");
        let q4 = env::var("KV").unwrap_or("f16".into());
        ensure!(matches!(q4.as_str(), "q4_1" | "f16"), "Use f16 or q4_1");
        let lookup_limit = if env::var("LOOKUP").as_deref() == Ok("1") && draft > 0 {
            env::var("LOOKUP_LIMIT")
                .unwrap_or("7".into())
                .parse::<usize>()?
        } else {
            0
        };
        ensure!(lookup_limit <= 31, "LOOKUP_LIMIT must be 0..31");
        let backend = NonNull::new(unsafe {
            gr_open(
                path.as_ptr(),
                context as u32,
                batch as u32,
                (q4 == "q4_1") as i32,
                draft as i32,
                (1 + draft.max(lookup_limit)) as i32,
            )
        })
        .ok_or_else(|| anyhow!("Model initialization failed"))?;
        let mut engine = Self {
            backend,
            context,
            batch,
            history: vec![],
            draft,
            lookup_limit,
        };
        if !vocab_only {
            engine.restore()?;
        }
        Ok(engine)
    }
    fn tokens(&self, text: &str) -> Result<Vec<i32>> {
        let mut ids = vec![0; text.len() + 16];
        let n = unsafe {
            gr_tokens(
                self.backend.as_ptr(),
                text.as_ptr(),
                text.len().try_into()?,
                ids.as_mut_ptr(),
                ids.len().try_into()?,
            )
        };
        ensure!(n > 0, "Tokenization failed ({n})");
        ids.truncate(n as usize);
        Ok(ids)
    }
    fn eval(&mut self, ids: &[i32], all: bool) -> Result<()> {
        let rc = unsafe {
            gr_eval(
                self.backend.as_ptr(),
                ids.as_ptr(),
                ids.len().try_into()?,
                self.history.len() as i32,
                all as i32,
            )
        };
        if rc != 0 {
            self.reset();
            bail!("Metal evaluation failed ({rc})");
        }
        self.history.extend_from_slice(ids);
        Ok(())
    }
    fn reset(&mut self) {
        unsafe { gr_clear(self.backend.as_ptr()) };
        self.history.clear();
    }
    /// This engine has no work between requests.
    pub fn idle_delay(&self) -> std::time::Duration {
        std::time::Duration::from_secs(3600)
    }
    pub fn idle(&mut self) -> Result<()> {
        Ok(())
    }
    pub fn generate(
        &mut self,
        messages: &Value,
        limit: usize,
        emit: impl FnMut(prompt::Delta) -> Result<()>,
    ) -> Result<Value> {
        Ok(self
            .generate_with_tools(messages, &Value::Null, limit, emit)?
            .0)
    }
    pub fn generate_with_tools(
        &mut self,
        messages: &Value,
        tools: &Value,
        limit: usize,
        mut emit: impl FnMut(prompt::Delta) -> Result<()>,
    ) -> Result<(Value, Vec<Value>)> {
        let start = Instant::now();
        let rendered = prompt::render_tools(messages, tools)?;
        let ids = self.tokens(&rendered)?;
        let n = ids.len();
        ensure!(
            n < self.context && limit > 0,
            "No room for reply in context of {} tokens",
            self.context
        );
        let handle = self.backend.as_ptr();
        let mut cached = shared(&self.history, &ids);
        // The local attention window may no longer hold an earlier prefix.
        if cached == 0
            || (cached < self.history.len() && unsafe { gr_rewind(handle, cached as i32) } == 0)
        {
            self.reset();
            cached = 0;
        }
        self.history.truncate(cached);
        let store = cartridge::Store::open(self)?;
        let read = Instant::now();
        let disk = if let Some(store) = &store {
            store.restore(self, &ids)?
        } else {
            0
        };
        let read_ms = read.elapsed().as_secs_f64() * 1000.;
        cached = self.history.len();
        let begin = Instant::now();
        let mut save_ms = 0.;
        // Leave a tail for the next question and regenerate the final logits.
        if let Some(store) = &store {
            let mut cut = n.saturating_sub(33);
            // A new Pi session can reuse the tool schemas even if the first question changes.
            if cached == 0 && tools.as_array().is_some_and(|t| !t.is_empty()) {
                if let Some((system, _)) = rendered.split_once("<|start|>user") {
                    let prefix = self.tokens(system)?;
                    if prefix.len() >= 256 && ids.starts_with(&prefix) {
                        cut = prefix.len();
                    }
                }
            }
            if cut >= 256 && cut >= cached + 128 {
                for part in ids[cached..cut].chunks(self.batch) {
                    self.eval(part, false)?;
                }
                let write = Instant::now();
                if let Err(e) = store.save(self) {
                    eprintln!("KV save failed: {e}");
                }
                save_ms = write.elapsed().as_secs_f64() * 1000.;
            }
        }
        // A snapshot excludes the final token so a reload can regenerate its logits.
        let snapshot = self.snapshot_path()?.filter(|p| !p.exists() && n > 1);
        let end = if snapshot.is_some() { n - 1 } else { n };
        for part in ids[self.history.len()..end].chunks(self.batch) {
            self.eval(part, false)?;
        }
        if let Some(path) = snapshot {
            self.save(path)?;
            self.eval(&ids[end..], false)?;
        }
        let mut output = prompt::Output::default();
        let mut count = 0usize;
        let mut token = unsafe { gr_next(handle, -1) };
        let first = Instant::now();
        let budget = limit.min(self.context - n);
        let mut ready = std::collections::VecDeque::new();
        let (mut proposed, mut accepted, mut rounds) = (0usize, 0usize, 0usize);
        let mut lookup = lookup::Lookup::default();
        let mut width = lookup::Width::default();
        let reuse = self.lookup_limit > 0;
        let adapt = env::var("ADAPT").as_deref() == Ok("1");
        let (mut hits, mut reused, mut short) = (0usize, 0usize, 0usize);
        loop {
            count += 1;
            let mut buf = [0u8; 1024];
            let len = unsafe { gr_piece(handle, token, buf.as_mut_ptr(), buf.len() as i32) };
            ensure!(len >= 0, "Token piece too large");
            let piece = &buf[..len as usize];
            if piece == b"<|eot|>"
                || (piece != b"<|eom|>" && unsafe { gr_stop(handle, token) } != 0)
            {
                output.push(b"<|eot|>");
                break;
            }
            if let Some(delta) = output.push(piece) {
                emit(delta)?;
            }
            if count >= budget {
                break;
            }
            if let Some(next) = ready.pop_front() {
                token = next;
                continue;
            }
            let max = self.draft.min(budget - count - 1);
            if max == 0 {
                self.eval(&[token], false)?;
                token = unsafe { gr_next(handle, -1) };
                continue;
            }
            // Verify the proposed block in one target pass. A mismatch ends the block.
            let mut block = [0i32; 32];
            block[0] = token;
            let from_history = if reuse {
                let cap = self.lookup_limit.min(budget - count - 1);
                lookup.propose(&self.history, token, &mut block[1..=cap])
            } else {
                0
            };
            let k = if from_history > 0 {
                hits += 1;
                from_history as i32
            } else {
                let cap = if adapt { width.limit(max) } else { max };
                short += usize::from(cap < max);
                unsafe {
                    gr_draft(
                        handle,
                        self.history.as_ptr(),
                        self.history.len() as i32,
                        token,
                        block[1..].as_mut_ptr(),
                        cap as i32,
                        (rounds == 0) as i32,
                    )
                }
            };
            if k < 0 {
                self.reset();
                bail!("Draft failed");
            }
            let k = k as usize;
            proposed += k;
            rounds += usize::from(from_history == 0);
            let base = self.history.len();
            self.eval(&block[..=k], true)?;
            for i in 0..=k {
                let id = unsafe { gr_next(handle, i as i32) };
                ready.push_back(id);
                if i == k || id != block[i + 1] {
                    break;
                }
            }
            let keep = ready.len();
            accepted += keep - 1;
            if from_history > 0 {
                reused += keep - 1;
            } else {
                width.record(keep - 1, k);
                unsafe { gr_accept(handle, (keep - 1) as i32) };
            }
            if keep < k + 1 {
                if unsafe { gr_trim(handle, (base + keep) as i32) } == 0 {
                    self.reset();
                    bail!("Cannot roll back draft");
                }
                self.history.truncate(base + keep);
            }
            token = ready.pop_front().unwrap();
        }
        let decode = first.elapsed().as_secs_f64().max(1e-9);
        let calls = output.calls(tools)?;
        if env::var_os("KV_METRICS").is_some() {
            eprintln!("prompt_tokens={n} cached_tokens={cached} disk_tokens={disk} tool_calls={} ttft_ms={:.1}", calls.len(), first.duration_since(start).as_secs_f64()*1000.);
        }
        Ok((
            json!({"prompt_tokens":n,"completion_tokens":count,"total_tokens":n+count,
          "prompt_tokens_details":{"cached_tokens":cached},
          "timings":{"disk_tokens":disk,"disk_load_ms":read_ms,"disk_save_ms":save_ms,"lookups":hits,"lookup_accepted":reused,"short_blocks":short,"drafted":proposed,"accepted":accepted,"ttft_ms":first.duration_since(start).as_secs_f64()*1000.,
          "prefill_tok_s":(n-cached) as f64/first.duration_since(begin).as_secs_f64(),
          "decode_tok_s":(count-1) as f64/decode}}),
            calls,
        ))
    }
}
fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let mut content = String::new();
    if cmd == "pack" || cmd == "ask-file" {
        let file = args.next().ok_or_else(|| anyhow!("Supply a text file"))?;
        content = std::fs::read_to_string(file)?;
        if cmd == "pack" {
            return Engine::new(false)?.pack(&content);
        }
        content.push_str("\n\n");
    }
    content.push_str(&args.collect::<Vec<_>>().join(" "));
    let messages = json!([{"role":"user","content":content}]);
    match cmd.as_str() {
        "serve" => api::serve(Engine::new(false)?),
        "render" => {
            print!("{}", prompt::render(&messages)?);
            Ok(())
        }
        "tokens" => {
            println!(
                "{:?}",
                Engine::new(true)?.tokens(&prompt::render(&messages)?)?
            );
            Ok(())
        }
        "ask" | "ask-file" => {
            let usage = Engine::new(false)?.generate(&messages, 1024, |delta| {
                if let prompt::Delta::Text(s) = delta {
                    print!("{s}");
                }
                Ok(())
            })?;
            println!();
            eprintln!("{usage}");
            Ok(())
        }
        _ => bail!(
            "Use serve, pack FILE, ask-file FILE QUESTION, ask TEXT, render TEXT or tokens TEXT"
        ),
    }
}
#[test]
fn reuse() {
    assert_eq!(shared(&[1, 2, 3], &[1, 2, 3]), 2);
    assert_eq!(shared(&[1, 2], &[1, 2, 3]), 2);
    assert_eq!(shared(&[1, 3], &[1, 2, 3]), 1);
}
