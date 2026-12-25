#[path = "../../src/api.rs"]
mod api;
mod argmax;
mod branches;
mod cache;
mod draft;
mod gguf;
mod gpu;
#[path = "../../src/lookup.rs"]
mod lookup;
mod loops;
#[path = "../../src/prompt.rs"]
mod prompt;
mod residency;
use anyhow::{anyhow, ensure, Result};
use serde_json::{json, Value};
use std::{
    env,
    path::Path,
    rc::Rc,
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;
const WEIGHTS: &str = "weights/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
const DRAFT_PATH: &str = "weights/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
const TOK: &str =
    ".venv/lib/python3.12/site-packages/muse_inference/tokenizers/glimmer_1_5/tokenizer.json";
// How often to tell the client that the engine is still reading a long prompt.
const SIGN_OF_LIFE: Duration = Duration::from_secs(15);
/// Write a conversation to disk after a pause this long. A tool loop seldom
/// pauses that long, so it does not write a snapshot for every tool result.
const SAVE_DELAY: Duration = Duration::from_secs(3);
/// Prepare the next day's system prompt only after a longer break.
const PREPARE_DELAY: Duration = Duration::from_secs(600);
const PREPARE_MAX_AGE: Duration = Duration::from_secs(7 * 24 * 3600);
/// A request can wait for at most one group of this many tokens (1 s).
const PREPARE_GROUP: usize = 128;

struct Engine {
    context: usize,
    model: gpu::Model,
    tokenizer: Rc<Tokenizer>,
    history: Vec<u32>,
    reuse_floor: usize,
    // The last successful prompt boundary and its greedy target prediction.
    first_token: Option<(usize, u32)>,
    width: usize,
    store: Option<Rc<cache::Store>>,
    /// How much of `history` the snapshots on disk hold.
    saved: usize,
    /// A prefix of `history` to write to disk at the next pause.
    unsaved: Option<usize>,
    last_request: Instant,
    /// The last day for which `idle` looked for a system prompt to prepare.
    prepared_day: String,
    preparing: Option<Vec<u32>>,
}
impl Engine {
    fn new() -> Result<Self> {
        let context: usize = env::var("CONTEXT").unwrap_or("8192".into()).parse()?;
        ensure!(
            (128..=1048576).contains(&context),
            "Native context must be 128..1048576"
        );
        let tokenizer = Rc::new(Tokenizer::from_file(TOK).map_err(|e| anyhow!(e))?);
        let width: usize = env::var("DRAFT").unwrap_or("0".into()).parse()?;
        ensure!(width <= 15, "DRAFT must be 0..15");
        let store = if env::var("PERSIST_KV").as_deref() == Ok("1") {
            let dir = env::var("KV_DIR").unwrap_or("cache".into());
            Some(Rc::new(if width == 0 {
                cache::Store::new(Path::new(&dir), Path::new(WEIGHTS))?
            } else {
                cache::Store::with_draft(
                    Path::new(&dir),
                    Path::new(WEIGHTS),
                    Some(Path::new(DRAFT_PATH)),
                )?
            }))
        } else {
            None
        };
        let model = gpu::Model::new(
            Path::new(WEIGHTS),
            context,
            (width != 0).then_some(Path::new(DRAFT_PATH)),
        )?;
        if env::var("KV_METRICS").as_deref() == Ok("1") {
            eprintln!(
                "Initial Metal allocations: {} bytes (PREPACK_Q4={})",
                model.gpu.device.current_allocated_size(),
                u8::from(gpu::prepare_weights())
            );
        }
        Ok(Self {
            context,
            model,
            tokenizer,
            history: vec![],
            reuse_floor: 0,
            first_token: None,
            width,
            store,
            saved: 0,
            unsaved: None,
            last_request: Instant::now(),
            prepared_day: String::new(),
            preparing: None,
        })
    }

    fn save_chat(&mut self) {
        let (Some(store), Some(cut)) = (&self.store, self.unsaved.take()) else {
            return;
        };
        // Local layers still hold the window of any prefix past the floor.
        if cut < self.reuse_floor || cut > self.history.len() {
            return;
        }
        match store.save(&self.model, &self.history[..cut], cache::Kind::Chat) {
            Ok(()) => self.saved = cut,
            Err(err) => eprintln!("Cache write failed: {err:#}"),
        }
    }

    /// How long the server may wait for a request before it calls `idle`.
    fn idle_delay(&self) -> Duration {
        if self.unsaved.is_some() {
            SAVE_DELAY
        } else if self.preparing.is_some() {
            Duration::ZERO
        } else {
            Duration::from_secs(60)
        }
    }

    fn idle(&mut self) -> Result<()> {
        if self.unsaved.is_some() {
            self.save_chat();
            return Ok(());
        }
        if self.preparing.is_none() && self.last_request.elapsed() >= PREPARE_DELAY {
            let today = prompt::today();
            if today != self.prepared_day {
                self.prepared_day.clone_from(&today);
                self.preparing = self.outdated_system_prompt(&today)?;
            }
        }
        if let Some(ids) = self.preparing.take() {
            if !self.prepare(&ids)? {
                self.preparing = Some(ids);
            }
        }
        Ok(())
    }

    /// A system prompt contains the date, so each new day invalidates it.
    fn outdated_system_prompt(&self, today: &str) -> Result<Option<Vec<u32>>> {
        let Some(store) = &self.store else {
            return Ok(None);
        };
        let Some(ids) = store.last_shared(PREPARE_MAX_AGE)? else {
            return Ok(None);
        };
        let text = self.tokenizer.decode(&ids, false).map_err(|e| anyhow!(e))?;
        let encode = |text: &str| -> Result<Vec<u32>> {
            let tokens = self.tokenizer.encode(text, false).map_err(|e| anyhow!(e))?;
            Ok(tokens.get_ids().to_vec())
        };
        match prompt::redate(&text, today) {
            Some(moved) if encode(&text)? == ids => Ok(Some(encode(&moved)?)),
            _ => Ok(None),
        }
    }

    /// Evaluates the next group of a system prompt. Returns true at its end.
    fn prepare(&mut self, ids: &[u32]) -> Result<bool> {
        self.first_token = None;
        let (at, _) = reusable_prefix(ids, &self.history, self.reuse_floor, None);
        self.rewind(at);
        self.model.reserve(ids.len(), at)?;
        let end = ids.len().min(at + PREPARE_GROUP);
        self.model.eval(&ids[at..end], at, 0)?;
        self.history.extend_from_slice(&ids[at..end]);
        self.reuse_floor = self.reuse_floor.max(end.saturating_sub(2048));
        if end < ids.len() {
            return Ok(false);
        }
        if let Some(store) = &self.store {
            if cache::can_share(end, self.reuse_floor) {
                store.save(&self.model, ids, cache::Kind::Shared)?;
                self.saved = end;
            }
        }
        eprintln!("Prepared the system prompt for {}", self.prepared_day);
        Ok(true)
    }

    fn rewind(&mut self, length: usize) {
        if length == 0 {
            self.reuse_floor = 0;
        }
        if length < self.saved {
            self.saved = 0;
        }
        self.history.truncate(length);
    }
    fn pack(&mut self, text: &str) -> Result<()> {
        ensure!(!text.is_empty(), "Empty document");
        let store = self
            .store
            .as_ref()
            .ok_or_else(|| anyhow!("Set PERSIST_KV=1"))?;
        let probe = |q: &str| -> Result<Vec<u32>> {
            let messages = json!([{"role":"user","content":format!("{text}\n\n{q}")}]);
            Ok(self
                .tokenizer
                .encode(prompt::render(&messages)?, false)
                .map_err(|e| anyhow!(e))?
                .get_ids()
                .to_vec())
        };
        let ids = probe("A")?;
        let n = matching(&ids, &probe("B")?);
        ensure!(
            n > 0 && n < ids.len() && ids.len() < self.context,
            "Document does not fit"
        );
        self.model.reserve(n, 0)?;
        let restored = store.restore(&mut self.model, &ids[..=n], 0)?;
        let disk = if cache::can_share(n, restored.floor) {
            restored.tokens
        } else {
            0
        };
        let mut pos = disk;
        for part in ids[disk..n].chunks(gpu::PREFILL) {
            self.model.eval(part, pos, 0)?;
            pos += part.len();
        }
        store.save(&self.model, &ids[..n], cache::Kind::Shared)?;
        println!("Stored {n} tokens ({disk} restored)");
        Ok(())
    }
    fn generate_with_tools(
        &mut self,
        messages: &Value,
        tools: &Value,
        limit: usize,
        mut emit: impl FnMut(prompt::Delta) -> Result<()>,
    ) -> Result<(Value, Vec<Value>)> {
        let start = Instant::now();
        self.last_request = Instant::now();
        self.preparing = None;
        self.model.keep_resident();
        let text = prompt::render_tools(messages, tools)?;
        let enc = self
            .tokenizer
            .encode(text.as_str(), false)
            .map_err(|e| anyhow!(e))?;
        let ids = enc.get_ids();
        let n = ids.len();
        ensure!(
            n > 0 && n < self.context && limit > 0,
            "Invalid or too long prompt"
        );
        // Drop the prediction before changing any KV rows. A failed request
        // must not associate it with another prompt of the same length.
        let (cached, prediction) = reusable_prefix(
            ids,
            &self.history,
            self.reuse_floor,
            self.first_token.take(),
        );
        if self.unsaved.is_some_and(|cut| cached < cut) {
            self.save_chat();
        }
        self.rewind(cached);
        self.model.reserve(n, cached)?;
        let load = Instant::now();
        let disk = match &self.store {
            Some(store) if cached < n => store.restore(&mut self.model, ids, cached)?,
            _ => cache::Restored::default(),
        };
        let floor = disk.floor;
        let disk = disk.tokens;
        if disk > cached {
            self.history.extend_from_slice(&ids[cached..disk]);
            self.reuse_floor = floor;
            self.saved = disk;
        }
        let read_ms = load.elapsed().as_secs_f64() * 1000.;
        let cached = self.history.len();
        let mut next = prediction;
        let begin = Instant::now();
        let store = self.store.clone();
        let mut checkpoint = cache::Checkpoint::default();
        if let Some(store) = &store {
            let system = text
                .split_once("<|start|>user")
                .filter(|_| tools.as_array().is_some_and(|v| !v.is_empty()))
                .map(|(system, _)| system);
            let marked = prompt::marked_prefix(&text, messages, tools)?;
            let mut held = cached;
            for prefix in [system, marked].into_iter().flatten() {
                let prefix = self
                    .tokenizer
                    .encode(prefix, false)
                    .map_err(|e| anyhow!(e))?;
                // The last tokens can merge with the text that follows them.
                let cut = matching(prefix.get_ids(), ids);
                if cut + 4 >= prefix.len()
                    && cut >= (held + 128).max(256)
                    && cut < n
                    && cache::can_share(cut, self.reuse_floor)
                {
                    checkpoint.add(store, &ids[..cut], cache::Kind::Shared);
                    held = cut;
                    self.saved = cut;
                }
            }
        }
        let mut sign = Instant::now();
        for chunk in ids[self.history.len()..].chunks(gpu::PREFILL) {
            let pos = self.history.len();
            self.reuse_floor = self
                .reuse_floor
                .max((pos + chunk.len()).saturating_sub(2048));
            let out = self
                .model
                .eval(chunk, pos, usize::from(pos + chunk.len() == n))?;
            self.history.extend_from_slice(chunk);
            // Earlier checkpoints must be safe before the next prompt group.
            // The final group can overlap its write with the first draft.
            let end = self.history.len();
            if end < n {
                checkpoint.flush(&self.model, end, end);
                if sign.elapsed() >= SIGN_OF_LIFE {
                    emit(prompt::Delta::Working)?;
                    sign = Instant::now();
                }
            }
            if let Some(&t) = out.first() {
                next = Some(t)
            }
        }
        self.reuse_floor = self.reuse_floor.max(n.saturating_sub(2048));
        // Leave out the last tokens, which the next request may not repeat.
        let cut = n.saturating_sub(33);
        self.unsaved = (cut >= (self.saved + 128).max(256)).then_some(cut);
        let first_id = next.ok_or_else(|| anyhow!("No target prediction after prefill"))?;
        let mut next = first_id;
        let first = Instant::now();
        let mut output = prompt::Output::default();
        let tokenizer = self.tokenizer.clone();
        let mut stream = tokenizer.decode_stream(false);
        let budget = limit.min(self.context - n);
        let trace_ids = env::var_os("TRACE_IDS").is_some();
        let mut count = 0;
        let mut queued = std::collections::VecDeque::new();
        let (mut accepted, mut proposed) = (0, 0);
        let reuse = env::var("LOOKUP").as_deref() == Ok("1");
        let mut index = lookup::Lookup::default();
        let mut adaptive = lookup::Width::default();
        let adapt = env::var("ADAPT").as_deref() == Ok("1");
        let mut seen = Vec::new();
        let mut hits_lookup = 0;
        let mut lookup_calls = 0;
        // Start with one tile. Verify longer copies only after a full match.
        let mut lookup_width = 7;
        // One anchor plus seven proposals occupy a single verification tile.
        let tree = self.width == 7 && env::var("DRAFT_TREE").as_deref() != Ok("0");
        let chained = env::var("GPU_DRAFT").as_deref() != Ok("0");
        let (mut alternatives, mut rescued) = (0, 0);
        let mut loops = loops::Loops::default();
        while count < budget {
            count += 1;
            loops.push(next);
            if trace_ids {
                eprint!("{next} ");
            }
            if let Some(piece) = stream.step(next).map_err(|e| anyhow!(e))? {
                if let Some(delta) = output.push(piece.as_bytes()) {
                    emit(delta)?
                }
                if matches!(piece.as_str(), "<|eot|>" | "<|end_of_text|>") {
                    break;
                }
            }
            if count >= budget {
                break;
            }
            if let Some(token) = queued.pop_front() {
                next = token;
                continue;
            }
            let pos = self.history.len();
            let width = self.width.min(budget - count - 1);
            let mut batch = vec![next];
            if reuse && budget > count + 1 && !loops.leaving() {
                seen.extend(self.history[seen.len()..].iter().map(|&t| t as i32));
                let mut candidates = [0; 31];
                let cap = lookup_width.min(budget - count - 1);
                let len = index.propose(&seen, next as i32, &mut candidates[..cap]);
                batch.extend(candidates[..len].iter().map(|&t| t as u32));
            }
            let from_lookup = batch.len() > 1;
            let width = if from_lookup || self.model.draft.is_none() || loops.leaving() {
                0
            } else if adapt {
                adaptive.limit(width)
            } else {
                width
            };
            let end = pos + batch.len() + width;
            if self.unsaved.is_some_and(|cut| cut + 2048 < end) {
                self.save_chat(); // Before a long reply overwrites its window.
            }
            self.reuse_floor = self.reuse_floor.max(end.saturating_sub(2048));
            self.model.reserve(end, pos)?;
            let (plan, mut verified) = if width > 0 && chained {
                self.model
                    .verify_draft(&mut batch, pos, width, tree, &mut checkpoint)?
            } else {
                checkpoint.flush(&self.model, pos, pos);
                let mut plan = branches::Plan::default();
                if width > 0 {
                    let draft = self.model.draft.as_ref().unwrap();
                    let (candidates, layout) =
                        draft.propose(&self.model, pos, next, width, tree)?;
                    batch.extend(candidates);
                    plan = layout;
                }
                (
                    plan,
                    self.model.forward(&batch, pos, batch.len(), None, plan)?,
                )
            };
            proposed += batch.len() - 1;
            alternatives += plan.alternates();
            let (hits, extra) = plan.resolve(&mut batch, &mut verified, |from, to| {
                self.model.commit_row(pos + from, pos + to)
            })?;
            rescued += extra;
            // Only the exact prefix commits. Subsequent writes replace rejected rows.
            self.history.extend_from_slice(&batch[..=hits]);
            accepted += hits;
            if from_lookup {
                lookup_calls += 1;
                hits_lookup += hits;
                lookup_width = if hits == batch.len() - 1 {
                    (lookup_width * 2 + 1).min(31)
                } else {
                    7
                };
            } else if adapt {
                adaptive.record(hits, batch.len() - 1);
            }
            if loops.leaving() {
                verified[0] = loops.choose(verified[0], self.model.logits());
            }
            queued.extend(&verified[..=hits]);
            next = queued.pop_front().unwrap();
        }
        self.model.keep_resident();
        self.last_request = Instant::now();
        // A one-token response may never submit a decode command.
        checkpoint.flush(&self.model, n, n);
        self.history.truncate(n + count - 1);
        let dt = first.elapsed().as_secs_f64().max(1e-9);
        let calls = output.calls(tools)?;
        self.first_token = Some((n, first_id));
        Ok((
            json!({"prompt_tokens":n,"completion_tokens":count,"total_tokens":n+count,
        "prompt_tokens_details":{"cached_tokens":cached},"timings":{
        "disk_tokens":disk,"disk_load_ms":read_ms,"disk_save_ms":checkpoint.elapsed_ms,
        "alternate_proposals":alternatives,"alternate_accepted":rescued,"accepted":accepted,"drafted":proposed,"lookups":lookup_calls,"lookup_accepted":hits_lookup,
        "ttft_ms":first.duration_since(start).as_secs_f64()*1000.,
        "prefill_tok_s":(n-cached) as f64/first.duration_since(begin).as_secs_f64().max(1e-9),
        "decode_tok_s":(count-1) as f64/dt}}),
            calls,
        ))
    }
}
// Only the same prompt may reuse its first prediction. An arbitrary
// matching history token could instead be part of a longer user prompt.
fn reusable_prefix(
    ids: &[u32],
    history: &[u32],
    floor: usize,
    saved: Option<(usize, u32)>,
) -> (usize, Option<u32>) {
    let common = matching(ids, history);
    if common == ids.len() && common >= floor {
        if let Some((boundary, token)) = saved {
            if boundary == common {
                return (common, Some(token));
            }
        }
    }
    let cached = common.min(ids.len().saturating_sub(1));
    (if cached < floor { 0 } else { cached }, None)
}

#[test]
fn first_prediction_requires_a_live_exact_prompt() {
    let ids = &[1, 2, 3];
    let old = &[1, 2, 3, 4, 5];
    let saved = Some((3, 77));
    assert_eq!(reusable_prefix(ids, old, 3, saved), (3, Some(77)));
    assert_eq!(reusable_prefix(ids, ids, 0, saved), (3, Some(77)));
    assert_eq!(reusable_prefix(ids, old, 4, saved), (0, None));
    assert_eq!(reusable_prefix(ids, old, 0, None), (2, None));
    assert_eq!(reusable_prefix(&[1, 2, 4], old, 0, saved), (2, None));
    assert_eq!(reusable_prefix(&[1, 2], old, 0, saved), (1, None));
    assert_eq!(reusable_prefix(&[1, 2, 3, 4], old, 0, saved), (3, None));
}

fn matching(proposals: &[u32], target: &[u32]) -> usize {
    proposals
        .iter()
        .zip(target)
        .take_while(|(a, b)| a == b)
        .count()
}
#[test]
fn reject_suffix() {
    assert_eq!(matching(&[3, 7, 8], &[3, 9, 8, 10]), 1);
    assert_eq!(matching(&[8, 9], &[8, 9, 10]), 2);
    assert_eq!(matching(&[7], &[3, 4]), 0);
}
fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let cmd = args.next().unwrap_or_default();
    let mut text = String::new();
    if matches!(cmd.as_str(), "pack" | "ask-file") {
        text = std::fs::read_to_string(args.next().ok_or_else(|| anyhow!("Supply a text file"))?)?;
        if cmd == "pack" {
            return Engine::new()?.pack(&text);
        }
        text.push_str("\n\n");
    }
    text.push_str(&args.collect::<Vec<_>>().join(" "));
    let messages = json!([{"role":"user","content":text}]);
    match cmd.as_str() {
        "serve" => api::serve(Engine::new()?),
        "ask" | "ask-file" => {
            let mut engine = Engine::new()?;
            let limit = env::var("LIMIT").unwrap_or("512".into()).parse()?;
            let (usage, _) =
                engine.generate_with_tools(&messages, &Value::Null, limit, |delta| {
                    if let prompt::Delta::Text(s) = delta {
                        print!("{s}");
                    }
                    Ok(())
                })?;
            println!();
            eprintln!("{usage}");
            Ok(())
        }
        "tokens" => {
            let tok = Tokenizer::from_file(TOK).map_err(|e| anyhow!(e))?;
            println!(
                "{:?}",
                tok.encode(prompt::render(&messages)?, false)
                    .map_err(|e| anyhow!(e))?
                    .get_ids()
            );
            Ok(())
        }
        "trace" => {
            let model = Engine::new()?.model;
            let trace = model.gpu.alloc(3 * gpu::D * 4);
            let ids = std::fs::read_to_string("target/reference-ids")?
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<u32>, _>>()?;
            let token = model.forward(&ids, 0, 1, Some(&trace), branches::Plan::default())?[0];
            let bytes = unsafe {
                std::slice::from_raw_parts(trace.contents().cast::<u8>(), 3 * gpu::D * 4)
            };
            std::fs::write("target/native-layers", bytes)?;
            println!("{token}");
            Ok(())
        }
        "check" => {
            let gpu = gpu::Gpu::new()?;
            println!("{}", gpu.device.name());
            Ok(())
        }
        _ => anyhow::bail!(
            "Use serve, check, tokens TEXT, ask TEXT, pack FILE or ask-file FILE QUESTION"
        ),
    }
}

#[cfg(test)]
mod sync_test;
