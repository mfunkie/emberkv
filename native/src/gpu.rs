use crate::{
    branches::{Plan, ROWS, WORDS},
    gguf::Gguf,
};
use anyhow::{anyhow, ensure, Context, Result};
use metal::*;
use objc::{msg_send, sel, sel_impl};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    os::unix::fs::FileExt,
    path::Path,
};
pub const D: usize = 6656;
pub const FF: usize = 19968;
pub const VOC: usize = 202048;
pub const LAYERS: usize = 52;
pub const BATCH: usize = 128;
// Bound outstanding commands and keep every checkpoint's sliding window.
const QUEUE_DEPTH: usize = 4;
pub const PREFILL: usize = BATCH * QUEUE_DEPTH;
// Token tiles times key shares in one attention dispatch.
const MAX_SHARES: usize = 128;
const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;
#[cfg(test)]
thread_local! {
    /// Selects the control path in paired timing tests. Zero is the release path.
    pub static VARIANT: Cell<u32> = const { Cell::new(0) };
    /// Encode and GPU milliseconds of the last chained pass.
    pub static PASS_TIMES: Cell<[f64; 2]> = const { Cell::new([0.; 2]) };
}
pub fn prepare_weights() -> bool {
    std::env::var("PREPACK_Q4").as_deref() == Ok("1")
}

fn packed_rows(n: usize) -> usize {
    n.next_multiple_of(8)
}

pub struct Gpu {
    prepared: bool,
    // Set while encoding dispatches that cannot observe one another.
    independent: Cell<bool>,
    upload_in_flight: RefCell<Option<CommandBuffer>>,
    weights: RefCell<Vec<Buffer>>,
    pub device: Device,
    pub queue: CommandQueue,
    packed: Buffer,
    shares: Buffer,
    pipes: HashMap<String, ComputePipelineState>,
}
impl Gpu {
    pub fn new() -> Result<Self> {
        let device = Device::system_default().context("Requires a Metal GPU")?;
        let queue = device.new_command_queue();
        let src = [
            include_str!("quant.metal"),
            include_str!("project.metal"),
            include_str!("mv.metal"),
            include_str!("ops.metal"),
            include_str!("argmax.metal"),
            include_str!("attention.metal"),
            include_str!("draft.metal"),
            include_str!("selector.metal"),
        ]
        .join("\n");
        let lib = device
            .new_library_with_source(&src, &CompileOptions::new())
            .map_err(|e| anyhow!(e))?;
        let mut pipes = HashMap::new();
        for name in lib.function_names() {
            let f = lib.get_function(&name, None).map_err(|e| anyhow!(e))?;
            let p = device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!(e))?;
            pipes.insert(name, p);
        }
        // The draft feature projection has the widest input. Commands in a
        // serial encoder may reuse this workspace after each projection.
        let packed = device.new_buffer((BATCH * 5 * D * 2) as u64, SHARED);
        Ok(Self {
            prepared: prepare_weights(),
            independent: Cell::new(false),
            upload_in_flight: RefCell::new(None),
            weights: RefCell::new(Vec::new()),
            packed,
            shares: device.new_buffer((MAX_SHARES * 32 * 32 * 136) as u64, SHARED),
            device,
            queue,
            pipes,
        })
    }
    pub fn alloc(&self, bytes: usize) -> Buffer {
        self.device.new_buffer(bytes as u64, SHARED)
    }
    pub fn upload(&self, g: &Gguf, name: &str, dims: &[usize], kind: u32) -> Result<Buffer> {
        let t = g
            .tensors
            .get(name)
            .with_context(|| format!("Missing {name}"))?;
        ensure!(
            t.kind == kind && t.dims == dims,
            "Unexpected layout {name}: {:?} {}",
            t.dims,
            t.kind
        );
        // Metal shared storage is CPU-accessible. Read directly into the
        // new buffer before any command can use it. Only the GGUF directory
        // needs a mapping; the OS can reclaim file pages during upload.
        let original = self.alloc(t.bytes);
        ensure!(
            original.length() == t.bytes as u64 && !original.contents().is_null(),
            "Could not allocate Metal storage for {name}"
        );
        let dst =
            unsafe { std::slice::from_raw_parts_mut(original.contents().cast::<u8>(), t.bytes) };
        g.file
            .read_exact_at(dst, t.offset as u64)
            .with_context(|| format!("Read tensor {name}"))?;
        // The embedding lookup reads original GGUF rows directly.
        let weight = if self.prepared && kind == 12 && name != "token_embd.weight" {
            ensure!(dims.len() == 2, "Expected Q4_K matrix: {name}");
            self.prepare(&original, dims[0], dims[1])?
        } else {
            original
        };
        self.weights.borrow_mut().push(weight.clone());
        Ok(weight)
    }
    fn prepare(&self, original: &Buffer, k: usize, m: usize) -> Result<Buffer> {
        ensure!(
            k.is_multiple_of(256) && m.is_multiple_of(8),
            "Invalid Q4_K tile dimensions"
        );
        let blocks = k / 256 * m;
        ensure!(
            original.length() == (blocks * 144) as u64,
            "Bad Q4_K byte count"
        );
        // Metal retains both buffers. Read the next tensor while this one
        // converts. Limit the queue to one outstanding conversion so we
        // never keep a second copy of the model resident.
        self.finish_uploads()?;
        objc::rc::autoreleasepool(|| {
            let converted = self.alloc(original.length() as usize);
            let command = self.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            self.run(
                encoder,
                "q4k_prepare",
                &[original, &converted],
                [k, m, 0, 0],
                (blocks.div_ceil(256), 1, 256),
            );
            encoder.end_encoding();
            command.commit();
            self.upload_in_flight.replace(Some(command.to_owned()));
            Ok(converted)
        })
    }
    fn finish_uploads(&self) -> Result<()> {
        if let Some(command) = self.upload_in_flight.take() {
            Self::wait(&command)?;
        }
        Ok(())
    }

    /// Encoder for model passes. `run` orders every dispatch after the last
    /// one unless the caller marks a group as independent.
    pub fn pass<'a>(&self, c: &'a CommandBufferRef) -> &'a ComputeCommandEncoderRef {
        #[cfg(test)]
        if VARIANT.get() == 1 {
            return c.new_compute_command_encoder();
        }
        c.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent)
    }

    pub fn run<const N: usize>(
        &self,
        e: &ComputeCommandEncoderRef,
        name: &str,
        b: &[&Buffer; N],
        p: [usize; 4],
        grid: (usize, usize, usize),
    ) {
        self.run_at(e, name, b, [0; N], p, grid);
    }

    fn run_at<const N: usize, const P: usize>(
        &self,
        e: &ComputeCommandEncoderRef,
        name: &str,
        b: &[&Buffer; N],
        offsets: [u64; N],
        p: [usize; P],
        grid: (usize, usize, usize),
    ) {
        let (x, y, threads) = grid;
        if !self.independent.get() {
            const BUFFERS: u64 = 1; // MTLBarrierScopeBuffers
            let () = unsafe { msg_send![e, memoryBarrierWithScope: BUFFERS] };
        }
        e.set_compute_pipeline_state(&self.pipes[name]);
        e.set_buffers(0, &b.map(|v| Some(v.as_ref())), &offsets);
        let a = p.map(|v| v as u32);
        e.set_bytes(b.len() as u64, (P * 4) as u64, a.as_ptr().cast());
        e.dispatch_thread_groups(
            MTLSize::new(x as u64, y as u64, 1),
            MTLSize::new(threads as u64, 1, 1),
        );
    }
    pub fn mm(&self, e: &ComputeCommandEncoderRef, b: [&Buffer; 3], k: usize, m: usize, n: usize) {
        self.project(e, b[1], k, n, &[(b[0], b[2], m)]);
    }

    // Query/key/value and the two FFN expansions share the same activation.
    // Pack it once for all consumers before reusing the workspace.
    pub fn project(
        &self,
        e: &ComputeCommandEncoderRef,
        input: &Buffer,
        k: usize,
        n: usize,
        projections: &[(&Buffer, &Buffer, usize)],
    ) {
        assert!(k.is_multiple_of(256) && k <= 5 * D && n <= BATCH);
        if n <= 2 && !self.prepared {
            for &(weight, output, m) in projections {
                self.run(
                    e,
                    "q4k_mv_split",
                    &[weight, input, output],
                    [k, m, n, 0],
                    (m.div_ceil(8), n, 128),
                );
            }
            return;
        }

        self.run(
            e,
            "q4k_pack",
            &[input, &self.packed],
            [k, 0, n, 0],
            (k / 128, packed_rows(n) / 8, 256),
        );
        self.project_packed(e, k, n, projections);
    }

    fn project_packed(
        &self,
        e: &ComputeCommandEncoderRef,
        k: usize,
        n: usize,
        projections: &[(&Buffer, &Buffer, usize)],
    ) {
        // The activations are tiled in groups of eight. Use the verification
        // kernel for an odd tile, so a short suffix never costs 16 tokens.
        let tail = if n % 16 <= 8 { n % 16 } else { 0 };
        let body = n - tail;
        let groups = body.div_ceil(16);
        let short = ["q4k_short", "q4k_short_prepared"][self.prepared as usize];
        let verify = ["q4k_verify", "q4k_verify_prepared"][self.prepared as usize];
        // Every projection reads the same tile and writes its own output, so
        // only the first one must wait. The GPU stays busy between them.
        for (weight, output, m) in projections.iter().copied() {
            assert!(m.is_multiple_of(16));
            let buffers = [weight, &self.packed, output];
            if body > 0 {
                // Share weight tiles when six to eight SIMD groups can reuse them.
                let (kernel, y, threads) = if self.prepared && groups >= 6 && m >= 4096 {
                    ("q4k_shared", 1, groups * 32)
                } else {
                    (short, groups, 256)
                };
                self.run(e, kernel, &buffers, [k, m, body, 0], (m / 16, y, threads));
                self.independent.set(true);
            }
            if tail > 0 {
                // Both offsets start at the same token in FP16 input and FP32 output.
                self.run_at(
                    e,
                    verify,
                    &buffers,
                    [0, (body * k * 2) as u64, (body * m * 4) as u64],
                    [k, m, tail, 0],
                    (m / 16, 1, 256),
                );
                self.independent.set(true);
            }
        }
        self.independent.set(false);
    }

    /// The matrix kernel needs enough keys to pay for the merge stage. The
    /// choice ignores the batch size, so a draft cannot change a result.
    fn tiled_attention(end: usize, window: usize) -> bool {
        #[cfg(test)]
        if VARIANT.get() == 10 {
            return false;
        }
        let keys = if window > 0 { end.min(window) } else { end };
        keys >= 1024
    }

    /// Key shares per token tile and 16-key steps per segment. Segments sit at
    /// absolute positions. Their power-of-two size changes only when a global
    /// context doubles.
    fn attention_shares(tiles: usize, end: usize, window: usize) -> (usize, usize) {
        // A few tiles need many shares to occupy every GPU core.
        let shares = match (tiles, window) {
            (..=4, 1..) => 4,
            (_, 1..) => 2,
            (..=4, 0) if end >= 16384 => 32,
            (..=4, 0) => 8,
            (_, 0) => 4,
        };
        let keys = if window > 0 { window } else { end };
        (shares, keys.div_ceil(16 * shares).next_power_of_two())
    }

    /// Attention for tiles of eight tokens. See glimmer_attention_tile.
    fn attention_tiles(
        &self,
        e: &ComputeCommandEncoderRef,
        [query, key, value, gate, routes]: [&Buffer; 5],
        [n, pos, window]: [usize; 3],
    ) {
        let tiles = n.div_ceil(8);
        let (shares, segment) = Self::attention_shares(tiles, pos + n, window);
        debug_assert!(tiles * shares <= MAX_SHARES);
        let params = [n, pos, window, shares, segment];
        self.run_at(
            e,
            "glimmer_attention_tile",
            &[query, key, value, &self.shares, routes],
            [0; 5],
            params,
            (32 * shares, tiles, 64),
        );
        self.run_at(
            e,
            "glimmer_attention_merge",
            &[query, key, value, &self.shares, routes, gate, &self.packed],
            [0; 7],
            params,
            (32, tiles, 32),
        );
    }

    fn residual_pack(&self, e: &ComputeCommandEncoderRef, buffers: [&Buffer; 4], n: usize) {
        let [branch, post, hidden, next] = buffers;
        self.run(
            e,
            "residual_pack",
            &[branch, post, hidden, next, &self.packed],
            [D, 0, n, 0],
            (n, 1, 256),
        );
    }

    pub fn down(&self, e: &ComputeCommandEncoderRef, buffers: [&Buffer; 4], n: usize) {
        let [weight, gate, up, output] = buffers;
        if n <= 2 && !self.prepared {
            self.run(
                e,
                "swiglu",
                &[gate, up],
                [n * FF, 0, 0, 0],
                (n * FF / 256, 1, 256),
            );
            self.mm(e, [weight, gate, output], FF, D, n);
        } else {
            self.run(
                e,
                "swiglu_pack",
                &[gate, up, &self.packed],
                [FF, 0, n, 0],
                (FF / 128, packed_rows(n) / 8, 256),
            );
            self.project_packed(e, FF, n, &[(weight, output, D)]);
        }
    }

    pub fn finish(c: &CommandBufferRef) -> Result<()> {
        c.commit();
        Self::wait(c)
    }

    fn wait(c: &CommandBufferRef) -> Result<()> {
        c.wait_until_completed();
        ensure!(
            c.status() == MTLCommandBufferStatus::Completed,
            "Metal command failed: {:?}",
            c.status()
        );
        Ok(())
    }
}
pub struct Layer {
    w: HashMap<&'static str, Buffer>,
    pub key: Buffer,
    pub val: Buffer,
}
pub struct Model {
    pub gpu: Gpu,
    pub layers: Vec<Layer>,
    pub embed: Buffer,
    pub head: Buffer,
    norm: Buffer,
    ids: [Buffer; QUEUE_DEPTH],
    pub(super) layout: Buffer,
    x: Buffer,
    z: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    gate: Buffer,
    att: Buffer,
    up: Buffer,
    ff: Buffer,
    logits: Buffer,
    argmax: crate::argmax::Argmax,
    pub cap: usize,
    pub draft: Option<crate::draft::Draft>,
    features: Buffer,
    residency: Option<crate::residency::Residency>,
}
impl Model {
    /// Hold the weights in GPU memory for the next few minutes.
    pub fn keep_resident(&self) {
        if let Some(residency) = &self.residency {
            residency.touch();
        }
    }

    pub fn new(path: &Path, cap: usize, draft_path: Option<&Path>) -> Result<Self> {
        let gpu = Gpu::new()?;
        let g = Gguf::open(path)?;
        let meta = &g.meta;
        ensure!(
            meta.get("general.architecture")
                .and_then(crate::gguf::Value::as_str)
                == Some("muse-glimmer"),
            "Unexpected model architecture"
        );
        ensure!(
            meta.get("muse-glimmer.attention.sliding_window")
                .and_then(crate::gguf::Value::as_u64)
                == Some(2048)
                && meta
                    .get("muse-glimmer.rope.freq_base_swa")
                    .and_then(crate::gguf::Value::as_f64)
                    == Some(500000.0),
            "Unsupported attention settings"
        );
        let pattern = meta
            .get("muse-glimmer.attention.sliding_window_pattern")
            .context("Missing window metadata")?
            .as_array()
            .context("Missing layer pattern")?;
        ensure!(
            pattern.len() == LAYERS
                && pattern
                    .iter()
                    .enumerate()
                    .all(|(i, t)| t.as_bool() == Some(i % 4 != 3)),
            "Unsupported window pattern"
        );
        let mut layers = vec![];
        for i in 0..LAYERS {
            let mut w = HashMap::new();
            for (name, k, m) in [
                ("attn_norm", D, 0),
                ("post_attention_norm", D, 0),
                ("ffn_norm", D, 0),
                ("post_ffw_norm", D, 0),
                ("attn_q_norm", 128, 0),
                ("attn_k_norm", 128, 0),
                ("attn_q", D, 4096),
                ("attn_k", D, 256),
                ("attn_v", D, 256),
                ("attn_gate", D, 4096),
                ("attn_output", 4096, D),
                ("ffn_gate", D, FF),
                ("ffn_up", D, FF),
                ("ffn_down", FF, D),
            ] {
                let dims = [k, m];
                let buf = gpu.upload(
                    &g,
                    &format!("blk.{i}.{name}.weight"),
                    &dims[..if m == 0 { 1 } else { 2 }],
                    if m == 0 { 0 } else { 12 },
                )?;
                w.insert(name, buf);
            }
            let rows = if i % 4 == 3 {
                cap.min(8192)
            } else {
                cap.min(4096)
            };
            layers.push(Layer {
                w,
                key: gpu.alloc(rows * 512),
                val: gpu.alloc(rows * 512),
            });
        }
        let work = |width| gpu.alloc(BATCH * 4 * width);
        let draft = draft_path
            .map(|p| crate::draft::Draft::new(&gpu, cap, p))
            .transpose()?;
        let mut model = Self {
            residency: None,
            layers,
            cap,
            draft,
            features: work(5 * D),
            embed: gpu.upload(&g, "token_embd.weight", &[D, VOC], 12)?,
            head: gpu.upload(&g, "output.weight", &[D, VOC], 12)?,
            norm: gpu.upload(&g, "output_norm.weight", &[D], 0)?,
            ids: std::array::from_fn(|_| work(1)),
            layout: gpu.alloc(WORDS * 4),
            x: work(D),
            z: work(D),
            q: work(4096),
            k: work(256),
            v: work(256),
            gate: work(4096),
            att: work(4096),
            up: work(FF),
            ff: work(FF),
            logits: work(VOC),
            argmax: crate::argmax::Argmax::new(&gpu),
            gpu,
        };
        model.gpu.finish_uploads()?;
        let weights = model.gpu.weights.take();
        model.residency =
            crate::residency::Residency::new(&model.gpu.device, &model.gpu.queue, &weights);
        Ok(model)
    }
    // Global rows grow on demand. Do not reserve 13 GiB for every short prompt.
    pub fn reserve(&mut self, needed: usize, valid: usize) -> Result<()> {
        ensure!(
            needed <= self.cap && valid <= needed,
            "Invalid cache reservation"
        );
        for layer in self.layers.iter_mut().skip(3).step_by(4) {
            for buf in [&mut layer.key, &mut layer.val] {
                if buf.length() as usize >= needed * 512 {
                    continue;
                }
                let rows = needed.next_multiple_of(16384).min(self.cap);
                let new = self.gpu.alloc(rows * 512);
                ensure!(
                    new.length() as usize >= rows * 512 && buf.length() as usize >= valid * 512,
                    "Cannot grow KV buffer"
                );
                // Both buffers are shared, distinct, and idle between command buffers.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buf.contents().cast::<u8>(),
                        new.contents().cast(),
                        valid * 512,
                    );
                }
                *buf = new;
            }
        }
        Ok(())
    }
    pub fn eval(&self, ids: &[u32], pos: usize, outputs: usize) -> Result<Vec<u32>> {
        self.forward(ids, pos, outputs, None, Plan::default())
    }
    // A node may follow a sibling in physical memory. Only a target match
    // may move it into the linear history. The GPU already used its logical
    // position for RoPE. Global, sliding and draft caches all move together.
    pub fn commit_row(&mut self, from: usize, to: usize) -> Result<()> {
        fn copy(buf: &Buffer, from: usize, to: usize, bytes: usize) -> Result<()> {
            ensure!(
                from.max(to) < buf.length() as usize / bytes && !buf.contents().is_null(),
                "Invalid leaf slot"
            );
            // forward has completed. No GPU access until the next proposal.
            unsafe {
                let p = buf.contents().cast::<u8>();
                std::ptr::copy(p.add(from * bytes), p.add(to * bytes), bytes);
            }
            Ok(())
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let (a, b) = if i % 4 == 3 {
                (from, to)
            } else {
                (from % 4096, to % 4096)
            };
            copy(&layer.key, a, b, 512)?;
            copy(&layer.val, a, b, 512)?;
        }
        if let Some(draft) = &self.draft {
            for layer in &draft.layers {
                copy(&layer.key, from % 4096, to % 4096, 2048)?;
                copy(&layer.val, from % 4096, to % 4096, 2048)?;
            }
        }
        Ok(())
    }

    pub fn forward(
        &self,
        ids: &[u32],
        pos: usize,
        outputs: usize,
        trace: Option<&Buffer>,
        plan: Plan,
    ) -> Result<Vec<u32>> {
        let n = ids.len();
        ensure!(
            plan == Plan::default() || (n == 8 && outputs == n),
            "Branches require a full verification tile"
        );
        ensure!(
            (pos + n) * 512 <= self.layers[3].key.length() as usize,
            "Reserve global cache rows before evaluation"
        );
        ensure!(
            n > 0
                && n <= PREFILL
                && pos + n <= self.cap
                && outputs <= (n - 1) % BATCH + 1
                && (n <= BATCH || trace.is_none())
                && ids.iter().all(|&i| (i as usize) < VOC),
            "Bad batch"
        );
        objc::rc::autoreleasepool(|| {
            // Earlier calls have drained the queue. Each command gets a
            // distinct input buffer. Metal's ordered queue and tracked
            // resources serialize all writes to the shared KV and scratch.
            unsafe {
                self.layout
                    .contents()
                    .cast::<[u32; ROWS]>()
                    .write(plan.routes)
            };
            let mut commands = Vec::with_capacity(n.div_ceil(BATCH));
            for (i, chunk) in ids.chunks(BATCH).enumerate() {
                let offset = i * BATCH;
                let rows = if offset + chunk.len() == n {
                    outputs
                } else {
                    0
                };
                let input = &self.ids[i];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        chunk.as_ptr(),
                        input.contents().cast(),
                        chunk.len(),
                    )
                };
                let c = self.gpu.queue.new_command_buffer();
                let e = self.gpu.pass(c);
                self.encode(e, input, pos + offset, chunk.len(), rows, trace);
                e.end_encoding();
                c.commit();
                commands.push(c);
            }
            // Wait for the tail first. Always drain every submitted command
            // on failure before a caller can touch shared storage again.
            let mut status = Ok(());
            for command in commands.into_iter().rev() {
                status = status.and(Gpu::wait(command));
            }
            status?;
            self.argmax.read(outputs)
        })
    }
    /// The logits of the first output row of the last batch.
    pub fn logits(&self) -> &[f32] {
        // The caller of `forward` has waited for the GPU.
        unsafe { std::slice::from_raw_parts(self.logits.contents().cast(), VOC) }
    }
    // Draft and target share one serial encoder. The selector writes both
    // token IDs and logical positions before the target reads either buffer.
    pub fn verify_draft(
        &self,
        batch: &mut Vec<u32>,
        pos: usize,
        width: usize,
        tree: bool,
        checkpoint: &mut crate::cache::Checkpoint<'_>,
    ) -> Result<(Plan, Vec<u32>)> {
        let draft = self.draft.as_ref().context("Draft model required")?;
        ensure!(
            batch.len() == 1 && (batch[0] as usize) < VOC && (1..16).contains(&width),
            "Bad draft tile"
        );
        let n = width + 1;
        ensure!(
            pos + n <= self.cap && (pos + n) * 512 <= self.layers[3].key.length() as usize,
            "Reserve draft tile before evaluation"
        );
        objc::rc::autoreleasepool(|| {
            #[cfg(test)]
            let begin = std::time::Instant::now();
            let c = self.gpu.queue.new_command_buffer();
            let e = self.gpu.pass(c);
            draft.encode(self, e, pos, batch[0], n);
            draft.select_gpu(
                &self.gpu,
                e,
                [&self.ids[0], &self.layout],
                batch[0],
                n,
                tree && n == 8,
            );
            self.encode(e, &self.ids[0], pos, n, n, None);
            e.end_encoding();
            c.commit();
            #[cfg(test)]
            let encoded = begin.elapsed().as_secs_f64() * 1e3;
            checkpoint.flush(self, pos, pos + n);
            Gpu::wait(c)?;
            #[cfg(test)]
            {
                let span: f64 = unsafe {
                    let start: f64 = msg_send![c, GPUStartTime];
                    let end: f64 = msg_send![c, GPUEndTime];
                    end - start
                };
                PASS_TIMES.with(|t| t.set([encoded, span * 1e3]));
            }
            // Both GPU writes are complete. Validate the layout before
            // it can affect the committed host history or cache.
            let layout = unsafe { self.layout.contents().cast::<[u32; WORDS]>().read() };
            let plan = Plan::from_gpu(layout, n)?;
            let ids =
                unsafe { std::slice::from_raw_parts(self.ids[0].contents().cast::<u32>(), n) };
            ensure!(
                ids[0] == batch[0] && ids.iter().all(|&v| (v as usize) < VOC),
                "Invalid proposal"
            );
            batch.extend_from_slice(&ids[1..]);
            Ok((plan, self.argmax.read(n)?))
        })
    }

    fn encode(
        &self,
        e: &ComputeCommandEncoderRef,
        input: &Buffer,
        pos: usize,
        n: usize,
        outputs: usize,
        trace: Option<&Buffer>,
    ) {
        let gpu = &self.gpu;
        let norm = |a, b, d, mode| gpu.run(e, "rms", &[a, b, d], [D, mode, 0, 0], (n, 1, 256));
        gpu.run(
            e,
            "q4k_embed",
            &[&self.embed, input, &self.z],
            [D, VOC, n, 0],
            (D / 256, n, 256),
        );
        norm(&self.z, &self.norm, &self.x, 0);
        let packed = gpu.prepared || n > 2;
        for (i, l) in self.layers.iter().enumerate() {
            if self.draft.is_some() {
                if let Some(slot) = [2, 14, 26, 38, 50].iter().position(|&j| j == i) {
                    gpu.run(
                        e,
                        "feature",
                        &[&self.x, &self.features],
                        [5, slot, 0, 0],
                        (D / 256, n, 256),
                    );
                }
            }
            let local = i % 4 != 3;
            let w = &l.w;

            // No later layer can observe the last block's output on
            // non-final prefill chunks. Future tokens still need its KV.
            let kv_only = i + 1 == LAYERS && outputs == 0 && trace.is_none();
            let projections = [
                (&w["attn_k"], &self.k, 256),
                (&w["attn_v"], &self.v, 256),
                (&w["attn_q"], &self.q, 4096),
                (&w["attn_gate"], &self.gate, 4096),
            ];
            let heads = if kv_only { 0 } else { 32 };
            let projections = &projections[..if kv_only { 2 } else { 4 }];
            if packed && i > 0 {
                gpu.project_packed(e, D, n, projections);
            } else {
                norm(&self.x, &w["attn_norm"], &self.z, 1);
                gpu.project(e, &self.z, D, n, projections);
            }
            gpu.run(
                e,
                "glimmer_qkv",
                &[
                    &self.q,
                    &self.k,
                    &self.v,
                    &w["attn_q_norm"],
                    &w["attn_k_norm"],
                    &l.key,
                    &l.val,
                    &self.layout,
                ],
                [heads, n, pos, local as usize],
                (heads + 2, n, 32),
            );
            if kv_only {
                break;
            }
            let window = if local { 2048 } else { 0 };
            if packed && Gpu::tiled_attention(pos + n, window) {
                gpu.attention_tiles(
                    e,
                    [&self.q, &l.key, &l.val, &self.gate, &self.layout],
                    [n, pos, window],
                );
            } else {
                gpu.run(
                    e,
                    "glimmer_attention_pair",
                    &[
                        &self.q,
                        &l.key,
                        &l.val,
                        &self.gate,
                        if packed { &gpu.packed } else { &self.att },
                        &self.layout,
                    ],
                    [n, pos, window, 1 | ((packed as usize) << 31)],
                    (16, n, 256),
                );
            }
            if packed {
                gpu.project_packed(e, 4096, n, &[(&w["attn_output"], &self.z, D)]);
            } else {
                gpu.mm(e, [&w["attn_output"], &self.att, &self.z], 4096, D, n);
            }
            let expand = [(&w["ffn_gate"], &self.ff, FF), (&w["ffn_up"], &self.up, FF)];
            if packed {
                gpu.residual_pack(
                    e,
                    [&self.z, &w["post_attention_norm"], &self.x, &w["ffn_norm"]],
                    n,
                );
                gpu.project_packed(e, D, n, &expand);
            } else {
                norm(&self.z, &w["post_attention_norm"], &self.x, 2);
                norm(&self.x, &w["ffn_norm"], &self.z, 1);
                gpu.project(e, &self.z, D, n, &expand);
            }
            gpu.down(e, [&w["ffn_down"], &self.ff, &self.up, &self.z], n);
            if packed && i + 1 < LAYERS {
                gpu.residual_pack(
                    e,
                    [
                        &self.z,
                        &w["post_ffw_norm"],
                        &self.x,
                        &self.layers[i + 1].w["attn_norm"],
                    ],
                    n,
                );
            } else {
                norm(&self.z, &w["post_ffw_norm"], &self.x, 2);
            }
            if let Some(t) = trace {
                if let Some(idx) = [0, 3, 51].iter().position(|&j| i == j) {
                    gpu.run(
                        e,
                        "feature",
                        &[&self.x, t],
                        [3, idx, n - 1, 0],
                        (D / 256, 1, 256),
                    );
                }
            }
        }
        if let Some(draft) = &self.draft {
            draft.inject(gpu, e, &self.features, pos, n, &self.layout);
        }
        if outputs > 0 {
            gpu.run(
                e,
                "rms",
                &[&self.x, &self.norm, &self.z],
                [D, 1, n - outputs, 0],
                (outputs, 1, 256),
            );
            gpu.mm(e, [&self.head, &self.z, &self.logits], D, VOC, outputs);
        }
        // Positive scaling and tanh softcapping preserve the greedy order.
        self.argmax.encode(gpu, e, &self.logits, outputs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_tensor_at_offset_and_rejects_short_file() -> Result<()> {
        use crate::gguf::Tensor;
        use std::io::Write;
        let gpu = Gpu::new()?;
        let mut file = tempfile::tempfile()?;
        file.write_all(&[0; 32])?;
        file.write_all(&[1, 2, 3, 4])?;
        let tensor = Tensor {
            offset: 32,
            dims: vec![1],
            kind: 0,
            bytes: 4,
        };
        let gguf = Gguf {
            file,
            tensors: HashMap::from([("norm".into(), tensor)]),
            meta: HashMap::new(),
        };
        let buf = gpu.upload(&gguf, "norm", &[1], 0)?;
        // No command has used this buffer.
        let bytes = unsafe { std::slice::from_raw_parts(buf.contents().cast::<u8>(), 4) };
        assert_eq!(bytes, [1, 2, 3, 4]);
        gguf.file.set_len(35)?;
        assert!(gpu.upload(&gguf, "norm", &[1], 0).is_err());
        Ok(())
    }

    #[test]
    fn prepared_tiles_match_standard_matrix_path() -> Result<()> {
        // K exceeds one pass over the eight partitions and the final
        // conversion group is partial.
        const K: usize = 11 * 256;
        const M: usize = 4128;
        let mut gpu = Gpu::new()?;
        let blocks = M * (K / 256);
        let weights = gpu.alloc(blocks * 144);
        let input = gpu.alloc(BATCH * K * 4);
        let expected = gpu.alloc(BATCH * M * 4);
        let actual = gpu.alloc(BATCH * M * 4);
        let mut state = 12345_u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        // Shared buffers, initialized before the first command.
        unsafe {
            let bytes =
                std::slice::from_raw_parts_mut(weights.contents().cast::<u8>(), blocks * 144);
            for block in bytes.as_chunks_mut::<144>().0 {
                // Finite half bases, plus random scales, minima and codes.
                block[..4].copy_from_slice(&[next(), 0x15, next(), 0x1b]);
                for byte in &mut block[4..] {
                    *byte = next();
                }
            }
            let values = std::slice::from_raw_parts_mut(input.contents().cast::<f32>(), BATCH * K);
            for value in values {
                *value = (f32::from(next()) - 128.) / 128.;
            }
        }
        let prepared = gpu.prepare(&weights, K, M)?;
        gpu.finish_uploads()?;
        assert_eq!(prepared.length(), weights.length());
        // Use a full raw matrix as the reference. Each token is independent.
        gpu.prepared = false;
        let command = gpu.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        gpu.mm(encoder, [&weights, &input, &expected], K, M, BATCH);
        encoder.end_encoding();
        Gpu::finish(command)?;
        // The reference buffer is read-only after the command completes.
        let expected =
            unsafe { std::slice::from_raw_parts(expected.contents().cast::<f32>(), BATCH * M) };
        for (is_prepared, matrix) in [(false, &weights), (true, &prepared)] {
            gpu.prepared = is_prepared;
            for n in [
                1, 2, 3, 7, 8, 9, 16, 17, 24, 25, 37, 80, 81, 88, 89, 96, 97, 104, 105, 112, 113,
                120, 121, 127, 128,
            ] {
                if !is_prepared && n <= 2 {
                    // The compact vector kernel has a separate FP32 reference.
                    continue;
                }
                // No command may access the shared result while the CPU writes it.
                unsafe {
                    std::slice::from_raw_parts_mut(actual.contents().cast::<f32>(), BATCH * M)
                        .fill(f32::NAN);
                }
                let command = gpu.queue.new_command_buffer();
                let encoder = command.new_compute_command_encoder();
                gpu.mm(encoder, [matrix, &input, &actual], K, M, n);
                encoder.end_encoding();
                Gpu::finish(command)?;
                let values = unsafe {
                    std::slice::from_raw_parts(actual.contents().cast::<f32>(), BATCH * M)
                };
                for (i, (&a, &b)) in values[..n * M].iter().zip(expected).enumerate() {
                    assert!(
                        a.is_finite() && a.to_bits() == b.to_bits(),
                        "prepared={is_prepared} N={n}, output {i}: {a} vs {b}"
                    );
                }
                assert!(
                    values[n * M..].iter().all(|x| x.is_nan()),
                    "wrote past N={n}"
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "fused_tests.rs"]
mod fused_tests;
