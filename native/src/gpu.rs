use crate::gguf::Gguf;
use anyhow::{anyhow, ensure, Context, Result};
use metal::*;
use std::{collections::HashMap, path::Path};
pub const D: usize = 6656;
pub const FF: usize = 19968;
pub const VOC: usize = 202048;
pub const LAYERS: usize = 52;
pub const BATCH: usize = 128;
const SHARED: MTLResourceOptions = MTLResourceOptions::StorageModeShared;
pub struct Gpu {
    pub device: Device,
    pub queue: CommandQueue,
    packed: Buffer,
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
            packed,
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
        let src = &g.data[t.offset..t.offset + t.bytes];
        Ok(self
            .device
            .new_buffer_with_data(src.as_ptr().cast(), src.len() as u64, SHARED))
    }
    pub fn run(
        &self,
        e: &ComputeCommandEncoderRef,
        name: &str,
        b: &[&Buffer],
        p: [usize; 4],
        grid: (usize, usize, usize),
    ) {
        let (x, y, threads) = grid;
        e.set_compute_pipeline_state(&self.pipes[name]);
        for (i, v) in b.iter().enumerate() {
            e.set_buffer(i as u64, Some(v), 0);
        }
        let a = p.map(|v| v as u32);
        e.set_bytes(b.len() as u64, 16, a.as_ptr().cast());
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
        if n > 2 {
            let tiles = if n <= 8 { 1 } else { 2 * n.div_ceil(16) };
            self.run(
                e,
                "q4k_pack",
                &[input, &self.packed],
                [k, 0, n, 0],
                (k / 128, tiles, 256),
            );
        }
        for &(weight, output, m) in projections {
            assert!(m.is_multiple_of(32));
            let (name, grid) = if n <= 2 {
                ("q4k_mv_split", (m / 8, n, 128))
            } else if n <= 8 {
                ("q4k_verify", (m / 16, 1, 256))
            } else if n <= 16 || m <= 1024 {
                ("q4k_short", (m / 16, n.div_ceil(16), 256))
            } else {
                ("q4k_prefill", (m / 32, n.div_ceil(16), 32))
            };
            let src = if n <= 2 { input } else { &self.packed };
            self.run(e, name, &[weight, src, output], [k, m, n, 0], grid);
        }
    }
    pub fn finish(c: &CommandBufferRef) -> Result<()> {
        c.commit();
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
    ids: Buffer,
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
}
impl Model {
    pub fn new(path: &Path, cap: usize, enable_draft: bool) -> Result<Self> {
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
        let draft = if enable_draft {
            Some(crate::draft::Draft::new(&gpu, cap)?)
        } else {
            None
        };
        Ok(Self {
            layers,
            cap,
            draft,
            features: work(5 * D),
            embed: gpu.upload(&g, "token_embd.weight", &[D, VOC], 12)?,
            head: gpu.upload(&g, "output.weight", &[D, VOC], 12)?,
            norm: gpu.upload(&g, "output_norm.weight", &[D], 0)?,
            ids: work(1),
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
        })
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
        self.forward(ids, pos, outputs, None)
    }
    pub fn forward(
        &self,
        ids: &[u32],
        pos: usize,
        outputs: usize,
        trace: Option<&Buffer>,
    ) -> Result<Vec<u32>> {
        let n = ids.len();
        ensure!(
            (pos + n) * 512 <= self.layers[3].key.length() as usize,
            "Reserve global cache rows before evaluation"
        );
        ensure!(
            n > 0
                && n <= BATCH
                && pos + n <= self.cap
                && outputs <= n
                && ids.iter().all(|&i| (i as usize) < VOC),
            "Bad batch"
        );
        objc::rc::autoreleasepool(|| {
            unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), self.ids.contents().cast(), n) };
            let gpu = &self.gpu;
            let c = gpu.queue.new_command_buffer();
            let e = c.new_compute_command_encoder();
            let norm = |a, b, d, mode| gpu.run(e, "rms", &[a, b, d], [D, mode, 0, 0], (n, 1, 256));
            gpu.run(
                e,
                "q4k_embed",
                &[&self.embed, &self.ids, &self.z],
                [D, VOC, n, 0],
                (D / 256, n, 256),
            );
            norm(&self.z, &self.norm, &self.x, 0);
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
                norm(&self.x, &w["attn_norm"], &self.z, 1);
                gpu.project(
                    e,
                    &self.z,
                    D,
                    n,
                    &[
                        (&w["attn_q"], &self.q, 4096),
                        (&w["attn_k"], &self.k, 256),
                        (&w["attn_v"], &self.v, 256),
                        (&w["attn_gate"], &self.gate, 4096),
                    ],
                );
                for (a, b, h) in [(&self.q, "attn_q_norm", 32), (&self.k, "attn_k_norm", 2)] {
                    gpu.run(
                        e,
                        "glimmer_qk_norm",
                        &[a, &w[b]],
                        [h, n, pos, local as usize],
                        (h, n, 32),
                    );
                }
                gpu.run(
                    e,
                    "glimmer_write_kv",
                    &[&self.k, &self.v, &l.key, &l.val],
                    [n, pos, local as usize, 0],
                    (n, 1, 256),
                );
                let (attention, groups) = if n >= 32 {
                    ("glimmer_attention_prefill", 2)
                } else {
                    ("glimmer_attention", 32)
                };
                gpu.run(
                    e,
                    attention,
                    &[&self.q, &l.key, &l.val, &self.gate, &self.att],
                    [n, pos, if local { 2048 } else { 0 }, 1],
                    (groups, n, 128),
                );
                gpu.mm(e, [&w["attn_output"], &self.att, &self.z], 4096, D, n);
                norm(&self.z, &w["post_attention_norm"], &self.x, 2);
                norm(&self.x, &w["ffn_norm"], &self.z, 1);
                gpu.project(
                    e,
                    &self.z,
                    D,
                    n,
                    &[(&w["ffn_gate"], &self.ff, FF), (&w["ffn_up"], &self.up, FF)],
                );
                gpu.run(
                    e,
                    "swiglu",
                    &[&self.ff, &self.up],
                    [n * FF, 0, 0, 0],
                    (n * FF / 256, 1, 256),
                );
                gpu.mm(e, [&w["ffn_down"], &self.ff, &self.z], FF, D, n);
                norm(&self.z, &w["post_ffw_norm"], &self.x, 2);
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
                draft.inject(gpu, e, &self.features, pos, n);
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
            e.end_encoding();
            Gpu::finish(c)?;
            self.argmax.read(outputs)
        })
    }
}
