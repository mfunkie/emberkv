//! DFlash2 decoder for the Muse Glimmer 1.5 draft checkpoint.
use crate::{
    branches::{Candidates, Plan},
    gguf::{Gguf, Value},
    gpu::{Gpu, Model, BATCH, D, FF, VOC},
};
use anyhow::{ensure, Context, Result};
use metal::{Buffer, ComputeCommandEncoderRef};
use std::path::Path;

const KV_WIDTH: usize = 1024;
const Q_WIDTH: usize = 4096;
const FEATURES: usize = 5 * D;
const FILTERS: usize = 1664;
const BLOCK: usize = 16;
const TOP_K: usize = 16;
const RANK: usize = 256;
const MASK: u32 = 201818;
const F32: u32 = 0;
const Q4K: u32 = 12;
const BF16: u32 = 30;

pub struct DraftLayer {
    // Proposal rows are transient. Persist only the committed prefix.
    pub key: Buffer,
    pub val: Buffer,
    attention_norm: Buffer,
    query: Buffer,
    key_weight: Buffer,
    value_weight: Buffer,
    query_norm: Buffer,
    key_norm: Buffer,
    output: Buffer,
    ffn_norm: Buffer,
    ffn_gate: Buffer,
    ffn_up: Buffer,
    ffn_down: Buffer,
    attention_base: Buffer,
    attention_filter: Buffer,
    ffn_base: Buffer,
    ffn_filter: Buffer,
}

pub struct Draft {
    pub layers: Vec<DraftLayer>,
    cap: usize,
    merge: Buffer,
    encoder_norm: Buffer,
    output_norm: Buffer,
    selector_hidden: Buffer,
    selector_predecessor: Buffer,
    selector_successor: Buffer,
    ids: Buffer,
    hidden: Buffer,
    normalized: Buffer,
    mixed: Buffer,
    convolved: Buffer,
    coeffs: Buffer,
    key: Buffer,
    value: Buffer,
    query: Buffer,
    attention: Buffer,
    gate: Buffer,
    up: Buffer,
    logits: Buffer,
    selector: Buffer,
    tiles: Buffer,
    shortlist: Buffer,
    transitions: Buffer,
}

impl Draft {
    pub fn new(gpu: &Gpu, cap: usize, path: &Path) -> Result<Self> {
        let model = Gguf::open(path)?;
        let meta = &model.meta;
        ensure!(
            meta.get("general.architecture").and_then(Value::as_str) == Some("dflash"),
            "Expected a DFlash2 GGUF checkpoint"
        );
        for (key, value) in [
            ("dflash.block_count", 5),
            ("dflash.embedding_length", D as u64),
            ("dflash.feed_forward_length", FF as u64),
            ("dflash.attention.head_count", 32),
            ("dflash.attention.head_count_kv", 8),
            ("dflash.block_size", BLOCK as u64),
            ("dflash.conv_kernel_size", 2),
            ("dflash.conv_group_size", 16),
            ("dflash.selector_rank", RANK as u64),
            ("dflash.selector_top_k", TOP_K as u64),
            ("dflash.attention.sliding_window", 2048),
            ("tokenizer.ggml.mask_token_id", MASK as u64),
        ] {
            ensure!(
                meta.get(key).and_then(Value::as_u64) == Some(value),
                "Unexpected draft metadata {key}"
            );
        }
        ensure!(
            meta.get("dflash.attention.causal").and_then(Value::as_bool) == Some(false),
            "Expected noncausal noise block"
        );
        let layer_ids = meta
            .get("dflash.target_layers")
            .and_then(Value::as_array)
            .context("Missing draft feature taps")?;
        ensure!(
            layer_ids == [2, 14, 26, 38, 50].map(Value::I64),
            "Unexpected draft feature taps"
        );

        let mut layers = Vec::new();
        for layer in 0..5 {
            let upload = |name, dimensions: &[usize], kind| {
                gpu.upload(&model, &format!("blk.{layer}.{name}"), dimensions, kind)
            };
            layers.push(DraftLayer {
                key: gpu.alloc(cap.min(4096) * KV_WIDTH * 2),
                val: gpu.alloc(cap.min(4096) * KV_WIDTH * 2),
                attention_norm: upload("attn_norm.weight", &[D], F32)?,
                query: upload("attn_q.weight", &[D, Q_WIDTH], Q4K)?,
                key_weight: upload("attn_k.weight", &[D, KV_WIDTH], Q4K)?,
                value_weight: upload("attn_v.weight", &[D, KV_WIDTH], Q4K)?,
                query_norm: upload("attn_q_norm.weight", &[128], F32)?,
                key_norm: upload("attn_k_norm.weight", &[128], F32)?,
                output: upload("attn_output.weight", &[Q_WIDTH, D], Q4K)?,
                ffn_norm: upload("ffn_norm.weight", &[D], F32)?,
                ffn_gate: upload("ffn_gate.weight", &[D, FF], Q4K)?,
                ffn_up: upload("ffn_up.weight", &[D, FF], Q4K)?,
                ffn_down: upload("ffn_down.weight", &[FF, D], Q4K)?,
                attention_base: upload("attn_conv_base", &[D, 2, 2], F32)?,
                attention_filter: upload("attn_conv_proj.weight", &[D, FILTERS], BF16)?,
                ffn_base: upload("ffn_conv_base", &[D, 2, 2], F32)?,
                ffn_filter: upload("ffn_conv_proj.weight", &[D, FILTERS], BF16)?,
            });
        }
        let work = |width| gpu.alloc(BATCH * width * 4);
        Ok(Self {
            layers,
            cap,
            merge: gpu.upload(&model, "fc.weight", &[FEATURES, D], Q4K)?,
            encoder_norm: gpu.upload(&model, "enc.output_norm.weight", &[D], F32)?,
            output_norm: gpu.upload(&model, "output_norm.weight", &[D], F32)?,
            selector_hidden: gpu.upload(&model, "selector_hidden.weight", &[D, RANK], BF16)?,
            selector_predecessor: gpu.upload(
                &model,
                "selector_predecessor.weight",
                &[RANK, VOC],
                BF16,
            )?,
            selector_successor: gpu.upload(
                &model,
                "selector_successor.weight",
                &[RANK, VOC],
                BF16,
            )?,
            ids: work(1),
            hidden: work(D),
            normalized: work(D),
            mixed: work(D),
            convolved: work(D),
            coeffs: work(FILTERS),
            key: work(KV_WIDTH),
            value: work(KV_WIDTH),
            query: work(Q_WIDTH),
            attention: work(Q_WIDTH),
            gate: work(FF),
            up: work(FF),
            logits: gpu.alloc(BLOCK * VOC * 4),
            selector: gpu.alloc(BLOCK * RANK * 4),
            tiles: gpu.alloc((BLOCK - 1) * VOC.div_ceil(512) * TOP_K * 8),
            shortlist: gpu.alloc((BLOCK - 1) * TOP_K * 8),
            transitions: gpu.alloc((BLOCK - 1) * TOP_K * TOP_K * 4),
        })
    }

    fn cache_attention(
        &self,
        gpu: &Gpu,
        encoder: &ComputeCommandEncoderRef,
        layer: &DraftLayer,
        pos: usize,
        n: usize,
        (heads, layout): (usize, &Buffer),
    ) {
        gpu.run(
            encoder,
            "draft_cache_attention",
            &[
                &self.query,
                &layer.query_norm,
                &self.key,
                &layer.key_norm,
                &self.value,
                &layer.key,
                &layer.val,
                layout,
            ],
            [heads, 0, pos, 0],
            (heads + 8, n, 32),
        );
    }

    /// Project the committed target residuals into each draft layer's cache.
    pub fn inject(
        &self,
        gpu: &Gpu,
        encoder: &ComputeCommandEncoderRef,
        features: &Buffer,
        pos: usize,
        n: usize,
        layout: &Buffer,
    ) {
        gpu.mm(
            encoder,
            [&self.merge, features, &self.mixed],
            FEATURES,
            D,
            n,
        );
        rms(
            gpu,
            encoder,
            &self.mixed,
            &self.encoder_norm,
            &self.normalized,
            n,
        );
        for layer in &self.layers {
            gpu.project(
                encoder,
                &self.normalized,
                D,
                n,
                &[
                    (&layer.key_weight, &self.key, KV_WIDTH),
                    (&layer.value_weight, &self.value, KV_WIDTH),
                ],
            );
            self.cache_attention(gpu, encoder, layer, pos, n, (0, layout));
        }
    }

    pub fn propose(
        &self,
        model: &Model,
        pos: usize,
        last: u32,
        count: usize,
        tree: bool,
    ) -> Result<(Vec<u32>, Plan)> {
        let count = count.min(BLOCK - 1).min(self.cap.saturating_sub(pos + 1));
        if count == 0 {
            return Ok((Vec::new(), Plan::default()));
        }
        ensure!((last as usize) < VOC, "Invalid draft anchor token");
        let n = count + 1;
        objc::rc::autoreleasepool(|| {
            let command = model.gpu.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            self.encode(model, encoder, pos, last, n);
            encoder.end_encoding();
            Gpu::finish(command)?;
            self.select(last as usize, n, tree && n == 8)
        })
    }

    pub fn encode(
        &self,
        model: &Model,
        encoder: &ComputeCommandEncoderRef,
        pos: usize,
        last: u32,
        n: usize,
    ) {
        let gpu = &model.gpu;
        let mut ids = [MASK; BLOCK];
        ids[0] = last;
        unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), self.ids.contents().cast(), n) };
        gpu.run(
            encoder,
            "q4k_embed",
            &[&model.embed, &self.ids, &self.hidden],
            [D, VOC, n, 0],
            (D / 256, n, 256),
        );
        for layer in &self.layers {
            rms(
                gpu,
                encoder,
                &self.hidden,
                &layer.attention_norm,
                &self.normalized,
                n,
            );
            bf16_mm(
                gpu,
                encoder,
                [&layer.attention_filter, &self.normalized, &self.coeffs],
                FILTERS,
                n,
            );
            self.conv(
                gpu,
                encoder,
                &self.normalized,
                &layer.attention_base,
                false,
                n,
            );
            gpu.project(
                encoder,
                &self.convolved,
                D,
                n,
                &[
                    (&layer.query, &self.query, Q_WIDTH),
                    (&layer.key_weight, &self.key, KV_WIDTH),
                    (&layer.value_weight, &self.value, KV_WIDTH),
                ],
            );
            self.cache_attention(gpu, encoder, layer, pos, n, (32, &model.layout));
            gpu.run(
                encoder,
                "draft_attention",
                &[&self.query, &layer.key, &layer.val, &self.attention],
                [n, pos, 0, 0],
                (32, n, 128),
            );
            gpu.mm(
                encoder,
                [&layer.output, &self.attention, &self.mixed],
                Q_WIDTH,
                D,
                n,
            );
            self.conv(gpu, encoder, &self.mixed, &layer.attention_base, true, n);

            rms(
                gpu,
                encoder,
                &self.hidden,
                &layer.ffn_norm,
                &self.normalized,
                n,
            );
            bf16_mm(
                gpu,
                encoder,
                [&layer.ffn_filter, &self.normalized, &self.coeffs],
                FILTERS,
                n,
            );
            self.conv(gpu, encoder, &self.normalized, &layer.ffn_base, false, n);
            gpu.project(
                encoder,
                &self.convolved,
                D,
                n,
                &[
                    (&layer.ffn_gate, &self.gate, FF),
                    (&layer.ffn_up, &self.up, FF),
                ],
            );
            gpu.down(
                encoder,
                [&layer.ffn_down, &self.gate, &self.up, &self.mixed],
                n,
            );
            self.conv(gpu, encoder, &self.mixed, &layer.ffn_base, true, n);
        }
        rms(
            gpu,
            encoder,
            &self.hidden,
            &self.output_norm,
            &self.normalized,
            n,
        );
        gpu.mm(
            encoder,
            [&model.head, &self.normalized, &self.logits],
            D,
            VOC,
            n,
        );
        bf16_mm(
            gpu,
            encoder,
            [&self.selector_hidden, &self.normalized, &self.selector],
            RANK,
            n,
        );
    }

    pub fn select_gpu(
        &self,
        gpu: &Gpu,
        e: &ComputeCommandEncoderRef,
        output: [&Buffer; 2],
        last: u32,
        n: usize,
        tree: bool,
    ) {
        let rows = n - 1;
        let params = [last as usize, rows, tree as usize, 0];
        gpu.run(
            e,
            "draft_top16_tiles",
            &[&self.logits, &self.tiles],
            params,
            (VOC.div_ceil(2048), rows, 128),
        );
        gpu.run(
            e,
            "draft_top16_merge",
            &[&self.logits, &self.tiles, &self.shortlist],
            params,
            (1, rows, 512),
        );
        gpu.run(
            e,
            "draft_transitions",
            &[
                &self.shortlist,
                &self.selector,
                &self.selector_predecessor,
                &self.selector_successor,
                &self.transitions,
            ],
            params,
            (8, rows, 32),
        );
        gpu.run(
            e,
            "draft_path",
            &[&self.shortlist, &self.transitions, output[0], output[1]],
            params,
            (1, 1, 32),
        );
    }

    fn conv(
        &self,
        gpu: &Gpu,
        encoder: &ComputeCommandEncoderRef,
        source: &Buffer,
        base: &Buffer,
        residual: bool,
        n: usize,
    ) {
        let target = if residual {
            &self.hidden
        } else {
            &self.convolved
        };
        gpu.run(
            encoder,
            "draft_conv",
            &[source, &self.coeffs, base, target],
            [residual as usize, 0, 0, 0],
            (n * D / 256, 1, 256),
        );
    }

    fn select(&self, mut previous: usize, n: usize, tree: bool) -> Result<(Vec<u32>, Plan)> {
        // Shared buffers can be read after the GPU command finishes.
        let logits =
            unsafe { std::slice::from_raw_parts(self.logits.contents().cast::<f32>(), n * VOC) };
        let gates =
            unsafe { std::slice::from_raw_parts(self.selector.contents().cast::<f32>(), n * RANK) };
        let prev = unsafe {
            std::slice::from_raw_parts(
                self.selector_predecessor.contents().cast::<u16>(),
                VOC * RANK,
            )
        };
        let next = unsafe {
            std::slice::from_raw_parts(self.selector_successor.contents().cast::<u16>(), VOC * RANK)
        };

        let mut result = Vec::with_capacity(n - 1);
        let mut paths = Candidates::default();
        for row in 1..n {
            let candidates = top_k(&logits[row * VOC..][..VOC]);
            let gate = &gates[row * RANK..][..RANK];
            let predecessor = &prev[previous * RANK..][..RANK];
            let condition: [f32; RANK] =
                std::array::from_fn(|i| decode_bf16(predecessor[i]) * gate[i]);
            let mut best = (0, f32::NEG_INFINITY);
            let mut scores = [(0, 0.0); TOP_K];
            for ((candidate, unary), dest) in candidates.into_iter().zip(&mut scores) {
                let successor = &next[candidate * RANK..][..RANK];
                let transition: f32 = condition
                    .iter()
                    .zip(successor)
                    .map(|(&c, &s)| c * decode_bf16(s))
                    .sum();
                let score = unary + transition;
                *dest = (candidate, score);
                if score > best.1 {
                    best = (candidate, score);
                }
            }
            ensure!(
                best.1.is_finite(),
                "Draft selector produced no finite score"
            );
            if tree {
                paths.record(row, best, &scores);
            }
            previous = best.0;
            result.push(previous as u32);
        }
        let plan = if tree {
            paths.apply(&mut result)
        } else {
            Plan::default()
        };
        Ok((result, plan))
    }
}

fn rms(
    gpu: &Gpu,
    encoder: &ComputeCommandEncoderRef,
    input: &Buffer,
    weight: &Buffer,
    output: &Buffer,
    n: usize,
) {
    gpu.run(
        encoder,
        "rms",
        &[input, weight, output],
        [D, 1, 0, 0],
        (n, 1, 256),
    );
}

fn bf16_mm(
    gpu: &Gpu,
    encoder: &ComputeCommandEncoderRef,
    buffers: [&Buffer; 3],
    m: usize,
    n: usize,
) {
    gpu.run(
        encoder,
        "draft_bf16_mm",
        &buffers,
        [D, m, n, 0],
        (m / 32, n.div_ceil(16), 128),
    );
}

fn decode_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn top_k(scores: &[f32]) -> [(usize, f32); TOP_K] {
    const LANES: usize = 16;
    let mut best = [(0, f32::NEG_INFINITY); TOP_K];
    let insert = |best: &mut [(usize, f32); TOP_K], id, score| {
        if score > best[TOP_K - 1].1 {
            let index = best.partition_point(|&(_, value)| value >= score);
            best.copy_within(index..TOP_K - 1, index + 1);
            best[index] = (id, score);
        }
    };

    let (blocks, tail) = scores.as_chunks::<LANES>();
    for (block, values) in blocks.iter().enumerate() {
        let threshold = best[TOP_K - 1].1;
        // A non-short-circuit comparison lets LLVM vectorize the whole block.
        // The cutoff only increases. Insert survivors in token order for ties.
        let mut candidate = false;
        for &score in values {
            candidate |= score > threshold;
        }
        if candidate {
            for (lane, &score) in values.iter().enumerate() {
                insert(&mut best, block * LANES + lane, score);
            }
        }
    }
    for (lane, &score) in tail.iter().enumerate() {
        insert(&mut best, blocks.len() * LANES + lane, score);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_projection_matches_cpu() -> Result<()> {
        const K: usize = 64;
        const M: usize = 32;
        const N: usize = 17;
        let gpu = Gpu::new()?;
        let weights = gpu.alloc(K * M * 2);
        let input = gpu.alloc(K * N * 4);
        let output = gpu.alloc(M * N * 4);
        let w = unsafe { std::slice::from_raw_parts_mut(weights.contents().cast::<u16>(), K * M) };
        let x = unsafe { std::slice::from_raw_parts_mut(input.contents().cast::<f32>(), K * N) };
        for (i, value) in w.iter_mut().enumerate() {
            let weight = ((i * 37 % 43) as f32 - 21.0) / 32.0;
            *value = (weight.to_bits() >> 16) as u16;
        }
        for (i, value) in x.iter_mut().enumerate() {
            *value = ((i * 23 % 47) as f32 - 23.0) / 32.0;
        }
        let command = gpu.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        gpu.run(
            encoder,
            "draft_bf16_mm",
            &[&weights, &input, &output],
            [K, M, N, 0],
            (M / 32, N.div_ceil(16), 128),
        );
        encoder.end_encoding();
        Gpu::finish(command)?;
        let y = unsafe { std::slice::from_raw_parts(output.contents().cast::<f32>(), M * N) };
        for n in 0..N {
            for m in 0..M {
                let expected: f32 = x[n * K..][..K]
                    .iter()
                    .zip(&w[m * K..][..K])
                    .map(|(&xi, &wi)| xi * decode_bf16(wi))
                    .sum();
                assert!((y[n * M + m] - expected).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn metal_shortlist_matches_cpu_order() -> Result<()> {
        let gpu = Gpu::new()?;
        let rows = 5;
        let logits = gpu.alloc((rows + 1) * VOC * 4);
        let tiles = gpu.alloc(rows * VOC.div_ceil(512) * TOP_K * 8);
        let top = gpu.alloc(rows * TOP_K * 8);
        let input = unsafe {
            std::slice::from_raw_parts_mut(logits.contents().cast::<f32>(), (rows + 1) * VOC)
        };
        input.fill(f32::NEG_INFINITY);
        input[..VOC].fill(f32::INFINITY);
        for i in 0..VOC {
            input[VOC + i] = ((i * 73) % 5147) as f32 - 2048.;
            input[2 * VOC + i] = if i % 2 == 0 { -0.0 } else { 0.0 };
            input[3 * VOC + i] = f32::NAN;
        }
        input[4 * VOC - 1] = 1.;
        input[4 * VOC] = f32::INFINITY;
        input[5 * VOC - 22..5 * VOC].fill(99.);
        let expected: Vec<_> = input[VOC..]
            .as_chunks::<VOC>()
            .0
            .iter()
            .flat_map(|row| top_k(row))
            .map(|(id, x)| [id as u32, x.to_bits()])
            .collect();
        let c = gpu.queue.new_command_buffer();
        let e = c.new_compute_command_encoder();
        gpu.run(
            e,
            "draft_top16_tiles",
            &[&logits, &tiles],
            [0; 4],
            (VOC.div_ceil(2048), rows, 128),
        );
        gpu.run(
            e,
            "draft_top16_merge",
            &[&logits, &tiles, &top],
            [0; 4],
            (1, rows, 512),
        );
        e.end_encoding();
        Gpu::finish(c)?;
        let got =
            unsafe { std::slice::from_raw_parts(top.contents().cast::<[u32; 2]>(), rows * TOP_K) };
        assert_eq!(got, expected);
        Ok(())
    }

    #[test]
    fn block_scan_matches_stable_sort() {
        for len in 64..96 {
            let mut scores: Vec<f32> = (0..len).map(|i| ((i * 37) % 13) as f32).collect();
            scores[16..32].fill(-100.);
            scores[32] = f32::NAN;
            scores[48] = f32::INFINITY;
            scores[len - 1] = 20.;
            let mut expected: Vec<_> = scores
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, value)| !value.is_nan())
                .collect();
            expected.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            assert_eq!(top_k(&scores), expected[..TOP_K]);
        }
    }

    #[test]
    fn top_scores_preserve_order_on_ties() {
        let mut scores = [0.0; 24];
        scores[21] = 3.0;
        scores[23] = 3.0;
        scores[22] = 2.0;
        let best = top_k(&scores);
        assert_eq!(&best[..4], &[(21, 3.0), (23, 3.0), (22, 2.0), (0, 0.0)]);
    }
}
