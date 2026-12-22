use super::*;

const BATCH_SIZES: [usize; 6] = [1, 7, 8, 9, 17, BATCH];

fn sample(i: usize, seed: u32) -> f32 {
    let bits = (i as u32)
        .wrapping_add(seed)
        .wrapping_mul(0x9e37_79b9)
        .rotate_left(13);
    ((bits >> 16) as f32 - 32768.) / 32768.
}

fn init_f32(buffer: &Buffer, len: usize, init: impl Fn(usize) -> f32) {
    let values = unsafe { std::slice::from_raw_parts_mut(buffer.contents().cast::<f32>(), len) };
    for (i, value) in values.iter_mut().enumerate() {
        *value = init(i);
    }
}

fn read_f32(buffer: &Buffer, len: usize) -> &[f32] {
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), len) }
}

fn read_half4(buffer: &Buffer, len: usize) -> &[[u16; 4]] {
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<[u16; 4]>(), len / 4) }
}

fn clear_half(buffer: &Buffer, len: usize) {
    let values = unsafe { std::slice::from_raw_parts_mut(buffer.contents().cast::<u16>(), len) };
    values.fill(0x7e00);
}

// The packed kernels can leave padded lanes untouched. Matrix columns
// are independent and the projection writes only the active token rows.
fn compare_active(actual: &Buffer, expected: &Buffer, width: usize, n: usize) {
    let len = packed_rows(n) * width;
    for (i, (a, b)) in read_half4(actual, len)
        .iter()
        .zip(read_half4(expected, len))
        .enumerate()
    {
        if i / (2 * width) * 8 + i % 8 < n {
            assert_eq!(a, b, "N={n} tile element {i}");
        }
    }
}

fn pack_reference(
    gpu: &Gpu,
    encoder: &ComputeCommandEncoderRef,
    input: &Buffer,
    output: &Buffer,
    width: usize,
    n: usize,
) {
    gpu.run(
        encoder,
        "q4k_pack",
        &[input, output],
        [width, 0, n, 0],
        (width / 128, packed_rows(n) / 8, 256),
    );
}

#[test]
fn residual_pack_matches_two_norms_and_pack() -> Result<()> {
    let gpu = Gpu::new()?;
    let branch = gpu.alloc(BATCH * D * 4);
    let post = gpu.alloc(D * 4);
    let next = gpu.alloc(D * 4);
    let actual_hidden = gpu.alloc(BATCH * D * 4);
    let expected_hidden = gpu.alloc(BATCH * D * 4);
    let normalized = gpu.alloc(BATCH * D * 4);
    let expected_packed = gpu.alloc(BATCH * D * 2);
    init_f32(&branch, BATCH * D, |i| 0.003 * sample(i, 5));
    init_f32(&post, D, |i| 0.8 + 0.2 * sample(i, 265));
    init_f32(&next, D, |i| 1. + 0.15 * sample(i, 821));

    for n in BATCH_SIZES {
        objc::rc::autoreleasepool(|| -> Result<()> {
            let hidden = |i| sample(i, 1109) * (0.2 + 0.01 * (i / D % 13) as f32);
            init_f32(&actual_hidden, n * D, hidden);
            init_f32(&expected_hidden, n * D, hidden);
            let packed_elements = packed_rows(n) * D;
            clear_half(&gpu.packed, packed_elements);
            let command = gpu.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            gpu.residual_pack(encoder, [&branch, &post, &actual_hidden, &next], n);
            gpu.run(
                encoder,
                "rms",
                &[&branch, &post, &expected_hidden],
                [D, 2, 0, 0],
                (n, 1, 256),
            );
            gpu.run(
                encoder,
                "rms",
                &[&expected_hidden, &next, &normalized],
                [D, 1, 0, 0],
                (n, 1, 256),
            );
            pack_reference(&gpu, encoder, &normalized, &expected_packed, D, n);
            encoder.end_encoding();
            Gpu::finish(command)?;
            for (i, (a, b)) in read_f32(&actual_hidden, n * D)
                .iter()
                .zip(read_f32(&expected_hidden, n * D))
                .enumerate()
            {
                assert_eq!(a, b, "N={n} residual {i}");
            }
            compare_active(&gpu.packed, &expected_packed, D, n);
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn swiglu_pack_matches_swiglu_then_pack() -> Result<()> {
    let gpu = Gpu::new()?;
    let gate = gpu.alloc(BATCH * FF * 4);
    let reference_gate = gpu.alloc(BATCH * FF * 4);
    let up = gpu.alloc(BATCH * FF * 4);
    let expected = gpu.alloc(BATCH * FF * 2);
    init_f32(&gate, BATCH * FF, |i| 4. * sample(i, 31));
    init_f32(&up, BATCH * FF, |i| sample(i, 197));

    for n in BATCH_SIZES {
        objc::rc::autoreleasepool(|| -> Result<()> {
            init_f32(&reference_gate, n * FF, |i| 4. * sample(i, 31));
            let packed_elements = packed_rows(n) * FF;
            clear_half(&gpu.packed, packed_elements);
            let command = gpu.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            gpu.run(
                encoder,
                "swiglu_pack",
                &[&gate, &up, &gpu.packed],
                [FF, 0, n, 0],
                (FF / 128, packed_rows(n) / 8, 256),
            );
            gpu.run(
                encoder,
                "swiglu",
                &[&reference_gate, &up],
                [n * FF, 0, 0, 0],
                (n * FF / 256, 1, 256),
            );
            pack_reference(&gpu, encoder, &reference_gate, &expected, FF, n);
            encoder.end_encoding();
            Gpu::finish(command)?;
            compare_active(&gpu.packed, &expected, FF, n);
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn packed_attention_matches_separate_pack() -> Result<()> {
    let gpu = Gpu::new()?;
    const HEADS: usize = 32;
    const WIDTH: usize = HEADS * 128;
    let query = gpu.alloc(BATCH * WIDTH * 4);
    let gate = gpu.alloc(BATCH * WIDTH * 4);
    let routes = gpu.alloc(8 * 4);
    init_f32(&routes, 8, |_| 0.0);
    let attention = gpu.alloc(BATCH * WIDTH * 4);
    let expected = gpu.alloc(BATCH * WIDTH * 2);
    let key = gpu.alloc(BATCH * 512);
    let value = gpu.alloc(BATCH * 512);
    init_f32(&query, BATCH * WIDTH, |i| sample(i, 23));
    init_f32(&gate, BATCH * WIDTH, |i| sample(i, 439));
    for (buf, seed) in [(&key, 7), (&value, 157)] {
        // Finite positive and negative half values in a shared buffer.
        let elements =
            unsafe { std::slice::from_raw_parts_mut(buf.contents().cast::<u16>(), BATCH * 256) };
        for (i, x) in elements.iter_mut().enumerate() {
            *x = (0x3000 + (i * seed % 2048) as u16) | if i % 3 == 0 { 0x8000 } else { 0 };
        }
    }
    for n in BATCH_SIZES {
        let len = packed_rows(n) * WIDTH;
        clear_half(&gpu.packed, len);
        let cmd = gpu.queue.new_command_buffer();
        let e = cmd.new_compute_command_encoder();
        for (dst, flags) in [(&attention, 1), (&gpu.packed, 1 | (1 << 31))] {
            gpu.run(
                e,
                "glimmer_attention_pair",
                &[&query, &key, &value, &gate, dst, &routes],
                [n, 0, 0, flags],
                (HEADS / 2, n, 256),
            );
        }
        pack_reference(&gpu, e, &attention, &expected, WIDTH, n);
        e.end_encoding();
        Gpu::finish(cmd)?;
        compare_active(&gpu.packed, &expected, WIDTH, n);
    }
    Ok(())
}

/// Compare the matrix kernel with a scalar softmax in FP64. Cover the global
/// and sliding windows, the ring wrap, partial tiles and branch routes.
#[test]
fn tiled_attention_matches_scalar() -> Result<()> {
    let gpu = Gpu::new()?;
    let q = gpu.alloc(BATCH * 4096 * 4);
    let gate = gpu.alloc(BATCH * 4096 * 4);
    let routes = gpu.alloc(64);
    init_f32(&q, BATCH * 4096, |i| sample(i, 3) * 3.);
    init_f32(&gate, BATCH * 4096, |i| sample(i, 5) * 4.);
    let rows = 60_016;
    let (key, val) = (gpu.alloc(rows * 512), gpu.alloc(rows * 512));
    // Every exact multiple of 1/128 below 8 has an FP16 representation.
    let half = |i: usize, seed| (sample(i, seed) * 2. * 128.).round() / 128.;
    for (buffer, seed) in [(&key, 11), (&val, 13)] {
        let dst =
            unsafe { std::slice::from_raw_parts_mut(buffer.contents().cast::<u16>(), rows * 256) };
        for (i, x) in dst.iter_mut().enumerate() {
            *x = half_bits(half(i, seed));
        }
    }
    let tree = [0u32, 0, 1, 1, 10, 82, 11, 91];
    for (n, pos, window, tree) in [
        (8, 600, 0, [0; 8]),
        (8, 603, 0, tree),
        (5, 5100, 0, [0; 8]),
        (8, 5190, 2048, tree),
        (8, 4092, 2048, tree),
        (8, 2043, 2048, [0; 8]),
        (21, 2040, 2048, [0; 8]),
        (128, 700, 0, [0; 8]),
        (37, 4080, 2048, [0; 8]),
        // Deep enough for the finest split of the keys.
        (8, 60_003, 0, tree),
    ] {
        unsafe { routes.contents().cast::<[u32; 8]>().write(tree) };
        unsafe { std::ptr::write_bytes(gpu.packed.contents().cast::<u8>(), 0x7b, BATCH * 8192) };
        let c = gpu.queue.new_command_buffer();
        let e = gpu.pass(c);
        gpu.attention_tiles(e, [&q, &key, &val, &gate, &routes], [n, pos, window]);
        e.end_encoding();
        Gpu::finish(c)?;
        let out = unsafe {
            std::slice::from_raw_parts(gpu.packed.contents().cast::<u16>(), BATCH * 4096)
        };
        for row in 0..n.next_multiple_of(8) {
            let route = tree[row % 8];
            let depth = row - (route & 7) as usize;
            let end = pos + depth + 1;
            let start = if window > 0 {
                end.saturating_sub(window)
            } else {
                0
            };
            for head in [0, 7, 16, 31] {
                let index = |dim: usize| {
                    let d = dim % 32;
                    // Inverse of the q4k_pack layout: half4 holds c, c+1, c+4, c+5.
                    let r = (d / 8) * 2 + (d % 4) / 2;
                    let slot = (d % 2) + (d % 8 / 4) * 2;
                    ((row / 8 * 8192 + (head * 4 + dim / 32) * 64 + r * 8 + row % 8) * 4) + slot
                };
                if row >= n {
                    assert!(
                        (0..128).all(|d| out[index(d)] == 0x7b7b),
                        "wrote unused row {row}"
                    );
                    continue;
                }
                let scores: Vec<(usize, f64)> = (start..end)
                    .map(|logical| {
                        let back = (end - 1 - logical).min(7);
                        let physical = logical + ((route >> (3 * back)) & 7) as usize;
                        let slot = if window > 0 {
                            physical % 4096
                        } else {
                            physical
                        };
                        let at = (slot * 2 + head / 16) * 128;
                        let dot: f64 = (0..128)
                            .map(|d| {
                                f64::from(sample((row * 32 + head) * 128 + d, 3) * 3.)
                                    * f64::from(half(at + d, 11))
                            })
                            .sum();
                        (at, dot / 128f64.sqrt())
                    })
                    .collect();
                let top = scores.iter().fold(f64::MIN, |a, s| a.max(s.1));
                let total: f64 = scores.iter().map(|s| (s.1 - top).exp()).sum();
                for dim in (0..128).step_by(5) {
                    let mean: f64 = scores
                        .iter()
                        .map(|&(at, s)| (s - top).exp() * f64::from(half(at + dim, 13)))
                        .sum::<f64>()
                        / total;
                    let g = f64::from(sample((row * 32 + head) * 128 + dim, 5) * 4.);
                    let expected = mean / (1. + (-g).exp());
                    let got = f64::from(half_value(out[index(dim)]));
                    assert!(
                        (got - expected).abs() < 2e-3,
                        "n {n} pos {pos} window {window} row {row} head {head} dim {dim}: {got} vs {expected}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// Rows must match bit for bit wherever a pass starts. Otherwise the length
/// of the last accepted draft could change a close token choice.
#[test]
fn tiled_attention_ignores_tile_alignment() -> Result<()> {
    let gpu = Gpu::new()?;
    let bytes = BATCH * 4096 * 4;
    let [q, gate, shifted_q, shifted_gate] = [0; 4].map(|_| gpu.alloc(bytes));
    let routes = gpu.alloc(64);
    unsafe { std::ptr::write_bytes(routes.contents().cast::<u8>(), 0, 64) };
    init_f32(&q, BATCH * 4096, |i| sample(i, 3) * 3.);
    init_f32(&gate, BATCH * 4096, |i| sample(i, 5) * 4.);
    let rows = 40_000;
    let (key, val) = (gpu.alloc(rows * 512), gpu.alloc(rows * 512));
    for (buffer, seed) in [(&key, 11), (&val, 13)] {
        let dst =
            unsafe { std::slice::from_raw_parts_mut(buffer.contents().cast::<u16>(), rows * 256) };
        for (i, x) in dst.iter_mut().enumerate() {
            *x = half_bits((sample(i, seed) * 2. * 128.).round() / 128.);
        }
    }
    let run = |q: &Buffer, gate: &Buffer, pos, n, window| -> Result<Vec<[u16; 4]>> {
        let c = gpu.queue.new_command_buffer();
        let e = gpu.pass(c);
        gpu.attention_tiles(e, [q, &key, &val, gate, &routes], [n, pos, window]);
        e.end_encoding();
        Gpu::finish(c)?;
        let packed = gpu.packed.contents().cast::<[u16; 4]>();
        let packed = unsafe { std::slice::from_raw_parts(packed, 4 * 8192) };
        Ok(packed.to_vec())
    };
    for (pos, window) in [(700, 0), (4090, 2048), (2045, 2048), (38_000, 0)] {
        let expected = run(&q, &gate, pos, 32, window)?;
        for shift in 1..8 {
            for (from, to) in [(&q, &shifted_q), (&gate, &shifted_gate)] {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        from.contents().cast::<f32>().add(shift * 4096),
                        to.contents().cast::<f32>(),
                        8 * 4096,
                    )
                };
            }
            let got = run(&shifted_q, &shifted_gate, pos + shift, 8, window)?;
            for row in 0..8 {
                let source = row + shift;
                assert!(
                    (0..1024)
                        .all(|i| got[i * 8 + row]
                            == expected[source / 8 * 8192 + i * 8 + source % 8]),
                    "pos {pos} window {window} shift {shift} row {row}"
                );
            }
        }
    }
    Ok(())
}

fn half_bits(x: f32) -> u16 {
    if x == 0. {
        return 0;
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 23) & 255) as i32 - 112;
    assert!((1..31).contains(&exponent));
    ((bits >> 16) & 0x8000) as u16 | (exponent as u16) << 10 | ((bits >> 13) & 1023) as u16
}

fn half_value(bits: u16) -> f32 {
    let magnitude = match (bits >> 10) & 31 {
        0 => f32::from(bits & 1023) * 2f32.powi(-24),
        e => (1. + f32::from(bits & 1023) / 1024.) * 2f32.powi(i32::from(e) - 15),
    };
    if bits >> 15 == 1 {
        -magnitude
    } else {
        magnitude
    }
}

/// GPU time for attention over N tokens at POS, without model weights.
#[test]
#[ignore = "timing only"]
fn attention_timing() -> Result<()> {
    let gpu = Gpu::new()?;
    let get = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let (n, pos, window) = (get("N", 8), get("POS", 32768), get("WINDOW", 0));
    let q = gpu.alloc(BATCH * 4096 * 4);
    let gate = gpu.alloc(BATCH * 4096 * 4);
    let routes = gpu.alloc(64);
    let rows = if window > 0 { 4096 } else { pos + n };
    let (key, val) = (gpu.alloc(rows * 512), gpu.alloc(rows * 512));
    for variant in std::env::var("VARIANTS")
        .unwrap_or("10,0".into())
        .split(',')
    {
        VARIANT.set(variant.parse()?);
        let mut best = f64::MAX;
        for _ in 0..12 {
            let c = gpu.queue.new_command_buffer();
            let e = gpu.pass(c);
            for _ in 0..4 {
                if Gpu::tiled_attention(pos + n, window) {
                    gpu.attention_tiles(e, [&q, &key, &val, &gate, &routes], [n, pos, window]);
                } else {
                    gpu.run(
                        e,
                        "glimmer_attention_pair",
                        &[&q, &key, &val, &gate, &gpu.packed, &routes],
                        [n, pos, window, 1 | (1 << 31)],
                        (16, n, 256),
                    );
                }
            }
            e.end_encoding();
            Gpu::finish(c)?;
            let span: f64 = unsafe {
                let start: f64 = msg_send![c, GPUStartTime];
                let end: f64 = msg_send![c, GPUEndTime];
                end - start
            };
            best = best.min(span * 250.);
        }
        println!("n {n} pos {pos} window {window} variant {variant}: {best:.3} ms per layer");
    }
    for name in ["glimmer_attention_tile", "glimmer_attention_pair"] {
        println!(
            "{name}: max threads {}",
            gpu.pipes[name].max_total_threads_per_threadgroup()
        );
    }
    Ok(())
}
