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
