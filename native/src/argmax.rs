use crate::gpu::{Gpu, BATCH, VOC};
use anyhow::{ensure, Result};
use metal::{Buffer, ComputeCommandEncoderRef};

const TILE: usize = 4096;
const TILES: usize = VOC.div_ceil(TILE);
const NEGATIVE_INFINITY: u32 = 0x007f_ffff;
const POSITIVE_INFINITY: u32 = 0xff80_0000;
const _: () = assert!(VOC.is_multiple_of(4));

pub struct Argmax {
    winners: Buffer,
}

impl Argmax {
    pub fn new(gpu: &Gpu) -> Self {
        Self {
            winners: gpu.alloc(BATCH * TILES * size_of::<[u32; 2]>()),
        }
    }

    pub fn encode(&self, gpu: &Gpu, e: &ComputeCommandEncoderRef, logits: &Buffer, rows: usize) {
        assert!(rows <= BATCH);
        if rows > 0 {
            gpu.run(
                e,
                "glimmer_argmax",
                &[logits, &self.winners],
                [VOC, TILES, 0, 0],
                (TILES, rows, 256),
            );
        }
    }

    pub fn read(&self, rows: usize) -> Result<Vec<u32>> {
        ensure!(rows <= BATCH, "Too many logit rows");
        // The caller waits for GPU completion before reading shared state.
        let winners = unsafe {
            std::slice::from_raw_parts(self.winners.contents().cast::<[u32; 2]>(), rows * TILES)
        };
        winners
            .as_chunks::<TILES>()
            .0
            .iter()
            .map(|tiles| {
                let mut score = 0;
                let mut token = u32::MAX;
                for &[key, index] in tiles {
                    if key > score || (key == score && index < token) {
                        score = key;
                        token = index;
                    }
                }
                ensure!(
                    score > NEGATIVE_INFINITY
                        && score < POSITIVE_INFINITY
                        && (token as usize) < VOC,
                    "Invalid logits"
                );
                Ok(token)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluate(gpu: &Gpu, values: &[f32]) -> Result<Vec<u32>> {
        assert!(values.len().is_multiple_of(VOC));
        let rows = values.len() / VOC;
        let logits = gpu.alloc(size_of_val(values));
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr(), logits.contents().cast(), values.len());
        }
        let argmax = Argmax::new(gpu);
        let command = gpu.queue.new_command_buffer();
        let encoder = command.new_compute_command_encoder();
        argmax.encode(gpu, encoder, &logits, rows);
        encoder.end_encoding();
        Gpu::finish(command)?;
        argmax.read(rows)
    }

    #[test]
    fn argmax_matches_cpu_with_ties_and_tail() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut scores = vec![-100.0; 4 * VOC];
        for (i, score) in scores[..VOC].iter_mut().enumerate() {
            *score = ((i * 17) % 257) as f32 - 128.0;
        }
        scores[VOC + TILE - 2] = 5.0;
        scores[VOC + TILE] = 5.0;
        scores[3 * VOC - 1] = 1.0;
        scores[3 * VOC + 1] = -0.0;
        scores[4 * VOC - 1] = 0.0;

        let expected = scores
            .as_chunks::<VOC>()
            .0
            .iter()
            .map(|row| {
                let mut best = 0;
                for (i, &score) in row.iter().enumerate() {
                    if score > row[best] {
                        best = i;
                    }
                }
                best as u32
            })
            .collect::<Vec<_>>();
        assert_eq!(evaluate(&gpu, &scores)?, expected);
        assert_eq!(expected[1..], [(TILE - 2) as u32, (VOC - 1) as u32, 1]);
        Ok(())
    }

    #[test]
    fn argmax_rejects_invalid_results() -> Result<()> {
        let gpu = Gpu::new()?;
        let mut scores = vec![f32::NEG_INFINITY; VOC];
        assert!(evaluate(&gpu, &scores).is_err());
        scores[VOC - 1] = 3.0;
        assert_eq!(evaluate(&gpu, &scores)?, [(VOC - 1) as u32]);
        scores[0] = f32::INFINITY;
        assert!(evaluate(&gpu, &scores).is_err());
        scores[0] = f32::from_bits(0xffc0_0000);
        assert!(evaluate(&gpu, &scores).is_err());
        Ok(())
    }
}
