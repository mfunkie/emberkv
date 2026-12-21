//! A proposal tile contains one anchor, a linear path and up to three
//! alternate leaves. Only target predictions can commit any of these rows.

const ROWS: usize = 8;
const MAX_LEAVES: usize = 3;

#[derive(Default, Debug, Clone, Copy)]
pub struct Plan {
    gaps: usize,
    leaves: usize,
}

impl Plan {
    pub fn from_gpu([gaps, leaves, invalid]: [u32; 3], n: usize) -> anyhow::Result<Self> {
        let (gaps, leaves) = (gaps as usize, leaves as usize);
        anyhow::ensure!(invalid == 0, "Draft selector produced invalid scores");
        anyhow::ensure!(
            leaves <= MAX_LEAVES && (leaves == 0 || n == ROWS),
            "Invalid leaf count"
        );
        let end = ROWS - leaves;
        anyhow::ensure!(
            gaps >> (3 * ROWS) == 0
                && (gaps & ((1 << (3 * end)) - 1)) == 0
                && (end..ROWS).all(|row| {
                    let gap = (gaps >> (3 * row)) & 7;
                    gap > 0 && gap < row && row - gap <= end
                }),
            "Invalid draft path"
        );
        Ok(Self { gaps, leaves })
    }

    // Three bits per physical row encode its distance from the logical
    // position. Zero is a linear path and works for all batch sizes.
    pub fn gaps(self) -> usize {
        self.gaps
    }

    pub fn leaves(self) -> usize {
        self.leaves
    }

    pub fn resolve(self, batch: &[u32], target: &[u32]) -> (usize, Option<usize>) {
        let end = batch.len() - self.leaves;
        let matches = crate::matching(&batch[1..end], target);
        let leaf = (end..batch.len()).find(|&row| {
            let depth = row - ((self.gaps >> (3 * row)) & 7);
            depth == matches + 1 && batch[row] == target[matches]
        });
        (matches + usize::from(leaf.is_some()), leaf)
    }
}

#[derive(Default)]
pub struct Candidates {
    primary: [f32; ROWS],
    alternatives: Vec<(f32, usize, u32)>,
}

impl Candidates {
    // Rank paths by the product of conditional probabilities over the
    // selector shortlist. The probabilities never affect target logits.
    pub fn record(&mut self, depth: usize, best: (usize, f32), scores: &[(usize, f32)]) {
        let mass: f32 = scores
            .iter()
            .filter(|(_, s)| s.is_finite())
            .map(|(_, s)| (s - best.1).exp())
            .sum();
        let prefix = if depth == 1 {
            1.0
        } else {
            self.primary[depth - 1]
        };
        self.primary[depth] = prefix / mass;
        for &(token, score) in scores {
            if token != best.0 && score.is_finite() {
                self.alternatives.push((
                    self.primary[depth] * (score - best.1).exp(),
                    depth,
                    token as u32,
                ));
            }
        }
    }

    pub fn apply(mut self, proposals: &mut [u32]) -> Plan {
        assert_eq!(proposals.len(), ROWS - 1);
        self.alternatives.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut plan = Plan::default();
        let mut deepest = 0;
        for (probability, depth, token) in self.alternatives.into_iter().take(MAX_LEAVES) {
            let row = ROWS - 1 - plan.leaves;
            // Never remove a previous leaf's parent or a more probable row.
            deepest = deepest.max(depth);
            if deepest >= row || probability <= self.primary[row] {
                break;
            }
            proposals[row - 1] = token;
            plan.gaps |= (row - depth) << (3 * row);
            plan.leaves += 1;
        }
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_gpu_metadata_before_commit() {
        let good = (6 << 21) | (4 << 18);
        let valid = Plan::from_gpu([good, 2, 0], 8).unwrap();
        assert_eq!(valid.leaves(), 2);
        assert_eq!(valid.gaps(), good as usize);
        assert!(Plan::from_gpu([good, 2, 0], 7).is_err());
        assert!(Plan::from_gpu([0, 0, 1], 8).is_err());
        assert!(Plan::from_gpu([good, 0, 0], 8).is_err());
        assert!(Plan::from_gpu([0, 4, 0], 8).is_err());
        assert!(Plan::from_gpu([7 << 21, 1, 0], 8).is_err());
        assert!(Plan::from_gpu([(1 << 21) | (1 << 18) | (1 << 15), 3, 0], 8).is_err());
        assert!(Plan::from_gpu([0, 0, 0], 16).is_ok());
    }

    #[test]
    fn only_accept_a_leaf_at_the_first_mismatch() {
        let plan = Plan {
            gaps: (6 << 21) | (4 << 18),
            leaves: 2,
        };
        let batch = [9, 1, 2, 3, 4, 5, 20, 10];
        assert_eq!(plan.resolve(&batch, &[1, 2, 3, 4, 5, 20, 0, 0]), (5, None));
        assert_eq!(
            plan.resolve(&batch, &[1, 20, 3, 4, 5, 6, 7, 8]),
            (2, Some(6))
        );
        assert_eq!(
            plan.resolve(&batch, &[10, 20, 3, 4, 5, 6, 7, 8]),
            (1, Some(7))
        );
        assert_eq!(plan.resolve(&batch, &[20, 2, 3, 4, 5, 6, 7, 8]), (0, None));
    }

    #[test]
    fn protect_ancestors_and_ignore_invalid_alternatives() {
        let mut candidates = Candidates::default();
        let mut ids = [1; 7];
        for depth in 1..8 {
            let scores = [(1, 0.), (2, -0.1), (3, f32::NAN), (4, f32::NEG_INFINITY)];
            candidates.record(depth, scores[0], &scores);
        }
        let plan = candidates.apply(&mut ids);
        assert_eq!(plan.leaves(), 3);
        assert_eq!(ids, [1, 1, 1, 1, 2, 2, 2]);
        assert_eq!(plan.gaps(), (6 << 21) | (4 << 18) | (2 << 15));
    }

    #[test]
    fn confident_path_keeps_all_rows() {
        let mut candidates = Candidates::default();
        let mut ids = [1; 7];
        for depth in 1..8 {
            candidates.record(depth, (1, 0.), &[(1, 0.), (2, -10.)]);
        }
        assert_eq!(candidates.apply(&mut ids).gaps(), 0);
        assert_eq!(ids, [1; 7]);
    }

    #[test]
    #[ignore = "requires both Glimmer GGUF files and about 20 GB of Metal memory"]
    fn committed_leaf_matches_linear_cache() -> anyhow::Result<()> {
        use crate::gpu::Model;
        use std::path::Path;
        // Start with an empty (zero-filled) synthetic prefix just before the
        // ring wraps. Compare all 57 layers with a linear pass of equal width.
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut model = Model::new(
            &root.join(crate::WEIGHTS),
            8192,
            Some(&root.join(crate::DRAFT_PATH)),
        )?;
        const POS: usize = 4093;
        const DEPTH: usize = 2;
        let snapshot = |model: &Model| {
            let mut state = Vec::new();
            let mut collect = |buf: &metal::Buffer, bytes: usize| {
                let off = (POS + DEPTH) * bytes;
                assert!(off + bytes <= buf.length() as usize);
                // No outstanding commands. All buffers use shared storage.
                let row = unsafe {
                    std::slice::from_raw_parts(buf.contents().cast::<u8>().add(off), bytes)
                };
                state.extend_from_slice(row);
            };
            for l in &model.layers {
                collect(&l.key, 512);
                collect(&l.val, 512);
            }
            for l in &model.draft.as_ref().unwrap().layers {
                collect(&l.key, 2048);
                collect(&l.val, 2048);
            }
            state
        };
        let mut tokens = [101, 231, 56, 7, 15, 74, 832, 913];
        let plan = Plan {
            gaps: (7 - DEPTH) << 21,
            leaves: 1,
        };
        let predicted = model.forward(&tokens, POS, 8, None, plan)?[7];
        model.commit_leaf(POS + 7, POS + DEPTH)?;
        let actual = snapshot(&model);
        let propose = |model: &Model| {
            model
                .draft
                .as_ref()
                .unwrap()
                .propose(model, POS + DEPTH + 1, predicted, 7, false)
        };
        let proposals = propose(&model)?.0;
        let next = model.eval(&[predicted], POS + DEPTH + 1, 1)?;
        tokens.swap(DEPTH, 7);
        assert_eq!(model.eval(&tokens, POS, 8)?[DEPTH], predicted);
        let expected = snapshot(&model);
        assert_eq!(
            actual.iter().zip(expected.iter()).position(|(a, b)| a != b),
            None,
            "cache byte mismatch"
        );
        assert_eq!(propose(&model)?.0, proposals);
        assert_eq!(model.eval(&[predicted], POS + DEPTH + 1, 1)?, next);

        // Compare the CPU selector and the single-command path across the
        // ring boundary. Reset the same physical tile for each comparison.
        for (width, tree) in [(1, false), (7, true), (7, false), (15, false)] {
            let anchor = 101;
            let (cpu_ids, cpu_plan) = model
                .draft
                .as_ref()
                .unwrap()
                .propose(&model, POS, anchor, width, tree)?;
            let mut batch = vec![anchor];
            batch.extend(cpu_ids);
            let reference = model.forward(&batch, POS, batch.len(), None, cpu_plan)?;
            let mut accelerated = vec![anchor];
            let (gpu_plan, verified) =
                model.verify_draft(&mut accelerated, POS, width, tree, &mut Default::default())?;
            assert_eq!(batch, accelerated);
            assert_eq!(cpu_plan.gaps(), gpu_plan.gaps());
            assert_eq!(cpu_plan.leaves(), gpu_plan.leaves());
            assert_eq!(reference, verified);
        }
        Ok(())
    }
}
