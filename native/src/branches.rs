//! Each row describes its path back to the anchor. A three-bit field holds
//! the physical row minus the logical depth for that token. Low bits refer
//! to the row itself, then its parent and so on. Linear paths are all zero.
use anyhow::{ensure, Result};

pub const ROWS: usize = 8;
pub const WORDS: usize = ROWS + 1;
// The predecessor transition is more informative than the standalone
// logit on this checkpoint. These weights never affect target logits.
pub const UNARY_WEIGHT: f32 = 0.75;
pub const SCORE_SCALE: f32 = 0.95;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub routes: [u32; ROWS],
}

impl Plan {
    pub fn from_gpu(words: [u32; WORDS], n: usize) -> Result<Self> {
        ensure!(words[ROWS] == 0, "Draft selector produced invalid scores");
        let mut plan = Self::default();
        plan.routes.copy_from_slice(&words[..ROWS]);
        ensure!(plan.routes[0] == 0, "Invalid draft anchor");
        ensure!(n == ROWS || plan == Self::default(), "Invalid draft width");
        for row in 1..ROWS {
            let route = plan.routes[row];
            let gap = route & 7;
            let parent_gap = (route >> 3) & 7;
            ensure!(gap < row as u32 && gap >= parent_gap, "Invalid draft depth");
            ensure!(
                plan.routes[plan.parent(row)] == route >> 3,
                "Invalid draft ancestors"
            );
        }
        Ok(plan)
    }

    fn parent(self, row: usize) -> usize {
        let route = self.routes[row] as usize;
        row - 1 + ((route >> 3) & 7) - (route & 7)
    }

    fn alternate(self, row: usize) -> bool {
        let parent = self.parent(row);
        (parent + 1..row).any(|i| self.parent(i) == parent)
    }

    pub fn alternates(self) -> usize {
        (1..ROWS).filter(|&i| self.alternate(i)).count()
    }

    // Parent rows always precede children. Compact accepted rows in ascending
    // order, so a write cannot destroy a later source. Leave the next greedy
    // prediction after the accepted prefix, exactly as in a linear pass.
    pub fn resolve(
        self,
        batch: &mut [u32],
        target: &mut [u32],
        mut move_cache: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<(usize, usize)> {
        if self == Self::default() {
            return Ok((crate::matching(&batch[1..], target), 0));
        }
        let (mut parent, mut hits, mut rescues) = (0, 0, 0);
        for row in 1..ROWS {
            if self.parent(row) != parent || batch[row] != target[hits] {
                continue;
            }
            rescues += usize::from(self.alternate(row));
            hits += 1;
            if row != hits {
                move_cache(row, hits)?;
                batch[hits] = batch[row];
                target[hits] = target[row];
            }
            parent = row;
        }
        Ok((hits, rescues))
    }
}

// CPU reference for draft_path. Only the draft distribution is softened.
// Every root-to-row probability is its parent's mass times a conditional
// probability. It cannot exceed the parent's mass, so best-first expansion
// gives a prefix-closed tree in exactly seven additions.
pub fn select(
    anchor: usize,
    count: usize,
    tree: bool,
    mut scores: impl FnMut(usize, usize) -> [(usize, f32); 16],
) -> Result<(Vec<u32>, Plan)> {
    let mut plan = Plan::default();
    let mut ids = Vec::with_capacity(count);
    let mut frontier = Vec::with_capacity(if tree { ROWS * 16 } else { 0 });
    let (mut parent, mut previous, mut prefix) = (0, anchor, 1.0f32);
    for row in 1..=count {
        let depth = if tree {
            parent - (plan.routes[parent] & 7) as usize + 1
        } else {
            row
        };
        let candidates = scores(depth, previous);
        let mut best = (0, f32::NEG_INFINITY);
        for &(id, score) in &candidates {
            if score > best.1 {
                best = (id, score);
            }
        }
        ensure!(
            best.1.is_finite(),
            "Draft selector produced no finite score"
        );
        if !tree {
            previous = best.0;
            ids.push(previous as u32);
            continue;
        }
        let mass = candidates.map(|(_, s)| {
            if s.is_finite() {
                ((s - best.1) * SCORE_SCALE).exp()
            } else {
                0.
            }
        });
        let scale = prefix / mass.iter().sum::<f32>();
        for ((id, _), p) in candidates.into_iter().zip(mass) {
            if p > 0.0 {
                frontier.push((scale * p, parent, id));
            }
        }
        // Strict comparison retains the earliest parent and shortlist rank.
        let mut winner = 0;
        for i in 1..frontier.len() {
            if frontier[i].0 > frontier[winner].0 {
                winner = i;
            }
        }
        let (score, source, token) = frontier.remove(winner);
        let gap = row - source - 1 + (plan.routes[source] & 7) as usize;
        plan.routes[row] = (plan.routes[source] << 3) | gap as u32;
        ids.push(token as u32);
        (parent, previous, prefix) = (row, token, score);
    }
    Ok((ids, plan))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_routes_before_commit() {
        let good = [0, 0, 1, 1, 10, 82, 11, 91, 0];
        let valid = Plan::from_gpu(good, 8).unwrap();
        assert_eq!(valid.parent(4), 2);
        assert_eq!(valid.parent(5), 4);
        assert!(Plan::from_gpu(good, 7).is_err());
        for (i, bad) in [(0, 1), (1, 1), (2, 8), (4, 2), (5, 17), (5, 18), (8, 1)] {
            let mut broken = good;
            broken[i] = bad;
            assert!(Plan::from_gpu(broken, 8).is_err(), "word {i}");
        }
        assert!(Plan::from_gpu([0; WORDS], 16).is_ok());
    }

    #[test]
    fn compact_only_verified_descendants() -> Result<()> {
        // Rows 1 and 2 are siblings. Row 3 continues 1. Rows 4 and 5
        // continue 2. The prediction from row 5 must end the accepted path.
        let plan = Plan::from_gpu([0, 0, 1, 1, 10, 82, 11, 91, 0], 8)?;
        let mut batch = [9, 1, 2, 3, 4, 5, 6, 7];
        let mut target = [2, 3, 4, 6, 5, 3, 7, 8];
        let mut copies = Vec::new();
        let accepted = plan.resolve(&mut batch, &mut target, |from, to| {
            copies.push((from, to));
            Ok(())
        })?;
        assert_eq!(accepted, (3, 1));
        assert_eq!(copies, [(2, 1), (4, 2), (5, 3)]);
        assert_eq!(batch[..4], [9, 2, 4, 5]);
        assert_eq!(target[..4], [2, 4, 5, 3]);
        Ok(())
    }

    #[test]
    fn verify_every_ordered_tree_against_its_paths() -> Result<()> {
        // Each row i can choose any of the i preceding parents (7! trees).
        for index in 0..5040 {
            let mut code = index;
            let mut parents = [0; ROWS];
            let mut depths = [0; ROWS];
            let mut words = [0; WORDS];
            for row in 1..ROWS {
                let parent = code % row;
                code /= row;
                parents[row] = parent;
                depths[row] = depths[parent] + 1;
                words[row] = (words[parent] << 3) | (row - depths[row]) as u32;
            }
            let plan = Plan::from_gpu(words, ROWS)?;
            for last in 0..ROWS {
                let mut target = [99; ROWS];
                let mut expected = vec![last as u32];
                let mut row = last;
                while row > 0 {
                    target[parents[row]] = row as u32;
                    row = parents[row];
                    expected.push(row as u32);
                }
                expected.reverse();
                let mut batch = std::array::from_fn::<_, ROWS, _>(|i| i as u32);
                let mut cache = batch;
                let (hits, _) = plan.resolve(&mut batch, &mut target, |from, to| {
                    cache[to] = cache[from];
                    Ok(())
                })?;
                assert_eq!(batch[..=hits], expected);
                assert_eq!(cache[..=hits], expected);
                assert_eq!(target[..hits], expected[1..]);
                assert_eq!(target[hits], 99);
            }
        }
        Ok(())
    }

    #[test]
    fn expand_the_best_remaining_prefix() -> Result<()> {
        let (ids, plan) = select(0, 7, true, |d, prev| {
            let mut c = [(0, f32::NEG_INFINITY); 16];
            c[0] = (prev * 10 + 1, 0.0);
            if d == 1 {
                c[1] = (2, 0.0);
            }
            c
        })?;
        assert_eq!(ids, [1, 2, 11, 21, 111, 211, 1111]);
        assert_eq!(plan.parent(4), 2);
        assert_eq!(plan.alternates(), 1);
        Ok(())
    }

    #[test]
    fn a_certain_path_stays_linear() -> Result<()> {
        let (_, plan) = select(4, 7, true, |_, _| {
            let mut c = [(0, f32::NAN); 16];
            c[0] = (1, 1.0);
            c[1] = (2, -100.);
            c
        })?;
        assert_eq!(plan, Plan::default());
        assert!(select(0, 7, true, |_, _| [(0, f32::NEG_INFINITY); 16]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires both Glimmer GGUF files and about 20 GB of Metal memory"]
    fn committed_branch_matches_linear_cache() -> anyhow::Result<()> {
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
        const DEPTH: usize = 3;
        let snapshot = |model: &Model| {
            let mut state = Vec::new();
            let mut collect = |buf: &metal::Buffer, bytes: usize| {
                for depth in 0..=DEPTH {
                    let rows = buf.length() as usize / bytes;
                    let off = (POS + depth) % rows * bytes;
                    assert!(off + bytes <= buf.length() as usize);
                    // No outstanding commands. All buffers use shared storage.
                    let row = unsafe {
                        std::slice::from_raw_parts(buf.contents().cast::<u8>().add(off), bytes)
                    };
                    state.extend_from_slice(row);
                }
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
        // Physical path 0 -> 2 -> 4 -> 5 crosses the ring boundary.
        let plan = Plan::from_gpu([0, 0, 1, 1, 10, 82, 11, 91, 0], 8)?;
        let predicted = model.forward(&tokens, POS, 8, None, plan)?[5];
        for (i, row) in [2, 4, 5].into_iter().enumerate() {
            model.commit_row(POS + row, POS + i + 1)?;
        }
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
        tokens = [101, 56, 15, 74, 231, 7, 832, 913];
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
            assert_eq!(cpu_plan, gpu_plan);
            assert_eq!(reference, verified);
        }
        Ok(())
    }
}
