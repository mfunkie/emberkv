//! Greedy selection can get caught in a loop: the same few tokens repeat until
//! the reply reaches its limit. Watch for exact repetition and leave the loop at the
//! point where the model is least sure of going on. Other replies are not changed.

const MAX_PERIOD: usize = 256;

pub struct Loops {
    tokens: Vec<u32>,
    // For each period, how many of the last tokens repeat the one that far back.
    runs: Vec<usize>,
    // The number of repeating tokens that counts as a loop.
    limit: usize,
    exit: Option<Exit>,
}

/// The first pass through the loop measures how clearly the model prefers to go
/// on at each step. The second leaves at the step with the smallest lead.
struct Exit {
    period: usize,
    leads: Vec<f32>,
    passed: usize,
}

impl Default for Loops {
    fn default() -> Self {
        Self {
            tokens: vec![],
            runs: vec![0; MAX_PERIOD],
            limit: 400,
            exit: None,
        }
    }
}

impl Loops {
    /// Records a token of the reply.
    pub fn push(&mut self, token: u32) {
        let len = self.tokens.len();
        for (i, run) in self.runs.iter_mut().enumerate().take(len) {
            *run = if self.tokens[len - 1 - i] == token {
                *run + 1
            } else {
                0
            };
        }
        self.tokens.push(token);
        if self.exit.is_none() {
            self.exit = (1..=MAX_PERIOD)
                .find(|&period| self.runs[period - 1] >= self.limit.max(4 * period))
                .map(|period| Exit {
                    period,
                    leads: vec![],
                    passed: 0,
                });
        }
    }

    /// Whether `choose` must see every step, one token at a time.
    pub fn leaving(&self) -> bool {
        self.exit.is_some()
    }

    /// Selects the token after those recorded. `best` has the highest logit.
    pub fn choose(&mut self, best: u32, logits: &[f32]) -> u32 {
        let Some(exit) = &mut self.exit else {
            return best;
        };
        if best != self.tokens[self.tokens.len() - exit.period] {
            self.exit = None; // The loop ended by itself.
            return best;
        }
        let measured = exit.leads.len() == exit.period;
        if measured {
            let least = exit.leads.iter().copied().fold(f32::INFINITY, f32::min);
            if exit.leads[exit.passed] > least {
                exit.passed += 1;
                return best;
            }
        }
        let second = (0..logits.len())
            .filter(|&i| i != best as usize)
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .expect("more than one token");
        if measured {
            self.exit = None;
            self.limit = 100; // It may well fall into a similar loop.
            return second as u32;
        }
        exit.leads.push(logits[best as usize] - logits[second]);
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Writes a reply with a model that gives a token and the runner-up with its lead.
    fn reply(len: usize, model: impl Fn(&[u32]) -> (u32, u32, f32)) -> Vec<u32> {
        let mut loops = Loops::default();
        let mut out = vec![];
        while out.len() < len {
            let (best, second, lead) = model(&out);
            let mut logits = [-9.0; 100];
            logits[second as usize] = 5.0 - lead;
            logits[best as usize] = 5.0;
            let next = if loops.leaving() {
                loops.choose(best, &logits)
            } else {
                best
            };
            loops.push(next);
            out.push(next);
        }
        out
    }

    #[test]
    fn leaves_a_loop_where_the_model_is_least_sure() {
        // Repeats 1 2 3 4 5 until something else follows, then counts up.
        let out = reply(480, |out| match out.iter().position(|&t| t == 50) {
            Some(at) => (51 + ((out.len() - at) % 40) as u32, 9, 3.0),
            None => {
                let step = (out.len() % 5) as u32;
                (
                    step + 1,
                    if step == 3 { 50 } else { 95 },
                    if step == 3 { 0.5 } else { 4.0 },
                )
            }
        });
        let at = out
            .iter()
            .position(|&t| t == 50)
            .expect("never left the loop");
        assert_eq!(at % 5, 3);
        assert!((405..=415).contains(&at), "{at}");
        assert!(!out.contains(&95));
    }

    #[test]
    fn leaves_the_next_loop_sooner() {
        let out = reply(800, |out| match out.iter().position(|&t| t == 50) {
            Some(at) if out[at..].contains(&51) => (70, 71, 1.0),
            Some(_) => (8, 51, 1.0),
            None => (7, 50, 1.0),
        });
        let first = out.iter().position(|&t| t == 50).unwrap();
        let second = out.iter().position(|&t| t == 51).unwrap();
        assert!(second - first < 150, "{first} {second}");
    }

    #[test]
    fn keeps_other_replies() {
        // A table repeats its frame, but not its numbers.
        let table = |out: &[u32]| {
            let i = out.len();
            (
                if i % 8 == 7 {
                    10 + (i / 8 % 77) as u32
                } else {
                    (i % 8) as u32
                },
                90,
                0.1,
            )
        };
        assert!(!reply(5000, table).contains(&90));
        // A long run that ends by itself.
        let run = |out: &[u32]| {
            (
                if out.len() < 390 {
                    7
                } else {
                    out.len() as u32 % 89
                },
                90,
                0.1,
            )
        };
        assert!(!reply(800, run).contains(&90));
        // The model leaves the loop during the first pass.
        let end = |out: &[u32]| {
            (
                if out.len() < 404 {
                    out.len() as u32 % 9
                } else {
                    10 + out.len() as u32 % 79
                },
                90,
                0.1,
            )
        };
        assert!(!reply(800, end).contains(&90));
    }
}
