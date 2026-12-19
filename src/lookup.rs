// Request-local exact token matches. All suggestions still require target verification.
use std::collections::HashMap;
const WIDTH: usize = 8;
#[derive(Default)]
pub struct Lookup {
    next: HashMap<[i32; WIDTH], usize>,
    indexed: usize,
}
impl Lookup {
    pub fn propose(&mut self, history: &[i32], token: i32, out: &mut [i32]) -> usize {
        let n = history.len();
        if n < WIDTH || out.is_empty() {
            return 0;
        }
        let mut key = [0; WIDTH];
        key[..WIDTH - 1].copy_from_slice(&history[n + 1 - WIDTH..]);
        key[WIDTH - 1] = token;
        for end in (self.indexed + 1).max(WIDTH)..n {
            let prior: [i32; WIDTH] = history[end - WIDTH..end].try_into().unwrap();
            // Don't shadow a longer match with one that has almost no continuation.
            if n - end >= out.len() || !self.next.contains_key(&prior) {
                self.next.insert(prior, end);
            }
        }
        self.indexed = n - 1;
        let Some(&start) = self.next.get(&key) else {
            return 0;
        };
        let len = out.len().min(n - start);
        if len < 3 {
            return 0;
        }
        out[..len].copy_from_slice(&history[start..start + len]);
        len
    }
}
#[derive(Default)]
pub struct Width {
    weak: usize,
    probe: usize,
}
impl Width {
    pub fn limit(&self, max: usize) -> usize {
        if self.probe > 0 {
            max.min(3)
        } else {
            max
        }
    }
    pub fn record(&mut self, accepted: usize, n: usize) {
        if self.probe > 0 {
            self.probe = if n == accepted { 0 } else { self.probe - 1 };
        } else {
            self.weak = if accepted < 2 { self.weak + 1 } else { 0 };
            if self.weak >= 2 {
                self.probe = 3;
                self.weak = 0;
            }
        }
    }
}
#[test]
fn lookup_matches_only_exact_tokens() {
    let mut l = Lookup::default();
    let mut x: Vec<_> = (1..=17).collect();
    let mut out = [0; 7];
    assert_eq!(l.propose(&x, 8, &mut out), 0);
    x.extend(1..8);
    assert_eq!(l.propose(&x, 8, &mut out), 7);
    assert_eq!(out, [9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(l.propose(&x, 9, &mut out), 0);
}
#[test]
fn recover_width() {
    let mut w = Width::default();
    w.record(0, 7);
    w.record(1, 7);
    assert_eq!(w.limit(7), 3);
    w.record(3, 3);
    assert_eq!(w.limit(7), 7);
}
