use intervals::IntervalMap;
const N: u64 = 40;
struct R(u64);
impl R { fn n(&mut self, m: u64) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 % m } }
type M = Vec<Option<u8>>;
fn runs(m: &M, a: u64, b: u64) -> Vec<(std::ops::Range<u64>, Option<u8>)> {
    let mut out: Vec<(std::ops::Range<u64>, Option<u8>)> = vec![];
    for i in a..b { let v = m[i as usize]; match out.last_mut() { Some((r, w)) if *w == v => r.end = i + 1, _ => out.push((i..i + 1, v)) } }
    out
}
fn same(x: &IntervalMap<u8>, m: &M) {
    let want: Vec<_> = runs(m, 0, m.len() as u64).into_iter().filter_map(|(r, v)| v.map(|v| (r, v))).collect();
    let got: Vec<_> = x.iter().map(|(r, v)| (r, *v)).collect();
    assert_eq!(got, want); assert_eq!(x.len(), want.len()); assert_eq!(x.is_empty(), want.is_empty());
}
fn random(ops: &[u64]) {
    for seed in 1..400u64 {
        let mut r = R(seed * 7919); let mut x = IntervalMap::new(); let mut m: M = vec![None; 400];
        for _ in 0..40 {
            let a = r.n(N); let b = r.n(N + 1); let v = r.n(3) as u8;
            match ops[r.n(ops.len() as u64) as usize] {
                0 => { x.insert(a..b, v); for i in a..b { m[i as usize] = Some(v) } }
                1 => { let want: Vec<_> = if a < b { runs(&m, a, b).into_iter().filter_map(|(r, v)| v.map(|v| (r, v))).collect() } else { vec![] };
                       assert_eq!(x.remove(a..b), want); for i in a..b { m[i as usize] = None } }
                2 => { let want = if a < b { runs(&m, a, b) } else { vec![] }; let mut seen = vec![];
                       let f = |o: Option<u8>| match o { None => if v == 0 { None } else { Some(v) }, Some(w) => if w == v { None } else { Some((w + v) % 3) } };
                       x.update(a..b, |r, o| { seen.push((r, o.copied())); f(o.copied()) }); assert_eq!(seen, want);
                       for i in a..b { m[i as usize] = f(m[i as usize]) } }
                3 => { let n = r.n(6); x.insert_space(a, n);
                       let fill = if a > 0 && m[a as usize - 1].is_some() && x_inside(&m, a) { m[a as usize] } else { None };
                       for _ in 0..n { m.insert(a as usize, fill); } m.truncate(400);  }
                4 => { x.delete_space(a..b); if a < b { m.drain(a as usize..b as usize); m.resize(400, None) } }
                _ => {}
            }
            if m[399].is_some() { break }
            same(&x, &m);
            let k = r.n(N); assert_eq!(x.get(k).copied(), m[k as usize]);
            let at = runs(&m, 0, 400).into_iter().find(|(r, _)| r.contains(&k)).and_then(|(r, v)| v.map(|v| (r, v)));
            assert_eq!(x.range_at(k).map(|(r, v)| (r, *v)), at);
            let g: Vec<_> = if a < b { runs(&m, a, b).into_iter().filter(|x| x.1.is_none()).map(|x| x.0).collect() } else { vec![] };
            assert_eq!(x.gaps(a..b), g);
        }
    }
}
fn x_inside(m: &M, a: u64) -> bool { m[a as usize - 1] == m[a as usize] }
#[test] fn inserts() { random(&[0]) }
#[test] fn removes() { random(&[0, 0, 1]) }
#[test] fn updates() { random(&[0, 1, 2, 2]) }
#[test] fn opens_space() { random(&[0, 0, 1, 3]) }
#[test] fn deletes_space() { random(&[0, 0, 4]) }
#[test] fn everything() { random(&[0, 0, 1, 2, 3, 4]) }
#[test] fn limits() {
    let m = u64::MAX; let mut x = IntervalMap::new();
    x.insert(0..m, 1); x.insert(m - 1..m, 2); assert_eq!(x.get(m), None); assert_eq!(x.get(m - 1), Some(&2)); assert_eq!(x.gaps(0..m), vec![]);
    x.insert_space(5, 10); assert_eq!(x.iter().map(|(r, v)| (r, *v)).collect::<Vec<_>>(), vec![(0..m, 1)]);
    let mut y = IntervalMap::new(); y.insert(m - 20..m - 10, 1); y.insert(m - 8..m - 3, 2); y.insert_space(m - 15, 12);
    assert_eq!(y.iter().map(|(r, v)| (r, *v)).collect::<Vec<_>>(), vec![(m - 20..m, 1)]);
    let mut z = IntervalMap::new(); z.insert(3..5, 1); z.insert_space(0, m); assert!(z.is_empty());
}
#[test] fn is_fast() {
    let t = std::time::Instant::now(); let mut x = IntervalMap::new(); let n = 200_000u64;
    for i in 0..n { x.insert(i * 2..i * 2 + 1, i) }
    for i in 0..n { x.insert(i * 2..i * 2 + 1, i + 1); assert_eq!(x.get(i * 2), Some(&(i + 1))); x.remove(i * 2..i * 2 + 1); x.update(i * 2..i * 2 + 1, |_, _| Some(i)); }
    assert_eq!(x.len(), n as usize); assert!(t.elapsed().as_secs() < 12, "{:?}", t.elapsed());
}
#[test] fn equality() { let mut a = IntervalMap::new(); a.insert(0..10, 1); let mut b = IntervalMap::new(); b.insert(5..10, 1); b.insert(0..5, 1); assert_eq!(a, b); b.remove(3..3); #[allow(clippy::reversed_empty_ranges)] b.insert(9..2, 4); assert_eq!(a, b); }
