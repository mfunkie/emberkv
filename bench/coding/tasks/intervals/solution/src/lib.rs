use std::collections::BTreeMap;
use std::ops::Range;
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IntervalMap<V> { m: BTreeMap<u64, (u64, V)> }
impl<V: Clone + PartialEq> IntervalMap<V> {
    pub fn new() -> Self { Self { m: BTreeMap::new() } }
    pub fn len(&self) -> usize { self.m.len() }
    pub fn is_empty(&self) -> bool { self.m.is_empty() }
    pub fn get(&self, key: u64) -> Option<&V> { self.range_at(key).map(|x| x.1) }
    pub fn range_at(&self, key: u64) -> Option<(Range<u64>, &V)> {
        self.m.range(..=key).next_back().filter(|(_, (e, _))| *e > key).map(|(s, (e, v))| (*s..*e, v))
    }
    fn split(&mut self, at: u64) {
        let Some((r, v)) = self.range_at(at) else { return };
        if r.start == at { return }
        let v = v.clone();
        self.m.get_mut(&r.start).unwrap().0 = at;
        self.m.insert(at, (r.end, v));
    }
    fn put(&mut self, r: Range<u64>, v: V) {
        if let Some((_, (e, w))) = self.m.range_mut(..r.start).next_back() {
            if *e == r.start && *w == v { *e = r.end; return }
        }
        self.m.insert(r.start, (r.end, v));
    }
    fn join(&mut self, at: u64) {
        let Some((e, v)) = self.m.get(&at).cloned() else { return };
        if let Some((_, (pe, pv))) = self.m.range_mut(..at).next_back() {
            if *pe == at && *pv == v { *pe = e; self.m.remove(&at); }
        }
    }
    pub fn insert(&mut self, range: Range<u64>, value: V) {
        if range.start >= range.end { return }
        self.remove(range.clone()); self.put(range.clone(), value); self.join(range.end);
    }
    pub fn remove(&mut self, range: Range<u64>) -> Vec<(Range<u64>, V)> {
        if range.start >= range.end { return vec![] }
        self.split(range.start); self.split(range.end);
        let keys: Vec<u64> = self.m.range(range).map(|x| *x.0).collect();
        keys.into_iter().map(|k| { let (e, v) = self.m.remove(&k).unwrap(); (k..e, v) }).collect()
    }
    pub fn update<F: FnMut(Range<u64>, Option<&V>) -> Option<V>>(&mut self, range: Range<u64>, mut f: F) {
        if range.start >= range.end { return }
        let old = self.remove(range.clone());
        let mut at = range.start;
        for (r, v) in old {
            if at < r.start { if let Some(n) = f(at..r.start, None) { self.put(at..r.start, n) } }
            at = r.end;
            if let Some(n) = f(r.clone(), Some(&v)) { self.put(r, n) }
        }
        if at < range.end { if let Some(n) = f(at..range.end, None) { self.put(at..range.end, n) } }
        self.join(range.end);
    }
    pub fn gaps(&self, range: Range<u64>) -> Vec<Range<u64>> {
        let mut out = vec![];
        if range.start >= range.end { return out }
        let mut at = self.range_at(range.start).map_or(range.start, |x| x.0.end);
        for (s, (e, _)) in self.m.range(range.clone()) { if at < *s { out.push(at..*s) } at = at.max(*e); }
        if at < range.end { out.push(at..range.end) }
        out
    }
    pub fn iter(&self) -> impl Iterator<Item = (Range<u64>, &V)> + '_ { self.m.iter().map(|(s, (e, v))| (*s..*e, v)) }
    pub fn insert_space(&mut self, at: u64, count: u64) {
        for (s, (e, v)) in std::mem::take(&mut self.m) {
            let s2 = if s >= at { match s.checked_add(count) { Some(x) => x, None => continue } } else { s };
            let e2 = if e > at { e.saturating_add(count) } else { e };
            if s2 < e2 { self.m.insert(s2, (e2, v)); }
        }
    }
    pub fn delete_space(&mut self, range: Range<u64>) {
        if range.start >= range.end { return }
        self.remove(range.clone());
        let n = range.end - range.start;
        for (s, (e, v)) in std::mem::take(&mut self.m) {
            let r = if s >= range.end { s - n..e - n } else { s..e };
            self.put(r, v);
        }
    }
}
