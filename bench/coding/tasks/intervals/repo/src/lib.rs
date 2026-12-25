//! A map from half-open ranges of `u64` to values.
use std::ops::Range;

/// Maps every key to at most one value. Neighbouring ranges that touch and hold equal
/// values are always stored as one range. All ranges passed in are half-open; an empty
/// or reversed range (`start >= end`) never changes anything and matches nothing.
///
/// With n stored ranges, `get` is O(log n), and `insert`, `remove` and `update` are
/// O((k + 1) log n), where k is the number of stored ranges that touch the given range.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IntervalMap<V> {
    // Replace this field.
    todo: Vec<V>,
}

impl<V: Clone + PartialEq> IntervalMap<V> {
    pub fn new() -> Self {
        todo!()
    }

    /// Number of stored ranges after merging.
    pub fn len(&self) -> usize {
        todo!()
    }

    pub fn is_empty(&self) -> bool {
        todo!()
    }

    pub fn get(&self, key: u64) -> Option<&V> {
        todo!()
    }

    /// The whole stored range that holds `key`, with its value.
    pub fn range_at(&self, key: u64) -> Option<(Range<u64>, &V)> {
        todo!()
    }

    /// Sets the range to `value`, replacing whatever it held.
    pub fn insert(&mut self, range: Range<u64>, value: V) {
        todo!()
    }

    /// Clears the range and returns the removed pieces in order, cut to the range.
    pub fn remove(&mut self, range: Range<u64>) -> Vec<(Range<u64>, V)> {
        todo!()
    }

    /// Calls `f` once, in order, for every maximal piece of the range with one current
    /// value (`None` for a hole) and stores what it returns (`None` leaves a hole).
    /// Pieces are cut to the range. Results are merged with each other and with
    /// the neighbours outside the range.
    pub fn update<F: FnMut(Range<u64>, Option<&V>) -> Option<V>>(&mut self, range: Range<u64>, f: F) {
        todo!()
    }

    /// The parts of the range that hold no value, in order.
    pub fn gaps(&self, range: Range<u64>) -> Vec<Range<u64>> {
        todo!()
    }

    /// All stored ranges in order.
    pub fn iter(&self) -> impl Iterator<Item = (Range<u64>, &V)> + '_ {
        std::iter::empty()
    }

    /// Opens up `count` keys at `at`: every key >= `at` moves up by `count`, and a stored range
    /// that has `at` strictly inside is stretched over the new keys. Keys pushed beyond
    /// `u64::MAX` are dropped; a range's end never exceeds `u64::MAX`. This may take O(n log n).
    pub fn insert_space(&mut self, at: u64, count: u64) {
        todo!()
    }

    /// Deletes the keys of the range: they lose their values, and later keys move down to close
    /// the hole. Ranges that touch afterwards and hold equal values merge. May take O(n log n).
    pub fn delete_space(&mut self, range: Range<u64>) {
        todo!()
    }
}
