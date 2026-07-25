//! Dense index-keyed storage for the sliding window.
//!
//! Decoder state is keyed by absolute source/repair index, and those indices are
//! **dense and monotone** — the whole point of the window. A hash map per lookup
//! is wasted work: [`Ring`] stores one slot per live index, so a lookup is a
//! subtraction and a bounds check, and retirement is a front drain.
//!
//! Capacity follows the caller's retirement, exactly like the maps it replaces:
//! the ring spans `[base, base + len)` and shrinks from the front on
//! [`Ring::retire_below`]. Nothing is ever evicted implicitly.

use std::collections::VecDeque;

/// Slots for the dense index range `[base, base + len)`.
pub(crate) struct Ring<T> {
    base: u64,
    items: VecDeque<T>,
}

impl<T: Default> Ring<T> {
    pub(crate) fn new() -> Self {
        Self {
            base: 0,
            items: VecDeque::new(),
        }
    }

    /// Lowest index that still has a slot.
    #[inline]
    pub(crate) fn base(&self) -> u64 {
        self.base
    }

    /// One past the highest index with a slot.
    #[inline]
    pub(crate) fn end(&self) -> u64 {
        self.base + self.items.len() as u64
    }

    #[inline]
    fn offset(&self, index: u64) -> Option<usize> {
        if index < self.base || index >= self.end() {
            return None;
        }
        Some((index - self.base) as usize)
    }

    #[inline]
    pub(crate) fn get(&self, index: u64) -> Option<&T> {
        self.offset(index).map(|o| &self.items[o])
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, index: u64) -> Option<&mut T> {
        match self.offset(index) {
            Some(o) => Some(&mut self.items[o]),
            None => None,
        }
    }

    /// Slot for `index`, growing the ring with defaults as needed.
    ///
    /// Indices below `base` are already retired and have no slot; the caller
    /// must treat `None` as "gone", never as "absent".
    pub(crate) fn ensure(&mut self, index: u64) -> Option<&mut T> {
        if self.items.is_empty() {
            self.base = index;
        } else if index < self.base {
            return None;
        }
        while self.end() <= index {
            self.items.push_back(T::default());
        }
        let o = (index - self.base) as usize;
        Some(&mut self.items[o])
    }

    /// Drop every slot below `horizon`, yielding the dropped values so the
    /// caller can recycle their buffers.
    pub(crate) fn retire_below(&mut self, horizon: u64) -> Drain<'_, T> {
        let n = horizon
            .saturating_sub(self.base)
            .min(self.items.len() as u64) as usize;
        self.base += n as u64;
        if self.items.len() == n {
            // Fully drained: let the next insert re-anchor rather than growing
            // a run of empty slots up to it.
            self.base = self.base.max(horizon);
        }
        Drain {
            inner: self.items.drain(..n),
        }
    }

    /// Live slots, oldest first, paired with their absolute index.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u64, &T)> {
        let base = self.base;
        self.items
            .iter()
            .enumerate()
            .map(move |(o, v)| (base + o as u64, v))
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (u64, &mut T)> {
        let base = self.base;
        self.items
            .iter_mut()
            .enumerate()
            .map(move |(o, v)| (base + o as u64, v))
    }
}

/// Values dropped by [`Ring::retire_below`].
pub(crate) struct Drain<'a, T> {
    inner: std::collections::vec_deque::Drain<'a, T>,
}

impl<T> Iterator for Drain<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        self.inner.next()
    }
}

/// A set of dense `u64` indices as a bitmap over `[base, base + bits)`.
///
/// Replaces the decoder's `BTreeSet<u64>` of missing indices: insert / remove /
/// membership are bit ops, `len` is maintained, and iteration is a word scan.
pub(crate) struct IndexSet {
    base: u64,
    words: VecDeque<u64>,
    len: usize,
}

const BITS: u64 = 64;

impl IndexSet {
    pub(crate) fn new() -> Self {
        Self {
            base: 0,
            words: VecDeque::new(),
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn end(&self) -> u64 {
        self.base + self.words.len() as u64 * BITS
    }

    #[inline]
    fn locate(&self, index: u64) -> Option<(usize, u64)> {
        if index < self.base || index >= self.end() {
            return None;
        }
        let off = index - self.base;
        Some(((off / BITS) as usize, off % BITS))
    }

    pub(crate) fn insert(&mut self, index: u64) {
        if self.words.is_empty() {
            // Anchor on a word boundary so retirement can drop whole words.
            self.base = index - index % BITS;
        } else if index < self.base {
            return;
        }
        while self.end() <= index {
            self.words.push_back(0);
        }
        let (w, b) = ((index - self.base) / BITS, (index - self.base) % BITS);
        let word = &mut self.words[w as usize];
        if *word & (1 << b) == 0 {
            *word |= 1 << b;
            self.len += 1;
        }
    }

    /// Remove `index`, reporting whether it was present.
    pub(crate) fn remove(&mut self, index: u64) -> bool {
        let Some((w, b)) = self.locate(index) else {
            return false;
        };
        let word = &mut self.words[w];
        if *word & (1 << b) == 0 {
            return false;
        }
        *word &= !(1 << b);
        self.len -= 1;
        true
    }

    #[inline]
    pub(crate) fn contains(&self, index: u64) -> bool {
        match self.locate(index) {
            Some((w, b)) => self.words[w] & (1 << b) != 0,
            None => false,
        }
    }

    /// Members in `[lo, hi)`, ascending.
    pub(crate) fn range(&self, lo: u64, hi: u64) -> impl Iterator<Item = u64> + '_ {
        self.iter()
            .skip_while(move |&i| i < lo)
            .take_while(move |&i| i < hi)
    }

    /// Every member, ascending.
    pub(crate) fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        let base = self.base;
        self.words.iter().enumerate().flat_map(move |(w, &word)| {
            let word_base = base + w as u64 * BITS;
            BitIter { word }.map(move |b| word_base + b)
        })
    }

    /// Drop every member below `horizon`.
    pub(crate) fn retire_below(&mut self, horizon: u64) {
        if horizon <= self.base {
            return;
        }
        while self.base + BITS <= horizon && !self.words.is_empty() {
            let word = self.words.pop_front().unwrap_or(0);
            self.len -= word.count_ones() as usize;
            self.base += BITS;
        }
        if self.words.is_empty() {
            self.base = horizon - horizon % BITS;
            return;
        }
        // Partial word at the front.
        let cut = horizon - self.base;
        if cut > 0 {
            let mask = if cut >= BITS {
                u64::MAX
            } else {
                (1u64 << cut) - 1
            };
            let word = &mut self.words[0];
            self.len -= (*word & mask).count_ones() as usize;
            *word &= !mask;
        }
    }
}

/// Set bit positions of one word, ascending.
struct BitIter {
    word: u64,
}

impl Iterator for BitIter {
    type Item = u64;

    #[inline]
    fn next(&mut self) -> Option<u64> {
        if self.word == 0 {
            return None;
        }
        let b = self.word.trailing_zeros() as u64;
        self.word &= self.word - 1;
        Some(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_tracks_a_sliding_span() {
        let mut r: Ring<Option<u32>> = Ring::new();
        // Anchors on first use, grows with gaps, and reports retired as absent.
        *r.ensure(100).unwrap() = Some(7);
        *r.ensure(103).unwrap() = Some(9);
        assert_eq!(r.get(100), Some(&Some(7)));
        assert_eq!(r.get(101), Some(&None));
        assert_eq!(r.get(103), Some(&Some(9)));
        assert_eq!(r.get(104), None);
        assert_eq!(r.end(), 104);

        let dropped: Vec<_> = r.retire_below(102).flatten().collect();
        assert_eq!(dropped, vec![7]);
        assert_eq!(r.get(100), None, "retired index must not resurface");
        assert!(r.ensure(99).is_none(), "below base is gone, not absent");
        assert_eq!(r.get(103), Some(&Some(9)));

        // Draining everything re-anchors instead of growing a run of holes.
        let _ = r.retire_below(1_000).count();
        *r.ensure(5_000).unwrap() = Some(1);
        assert_eq!(r.iter().count(), 1);
    }

    #[test]
    fn index_set_matches_a_btreeset() {
        use std::collections::BTreeSet;
        let mut a = IndexSet::new();
        let mut b: BTreeSet<u64> = BTreeSet::new();
        let mut x = 12345u64;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };

        let mut floor = 0u64;
        for step in 0..2000 {
            let i = 500 + rand() % 400;
            match step % 5 {
                0..=2 => {
                    // Indices below the retirement floor are never offered:
                    // the decoder only tracks `[low, high)`.
                    if i >= floor {
                        a.insert(i);
                        b.insert(i);
                    }
                }
                3 => {
                    assert_eq!(a.remove(i), b.remove(&i), "remove({i}) disagreed");
                }
                _ => {
                    let h = 500 + rand() % 400;
                    a.retire_below(h);
                    b = b.split_off(&h);
                    floor = floor.max(h);
                }
            }
            assert_eq!(a.len(), b.len(), "len diverged at step {step}");
            assert_eq!(a.contains(i), b.contains(&i), "contains({i}) diverged");
        }
        assert_eq!(
            a.iter().collect::<Vec<_>>(),
            b.iter().copied().collect::<Vec<_>>()
        );
        let (lo, hi) = (600, 800);
        assert_eq!(
            a.range(lo, hi).collect::<Vec<_>>(),
            b.range(lo..hi).copied().collect::<Vec<_>>()
        );
    }
}
