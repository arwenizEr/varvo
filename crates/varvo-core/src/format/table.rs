//! A map keyed by memory id, kept as one sorted array: about half the RAM of a `BTreeMap`, whose
//! nodes cost more than the 16-byte keys they hold. Ids are UUIDv7, so new ones are the largest
//! and insert at the end; a lookup is a binary search.

use super::Id;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdTable<V> {
    rows: Vec<(Id, V)>,
}

impl<V> Default for IdTable<V> {
    fn default() -> Self {
        IdTable { rows: Vec::new() }
    }
}

impl<V> IdTable<V> {
    pub fn new() -> Self {
        Self::default()
    }

    fn find(&self, id: &Id) -> Result<usize, usize> {
        match self.rows.last() {
            Some((last, _)) if last < id => Err(self.rows.len()), // the usual case: a new id
            _ => self.rows.binary_search_by(|(k, _)| k.cmp(id)),
        }
    }

    /// The rows, sorted by id: for walking alongside another sorted list.
    /// Empty, with room for `n` rows.
    pub fn with_capacity(n: usize) -> Self {
        IdTable { rows: Vec::with_capacity(n) }
    }

    pub fn rows(&self) -> &[(Id, V)] {
        &self.rows
    }

    /// Keeps the rows `f` accepts, in order.
    pub fn retain(&mut self, mut f: impl FnMut(&Id, &V) -> bool) {
        self.rows.retain(|(k, v)| f(k, v));
    }

    pub fn get(&self, id: &Id) -> Option<&V> {
        self.find(id).ok().map(|i| &self.rows[i].1)
    }

    pub fn get_mut(&mut self, id: &Id) -> Option<&mut V> {
        self.find(id).ok().map(|i| &mut self.rows[i].1)
    }

    pub fn contains_key(&self, id: &Id) -> bool {
        self.find(id).is_ok()
    }

    /// Like `BTreeMap::insert`: returns the value it replaced.
    pub fn insert(&mut self, id: Id, v: V) -> Option<V> {
        match self.find(&id) {
            Ok(i) => Some(std::mem::replace(&mut self.rows[i].1, v)),
            Err(i) => {
                self.rows.insert(i, (id, v));
                None
            }
        }
    }

    pub fn remove(&mut self, id: &Id) -> Option<V> {
        self.find(id).ok().map(|i| self.rows.remove(i).1)
    }

    pub fn get_or_default(&mut self, id: Id) -> &mut V
    where
        V: Default,
    {
        let i = match self.find(&id) {
            Ok(i) => i,
            Err(i) => {
                self.rows.insert(i, (id, V::default()));
                i
            }
        };
        &mut self.rows[i].1
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// In id order, as `BTreeMap::iter`.
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&Id, &V)> + ExactSizeIterator {
        self.rows.iter().map(|(k, v)| (k, v))
    }

    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &Id> + ExactSizeIterator {
        self.rows.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl DoubleEndedIterator<Item = &V> + ExactSizeIterator {
        self.rows.iter().map(|(_, v)| v)
    }

    pub fn last_key_value(&self) -> Option<(&Id, &V)> {
        self.rows.last().map(|(k, v)| (k, v))
    }

    /// Gives back the slack a growing array keeps, once it is built.
    pub fn shrink_to_fit(&mut self) {
        self.rows.shrink_to_fit();
    }
}

impl<V> std::ops::Index<&Id> for IdTable<V> {
    type Output = V;
    /// As `BTreeMap`: panics if the id is missing.
    fn index(&self, id: &Id) -> &V {
        self.get(id).expect("no entry for this id")
    }
}

impl<V> FromIterator<(Id, V)> for IdTable<V> {
    /// As collecting into a `BTreeMap`: sorted by id, a later value for the same id wins.
    fn from_iter<I: IntoIterator<Item = (Id, V)>>(it: I) -> Self {
        let mut rows: Vec<(Id, V)> = it.into_iter().collect();
        rows.reverse(); // so the stable sort keeps the last value first among equal ids
        rows.sort_by_key(|r| r.0);
        rows.dedup_by(|b, a| a.0 == b.0);
        IdTable { rows }
    }
}

impl<V> Extend<(Id, V)> for IdTable<V> {
    fn extend<I: IntoIterator<Item = (Id, V)>>(&mut self, it: I) {
        it.into_iter().for_each(|(k, v)| drop(self.insert(k, v)));
    }
}

impl<V> IntoIterator for IdTable<V> {
    type Item = (Id, V);
    type IntoIter = std::vec::IntoIter<(Id, V)>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows.into_iter()
    }
}

impl<'a, V> IntoIterator for &'a IdTable<V> {
    type Item = (&'a Id, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (Id, V)>, fn(&'a (Id, V)) -> (&'a Id, &'a V)>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows.iter().map(|(k, v)| (k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::IdTable;
    use std::collections::BTreeMap;

    #[test]
    fn behaves_as_a_btreemap() {
        let (mut t, mut m) = (IdTable::new(), BTreeMap::new());
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for step in 0..20_000u32 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let mut id = [0u8; 16];
            // mostly increasing ids, as UUIDv7 gives, some older ones, some repeats
            let key = if x.is_multiple_of(5) { x % 300 } else { 300 + step as u64 };
            id[..8].copy_from_slice(&key.to_be_bytes());
            match x % 7 {
                0 => assert_eq!(t.remove(&id), m.remove(&id)),
                1 => *t.get_or_default(id) += 1,
                _ => assert_eq!(t.insert(id, step), m.insert(id, step)),
            }
            if x % 7 == 1 {
                *m.entry(id).or_default() += 1;
            }
            assert_eq!(t.get(&id), m.get(&id));
        }
        assert!(t.iter().eq(m.iter()));
        assert_eq!(t.last_key_value(), m.last_key_value());
        let collected: IdTable<u32> = m.iter().map(|(k, v)| (*k, *v)).chain([([0u8; 16], 1), ([0u8; 16], 2)]).collect();
        let want: BTreeMap<_, _> = m.iter().map(|(k, v)| (*k, *v)).chain([([0u8; 16], 1), ([0u8; 16], 2)]).collect();
        assert!(collected.iter().eq(want.iter()), "a later value for the same id wins");
    }
}
