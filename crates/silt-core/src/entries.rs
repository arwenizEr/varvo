//! A cluster's index entries (SPEC "Index"): the saved index file on disk, read through the OS
//! page cache, and in RAM only the entries changed since that file was written. A reader looks
//! in RAM first, then in the file, so RAM stays bounded by the cache rewrite rule, not by the
//! number of memories.

use crate::format::*;
use crate::Error;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;

type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Default)]
pub(crate) struct Entries {
    /// Changed since the file was written: the entry now, or `None` for one removed.
    changed: IdTable<Option<IndexEntry>>,
    /// The saved index file; `None` while there is none, when every entry is in `changed`.
    file: Option<PathBuf>,
    store_id: Id,
}

impl Entries {
    /// The entries of `path`, checked whole by the caller when it was opened, with nothing
    /// changed since.
    pub(crate) fn on_file(path: PathBuf, store_id: Id) -> Self {
        Entries { changed: IdTable::new(), file: Some(path), store_id }
    }

    /// After the caches were written: the file now holds everything.
    pub(crate) fn saved(&mut self, path: PathBuf, store_id: Id) {
        (self.changed, self.file, self.store_id) = (IdTable::new(), Some(path), store_id);
    }

    pub(crate) fn get(&self, id: &Id) -> Result<Option<IndexEntry>> {
        match self.changed.get(id) {
            Some(e) => Ok(*e),
            None => self.in_file(id),
        }
    }

    /// A binary search over the file's sorted 80-byte entries, one small read per step. The count
    /// comes from the file's own header: a guest's file may have been rewritten by the owner.
    fn in_file(&self, id: &Id) -> Result<Option<IndexEntry>> {
        let Some(path) = &self.file else { return Ok(None) };
        let f = File::open(path)?;
        let mut h = [0u8; INDEX_HEADER_LEN];
        f.read_exact_at(&mut h, 0)?;
        let count = u32::from_le_bytes(h[44..48].try_into().unwrap());
        let (mut lo, mut hi, mut x) = (0u64, count as u64, [0u8; INDEX_ENTRY_LEN]);
        while lo < hi {
            let mid = (lo + hi) / 2;
            f.read_exact_at(&mut x, INDEX_HEADER_LEN as u64 + mid * INDEX_ENTRY_LEN as u64)?;
            let (k, e) = decode_index_entry(&x)?;
            match k.cmp(id) {
                std::cmp::Ordering::Equal => return Ok(Some(e)),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }

    /// Every entry, the file's with the changes applied: for scans of a whole cluster.
    pub(crate) fn all(&self) -> Result<IdTable<IndexEntry>> {
        let mut out = match &self.file {
            Some(path) => IndexFile::decode(&std::fs::read(path)?, self.store_id)?.entries,
            None => IdTable::new(),
        };
        for (id, e) in &self.changed {
            match e {
                Some(e) => drop(out.insert(*id, *e)),
                None => drop(out.remove(id)),
            }
        }
        Ok(out)
    }

    pub(crate) fn set(&mut self, id: Id, e: IndexEntry) {
        self.changed.insert(id, Some(e));
    }

    pub(crate) fn remove(&mut self, id: Id) {
        self.changed.insert(id, None);
    }
}
