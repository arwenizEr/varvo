//! A cluster's index entries (SPEC "Index"): the index section of the cluster's `cache.silt` on
//! disk, read through the OS page cache, and in RAM only the entries changed since it was written. A reader looks
//! in RAM first, then in the file, so RAM stays bounded by the cache rewrite rule, not by the
//! number of memories.

use crate::format::*;
use crate::Error;
use crate::cachefile::CacheFile as File;
use std::path::PathBuf;

type Result<T> = std::result::Result<T, Error>;

/// Where the index section starts in `cache.silt`: right after its header, always.
const AT: u64 = CACHE_HEADER_LEN as u64;

/// The index section's entry count, from its own header (the owner may have rewritten the file
/// since a guest opened it).
fn section_count(f: &File) -> Result<u32> {
    let mut h = [0u8; INDEX_HEADER_LEN];
    f.read_exact_at(&mut h, AT)?;
    Ok(u32::from_le_bytes(h[44..48].try_into().unwrap()))
}

#[derive(Debug, Default)]
pub(crate) struct Entries {
    /// Changed since the file was written: the entry now, or `None` for one removed.
    changed: IdTable<Option<IndexEntry>>,
    /// The cluster's `cache.silt`, whose index section comes first, right after its header (SPEC
    /// "Cluster cache"); `None` while there is none, when every entry is in `changed`.
    file: Option<PathBuf>,
    store_id: Id,
    /// An encrypted store's keys, to read the file's pages.
    keys: Option<std::sync::Arc<crate::crypto::Keys>>,
}

impl Entries {
    /// The entries of `path`, checked whole by the caller when it was opened, with nothing
    /// changed since.
    pub(crate) fn on_file(path: PathBuf, store_id: Id, keys: Option<std::sync::Arc<crate::crypto::Keys>>) -> Self {
        Entries { changed: IdTable::new(), file: Some(path), store_id, keys }
    }

    /// After the caches were written: the file now holds everything.
    pub(crate) fn saved(&mut self, path: PathBuf, store_id: Id, keys: Option<std::sync::Arc<crate::crypto::Keys>>) {
        (self.changed, self.file, self.store_id, self.keys) = (IdTable::new(), Some(path), store_id, keys);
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
        let f = File::open(path, self.keys.as_deref())?;
        let count = section_count(&f)?;
        search(&f, count, id)
    }

    /// Several entries through one open of the file.
    pub(crate) fn get_many(&self, ids: &[Id]) -> Result<Vec<Option<IndexEntry>>> {
        let f = match &self.file {
            Some(path) if ids.iter().any(|id| self.changed.get(id).is_none()) => Some(File::open(path, self.keys.as_deref())?),
            _ => None,
        };
        let count = f.as_ref().map(section_count).transpose()?.unwrap_or(0);
        ids.iter()
            .map(|id| match (self.changed.get(id), &f) {
                (Some(e), _) => Ok(*e),
                (None, Some(f)) => search(f, count, id),
                (None, None) => Ok(None),
            })
            .collect()
    }


    /// Every entry, the file's with the changes applied: for scans of a whole cluster.
    pub(crate) fn all(&self) -> Result<IdTable<IndexEntry>> {
        self.all_from(None)
    }

    /// `all`, from the `cache.silt` the caller already opened if it gives one (recall opens it
    /// once per cluster), else opening it here.
    pub(crate) fn all_from(&self, f: Option<&File>) -> Result<IdTable<IndexEntry>> {
        let read = |f: &File| -> Result<IdTable<IndexEntry>> {
            let len = INDEX_HEADER_LEN + section_count(f)? as usize * INDEX_ENTRY_LEN + 4;
            let mut b = vec![0u8; len];
            f.read_exact_at(&mut b, AT)?;
            Ok(IndexFile::decode(&b, self.store_id)?.entries)
        };
        let mut out = match (f, &self.file) {
            (_, None) => IdTable::new(),
            (Some(f), Some(_)) => read(f)?,
            (None, Some(path)) => read(&File::open(path, self.keys.as_deref())?)?,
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

/// A binary search over `count` sorted entries in the index section of `f`, one small read per step.
fn search(f: &File, count: u32, id: &Id) -> Result<Option<IndexEntry>> {
    let (mut lo, mut hi, mut x) = (0u64, count as u64, [0u8; INDEX_ENTRY_LEN]);
    while lo < hi {
        let mid = (lo + hi) / 2;
        f.read_exact_at(&mut x, AT + INDEX_HEADER_LEN as u64 + mid * INDEX_ENTRY_LEN as u64)?;
        let (k, e) = decode_index_entry(&x)?;
        match k.cmp(id) {
            std::cmp::Ordering::Equal => return Ok(Some(e)),
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
        }
    }
    Ok(None)
}
