//! The locator (SPEC "Locator"): where each memory, exact word, cache key and session lives.
//! Kept in RAM, saved with the other caches, caught up from what it had not covered on open.

use crate::format::*;
use crate::store::{terms_of, Cluster};
use crate::Error;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

type Result<T, E = Error> = std::result::Result<T, E>;

impl LocatorFile {
    /// Applies one record that cluster `no` now holds; `covered` is where that cluster's records now end.
    pub(crate) fn note(&mut self, no: u32, covered: (u32, u64), rec: &Record) {
        self.covered.insert(no, covered);
        match rec {
            Record::Version(v) => {
                let m = self.memories.entry(v.memory_id).or_default();
                m.home = no;
                if m.pointer == no {
                    m.pointer = 0; // it moved in
                }
                // a cluster may lose a term later; recall checks that cluster's own index
                for t in terms_of(&v.body) {
                    crate::store::insert_sorted(self.terms.entry(t).or_default(), no);
                }
                if let Some(k) = v.body.cache_key {
                    self.cache_keys.insert(k, v.memory_id);
                }
                if v.session_no != 0 {
                    self.sessions.entry(v.session_no).or_default().insert(v.memory_id);
                }
            }
            Record::Small(SmallRecord { memory_id, body: SmallBody::Pointer { .. }, .. }) => self.memories.entry(*memory_id).or_default().pointer = no,
            Record::Small(SmallRecord { memory_id, body: SmallBody::Tombstone { pointer_only: true }, .. }) => {
                if let Some(m) = self.memories.get_mut(memory_id).filter(|m| m.pointer == no) {
                    m.pointer = 0;
                }
            }
            Record::Small(_) => {}
        }
    }

    /// Applies one archive block at (`archive_no`, `offset`), ending at `end`.
    pub(crate) fn note_archive(&mut self, archive_no: u32, offset: u64, end: u64, records: &[Record]) {
        for r in records {
            if let Record::Version(v) = r {
                let m = self.memories.entry(v.memory_id).or_default();
                if !m.archived.iter().any(|a| a.version_id == v.version_id) {
                    m.archived.push(ArchivedAt { version_id: v.version_id, level: v.level, archive_no, offset });
                }
            }
        }
        self.archive_covered = (archive_no, end);
    }
}

/// The records in an archive block's raw bytes.
pub(crate) fn block_records(raw: &[u8], max_record: usize, spec: EmbedSpec) -> Result<Vec<Record>> {
    let (mut out, mut o) = (Vec::new(), 0);
    while o < raw.len() {
        let len = frame(&raw[o..], max_record).ok_or(FormatError::BadChecksum)?;
        out.push(parse(&raw[o..o + len], spec)?);
        o += align8(len);
    }
    Ok(out)
}

/// Loads `locator.silt` and catches it up from every record and archive block after the points it
/// had covered. A missing or damaged file covers nothing, so it is rebuilt from everything.
pub(crate) fn open(root: &Path, store_id: Id, clusters: &BTreeMap<u32, Cluster>, max_record: usize, spec: EmbedSpec) -> Result<(LocatorFile, bool)> {
    let saved = fs::read(root.join("locator.silt")).ok().and_then(|b| LocatorFile::decode(&b, store_id).ok());
    let mut changed = saved.is_none();
    let mut l = saved.unwrap_or_default();
    l.covered.retain(|no, _| clusters.contains_key(no));
    for (no, c) in clusters {
        changed |= catch_up_cluster(&mut l, *no, c, max_record, spec)?;
    }
    changed |= catch_up_archive(&mut l, root, max_record, spec)?;
    Ok((l, changed))
}

/// A locator built from nothing but the segments and the archive, as delete needs: it holds no
/// word of a memory that is gone.
pub(crate) fn rebuild(root: &Path, clusters: &BTreeMap<u32, crate::store::Shared>, max_record: usize, spec: EmbedSpec) -> Result<LocatorFile> {
    let mut l = LocatorFile::default();
    for (no, c) in clusters {
        catch_up_cluster(&mut l, *no, &c.read().unwrap(), max_record, spec)?;
    }
    catch_up_archive(&mut l, root, max_record, spec)?;
    Ok(l)
}

/// Applies cluster `no`'s records after the point the locator covered; true if there were any.
fn catch_up_cluster(l: &mut LocatorFile, no: u32, c: &Cluster, max_record: usize, spec: EmbedSpec) -> Result<bool> {
    let (from, mut changed) = (l.covered.get(&no).copied().unwrap_or((0, 0)), false);
    for &seg in c.segments().iter().filter(|s| **s >= from.0) {
        let bytes = crate::os_io::read_once(&c.seg_path(seg))?;
        let scan = scan_segment(&bytes, spec, max_record)?;
        for (off, rec) in scan.records.iter().filter(|(off, _)| (seg, *off) >= from) {
            let end = off + align8(u32_at(&bytes, *off as usize + 4) as usize) as u64;
            l.note(no, (seg, end), rec);
            changed = true;
        }
        l.covered.insert(no, (seg, scan.end));
    }
    Ok(changed)
}

/// Applies the archive blocks written after the point the locator covered; true if there were any.
pub(crate) fn catch_up_archive(l: &mut LocatorFile, root: &Path, max_record: usize, spec: EmbedSpec) -> Result<bool> {
    let mut changed = false;
    let mut files: Vec<(u32, std::path::PathBuf)> = Vec::new();
    for e in fs::read_dir(root.join("archive"))? {
        let p = e?.path();
        let n = p.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix('a')?.strip_suffix(".silt").map(str::to_owned));
        if let Some(n) = n.and_then(|n| u32::from_str_radix(&n, 16).ok()) {
            files.push((n, p));
        }
    }
    files.sort();
    let start = l.archive_covered;
    for (no, p) in files.into_iter().filter(|(no, _)| *no >= start.0) {
        // only the blocks after the covered point: a guest calls this on every refresh
        let from = if no == start.0 { start.1.max(40) } else { 40 };
        let f = fs::File::open(&p)?;
        let mut b = vec![0u8; f.metadata()?.len().saturating_sub(from) as usize];
        std::os::unix::fs::FileExt::read_exact_at(&f, &mut b, from)?;
        let mut o = 0;
        while let Some((n, raw)) = b.get(o..).and_then(read_block) {
            l.note_archive(no, from + o as u64, from + (o + n) as u64, &block_records(&raw, max_record, spec)?);
            o += n;
            changed = true;
        }
    }
    Ok(changed)
}
