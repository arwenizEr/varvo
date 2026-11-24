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
                let m = self.memories.get_or_default(v.memory_id);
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
            Record::Small(SmallRecord { memory_id, body: SmallBody::Pointer { .. }, .. }) => self.memories.get_or_default(*memory_id).pointer = no,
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
                let m = self.memories.get_or_default(v.memory_id);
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
    let mut saved = fs::read(root.join("locator.silt")).ok().and_then(|b| LocatorFile::decode(&b, store_id).ok());
    // its words are in words.silt, written first; without that file they must come from the records,
    // unless the locator still holds them itself (a store from before words.silt)
    // checked whole here; a word that fails to read later is only skipped (see `file_word`)
    let words_ok = crate::os_io::read_once(&root.join("words.silt")).ok().and_then(|b| WordsFile::decode(&b, store_id).ok());
    if let Some(s) = saved.as_mut() {
        s.words_all = words_ok.is_none() && !s.terms.is_empty();
    }
    if words_ok.is_none() && saved.as_ref().is_some_and(|s| !s.words_all) {
        saved = None;
    }
    let mut changed = saved.is_none();
    let mut l = saved.unwrap_or(LocatorFile { words_all: true, ..Default::default() });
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
    let mut l = LocatorFile { words_all: true, ..Default::default() };
    for (no, c) in clusters {
        catch_up_cluster(&mut l, *no, &c.read().unwrap(), max_record, spec)?;
    }
    catch_up_archive(&mut l, root, max_record, spec)?;
    Ok(l)
}

/// The clusters `words.silt` lists for each of `words` (SPEC "Words"), with one open of the file;
/// none for a word it lacks, or one that fails to read (it only loses its exact-word clusters).
pub(crate) fn file_words(root: &Path, store_id: Id, words: &[String]) -> Vec<Vec<u32>> {
    let one = |f: &fs::File, word: &str| -> Result<Vec<u32>> {
        let read = |at: u64, len: usize| -> Result<Vec<u8>> {
            let mut b = vec![0u8; len];
            std::os::unix::fs::FileExt::read_exact_at(f, &mut b, at)?;
            Ok(b)
        };
        let (blocks, _) = decode_words_header(&read(0, WORDS_HEADER_LEN)?, store_id)?;
        let at = |i: u64| WORDS_HEADER_LEN as u64 + i * TERMS_BLOCK_LEN as u64;
        Ok(match crate::store::hashed_list(&read, &at, blocks as u64 * TERMS_SLOTS as u64, word)? {
            Some(b) => decode_words_list(&b)?.1,
            None => Vec::new(),
        })
    };
    match fs::File::open(root.join("words.silt")) {
        Ok(f) => words.iter().map(|w| one(&f, w).unwrap_or_default()).collect(),
        Err(_) => vec![Vec::new(); words.len()],
    }
}

/// Every word and its clusters: `words.silt`'s and those noted since, or (`words_all`) the
/// noted ones alone. What a save writes as the new `words.silt`.
pub(crate) fn all_words(root: &Path, store_id: Id, l: &LocatorFile) -> Result<BTreeMap<String, Vec<u32>>> {
    let mut words = if l.words_all { BTreeMap::new() } else { WordsFile::decode(&crate::os_io::read_once(&root.join("words.silt"))?, store_id)?.words };
    for (w, cs) in &l.terms {
        let have = words.entry(w.clone()).or_default();
        cs.iter().for_each(|c| crate::store::insert_sorted(have, *c));
    }
    Ok(words)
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
