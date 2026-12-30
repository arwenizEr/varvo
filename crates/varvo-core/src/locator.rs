//! The locator: where each memory, exact word, cache key and session lives.
//! Kept in RAM, saved with the other caches, caught up from what it had not covered on open.

use crate::cachefile::CacheFile;
use crate::format::*;
use crate::store::{terms_of, Cluster};
use crate::Error;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

type Result<T, E = Error> = std::result::Result<T, E>;

impl LocatorFile {
    /// Where memory `id` lives: noted since `places.vv` was written, else its row there. A row
    /// that fails to read counts as none.
    pub(crate) fn memory(&self, id: &Id) -> Option<LocatorMemory> {
        match (self.memories.get(id), &self.places) {
            (Some(m), _) => Some(m.clone()),
            (None, Some(_)) if *id > self.places_last => None,
            (None, Some((path, store_id, keys))) => file_place(path, *store_id, keys.as_deref(), id).ok().flatten(),
            (None, None) => None,
        }
    }

    /// Memory `id`'s entry to change, brought into RAM from `places.vv` first.
    fn memory_mut(&mut self, id: Id) -> &mut LocatorMemory {
        if self.memories.get(&id).is_none() && id <= self.places_last {
            if let Some((path, store_id, keys)) = &self.places {
                match file_place(path, *store_id, keys.as_deref(), &id) {
                    Ok(Some(m)) => drop(self.memories.insert(id, m)),
                    Ok(None) => {}
                    Err(_) => self.places_failed = true, // the next save rebuilds, so nothing wrong is written
                }
            }
        }
        self.memories.entry(id).or_default()
    }

    /// `note` for many records, reading `places.vv` through one open: a compaction's copies.
    pub(crate) fn note_many(&mut self, no: u32, covered: (u32, u64), recs: &[Record]) {
        if let Some((path, store_id, keys)) = &self.places {
            let want: Vec<Id> = recs.iter().map(Record::memory_id).filter(|id| *id <= self.places_last && !self.memories.contains_key(id)).collect();
            if !want.is_empty() {
                let (store_id, mut failed) = (*store_id, false);
                match CacheFile::open(path, keys.as_deref()) {
                    Ok(f) => {
                        for id in want {
                            match file_place_in(&f, store_id, &id) {
                                Ok(m) => drop(self.memories.insert(id, m.unwrap_or_default())), // as memory_mut would
                                Err(_) => failed = true,
                            }
                        }
                    }
                    Err(_) => failed = true,
                }
                self.places_failed |= failed; // the next save rebuilds, so nothing wrong is written
            }
        }
        for r in recs {
            self.note(no, covered, r);
        }
    }

    /// Applies one record that cluster `no` now holds; `covered` is where that cluster's records now end.
    pub(crate) fn note(&mut self, no: u32, covered: (u32, u64), rec: &Record) {
        self.covered.insert(no, covered);
        match rec {
            Record::Version(v) => {
                let m = self.memory_mut(v.memory_id);
                m.home = no;
                if m.pointer == no {
                    m.pointer = 0; // it moved in
                }
                // a cluster may lose a term later; recall checks that cluster's own index
                for t in terms_of(v) {
                    crate::store::insert_sorted(self.terms.entry(t).or_default(), no);
                }
                if let Some(k) = v.body.cache_key {
                    self.cache_keys.insert(k, v.memory_id);
                }
            }
            Record::Small(SmallRecord { memory_id, body: SmallBody::Pointer { .. }, .. }) => self.memory_mut(*memory_id).pointer = no,
            Record::Small(SmallRecord { memory_id, body: SmallBody::Tombstone { pointer_only: true }, .. }) => {
                if self.memory(memory_id).is_some_and(|m| m.pointer == no) {
                    self.memory_mut(*memory_id).pointer = 0;
                }
            }
            Record::Small(_) => {}
        }
    }

    /// Applies one archive block at (`archive_no`, `offset`), ending at `end`.
    pub(crate) fn note_archive(&mut self, archive_no: u32, offset: u64, end: u64, records: &[Record]) {
        for r in records {
            if let Record::Version(v) = r {
                let m = self.memory_mut(v.memory_id);
                if !m.archived.iter().any(|a| a.version_id == v.version_id) {
                    m.archived.push(ArchivedAt { version_id: v.version_id, level: v.level, archive_no, offset });
                }
            }
        }
        self.archive_covered = (archive_no, end);
    }
}

/// The records in an archive block's raw bytes.
pub(crate) fn block_records(raw: &[u8], ctx: &crate::store::Ctx) -> Result<Vec<Record>> {
    let (mut out, mut o) = (Vec::new(), 0);
    while o < raw.len() {
        let len = ctx.frame(&raw[o..]).ok_or(FormatError::BadChecksum)?;
        out.push(ctx.parse_plain(&raw[o..o + len])?);
        o += align8(len);
    }
    Ok(out)
}

/// Loads `locator.vv` and catches it up from every record and archive block after the points it
/// had covered. A missing or damaged file covers nothing, so it is rebuilt from everything.
/// Also returns whether catching up changed it, and what the file covers (`None` when rebuilt).
pub(crate) fn open(root: &Path, store_id: Id, clusters: &BTreeMap<u32, Cluster>, ctx: &crate::store::Ctx) -> Result<(LocatorFile, bool, Option<BTreeMap<u32, (u32, u64)>>)> {
    let mut saved = crate::cachefile::read(&root.join("locator.vv"), ctx.keys()).ok().and_then(|b| LocatorFile::decode(&b, store_id).ok());
    // its words are in words.vv, written first; without that file they must come from the records,
    // unless the locator still holds them itself (a store from before words.vv). Both files are
    // checked whole, streamed: RAM holds neither.
    let words_ok = words_check(&root.join("words.vv"), store_id, ctx.keys()).is_ok();
    let places = root.join("places.vv");
    let (places_ok, places_last) = match places_head(&places, store_id, ctx.keys()) {
        Ok(last) => (true, last),
        Err(_) => (false, Id::default()),
    };
    if let Some(s) = saved.as_mut() {
        s.words_all = !words_ok && !s.terms.is_empty();
        s.places = (places_ok && s.memories.is_empty()).then(|| (places.clone(), store_id, ctx.keys.clone()));
        s.places_last = places_last;
    }
    if saved.as_ref().is_some_and(|s| (!words_ok && !s.words_all) || (!places_ok && s.memories.is_empty())) {
        saved = None;
    }
    let mut changed = saved.is_none();
    let mut l = saved.unwrap_or(LocatorFile { words_all: true, ..Default::default() });
    l.covered.retain(|no, _| clusters.contains_key(no));
    let on_file = (!changed).then(|| l.covered.clone());
    for (no, c) in clusters {
        changed |= catch_up_cluster(&mut l, *no, c, ctx)?;
    }
    changed |= catch_up_archive(&mut l, root, ctx)?;
    settle(&mut l, clusters.iter().map(|(no, c)| Ok((*no, c.entries.all()?))))?;
    Ok((l, changed, on_file))
}

/// One slot as `words_check` holds it: 0 when empty, else a 32-bit digest of its hash, offset and
/// length (never 0), so the table takes 4 bytes a slot, not 16.
fn slot_digest(&(hash, off, len): &(u64, u32, u32)) -> u32 {
    if off == 0 {
        return 0;
    }
    crc(&[&hash.to_le_bytes(), &off.to_le_bytes(), &len.to_le_bytes()]) | 1
}

/// `words.vv` checked as `WordsFile::decode` checks it (every list's CRC, words sorted, each
/// in its slot, every slot accounted for), reading the lists in order through a buffer: RAM holds
/// a 4-byte digest per slot and one list, not the words.
fn words_check(path: &Path, store_id: Id, keys: Option<&crate::crypto::Keys>) -> Result<()> {
    use std::io::{BufReader, Read};
    let bad = |why| -> Error { FormatError::Invalid(why).into() };
    let f = CacheFile::open(path, keys)?;
    let len = f.len()? as usize;
    let mut r = BufReader::with_capacity(1 << 20, crate::cachefile::Stream(&f, 0, len as u64));
    let mut h = [0u8; WORDS_HEADER_LEN];
    r.read_exact(&mut h)?;
    let (blocks, count, lists) = decode_words_header(&h, store_id)?;
    if (WORDS_HEADER_LEN + blocks as usize * TERMS_BLOCK_LEN) > len {
        return Err(FormatError::Truncated.into());
    }
    let mut slots: Vec<u32> = Vec::with_capacity(blocks as usize * lists.slots_per_block());
    let mut block = vec![0u8; TERMS_BLOCK_LEN];
    for _ in 0..blocks {
        r.read_exact(&mut block)?;
        for s in decode_terms_block(&block, lists)? {
            if s.1 == 0 && s != (0, 0, 0) {
                return Err(bad("words slots"));
            }
            slots.push(slot_digest(&s));
        }
    }
    let (mut o, mut used, mut prev, mut list) = (WORDS_HEADER_LEN + blocks as usize * TERMS_BLOCK_LEN, 0usize, None::<String>, Vec::new());
    while o < len {
        list.clear();
        if lists == Lists::Compact {
            // the length's varint, a byte at a time, then the rest
            let mut byte = [0u8; 1];
            while list.len() < 5 && list.last().is_none_or(|b| b & 0x80 != 0) {
                if o + list.len() >= len {
                    return Err(FormatError::Truncated.into());
                }
                r.read_exact(&mut byte)?;
                list.push(byte[0]);
            }
            let mut p = 0;
            let total = list.len() + crate::format::varint_at(&list, &mut p)? as usize;
            if o + total > len {
                return Err(FormatError::Truncated.into());
            }
            let at = list.len();
            list.resize(total, 0);
            r.read_exact(&mut list[at..])?;
        } else {
            let mut n4 = [0u8; 4];
            r.read_exact(&mut n4)?;
            let n = u32::from_le_bytes(n4) as usize;
            if o + 8 + n > len {
                return Err(FormatError::Truncated.into());
            }
            list.extend_from_slice(&n4);
            list.resize(8 + n, 0);
            r.read_exact(&mut list[4..])?;
            let k = u32_at(&list, 4 + n) as usize;
            if lists == Lists::Packed {
                // k varints, each ending at a byte without its high bit, then the CRC
                let (mut ends, mut byte) = (0, [0u8; 1]);
                while ends < k {
                    if o + list.len() + 4 >= len {
                        return Err(FormatError::Truncated.into());
                    }
                    r.read_exact(&mut byte)?;
                    list.push(byte[0]);
                    ends += (byte[0] & 0x80 == 0) as usize;
                }
                let at = list.len();
                list.resize(at + 4, 0);
                r.read_exact(&mut list[at..])?;
            } else {
                if o + 12 + n + 4 * k > len {
                    return Err(FormatError::Truncated.into());
                }
                list.resize(12 + n + 4 * k, 0);
                r.read_exact(&mut list[8 + n..])?;
            }
        }
        let total = list.len();
        let (word, _) = decode_words_list(&list, lists)?;
        if prev.as_deref().is_some_and(|p| p >= word) {
            return Err(bad("words not sorted"));
        }
        let hash = term_hash(word.as_bytes());
        let slot_len = if lists == Lists::Compact { 0 } else { total as u32 };
        let (want, mut i, mut probed) = (slot_digest(&(lists.slot_hash(hash), o as u32, slot_len)), (hash % slots.len().max(1) as u64) as usize, 0);
        while slots.get(i) != Some(&want) {
            probed += 1;
            if slots.get(i).is_none_or(|s| *s == 0) || probed >= slots.len() {
                return Err(bad("word list not in its slot"));
            }
            i = (i + 1) % slots.len();
        }
        prev = Some(word.to_owned());
        used += 1;
        o += total;
    }
    let full = slots.iter().filter(|s| **s != 0).count();
    if full != used || full != count as usize {
        return Err(bad("words slots"));
    }
    Ok(())
}

/// `places.vv` checked as `PlacesFile::decode` checks it (every row and archived version, rows
/// ascending, ranges covering every archived entry), through a fixed buffer instead of decoded:
/// the last memory id it holds.
fn places_head(path: &Path, store_id: Id, keys: Option<&crate::crypto::Keys>) -> Result<Id> {
    let f = CacheFile::open(path, keys)?;
    let mut h = [0u8; PLACES_HEADER_LEN];
    f.read_exact_at(&mut h, 0)?;
    let (rows, archived) = decode_places_header(&h, store_id)?;
    let (rows, archived) = (rows as usize, archived as usize);
    if f.len()? != (PLACES_HEADER_LEN + (rows + archived) * PLACES_ROW_LEN) as u64 {
        return Err(FormatError::Truncated.into());
    }
    let bad = || -> Error { FormatError::Invalid("places row order").into() };
    let (mut next, mut last) = (0usize, None::<Id>);
    let mut buf = vec![0u8; (1 << 20) / PLACES_ROW_LEN * PLACES_ROW_LEN];
    let mut i = 0;
    while i < rows + archived {
        let n = (buf.len() / PLACES_ROW_LEN).min(rows + archived - i);
        let b = &mut buf[..n * PLACES_ROW_LEN];
        f.read_exact_at(b, (PLACES_HEADER_LEN + i * PLACES_ROW_LEN) as u64)?;
        for (k, r) in b.chunks(PLACES_ROW_LEN).enumerate() {
            if i + k < rows {
                let (id, _, _, first, count) = decode_places_row(r)?;
                if last.is_some_and(|l| l >= id) || first as usize != next {
                    return Err(bad());
                }
                (next, last) = (next + count as usize, Some(id));
            } else {
                decode_places_archived(r)?;
            }
        }
        i += n;
    }
    if next != archived {
        return Err(bad());
    }
    Ok(last.unwrap_or_default())
}

/// Home and pointer of every memory held in RAM, from the clusters' indexes:
/// records are replayed cluster by cluster, not in write order, so a memory that moved, or whose
/// pointer was retired and added again, can come out of the replay wrong.
pub(crate) fn settle(l: &mut LocatorFile, indexes: impl Iterator<Item = Result<(u32, IdTable<IndexEntry>)>>) -> Result<()> {
    let mut live: std::collections::HashMap<Id, (Option<u32>, u32)> = std::collections::HashMap::new();
    for x in indexes {
        let (no, t) = x?;
        for (id, e) in t.iter().filter(|(id, e)| !e.deleted && l.memories.contains_key(*id)) {
            let s = live.entry(*id).or_default();
            if e.pointer {
                s.1 = no;
            } else {
                s.0 = Some(no);
            }
        }
    }
    for (id, (home, pointer)) in live {
        let m = l.memories.get_mut(&id).unwrap();
        m.home = home.unwrap_or(m.home);
        m.pointer = pointer;
    }
    Ok(())
}

/// A locator built from nothing but the segments and the archive, as delete needs: it holds no
/// word of a memory that is gone.
pub(crate) fn rebuild(root: &Path, clusters: &BTreeMap<u32, crate::store::Shared>, ctx: &crate::store::Ctx) -> Result<LocatorFile> {
    let mut l = LocatorFile { words_all: true, ..Default::default() };
    for (no, c) in clusters {
        catch_up_cluster(&mut l, *no, &c.read().unwrap(), ctx)?;
    }
    catch_up_archive(&mut l, root, ctx)?;
    settle(&mut l, clusters.iter().map(|(no, c)| Ok((*no, c.read().unwrap().entries.all()?))))?;
    Ok(l)
}

/// Memory `id`'s row in `places.vv`: the last row first, since a new id is
/// later than every one written, then a binary search. The header is read each time: the
/// owner may have replaced the file since.
fn file_place(path: &Path, store_id: Id, keys: Option<&crate::crypto::Keys>, id: &Id) -> Result<Option<LocatorMemory>> {
    file_place_in(&CacheFile::open(path, keys)?, store_id, id)
}

/// `file_place` in a `places.vv` already open.
fn file_place_in(f: &CacheFile, store_id: Id, id: &Id) -> Result<Option<LocatorMemory>> {
    let read = |i: u64, len: usize| -> Result<Vec<u8>> {
        let mut b = vec![0u8; len];
        f.read_exact_at(&mut b, PLACES_HEADER_LEN as u64 + i * PLACES_ROW_LEN as u64)?;
        Ok(b)
    };
    let mut h = [0u8; PLACES_HEADER_LEN];
    f.read_exact_at(&mut h, 0)?;
    let (rows, _) = decode_places_header(&h, store_id)?;
    let row = |i: u64| -> Result<(Id, u32, u32, u32, u32)> { Ok(decode_places_row(&read(i, PLACES_ROW_LEN)?)?) };
    if rows == 0 || row(rows as u64 - 1)?.0 < *id {
        return Ok(None);
    }
    let (mut lo, mut hi) = (0u64, rows as u64);
    while lo < hi {
        let mid = (lo + hi) / 2;
        let (k, home, pointer, first, n) = row(mid)?;
        match k.cmp(id) {
            std::cmp::Ordering::Equal => {
                let b = read(rows as u64 + first as u64, n as usize * PLACES_ROW_LEN)?;
                let archived = b.chunks(PLACES_ROW_LEN).map(decode_places_archived).collect::<Result<Vec<_>, _>>()?;
                return Ok(Some(LocatorMemory { home, pointer, archived }));
            }
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
        }
    }
    Ok(None)
}

/// Every memory: `places.vv`'s with those noted since in their place, or (`places` is `None`)
/// the noted ones alone. What a save writes as the new `places.vv`.
pub(crate) fn all_places(l: &LocatorFile) -> Result<PlacesFile> {
    let mut p = match &l.places {
        Some((path, store_id, keys)) => PlacesFile::decode(&crate::cachefile::read_once(path, keys.as_deref())?, *store_id)?,
        None => PlacesFile::default(),
    };
    // one sorted merge, the noted ones winning, not an insert into the middle of the rows for each
    p.memories = std::mem::take(&mut p.memories).into_iter().chain(l.memories.iter().map(|(id, m)| (*id, m.clone()))).collect();
    Ok(p)
}

/// The clusters `words.vv` lists for each of `words`, with one open of the file;
/// none for a word it lacks, or one that fails to read (it only loses its exact-word clusters).
pub(crate) fn file_words(root: &Path, store_id: Id, keys: Option<&crate::crypto::Keys>, words: &[String]) -> Vec<Vec<u32>> {
    let one = |f: &CacheFile, word: &str| -> Result<Vec<u32>> {
        let read = |at: u64, len: usize| -> Result<Vec<u8>> {
            let mut b = vec![0u8; len];
            f.read_exact_at(&mut b, at)?;
            Ok(b)
        };
        let (blocks, _, lists) = decode_words_header(&read(0, WORDS_HEADER_LEN)?, store_id)?;
        let at = |i: u64| WORDS_HEADER_LEN as u64 + i * TERMS_BLOCK_LEN as u64;
        Ok(match crate::store::hashed_list(&read, &at, blocks as u64 * lists.slots_per_block() as u64, f.len()?, lists, word)? {
            Some(b) => decode_words_list(&b, lists)?.1,
            None => Vec::new(),
        })
    };
    match CacheFile::open(&root.join("words.vv"), keys) {
        Ok(f) => words.iter().map(|w| one(&f, w).unwrap_or_default()).collect(),
        Err(_) => vec![Vec::new(); words.len()],
    }
}

/// Every word and its clusters: `words.vv`'s and those noted since, or (`words_all`) the
/// noted ones alone. What a save writes as the new `words.vv`.
pub(crate) fn all_words(root: &Path, store_id: Id, keys: Option<&crate::crypto::Keys>, l: &LocatorFile) -> Result<BTreeMap<String, Vec<u32>>> {
    let mut words = if l.words_all { BTreeMap::new() } else { WordsFile::decode(&crate::cachefile::read_once(&root.join("words.vv"), keys)?, store_id)?.words };
    for (w, cs) in &l.terms {
        let have = words.entry(w.clone()).or_default();
        cs.iter().for_each(|c| crate::store::insert_sorted(have, *c));
    }
    Ok(words)
}

/// Applies cluster `no`'s records after the point the locator covered; true if there were any.
fn catch_up_cluster(l: &mut LocatorFile, no: u32, c: &Cluster, ctx: &crate::store::Ctx) -> Result<bool> {
    let (from, mut changed) = (l.covered.get(&no).copied().unwrap_or((0, 0)), false);
    for &seg in c.segments().iter().filter(|s| **s >= from.0) {
        // only past what the locator covered, as the cluster's own open reads (Cluster::open)
        let start = if seg == from.0 { from.1 } else { 0 };
        let bytes = crate::os_io::read_once_tail(&c.seg_path(seg), crate::format::SEGMENT_HEADER_LEN, start)?;
        let scan = ctx.scan_from(&bytes, start)?;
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
pub(crate) fn catch_up_archive(l: &mut LocatorFile, root: &Path, ctx: &crate::store::Ctx) -> Result<bool> {
    let mut changed = false;
    let start = l.archive_covered;
    for no in crate::cold::numbers(root)?.into_iter().filter(|no| *no >= start.0) {
        // only the blocks after the covered point: a guest calls this on every refresh
        let from = if no == start.0 { start.1.max(40) } else { 40 };
        if crate::cold::is_cold(root, no) && crate::cold::cold_len(root, no)? <= from {
            continue; // offloaded files never grow: nothing past the covered point to fetch
        }
        let f = fs::File::open(crate::cold::path(root, no, ctx)?)?;
        let mut b = vec![0u8; f.metadata()?.len().saturating_sub(from) as usize];
        std::os::unix::fs::FileExt::read_exact_at(&f, &mut b, from)?;
        let mut o = 0;
        while let Some((n, raw)) = b.get(o..).and_then(|x| next_block(x, ctx.keys.as_deref())) {
            if let Some(raw) = raw {
                l.note_archive(no, from + o as u64, from + (o + n) as u64, &block_records(&raw, ctx)?);
            }
            o += n;
            changed = true;
        }
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The streamed checks accept exactly what the full decoders accept, on real files and on
    /// thousands of damaged copies.
    #[test]
    fn streamed_checks_agree_with_the_decoders() {
        let root = std::env::temp_dir().join(format!("varvo-streamed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let mut m = crate::Manifest::new("t", 8, new_id(), 0);
        m.clusters.target_records = 40;
        let s = crate::Store::create(&root, &m).unwrap();
        let (store_id, m2) = (s.manifest().store_id(), s.manifest().clone());
        let ms: Vec<crate::NewMemory> = (0..600)
            .map(|i| crate::NewMemory { text: format!("note {i} about topic{} word{}", i % 13, i % 97), embedding: (0..8).map(|j| ((i * 7 + j * 3) as f32 * 0.37).sin()).collect(), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() })
            .collect();
        let ids = s.write_many(&ms).unwrap();
        s.delete(ids[5]).unwrap();
        s.sleep(&crate::Keep).unwrap();
        s.close().unwrap();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let tmp = root.join("mutated");
        for (name, full) in [("words.vv", true), ("places.vv", false)] {
            // the plain bytes, damaged and checked as a plain file: the layout is what is tested
            let good = crate::cachefile::read(&root.join(name), crate::store::test_keys(&m2).as_deref()).unwrap();
            let decodes = |b: &[u8]| if full { WordsFile::decode(b, store_id).is_ok() } else { PlacesFile::decode(b, store_id).is_ok() };
            let streams = |p: &Path| if full { words_check(p, store_id, None).is_ok() } else { places_head(p, store_id, None).is_ok() };
            fs::write(&tmp, &good).unwrap();
            assert!(decodes(&good) && streams(&tmp), "{name} as written");
            let mut refused = 0;
            for round in 0..3000 {
                let mut d = good.clone();
                match next() % 3 {
                    0 => {
                        let i = (next() % d.len() as u64) as usize;
                        d[i] ^= 1 << (next() % 8);
                    }
                    1 => d.truncate((next() % d.len() as u64) as usize),
                    _ => d.extend((0..1 + next() % 40).map(|_| next() as u8)),
                }
                fs::write(&tmp, &d).unwrap();
                let want = decodes(&d);
                assert_eq!(streams(&tmp), want, "{name}, round {round}");
                refused += !want as usize;
            }
            assert!(refused > 2500, "{name}: the mutations were mostly refused ({refused})");
        }
        fs::remove_dir_all(&root).unwrap();
    }
}
