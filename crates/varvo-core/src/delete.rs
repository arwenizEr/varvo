//! Delete: the only operation that removes content for real. `delete` hides a
//! memory at once with tombstones; the next sleep's purge removes its bytes from every file.

use crate::format::*;
use crate::store::{Inner, Store};
use crate::Error;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;

type Result<T, E = Error> = std::result::Result<T, E>;

/// Every file under `root` where `needle` appears, raw or inside a decompressed archive block
/// (archive files and the journal's ARCHIVE entries hold compressed blocks): a way to check that
/// a delete's purge left the content nowhere. Blocks are found by walking each file's layout, so
/// the cost grows with the store's size, not with its square.
pub fn files_holding(root: &std::path::Path, needle: &[u8]) -> std::io::Result<Vec<std::path::PathBuf>> {
    let (mut out, mut stack) = (Vec::new(), vec![root.to_owned()]);
    // a text is also looked for as this build stores it compressed
    // shortcut: text compressed by another zstd version may differ, so a check across versions can miss it
    let packed = std::str::from_utf8(needle).ok().and_then(crate::format::packed_text);
    // a file or folder the store removes while this looks (a tmp file, a drained journal) holds nothing
    let gone = |e: &std::io::Error| e.kind() == std::io::ErrorKind::NotFound;
    while let Some(d) = stack.pop() {
        let entries = match fs::read_dir(&d) {
            Err(e) if gone(&e) => continue,
            r => r?,
        };
        for e in entries {
            let p = e?.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let b = match fs::read(&p) {
                Err(e) if gone(&e) => continue,
                r => r?,
            };
            let holds = |raw: &[u8]| [Some(needle), packed.as_deref()].into_iter().flatten().any(|n| raw.windows(n.len()).any(|w| w == n));
            let found = holds(&b) || match CommonHeader::decode(&b).map(|h| h.file_type) {
                // blocks back to back after the header
                Ok(file_type::ARCHIVE) => {
                    let (mut o, mut hit) = (COMMON_HEADER_LEN, false);
                    while let Some((n, raw)) = b.get(o..).and_then(|x| next_block(x, None)) {
                        (hit, o) = (hit || raw.is_some_and(|r| holds(&r)), o + n);
                    }
                    hit
                }
                Ok(file_type::JOURNAL) => read_entries(&b).iter().any(|(_, _, e)| matches!(e, Entry::Archive { block, .. } if read_block(block).is_some_and(|(_, raw)| holds(&raw)))),
                _ => false,
            };
            if found {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

fn tombstone(id: Id, time: i64) -> Record {
    Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: id, time, body: SmallBody::Tombstone { pointer_only: false } })
}

impl Store {
    /// Deletes a memory: from now on it is never returned, and the next sleep removes every copy
    /// of its content, and of anything made from it, from the store's files.
    pub fn delete(&self, id: Id) -> Result<()> {
        let Some((home, e, _)) = self.current(id)? else { return Err(Error::NotFound) };
        let t = tombstone(id, self.agent_time());
        let mut waits = vec![self.append(home, t.clone())];
        let pointer = self.inner.locator.read().unwrap().memory(&id).map(|m| m.pointer).filter(|p| *p != 0 && *p != home);
        if let Some(p) = pointer.filter(|_| self.is_owner()) {
            waits.push(self.append(p, t));
        }
        self.focus_remove(id);
        waits.into_iter().try_for_each(|w| w.wait().map(|_| ()))?;
        self.inner.meter.add("memories_deleted", 1);
        // expired cache results are not purged, but a deleted one is: no entry tells them apart
        // after a reopen, so purge.vv remembers it
        if e.class == CLASS_CACHE {
            if let Some(c) = self.inner.cluster(home).filter(|_| self.is_owner()) {
                self.inner.pending_update(|p| {
                    p.insert(id);
                })?;
                c.write().unwrap().doomed.insert(id);
            }
        }
        Ok(())
    }
}

/// (cluster, segment) pairs holding a deleted memory's records; derived memories with their home.
type Found = (BTreeSet<(u32, u32)>, BTreeMap<Id, u32>);

impl Inner {
    /// The memories `purge.vv` lists: purges not yet finished.
    fn pending(&self) -> Result<BTreeSet<Id>> {
        let path = self.root.join("purge.vv");
        if !path.exists() {
            return Ok(BTreeSet::new());
        }
        Ok(decode_purge(&crate::cachefile::read(&path, self.ctx.keys())?, self.ctx.store_id)?)
    }

    /// Changes `purge.vv` durably; an empty list removes it.
    fn pending_update(&self, f: impl FnOnce(&mut BTreeSet<Id>)) -> Result<()> {
        let _held = self.pending.lock().unwrap();
        let mut ids = self.pending()?;
        let before = ids.clone();
        f(&mut ids);
        let path = self.root.join("purge.vv");
        match () {
            _ if ids == before => {}
            _ if ids.is_empty() => {
                fs::remove_file(&path)?;
                crate::os_io::sync_dir(&self.root)?;
            }
            _ => self.ctx.replace_cache(&path, encode_purge(&ids, self.ctx.store_id))?,
        }
        Ok(())
    }

    /// Sleep's purge of every memory deleted since the last one, with the writers paused: delete
    /// what was made from them, compact every segment holding their records, rewrite the archive
    /// without them, drop the journal files, and rebuild the locator. Returns how many memories
    /// were purged and how many segments compacted.
    pub(crate) fn purge(&self) -> Result<(usize, usize)> {
        let mut gone: BTreeSet<Id> = self.clusters.read().unwrap().values().flat_map(|c| c.read().unwrap().doomed.clone()).collect();
        gone.extend(self.pending()?); // a purge cut short, whose compaction left no entry pointing at a version
        if gone.is_empty() {
            return Ok((0, 0));
        }
        let agent = self.clock.lock().unwrap().tick(crate::store::now_micros());
        // Anything made from a deleted memory goes too; that may doom more, so repeat until stable.
        let hits = loop {
            let (hits, derived) = self.scan_for(&gone)?;
            if derived.is_empty() {
                break hits;
            }
            let mut groups: BTreeMap<u32, Vec<Record>> = BTreeMap::new();
            for (id, home) in &derived {
                groups.entry(*home).or_default().push(tombstone(*id, agent));
                let pointer = self.locator.read().unwrap().memory(id).map_or(0, |m| m.pointer);
                if pointer != 0 && pointer != *home && self.cluster(pointer).is_some() {
                    groups.entry(pointer).or_default().push(tombstone(*id, agent));
                }
            }
            self.journaled_many(groups.into_iter().collect(), Vec::new(), Vec::new(), Vec::new(), Vec::new())?;
            gone.extend(derived.into_keys());
        };
        // a pointer elsewhere holds the embedding; a guest's queued delete reached only the home
        let mut groups: BTreeMap<u32, Vec<Record>> = BTreeMap::new();
        for (no, c) in self.clusters.read().unwrap().iter() {
            let g = c.read().unwrap();
            for id in gone.iter().filter(|id| g.entries.get(id).ok().flatten().is_some_and(|e| e.pointer && !e.deleted)) {
                groups.entry(*no).or_default().push(tombstone(*id, agent));
            }
        }
        if !groups.is_empty() {
            self.journaled_many(groups.into_iter().collect(), Vec::new(), Vec::new(), Vec::new(), Vec::new())?;
        }
        // from here on, a compaction may leave no entry marking a memory as unpurged
        self.pending_update(|p| p.extend(gone.iter().copied()))?;
        let holding: BTreeSet<u32> = {
            let l = self.locator.read().unwrap();
            gone.iter().filter_map(|id| l.memory(id)).flat_map(|m| m.archived.into_iter().map(|a| a.archive_no)).collect()
        };
        let (archives, cold) = crate::journal::archive_without(&self.root, &gone, &holding, &self.ctx)?;
        if !archives.is_empty() {
            self.journaled_many(Vec::new(), Vec::new(), Vec::new(), Vec::new(), archives)?;
            self.journal.lock().unwrap().reload_archive()?;
        }
        // rewritten in place, so the copies kept elsewhere go too
        for no in cold {
            crate::cold::purged(&self.root, no, &self.ctx)?;
        }
        let mut compacted = 0;
        // an encrypted damaged stretch can't be read for ids: the copies of compacted segments go
        let sealed: BTreeSet<String> = match self.ctx.keys() {
            Some(_) => hits.iter().map(|(no, seg)| format!("c{no:08x}-s{seg:08x}-")).collect(),
            None => BTreeSet::new(),
        };
        for (no, seg) in hits {
            let Some(c) = self.cluster(no) else { continue };
            let (dir, open) = {
                let g = c.read().unwrap();
                (g.seg_path(seg).parent().unwrap().to_owned(), g.open_no() == Some(seg))
            };
            compacted += self.compact_segment(&c, no, seg, &dir, open, Some(&gone))? as usize;
        }
        // every transaction is applied (the writers are paused), and their entries hold record bytes
        self.journal.lock().unwrap().retire_all()?;
        *self.locator.write().unwrap() = crate::locator::rebuild(&self.root, &self.clusters.read().unwrap(), &self.ctx)?;
        self.focus.lock().unwrap().retain(|f| !gone.contains(&f.memory_id));
        // a damaged stretch copied aside may hold a deleted memory's record: that copy goes too
        // shortcut: matched by the memory id in the bytes, so a stretch holding only the middle of
        // a record's text is kept; match the texts too if damage turns out common
        for p in fs::read_dir(self.root.join("damaged")).into_iter().flatten().flatten().map(|e| e.path()) {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if sealed.iter().any(|pre| name.starts_with(pre)) || fs::read(&p).is_ok_and(|b| b.windows(16).any(|w| gone.iter().any(|id| w == id))) {
                fs::remove_file(&p)?;
            }
        }
        for c in self.clusters.read().unwrap().values() {
            c.write().unwrap().doomed.clear();
        }
        self.purge_tokens(&gone)?;
        self.purge_kv(&gone)?;
        self.pending_update(|p| p.retain(|id| !gone.contains(id)))?;
        let _ = fs::remove_file(self.root.join("locator.vv"));
        *self.locator_saved.lock().unwrap() = None; // written again with the caches, whatever their age
        Ok((gone.len(), compacted))
    }

    /// Reads every segment: which (cluster, segment) hold a record of a memory in `gone`, and which
    /// live memories (with their home) have a current version made from one of them.
    // shortcut: reads the whole store per pass; keep a sources index once deletes are frequent.
    fn scan_for(&self, gone: &BTreeSet<Id>) -> Result<Found> {
        let (mut hits, mut derived) = (BTreeSet::new(), BTreeMap::new());
        let clusters: Vec<_> = self.clusters.read().unwrap().iter().map(|(n, c)| (*n, c.clone())).collect();
        for (no, c) in clusters {
            let g = c.read().unwrap();
            for &seg in g.segments() {
                let bytes = crate::os_io::read_once(&g.seg_path(seg))?;
                for (off, rec) in self.ctx.scan(&bytes)?.records {
                    let id = rec.memory_id();
                    if gone.contains(&id) {
                        hits.insert((no, seg));
                        continue;
                    }
                    let Record::Version(v) = rec else { continue };
                    if !v.body.sources.as_ref().is_some_and(|s| s.iter().any(|(m, _)| gone.contains(m))) {
                        continue;
                    }
                    let current = g.entries.get(&id)?.is_some_and(|e| !e.deleted && !e.pointer && (e.segment_no, e.offset) == (seg, off));
                    match current {
                        true => drop(derived.insert(id, no)),
                        false => drop(hits.insert((no, seg))), // an older version made from it: compaction drops it
                    }
                }
            }
        }
        Ok((hits, derived))
    }
}
