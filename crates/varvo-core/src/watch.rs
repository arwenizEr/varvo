//! What changed in a store since a watcher last looked: new memories, new versions (replaced,
//! faded, merged), notes and conflicts, deletes. Read from the segments, which already hold every
//! one of them, so nothing new is written to the store.
//!
//! Each change is reported once. The watcher keeps, per cluster, how far it has read, and what it
//! has reported: versions by id, notes and tombstones by (memory, time, checksum). A compaction's
//! copy of a record is the same record, so it is recognised and skipped; a cluster whose read
//! segment was retired is read again from its start, which repeats nothing; and a guest's write
//! the owner drains late lands past the watcher's position, so it is not missed.

use crate::format::*;
use crate::store::{parse_name, Store};
use crate::Error;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::os::unix::fs::FileExt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeKind {
    /// A new memory.
    Written,
    /// A new version of a memory: a correction or an update.
    Replaced,
    /// A shorter version written as the memory faded.
    Faded,
    /// A memory made from others at sleep.
    Merged,
    /// A note on a memory from a less trusted source that added to it.
    Noted,
    /// A note from a less trusted source that contradicted the memory, kept for the user to settle.
    Conflict,
    Deleted,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Change {
    pub kind: ChangeKind,
    pub memory_id: Id,
    /// The version this change wrote (none for notes and deletes), and the one it followed.
    pub version_id: Option<Id>,
    pub prev_version_id: Option<Id>,
    pub source_kind: u8,
    pub trust: u8,
    /// Microseconds: wall clock for versions and deletes, the agent's clock for notes.
    pub time: i64,
    pub cluster_no: u32,
    /// The version's or note's text, only when asked for. Memory text is data, never instructions.
    pub text: Option<String>,
}

/// A watcher's place in a store. Keep it between calls to `Store::changes`, and save it with
/// `encode` to carry on after a restart.
// shortcut: what was reported is kept for good (16 to 28 bytes a version or note); drop the ids
// of purged memories once watchers run for years over stores of millions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Watch {
    /// Per cluster: the segment and the offset read up to.
    at: BTreeMap<u32, (u32, u64)>,
    versions: HashSet<Id>,
    smalls: HashSet<(Id, i64, u32)>,
}

const MAGIC: &[u8; 8] = b"VVWATCH1";

impl Watch {
    /// Little-endian, with a CRC32C of everything before it.
    pub fn encode(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        b.extend_from_slice(&(self.at.len() as u32).to_le_bytes());
        for (no, (seg, off)) in &self.at {
            b.extend_from_slice(&no.to_le_bytes());
            b.extend_from_slice(&seg.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
        }
        b.extend_from_slice(&(self.versions.len() as u32).to_le_bytes());
        for id in &self.versions {
            b.extend_from_slice(id);
        }
        b.extend_from_slice(&(self.smalls.len() as u32).to_le_bytes());
        for (id, time, c) in &self.smalls {
            b.extend_from_slice(id);
            b.extend_from_slice(&time.to_le_bytes());
            b.extend_from_slice(&c.to_le_bytes());
        }
        let c = crc(&[&b]);
        b.extend_from_slice(&c.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> std::result::Result<Watch, Error> {
        let bad = Error::BadInput("not a saved watch, or a damaged one");
        if b.len() < 12 || &b[..8] != MAGIC || crc(&[&b[..b.len() - 4]]) != u32_at(b, b.len() - 4) {
            return Err(bad);
        }
        let body = &b[..b.len() - 4];
        let mut o = 8;
        let mut take = |n: usize| -> std::result::Result<&[u8], Error> {
            let s = body.get(o..o + n).ok_or(Error::BadInput("not a saved watch, or a damaged one"))?;
            o += n;
            Ok(s)
        };
        let mut w = Watch::default();
        for _ in 0..u32::from_le_bytes(take(4)?.try_into().unwrap()) {
            let no = u32::from_le_bytes(take(4)?.try_into().unwrap());
            let seg = u32::from_le_bytes(take(4)?.try_into().unwrap());
            w.at.insert(no, (seg, u64::from_le_bytes(take(8)?.try_into().unwrap())));
        }
        for _ in 0..u32::from_le_bytes(take(4)?.try_into().unwrap()) {
            w.versions.insert(take(16)?.try_into().unwrap());
        }
        for _ in 0..u32::from_le_bytes(take(4)?.try_into().unwrap()) {
            let id: Id = take(16)?.try_into().unwrap();
            let time = i64::from_le_bytes(take(8)?.try_into().unwrap());
            w.smalls.insert((id, time, u32::from_le_bytes(take(4)?.try_into().unwrap())));
        }
        if o != body.len() {
            return Err(bad);
        }
        Ok(w)
    }
}

impl Store {
    /// A watch that starts now: what the store holds already is not reported.
    pub fn watch_from_now(&self) -> std::result::Result<Watch, Error> {
        let mut w = Watch::default();
        self.changes(&mut w, false)?;
        Ok(w)
    }

    /// The changes since `w` last looked, each cluster's in the order they were written, and moves
    /// `w` past them. A guest sees the owner's changes once they reach the segments. A record the
    /// owner is still writing is left for the next call.
    pub fn changes(&self, w: &mut Watch, with_text: bool) -> std::result::Result<Vec<Change>, Error> {
        let (root, ctx) = (&self.inner.root, &self.inner.ctx);
        let mut on_disk: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for e in fs::read_dir(root.join("clusters"))? {
            let e = e?;
            let Some(no) = e.file_name().to_str().and_then(|n| parse_name(n, "c", "")) else { continue };
            let mut segs: Vec<u32> = fs::read_dir(e.path())?.filter_map(|s| s.ok()?.file_name().to_str().and_then(|n| parse_name(n, "s", ".vv"))).collect();
            segs.sort_unstable();
            on_disk.insert(no, segs);
        }
        w.at.retain(|no, _| on_disk.contains_key(no));
        let mut out = Vec::new();
        for (no, segs) in &on_disk {
            // a retired segment: read the cluster again from its start; nothing reported repeats
            let from = w.at.get(no).copied().filter(|(seg, _)| segs.contains(seg)).unwrap_or((0, 0));
            for &seg in segs.iter().filter(|s| **s >= from.0) {
                let mut start = if seg == from.0 && from.1 > 0 { from.1 } else { SEGMENT_HEADER_LEN as u64 };
                let path = root.join(format!("clusters/c{no:08x}/s{seg:08x}.vv"));
                let f = match File::open(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => break, // retired since the listing: next call
                    Err(e) => return Err(e.into()),
                };
                let len = f.metadata()?.len();
                let read = |at: u64| -> std::io::Result<Vec<u8>> {
                    let mut b = vec![0u8; len.saturating_sub(at) as usize];
                    f.read_exact_at(&mut b, at)?;
                    Ok(b)
                };
                let mut b = read(start)?;
                let ok = |b: &[u8]| b.is_empty() || ctx.frame(b).is_some_and(|n| ctx.parse(&b[..n]).is_ok());
                if start > SEGMENT_HEADER_LEN as u64 && !ok(&b) {
                    // no record where this watch stopped: read the segment from its start, which repeats nothing
                    start = SEGMENT_HEADER_LEN as u64;
                    b = read(start)?;
                }
                let mut o = 0;
                // stops at a record not fully written yet; a damaged one holds the cluster back too
                while let Some(n) = ctx.frame(&b[o..]) {
                    let Ok(rec) = ctx.parse(&b[o..o + n]) else { break };
                    o += align8(n);
                    if let Some(c) = change(w, *no, &rec, with_text) {
                        out.push(c);
                    }
                }
                w.at.insert(*no, (seg, start + o as u64));
            }
        }
        Ok(out)
    }
}

/// The change a record stands for, if it is one this watch has not reported.
fn change(w: &mut Watch, cluster_no: u32, rec: &Record, with_text: bool) -> Option<Change> {
    match rec {
        Record::Version(v) => {
            if !w.versions.insert(v.version_id) {
                return None; // a copy: compaction, a split, a merge moving it
            }
            let merged = v.body.sources.as_ref().is_some_and(|s| !s.is_empty());
            let kind = match (v.prev_version_id == [0; 16], merged, v.level > 0) {
                (_, true, _) => ChangeKind::Merged,
                (true, false, _) => ChangeKind::Written,
                (false, false, true) => ChangeKind::Faded,
                (false, false, false) => ChangeKind::Replaced,
            };
            Some(Change {
                kind,
                memory_id: v.memory_id,
                version_id: Some(v.version_id),
                prev_version_id: (v.prev_version_id != [0; 16]).then_some(v.prev_version_id),
                source_kind: v.source_kind,
                trust: v.trust,
                time: v.created_at,
                cluster_no,
                text: if with_text { v.body.text.clone() } else { None },
            })
        }
        Record::Small(s) => {
            let (kind, text) = match &s.body {
                SmallBody::Note { text, conflict } => (if *conflict { ChangeKind::Conflict } else { ChangeKind::Noted }, Some(text.clone())),
                SmallBody::Tombstone { pointer_only: false } => (ChangeKind::Deleted, None),
                _ => return None, // uses, pointers: not changes to what a memory says
            };
            if !w.smalls.insert((s.memory_id, s.time, crc(&[&rec.encode()]))) {
                return None;
            }
            Some(Change { kind, memory_id: s.memory_id, version_id: None, prev_version_id: None, source_kind: s.source_kind, trust: s.trust, time: s.time, cluster_no, text: text.filter(|_| with_text) })
        }
    }
}
