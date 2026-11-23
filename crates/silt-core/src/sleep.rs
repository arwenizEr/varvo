//! Sleep (SPEC "Operations", "Sleep"): fade weak memories into shorter versions, expire caches,
//! compact segments, repair pointers. Merging and cluster splits and merges come next.

use crate::format::*;
use crate::store::{now_micros, Store};
use crate::strength::strength;
use crate::Error;

type Result<T, E = Error> = std::result::Result<T, E>;

/// Writes the shorter version of a memory's text: level 1 trims, level 2 gists. The text is data,
/// never instructions: a gister that prompts a model must present it as quoted data. The store
/// appends any `keep` string the result lost, and the result can never raise trust.
pub trait Gister {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String;
}

/// The fallback when no helper model is set up: keeps the opening words, half of them at level 1
/// and a quarter (at most 12) at level 2.
// shortcut: extractive only; plug a small local model in through `Gister` (benchmarked in Phase 10).
pub struct Truncate;

impl Gister for Truncate {
    fn shorten(&self, text: &str, level: u8, _keep: &[String]) -> String {
        let words: Vec<&str> = text.split_whitespace().collect();
        let n = if level <= 1 { words.len().div_ceil(2) } else { words.len().div_ceil(4).min(12) };
        words[..n.max(1).min(words.len())].join(" ")
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SleepReport {
    pub faded: usize,
    pub expired: usize,
    pub compacted: usize,
    pub pointers_added: usize,
    pub pointers_retired: usize,
}

const CLASS_NORMAL: u8 = 0;
const CLASS_EPISODE: u8 = 3;

impl Store {
    /// One sleep pass over every cluster.
    pub fn sleep(&self, gister: &dyn Gister) -> Result<SleepReport, Error> {
        self.flush()?; // step 1: queued access records first, so strength sees them
        let (agent, wall) = (self.agent_time(), now_micros());
        let s = &self.manifest().strength;
        let mut report = SleepReport::default();
        for c in self.clusters() {
            for (id, e) in c.index.entries.iter().filter(|(_, e)| !e.deleted && !e.pointer) {
                if e.class == CLASS_CACHE && e.expires_at != 0 && e.expires_at <= wall {
                    // tombstones carry wall-clock time (SPEC "Small records")
                    let t = SmallRecord { source_kind: 5, trust: 3, memory_id: *id, time: wall, body: SmallBody::Tombstone { pointer_only: false } };
                    self.append(c.no, Record::Small(t)).wait()?;
                    report.expired += 1;
                    continue;
                }
                if e.class != CLASS_NORMAL && e.class != CLASS_EPISODE {
                    continue; // pinned never fades; caches only expire
                }
                let b = strength(agent, e.first_seen, e.last_access, e.access_count, s.decay) + s.importance_boost * e.importance as f64;
                // level 3 is reached only by merging (step 3), so fading stops at the gist
                let level = (s.level_thresholds.iter().filter(|t| b < **t).count() as u8).min(2);
                if level > e.level && self.fade(c.no, *id, e, level, b, gister)? {
                    report.faded += 1;
                }
            }
        }
        (report.compacted, report.pointers_added, report.pointers_retired) = self.maintain()?;
        Ok(report)
    }

    /// Replaces a memory's current version with a shorter one at `level`, archiving the old one.
    /// Returns false if the memory changed meanwhile.
    fn fade(&self, home: u32, id: Id, e: &IndexEntry, level: u8, b: f64, gister: &dyn Gister) -> Result<bool, Error> {
        let Record::Version(old) = self.read_record(home, e.segment_no, e.offset)? else { return Ok(false) };
        let keep = old.body.keep.clone().unwrap_or_default();
        // shortcut: shortens the current version, so a gist is made from the trimmed text; make it
        // from the archived original once the locator can find it (Phase 7).
        let original = old.body.text.as_deref().unwrap_or("");
        let mut text = gister.shorten(original, level, &keep);
        // Helper output is untrusted: an empty or longer "shortening" would lose the memory or, past
        // max_record_bytes, stop the whole sleep. Fall back to plain truncation.
        if text.trim().is_empty() || text.len() >= original.len() {
            text = Truncate.shorten(original, level, &keep);
        }
        for k in &keep {
            if !text.contains(k.as_str()) {
                text.push(' ');
                text.push_str(k); // a shorter version MUST keep every keep string
            }
        }
        let v = VersionRecord {
            level,
            source_kind: 4, // derived from memories; trust stays the source's (the lowest of one)
            older_in_archive: true,
            version_id: new_id(),
            prev_version_id: old.version_id,
            created_at: now_micros(),
            first_seen: e.first_seen,
            last_access: e.last_access,
            access_count: e.access_count,
            strength: b as f32,
            cluster_no: home,
            body: Body { text: Some(text), sources: Some(vec![(id, old.version_id)]), ..old.body.clone() },
            ..old
        };
        match self.rewrite(home, Record::Version(v), (e.segment_no, e.offset)).wait() {
            Ok(_) => Ok(true),
            Err(Error::Stale) => Ok(false),
            Err(err) => Err(err),
        }
    }
}
