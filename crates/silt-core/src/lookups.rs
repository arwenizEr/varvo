//! Lookups through the locator (SPEC "Recall detail, cache lookup and replay") and focus (SPEC "Focus").

use crate::format::*;
use crate::store::{now_micros, Store};
use crate::strength::strength;
use crate::Error;
use sha2::{Digest, Sha256};

type Result<T, E = Error> = std::result::Result<T, E>;

/// The cache key of a tool call: SHA-256 of the tool name, one zero byte, then the arguments as
/// the caller writes them in a fixed order (for example JSON with sorted keys).
pub fn cache_key(tool: &str, args: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(tool.as_bytes());
    h.update([0]);
    h.update(args.as_bytes());
    h.finalize().into()
}

impl Store {
    /// The cached result of a tool call, if one is stored and has not expired.
    pub fn cache_get(&self, tool: &str, args: &str) -> Result<Option<VersionRecord>> {
        let key = cache_key(tool, args);
        let id = self.inner.locator.read().unwrap().cache_keys.get(&key).copied();
        let Some(id) = id else { return Ok(None) };
        let now = now_micros();
        Ok(self.current(id)?.map(|(_, _, v)| v).filter(|v| v.class == CLASS_CACHE && v.body.cache_key == Some(key) && (v.expires_at == 0 || v.expires_at > now)))
    }

    /// An older version of a memory from the archive: the newest at `level`, or with no level the
    /// most detailed one. The memory itself does not change; the lookup counts as one use.
    pub fn recall_detail(&self, id: Id, level: Option<u8>) -> Result<Option<VersionRecord>> {
        let found = self.archived_version(id, level)?;
        if found.is_some() {
            if let Some((home, _, _)) = self.current(id)? {
                let use_ = SmallRecord { source_kind: 5, trust: 3, memory_id: id, time: self.agent_time(), body: SmallBody::Access };
                self.append_unacknowledged(home, Record::Small(use_));
            }
        }
        Ok(found)
    }

    /// `recall_detail` without counting a use.
    pub(crate) fn archived_version(&self, id: Id, level: Option<u8>) -> Result<Option<VersionRecord>> {
        if self.current(id)?.is_none() {
            return Ok(None); // deleted: hidden at once, before sleep removes it
        }
        let archived = self.inner.locator.read().unwrap().memories.get(&id).map(|m| m.archived.clone()).unwrap_or_default();
        // newest first, so the first match (or the first lowest level) is the newest
        let pick = match level {
            Some(l) => archived.iter().rev().find(|a| a.level == l),
            None => archived.iter().rev().min_by_key(|a| a.level),
        };
        let Some(a) = pick else { return Ok(None) };
        Ok(self.read_archive(a.archive_no, a.offset)?.into_iter().find_map(|r| match r {
            Record::Version(v) if v.version_id == a.version_id => Some(v),
            _ => None,
        }))
    }

    /// The current versions of a session's memories, in write order.
    pub fn replay(&self, session_no: u64) -> Result<Vec<VersionRecord>> {
        let ids: Vec<Id> = self.inner.locator.read().unwrap().sessions.get(&session_no).map(|s| s.iter().copied().collect()).unwrap_or_default();
        let mut out = Vec::new();
        for id in ids {
            if let Some((_, _, v)) = self.current(id)? {
                out.push(v);
            }
        }
        Ok(out)
    }

    /// The working-memory list: what recall returned lately, plus pinned entries.
    pub fn focus(&self) -> Vec<FocusEntry> {
        self.inner.focus.lock().unwrap().clone()
    }

    /// Keeps a memory in focus until agent time `until` (adding it if needed).
    pub fn focus_pin(&self, id: Id, until: i64) {
        let now = self.agent_time();
        let mut f = self.inner.focus.lock().unwrap();
        match f.iter_mut().find(|e| e.memory_id == id) {
            Some(e) => e.pinned_until = until,
            None => f.push(FocusEntry { memory_id: id, added_at: now, pinned_until: until }),
        }
    }

    pub fn focus_remove(&self, id: Id) {
        self.inner.focus.lock().unwrap().retain(|e| e.memory_id != id);
    }

    /// Adds memories recall returned; when focus is over `focus.max_entries`, drops the weakest
    /// entry that is not pinned.
    pub(crate) fn focus_add(&self, ids: &[Id], agent: i64) {
        let max = self.manifest().focus.max_entries as usize;
        let mut f = self.inner.focus.lock().unwrap();
        for id in ids {
            match f.iter_mut().find(|e| e.memory_id == *id) {
                Some(e) => e.added_at = agent,
                None => f.push(FocusEntry { memory_id: *id, added_at: agent, pinned_until: 0 }),
            }
        }
        let s = &self.manifest().strength;
        while f.len() > max {
            let weakest = f
                .iter()
                .enumerate()
                .filter(|(_, e)| e.pinned_until <= agent)
                .map(|(i, e)| (i, self.entry(e.memory_id).map_or(f64::MIN, |x| strength(agent, x.first_seen, x.last_access, x.access_count, s.decay) + s.importance_boost * x.importance as f64)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            match weakest {
                Some((i, _)) => drop(f.remove(i)),
                None => break, // everything is pinned
            }
        }
    }

    /// A memory's merged index entry in its home cluster.
    fn entry(&self, id: Id) -> Option<IndexEntry> {
        let home = self.inner.locator.read().unwrap().memories.get(&id)?.home;
        let c = self.inner.cluster(home)?;
        let g = c.read().unwrap();
        g.index.entries.get(&id).filter(|e| !e.deleted && !e.pointer).copied()
    }
}
