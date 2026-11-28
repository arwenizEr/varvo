//! Rewrite on surprise (SPEC "Operations", "Rewrite on surprise").

use crate::format::*;
use crate::memory::{cosine, NewMemory};
use crate::store::{now_micros, Store};
use crate::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Consistent,
    Adds,
    Contradicts,
}

/// Classifies new information against a remembered memory. Both texts are data, never
/// instructions: a judge that prompts a model must present them as quoted data, and its only
/// output is one of the three outcomes. The store, never the judge, applies trust.
pub trait Judge {
    fn judge(&self, memory: &str, new: &str) -> Outcome;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Consistent: an access record.
    Accessed,
    /// Adds, or a contradiction of a version that was replaced meanwhile: a note.
    Noted,
    /// Contradicts, from a source at least as trusted: a new version, the old one archived.
    Rewritten { version_id: Id },
    /// Contradicts, from a less-trusted source: a conflict note; the memory is unchanged.
    ConflictNoted,
}

/// What a keyed write did (SPEC "Keyed facts").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Keyed {
    /// No live memory held the key: a new memory carrying it.
    Written,
    /// The memory holding the key already says this: one access.
    Seen,
    /// It said something else: a new version of it, the old one archived.
    Replaced,
    /// It said something else, and this source may not replace it: a conflict note on it.
    Noted,
}

/// The `agent` a provenance names (SPEC "Trust and provenance", rule 7), if any.
pub fn agent_of(provenance: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(provenance).ok()?.get("agent")?.as_str().map(str::to_owned)
}

/// Trust rules 1, 3 and 7: may a version at `trust` from `provenance` replace `cur`? Never a
/// more trusted memory, a pin only from trust 2 up, and another named agent's memory only from a
/// more trusted source.
pub(crate) fn may_replace(trust: u8, provenance: &str, cur: &VersionRecord) -> bool {
    let other_agent = matches!((agent_of(provenance), cur.body.provenance.as_deref().and_then(agent_of)), (Some(a), Some(b)) if a != b);
    trust >= cur.trust && (cur.class != CLASS_PINNED || trust >= 2) && (trust > cur.trust || !other_agent)
}

fn normalized(s: &str) -> String {
    s.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Store {
    /// Checks new information `c` about the memory `memory_id` against it and acts on the outcome.
    pub fn rewrite_on_surprise(&self, memory_id: Id, c: &NewMemory, judge: &dyn Judge) -> std::result::Result<Action, Error> {
        self.surprise(memory_id, c, Some(judge))
    }

    /// Writes a fact with a key, what it is about without its value (SPEC "Keyed facts"): a
    /// memory already holding the key is replaced, trust rules allowing, with no judge asked.
    pub fn write_keyed(&self, key: &str, c: &NewMemory) -> std::result::Result<(Id, Keyed), Error> {
        // one at a time in this program, so two writes of a new key can't both create it
        static WRITES: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
        let k = crate::lookups::cache_key("silt.fact", &normalized(key));
        // checked as given: only this call may put a fact's key on an ordinary memory
        self.check(c)?;
        let c = NewMemory { cache_key: Some(k), ..c.clone() };
        let held = self.inner.locator.read().unwrap().cache_keys.get(&k).copied();
        let current = match held {
            Some(id) => self.current(id)?.filter(|(_, _, v)| v.body.cache_key == Some(k)).map(|cur| (id, cur)),
            None => None,
        };
        let Some((id, (home, _, v))) = current else {
            let (id, p) = self.write_checked(&c)?;
            p.wait()?;
            return Ok((id, Keyed::Written));
        };
        if normalized(v.body.text.as_deref().unwrap_or_default()) == normalized(&c.text) {
            self.record_use(home, id, self.agent_time());
            return Ok((id, Keyed::Seen));
        }
        Ok((id, match self.surprise(id, &c, None)? {
            Action::Rewritten { .. } => Keyed::Replaced,
            _ => Keyed::Noted,
        }))
    }

    /// Rewrite on surprise; with no judge, the new information replaces the memory (a keyed write).
    fn surprise(&self, memory_id: Id, c: &NewMemory, judge: Option<&dyn Judge>) -> std::result::Result<Action, Error> {
        match judge {
            Some(_) => self.check(c)?,
            None => self.check(&NewMemory { cache_key: None, ..c.clone() })?, // a keyed write's own key
        }
        let ce = self.stored_space(&c.embedding);
        let (home, e, m) = self.current(memory_id)?.ok_or(Error::NotFound)?;
        let m_text = m.body.text.clone().unwrap_or_default();
        // Only near-copies skip the judge: a changed city or number barely moves an embedding.
        let near_copy = normalized(&c.text) == normalized(&m_text) || 1.0 - cosine(&ce, &m.embedding.to_f32()) < self.manifest().surprise.fast_threshold as f32;
        let outcome = if judge.is_none() {
            Outcome::Contradicts
        } else if near_copy {
            Outcome::Consistent
        } else {
            let m = &self.inner.meter;
            m.add("helper_calls", 1);
            m.add("helper_tokens_in", m.tokens(&m_text) + m.tokens(&c.text));
            judge.unwrap().judge(&m_text, &c.text)
        };
        let agent = self.agent_time();
        let note = |conflict| Record::Small(SmallRecord { source_kind: c.source_kind, trust: c.trust, memory_id, time: agent, body: SmallBody::Note { text: c.text.clone(), conflict } });
        Ok(match outcome {
            Outcome::Consistent => {
                self.record_use(home, memory_id, agent);
                Action::Accessed
            }
            Outcome::Adds => {
                self.append(home, note(false)).wait()?;
                Action::Noted
            }
            Outcome::Contradicts if may_replace(c.trust, &c.provenance, &m) => {
                let version_id = new_id();
                let v = VersionRecord {
                    class: m.class,
                    level: 0,
                    source_kind: c.source_kind,
                    trust: c.trust,
                    older_in_archive: true,
                    memory_id,
                    version_id,
                    prev_version_id: m.version_id,
                    created_at: now_micros(),
                    first_seen: e.first_seen,
                    last_access: e.last_access,
                    access_count: e.access_count,
                    strength: 0.0,
                    expires_at: m.expires_at,
                    model_hash: self.manifest().model_hash(),
                    cluster_no: home,
                    importance: m.importance,
                    session_no: m.session_no,
                    embedding: self.encode(&ce),
                    body: Body {
                        text: Some(c.text.clone()),
                        provenance: Some(c.provenance.clone()),
                        keep: (!c.keep.is_empty()).then(|| c.keep.clone()),
                        // the new information's links and entities, or else the memory's, so it stays connected
                        links: if c.links.is_empty() { m.body.links.clone() } else { Some(c.links.clone()) },
                        // a keyed fact keeps its key, whoever rewrites it
                        cache_key: c.cache_key.or(m.body.cache_key),
                        keywords: crate::store::keywords_with(&c.text, &if c.entities.is_empty() { crate::store::entity_terms(&m.body) } else { c.entities.iter().map(|e| crate::store::entity_term(e)).collect() }),
                        ..Default::default()
                    },
                };
                match self.rewrite(home, Record::Version(v), (e.segment_no, e.offset)).wait() {
                    Ok(_) => Action::Rewritten { version_id },
                    Err(Error::Stale) => {
                        self.append(home, note(false)).wait()?;
                        Action::Noted
                    }
                    Err(err) => return Err(err),
                }
            }
            Outcome::Contradicts => {
                self.append(home, note(true)).wait()?;
                Action::ConflictNoted
            }
        })
    }

    /// A named state's current text and version id (SPEC "State"), or `None`.
    pub fn get_state(&self, name: &str) -> std::result::Result<Option<(String, Id)>, Error> {
        let key = crate::lookups::cache_key("silt.state", name);
        let Some(id) = self.inner.locator.read().unwrap().cache_keys.get(&key).copied() else { return Ok(None) };
        Ok(self.current(id)?.map(|(_, _, v)| v).filter(|v| v.class == CLASS_PINNED && v.body.cache_key == Some(key)).map(|v| (v.body.text.unwrap_or_default(), v.version_id)))
    }

    /// Sets a named state to `value` if its current version is still `expected` (none for a new
    /// state), and returns the new version id; `Err(Stale)` if another write got there first
    /// (SPEC "State"). `m` gives the embedding, trust, source and provenance; its text is the value.
    pub fn put_state(&self, name: &str, m: &NewMemory, expected: Option<Id>) -> std::result::Result<Id, Error> {
        // one put at a time in this program, so two creating the same state can't both win
        static PUTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = PUTS.lock().unwrap_or_else(|e| e.into_inner());
        let key = crate::lookups::cache_key("silt.state", name);
        let m = NewMemory { class: CLASS_PINNED, cache_key: Some(key), ..m.clone() };
        self.check(&m)?;
        let held = self.inner.locator.read().unwrap().cache_keys.get(&key).copied();
        let current = match held {
            Some(id) => self.current(id)?.filter(|(_, _, v)| v.class == CLASS_PINNED && v.body.cache_key == Some(key)).map(|c| (id, c)),
            None => None,
        };
        match (current, expected) {
            (None, None) => {
                let (id, p) = self.write(&m)?;
                p.wait()?;
                Ok(self.current(id)?.ok_or(Error::NotFound)?.2.version_id)
            }
            (Some((id, (home, e, v))), Some(exp)) if v.version_id == exp => {
                if !may_replace(m.trust, &m.provenance, &v) {
                    return Err(Error::Trust("a less trusted source or another agent can't change this state"));
                }
                let version_id = new_id();
                let rec = VersionRecord {
                    class: CLASS_PINNED,
                    level: 0,
                    source_kind: m.source_kind,
                    trust: m.trust,
                    older_in_archive: true,
                    memory_id: id,
                    version_id,
                    prev_version_id: v.version_id,
                    created_at: now_micros(),
                    first_seen: e.first_seen,
                    last_access: e.last_access,
                    access_count: e.access_count,
                    strength: 0.0,
                    expires_at: 0,
                    model_hash: self.manifest().model_hash(),
                    cluster_no: home,
                    importance: v.importance,
                    session_no: v.session_no,
                    embedding: self.encode(&self.stored_space(&m.embedding)),
                    body: Body { text: Some(m.text.clone()), provenance: Some(m.provenance.clone()), cache_key: Some(key), ..Default::default() },
                };
                // the journal's rewrite refuses it if the version changed since `current` read it
                self.rewrite(home, Record::Version(rec), (e.segment_no, e.offset)).wait()?;
                Ok(version_id)
            }
            _ => Err(Error::Stale),
        }
    }
}
