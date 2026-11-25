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

fn normalized(s: &str) -> String {
    s.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

impl Store {
    /// Checks new information `c` about the memory `memory_id` against it and acts on the outcome.
    pub fn rewrite_on_surprise(&self, memory_id: Id, c: &NewMemory, judge: &dyn Judge) -> std::result::Result<Action, Error> {
        self.check(c)?;
        let ce = self.stored_space(&c.embedding);
        let (home, e, m) = self.current(memory_id)?.ok_or(Error::NotFound)?;
        let m_text = m.body.text.clone().unwrap_or_default();
        // Only near-copies skip the judge: a changed city or number barely moves an embedding.
        let near_copy = normalized(&c.text) == normalized(&m_text) || 1.0 - cosine(&ce, &m.embedding.to_f32()) < self.manifest().surprise.fast_threshold as f32;
        let outcome = if near_copy { Outcome::Consistent } else { judge.judge(&m_text, &c.text) };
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
            // rule 1 keeps a user's pin (trust 3) out of the agent's reach; rule 3 keeps tools and outside content off any pin
            Outcome::Contradicts if c.trust >= m.trust && (m.class != CLASS_PINNED || c.trust >= 2) => {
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
                    body: Body { text: Some(c.text.clone()), provenance: Some(c.provenance.clone()), keep: (!c.keep.is_empty()).then(|| c.keep.clone()), ..Default::default() },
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
}
