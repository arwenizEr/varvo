//! Exact text (SPEC "Exact text: reuse and duplicates"): find a memory by its exact text, reuse its
//! embedding, and write without making a duplicate.

use crate::format::*;
use crate::store::{normalized_text, now_micros, text_term, Store};
use crate::{Error, NewMemory, Pending};

type Result<T, E = Error> = std::result::Result<T, E>;

/// What `write_unique` did.
pub enum Unique {
    /// No memory had this text: an ordinary write.
    Written(Pending),
    /// The same text at the same trust, 2 or more: one access recorded on it.
    Seen,
    /// The same text from a more trusted source: a new version of it at that trust.
    Raised,
    /// The same text from a less trusted source, or repeated by a tool or the web: nothing written.
    Kept,
}

fn scopes(terms: &[String]) -> Vec<String> {
    let mut s: Vec<String> = terms.iter().filter(|t| t.starts_with("scope:")).cloned().collect();
    s.sort();
    s
}

impl Store {
    /// The live memories whose current text is exactly `text` (lowercase and whitespace aside),
    /// by the exact-text term. Nothing counts as a use.
    pub fn find_text(&self, text: &str) -> Result<Vec<(Id, VersionRecord)>> {
        let want = normalized_text(text);
        let mut out = Vec::new();
        for id in self.with_term(&text_term(text))? {
            if let Some((_, _, v)) = self.current(id)? {
                if v.body.text.as_deref().map(normalized_text).as_deref() == Some(want.as_str()) {
                    out.push((id, v));
                }
            }
        }
        Ok(out)
    }

    /// The stored embedding of a memory holding exactly `text`, so the caller can skip calling
    /// its model: the same model's embedding of the same text, as the store keeps it.
    pub fn embedding_for(&self, text: &str) -> Result<Option<Vec<f32>>> {
        // a media memory holds its file's embedding, not its text's (SPEC "Media")
        let found = self.find_text(text)?.into_iter().find(|(_, v)| v.body.media.is_none()).map(|(_, v)| self.caller_embedding(&v.embedding));
        if found.is_some() {
            self.inner.meter.add("embeddings_reused", 1);
        }
        Ok(found)
    }

    /// Writes `m` unless a live memory of the same class (and scope) already holds exactly its
    /// text; then the trust rules decide (SPEC "Exact text"). `episode` and `cache` memories are
    /// always written.
    pub fn write_unique(&self, m: &NewMemory) -> Result<(Id, Unique)> {
        self.check(m)?;
        if m.class != 0 && m.class != CLASS_PINNED {
            let (id, p) = self.write(m)?;
            return Ok((id, Unique::Written(p)));
        }
        let want = scopes(&m.terms);
        let same = self.find_text(&m.text)?.into_iter().find(|(_, v)| v.class == m.class && v.body.media == m.media && scopes(v.body.keywords.as_deref().unwrap_or(&[])) == want);
        let Some((id, old)) = same else {
            let (id, p) = self.write(m)?;
            return Ok((id, Unique::Written(p)));
        };
        let (home, e, _) = self.current(id)?.ok_or(Error::NotFound)?;
        // a less trusted source, or a tool or page repeating itself, never strengthens it
        if m.trust < old.trust || (m.trust == old.trust && m.trust < 2) {
            return Ok((id, Unique::Kept));
        }
        if m.trust == old.trust {
            self.record_use(home, id, self.agent_time());
            return Ok((id, Unique::Seen));
        }
        let v = VersionRecord {
            source_kind: m.source_kind,
            trust: m.trust,
            older_in_archive: true,
            version_id: new_id(),
            prev_version_id: old.version_id,
            created_at: now_micros(),
            first_seen: e.first_seen,
            last_access: e.last_access,
            access_count: e.access_count,
            cluster_no: home,
            // the user's own word now: no longer made from lower-trust sources (Trust, rule 2), and
            // it keeps the terms this write gave as well
            body: Body {
                provenance: Some(m.provenance.clone()),
                sources: None,
                keywords: {
                    let new: Vec<String> = m.entities.iter().map(|e| crate::store::entity_term(e)).chain(m.terms.iter().cloned()).collect();
                    match old.body.keywords.clone() {
                        // none held: the text's words, as the first write had them
                        None => crate::store::keywords_with(old.body.text.as_deref().unwrap_or(""), &new),
                        Some(mut k) => {
                            let fresh: Vec<String> = new.into_iter().filter(|t| !k.contains(t)).collect();
                            k.extend(fresh);
                            Some(k)
                        }
                    }
                },
                ..old.body.clone()
            },
            ..old
        };
        self.rewrite(home, Record::Version(v), (e.segment_no, e.offset)).wait()?;
        Ok((id, Unique::Raised))
    }
}
