//! The brief (SPEC "Brief"): a short summary per scope, written by the caller's model from
//! trusted sources only, kept as versions of one memory and stale once its sources change.

use crate::format::*;
use crate::store::{keywords_with, now_micros, Store};
use crate::{Error, NewMemory};
use std::collections::BTreeSet;

type Result<T, E = Error> = std::result::Result<T, E>;

/// The keyword term that puts a memory in a scope: set it on write (`NewMemory::terms`).
pub fn scope_term(scope: &str) -> String {
    format!("scope:{}", scope.trim().to_lowercase())
}

fn brief_term(scope: &str) -> String {
    format!("brief:{}", scope.trim().to_lowercase())
}

/// A scope's brief.
#[derive(Debug, Clone)]
pub struct Brief {
    pub memory_id: Id,
    pub text: String,
    pub trust: u8,
    /// When this version was written, µs of wall time.
    pub created_at: i64,
    pub sources: Vec<Id>,
    /// A source changed or went, or enough of the scope changed since: write a new one.
    pub stale: bool,
}

impl Store {
    /// The brief's memory, if the scope has one.
    fn brief_id(&self, scope: &str) -> Result<Option<Id>> {
        for id in self.with_term(&brief_term(scope))? {
            if self.current(id)?.is_some_and(|(_, _, v)| v.class == 0) {
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    /// What a brief may be made from: the scope's live memories at trust `brief.min_trust` or
    /// more, strongest first (then newest), at most `brief.max_sources`, without the brief
    /// itself or cache memories.
    pub fn brief_sources(&self, scope: &str) -> Result<Vec<(Id, VersionRecord)>> {
        let (p, s) = (&self.manifest().brief, &self.manifest().strength);
        let (own, agent) = (self.brief_id(scope)?, self.agent_time());
        let mut out = Vec::new();
        for id in self.with_term(&scope_term(scope))? {
            let Some((_, e, v)) = self.current(id)? else { continue };
            if Some(id) == own || v.class == CLASS_CACHE || v.trust < p.min_trust {
                continue;
            }
            let b = crate::strength::strength(agent, e.first_seen, e.last_access, e.access_count, s.decay) + s.importance_boost * e.importance as f64;
            out.push((b, v.created_at, id, v));
        }
        out.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        out.truncate(p.max_sources);
        Ok(out.into_iter().map(|(_, _, id, v)| (id, v)).collect())
    }

    /// Keeps `text`, written by the caller's model from `sources`, as the scope's brief: cut to
    /// `brief.max_tokens`, at the lowest trust of its sources. A source below the trust floor or
    /// outside the scope is refused, and so is a brief with no sources. A brief already there gets a new version.
    pub fn brief_put(&self, scope: &str, text: &str, embedding: &[f32], sources: &[Id]) -> Result<Id> {
        if sources.is_empty() {
            return Err(Error::BadInput("a brief needs its sources: it takes its trust from them"));
        }
        if embedding.len() != self.inner.ctx.embed.dims as usize || !crate::memory::finite(embedding) {
            return Err(Error::BadInput("embedding dims, or a value or a length that is not finite"));
        }
        let p = &self.manifest().brief;
        let in_scope: BTreeSet<Id> = self.with_term(&scope_term(scope))?.into_iter().collect();
        let (mut cited, mut trust) = (Vec::new(), 3u8);
        for id in sources {
            let (_, _, v) = self.current(*id)?.ok_or(Error::NotFound)?;
            if v.trust < p.min_trust {
                return Err(Error::Trust("a brief's sources need brief.min_trust or more"));
            }
            if !in_scope.contains(id) {
                return Err(Error::BadInput("a brief's source is not in its scope"));
            }
            cited.push((*id, v.version_id));
            trust = trust.min(v.trust);
        }
        let text = self.cut_to_tokens(text, p.max_tokens);
        let prov = serde_json::json!({"derived": "brief", "scope": scope}).to_string();
        let term = brief_term(scope);
        if let Some(id) = self.brief_id(scope)? {
            let (home, e, old) = self.current(id)?.ok_or(Error::NotFound)?;
            let v = VersionRecord {
                class: 0,
                level: 0,
                source_kind: 4,
                trust,
                older_in_archive: true,
                memory_id: id,
                version_id: new_id(),
                prev_version_id: old.version_id,
                created_at: now_micros(),
                first_seen: e.first_seen,
                last_access: e.last_access,
                access_count: e.access_count,
                strength: 0.0,
                expires_at: 0,
                model_hash: self.manifest().model_hash(),
                cluster_no: home,
                importance: old.importance,
                session_no: 0,
                embedding: self.encode(&self.stored_space(embedding)),
                body: Body {
                    text: Some(text.clone()),
                    provenance: Some(prov),
                    sources: (!cited.is_empty()).then_some(cited),
                    keywords: keywords_with(&text, std::slice::from_ref(&term)),
                    ..Default::default()
                },
            };
            // its own derived memory: rewritten by the journal, whatever the sources' trust now
            self.rewrite(home, Record::Version(v), (e.segment_no, e.offset)).wait()?;
            return Ok(id);
        }
        let m = NewMemory { text, embedding: embedding.to_vec(), source_kind: 4, trust, provenance: prov, sources: cited, terms: vec![term], ..Default::default() };
        let (id, pending) = self.write(&m)?;
        pending.wait()?;
        Ok(id)
    }

    /// The scope's brief, and whether it is stale.
    pub fn brief(&self, scope: &str) -> Result<Option<Brief>> {
        let Some(id) = self.brief_id(scope)? else { return Ok(None) };
        let Some((_, _, v)) = self.current(id)? else { return Ok(None) };
        let cited = v.body.sources.clone().unwrap_or_default();
        let mut stale = false;
        for (sid, ver) in &cited {
            stale |= self.current(*sid)?.is_none_or(|(_, _, c)| c.version_id != *ver);
        }
        if !stale {
            let mut changed = 0;
            for m in self.with_term(&scope_term(scope))? {
                changed += (m != id && self.current(m)?.is_some_and(|(_, _, c)| c.created_at > v.created_at)) as usize;
            }
            stale = changed >= self.manifest().brief.refresh_after;
        }
        Ok(Some(Brief { memory_id: id, text: v.body.text.unwrap_or_default(), trust: v.trust, created_at: v.created_at, sources: cited.into_iter().map(|c| c.0).collect(), stale }))
    }

    /// The longest prefix of `text`, at a word boundary, of at most `max` tokens.
    fn cut_to_tokens(&self, text: &str, max: u64) -> String {
        let m = &self.inner.meter;
        if m.tokens(text) <= max {
            return text.into();
        }
        let words: Vec<&str> = text.split_whitespace().collect();
        let (mut lo, mut hi) = (0, words.len());
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if m.tokens(&words[..mid].join(" ")) <= max { lo = mid } else { hi = mid - 1 }
        }
        words[..lo].join(" ")
    }
}
