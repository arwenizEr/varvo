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

/// A fact's key as (subject, property), each lowercased with its whitespace collapsed; split at
/// the first `|` (SPEC "Keyed facts"). With no `|`, the whole key is the subject.
fn split_key(key: &str) -> (String, String) {
    let (s, p) = key.split_once('|').unwrap_or((key, ""));
    (normalized(s), normalized(p))
}

/// The term every keyed fact about `subject` carries: `subject:` and the subject as its key says it.
pub fn subject_term(subject: &str) -> String {
    format!("subject:{}", normalized(subject))
}

fn property_words(p: &str) -> std::collections::BTreeSet<String> {
    crate::store::tokens(p).into_iter().collect()
}

impl Store {
    /// Checks new information `c` about the memory `memory_id` against it and acts on the outcome.
    pub fn rewrite_on_surprise(&self, memory_id: Id, c: &NewMemory, judge: &dyn Judge) -> std::result::Result<Action, Error> {
        self.surprise(memory_id, c, Some(judge))
    }

    /// The key a live keyed fact holds, or `None` for a memory written without one.
    pub fn key_of(&self, id: Id) -> std::result::Result<Option<String>, Error> {
        Ok(self.current(id)?.and_then(|(_, _, v)| v.body.keywords.iter().flatten().find_map(|t| t.strip_prefix("key:")).map(str::to_owned)))
    }

    /// The held key a fact written with `key` would replace, if any (SPEC "Keyed facts"): the key
    /// itself, or the same subject's key whose property's words hold this one's or are held by
    /// them. A caller that resolves keys with its own model asks this first.
    pub fn key_held(&self, key: &str) -> std::result::Result<Option<String>, Error> {
        Ok(self.held(key)?.map(|(k, _, _)| k))
    }

    fn held(&self, key: &str) -> std::result::Result<Option<(String, Id, (u32, crate::format::IndexEntry, VersionRecord))>, Error> {
        let (subject, property) = split_key(key);
        let key = format!("{subject} | {property}");
        let k = crate::lookups::cache_key("varvo.fact", &key);
        let exact = self.inner.locator.read().unwrap().cache_keys.get(&k).copied();
        if let Some(id) = exact {
            if let Some(cur) = self.current(id)?.filter(|(_, _, v)| v.body.cache_key == Some(k)) {
                return Ok(Some((key, id, cur)));
            }
        }
        if property.is_empty() {
            return Ok(None);
        }
        // the same subject's fact whose property's words hold this one's, or are held by them:
        // a model writes "sport" once and "sport associated" the next time
        let words = property_words(&property);
        for id in self.with_term(&subject_term(&subject))? {
            let Some(cur) = self.current(id)? else { continue };
            let Some(held_key) = cur.2.body.keywords.iter().flatten().find_map(|t| t.strip_prefix("key:")).map(str::to_owned) else { continue };
            let other = property_words(&split_key(&held_key).1);
            if !other.is_empty() && !words.is_empty() && (words.is_subset(&other) || other.is_subset(&words)) {
                return Ok(Some((held_key, id, cur)));
            }
        }
        Ok(None)
    }

    /// Writes a fact with a key, what it is about without its value (SPEC "Keyed facts"): a
    /// memory already holding the key is replaced, trust rules allowing, with no judge asked.
    pub fn write_keyed(&self, key: &str, c: &NewMemory) -> std::result::Result<(Id, Keyed), Error> {
        // one at a time in this program, so two writes of a new key can't both create it
        static WRITES: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = WRITES.lock().unwrap_or_else(|e| e.into_inner());
        // checked as given: only this call may put a fact's key on an ordinary memory
        self.check(c)?;
        let (subject, _) = split_key(key);
        let (key, current) = match self.held(key)? {
            Some((held_key, id, cur)) => (held_key, Some((id, cur))),
            None => (split_key(key).0 + " | " + &split_key(key).1, None),
        };
        let k = crate::lookups::cache_key("varvo.fact", &key);
        let c = NewMemory { cache_key: Some(k), terms: vec![subject_term(&subject), format!("key:{key}")], ..c.clone() };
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

    /// The keyed facts held about `subject` (SPEC "Keyed facts"), each as its key and current version,
    /// found by the subject's term, so nothing per subject is held in RAM.
    pub fn facts_about(&self, subject: &str) -> std::result::Result<Vec<(String, VersionRecord)>, Error> {
        let mut out = Vec::new();
        for id in self.with_term(&subject_term(subject))? {
            if let Some((_, _, v)) = self.current(id)? {
                if let Some(key) = v.body.keywords.iter().flatten().find_map(|t| t.strip_prefix("key:")).map(str::to_owned) {
                    out.push((key, v));
                }
            }
        }
        Ok(out)
    }

    /// The keyed facts about the subjects `texts` name, then about the subjects those name, up to
    /// `hops` times (SPEC "Keyed facts", the walk): a multi-hop question names only the first
    /// entity of its chain. Each as its key and current version, at most 3 per subject: first
    /// those whose property's words the texts hold ("the continent of ..." takes a country's
    /// continent before its capital).
    pub fn facts_named_in(&self, texts: &[String], hops: usize) -> std::result::Result<Vec<(String, VersionRecord)>, Error> {
        const PER: usize = 3;
        let asked: std::collections::HashSet<String> = texts.iter().flat_map(|t| crate::store::tokens(t)).collect();
        let (mut out, mut seen_ids, mut seen_subjects) = (Vec::new(), std::collections::HashSet::new(), std::collections::HashSet::new());
        let mut frontier: Vec<(Option<String>, String)> = texts.iter().map(|t| (None, t.clone())).collect();
        for _ in 0..hops {
            let mut next = Vec::new();
            for (own, text) in &frontier {
                for subject in self.subjects_named_in(text, own.as_deref()) {
                    if !seen_subjects.insert(subject.clone()) {
                        continue;
                    }
                    let mut facts = self.facts_about(&subject)?;
                    // stable: among equally relevant facts, the order facts_about gives
                    facts.sort_by_key(|(key, _)| std::cmp::Reverse(property_words(&split_key(key).1).iter().filter(|w| asked.contains(*w)).count()));
                    for (key, v) in facts.into_iter().take(PER) {
                        if seen_ids.insert(v.memory_id) {
                            next.push((Some(subject.clone()), v.body.text.clone().unwrap_or_default()));
                            out.push((key, v));
                        }
                    }
                }
            }
            frontier = next;
        }
        Ok(out)
    }

    /// The subjects of keyed facts that `text` names: every run of one to five of its words,
    /// lowercased, its ends cut of `.,;:!?"'` (once keeping a final `.`), as written, folded or cut at its first or last apostrophe, that is a
    /// held subject, and in a word of a script
    /// written without spaces every run of up to 24 of its characters; `own` (the fact's own
    /// subject) left out (SPEC "Keyed facts", the walk). The keyword index answers, no file is read.
    pub fn subjects_named_in(&self, text: &str, own: Option<&str>) -> Vec<String> {
        // each run as written, and folded: every character that is not a letter or digit dropped,
        // the way a key often writes a name ("Ford F-Series" held as "ford fseries")
        let written: Vec<String> = text.split_whitespace().map(|w| w.to_lowercase()).collect();
        let folded: Vec<String> = written.iter().map(|w| w.chars().filter(|c| c.is_alphanumeric()).collect::<String>()).filter(|w| !w.is_empty()).collect();
        // and each word cut at its first and at its last apostrophe: some languages join an ending to a
        // name that way, and a name may hold one itself ("D'Antoni'nin")
        let apostrophe = ['\'', '\u{2019}'];
        let first: Vec<String> = written.iter().map(|w| w.split(apostrophe).next().unwrap_or(w).to_owned()).collect();
        let last: Vec<String> = written.iter().map(|w| w.rsplit_once(apostrophe).map_or(w.as_str(), |(a, _)| a).to_owned()).collect();
        let mut runs: Vec<String> = Vec::new();
        for (words, trim) in [(&written, true), (&folded, false), (&first, true), (&last, true)] {
            for i in 0..words.len() {
                for n in 1..=5.min(words.len() - i) {
                    let run = words[i..i + n].join(" ");
                    // trimmed, and trimmed keeping one final dot: an abbreviation ends with one ("a.f.c.")
                    let start = run.trim_start_matches(|c: char| !c.is_alphanumeric());
                    let dotted = start.trim_end_matches(|c: char| !c.is_alphanumeric() && c != '.');
                    let dotted = dotted.trim_end_matches('.').to_owned() + if dotted.ends_with('.') { "." } else { "" };
                    let forms = if trim { vec![start.trim_end_matches(|c: char| !c.is_alphanumeric()).to_owned(), dotted] } else { vec![run.clone()] };
                    for run in forms {
                        if !run.is_empty() && run != "." && own != Some(run.as_str()) && !runs.contains(&run) {
                            runs.push(run);
                        }
                    }
                }
            }
        }
        // a word in a script written without spaces holds its subjects inside it: every run of its characters
        for w in &written {
            let c: Vec<char> = w.chars().collect();
            if c.iter().any(|&x| crate::store::unspaced(x)) {
                for i in 0..c.len() {
                    for n in 1..=24.min(c.len() - i) {
                        let raw: String = c[i..i + n].iter().collect();
                        for run in [raw.trim_matches(|x: char| !x.is_alphanumeric()).to_owned(), raw.clone()] {
                            if !run.is_empty() && own != Some(run.as_str()) && !runs.contains(&run) {
                                runs.push(run);
                            }
                        }
                    }
                }
            }
        }
        // a term is in RAM since the last save, or in words.vv, read once for every run
        let terms: Vec<String> = runs.iter().map(|r| subject_term(r)).collect();
        let l = self.inner.locator.read().unwrap();
        let ctx = &self.inner.ctx;
        let saved = if l.words_all { vec![Vec::new(); terms.len()] } else { crate::locator::file_words(&self.inner.root, ctx.store_id, ctx.keys(), &terms) };
        runs.into_iter().zip(terms.iter().zip(saved)).filter(|(_, (t, s))| !s.is_empty() || l.terms.contains_key(*t)).map(|(r, _)| r).collect()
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
                        // the new version is the new information: its file, if it stands for one
                        media: c.media.clone(),
                        // its entities (the new ones, if given) and the terms it was found by stay
                        keywords: crate::store::keywords_with(
                            &c.text,
                            &if c.entities.is_empty() { crate::store::entity_terms(&m.body) } else { c.entities.iter().map(|e| crate::store::entity_term(e)).collect() }
                                .into_iter()
                                .chain(if c.terms.is_empty() { crate::store::special_terms(&m.body) } else { c.terms.clone() })
                                .collect::<Vec<_>>(),
                        ),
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
        let Some((id, key)) = self.state_held(name) else { return Ok(None) };
        Ok(self.current(id)?.map(|(_, _, v)| v).filter(|v| v.class == CLASS_PINNED && v.body.cache_key == Some(key)).map(|v| (v.body.text.unwrap_or_default(), v.version_id)))
    }

    /// The memory holding a named state, and the key it holds it under: Varvo's, or for a store
    /// migrated from Silt one not yet written since, Silt's (SPEC "Migrating a Silt store").
    fn state_held(&self, name: &str) -> Option<(Id, [u8; 32])> {
        let l = self.inner.locator.read().unwrap();
        [crate::lookups::cache_key("varvo.state", name), crate::lookups::cache_key("silt.state", name)].into_iter().find_map(|k| l.cache_keys.get(&k).map(|id| (*id, k)))
    }

    /// Sets a named state to `value` if its current version is still `expected` (none for a new
    /// state), and returns the new version id; `Err(Stale)` if another write got there first
    /// (SPEC "State"). `m` gives the embedding, trust, source and provenance; its text is the value.
    pub fn put_state(&self, name: &str, m: &NewMemory, expected: Option<Id>) -> std::result::Result<Id, Error> {
        // one put at a time in this program, so two creating the same state can't both win
        static PUTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = PUTS.lock().unwrap_or_else(|e| e.into_inner());
        let key = crate::lookups::cache_key("varvo.state", name);
        let m = NewMemory { class: CLASS_PINNED, cache_key: Some(key), ..m.clone() };
        self.check(&m)?;
        // the new version carries Varvo's key, whichever key held it before
        let current = match self.state_held(name) {
            Some((id, held)) => self.current(id)?.filter(|(_, _, v)| v.class == CLASS_PINNED && v.body.cache_key == Some(held)).map(|c| (id, c)),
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
