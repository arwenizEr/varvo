//! Lookups through the locator and focus.

use crate::format::*;
use crate::store::{now_micros, Store};
use crate::strength::strength;
use crate::Error;
use sha2::{Digest, Sha256};

type Result<T, E = Error> = std::result::Result<T, E>;

/// A turn's context.
#[derive(Debug, Clone)]
pub struct Context {
    /// Every live pinned memory, in id order, one per line as `[trust N] text`: the same bytes
    /// while the pinned memories don't change, so it can open a prompt whose prefix is cached.
    pub stable: String,
    /// CRC32C of `stable`.
    pub stable_hash: u32,
    /// The memories in `stable`, in the same order.
    pub pinned: Vec<Id>,
    /// Recall's results that fit the rest of the budget, best first.
    pub fresh: Vec<crate::Hit>,
    /// Each fresh memory's form, in the same order: whole, a faded version, or cut to fit.
    pub forms: Vec<Form>,
}

/// How much of a memory a context holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// All of a level-0 version.
    Full,
    /// All of a faded version: the full text is in the archive (`recall_detail`).
    Short,
    /// Cut at a word boundary to fit the budget.
    Cut,
}

/// The fewest words of a memory worth cutting it to; below this it is skipped.
const MIN_CUT_WORDS: usize = 8;

/// The cache key of a tool call: SHA-256 of the tool name, one zero byte, then the arguments as
/// the caller writes them in a fixed order (for example JSON with sorted keys).
pub fn cache_key(tool: &str, args: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(tool.as_bytes());
    h.update([0]);
    h.update(args.as_bytes());
    h.finalize().into()
}

/// An answer's key: the model and the question, lowercased with its whitespace collapsed.
fn answer_key(model: &str, question: &str) -> [u8; 32] {
    answer_key_labelled("varvo", model, question)
}

/// An answer's key under labels beginning `label` ("silt": a store in Silt's format).
pub(crate) fn answer_key_labelled(label: &str, model: &str, question: &str) -> [u8; 32] {
    let q = question.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    cache_key(&format!("{label}.answer"), &format!("{model}\0{q}"))
}

/// The term an answer carries for its model and its exact set of sources,
/// so the answers made from what a recall finds now are found in one lookup. None without sources.
fn answers_term(model: &str, sources: &[Id]) -> Option<String> {
    let mut ids = sources.to_vec();
    ids.sort_unstable();
    ids.dedup();
    if ids.is_empty() {
        return None;
    }
    let mut h = Sha256::new();
    h.update(model.as_bytes());
    h.update([0]);
    ids.iter().for_each(|id| h.update(id));
    Some(format!("answers:{}", h.finalize()[..16].iter().map(|b| format!("{b:02x}")).collect::<String>()))
}

impl Store {
    /// The cached result of a tool call, if one is stored and has not expired.
    pub fn cache_get(&self, tool: &str, args: &str) -> Result<Option<VersionRecord>> {
        let key = cache_key(tool, args);
        let id = self.inner.locator.read().unwrap().cache_keys.get(&key).copied();
        let Some(id) = id else {
            self.inner.meter.add("tool_cache_misses", 1);
            return Ok(None);
        };
        let now = now_micros();
        let hit = self.current(id)?.map(|(_, _, v)| v).filter(|v| v.class == CLASS_CACHE && v.body.cache_key == Some(key) && (v.expires_at == 0 || v.expires_at > now));
        self.inner.meter.add(if hit.is_some() { "tool_cache_hits" } else { "tool_cache_misses" }, 1);
        Ok(hit)
    }

    /// Counts one use of each memory the agent actually used (cited, acted on), for strength.
    /// Unknown or deleted ids are skipped; returns how many were counted. Like every use,
    /// it may be lost in a crash.
    pub fn used(&self, ids: &[Id]) -> Result<usize> {
        let agent = self.agent_time();
        let mut n = 0;
        for &id in ids {
            if let Some((home, _, _)) = self.current(id)? {
                self.record_use(home, id, agent);
                n += 1;
            }
        }
        Ok(n)
    }

    /// An older version of a memory from the archive: the newest at `level`, or with no level the
    /// most detailed one. The memory itself does not change; the lookup counts as one use.
    pub fn recall_detail(&self, id: Id, level: Option<u8>) -> Result<Option<VersionRecord>> {
        let found = self.archived_version(id, level)?;
        if found.is_some() {
            if let Some((home, _, _)) = self.current(id)? {
                self.record_use(home, id, self.agent_time());
            }
        }
        Ok(found)
    }

    /// What the memory said before a source rewrote it: the archived
    /// version its current one replaced, when that current one is a keyed fact replaced, a
    /// correction or an addition; nothing for a fade, a merge or a first version. Counts no use.
    pub fn replaced_version(&self, id: Id) -> Result<Option<VersionRecord>> {
        let Some((_, _, cur)) = self.current(id)? else { return Ok(None) };
        if cur.source_kind == 4 {
            return Ok(None);
        }
        let archived = self.inner.locator.read().unwrap().memory(&id).map(|m| m.archived).unwrap_or_default();
        let Some(a) = archived.iter().find(|a| a.version_id == cur.prev_version_id) else { return Ok(None) };
        Ok(self.read_archive(a.archive_no, a.offset)?.into_iter().find_map(|r| match r {
            Record::Version(v) if v.version_id == a.version_id => Some(v),
            _ => None,
        }))
    }

    /// `recall_detail` without counting a use.
    pub(crate) fn archived_version(&self, id: Id, level: Option<u8>) -> Result<Option<VersionRecord>> {
        if self.current(id)?.is_none() {
            return Ok(None); // deleted: hidden at once, before sleep removes it
        }
        let archived = self.inner.locator.read().unwrap().memory(&id).map(|m| m.archived).unwrap_or_default();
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

    /// The current versions of a session's memories, in write order: found by the session's
    /// term, so nothing per session is held in RAM.
    pub fn replay(&self, session_no: u64) -> Result<Vec<VersionRecord>> {
        let mut out = Vec::new();
        for id in self.with_term(&crate::store::session_term(session_no))? {
            if let Some((_, _, v)) = self.current(id)?.filter(|(_, _, v)| v.session_no == session_no) {
                out.push(v);
            }
        }
        Ok(out)
    }

    /// The working-memory list: what recall returned lately, plus pinned entries.
    pub fn focus(&self) -> Vec<FocusEntry> {
        self.inner.focus.lock().unwrap().clone()
    }

    /// Keeps a model's answer to `question`, made from the memories `sources`: a derived `cache` memory at the lowest trust of its sources (2 with none), citing their current
    /// versions. `embedding` is the answer's. `NotFound` if a source isn't live.
    pub fn answer_put(&self, question: &str, model: &str, answer: &str, embedding: &[f32], sources: &[Id]) -> Result<Id> {
        let mut cited = Vec::new();
        let mut trust = if sources.is_empty() { 2 } else { 3 }; // with no sources, an agent's own word
        for id in sources {
            let (_, _, v) = self.current(*id)?.ok_or(Error::NotFound)?;
            cited.push((*id, v.version_id));
            trust = trust.min(v.trust);
        }
        let m = crate::NewMemory {
            text: answer.into(),
            embedding: embedding.to_vec(),
            class: CLASS_CACHE,
            source_kind: 4,
            trust: if sources.is_empty() { 2 } else { trust }, // no sources: the model's own word, as the agent's
            provenance: serde_json::json!({"derived": "answer", "model": model, "question": question}).to_string(),
            cache_key: Some(answer_key(model, question)),
            terms: answers_term(model, sources).into_iter().collect(),
            sources: cited,
            ..Default::default()
        };
        let (id, p) = self.write(&m)?;
        p.wait()?;
        Ok(id)
    }

    /// The answer kept for `question` and `model`, if every memory it was made from is still at
    /// the version it cited, and (given `recalled`, what the caller's recall returns now) those
    /// are exactly its sources. Otherwise `None`: the answer would rest on something that changed.
    pub fn answer_get(&self, question: &str, model: &str, recalled: Option<&[Id]>) -> Result<Option<String>> {
        let recalled = recalled.map(|r| self.without_answers(r)).transpose()?;
        let got = self.answer_lookup(question, model, recalled.as_deref())?;
        self.inner.meter.add(if got.is_some() { "answer_cache_hits" } else { "answer_cache_misses" }, 1);
        Ok(got)
    }

    /// `answer_get` for a question put another way: the exact question first,
    /// then the answers the same model made from exactly the memories `recalled` (what the
    /// caller's recall returns for this question now), still unchanged, if one's embedding is close
    /// enough to `embedding`, the question's.
    pub fn answer_get_like(&self, question: &str, embedding: &[f32], model: &str, recalled: &[Id]) -> Result<Option<String>> {
        let recalled = &self.without_answers(recalled)?;
        if let Some(a) = self.answer_lookup(question, model, Some(recalled))? {
            self.inner.meter.add("answer_cache_hits", 1);
            return Ok(Some(a));
        }
        let mut best: Option<(f32, String)> = None;
        if let Some(term) = answers_term(model, recalled) {
            let q = self.stored_space(embedding);
            let qn = crate::memory::norm(&q).max(1e-12);
            let now = now_micros();
            for id in self.with_term(&term)? {
                let Some((_, _, v)) = self.current(id)? else { continue };
                if v.class != CLASS_CACHE || (v.expires_at != 0 && v.expires_at <= now) || !self.sources_unchanged(&v, recalled)? {
                    continue;
                }
                if v.body.provenance.as_deref().and_then(|p| serde_json::from_str::<serde_json::Value>(p).ok()).and_then(|p| p.get("model")?.as_str().map(str::to_owned)).as_deref() != Some(model) {
                    continue;
                }
                let x = v.embedding.to_f32();
                if x.len() != q.len() {
                    continue;
                }
                let cos = crate::memory::dot(&q, &x) / (qn * crate::memory::norm(&x).max(1e-12));
                if cos as f64 >= self.manifest().cache.answer_similarity && best.as_ref().is_none_or(|b| cos > b.0) {
                    best = Some((cos, v.body.text.unwrap_or_default()));
                }
            }
        }
        self.inner.meter.add(if best.is_some() { "answer_cache_hits_similar" } else { "answer_cache_misses" }, 1);
        Ok(best.map(|b| b.1))
    }

    /// `recalled` without the cached answers in it: recall finds an answer by
    /// its question's embedding, so the answer itself would otherwise always be one memory more.
    fn without_answers(&self, recalled: &[Id]) -> Result<Vec<Id>> {
        let mut out = Vec::with_capacity(recalled.len());
        for id in recalled {
            if !self.current(*id)?.is_some_and(|(_, _, v)| v.class == CLASS_CACHE && v.source_kind == 4) {
                out.push(*id);
            }
        }
        Ok(out)
    }

    /// Whether every source an answer cites is live at its version, and they are exactly `recalled`.
    fn sources_unchanged(&self, v: &VersionRecord, recalled: &[Id]) -> Result<bool> {
        let sources = v.body.sources.clone().unwrap_or_default();
        for (mid, ver) in &sources {
            if self.current(*mid)?.is_none_or(|(_, _, cur)| cur.version_id != *ver) {
                return Ok(false);
            }
        }
        let (mut a, mut b): (Vec<Id>, Vec<Id>) = (sources.iter().map(|s| s.0).collect(), recalled.to_vec());
        for v in [&mut a, &mut b] {
            v.sort_unstable();
            v.dedup();
        }
        Ok(a == b)
    }

    fn answer_lookup(&self, question: &str, model: &str, recalled: Option<&[Id]>) -> Result<Option<String>> {
        let key = answer_key(model, question);
        let Some(id) = self.inner.locator.read().unwrap().cache_keys.get(&key).copied() else { return Ok(None) };
        let now = now_micros();
        let Some((_, _, v)) = self.current(id)? else { return Ok(None) };
        if v.class != CLASS_CACHE || v.body.cache_key != Some(key) || (v.expires_at != 0 && v.expires_at <= now) {
            return Ok(None);
        }
        let sources = v.body.sources.clone().unwrap_or_default();
        for (mid, ver) in &sources {
            if self.current(*mid)?.is_none_or(|(_, _, cur)| cur.version_id != *ver) {
                return Ok(None);
            }
        }
        if let Some(r) = recalled {
            let (mut a, mut b): (Vec<Id>, Vec<Id>) = (sources.iter().map(|s| s.0).collect(), r.to_vec());
            for v in [&mut a, &mut b] {
                v.sort_unstable();
                v.dedup();
            }
            if a != b {
                return Ok(None);
            }
        }
        Ok(v.body.text)
    }

    /// What the store saved and spent: every program's counters summed, this
    /// program's written first, and amounts where `MANIFEST` sets prices. All are estimates from
    /// Varvo's own counts.
    pub fn meter(&self) -> crate::meter::Usage {
        self.inner.meter.save();
        crate::meter::Usage::of(&self.inner.root, &self.inner.manifest.cost)
    }

    /// The meter in Prometheus' text format, with this store's memories, clusters
    /// and damaged stretches as gauges: what a `/metrics` endpoint serves.
    pub fn metrics(&self) -> Result<String> {
        self.inner.refresh()?;
        let mut live = 0u64;
        for c in self.inner.clusters.read().unwrap().values() {
            live += c.read().unwrap().entries.all()?.iter().filter(|(_, e)| !e.deleted && !e.pointer).count() as u64;
        }
        let gauges = [("memories", live), ("clusters", self.cluster_count() as u64), ("damaged", self.damaged().len() as u64)];
        Ok(crate::meter::prometheus(&self.meter(), &gauges))
    }

    /// Counts tokens with your tokenizer from now on, instead of characters ÷ 4.
    pub fn set_tokenizer(&self, f: Option<crate::meter::Tokenizer>) {
        self.inner.meter.set_tokenizer(f);
    }

    /// Every live memory about this entity, sorted.
    pub fn with_entity(&self, name: &str) -> Result<Vec<Id>> {
        self.with_term(&crate::store::entity_term(name))
    }

    /// Every live memory holding this exact term, sorted: the clusters the words file lists for
    /// it, then each cluster's own term list.
    pub(crate) fn with_term(&self, term: &str) -> Result<Vec<Id>> {
        self.inner.refresh()?;
        let (term, ctx) = (term.to_owned(), &self.inner.ctx);
        let mut clusters = {
            let loc = self.inner.locator.read().unwrap();
            let mut cs = if loc.words_all { Vec::new() } else { crate::locator::file_words(&self.inner.root, ctx.store_id, ctx.keys(), std::slice::from_ref(&term)).pop().unwrap_or_default() };
            for c in loc.terms.get(&term).into_iter().flatten() {
                crate::store::insert_sorted(&mut cs, *c);
            }
            cs
        };
        clusters.dedup();
        let mut out = Vec::new();
        for no in clusters {
            let Some(c) = self.inner.cluster(no) else { continue };
            let g = c.read().unwrap();
            let cache = g.open_cache(ctx);
            let all = g.entries.all_from(cache.as_ref().map(|c| &c.file))?;
            let (lists, _) = g.cue_terms(std::slice::from_ref(&term), &all, cache.as_ref(), ctx)?;
            out.extend(lists.into_iter().flatten().filter(|id| all.get(id).is_some_and(|e| !e.deleted && !e.pointer)));
        }
        // a guest's own queued writes and deletes count at once, as they do in recall
        if let Some((c, latest, gone)) = self.queued()? {
            out.retain(|id| !gone.contains(id) && latest.get(id).is_none_or(|_| c.index.terms.get(&term).is_some_and(|ids| ids.contains(id))));
            out.extend(c.index.terms.get(&term).into_iter().flatten().copied());
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    /// The memories connected to `id`, breadth first to `depth`, at most `limit` of them, each with
    /// the depth it was first reached at: through its links, and through every memory sharing one
    /// of its entities. Nothing counts as a use.
    pub fn related(&self, id: Id, depth: usize, limit: usize) -> Result<Vec<(Id, usize)>> {
        let (mut seen, mut out, mut frontier) = (std::collections::BTreeSet::from([id]), Vec::new(), vec![id]);
        for d in 1..=depth {
            let mut next = Vec::new();
            for x in frontier {
                let Some((_, _, v)) = self.current(x)? else { continue };
                let mut near = v.body.links.clone().unwrap_or_default();
                for t in crate::store::entity_terms(&v.body) {
                    near.extend(self.with_entity(t.trim_start_matches("entity:"))?);
                }
                for n in near {
                    if seen.insert(n) && self.current(n)?.is_some() {
                        out.push((n, d));
                        next.push(n);
                        if out.len() >= limit {
                            return Ok(out);
                        }
                    }
                }
            }
            frontier = next;
        }
        Ok(out)
    }

    /// Damage found in the segments since the store opened, as (cluster, segment, offset, length):
    /// stretches reading skipped, each copied to `damaged/`. Empty when sound.
    pub fn damaged(&self) -> Vec<(u32, u32, u64, u64)> {
        let mut out = Vec::new();
        for c in self.inner.clusters.read().unwrap().values() {
            let g = c.read().unwrap();
            out.extend(g.damaged.iter().map(|&(seg, at, len)| (g.no, seg, at, len)));
        }
        out
    }

    /// Pinned memories, then recall's results for the cue packed into `budget` characters (about
    /// four per token in English). The stable part is never cut: over the budget, fresh is empty.
    pub fn assemble_context(&self, text: &str, embedding: &[f32], budget: usize) -> Result<Context> {
        self.assemble_context_with(text, embedding, budget, &|t: &str| t.len())
    }

    /// `assemble_context` with the budget in the caller's own units: `size(text)` counts one
    /// memory's line, for example with the model's tokenizer.
    pub fn assemble_context_with(&self, text: &str, embedding: &[f32], budget: usize, size: &dyn Fn(&str) -> usize) -> Result<Context> {
        self.assemble_context_full(text, embedding, budget, size, false)
    }

    /// `assemble_context_with`, and with `whole` a faded memory's verbatim text, for a cue that
    /// asks what the assistant said: a conversation faded by `Dialogue`
    /// kept only the user's words. The caller decides, with its own model.
    pub fn assemble_context_full(&self, text: &str, embedding: &[f32], budget: usize, size: &dyn Fn(&str) -> usize, whole: bool) -> Result<Context> {
        let agent = self.agent_time();
        let mut pinned: Vec<Id> = self.focus().iter().filter(|e| e.pinned_until > agent).map(|e| e.memory_id).collect();
        pinned.sort_unstable();
        pinned.dedup();
        let norm = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let (mut stable, mut kept, mut taken) = (String::new(), Vec::new(), std::collections::HashSet::new());
        for id in pinned {
            if let Some((_, _, v)) = self.current(id)? {
                let t = v.body.text.unwrap_or_default();
                stable.push_str(&format!("[trust {}] {}\n", v.trust, t));
                taken.insert(norm(&t));
                kept.push(id);
            }
        }
        // recall marks every hit as used, so ask for about what the budget can hold, not 100
        let used = size(&stable);
        let k = (budget.saturating_sub(used) * text.len().max(1) / size(text).max(1) / 200).clamp(5, 100);
        let hits = self.recall(text, embedding, crate::RecallOpts { k, probe: None, meaning_weight: None })?;
        // of copies with the same text, only the most trusted
        let mut best: std::collections::HashMap<String, u8> = std::collections::HashMap::new();
        for h in &hits {
            let e = best.entry(norm(&h.text)).or_insert(h.trust);
            *e = (*e).max(h.trust);
        }
        let (mut left, mut fresh, mut forms) = (budget.saturating_sub(used), Vec::new(), Vec::new());
        for mut h in hits {
            let n = norm(&h.text);
            if kept.contains(&h.memory_id) || best[&n] > h.trust || taken.contains(&n) {
                continue;
            }
            if whole && h.level > 0 {
                // a fade kept the user's words: the verbatim text has what the assistant said
                if let Some(t) = self.archived_version(h.memory_id, Some(0))?.and_then(|v| v.body.text) {
                    (h.text, h.level) = (t, 0);
                }
            }
            let cost = size(&h.text) + 1; // the line and its break
            let form = if cost <= left {
                left -= cost;
                if h.level == 0 { Form::Full } else { Form::Short }
            } else {
                // the most words that fit with the mark after them, found by halving
                let words: Vec<&str> = h.text.split_whitespace().collect();
                let cut = |m: usize| format!("{} …", words[..m].join(" "));
                let (mut lo, mut hi) = (0, words.len());
                while lo < hi {
                    let mid = (lo + hi).div_ceil(2);
                    if size(&cut(mid)) < left { lo = mid } else { hi = mid - 1 } // the line and its break fit
                }
                if lo < MIN_CUT_WORDS {
                    continue;
                }
                h.text = cut(lo);
                left -= size(&h.text) + 1;
                Form::Cut
            };
            taken.insert(n);
            fresh.push(h);
            forms.push(form);
        }
        let stable_hash = crc32c::crc32c(stable.as_bytes());
        self.inner.meter.context(stable_hash);
        // the memories the last context had first, in its order: the prompt's prefix repeats further
        if self.manifest().recall.context_keep_order {
            let mut last = self.inner.last_fresh.lock().unwrap();
            let at = |h: &crate::memory::Hit| last.iter().position(|id| *id == h.memory_id).unwrap_or(usize::MAX);
            let mut both: Vec<(usize, (crate::memory::Hit, Form))> = fresh.into_iter().zip(forms).enumerate().collect();
            both.sort_by_key(|(rank, (h, _))| (at(h), *rank));
            (fresh, forms) = both.into_iter().map(|(_, x)| x).unzip();
            *last = fresh.iter().map(|h| h.memory_id).collect();
        }
        Ok(Context { stable_hash, stable, pinned: kept, fresh, forms })
    }

    /// Every live memory as `(id, home cluster, index entry)`, sorted by id: for listing and
    /// export. Reads each cluster's index once; no record is read and nothing counts as a use.
    pub fn memories(&self) -> Result<Vec<(Id, u32, IndexEntry)>> {
        self.inner.refresh()?;
        let mut out = Vec::new();
        for c in self.inner.clusters.read().unwrap().values() {
            let g = c.read().unwrap();
            out.extend(g.entries.all()?.iter().filter(|(_, e)| !e.deleted && !e.pointer).map(|(id, e)| (*id, g.no, *e)));
        }
        out.sort_unstable_by_key(|m| m.0);
        Ok(out)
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
    /// Adds recall's hits (id, home) to focus, then drops the weakest past `focus.max_entries`.
    pub(crate) fn focus_add(&self, hits: &[(Id, u32)], agent: i64) {
        let max = self.manifest().focus.max_entries as usize;
        let mut f = self.inner.focus.lock().unwrap();
        let mut homes = self.inner.focus_homes.lock().unwrap();
        homes.extend(hits.iter().copied());
        for (id, _) in hits {
            match f.iter_mut().find(|e| e.memory_id == *id) {
                Some(e) => e.added_at = agent,
                None => f.push(FocusEntry { memory_id: *id, added_at: agent, pinned_until: 0 }),
            }
        }
        if f.len() <= max {
            return;
        }
        // each member's entry, read through one open per home cluster
        let unpinned: Vec<(usize, Id)> = f.iter().enumerate().filter(|(_, e)| e.pinned_until <= agent).map(|(i, e)| (i, e.memory_id)).collect();
        let mut by_home: std::collections::BTreeMap<u32, Vec<(usize, Id)>> = Default::default();
        for &(i, id) in &unpinned {
            let home = homes.get(&id).copied().or_else(|| self.inner.locator.read().unwrap().memory(&id).map(|m| m.home));
            if let Some(h) = home {
                by_home.entry(h).or_default().push((i, id));
            }
        }
        let mut entry: std::collections::HashMap<usize, IndexEntry> = Default::default();
        for (h, members) in by_home {
            let Some(c) = self.inner.cluster(h) else { continue };
            let ids: Vec<Id> = members.iter().map(|m| m.1).collect();
            // focus ranking only: an entry that can't be read ranks weakest
            let found = c.read().unwrap().entries.get_many(&ids).unwrap_or_default();
            for ((i, _), e) in members.iter().zip(found) {
                if let Some(e) = e.filter(|e| !e.deleted && !e.pointer) {
                    entry.insert(*i, e);
                }
            }
        }
        // each unpinned entry scored once, then the weakest go (pinned ones never do); strength
        // doesn't change while they go, so this drops what dropping one at a time would
        let s = &self.manifest().strength;
        let mut weak: Vec<(usize, f64)> = unpinned.iter().map(|(i, _)| (*i, entry.get(i).map_or(f64::MIN, |x| strength(agent, x.first_seen, x.last_access, x.access_count, s.decay) + s.importance_boost * x.importance as f64))).collect();
        weak.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let gone: std::collections::BTreeSet<usize> = weak.iter().take(f.len() - max).map(|(i, _)| *i).collect();
        let mut i = 0;
        f.retain(|_| {
            i += 1;
            !gone.contains(&(i - 1))
        });
        homes.retain(|id, _| f.iter().any(|e| e.memory_id == *id));
    }
}
