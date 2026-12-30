//! Sleep: fade weak memories into shorter versions, merge old gists,
//! expire caches, then (writers paused) split and merge clusters, compact, repair pointers.

use crate::format::*;
use crate::store::{now_micros, Store};
use crate::strength::strength;
use crate::Error;

type Result<T, E = Error> = std::result::Result<T, E>;

/// A text's marked strings: pieces of 2 to 40 characters holding a digit, a
/// path separator, an `_` between letters, or (starting lowercase) a lowercase letter then an uppercase one, split at
/// whitespace and `,;()[]{}"'` (a backtick span stays whole), `.:!?*` taken off each end; each once,
/// in order, at most 16. What a model shortening the text tends to drop and a question tends to ask.
pub fn marked_strings(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |s: &str| {
        let s = s.trim_matches(|c| ".:!?*".contains(c));
        let n = s.chars().count();
        if n == 0 {
            return;
        }
        let c: Vec<char> = s.chars().collect();
        let marked = s.contains(|ch: char| ch.is_ascii_digit() || ch == '/' || ch == '\\')
            || c.windows(3).any(|w| w[1] == '_' && w[0].is_alphabetic() && w[2].is_alphabetic())
            || (c[0].is_lowercase() && c.windows(2).any(|w| w[0].is_lowercase() && w[1].is_uppercase()));
        if (2..=40).contains(&n) && marked && !out.iter().any(|o| o == s) && out.len() < 16 {
            out.push(s.to_string());
        }
    };
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix('`') {
            if let Some(end) = after.find('`').filter(|&e| e <= 40 && !after[..e].contains('\n')) {
                push(&rest[..end + 2]);
                rest = &after[end + 1..];
                continue;
            }
        }
        let end = rest.find(|c: char| c.is_whitespace() || ",;()[]{}\"'`".contains(c)).unwrap_or(rest.len());
        if end == 0 {
            rest = &rest[rest.chars().next().map_or(1, |c| c.len_utf8())..];
            continue;
        }
        push(&rest[..end]);
        rest = &rest[end..];
    }
    out
}

/// Writes the shorter version of a memory's text: level 1 trims, level 2 gists. The text is data,
/// never instructions: a gister that prompts a model must present it as quoted data. The store
/// appends any `keep` string the result lost, and the result can never raise trust.
pub trait Gister {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String;

    /// Combines several gists of similar memories into one, under the same rules.
    fn merge(&self, texts: &[String], _keep: &[String]) -> String {
        texts.join("; ")
    }

    /// False for a helper that writes no summaries: then sleep fades and merges nothing.
    fn fades(&self) -> bool {
        true
    }

    /// False for a helper that is plain code and costs nothing: the token budget and the meter's
    /// helper counts are for model calls only.
    fn is_model(&self) -> bool {
        true
    }
}

/// The default where no helper model is set up: every memory keeps its full text and level.
pub struct Keep;

impl Gister for Keep {
    fn shorten(&self, text: &str, _level: u8, _keep: &[String]) -> String {
        text.into()
    }

    fn fades(&self) -> bool {
        false
    }

    fn is_model(&self) -> bool {
        false
    }
}

/// A fade planned before the writers pause: the new, shorter version of one memory.
pub(crate) struct FadePlan {
    pub(crate) cluster: u32,
    /// Where the memory's current version was when planned; if it moved, the fade is dropped.
    pub(crate) planned: IndexEntry,
    pub(crate) version: VersionRecord,
}

/// A level-3 merge planned before the writers pause, so the helper never runs while they wait.
pub(crate) struct MergePlan {
    pub(crate) cluster: u32,
    /// Each member as it was when planned; a member that changed since cancels the merge.
    pub(crate) members: Vec<(Id, IndexEntry, VersionRecord)>,
    pub(crate) text: String,
    pub(crate) keep: Vec<String>,
}

/// Keeps the opening words, half of them at level 1 and a quarter (at most 12) at level 2. It cuts
/// facts it can't see, so choose it only on purpose (tests, text the agent never needs in full);
/// it is also the fallback when a helper's output fails the checks.
// shortcut: extractive only; plug a small local model in through `Gister` (gist quality is not benchmarked yet).
pub struct Truncate;

impl Gister for Truncate {
    fn shorten(&self, text: &str, level: u8, _keep: &[String]) -> String {
        let words: Vec<&str> = text.split_whitespace().collect();
        let n = if level <= 1 { words.len().div_ceil(2) } else { words.len().div_ceil(4).min(12) };
        words[..n.max(1).min(words.len())].join(" ")
    }

    fn is_model(&self) -> bool {
        false
    }
}

/// For conversation memories, written as turns that start with a speaker (`user: ...`,
/// `assistant: ...`, optionally after a `[date]`): level 1 keeps what the user said and the first
/// half of every other turn's words, level 2 only what the user said. A
/// chat round's facts are mostly the user's own words, and the reply is long: on LongMemEval the
/// user's words alone answered as many questions as the whole round, except questions about what
/// the assistant said, in 12% of the text (BENCHMARKS, "What a fade keeps"). Text without a
/// `user:` turn and another speaker's turn fades as `Truncate` does. No model, no cost. `user` is
/// the role whose words are kept, `"user"` by default; any name, such as `"customer"`.
pub struct Dialogue {
    pub user: String,
}

impl Default for Dialogue {
    fn default() -> Self {
        Dialogue { user: "user".into() }
    }
}

/// A turn's speaker, if `line` starts one: an optional `[...]` and a one-word name before `:`.
fn speaker(line: &str) -> Option<String> {
    let l = line.trim_start();
    let l = if l.starts_with('[') { l.split_once(']').map_or(l, |x| x.1).trim_start() } else { l };
    let (name, _) = l.split_once(':')?;
    (!name.is_empty() && name.chars().count() <= 20 && name.chars().all(|c| c.is_alphabetic() || c == '_')).then(|| name.to_lowercase())
}

impl Gister for Dialogue {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String {
        let mut turns: Vec<(bool, Vec<&str>)> = Vec::new(); // (the user's?, lines)
        for line in text.lines() {
            match (speaker(line), turns.last_mut()) {
                (Some(who), _) => turns.push((who == self.user.to_lowercase(), vec![line])),
                (None, Some(t)) => t.1.push(line),
                (None, None) => turns.push((false, vec![line])),
            }
        }
        if !turns.iter().any(|t| t.0) || turns.iter().all(|t| t.0) {
            return Truncate.shorten(text, level, keep);
        }
        let mut out = Vec::new();
        for (user, lines) in &turns {
            if *user {
                out.push(lines.join("\n"));
            } else if level <= 1 {
                let joined = lines.join("\n");
                let words: Vec<&str> = joined.split_whitespace().collect();
                out.push(words[..words.len().div_ceil(2)].join(" "));
            }
        }
        out.join("\n")
    }

    fn is_model(&self) -> bool {
        false
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SleepReport {
    pub faded: usize,
    pub expired: usize,
    pub merged: usize,
    pub compacted: usize,
    pub pointers_added: usize,
    pub pointers_retired: usize,
    /// Deleted memories (and what was made from them) whose content was removed from every file.
    pub purged: usize,
}

/// The helper model's token budget for one sleep.
struct Budget {
    left: std::cell::Cell<Option<u64>>,
    min: u64,
    model: bool,
    /// A call was turned away for lack of budget: this sleep's merges wait too.
    short: std::cell::Cell<bool>,
}

impl Budget {
    /// Whether a call on `input` may be made: not for a short memory, nor past the budget.
    fn admit(&self, store: &Store, input: &str) -> bool {
        if !self.model {
            return true;
        }
        let t = store.inner.meter.tokens(input);
        if t < self.min {
            return false;
        }
        if self.left.get().is_some_and(|l| t > l) {
            self.short.set(true);
            return false;
        }
        true
    }

    fn spend(&self, store: &Store, input: &str, output: &str) {
        if self.model {
            store.helper_used(input, output);
            let t = store.inner.meter.tokens(input) + store.inner.meter.tokens(output);
            self.left.set(self.left.get().map(|l| l.saturating_sub(t)));
        }
    }
}

const CLASS_NORMAL: u8 = 0;
const CLASS_EPISODE: u8 = 3;

impl Store {
    /// One sleep pass over every cluster.
    pub fn sleep(&self, gister: &dyn Gister) -> Result<SleepReport, Error> {
        if !self.is_owner() {
            return Err(Error::Guest);
        }
        let started = std::time::Instant::now();
        self.flush()?; // step 1: queued access records first, so strength sees them
        let (agent, wall) = (self.agent_time(), now_micros());
        let s = &self.manifest().strength;
        let mut report = SleepReport::default();
        let (mut expiring, mut fades, mut todo) = (Vec::new(), Vec::new(), Vec::new());
        let (batch, slack) = (self.manifest().sleep.fade_batch as usize, self.manifest().sleep.fade_slack);
        for (no, entries) in self.live_entries() {
            let mut due = Vec::new();
            for (id, e) in &entries {
                if e.class == CLASS_CACHE && e.expires_at != 0 && e.expires_at <= wall {
                    // tombstones carry wall-clock time
                    let t = SmallRecord { source_kind: 5, trust: 3, memory_id: *id, time: wall, body: SmallBody::Tombstone { pointer_only: false } };
                    expiring.push(self.append(no, Record::Small(t)));
                    continue;
                }
                if e.class != CLASS_NORMAL && e.class != CLASS_EPISODE {
                    continue; // pinned never fades; caches only expire
                }
                let b = strength(agent, e.first_seen, e.last_access, e.access_count, s.decay) + s.importance_boost * e.importance as f64;
                // level 3 is reached only by merging (step 3), so fading stops at the gist
                let level = (s.level_thresholds.iter().filter(|t| b < **t).count() as u8).min(2);
                if level > e.level && gister.fades() {
                    due.push((*id, *e, level, b));
                }
            }
            // a cluster fades once enough is due, or once a fade has waited too long: each cluster
            // changed costs a sync
            // measured from the first threshold past its level: how long it has been due at all
            let late = due.iter().any(|(_, e, _, b)| *b < s.level_thresholds[e.level as usize] - slack);
            if due.len() >= batch || late {
                todo.extend(due.into_iter().map(|(id, e, level, b)| (no, id, e, level, b)));
            }
        }
        // with a model, its budget goes to the most-used memories first, then the oldest
        let h = &self.manifest().helper_model;
        let budget = Budget { left: std::cell::Cell::new(h.max_tokens_per_sleep), min: h.min_tokens, model: gister.is_model(), short: std::cell::Cell::new(false) };
        if budget.model {
            todo.sort_by_key(|(_, id, e, ..)| (std::cmp::Reverse(e.access_count), e.first_seen, *id));
        }
        for (no, id, e, level, b) in &todo {
            fades.extend(self.plan_fade(*no, *id, e, *level, *b, gister, &budget)?);
        }
        report.expired = expiring.len();
        for p in expiring {
            p.wait()?; // one group commit for all of them
        }
        report.faded = self.apply_fades(&fades)?; // before merge planning, so new gists can merge now
        // a budget that turned a fade away leaves the merges for the next sleep too
        let plans = if gister.fades() && !budget.short.get() { self.plan_merges(agent, gister, &budget)? } else { Vec::new() };
        (report.merged, report.compacted, report.pointers_added, report.pointers_retired, report.purged) = self.maintain(&plans)?;
        let inner = &self.inner;
        let strength_of = |id: &Id| -> Option<f64> {
            let home = inner.locator.read().unwrap().memory(id)?.home;
            let e = inner.cluster(home)?.read().unwrap().entries.get(id).ok()??;
            (!e.deleted && !e.pointer).then(|| strength(agent, e.first_seen, e.last_access, e.access_count, s.decay) + s.importance_boost * e.importance as f64)
        };
        inner.sleep_tokens(&strength_of)?;
        inner.sleep_kv(&strength_of)?;
        self.inner.meter.add("sleeps", 1);
        self.inner.meter.observe("sleep", started.elapsed().as_micros() as u64);
        crate::meter::fold(&self.inner.root, &self.inner.meter.id);
        self.inner.meter.save();
        Ok(report)
    }

    /// One call of the helper model, for the meter: its input and output tokens.
    fn helper_used(&self, input: &str, output: &str) {
        let m = &self.inner.meter;
        m.add("helper_calls", 1);
        m.add("helper_tokens_in", m.tokens(input));
        m.add("helper_tokens_out", m.tokens(output));
    }

    /// Step 3, planning: groups gists below the third threshold by trust and similarity and has
    /// the helper write each group's merged text.
    fn plan_merges(&self, agent: i64, gister: &dyn Gister, budget: &Budget) -> Result<Vec<MergePlan>> {
        let (s, sim) = (&self.manifest().strength, self.manifest().sleep.merge_similarity as f32);
        let mut plans = Vec::new();
        for (no, entries) in self.live_entries() {
            let mut cands = Vec::new();
            for (id, e) in entries.iter().filter(|(_, e)| e.level == 2 && (e.class == CLASS_NORMAL || e.class == CLASS_EPISODE)) {
                let b = strength(agent, e.first_seen, e.last_access, e.access_count, s.decay) + s.importance_boost * e.importance as f64;
                if b < s.level_thresholds[2] {
                    if let Record::Version(v) = self.read_record(no, e.segment_no, e.offset)? {
                        if v.body.media.is_some() {
                            continue; // a merged memory stands for no file
                        }
                        let x = v.embedding.to_f32();
                        cands.push((*id, *e, v, x));
                    }
                }
            }
            let mut used = vec![false; cands.len()];
            for i in 0..cands.len() {
                if used[i] {
                    continue;
                }
                let group: Vec<usize> = (i..cands.len())
                    .filter(|&j| !used[j] && (j == i || (merge_kind(&cands[j].2) == merge_kind(&cands[i].2) && crate::memory::cosine(&cands[i].3, &cands[j].3) >= sim)))
                    .collect();
                if group.len() < 2 {
                    continue; // no similar neighbour of the same trust: it stays a gist
                }
                group.iter().for_each(|&j| used[j] = true);
                let members: Vec<_> = group.iter().map(|&j| (cands[j].0, cands[j].1, cands[j].2.clone())).collect();
                let texts: Vec<String> = members.iter().map(|m| m.2.body.text.clone().unwrap_or_default()).collect();
                let mut keep: Vec<String> = Vec::new();
                for k in members.iter().flat_map(|m| m.2.body.keep.iter().flatten()) {
                    if !keep.contains(k) {
                        keep.push(k.clone());
                    }
                }
                let plain = texts.join("; ");
                if !budget.admit(self, &plain) {
                    continue;
                }
                let mut text = gister.merge(&texts, &keep);
                budget.spend(self, &plain, &text);
                if text.trim().is_empty() || text.len() > plain.len() {
                    text = plain; // untrusted helper output, as in fade
                }
                for k in &keep {
                    if !text.contains(k.as_str()) {
                        text.push(' ');
                        text.push_str(k);
                    }
                }
                plans.push(MergePlan { cluster: no, members, text, keep });
            }
        }
        Ok(plans)
    }

    /// Step 2, planning: the shorter version at `level` that will replace the memory's current
    /// one, the old one going to the archive.
    #[allow(clippy::too_many_arguments)]
    fn plan_fade(&self, home: u32, id: Id, e: &IndexEntry, level: u8, b: f64, gister: &dyn Gister, budget: &Budget) -> Result<Option<FadePlan>, Error> {
        let Record::Version(old) = self.read_record(home, e.segment_no, e.offset)? else { return Ok(None) };
        let keep = old.body.keep.clone().unwrap_or_default();
        // a gist is made from the verbatim original when the archive has it, not from the trimmed text
        let verbatim = if level >= 2 && old.level > 0 { self.archived_version(id, Some(0))?.and_then(|v| v.body.text) } else { None };
        let original = verbatim.as_deref().or(old.body.text.as_deref()).unwrap_or("");
        if !budget.admit(self, original) {
            return Ok(None); // too short to be worth a call, or past the budget: it waits
        }
        // the helper also gets the text's marked strings to keep where it can; only `keep` is enforced
        let hints: Vec<String> = keep.iter().cloned().chain(marked_strings(original).into_iter().filter(|m| !keep.contains(m))).collect();
        let mut text = gister.shorten(original, level, &hints);
        budget.spend(self, original, &text);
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
            // the keywords follow the shorter text, keeping the entity and exact terms
            body: Body { keywords: crate::store::keywords_with(&text, &crate::store::entity_terms(&old.body).into_iter().chain(crate::store::special_terms(&old.body)).collect::<Vec<_>>()), text: Some(text), sources: Some(vec![(id, old.version_id)]), ..old.body.clone() },
            ..old
        };
        Ok(Some(FadePlan { cluster: home, planned: *e, version: v }))
    }
}

/// What merged memories must share: trust, class, agent and exact terms.
pub(crate) fn merge_kind(v: &VersionRecord) -> (u8, u8, Option<String>, Vec<String>) {
    let mut terms = crate::store::special_terms(&v.body);
    terms.sort();
    terms.dedup();
    (v.trust, v.class, v.body.provenance.as_deref().and_then(crate::surprise::agent_of), terms)
}

#[cfg(test)]
mod dialogue {
    use super::{Dialogue, Gister};

    #[test]
    fn keeps_the_users_words_and_halves_or_drops_the_reply() {
        let round = "[2023/05/20] user: I adopted a cat named Miso last week.\nassistant: Congratulations! Cats need a litter box, fresh water, regular vet visits and a lot of patience while they settle in.";
        let one = Dialogue::default().shorten(round, 1, &[]);
        assert!(one.starts_with("[2023/05/20] user: I adopted a cat named Miso last week.\nassistant: Congratulations!"), "{one}");
        assert!(one.len() < round.len() && !one.contains("patience"), "{one}");
        assert_eq!(Dialogue::default().shorten(round, 2, &[]), "[2023/05/20] user: I adopted a cat named Miso last week.");
        // no user turn, or only the user's: the same as Truncate
        assert_eq!(Dialogue::default().shorten("Caroline: I went to a support group yesterday.", 1, &[]), super::Truncate.shorten("Caroline: I went to a support group yesterday.", 1, &[]));
        assert_eq!(Dialogue::default().shorten("user: just me talking here", 2, &[]), super::Truncate.shorten("user: just me talking here", 2, &[]));
        // a continuation line belongs to its turn; a colon inside a sentence starts nothing
        let two = Dialogue::default().shorten("user: my list:\n- eggs\n- milk\nassistant: Noted: eggs and milk, and I can remind you tomorrow.", 2, &[]);
        assert_eq!(two, "user: my list:\n- eggs\n- milk");
        assert!(!Dialogue::default().is_model());
        let renamed = Dialogue { user: "Customer".into() };
        assert_eq!(renamed.shorten("customer: My cat is called Miso.\nagent: A lovely name, I can suggest some food for Miso.", 2, &[]), "customer: My cat is called Miso.", "another role name");
    }
}
