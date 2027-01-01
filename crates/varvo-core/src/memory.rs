//! Write and recall: routing by nearest centroid, k-means on a
//! bulk load, parallel cluster reads, BM25 over the keyword index, weighted reciprocal rank fusion.

use crate::format::*;
use crate::store::{now_micros, term_counts, tokens, IdMap, Pending, Store};
use crate::strength::strength;
use crate::Error;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::sync::Arc;
use std::thread;

type Result<T, E = Error> = std::result::Result<T, E>;

const RRF_K: f64 = 60.0;
const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;

#[derive(Debug, Clone, Default)]
pub struct NewMemory {
    pub text: String,
    pub embedding: Vec<f32>,
    pub class: u8,
    pub source_kind: u8,
    pub trust: u8,
    pub importance: u8,
    pub provenance: String,
    pub session_no: u64,
    /// Exact strings (names, numbers, dates) every shorter version must still contain.
    pub keep: Vec<String>,
    /// Memories this one is about or follows from: walked by `related`.
    pub links: Vec<Id>,
    /// Names of the people, places and things it is about (the caller extracts them): memories
    /// sharing one are connected, and each is found by exact word.
    pub entities: Vec<String>,
    /// The memories, at their versions, this was made from (a summary, a reflection, an answer):
    /// it cites them, and deleting one of them deletes this too.
    pub sources: Vec<(Id, Id)>,
    /// Exact terms to index beside the text's own words, as they are (a tag, `tag:orders`):
    /// found by `with_term`-style lookups, never produced by a cue.
    pub terms: Vec<String>,
    /// A `cache` memory's lifetime in seconds of wall time, instead of `cache.default_ttl_seconds`.
    pub ttl_seconds: Option<u64>,
    /// For `cache` memories: the tool call's key, from `lookups::cache_key`.
    pub cache_key: Option<[u8; 32]>,
    /// The file the memory stands for: JSON with `type` (`image/png`) and `uri`.
    /// The embedding is then the file's, the text what the caller says about it.
    pub media: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub memory_id: Id,
    pub text: String,
    pub trust: u8,
    /// Cosine between the cue and the memory.
    pub similarity: f32,
    /// Fused score the hits are ordered by.
    pub score: f64,
    /// 0 verbatim, 1 trimmed, 2 gist, 3 merged: above 0, `recall_detail` has a fuller version.
    pub level: u8,
    /// For citing it: which version this text is, who wrote it, where it came from, and when.
    pub version_id: Id,
    pub source_kind: u8,
    pub provenance: Option<String>,
    pub created_at: i64,
    /// The file it stands for, if any: JSON with `type` and `uri`.
    pub media: Option<String>,
    /// A file named in its anchors changed since it was written: check before relying on it.
    pub stale: bool,
}

/// Whether a provenance's anchors name a file that changed, appeared or went.
fn anchors_changed(provenance: Option<&str>) -> bool {
    match provenance.filter(|p| p.contains("\"anchors\"")) {
        Some(p) => serde_json::from_str::<serde_json::Value>(p).is_ok_and(|v| crate::toolcache::files_changed(&v["anchors"])),
        None => false,
    }
}

/// What recall may return; `Filter::default()` lets everything through.
#[derive(Debug, Clone, Default)]
pub struct Filter {
    /// The lowest trust returned.
    pub min_trust: u8,
    /// Only these classes (0 normal, 1 pinned, 2 cache, 3 episode); `None` for all.
    pub classes: Option<Vec<u8>>,
    /// Only these source kinds (0 user, 1 agent, 2 tool, 3 web, 4 derived, 5 system); `None` for all.
    pub sources: Option<Vec<u8>>,
    /// Only this session.
    pub session: Option<u64>,
    /// Only versions written in this window of wall-clock microseconds, either end open with `None`.
    pub created_after: Option<i64>,
    pub created_before: Option<i64>,
    /// Only memories these agents wrote: the `agent` key of their provenance.
    pub agents: Option<Vec<String>>,
    /// Only these kinds: `text`, or a media type's first part (`image`, `video`).
    pub kinds: Option<Vec<String>>,
}

impl Filter {
    pub fn allows(&self, v: &VersionRecord) -> bool {
        v.trust >= self.min_trust
            && self.classes.as_ref().is_none_or(|c| c.contains(&v.class))
            && self.sources.as_ref().is_none_or(|s| s.contains(&v.source_kind))
            && self.session.is_none_or(|s| s == v.session_no)
            && self.created_after.is_none_or(|t| v.created_at > t)
            && self.created_before.is_none_or(|t| v.created_at < t)
            && self.agents.as_ref().is_none_or(|a| v.body.provenance.as_deref().and_then(crate::surprise::agent_of).is_some_and(|x| a.contains(&x)))
            && self.kinds.as_ref().is_none_or(|k| k.contains(&crate::store::kind_of(&v.body).unwrap_or_else(|| "text".into())))
    }
}

/// Scores recall's top hits for the cue, one score per hit, higher first: a cross-encoder, say.
pub type Reranker<'a> = &'a dyn Fn(&str, &[Hit]) -> Vec<f64>;

/// `None` takes the value from `MANIFEST`. A meaning_weight of 1 ranks by meaning only, 0 by keywords only.
#[derive(Debug, Clone, Copy)]
pub struct RecallOpts {
    pub k: usize,
    pub probe: Option<usize>,
    pub meaning_weight: Option<f64>,
}

/// Eight running sums, so the compiler can use SIMD (one sequential float sum cannot be vectorized).
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    let mut acc = [0f32; 8];
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// `dot(q, x)` for x an int8 embedding's bytes (scale `f32`, then one `i8` per dimension), without
/// decoding x first: each xᵢ is the value `decode_f32` gives and the sums go in `dot`'s order, so
/// the result is the same to the bit.
fn dot_i8(q: &[f32], b: &[u8]) -> f32 {
    let (scale, v) = (f32::from_le_bytes(b[..4].try_into().unwrap()), &b[4..]);
    let ((cq, rq), (cv, rv)) = (q.as_chunks::<8>(), v.as_chunks::<8>());
    let tail: f32 = rq.iter().zip(rv).map(|(x, y)| x * (*y as i8 as f32 * scale)).sum();
    let mut acc = [0f32; 8];
    for (x, y) in cq.iter().zip(cv) {
        for i in 0..8 {
            acc[i] += x[i] * (y[i] as i8 as f32 * scale);
        }
    }
    acc.iter().sum::<f32>() + tail
}

pub(crate) fn norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

/// Recalls running now, in every store of the process: the cores are shared among them.
static RUNNING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// One recall counted in `RUNNING` while it lives; `.0` is how many run, itself included.
struct Running(usize);

impl Running {
    fn start() -> Self {
        Running(RUNNING.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        RUNNING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let n = norm(a) * norm(b);
    if n == 0.0 {
        -1.0
    } else {
        dot(a, b) / n
    }
}

/// For each row of `data`: (best, its similarity, second best, its similarity) among unit `cents`.
pub(crate) fn assign(data: &[f32], d: usize, cents: &[f32]) -> Vec<(usize, f32, usize, f32)> {
    let threads = thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = (data.len() / d).div_ceil(threads).max(1) * d;
    thread::scope(|s| {
        let parts: Vec<_> = data
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    part.chunks(d)
                        .map(|x| {
                            let (mut b, mut s1, mut c, mut s2) = (0, f32::MIN, 0, f32::MIN);
                            for (i, cent) in cents.chunks(d).enumerate() {
                                let s = dot(x, cent);
                                if s > s1 {
                                    (c, s2, b, s1) = (b, s1, i, s);
                                } else if s > s2 {
                                    (c, s2) = (i, s);
                                }
                            }
                            (b, s1, c, s2)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        parts.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// The spill rule's candidates: this many nearest clusters other than home.
pub(crate) const SPILL_CANDIDATES: usize = 8;

/// SOAR's choice: among `cands`, the cluster whose offset from `x` runs most
/// across the home's, so it covers cues the home misses. Any vector length; scaled to 1 here.
pub(crate) fn spill_pick<'a>(x: &[f32], home: &[f32], cands: impl IntoIterator<Item = (u32, &'a [f32])>, weight: f32) -> Option<u32> {
    let unit = |v: &[f32]| {
        let n = norm(v).max(1e-12);
        v.iter().map(|a| a / n).collect::<Vec<f32>>()
    };
    let (x, h) = (unit(x), unit(home));
    let r: Vec<f32> = x.iter().zip(&h).map(|(a, b)| a - b).collect();
    let rn = norm(&r).max(1e-12);
    cands
        .into_iter()
        .map(|(no, c)| {
            let off: Vec<f32> = x.iter().zip(unit(c)).map(|(a, b)| a - b).collect();
            let along = dot(&off, &r) / rn;
            (no, dot(&off, &off) + weight * along * along)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(no, _)| no)
}

/// Each row's spill cluster (an index into `cents`) for a bulk load whose homes are `homes`.
pub(crate) fn spill_assign(data: &[f32], d: usize, cents: &[f32], homes: &[usize], weight: f32) -> Vec<Option<usize>> {
    let threads = thread::available_parallelism().map_or(4, |n| n.get());
    let rows = (data.len() / d).div_ceil(threads).max(1);
    thread::scope(|s| {
        let parts: Vec<_> = data
            .chunks(rows * d)
            .zip(homes.chunks(rows))
            .map(|(part, hs)| {
                s.spawn(move || {
                    part.chunks(d)
                        .zip(hs)
                        .map(|(x, &home)| {
                            let mut near: Vec<(usize, f32)> = cents.chunks(d).map(|c| dot(x, c)).enumerate().filter(|(i, _)| *i != home).collect();
                            let k = SPILL_CANDIDATES.min(near.len());
                            if k == 0 {
                                return None;
                            }
                            near.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
                            let cands = near[..k].iter().map(|&(i, _)| (i as u32, &cents[i * d..(i + 1) * d]));
                            spill_pick(x, &cents[home * d..(home + 1) * d], cands, weight).map(|i| i as usize)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        parts.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// Spherical k-means on unit rows, trained on a sample of 256 rows per cluster. Deterministic.
pub(crate) fn kmeans(data: &[f32], d: usize, k: usize, iters: usize) -> Vec<f32> {
    let n = data.len() / d;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize % below
    };
    let picks: Vec<usize> = if n <= 256 * k { (0..n).collect() } else { (0..256 * k).map(|_| rand(n)).collect() };
    let sample: Vec<f32> = picks.iter().flat_map(|&i| &data[i * d..(i + 1) * d]).copied().collect();
    let m = picks.len();
    let mut cents: Vec<f32> = (0..k).flat_map(|_| { let i = rand(m); sample[i * d..(i + 1) * d].to_vec() }).collect();
    for _ in 0..iters {
        let mut sums = vec![0f32; k * d];
        let mut counts = vec![0usize; k];
        for (row, (b, ..)) in sample.chunks(d).zip(assign(&sample, d, &cents)) {
            counts[b] += 1;
            sums[b * d..(b + 1) * d].iter_mut().zip(row).for_each(|(s, x)| *s += x);
        }
        for c in 0..k {
            let src = if counts[c] == 0 { let i = rand(m); sample[i * d..(i + 1) * d].to_vec() } else { sums[c * d..(c + 1) * d].to_vec() };
            let len = norm(&src).max(1e-12);
            cents[c * d..(c + 1) * d].iter_mut().zip(src).for_each(|(c, x)| *c = x / len);
        }
    }
    cents
}

/// What a recall copied from one cluster under its read lock, and the segment files it read after.
struct Loaded {
    no: u32,
    live: u32,
    /// Live entries only, sorted by id (the vectors file's rows are too).
    entries: IdTable<IndexEntry>,
    /// Only the cue's terms.
    terms: HashMap<String, Vec<Id>>,
    /// Segment bytes read, by segment: the offset they start at, and the bytes.
    segs: HashMap<u32, (u64, Vec<u8>)>,
    /// (memory id, similarity, home cluster if this is only a pointer)
    cands: Vec<(Id, f32, Option<u32>)>,
    /// Set when the vector cache answered and `segs` is empty: texts are read one record at a time.
    cluster: Option<crate::store::Shared>,
    /// Meaning score of each home candidate, computed in the worker (NaN for pointers).
    scores: Vec<f64>,
    /// Whether `cands` came from 4-bit vector rows, so their similarities are to be rescored.
    approx: bool,
    /// The segment files those reads opened, kept for this recall only. A segment is append-only,
    /// so the bytes at an offset never change, even after compaction retires the file.
    files: std::cell::RefCell<HashMap<u32, fs::File>>,
    /// Token count and cue-term counts, for keyword search: from the terms file, and from the
    /// texts the worker read for the rest. Counts, not texts: the hits read their few texts again.
    pre: crate::store::Counts,
}

/// One entry's similarity and home cluster (if a pointer), from the segment bytes read.
fn candidate(segs: &HashMap<u32, (u64, Vec<u8>)>, e: &IndexEntry, q: &[f32], qn: f32, ctx: &crate::store::Ctx) -> Result<Option<(f32, Option<u32>)>> {
    let (base, seg) = &segs[&e.segment_no];
    let b = &seg[(e.offset - base) as usize..];
    let len = ctx.frame(b).ok_or(FormatError::BadChecksum)?;
    // only a pointer needs a full parse, for its home cluster
    let home = match e.pointer.then(|| ctx.parse(&b[..len])).transpose()? {
        Some(Record::Small(SmallRecord { body: SmallBody::Pointer { home_cluster, .. }, .. })) => Some(home_cluster),
        _ => None,
    };
    let Some((x, n)) = embedding_of(&ctx.plain(&b[..len])?, ctx.embed)?.and_then(|emb| crate::store::vector(&emb, ctx)) else {
        return Ok(home.map(|h| (f32::NAN, Some(h)))); // a bare pointer: recall scores it from its home
    };
    Ok(Some((dot(q, &x) / (qn * n), home)))
}

/// `dot(q, x)` for a 4-bit row embedding: approximate, so recall rescores the
/// best of what it finds from the records.
fn dot_i4(q: &[f32], b: &[u8]) -> f32 {
    let (scale, v) = (f32::from_le_bytes(b[..4].try_into().unwrap()), &b[4..]);
    // 8 bytes (16 dimensions) at a time into 16 lanes, so the compiler can vectorize it
    let (qc, qr) = q.as_chunks::<16>();
    let mut acc = [0f32; 16];
    for (x, y) in qc.iter().zip(v.chunks_exact(8)) {
        for i in 0..8 {
            acc[2 * i] += x[2 * i] * ((y[i] << 4) as i8 >> 4) as f32;
            acc[2 * i + 1] += x[2 * i + 1] * ((y[i] as i8) >> 4) as f32;
        }
    }
    let mut tail = 0f32;
    for (i, x) in qr.iter().enumerate() {
        let (at, byte) = (qc.len() * 16 + i, v[(qc.len() * 16 + i) / 2]);
        tail += x * if at % 2 == 0 { ((byte << 4) as i8 >> 4) as f32 } else { ((byte as i8) >> 4) as f32 };
    }
    (acc.iter().sum::<f32>() + tail) * scale
}

/// More texts than this from one cluster, and reading it whole beats one read per record.
const TEXT_READS: usize = 64;

impl Loaded {
    /// Similarity to the cue of every entry read.
    fn candidates(&mut self, q: &[f32], qn: f32, ctx: &crate::store::Ctx) -> Result<()> {
        for (id, e) in &self.entries {
            if let Some((sim, home)) = candidate(&self.segs, e, q, qn, ctx)? {
                self.cands.push((*id, sim, home));
            }
        }
        Ok(())
    }

    /// Candidates from the cluster's vectors file, plus the entries it does not
    /// hold, read from their segments. False if the file can't be used: then the caller reads the
    /// segments whole.
    fn read_vectors(&mut self, c: &crate::store::Shared, cache: Option<&crate::store::ClusterCache>, q: &[f32], qn: f32, ctx: &crate::store::Ctx) -> Result<bool> {
        let segs: Vec<(u32, std::path::PathBuf)> = {
            let g = c.read().unwrap();
            g.segments().iter().map(|&n| (n, g.seg_path(n))).collect()
        };
        let Some(Ok(b)) = cache.map(|c| c.section(c.h.vectors)) else { return Ok(false) };
        let Ok(v) = VectorsView::new(&b, ctx.store_id) else {
            c.read().unwrap().terms_failed.store(true, std::sync::atomic::Ordering::Relaxed); // rewritten at the next save
            return Ok(false);
        };
        let four = v.spec == EmbedSpec { encoding: ENC_I4, ..ctx.embed } && ctx.vector_bits == 4;
        if v.cluster_no != self.no || (v.spec != ctx.embed && !four) {
            if v.spec.encoding == ENC_I4 {
                c.read().unwrap().terms_failed.store(true, std::sync::atomic::Ordering::Relaxed); // the setting changed: rewritten at the next save
            }
            return Ok(false);
        }
        self.approx = four;
        // rows and entries are both sorted by id: one walk matches them, no lookup per row
        let (mut x, entries) = (vec![0f32; q.len()], self.entries.rows());
        let (mut held, mut j) = (vec![false; entries.len()], 0);
        for i in 0..v.len() {
            let (id, seg, off, home, n, emb) = v.row(i);
            while j < entries.len() && entries[j].0 < id {
                j += 1;
            }
            if j < entries.len() && entries[j].0 == id && (entries[j].1.segment_no, entries[j].1.offset) == (seg, off) {
                let d = if four {
                    dot_i4(q, emb)
                } else if v.spec.encoding == ENC_I8 && emb.len() == q.len() + 4 {
                    dot_i8(q, emb)
                } else {
                    Embedding::decode_f32(emb, v.spec, &mut x)?;
                    dot(q, &x)
                };
                self.cands.push((id, d / (qn * n), (home != 0).then_some(home)));
                held[j] = true;
            }
        }
        // written since the file was: read only the segments that hold them
        let missing: Vec<(Id, IndexEntry)> = entries.iter().zip(&held).filter(|(_, h)| !**h).map(|((id, e), _)| (*id, *e)).collect();
        // each from its first missing record on: the tail written since the file, not the segment
        let mut need: BTreeMap<u32, u64> = BTreeMap::new();
        for (_, e) in &missing {
            need.entry(e.segment_no).and_modify(|o| *o = (*o).min(e.offset)).or_insert(e.offset);
        }
        for (n, p) in segs.into_iter().filter(|(n, _)| need.contains_key(n)) {
            let from = need[&n];
            let read = fs::File::open(p).and_then(|f| {
                let mut b = vec![0u8; f.metadata()?.len().saturating_sub(from) as usize];
                std::os::unix::fs::FileExt::read_exact_at(&f, &mut b, from)?;
                Ok(b)
            });
            match read {
                Ok(b) => drop(self.segs.insert(n, (from, b))),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false), // compaction moved them
                Err(e) => return Err(e.into()),
            }
        }
        for (id, e) in missing {
            if let Some((sim, home)) = candidate(&self.segs, &e, q, qn, ctx)? {
                self.cands.push((id, sim, home));
            }
        }
        Ok(true)
    }

    /// Reads, in the worker, every text keyword search may need from this cluster: the memories
    /// holding a cue term that is not in over half of them. On a cold disk these reads then run
    /// in parallel across clusters, not one after another.
    /// The texts `prefetch` would read from disk: neither counted by the terms file nor in a
    /// segment tail already in memory.
    fn uncovered_reads(&self) -> usize {
        let ids: BTreeSet<&Id> = self.terms.values().filter(|ids| ids.len() * 2 <= self.live as usize).flatten().filter(|id| !self.pre.contains_key(*id)).collect();
        ids.into_iter().filter(|id| !self.entries.get(id).is_some_and(|e| self.segs.get(&e.segment_no).is_some_and(|(base, _)| e.offset >= *base))).count()
    }

    fn prefetch(&mut self, cue: &[String], ctx: &crate::store::Ctx) -> Result<()> {
        let ids: BTreeSet<Id> = self.terms.values().filter(|ids| ids.len() * 2 <= self.live as usize).flatten().filter(|id| !self.pre.contains_key(*id)).copied().collect();
        for id in ids {
            if let Some(v) = self.version(&id, ctx)? {
                self.pre.insert(id, term_counts(&v.body, cue));
            }
        }
        Ok(())
    }

    fn version(&self, id: &Id, ctx: &crate::store::Ctx) -> Result<Option<VersionRecord>> {
        Ok(match self.record(id, ctx)? {
            Some(Record::Version(v)) => Some(v),
            _ => None,
        })
    }

    /// The embedding of the record this cluster's entry for `id` points at: the current version's,
    /// or a pointer's own copy (what its vectors-file row was made from).
    /// Hints that the record of this cluster's entry for `id` is about to be read (a rescore hints
    /// all of its candidates first, so a cold disk reads them together).
    fn will_read(&self, id: &Id) {
        let (Some(e), Some(c)) = (self.entries.get(id), &self.cluster) else { return };
        if self.segs.get(&e.segment_no).is_some_and(|(base, _)| e.offset >= *base) {
            return; // already in memory
        }
        let mut files = self.files.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(v) = files.entry(e.segment_no) {
            match fs::File::open(c.read().unwrap().seg_path(e.segment_no)) {
                Ok(f) => drop(v.insert(f)),
                Err(_) => return,
            }
        }
        crate::os_io::will_need(&files[&e.segment_no], e.offset, 8192); // a record is rarely longer
    }

    fn embedding(&self, id: &Id, ctx: &crate::store::Ctx) -> Result<Option<Embedding>> {
        let Some(e) = self.entries.get(id) else { return Ok(None) };
        // only the embedding: read the record's bytes, not decode its body (a rescore reads 50)
        let raw = match (self.segs.get(&e.segment_no).filter(|(base, _)| e.offset >= *base), &self.cluster) {
            (Some((base, seg)), _) => {
                let b = &seg[(e.offset - base) as usize..];
                b[..ctx.frame(b).ok_or(FormatError::BadChecksum)?].to_vec()
            }
            (None, Some(c)) => {
                let mut files = self.files.borrow_mut();
                let f = match files.entry(e.segment_no) {
                    std::collections::hash_map::Entry::Occupied(f) => f.into_mut(),
                    std::collections::hash_map::Entry::Vacant(v) => match fs::File::open(c.read().unwrap().seg_path(e.segment_no)) {
                        Ok(f) => v.insert(f),
                        Err(_) => return self.embedding_parsed(id, ctx), // compaction moved it
                    },
                };
                let mut b = crate::store::read_raw_at(f, e.offset, ctx)?;
                b.truncate(ctx.frame(&b).ok_or(FormatError::BadChecksum)?); // its own length, not the padding
                b
            }
            (None, None) => return Err(FormatError::Invalid("no segment bytes for a recall").into()),
        };
        Ok(embedding_of(&ctx.plain(&raw)?, ctx.embed)?)
    }

    fn embedding_parsed(&self, id: &Id, ctx: &crate::store::Ctx) -> Result<Option<Embedding>> {
        Ok(match self.record(id, ctx)? {
            Some(Record::Version(v)) => Some(v.embedding),
            Some(Record::Small(SmallRecord { body: SmallBody::Pointer { embedding, .. }, .. })) => embedding,
            _ => None,
        })
    }

    /// The record this cluster's entry for `id` points at: its current version, or a pointer.
    fn record(&self, id: &Id, ctx: &crate::store::Ctx) -> Result<Option<Record>> {
        let Some(e) = self.entries.get(id) else { return Ok(None) };
        let rec = match (self.segs.get(&e.segment_no).filter(|(base, _)| e.offset >= *base), &self.cluster) {
            (Some((base, seg)), _) => {
                let b = &seg[(e.offset - base) as usize..];
                let len = ctx.frame(b).ok_or(FormatError::BadChecksum)?;
                ctx.parse(&b[..len])?
            }
            (None, Some(c)) => {
                let g = c.read().unwrap();
                let mut files = self.files.borrow_mut();
                let opened = match files.entry(e.segment_no) {
                    std::collections::hash_map::Entry::Occupied(f) => Ok(f.into_mut()),
                    std::collections::hash_map::Entry::Vacant(v) => fs::File::open(g.seg_path(e.segment_no)).map(|f| v.insert(f)).map_err(Error::Io),
                };
                let read = opened.and_then(|f| crate::store::read_raw_at(f, e.offset, ctx)).and_then(|b| {
                    let n = ctx.frame(&b).ok_or(FormatError::BadChecksum)?;
                    Ok(ctx.parse(&b[..n])?)
                });
                match read {
                    // compaction moved it after the index was copied: read it where it is now
                    Err(Error::Io(io)) if io.kind() == std::io::ErrorKind::NotFound => match g.entries.get(id)?.filter(|e| !e.deleted) {
                        Some(now) => g.read_record(now.segment_no, now.offset, ctx)?,
                        None => return Ok(None),
                    },
                    r => r?,
                }
            }
            (None, None) => return Err(FormatError::Invalid("no segment bytes for a recall").into()),
        };
        Ok(Some(rec))
    }
}

impl Store {
    fn nearest(&self, q: &[f32], n: usize) -> Vec<(u32, f32)> {
        self.inner.nearest(q, n)
    }

    pub(crate) fn check(&self, m: &NewMemory) -> Result<()> {
        self.inner.check(m)
    }

    pub(crate) fn encode(&self, v: &[f32]) -> Embedding {
        if self.inner.ctx.embed.encoding == ENC_I8 {
            Embedding::from_f32_i8(v)
        } else {
            Embedding::from_f32_f16(v)
        }
    }

    /// Writes one memory to its nearest cluster, plus a pointer if a second is within the margin.
    /// The memory is durable when the returned [`Pending`] resolves.
    /// A stored embedding in the caller's space again: decoded, and rotated back if the store
    /// rotates. What a caller gave on write, but for the store's quantization.
    pub fn caller_embedding(&self, e: &Embedding) -> Vec<f32> {
        let x = e.to_f32();
        self.inner.ctx.rotation.as_ref().map_or(x.clone(), |r| r.invert(&x))
    }

    /// An embedding as the store keeps it: rotated, if the store rotates.
    pub(crate) fn stored_space<'a>(&self, v: &'a [f32]) -> std::borrow::Cow<'a, [f32]> {
        self.inner.ctx.rotation.as_ref().map_or(std::borrow::Cow::Borrowed(v), |r| std::borrow::Cow::Owned(r.apply(v)))
    }

    pub fn write(&self, m: &NewMemory) -> Result<(Id, Pending)> {
        self.check(m)?;
        self.write_checked(m)
    }

    /// `write` once `m` is checked (a keyed fact is checked without the key it then carries).
    pub(crate) fn write_checked(&self, m: &NewMemory) -> Result<(Id, Pending)> {
        let e = self.stored_space(&m.embedding);
        if !self.is_owner() {
            return self.place(m, &e, (0, 0.0), None); // queued; the owner picks its cluster
        }
        if m.class == CLASS_PINNED {
            let placed = self.write_placed(m, &e)?;
            self.focus_pin(placed.0, i64::MAX); // in focus at once, as open puts it there
            return Ok(placed);
        }
        self.write_placed(m, &e)
    }

    fn write_placed(&self, m: &NewMemory, e: &[f32]) -> Result<(Id, Pending)> {
        let e = e.to_vec();
        self.ensure_cluster()?;
        let near = self.nearest(&e, 2);
        let second = match self.manifest().clusters.spill_weight {
            // a spill pointer always goes in; the margin test in `place` is for the old rule
            Some(w) => self.inner.spill_for(&e, near[0].0, w as f32).map(|c| (c, f32::INFINITY)),
            None => near.get(1).copied(),
        };
        self.place(m, &e, near[0], second)
    }

    /// Writes many memories and returns once all are durable. Into an empty store, a load of at
    /// least two clusters' worth is first split into clusters of about `target_records` by k-means.
    pub fn write_many(&self, ms: &[NewMemory]) -> Result<Vec<Id>> {
        let target = self.manifest().clusters.target_records as usize;
        // shortcut: two bulk loads racing into an empty store both run k-means and both create
        // clusters; nothing is lost, and sleep merges small clusters.
        let one_by_one = !self.is_owner() || !self.inner.clusters.read().unwrap().is_empty() || ms.len() < 2 * target;
        ms.iter().try_for_each(|m| self.check(m))?; // every one first, so a refused batch writes nothing
        let placed: Vec<(Id, Pending)> = if one_by_one {
            ms.iter().map(|m| self.write(m)).collect::<Result<_>>()?
        } else {
            let es: Vec<_> = ms.iter().map(|m| self.stored_space(&m.embedding)).collect(); // `write` rotates the one-by-one path
            let d = self.inner.ctx.embed.dims as usize;
            let data: Vec<f32> = es.iter().flat_map(|e| { let n = norm(e).max(1e-12); e.iter().map(move |x| x / n) }).collect();
            let cents = kmeans(&data, d, ms.len().div_ceil(target), 25);
            let nos = (0..cents.len() / d).map(|_| self.create_cluster()).collect::<Result<Vec<_>>>()?;
            let near = assign(&data, d, &cents);
            let spills = self.manifest().clusters.spill_weight.map(|w| spill_assign(&data, d, &cents, &near.iter().map(|n| n.0).collect::<Vec<_>>(), w as f32));
            ms.iter()
                .zip(&es)
                .zip(near)
                .enumerate()
                .map(|(i, ((m, e), (b, s1, c, s2)))| {
                    let second = match &spills {
                        Some(sp) => sp[i].map(|c| (nos[c], f32::INFINITY)),
                        None => Some((nos[c], s2)),
                    };
                    self.place(m, e, (nos[b], s1), second)
                })
                .collect::<Result<_>>()?
        };
        placed.into_iter().map(|(id, p)| p.wait().map(|_| id)).collect()
    }

    /// `e` is `m`'s embedding in the store's space.
    fn place(&self, m: &NewMemory, e: &[f32], home: (u32, f32), second: Option<(u32, f32)>) -> Result<(Id, Pending)> {
        self.inner.meter.add("memories_written", 1);
        let id = new_id();
        let embedding = self.encode(e);
        let now = now_micros();
        let manifest = self.manifest();
        let rec = Record::Version(VersionRecord {
            class: m.class,
            level: 0,
            source_kind: m.source_kind,
            trust: m.trust,
            older_in_archive: false,
            memory_id: id,
            version_id: new_id(),
            prev_version_id: [0; 16],
            created_at: now,
            first_seen: self.agent_time(),
            last_access: [0; 3],
            access_count: 0,
            strength: 0.0,
            expires_at: if m.class == CLASS_CACHE { now + m.ttl_seconds.unwrap_or(manifest.cache.default_ttl_seconds) as i64 * 1_000_000 } else { 0 },
            model_hash: manifest.model_hash(),
            cluster_no: home.0,
            importance: m.importance,
            session_no: m.session_no,
            embedding,
            body: Body {
                text: Some(m.text.clone()),
                provenance: Some(m.provenance.clone()),
                keep: (!m.keep.is_empty()).then(|| m.keep.clone()),
                cache_key: m.cache_key,
                links: (!m.links.is_empty()).then(|| m.links.clone()),
                sources: (!m.sources.is_empty()).then(|| m.sources.clone()),
                keywords: crate::store::keywords_with(&m.text, &m.entities.iter().map(|e| crate::store::entity_term(e)).chain(m.terms.iter().cloned()).collect::<Vec<_>>()),
                media: m.media.clone(),
                ..Default::default()
            },
        });
        // refused here, not later at `wait`: a caller that never waits would not learn it was dropped
        let bytes = rec.encode();
        if u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize > self.inner.ctx.max_record {
            return Err(Error::TooLarge);
        }
        let pending = self.append(home.0, rec);
        let margin = manifest.clusters.boundary_margin as f32;
        if let Some((c2, _)) = second.filter(|(c2, s2)| *c2 != home.0 && *s2 >= home.1 - margin) {
            let ptr = SmallRecord { source_kind: m.source_kind, trust: m.trust, memory_id: id, time: 0, body: SmallBody::Pointer { home_cluster: home.0, embedding: None } }; // recall scores it from its home until the cache holds its row
            self.append_unacknowledged(c2, Record::Small(ptr)); // a missing pointer is harmless
        }
        Ok((id, pending))
    }

    /// Recall: the `probe` nearest clusters, read in parallel; meaning and BM25 rankings fused.
    /// Queues one access record per returned memory.
    pub fn recall(&self, text: &str, q: &[f32], o: RecallOpts) -> Result<Vec<Hit>> {
        self.recall_with(text, q, o, &Filter::default(), None)
    }

    /// Recall's step 4a: the best candidates that 4-bit rows scored get their
    /// similarity again from their records' own embeddings, and their meaning scores with it.
    fn rescore(&self, loaded: &mut [Loaded], q: &[f32], qn: f32, k: usize, meaning_score: &dyn Fn(Option<IndexEntry>, f32) -> f64) -> Result<()> {
        let ctx = &self.inner.ctx;
        let mut top: Vec<(f32, usize, usize)> = loaded.iter().enumerate().filter(|(_, l)| l.approx).flat_map(|(li, l)| l.cands.iter().enumerate().map(move |(ci, c)| (c.1, li, ci))).collect();
        let n = ctx.rescore.max(k).min(top.len()); // the hits returned are ranked exactly too
        if n == 0 {
            return Ok(());
        }
        if n < top.len() {
            top.select_nth_unstable_by(n - 1, |a, b| b.0.total_cmp(&a.0));
        }
        for &(_, li, ci) in &top[..n] {
            loaded[li].will_read(&loaded[li].cands[ci].0);
        }
        // a bare pointer's home, when this recall loaded it too: read through its open files and entries
        let at: HashMap<u32, usize> = loaded.iter().enumerate().map(|(i, l)| (l.no, i)).collect();
        for &(_, li, ci) in &top[..n] {
            let (id, _, home) = loaded[li].cands[ci];
            let emb = match (loaded[li].embedding(&id, ctx)?, home) {
                (None, Some(h)) => match at.get(&h).map(|&hl| loaded[hl].embedding(&id, ctx)).transpose()?.flatten() {
                    Some(e) => Some(e),
                    None => self.home_version(h, &id)?.map(|v| v.embedding), // a bare pointer
                },
                (e, _) => e,
            };
            let Some((x, norm)) = emb.and_then(|e| crate::store::vector(&e, ctx)) else { continue };
            let sim = dot(q, &x) / (qn * norm);
            loaded[li].cands[ci].1 = sim;
            if home.is_none() {
                if let Some(s) = loaded[li].scores.get_mut(ci) {
                    *s = meaning_score(loaded[li].entries.get(&id).copied(), sim);
                }
            }
        }
        Ok(())
    }

    /// Recall with a filter, and optionally a reranker: `(reranker, n)` scores the top `n`
    /// (at least `k`) and the `k` it scores highest are returned.
    pub fn recall_with(&self, text: &str, q: &[f32], o: RecallOpts, filter: &Filter, rerank: Option<(Reranker, usize)>) -> Result<Vec<Hit>> {
        let started = std::time::Instant::now();
        let ctx = &self.inner.ctx;
        if q.len() != ctx.embed.dims as usize {
            return Err(Error::BadInput("cue embedding dims"));
        }
        if !finite(q) {
            return Err(Error::BadInput("cue embedding has a value or a length that is not finite"));
        }
        let rotated = self.stored_space(q);
        let q = &*rotated;
        self.inner.refresh()?;
        let probe = o.probe.unwrap_or(self.manifest().clusters.probe as usize);
        let w = o.meaning_weight.unwrap_or(self.manifest().recall.meaning_weight);
        let (now, agent, qn) = (now_micros(), self.agent_time(), norm(q).max(1e-12));
        // what a guest deleted is gone for it at once, before the owner applies the delete
        let gone: &std::collections::HashSet<Id> = &self.inner.guest.as_ref().map(|g| g.gone.lock().unwrap().iter().map(|(_, id)| *id).collect()).unwrap_or_default();
        let cue: BTreeSet<String> = tokens(text).into_iter().collect();
        let sorted: &[String] = &cue.iter().cloned().collect::<Vec<_>>();
        let mut nos: Vec<u32> = self.nearest(q, probe).iter().map(|(no, _)| *no).collect();
        // a rare cue term (a name, a number, a code) adds the clusters that hold it
        let limit = self.manifest().recall.exact_term_clusters as usize;
        {
            let loc = self.inner.locator.read().unwrap();
            // words.vv, opened once for the whole cue, then the words noted since
            let from_file = if loc.words_all { vec![Vec::new(); sorted.len()] } else { crate::locator::file_words(&self.inner.root, ctx.store_id, ctx.keys(), sorted) };
            for (t, mut cs) in sorted.iter().zip(from_file) {
                for c in loc.terms.get(t).into_iter().flatten() {
                    crate::store::insert_sorted(&mut cs, *c);
                }
                if !cs.is_empty() && cs.len() <= limit {
                    nos.extend(cs.iter().filter(|c| !nos.contains(c)).copied().collect::<Vec<_>>());
                }
            }
            // a kind other than text: also its own nearest clusters, as a text cue's nearest
            // clusters hold texts
            let kinds: Vec<String> = filter.kinds.iter().flatten().filter(|k| *k != "text").map(|k| crate::store::kind_term(k)).collect::<BTreeSet<_>>().into_iter().collect(); // sorted, as words.vv is read
            if !kinds.is_empty() {
                let from_file = if loc.words_all { vec![Vec::new(); kinds.len()] } else { crate::locator::file_words(&self.inner.root, ctx.store_id, ctx.keys(), &kinds) };
                let ranked = self.nearest(q, usize::MAX);
                for (t, mut cs) in kinds.iter().zip(from_file) {
                    for c in loc.terms.get(t).into_iter().flatten() {
                        crate::store::insert_sorted(&mut cs, *c);
                    }
                    let own: Vec<u32> = ranked.iter().map(|(no, _)| *no).filter(|no| cs.binary_search(no).is_ok()).take(probe).collect();
                    nos.extend(own.into_iter().filter(|c| !nos.contains(c)).collect::<Vec<_>>());
                }
            }
        }
        let picked: Vec<_> = nos.iter().filter_map(|no| self.inner.cluster(*no)).collect();

        // score = similarity + strength_weight × σ(Bₑ + strength_offset)
        let (decay, boost) = (self.manifest().strength.decay, self.manifest().strength.importance_boost);
        let (sw, so) = (self.manifest().recall.strength_weight, self.manifest().recall.strength_offset);
        let meaning_score = |e: Option<IndexEntry>, sim: f32| {
            let b = e.filter(|_| sw != 0.0).map(|e| strength(agent, e.first_seen, e.last_access, e.access_count, decay) + boost * e.importance as f64);
            sim as f64 + b.map_or(0.0, |b| sw / (1.0 + (-(b + so)).exp()))
        };
        // each worker scores its own home candidates, so strength runs on every core
        let scored = |mut l: Loaded| {
            l.scores = l.cands.iter().map(|&(id, sim, home)| if home.is_none() { meaning_score(l.entries.get(&id).copied(), sim) } else { f64::NAN }).collect();
            l
        };
        let (cue, inner) = (&cue, &self.inner);
        let load = |c: &crate::store::Shared| -> Result<Loaded> {
            let mut attempt = 0;
            let mut l = loop {
                let (mut l, paths, few, cache) = {
                    let g = c.read().unwrap();
                    // one open of the cluster's cache.vv for every section
                    let cache = g.open_cache(ctx);
                    let mut entries = g.entries.all_from(cache.as_ref().map(|c| &c.file))?;
                    let (lists, pre) = g.cue_terms(sorted, &entries, cache.as_ref(), ctx)?;
                    entries.retain(|i, e| !e.deleted && !(e.expires_at != 0 && e.expires_at <= now) && !gone.contains(i)); // in place: no second map
                    let terms: HashMap<String, Vec<Id>> = sorted.iter().cloned().zip(lists).filter(|(_, l)| !l.is_empty()).collect();
                    let paths: Vec<_> = g.segments().iter().map(|&n| (n, g.seg_path(n))).collect();
                    // BM25 skips terms in over half the documents, so they need no texts
                    // shortcut: judged per cluster, BM25 judges over all clusters read; a term
                    // common here but rare elsewhere costs one read per record, still correct
                    // texts the terms file's counts don't stand in for
                    let reads = terms.values().filter(|l| l.len() * 2 <= g.live as usize).map(|l| l.iter().filter(|id| !pre.contains_key(*id)).count()).sum::<usize>();
                    (Loaded { no: g.no, live: g.live, entries, terms, segs: HashMap::new(), cands: Vec::new(), scores: Vec::new(), approx: false, cluster: None, files: Default::default(), pre }, paths, reads <= TEXT_READS, cache)
                };
                // the vectors file, read through the OS page cache; its segment tails hold the texts
                // the terms file has no counts for yet, so only the texts outside them count
                if few || cache.is_some() {
                    if l.read_vectors(c, cache.as_ref(), q, qn, ctx)? && (few || l.uncovered_reads() <= TEXT_READS) {
                        l.cluster = Some(c.clone());
                        l.prefetch(sorted, ctx)?;
                        return Ok(scored(l));
                    }
                    (l.cands, l.segs) = (Vec::new(), HashMap::new());
                }
                let read: std::io::Result<()> = paths.into_iter().try_for_each(|(n, p)| {
                    l.segs.insert(n, (0, fs::read(p)?));
                    Ok(())
                });
                match read {
                    Ok(()) => break l,
                    // a split or merge retired the whole cluster: its memories are elsewhere now
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound && inner.cluster(l.no).is_none_or(|now| !Arc::ptr_eq(&now, c)) => {
                        return Ok(Loaded { segs: HashMap::new(), entries: IdTable::new(), cands: Vec::new(), ..l });
                    }
                    // compaction retired a segment after the copy: copy the index again
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound && attempt < 3 => attempt += 1,
                    Err(e) => return Err(e.into()),
                }
            };
            l.candidates(q, qn, ctx)?;
            Ok(scored(l))
        };
        // the cores, shared among the recalls running now (each taking a run of clusters, so the
        // order stays the same); with one worker the caller's thread loads them, spawning nothing
        let running = Running::start();
        let workers = (thread::available_parallelism().map_or(4, |n| n.get()) / running.0).clamp(1, picked.len().max(1));
        let loaded: Vec<Loaded> = if workers == 1 {
            picked.iter().map(load).collect::<Result<_>>()?
        } else {
            thread::scope(|s| {
                let jobs: Vec<_> = picked.chunks(picked.len().div_ceil(workers).max(1)).map(|cs| s.spawn(|| cs.iter().map(load).collect::<Result<Vec<_>>>())).collect();
                jobs.into_iter().map(|j| j.join().unwrap()).collect::<Result<Vec<_>>>()
            })?
            .into_iter()
            .flatten()
            .collect()
        };
        drop(running);
        // first, so a guest's own queued version wins over the older one the owner holds
        let mut loaded: Vec<Loaded> = self.mine(q, qn, cue)?.into_iter().chain(loaded).collect();
        // bare pointers not yet in a vectors file: scored from their homes, unless the home was read
        // here too, where the memory is scored anyway and counts once
        for l in &mut loaded {
            for c in l.cands.iter_mut().filter(|c| c.1.is_nan()) {
                let emb = c.2.filter(|h| !nos.contains(h)).map(|h| self.home_version(h, &c.0)).transpose()?.flatten().map(|v| v.embedding);
                c.1 = emb.and_then(|e| crate::store::vector(&e, ctx)).map_or(f32::NEG_INFINITY, |(x, n)| dot(q, &x) / (qn * n));
            }
        }
        if loaded.iter().any(|l| l.approx) {
            self.rescore(&mut loaded, q, qn, rerank.map_or(o.k, |(_, n)| n.max(o.k)), &meaning_score)?;
        }

        // Meaning ranking; a memory read both at home and through a pointer counts once, from home.
        let mut best: IdMap<(f32, usize, Option<u32>, usize)> = IdMap::with_capacity_and_hasher(loaded.iter().map(|l| l.cands.len()).sum(), Default::default());
        for (li, l) in loaded.iter().enumerate() {
            for (ci, &(id, sim, home)) in l.cands.iter().enumerate() {
                let e = best.entry(id).or_insert((sim, li, home, ci));
                if e.2.is_some() && home.is_none() {
                    *e = (sim, li, home, ci);
                }
            }
        }
        let mut meaning: Vec<(Id, f64)> = best.iter().filter(|(_, v)| v.2.is_none()).map(|(id, &(sim, li, _, ci))| (*id, loaded[li].scores.get(ci).copied().unwrap_or_else(|| meaning_score(loaded[li].entries.get(id).copied(), sim)))).collect();
        // A memory read only through a pointer needs its home's entry for strength. Look it up only
        // if it could still reach the top k; below that, similarity alone sets its rank.
        // shortcut: those lower ranks feed the fusion slightly low; keep strength in pointer
        // records' clusters once pointers prove their worth.
        let mut homes: Vec<f64> = meaning.iter().map(|m| m.1).collect();
        let bar = match o.k {
            k if k == 0 || k > homes.len() || sw == 0.0 => f64::MIN,
            k => *homes.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a)).1,
        };
        for (id, &(sim, _, home, _)) in best.iter().filter(|(_, v)| v.2.is_some()) {
            let e = (sw != 0.0 && sim as f64 + sw >= bar).then(|| home.and_then(|h| self.inner.cluster(h)).and_then(|c| c.read().unwrap().entries.get(id).ok().flatten())).flatten();
            meaning.push((*id, if e.is_some() { meaning_score(e, sim) } else { sim as f64 }));
        }
        // ties are broken by id, so an unstable sort gives the same order as a stable one
        meaning.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        // BM25 over the keyword index of the clusters read.
        let n_docs: f64 = loaded.iter().map(|l| l.live as f64).sum();
        let df = |t: &String| loaded.iter().map(|l| l.terms.get(t).map_or(0, |s| s.len())).sum::<usize>() as f64;
        // shortcut: terms in over half the documents are skipped to bound the bodies read, and avgdl
        // is taken over the matching documents only; keep corpus-wide lengths once BM25 matters more.
        // (position in `sorted`, document frequency)
        let qterms: Vec<(usize, f64)> = sorted.iter().map(df).enumerate().filter(|(_, d)| *d > 0.0 && *d <= n_docs / 2.0).collect();
        let mut docs: Vec<(Id, (usize, Vec<u32>))> = Vec::new();
        for l in &loaded {
            let ids: BTreeSet<&Id> = qterms.iter().filter_map(|(i, _)| l.terms.get(&sorted[*i])).flatten().collect();
            for id in ids {
                if let Some(c) = l.pre.get(id) {
                    docs.push((*id, c.clone()));
                } else if let Some(v) = l.version(id, ctx)? {
                    docs.push((*id, term_counts(&v.body, sorted)));
                }
            }
        }
        let avgdl = (docs.iter().map(|(_, (n, _))| n).sum::<usize>() as f64 / docs.len().max(1) as f64).max(1.0);
        let mut keyword: Vec<(Id, f64)> = docs
            .iter()
            .map(|(id, (n, tfs))| {
                let dl = *n as f64;
                let s = qterms
                    .iter()
                    .map(|(i, d)| {
                        let tf = tfs[*i] as f64;
                        let idf = ((n_docs - d + 0.5) / (d + 0.5) + 1.0).ln();
                        idf * tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / avgdl))
                    })
                    .sum();
                (*id, s)
            })
            .collect();
        keyword.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

        let mut fused: IdMap<f64> = IdMap::default();
        for (r, (id, _)) in meaning.iter().enumerate() {
            *fused.entry(*id).or_default() += w / (RRF_K + r as f64 + 1.0);
        }
        for (r, (id, _)) in keyword.iter().enumerate() {
            *fused.entry(*id).or_default() += (1.0 - w) / (RRF_K + r as f64 + 1.0);
        }
        let mut order: Vec<(Id, f64, f32)> = fused.into_iter().map(|(id, s)| (id, s, best[&id].0)).collect();
        let by = |a: &(Id, f64, f32), b: &(Id, f64, f32)| b.1.total_cmp(&a.1).then(b.2.total_cmp(&a.2)).then(a.0.cmp(&b.0));

        let want = rerank.map_or(o.k, |(_, n)| n.max(o.k));
        let at: HashMap<u32, usize> = loaded.iter().enumerate().map(|(i, l)| (l.no, i)).collect();
        let (mut hits, mut seen, mut homes) = (Vec::new(), BTreeSet::new(), Vec::new());
        // only the front of the order is read: it is sorted a run at a time, as far as the hits
        // need, not whole (the same order, without sorting thousands of candidates for ten)
        let (mut next, mut sorted_to) = (0, 0);
        while next < order.len() {
            if next == sorted_to {
                let rest = &mut order[next..];
                let n = (2 * want).max(32).min(rest.len());
                if n < rest.len() {
                    rest.select_nth_unstable_by(n - 1, by);
                }
                rest[..n].sort_unstable_by(by);
                sorted_to = next + n;
            }
            let (id, score, similarity) = order[next];
            let best_id = id;
            next += 1;
            if hits.len() == want {
                break;
            }
            let (_, li, home, _) = best[&id];
            let found = match home {
                None => loaded[li].version(&id, ctx)?.map(|v| (v, loaded[li].no)),
                Some(h) => match at.get(&h).map(|&hl| loaded[hl].version(&id, ctx)).transpose()?.flatten() {
                    Some(v) => Some((v, h)),
                    None => self.home_version(h, &id)?.map(|v| (v, h)),
                },
            };
            let Some((mut v, mut home_no)) = found else { continue };
            let home_emb = home.map(|_| v.embedding.clone()); // a pointer's memory, as its home holds it
            let mut id = id;
            // a merged-away memory stands in for the memory it was merged into
            let merged_into = v.body.links.as_ref().and_then(|l| l.first()).copied().filter(|_| v.level == 3 && v.body.text.as_deref() == Some(""));
            if let Some(m) = merged_into {
                let near = self.home_version(home_no, &m)?.map(|mv| (mv, home_no));
                match near.or(self.current(m)?.map(|(h, _, mv)| (mv, h))) {
                    Some((mv, h)) => (id, v, home_no) = (m, mv, h),
                    None => continue,
                }
            }
            if !filter.allows(&v) || !seen.insert(id) {
                continue;
            }
            homes.push(home_no);
            // from a 4-bit row the similarity is approximate: the record the row came from gives it exactly
            let similarity = match loaded[li].approx.then(|| loaded[li].embedding(&best_id, ctx)).transpose()?.flatten().or(home_emb.filter(|_| loaded[li].approx)).and_then(|e| crate::store::vector(&e, ctx)) {
                Some((x, n)) => dot(q, &x) / (qn * n),
                None => similarity,
            };
            hits.push(Hit { memory_id: id, text: v.body.text.unwrap_or_default(), trust: v.trust, similarity, score, level: v.level, version_id: v.version_id, source_kind: v.source_kind, stale: anchors_changed(v.body.provenance.as_deref()), provenance: v.body.provenance, created_at: v.created_at, media: v.body.media });
        }
        if let Some((f, _)) = rerank {
            let scores = f(text, &hits);
            if scores.len() != hits.len() {
                return Err(Error::BadInput("the reranker gave a score count that differs from the hits"));
            }
            let mut order: Vec<usize> = (0..hits.len()).collect();
            order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
            order.truncate(o.k);
            let (h, n) = (std::mem::take(&mut hits), std::mem::take(&mut homes));
            hits = order.iter().map(|&i| h[i].clone()).collect();
            homes = order.iter().map(|&i| n[i]).collect();
        }
        // only what is returned counts as used, not what a reranker looked at
        if self.manifest().strength.recall_counts {
            for (h, home) in hits.iter().zip(&homes) {
                self.record_use(*home, h.memory_id, agent);
            }
        }
        self.focus_add(&hits.iter().map(|h| h.memory_id).zip(homes).collect::<Vec<_>>(), agent);
        let m = &self.inner.meter;
        m.add("recalls", 1);
        m.add("hits_returned", hits.len() as u64);
        m.add("faded_hits_returned", hits.iter().filter(|h| h.level > 0).count() as u64);
        m.add("tokens_returned", hits.iter().map(|h| m.tokens(&h.text)).sum());
        m.observe("recall", started.elapsed().as_micros() as u64);
        Ok(hits)
    }

    /// A guest's own queued versions that the owner has not drained yet, as one cluster, with the
    /// latest version of each; and the memories it deleted. `None` for the owner.
    pub(crate) fn queued(&self) -> Result<Option<(crate::store::Cluster, HashMap<Id, VersionRecord>, std::collections::HashSet<Id>)>> {
        let Some(g) = &self.inner.guest else { return Ok(None) };
        let gone: std::collections::HashSet<Id> = g.gone.lock().unwrap().iter().map(|(_, id)| *id).collect();
        let latest: HashMap<Id, VersionRecord> = g.mine.lock().unwrap().iter().filter(|(_, v)| !gone.contains(&v.memory_id)).map(|(_, v)| (v.memory_id, v.clone())).collect();
        let ctx = &self.inner.ctx;
        let mut c = crate::store::Cluster::empty(0, self.inner.root.clone(), ctx.embed.dims);
        let mut at = 0u64;
        for v in latest.values() {
            let rec = Record::Version(v.clone());
            c.apply(0, at, &rec, ctx)?;
            at += rec.encode().len() as u64;
        }
        Ok(Some((c, latest, gone)))
    }

    /// A guest's own queued versions that the owner has not drained yet, as one more cluster read.
    fn mine(&self, q: &[f32], qn: f32, cue: &BTreeSet<String>) -> Result<Option<Loaded>> {
        let Some(g) = &self.inner.guest else { return Ok(None) };
        let gone: std::collections::HashSet<Id> = g.gone.lock().unwrap().iter().map(|(_, id)| *id).collect();
        let latest: HashMap<Id, VersionRecord> = g.mine.lock().unwrap().iter().filter(|(_, v)| !gone.contains(&v.memory_id)).map(|(_, v)| (v.memory_id, v.clone())).collect();
        if latest.is_empty() {
            return Ok(None);
        }
        let ctx = &self.inner.ctx;
        let (mut c, mut seg) = (crate::store::Cluster::empty(0, self.inner.root.clone(), ctx.embed.dims), Vec::new());
        for v in latest.into_values() {
            let rec = Record::Version(v);
            c.apply(0, seg.len() as u64, &rec, ctx)?;
            seg.extend(ctx.encode(&rec)); // as stored: sealed in an encrypted store, as reads expect
        }
        let terms = cue.iter().filter_map(|t| c.index.terms.get(t).map(|ids| (t.clone(), ids.clone()))).collect();
        let entries = c.entries.all()?.iter().map(|(i, e)| (*i, *e)).collect();
        let mut l = Loaded { no: 0, live: c.live, entries, terms, segs: HashMap::from([(0, (0, seg))]), cands: Vec::new(), scores: Vec::new(), approx: false, cluster: None, files: Default::default(), pre: IdMap::default() };
        l.candidates(q, qn, ctx)?;
        Ok(Some(l))
    }

    /// The current version of a memory in its home cluster, if it is still there.
    fn home_version(&self, home: u32, id: &Id) -> Result<Option<VersionRecord>> {
        let Some(c) = self.inner.cluster(home) else { return Ok(None) };
        let g = c.read().unwrap();
        let Some(e) = g.entries.get(id)?.filter(|e| !e.deleted && !e.pointer) else { return Ok(None) }; // moved or deleted; sleep repairs the pointer
        Ok(match g.read_record(e.segment_no, e.offset, &self.inner.ctx)? {
            Record::Version(v) => Some(v),
            _ => None,
        })
    }
}

/// Highest trust per source_kind: user, agent, tool, web, derived from memories, system.
pub(crate) const TRUST_CAP: [u8; 6] = [3, 2, 1, 0, 3, 3];

impl crate::store::Inner {
    /// Clusters by cosine between `q` and their centroid, best first. Empty clusters rank last.
    // shortcut: scans every centroid per call, fine for thousands of clusters; keep a normalized
    // matrix in RAM once stores reach ~10k clusters.
    /// The spill cluster for a memory at `x` whose home is `home`.
    pub(crate) fn spill_for(&self, x: &[f32], home: u32, weight: f32) -> Option<u32> {
        let cents: Vec<(u32, Vec<f32>)> = self.clusters.read().unwrap().values().map(|c| c.read().unwrap()).filter(|g| g.live > 0 || g.no == home).map(|g| (g.no, g.centroid.clone())).collect();
        let h = cents.iter().find(|(no, _)| *no == home)?.1.clone();
        let mut near: Vec<(&(u32, Vec<f32>), f32)> = cents.iter().filter(|(no, _)| *no != home).map(|c| (c, cosine(x, &c.1))).collect();
        near.sort_by(|a, b| b.1.total_cmp(&a.1));
        spill_pick(x, &h, near.iter().take(SPILL_CANDIDATES).map(|(c, _)| (c.0, &c.1[..])), weight)
    }

    pub(crate) fn nearest(&self, q: &[f32], n: usize) -> Vec<(u32, f32)> {
        let mut r: Vec<(u32, f32)> = self.clusters.read().unwrap().values().map(|c| { let c = c.read().unwrap(); (c.no, cosine(q, &c.centroid)) }).collect();
        r.sort_by(|a, b| b.1.total_cmp(&a.1));
        r.truncate(n);
        r
    }

    /// Input limits, then the trust rules: content can never claim
    /// more trust than its source may.
    pub(crate) fn check(&self, m: &NewMemory) -> Result<()> {
        let ok = m.embedding.len() == self.ctx.embed.dims as usize && m.class <= 3 && m.source_kind <= 5 && m.trust <= 3 && m.importance <= 2;
        if !ok {
            return Err(Error::BadInput("embedding dims, class, source_kind, trust or importance out of range"));
        }
        if !finite(&m.embedding) {
            return Err(Error::BadInput("embedding has a value or a length that is not finite"));
        }
        // an upper bound on the record's size, so a batch is refused before any of it is written
        let body = m.text.len() + m.provenance.len() + m.keep.iter().map(|k| k.len() + 8).sum::<usize>() + 256;
        if 160 + body + 2 * m.embedding.len() + 8 > self.ctx.max_record {
            return Err(Error::TooLarge);
        }
        if let Some(x) = &m.media {
            let ok = serde_json::from_str::<serde_json::Value>(x).ok().is_some_and(|v| {
                let t = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
                t.split_once('/').is_some_and(|(a, b)| !a.trim().is_empty() && !b.trim().is_empty()) && v.get("uri").and_then(|u| u.as_str()).is_some_and(|u| !u.is_empty())
            });
            if !ok {
                return Err(Error::BadInput("media is JSON with a type such as image/png and a uri"));
            }
        }
        if m.cache_key.is_some() && m.class != CLASS_CACHE && m.class != CLASS_PINNED {
            return Err(Error::BadInput("only cache memories and named state have a cache key"));
        }
        if m.trust > TRUST_CAP[m.source_kind as usize] {
            return Err(Error::Trust("trust above what this source may claim"));
        }
        if m.class == CLASS_PINNED && m.trust < 2 {
            return Err(Error::Trust("pinned memories need trust 2 or higher"));
        }
        if m.importance > 0 && m.trust < 2 {
            return Err(Error::Trust("importance needs trust 2 or higher"));
        }
        if !serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&m.provenance).is_ok_and(|p| !p.is_empty()) {
            return Err(Error::Trust("provenance must be a JSON object with at least one key"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod dot_tests {
    use super::*;

    /// `dot_i8` gives `dot` of the decoded embedding to the bit, at every length's tail.
    #[test]
    fn the_fused_int8_dot_is_the_decoded_dot_to_the_bit() {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut r = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        for dims in [1usize, 7, 8, 9, 16, 383, 384, 385] {
            for _ in 0..50 {
                let x: Vec<f32> = (0..dims).map(|_| r()).collect();
                let q: Vec<f32> = (0..dims).map(|_| r()).collect();
                let mut b = Vec::new();
                Embedding::from_f32_i8(&x).encode(&mut b);
                let mut d = vec![0f32; dims];
                Embedding::decode_f32(&b, EmbedSpec { dims: dims as u16, encoding: ENC_I8 }, &mut d).unwrap();
                assert_eq!(dot_i8(&q, &b).to_bits(), dot(&q, &d).to_bits(), "dims {dims}");
                // 4-bit: the plain decode, up to float rounding
                let four = crate::format::int4(&d);
                let sc = f32::from_le_bytes(four[..4].try_into().unwrap());
                let plain: f32 = (0..dims).map(|k| { let byte = four[4 + k / 2]; let n = if k % 2 == 0 { ((byte << 4) as i8 >> 4) as f32 } else { ((byte as i8) >> 4) as f32 }; q[k] * n * sc }).sum();
                assert!((dot_i4(&q, &four) - plain).abs() <= 1e-4 * (1.0 + plain.abs()), "dims {dims}: {} against {plain}", dot_i4(&q, &four));
            }
        }
    }
}

/// Every value finite, and the L2 norm too: one NaN makes every similarity NaN.
pub(crate) fn finite(e: &[f32]) -> bool {
    e.iter().all(|x| x.is_finite()) && norm(e).is_finite()
}
