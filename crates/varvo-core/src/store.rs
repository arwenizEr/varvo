//! A store on disk: cluster folders, segments, cache files, open-time recovery, shard writer threads with group commit, and the agent clock.

use crate::format::*;
use crate::journal::{self, Journal};
use crate::manifest::Manifest;
use crate::os_io::{atomic_replace, durable_sync, durable_sync_all, read_once, sync_dir, try_lock};
use crate::Error;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use std::os::unix::fs::{DirBuilderExt, FileExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

type Result<T, E = Error> = std::result::Result<T, E>;

/// A terms-file entry still holds its terms: the memory lives in this cluster and its index entry
/// (from `entries`, the cluster's) points at that version.
fn current(entries: &IdTable<IndexEntry>, t: &TermsEntry) -> bool {
    entries.get(&t.memory_id).is_some_and(|e| !e.deleted && !e.pointer && (e.segment_no, e.offset) == (t.segment_no, t.offset))
}

/// Finds a word's list in a hashed file (`terms.vv`, `words.vv`):
/// `read(at, len)` reads bytes, `block_at(i)` is where slot block i starts, and there are `slots`
/// slots, and the data ends at `end`. Returns the list's raw bytes, whose word was checked here;
/// its decoder checks the rest.
pub(crate) fn hashed_list(read: &dyn Fn(u64, usize) -> Result<Vec<u8>, Error>, block_at: &dyn Fn(u64) -> u64, slots: u64, end: u64, l: Lists, word: &str) -> Result<Option<Vec<u8>>, Error> {
    let hash = term_hash(word.as_bytes());
    let (want, per) = (l.slot_hash(hash), l.slots_per_block() as u64);
    type Block = Option<(u64, Vec<u8>)>; // the slot block last read, checked
    let (mut i, mut block): (u64, Block) = (hash % slots, None);
    for _ in 0..slots {
        let no = i / per;
        if block.as_ref().is_none_or(|b| b.0 != no) {
            let b = read(block_at(no), TERMS_BLOCK_LEN)?;
            check_terms_block(&b, l)?;
            block = Some((no, b));
        }
        let (sh, off, len) = block_slot(&block.as_ref().unwrap().1, (i % per) as usize, l);
        if off == 0 {
            return Ok(None);
        }
        if sh == want {
            let b = match l {
                // a compact list gives its length first: one read holds most lists whole
                Lists::Compact => {
                    let mut b = read(off as u64, end.saturating_sub(off as u64).min(128) as usize)?;
                    let mut p = 0;
                    let len = crate::format::varint_at(&b, &mut p)? as usize + p;
                    if len > b.len() {
                        b = read(off as u64, len)?;
                    }
                    b.truncate(len);
                    b
                }
                _ => read(off as u64, len as usize)?,
            };
            // every list starts with its word
            if list_start(&b, l).is_ok_and(|s| s.1 == word.as_bytes()) {
                return Ok(Some(b));
            }
        }
        i = (i + 1) % slots;
    }
    Ok(None)
}

/// Copies each damaged stretch of a segment to `<store>/damaged/` before anything changes the
/// segment, once: what can't be read is kept, never dropped silently.
fn quarantine(cluster_dir: &Path, no: u32, seg: u32, bytes: &[u8], damaged: &[(u64, u64)]) -> std::io::Result<()> {
    let Some(dir) = cluster_dir.parent().and_then(Path::parent).map(|root| root.join("damaged")) else { return Ok(()) };
    fs::create_dir_all(&dir)?;
    for &(at, len) in damaged {
        let p = dir.join(format!("c{no:08x}-s{seg:08x}-{at}.bin"));
        if !p.exists() {
            fs::write(&p, &bytes[at as usize..(at + len) as usize])?;
        }
    }
    sync_dir(&dir)
}

/// Pointer repair's records, and each cluster's changed-since marks as it checked them.
pub(crate) struct PointerPlan {
    /// Per pointer cluster, what to write there: small, so a plan covering the whole store after
    /// a reopen holds no records or vectors; each is built when its cluster's turn comes.
    changes: Vec<(u32, Planned)>,
    /// Per cluster: all checked, the memories checked, and the point before which every one now is.
    seen: Vec<(u32, bool, BTreeSet<Id>, (u32, u64))>,
}

enum Planned {
    /// A pointer to memory `id`, whose version is at (`seg`, `off`) in `home`.
    Add { id: Id, home: u32, seg: u32, off: u64 },
    Retire { id: Id },
}

/// An open `cache.vv` and its header: one open per cluster for every section a reader needs.
pub(crate) struct ClusterCache {
    pub(crate) file: crate::cachefile::CacheFile,
    pub(crate) h: CacheHeader,
}

impl ClusterCache {
    /// One section's bytes.
    pub(crate) fn section(&self, (at, len): (u64, u64)) -> std::io::Result<Vec<u8>> {
        let mut b = vec![0u8; len as usize];
        self.file.read_exact_at(&mut b, at)?;
        Ok(b)
    }
}

/// BM25's counts for a memory: its token count and each cue term's occurrences.
pub(crate) type Counts = IdMap<(usize, Vec<u32>)>;

/// Adds `x` to a sorted vector once.
pub(crate) fn insert_sorted<T: Ord>(v: &mut Vec<T>, x: T) {
    if let Err(i) = v.binary_search(&x) {
        v.insert(i, x);
    }
}

pub(crate) fn hex16(id: &Id) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn now_micros() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as i64)
}

/// Keyword tokens of a version, repeats kept: its `keywords` field, or words split from its text.
pub fn tokens_of(body: &Body) -> Vec<String> {
    match &body.keywords {
        Some(k) => k.iter().filter(|t| !t.is_empty()).cloned().collect(),
        None => tokens(body.text.as_deref().unwrap_or("")),
    }
}

/// The keyword term of an entity: `entity:` and the name, lowercase.
pub fn entity_term(name: &str) -> String {
    format!("entity:{}", name.trim().to_lowercase())
}

/// A body's entity terms.
pub(crate) fn entity_terms(body: &Body) -> Vec<String> {
    body.keywords.iter().flatten().filter(|k| k.starts_with("entity:")).cloned().collect()
}

/// The exact terms a version carries beside its text's words, entities left out: `scope:`, a keyed
/// fact's `subject:` and `key:`, a caller's tags. A text token never holds `:`, so these are all
/// the keywords that do.
pub(crate) fn special_terms(body: &Body) -> Vec<String> {
    body.keywords.iter().flatten().filter(|k| k.contains(':') && !k.starts_with("entity:")).cloned().collect()
}

/// The keywords of a version with these entity terms: its text's tokens and the terms, or none
/// (the index then takes the text's tokens) when there are no entities.
pub(crate) fn keywords_with(text: &str, entity_terms: &[String]) -> Option<Vec<String>> {
    (!entity_terms.is_empty()).then(|| tokens(text).into_iter().chain(entity_terms.iter().cloned()).collect())
}

/// Lowercase, split on anything not a letter or digit, drop terms under 2 characters; a script
/// written without spaces gives its overlapping character pairs.
pub fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    each_token(&lower(text), |t| out.push(t.to_owned()));
    out
}

/// Lowercase, with İ as i (Unicode's simple mapping): the full one adds a combining dot, which is
/// not a letter, so "İstanbul" split into "i" and "stanbul".
fn lower(text: &str) -> String {
    text.to_lowercase().replace("i\u{307}", "i")
}

/// A character of a script written without spaces between words.
pub fn unspaced(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x31F0..=0x31FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F | 0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF)
}

fn each_token<'a>(low: &'a str, mut f: impl FnMut(&'a str)) {
    for run in low.split(|c: char| !c.is_alphanumeric()) {
        let at: Vec<(usize, char)> = run.char_indices().collect();
        let end = |k: usize| at.get(k).map_or(run.len(), |x| x.0);
        let mut i = 0;
        while i < at.len() {
            let u = unspaced(at[i].1);
            let j = (i..at.len()).find(|&k| unspaced(at[k].1) != u).unwrap_or(at.len());
            match (u, j - i) {
                (false, n) if n >= 2 => f(&run[at[i].0..end(j)]),
                (true, 1) => f(&run[at[i].0..end(j)]),
                (true, _) => (i..j - 1).for_each(|k| f(&run[at[k].0..end(k + 2)])),
                _ => {}
            }
            i = j;
        }
    }
}

/// A centroid in the encoding `centroids.vv` stores it in.
fn stored_centroid(cen: &[f32], ctx: &Ctx) -> Embedding {
    if ctx.embed.encoding == ENC_I8 { Embedding::from_f32_i8(cen) } else { Embedding::from_f32_f16(cen) }
}

/// A version's token count and how often each of `cue` (sorted) occurs in it: what BM25 needs
/// from `tokens_of`, without building the token list.
pub(crate) fn term_counts(body: &Body, cue: &[String]) -> (usize, Vec<u32>) {
    let (mut n, mut tf) = (0, vec![0u32; cue.len()]);
    let mut add = |t: &str| {
        n += 1;
        if let Ok(i) = cue.binary_search_by(|c| c.as_str().cmp(t)) {
            tf[i] += 1;
        }
    };
    match &body.keywords {
        Some(k) => k.iter().filter(|t| !t.is_empty()).for_each(|t| add(t)),
        None => each_token(&lower(body.text.as_deref().unwrap_or("")), add),
    }
    (n, tf)
}

/// Keyword-index terms of a version.
/// A version's index terms: its keywords, and its session's term, which comes
/// from the header and is never stored.
pub fn terms_of(v: &VersionRecord) -> BTreeSet<String> {
    let mut t: BTreeSet<String> = tokens_of(&v.body).into_iter().collect();
    if v.session_no != 0 {
        t.insert(session_term(v.session_no));
    }
    if let Some(x) = v.body.text.as_deref().filter(|x| !x.trim().is_empty()) {
        t.insert(text_term(x));
    }
    if let Some(k) = kind_of(&v.body) {
        t.insert(kind_term(&k));
    }
    t
}

/// A memory's kind: the part of its media type before `/`, lowercased; `None` for
/// a memory with no media field, which is of kind `text`.
pub fn kind_of(body: &Body) -> Option<String> {
    let m: serde_json::Value = serde_json::from_str(body.media.as_deref()?).ok()?;
    let k = m.get("type")?.as_str()?.split('/').next()?.trim().to_lowercase();
    (!k.is_empty()).then_some(k)
}

/// A kind's term: `kind:` and the kind. Derived from the media field, never stored; no cue
/// produces it.
pub fn kind_term(kind: &str) -> String {
    format!("kind:{kind}")
}

/// A text, lowercased with its whitespace collapsed: what makes two texts the same.
pub fn normalized_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// A text's exact-match term: `text:` and the first 16 bytes of SHA-256 of
/// its normalized form, in hex. Derived, never stored; no cue produces it.
pub fn text_term(text: &str) -> String {
    use sha2::{Digest, Sha256};
    let h = Sha256::digest(normalized_text(text).as_bytes());
    format!("text:{}", h[..16].iter().map(|b| format!("{b:02x}")).collect::<String>())
}

/// A session's term: `session:` and its number. No cue produces it: the tokenizer splits on `:`.
pub fn session_term(n: u64) -> String {
    format!("session:{n}")
}

pub(crate) fn parse_name(name: &str, prefix: &str, suffix: &str) -> Option<u32> {
    let hex = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    (hex.len() == 8).then(|| u32::from_str_radix(hex, 16).ok()).flatten()
}

/// Store-wide values every cluster needs.
pub(crate) struct Ctx {
    pub(crate) store_id: Id,
    pub(crate) embed: EmbedSpec,
    pub(crate) max_record: usize,
    pub(crate) seal_bytes: u64,
    pub(crate) tmp: PathBuf,
    /// Applied to every embedding entering the store.
    pub(crate) rotation: Option<Rotation>,
    /// An encrypted store's keys; none for a plain store.
    pub(crate) keys: Option<Arc<crate::crypto::Keys>>,
    /// Where offloaded archive files are fetched from, once the program sets one.
    pub(crate) cold: RwLock<Option<Arc<dyn crate::cold::ColdArchive>>>,
    /// The vectors files' bits per dimension, and how many candidates a 4-bit recall rescores.
    pub(crate) vector_bits: u8,
    pub(crate) rescore: usize,
}

impl Ctx {
    /// A record's stored length, plain or encrypted, without the key (the torn-write rule).
    pub(crate) fn frame(&self, b: &[u8]) -> Option<usize> {
        frame(b, self.max_record)
    }

    /// A record inside an archive block, plain even in an encrypted store: the block is sealed whole.
    pub(crate) fn parse_plain(&self, b: &[u8]) -> Result<Record, Error> {
        Ok(crate::format::parse(b, self.embed)?)
    }

    /// A stored record, opened with the store's key if it is encrypted.
    pub(crate) fn parse(&self, b: &[u8]) -> Result<Record, Error> {
        Ok(parse_with(b, self.embed, self.keys.as_deref())?)
    }

    /// A record as the store keeps it: sealed if the store is encrypted, padded to 8.
    pub(crate) fn encode(&self, rec: &Record) -> Vec<u8> {
        self.seal(rec.encode())
    }

    /// `encode`, refused if the plain record is over `max_record_bytes`.
    pub(crate) fn stored(&self, rec: &Record) -> Result<Vec<u8>, Error> {
        let bytes = rec.encode();
        if u32_at(&bytes, 4) as usize > self.max_record {
            return Err(Error::TooLarge);
        }
        Ok(self.seal(bytes))
    }

    /// A stored record's plain bytes: itself, or opened if it is encrypted. For reading fields
    /// straight from the bytes (the kind at 8, a version's id at 32).
    pub(crate) fn plain<'a>(&self, b: &'a [u8]) -> Result<std::borrow::Cow<'a, [u8]>, Error> {
        Ok(plain_with(b, self.keys.as_deref())?)
    }

    /// Plain record bytes, sealed if the store is encrypted.
    pub(crate) fn seal(&self, plain: Vec<u8>) -> Vec<u8> {
        seal_with(plain, self.keys.as_deref())
    }

    /// How many bytes a record takes in a segment, padding included.
    pub(crate) fn stored_len(&self, rec: &Record) -> usize {
        let b = rec.encode();
        if self.keys.is_some() { align8(u32_at(&b, 4) as usize + crate::crypto::RCE1_OVERHEAD) } else { b.len() }
    }

    pub(crate) fn scan(&self, b: &[u8]) -> Result<Scan, Error> {
        Ok(scan_segment_with(b, self.embed, self.max_record, self.keys.as_deref())?)
    }

    /// `scan` from the record boundary at `start`, the bytes before it already indexed.
    pub(crate) fn scan_from(&self, b: &[u8], start: u64) -> Result<Scan, Error> {
        Ok(scan_segment_from(b, start as usize, self.embed, self.max_record, self.keys.as_deref())?)
    }

    /// The common header flags this store's append-only files carry.
    /// Writes a cache file whole by atomic replace, sealed in pages if the store is encrypted.
    pub(crate) fn replace_cache(&self, path: &Path, plain: Vec<u8>) -> std::io::Result<()> {
        atomic_replace(&self.tmp, path, &crate::cachefile::seal(path, plain, self.keys.as_deref()))
    }

    /// `replace_cache` whose flush is left to a later `durable_sync_all` of the file and folders.
    pub(crate) fn replace_cache_unflushed(&self, path: &Path, plain: Vec<u8>) -> std::io::Result<()> {
        crate::os_io::replace_unflushed(&self.tmp, path, &crate::cachefile::seal(path, plain, self.keys.as_deref()))
    }

    /// `replace_cache` for a small file that is often written unchanged: reading it costs far
    /// less than a replace's fsyncs.
    pub(crate) fn replace_cache_if_changed(&self, path: &Path, plain: Vec<u8>) -> std::io::Result<()> {
        if crate::cachefile::read(path, self.keys()).is_ok_and(|b| b == plain) {
            return Ok(());
        }
        self.replace_cache(path, plain)
    }

    /// The store's keys, for reading cache files.
    pub(crate) fn keys(&self) -> Option<&crate::crypto::Keys> {
        self.keys.as_deref()
    }

    pub(crate) fn flags(&self) -> u8 {
        if self.keys.is_some() { FLAG_ENCRYPTED } else { 0 }
    }
}

struct OpenSegment {
    file: Arc<File>,
    no: u32,
    len: u64,
    /// Records appended past `counted_from`. An open that read only the segment's tail counts only
    /// those, so sealing counts the whole segment again.
    records: u32,
    counted_from: u64,
    /// How far this process has fsynced the file: an fsync with nothing new since is skipped.
    synced: Arc<AtomicU64>,
}

/// Makes a cluster's open segment durable, unless nothing was appended since its last fsync.
fn sync_open(c: &Shared) -> std::io::Result<()> {
    let Some((file, synced, len)) = c.read().unwrap().open.as_ref().map(|s| (s.file.clone(), s.synced.clone(), s.len)) else { return Ok(()) };
    if synced.load(Ordering::Acquire) >= len {
        return Ok(());
    }
    durable_sync(&file)?;
    synced.fetch_max(len, Ordering::AcqRel);
    Ok(())
}

/// Notes that `file`, still the cluster's open segment, was just fsynced with nothing appended
/// since: the caller is its only writer.
fn synced_open(c: &Shared, file: &Arc<File>) {
    if let Some(s) = c.read().unwrap().open.as_ref().filter(|s| Arc::ptr_eq(&s.file, file)) {
        s.synced.fetch_max(s.len, Ordering::AcqRel);
    }
}

pub struct Cluster {
    pub no: u32,
    dir: PathBuf,
    /// Covered point and the words of versions indexed since the terms file; its `entries` stay
    /// empty: they are in `entries`.
    pub index: IndexFile,
    /// The index entries: on disk in the saved index file, in RAM only what changed since.
    pub(crate) entries: crate::entries::Entries,
    /// Mean embedding of the live memories whose home is here.
    pub centroid: Vec<f32>,
    /// Live memories whose home is here (the centroid's weight).
    pub live: u32,
    segments: Vec<u32>,
    open: Option<OpenSegment>,
    index_dirty: bool,
    /// Appended to since the last sleep: an untouched cluster has the same live share as last
    /// time, so compaction can skip it.
    touched: bool,
    /// Memories whose version was indexed here since the last sleep (written, rewritten, moved in):
    /// the ones pointer repair checks for new pointers.
    fresh: BTreeSet<Id>,
    /// Every memory counts as fresh (after an open, when what changed before is unknown), without
    /// listing them all in RAM.
    fresh_all: bool,
    /// Where this cluster ended when its memories' pointers were last checked: while it still ends
    /// there and has nothing fresh, no memory has left it, so pointers naming it need no lookup.
    checked_upto: Option<(u32, u64)>,
    /// Memories deleted here since the last sleep: the ones delete's purge removes for real.
    pub(crate) doomed: BTreeSet<Id>,
    /// What the cluster's saved caches hold: covered point, live count and centroid. None until they are written for the first time.
    saved: Option<((u32, u64), u32, Vec<f32>)>,
    /// A compaction retired a segment the saved index may name: write the caches at the next chance.
    caches_stale: bool,
    /// A reader found the terms file unreadable: write it again at the next chance, or every
    /// recall keeps reading the current versions instead.
    pub(crate) terms_failed: AtomicBool,
    /// Damaged stretches found in this cluster's segments, as (segment, offset, length): read
    /// past, copied to `damaged/`, reported by `Store::damaged`.
    pub(crate) damaged: Vec<(u32, u64, u64)>,
    /// Segments opened by `unindex` during one `append_stored_many`, kept for its next record.
    held: Option<HashMap<u32, File>>,
}

/// A map keyed by memory id with a cheap hash: ids are UUIDv7, so their last 8 bytes are random,
/// and a per-process key keeps an outsider from choosing colliding ids. SipHash, the default,
/// was a fifth of recall's time.
pub(crate) type IdMap<V> = HashMap<Id, V, IdHash>;

/// Counts one more use of a memory, keeping its three newest times.
pub(crate) fn note_use(u: &mut (u32, [i64; 3]), time: i64) {
    u.0 += 1;
    let mut t = [u.1[0], u.1[1], u.1[2], time];
    t.sort_unstable_by(|a, b| b.cmp(a));
    u.1 = [t[0], t[1], t[2]];
}

/// A memory's buffered uses as access records: its three newest, the oldest of them carrying the rest as a count.
pub(crate) fn use_records(id: Id, n: u32, newest: [i64; 3]) -> Vec<Record> {
    let k = newest.iter().filter(|t| **t != 0).count().max(1);
    (0..k)
        .rev()
        .map(|i| {
            let earlier = if i == k - 1 { n - k as u32 } else { 0 };
            let body = if earlier == 0 { SmallBody::Access } else { SmallBody::Uses { earlier } };
            Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: id, time: newest[i], body })
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) struct IdHash(u64);

impl Default for IdHash {
    fn default() -> Self {
        static KEY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        IdHash(*KEY.get_or_init(|| std::hash::BuildHasher::hash_one(&std::collections::hash_map::RandomState::new(), 0u8) | 1))
    }
}

impl std::hash::BuildHasher for IdHash {
    type Hasher = IdHasher;
    fn build_hasher(&self) -> IdHasher {
        IdHasher(self.0)
    }
}

pub(crate) struct IdHasher(u64);

impl std::hash::Hasher for IdHasher {
    fn write(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.0 = (self.0 ^ u64::from_le_bytes(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        }
    }
    fn write_usize(&mut self, n: usize) {
        self.write(&n.to_le_bytes());
    }
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 31)
    }
}

impl Cluster {
    pub(crate) fn empty(no: u32, dir: PathBuf, dims: u16) -> Self {
        Cluster {
            no,
            dir,
            index: IndexFile { cluster_no: no, ..Default::default() },
            centroid: vec![0.0; dims as usize],
            live: 0,
            segments: Vec::new(),
            open: None,
            index_dirty: true,
            touched: true,
            fresh: BTreeSet::new(),
            fresh_all: false,
            checked_upto: None,
            entries: Default::default(),
            doomed: BTreeSet::new(),
            saved: None,
            caches_stale: false,
            terms_failed: AtomicBool::new(false),
            damaged: Vec::new(),
            held: None,
        }
    }

    /// The cluster's state with every term list, the terms file's included.
    fn info(&self, ctx: &Ctx) -> Result<ClusterInfo, Error> {
        let mut index = self.index.clone();
        index.entries = self.entries.all()?;
        let file = self.saved.is_some().then(|| self.open_cache(ctx).and_then(|c| c.section(c.h.terms).ok()).and_then(|b| TermsFile::decode(&b, ctx.store_id).ok()));
        match file {
            None => {}
            Some(Some(all)) => {
                for (t, nos) in all.terms {
                    let l = index.terms.entry(t).or_default();
                    l.extend(nos.into_iter().map(|(n, _)| all.entries[n as usize]).filter(|x| current(&index.entries, x)).map(|x| x.memory_id));
                    l.sort_unstable();
                    l.dedup();
                }
            }
            // unreadable: from the current versions, as recall would
            Some(None) => {
                index.terms.clear();
                for (id, e) in index.entries.iter().filter(|(_, e)| !e.deleted && !e.pointer) {
                    if let Record::Version(v) = self.read_record(e.segment_no, e.offset, ctx)? {
                        terms_of(&v).into_iter().for_each(|t| index.terms.entry(t).or_default().push(*id));
                    }
                }
            }
        }
        index.terms.retain(|_, l| !l.is_empty());
        Ok(ClusterInfo { no: self.no, index, centroid: self.centroid.clone(), live: self.live, segments: self.segments.clone() })
    }

    pub(crate) fn cache_path(&self) -> PathBuf {
        self.dir.join("cache.vv")
    }

    /// The cluster's `cache.vv`, opened once for a reader to take every section from; `None`
    /// if there is none or its header fails its checks.
    pub(crate) fn open_cache(&self, ctx: &Ctx) -> Option<ClusterCache> {
        let file = crate::cachefile::CacheFile::open(&self.cache_path(), ctx.keys()).ok()?;
        let mut h = [0u8; CACHE_HEADER_LEN];
        file.read_exact_at(&mut h, 0).ok()?;
        let h = CacheHeader::decode(&h, ctx.store_id).ok().filter(|h| h.cluster_no == self.no)?;
        Some(ClusterCache { file, h })
    }



    /// Each cue term's memories here, sorted: the terms file's entries still current plus the
    /// versions indexed since it was read, or every current version when the file can't be read.
    /// Also, for the memories the file lists, BM25's counts: token count and each cue term's
    /// occurrences, so their texts need not be read.
    /// `entries` is this cluster's, as `Entries::all` gives them, read once by the caller.
    pub(crate) fn cue_terms(&self, cue: &[String], entries: &IdTable<IndexEntry>, cache: Option<&ClusterCache>, ctx: &Ctx) -> Result<(Vec<Vec<Id>>, Counts), Error> {
        if self.saved.is_none() {
            return Ok((cue.iter().map(|t| self.index.terms.get(t).cloned().unwrap_or_default()).collect(), Counts::default()));
        }
        let Ok((lists, counts)) = cache.ok_or(Error::NotFound).and_then(|c| self.file_terms(cue, entries, c, ctx)) else {
            self.terms_failed.store(true, Ordering::Relaxed);
            let mut out = vec![Vec::new(); cue.len()];
            for (id, e) in entries.iter().filter(|(_, e)| !e.deleted && !e.pointer) {
                if let Record::Version(v) = self.read_record(e.segment_no, e.offset, ctx)? {
                    let held = terms_of(&v);
                    cue.iter().zip(&mut out).filter(|(t, _)| held.contains(*t)).for_each(|(_, l)| l.push(*id));
                }
            }
            return Ok((out, Counts::default()));
        };
        let lists = lists
            .into_iter()
            .zip(cue)
            .map(|(mut l, t)| {
                if let Some(more) = self.index.terms.get(t) {
                    l.extend(more);
                    l.sort_unstable();
                    l.dedup(); // a file newer than this reader's index holds some of them too
                }
                l
            })
            .collect();
        Ok((lists, counts))
    }

    /// The cue terms' lists in the terms file, one block and one list read per term.
    fn file_terms(&self, cue: &[String], index: &IdTable<IndexEntry>, cache: &ClusterCache, ctx: &Ctx) -> Result<(Vec<Vec<Id>>, Counts), Error> {
        // offsets in the terms section are from its start
        let base = cache.h.terms.0;
        let read = |at: u64, len: usize| -> Result<Vec<u8>, Error> {
            let mut b = vec![0u8; len];
            cache.file.read_exact_at(&mut b, base + at)?;
            Ok(b)
        };
        let h = TermsHeader::decode(&read(0, TERMS_HEADER_LEN)?, ctx.store_id)?;
        if h.cluster_no != self.no {
            return Err(FormatError::Invalid("terms file of another cluster").into());
        }
        let (at, len) = h.entries_at();
        let entries = decode_terms_entries(&read(at, len)?, &h)?;
        let (mut out, mut counts) = (Vec::with_capacity(cue.len()), Counts::default());
        for (k, t) in cue.iter().enumerate() {
            let nos = match hashed_list(&read, &|i| h.block_at(i), h.slots(), cache.h.terms.1, h.lists, t)? {
                Some(b) => decode_terms_list(&b, h.entry_count, h.lists)?.1,
                None => Vec::new(),
            };
            let mut l = Vec::with_capacity(nos.len());
            for (n, times) in nos {
                let e = &entries[n as usize];
                if current(index, e) {
                    l.push(e.memory_id);
                    counts.entry(e.memory_id).or_insert_with(|| (e.tokens as usize, vec![0; cue.len()])).1[k] = times;
                }
            }
            out.push(l);
        }
        Ok((out, counts))
    }

    pub(crate) fn open_no(&self) -> Option<u32> {
        self.open.as_ref().map(|s| s.no)
    }

    pub(crate) fn segments(&self) -> &[u32] {
        &self.segments
    }

    /// Whether the next save rewrites this cluster's cache file, before the store-wide cap: none
    /// yet, stale, unreadable, gone, or the new data past `share` of the cluster.
    pub(crate) fn cache_due(&self, share: f64) -> bool {
        match self.saved {
            None => true,
            Some((cov, ..)) => self.caches_stale || self.terms_failed.load(Ordering::Relaxed) || !self.cache_path().exists() || {
                let (after, total) = self.bytes_after(cov);
                after as f64 >= share * total as f64
            },
        }
    }

    /// Bytes in the cluster's segments after `from`, and in all of them.
    fn bytes_after(&self, from: (u32, u64)) -> (u64, u64) {
        let (mut after, mut total) = (0, 0);
        for &seg in &self.segments {
            let len = fs::metadata(self.seg_path(seg)).map_or(0, |m| m.len());
            total += len;
            after += if seg > from.0 { len } else if seg == from.0 { len.saturating_sub(from.1) } else { 0 };
        }
        (after, total)
    }


    /// The vectors and terms files for the current index, from the records, each segment read
    /// once.
    /// `home_emb(home, id)`: a bare pointer's embedding, from its home cluster's record.
    pub(crate) fn cache_files(&self, ctx: &Ctx, home_embs: &dyn Fn(&[(u32, Id)]) -> Vec<Option<Embedding>>) -> Result<(VectorsFile, TermsFile), Error> {
        let mut by_seg: BTreeMap<u32, Vec<(Id, IndexEntry)>> = BTreeMap::new();
        for (id, e) in self.entries.all()?.iter().filter(|(_, e)| !e.deleted) {
            by_seg.entry(e.segment_no).or_default().push((*id, *e));
        }
        let (mut found, mut ask, mut held) = (Vec::new(), Vec::new(), Vec::new());
        for (seg, es) in by_seg {
            let b = read_once(&self.seg_path(seg))?;
            for (id, e) in es {
                let r = b.get(e.offset as usize..).ok_or(FormatError::Truncated)?;
                let len = ctx.frame(r).ok_or(FormatError::BadChecksum)?;
                if !e.pointer {
                    if let Record::Version(v) = ctx.parse(&r[..len])? {
                        let toks = tokens_of(&v.body);
                        let mut times: BTreeMap<String, u32> = BTreeMap::new();
                        let tokens = toks.len() as u32;
                        toks.into_iter().for_each(|t| *times.entry(t).or_default() += 1);
                        if v.session_no != 0 {
                            times.insert(session_term(v.session_no), 1); // not in `tokens`: BM25's lengths leave it out
                        }
                        if let Some(x) = v.body.text.as_deref().filter(|x| !x.trim().is_empty()) {
                            times.insert(text_term(x), 1); // the same: derived, not a word of the text
                        }
                        if let Some(k) = kind_of(&v.body) {
                            times.insert(kind_term(&k), 1);
                        }
                        held.push((TermsEntry { memory_id: id, segment_no: seg, offset: e.offset, tokens }, times));
                    }
                }
                let home = match e.pointer.then(|| ctx.parse(&r[..len])).transpose()? {
                    Some(Record::Small(SmallRecord { body: SmallBody::Pointer { home_cluster, .. }, .. })) => home_cluster,
                    _ => 0,
                };
                let own = embedding_of(&ctx.plain(&r[..len])?, ctx.embed)?;
                if own.is_none() && e.pointer && home != self.no {
                    ask.push((found.len(), home, id)); // a bare pointer: its home's, all asked at once below
                }
                found.push((id, seg, e.offset, home, own));
            }
        }
        let got = home_embs(&ask.iter().map(|(_, h, id)| (*h, *id)).collect::<Vec<_>>());
        for ((i, ..), emb) in ask.into_iter().zip(got) {
            found[i].4 = emb;
        }
        let mut rows = Vec::new();
        for (id, seg, offset, home, emb) in found {
            let Some(emb) = emb.filter(|x| x.spec() == ctx.embed) else { continue };
            let Some((x, norm)) = vector(&emb, ctx) else { continue };
            let mut embedding = Vec::new();
            if ctx.vector_bits == 4 {
                embedding = crate::format::int4(&x);
            } else {
                emb.encode(&mut embedding);
            }
            rows.push(VectorRow { memory_id: id, segment_no: seg, offset, home, norm, embedding });
        }
        held.retain(|(_, ts)| !ts.is_empty());
        held.sort_unstable_by_key(|x| x.0.memory_id);
        let mut terms = TermsFile { cluster_no: self.no, covered: self.index.covered_through, ..Default::default() };
        for (no, (x, ts)) in held.into_iter().enumerate() {
            terms.entries.push(x);
            ts.into_iter().for_each(|(t, times)| terms.terms.entry(t).or_default().push((no as u32, times)));
        }
        let spec = if ctx.vector_bits == 4 { EmbedSpec { encoding: ENC_I4, ..ctx.embed } } else { ctx.embed };
        Ok((VectorsFile { cluster_no: self.no, covered: self.index.covered_through, spec, rows }, terms))
    }

    pub(crate) fn seg_path(&self, seg: u32) -> PathBuf {
        self.dir.join(format!("s{seg:08x}.vv"))
    }

    /// Loads the index and catches it up from the segments, or rebuilds it when it (or the
    /// centroid) is missing, damaged or ahead of the data. Applies the torn-write rule.
    /// A guest opens read-only: no torn tail is cut and no segment is opened for appending.
    fn open(no: u32, dir: PathBuf, ctx: &Ctx, centroid: Option<(u32, Vec<f32>)>, writable: bool) -> Result<Self, Error> {
        let mut c = Cluster::empty(no, dir, ctx.embed.dims);
        for e in fs::read_dir(&c.dir)? {
            if let Some(n) = e?.file_name().to_str().and_then(|n| parse_name(n, "s", ".vv")) {
                c.segments.push(n);
            }
        }
        c.segments.sort_unstable();
        let loaded = centroid.and_then(|cen| {
            // the three sections, written together; older separate files count as none.
            // Only the index section and the terms header are read: the vectors are checked when recall reads them.
            let f = crate::cachefile::CacheFile::open(&c.cache_path(), ctx.keys()).ok()?;
            let read = |at: u64, len: usize| -> Option<Vec<u8>> {
                let mut b = vec![0u8; len];
                f.read_exact_at(&mut b, at).ok().map(|_| b)
            };
            let h = CacheHeader::decode(&read(0, CACHE_HEADER_LEN)?, ctx.store_id).ok();
            let h = h.filter(|h| h.cluster_no == no && f.len().is_ok_and(|n| n == h.len()))?;
            let idx = IndexFile::decode(&read(h.index.0, h.index.1 as usize)?, ctx.store_id).ok()?;
            let (seg, _) = idx.covered_through;
            // an entry in a retired segment means a compaction finished after this index was written
            let current = idx.entries.values().all(|e| c.segments.contains(&e.segment_no));
            let terms = read(h.terms.0, TERMS_HEADER_LEN).and_then(|b| TermsHeader::decode(&b, ctx.store_id).ok());
            let terms = terms.is_some_and(|t| t.cluster_no == no && t.covered == idx.covered_through);
            (idx.cluster_no == no && current && terms && (seg == 0 || c.segments.contains(&seg))).then_some((idx, cen))
        });
        let mut from = (0, 0);
        if let Some((idx, (live, cen))) = loaded {
            from = idx.covered_through;
            c.saved = Some((from, live, cen.clone()));
            // checked whole above; from here on its entries are read from the file, not held
            let mut idx = idx;
            idx.entries = IdTable::new();
            c.entries = crate::entries::Entries::on_file(c.cache_path(), ctx.store_id, ctx.keys.clone());
            (c.index, c.live, c.centroid, c.index_dirty) = (idx, live, cen, false);
        }
        let last = c.segments.last().copied();
        for seg in c.segments.clone().into_iter().filter(|s| *s >= from.0) {
            // the segment the index ends in is read only past what it covers: a
            // segment grown by many small appends is scattered on disk, so reading it whole made a
            // cold open of 221k memories take 22 s
            let start = if seg == from.0 { from.1 } else { 0 };
            let bytes = if start > 0 { crate::os_io::read_once_tail(&c.seg_path(seg), SEGMENT_HEADER_LEN, start)? } else { read_once(&c.seg_path(seg))? };
            if (bytes.len() as u64) < start {
                return Cluster::open(no, c.dir, ctx, None, writable); // index claims more than the data holds
            }
            let scan = if start > 0 { ctx.scan_from(&bytes, start)? } else { ctx.scan(&bytes)? };
            if writable && !scan.damaged.is_empty() {
                quarantine(&c.dir, no, seg, &bytes, &scan.damaged)?;
                c.damaged.extend(scan.damaged.iter().map(|&(at, len)| (seg, at, len)));
            }
            let h = scan.header;
            if h.common.store_id != ctx.store_id || h.cluster_no != no || h.segment_no != seg {
                return Err(FormatError::Invalid("segment belongs elsewhere").into());
            }
            if seg == from.0 && scan.end < from.1 {
                return Cluster::open(no, c.dir, ctx, None, writable); // index claims more than the data holds
            }
            for (off, rec) in &scan.records {
                if (seg, *off) >= from {
                    c.apply(seg, *off, rec, ctx)?;
                    c.index_dirty = true;
                }
            }
            c.index.covered_through = (seg, scan.end);
            if scan.seal.is_none() && writable {
                if Some(seg) != last {
                    return Err(FormatError::Invalid("unsealed segment before the last").into());
                }
                let file = OpenOptions::new().read(true).write(true).open(c.seg_path(seg))?;
                if scan.end < bytes.len() as u64 {
                    file.set_len(scan.end)?; // torn write
                    durable_sync(&file)?;
                }
                // not yet fsynced by this process: after a crash its bytes may be only in the OS cache
                c.open = Some(OpenSegment { file: Arc::new(file), no: seg, len: scan.end, records: scan.records.len() as u32, counted_from: start, synced: Default::default() });
            }
        }
        // the first sleep after an open checks every memory's pointers: what changed before is unknown
        (c.fresh, c.fresh_all) = (BTreeSet::new(), true);
        // A deleted memory still awaits its purge while its entry points at a version: the purge's
        // compaction moves the entry to the tombstone's copy.
        let doomed: Vec<Id> = c.entries.all()?.iter().filter(|(_, e)| e.deleted && e.class != CLASS_CACHE).filter(|(_, e)| c.read_raw(e.segment_no, e.offset, ctx).ok().and_then(|r| ctx.plain(&r).ok().map(|p| p[8])).is_none_or(|k| !(KIND_ACCESS..=KIND_POINTER).contains(&k))).map(|(id, _)| *id).collect();
        c.doomed = doomed.into_iter().collect();
        // as a save would store it: recall probes the same clusters before and after caches are rewritten
        c.centroid = stored_centroid(&c.centroid, ctx).to_f32();
        Ok(c)
    }

    /// A guest's catch-up: applies the records written past `covered_through`, in the segments
    /// now on disk, and returns each with the point it ends at.
    pub(crate) fn catch_up(&mut self, on_disk: &[u32], ctx: &Ctx) -> Result<Vec<Caught>, Error> {
        let mut out = Vec::new();
        let new: Vec<u32> = on_disk.iter().filter(|s| !self.segments.contains(s)).copied().collect();
        self.segments.extend(new);
        let from = self.index.covered_through;
        for seg in self.segments.clone().into_iter().filter(|s| *s >= from.0) {
            let start = if seg == from.0 && from.1 > 0 { from.1 } else { SEGMENT_HEADER_LEN as u64 };
            let f = File::open(self.seg_path(seg))?;
            let len = f.metadata()?.len();
            let mut b = vec![0u8; len.saturating_sub(start) as usize];
            f.read_exact_at(&mut b, start)?;
            let mut o = 0;
            while let Some(n) = ctx.frame(&b[o..]) {
                let rec = ctx.parse(&b[o..o + n])?;
                let off = start + o as u64;
                o += align8(n);
                self.apply(seg, off, &rec, ctx)?;
                out.push(((seg, start + o as u64), rec));
            }
            self.index.covered_through = (seg, start + o as u64);
        }
        Ok(out)
    }

    /// Updates the index, terms and centroid for one record, in segment order.
    pub(crate) fn apply(&mut self, seg: u32, off: u64, rec: &Record, ctx: &Ctx) -> Result<(), Error> {
        let id = rec.memory_id();
        let old = self.entries.get(&id)?;
        let home_live = old.filter(|e| !e.pointer && !e.deleted);
        match rec {
            Record::Version(v) => {
                if old.is_some_and(|e| e.deleted) {
                    return Ok(()); // a deleted memory never comes back
                }
                if let Some(o) = home_live {
                    self.unindex(id, o, ctx)?;
                }
                let mut e = IndexEntry {
                    segment_no: seg,
                    offset: off,
                    first_seen: v.first_seen,
                    last_access: v.last_access,
                    access_count: v.access_count,
                    class: v.class,
                    level: v.level,
                    trust: v.trust,
                    importance: v.importance,
                    expires_at: v.expires_at,
                    ..Default::default()
                };
                if let Some(o) = home_live.filter(|o| o.access_count > v.access_count) {
                    (e.access_count, e.last_access) = (o.access_count, o.last_access);
                }
                self.entries.set(id, e);
                self.fresh.insert(id);
                for t in terms_of(v) {
                    insert_sorted(self.index.terms.entry(t).or_default(), id);
                }
                self.centroid_add(&v.embedding, ctx, 1.0);
            }
            Record::Small(s) => match &s.body {
                SmallBody::Access => self.add_uses(id, s.time, 1)?,
                SmallBody::Uses { earlier } => self.add_uses(id, s.time, 1 + earlier)?,
                SmallBody::Note { .. } => {}
                SmallBody::Tombstone { pointer_only: true } => {
                    if old.is_some_and(|e| e.pointer) {
                        self.entries.remove(id); // the pointer can be added again later
                    }
                }
                SmallBody::Tombstone { pointer_only: false } => match old {
                    None => {
                        self.entries.set(id, IndexEntry { segment_no: seg, offset: off, deleted: true, ..Default::default() });
                        self.doomed.insert(id);
                    }
                    Some(o) if !o.deleted => {
                        if home_live.is_some() {
                            self.unindex(id, o, ctx)?;
                        }
                        self.entries.set(id, IndexEntry { deleted: true, ..o });
                        if o.class != CLASS_CACHE {
                            self.doomed.insert(id); // an expired cache result needs no purge
                        }
                    }
                    // a later copy of the tombstone (compaction) is where it now lives
                    Some(o) => self.entries.set(id, IndexEntry { segment_no: seg, offset: off, ..o }),
                },
                SmallBody::Pointer { .. } => {
                    if old.is_none_or(|e| e.pointer && !e.deleted) {
                        self.entries.set(id, IndexEntry { segment_no: seg, offset: off, pointer: true, ..Default::default() });
                    }
                }
            },
        }
        Ok(())
    }

    /// Counts `n` uses of a live memory whose newest is at `time` (Access records).
    pub(crate) fn add_uses(&mut self, id: Id, time: i64, n: u32) -> Result<(), Error> {
        let Some(mut e) = self.entries.get(&id)?.filter(|e| !e.pointer && !e.deleted) else { return Ok(()) };
        e.access_count += n;
        let mut t = [e.last_access[0], e.last_access[1], e.last_access[2], time];
        t.sort_unstable_by(|a, b| b.cmp(a));
        e.last_access = [t[0], t[1], t[2]];
        self.entries.set(id, e);
        Ok(())
    }

    /// Drops the terms and centroid weight of a memory's current version.
    fn unindex(&mut self, id: Id, e: IndexEntry, ctx: &Ctx) -> Result<(), Error> {
        let mut held = self.held.take();
        let read = match &mut held {
            Some(files) => self.read_record_in(e.segment_no, e.offset, ctx, files),
            None => self.read_record(e.segment_no, e.offset, ctx),
        };
        self.held = held;
        let Record::Version(v) = read? else {
            return Err(FormatError::Invalid("index points at a non-version record").into());
        };
        for t in terms_of(&v) {
            if let Some(ids) = self.index.terms.get_mut(&t) {
                if let Ok(i) = ids.binary_search(&id) {
                    ids.remove(i);
                }
                if ids.is_empty() {
                    self.index.terms.remove(&t);
                }
            }
        }
        self.centroid_add(&v.embedding, ctx, -1.0);
        Ok(())
    }

    /// Adds (sign 1) or removes (sign -1) one embedding from the running mean.
    fn centroid_add(&mut self, e: &Embedding, ctx: &Ctx, sign: f32) {
        if e.spec().dims != ctx.embed.dims {
            return; // from another model; only fetched by id
        }
        let x = e.to_f32();
        let n = self.live as f32;
        if sign < 0.0 && self.live <= 1 {
            self.centroid.iter_mut().for_each(|c| *c = 0.0);
            self.live = 0;
            return;
        }
        let m = n + sign;
        for (c, x) in self.centroid.iter_mut().zip(x) {
            *c = (*c * n + sign * x) / m;
        }
        self.live = m as u32;
    }

    pub(crate) fn read_record(&self, seg: u32, off: u64, ctx: &Ctx) -> Result<Record, Error> {
        self.read_record_in(seg, off, ctx, &mut HashMap::new())
    }

    /// `read_record`, keeping the segments opened in `files` for the next call.
    pub(crate) fn read_record_in(&self, seg: u32, off: u64, ctx: &Ctx, files: &mut HashMap<u32, File>) -> Result<Record, Error> {
        let f = match files.entry(seg) {
            std::collections::hash_map::Entry::Occupied(f) => f.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => v.insert(File::open(self.seg_path(seg))?),
        };
        let b = read_raw_at(f, off, ctx)?;
        let n = ctx.frame(&b).ok_or(FormatError::BadChecksum)?;
        Ok(ctx.parse(&b[..n])?)
    }

    /// A record's checked bytes, padding included, exactly as they are in the segment.
    pub(crate) fn read_raw(&self, seg: u32, off: u64, ctx: &Ctx) -> Result<Vec<u8>, Error> {
        read_raw_at(&File::open(self.seg_path(seg))?, off, ctx)
    }
}

/// The checked bytes of the record at `off` in an open segment file.
pub(crate) fn read_raw_at(f: &File, off: u64, ctx: &Ctx) -> Result<Vec<u8>, Error> {
    let mut head = [0u8; 8];
    f.read_exact_at(&mut head, off)?;
    let len = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
    if len > ctx.max_record {
        return Err(FormatError::Invalid("record_len").into());
    }
    let mut b = vec![0u8; align8(len)];
    f.read_exact_at(&mut b, off)?;
    ctx.frame(&b).ok_or(FormatError::BadChecksum)?;
    Ok(b)
}

impl Cluster {
    /// Appends a record to the open segment, which the caller has made sure exists, and returns
    /// its position. The caller seals a full segment afterwards, outside the lock.
    /// Appends a record whose effect the index already has (batched uses).
    fn append_counted(&mut self, rec: &Record, ctx: &Ctx) -> Result<()> {
        let bytes = rec.encode();
        if u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize > ctx.max_record {
            return Err(Error::TooLarge);
        }
        let bytes = ctx.seal(bytes);
        let s = self.open.as_mut().expect("open segment");
        let off = s.len;
        s.file.write_all_at(&bytes, off)?;
        s.len += bytes.len() as u64;
        s.records += 1;
        self.index.covered_through = (s.no, s.len);
        (self.index_dirty, self.touched) = (true, true);
        Ok(())
    }

    fn append(&mut self, rec: &Record, ctx: &Ctx) -> Result<(u32, u64)> {
        let bytes = ctx.stored(rec)?;
        self.append_stored(rec, &bytes, ctx)
    }

    /// Appends `rec` as `bytes`, its stored form (`Ctx::stored`): the very bytes a transaction
    /// journaled, so a redo after a crash finds them already in place.
    fn append_stored(&mut self, rec: &Record, bytes: &[u8], ctx: &Ctx) -> Result<(u32, u64)> {
        let s = self.open.as_mut().expect("open segment");
        let (seg, off) = (s.no, s.len);
        s.file.write_all_at(bytes, off)?;
        s.len += bytes.len() as u64;
        s.records += 1;
        let end = s.len;
        if let Err(e) = self.apply(seg, off, rec, ctx) {
            // Undo, so the segment never holds a record the index skipped: later appends would move
            // covered_through past it and no reopen would catch it up. apply fails before changing anything.
            let s = self.open.as_mut().expect("open segment");
            (s.len, s.records) = (off, s.records - 1);
            s.file.set_len(off)?;
            return Err(e);
        }
        self.index.covered_through = (seg, end);
        self.index_dirty = true;
        self.touched = true;
        Ok((seg, off))
    }

    /// `append_stored` for many records, their bytes in one write: a compaction's copies. A record
    /// the index can't take is cut off with every one after it, so the segment never holds a
    /// record the index skipped.
    fn append_stored_many(&mut self, recs: &[Record], bytes: &[Vec<u8>], ctx: &Ctx) -> Result<()> {
        let s = self.open.as_mut().expect("open segment");
        let (seg, start) = (s.no, s.len);
        s.file.write_all_at(&bytes.concat(), start)?;
        // the index and the old versions are read once per call, not once per record
        self.entries.hold()?;
        self.held = Some(HashMap::new());
        let mut off = start;
        for (r, b) in recs.iter().zip(bytes) {
            if let Err(e) = self.apply(seg, off, r, ctx) {
                (self.held, _) = (None, self.entries.release());
                let s = self.open.as_mut().expect("open segment");
                s.file.set_len(off)?;
                return Err(e);
            }
            off += b.len() as u64;
            let s = self.open.as_mut().expect("open segment");
            (s.len, s.records) = (off, s.records + 1);
            self.index.covered_through = (seg, off);
            (self.index_dirty, self.touched) = (true, true);
        }
        (self.held, _) = (None, self.entries.release());
        Ok(())
    }
}

fn new_segment(dir: &Path, cluster_no: u32, no: u32, ctx: &Ctx) -> Result<OpenSegment> {
    let h = SegmentHeader { common: CommonHeader { flags: ctx.flags(), ..CommonHeader::new(file_type::SEGMENT, ctx.store_id) }, cluster_no, segment_no: no, created_at: now_micros() };
    let path = dir.join(format!("s{no:08x}.vv"));
    atomic_replace(&ctx.tmp, &path, &h.encode())?;
    let file = OpenOptions::new().read(true).write(true).open(&path)?;
    Ok(OpenSegment { file: Arc::new(file), no, len: SEGMENT_HEADER_LEN as u64, records: 0, counted_from: 0, synced: Arc::new(AtomicU64::new(SEGMENT_HEADER_LEN as u64)) })
}

fn seal(s: &OpenSegment, ctx: &Ctx) -> Result<()> {
    let record_count = if s.counted_from > SEGMENT_HEADER_LEN as u64 {
        let mut b = vec![0u8; s.len as usize];
        s.file.read_exact_at(&mut b, 0)?;
        ctx.scan(&b)?.records.len() as u32
    } else {
        s.records
    };
    let f = SealFooter { record_count, records_bytes: s.len - SEGMENT_HEADER_LEN as u64, sealed_at: now_micros() };
    s.file.write_all_at(&f.encode(), s.len)?;
    durable_sync(&s.file)?;
    Ok(())
}

/// An embedding as recall compares it: float32 and its norm, exactly as computed from the segment
/// bytes. `None` for another model's dims.
pub(crate) fn vector(e: &Embedding, ctx: &Ctx) -> Option<(Vec<f32>, f32)> {
    (e.spec().dims == ctx.embed.dims).then(|| {
        let x = e.to_f32();
        let n = crate::memory::norm(&x).max(1e-12);
        (x, n)
    })
}

/// A copy of one cluster's in-RAM state, for tests and benchmarks.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterInfo {
    pub no: u32,
    pub index: IndexFile,
    pub centroid: Vec<f32>,
    pub live: u32,
    pub segments: Vec<u32>,
}

/// A record a guest's catch-up applied, with the (segment, offset) it ends at.
pub(crate) type Caught = ((u32, u64), Record);

pub(crate) type Shared = Arc<RwLock<Cluster>>;

/// The agent clock: it moves only while the store is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Clock {
    pub agent_time: i64,
    pub last_wall_time: i64,
    pub idle_cap: i64,
}

impl Clock {
    /// Adds the wall time since the last use, at most `idle_cap`, never a negative step.
    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn tick(&mut self, wall: i64) -> i64 {
        self.agent_time += (wall - self.last_wall_time).clamp(0, self.idle_cap);
        self.last_wall_time = wall;
        self.agent_time
    }
}

pub(crate) struct Inner {
    pub(crate) root: PathBuf,
    pub(crate) manifest: Manifest,
    pub(crate) ctx: Ctx,
    pub(crate) clusters: RwLock<BTreeMap<u32, Shared>>,
    /// Never below MANIFEST's clusters.next_no, so retired numbers stay retired.
    pub(crate) next_cluster_no: Mutex<u32>,
    pub(crate) clock: Mutex<Clock>,
    pub(crate) journal: Mutex<Journal>,
    /// Set when a committed transaction failed to apply; every write is refused until a reopen.
    pub(crate) needs_recovery: AtomicBool,
    /// Held while the writers are paused for maintenance.
    pub(crate) maintaining: Mutex<()>,
    /// The shard writers, for a record whose cluster sleep retired while it was queued; emptied at stop.
    pub(crate) shard_txs: Mutex<Vec<Sender<Job>>>,
    /// Held while `purge.vv` is read and replaced.
    pub(crate) pending: Mutex<()>,
    pub(crate) locator: RwLock<LocatorFile>,
    /// Each cluster's covered point in the saved `locator.vv`; None when it must be written.
    pub(crate) locator_saved: Mutex<Option<BTreeMap<u32, (u32, u64)>>>,
    /// The clusters the saved `centroids.vv` lists; None when it must be written.
    centroids_saved: Mutex<Option<BTreeSet<u32>>>,
    pub(crate) focus: Mutex<Vec<FocusEntry>>,
    /// Each focus member's home as recall last saw it, so ranking focus reads no `places.vv` row;
    /// at most the focus size.
    pub(crate) focus_homes: Mutex<HashMap<Id, u32>>,
    /// The fresh part of this program's last context, in order.
    pub(crate) last_fresh: Mutex<Vec<Id>>,
    /// Set when this program is a guest.
    pub(crate) guest: Option<crate::guest::Guest>,
    pub(crate) meter: crate::meter::Meter,
    /// Token vectors waiting to be written to `tokens/`.
    pub(crate) tokens: Mutex<crate::tokens::Unsaved>,
}

impl Inner {
    pub(crate) fn make_cluster(&self, next: &mut u32) -> Result<u32> {
        let no = *next;
        let dir = self.root.join("clusters").join(format!("c{no:08x}"));
        fs::create_dir(&dir)?;
        sync_dir(&self.root.join("clusters"))?;
        self.clusters.write().unwrap().insert(no, Arc::new(RwLock::new(Cluster::empty(no, dir, self.ctx.embed.dims))));
        *next += 1;
        Ok(no)
    }

    pub(crate) fn cluster(&self, no: u32) -> Option<Shared> {
        self.clusters.read().unwrap().get(&no).cloned()
    }

    /// Appends through the cluster's lock without ever holding it during an fsync.
    /// Only the cluster's shard thread calls this, so the open segment cannot change in between.
    fn append(&self, no: u32, rec: &Record) -> Result<(u32, u64)> {
        let c = self.open_cluster(no)?;
        let pos = c.write().unwrap().append(rec, &self.ctx)?;
        self.located(no, &c, rec);
        self.seal_open(&c, true);
        Ok(pos)
    }

    /// Sends a record queued for a cluster that sleep retired since (merged or split) to its
    /// memory's home now: the nearest cluster for a new memory. False if it has none, or for a
    /// pointer (a missing one is harmless).
    fn forward(&self, rec: Record, done: &Option<Sender<Result<(u32, u64)>>>) -> bool {
        let home = self.locator.read().unwrap().memory(&rec.memory_id()).map(|m| m.home);
        let (to, rec) = match rec {
            Record::Version(v) => {
                let to = match home {
                    Some(h) => h,
                    None if v.prev_version_id == [0; 16] => match self.nearest(&v.embedding.to_f32(), 1).first() {
                        Some(&(no, _)) => no,
                        None => return false,
                    },
                    None => return false,
                };
                (to, Record::Version(VersionRecord { cluster_no: to, ..v }))
            }
            Record::Small(s) if !matches!(s.body, SmallBody::Pointer { .. }) => match home {
                Some(h) => (h, Record::Small(s)),
                None => return false,
            },
            _ => return false,
        };
        let txs = self.shard_txs.lock().unwrap();
        !txs.is_empty() && txs[to as usize % txs.len()].send(Job::Append(to, rec, done.clone())).is_ok()
    }

    /// Writes a shard's buffered uses: per memory its three newest as access records, the oldest
    /// of them carrying the rest as a count. Their effect is already in the index.
    fn write_uses(&self, uses: &mut BTreeMap<u32, IdMap<(u32, [i64; 3])>>, lazy: &mut BTreeSet<u32>) {
        for (no, mems) in std::mem::take(uses) {
            // shortcut: a cluster retired since (split, merge) loses these uses, which a crash may too
            let Ok(c) = self.open_cluster(no) else { continue };
            for (id, (n, newest)) in mems {
                for rec in use_records(id, n, newest) {
                    if c.write().unwrap().append_counted(&rec, &self.ctx).is_ok() {
                        self.located(no, &c, &rec);
                    }
                }
            }
            self.seal_open(&c, true);
            lazy.insert(no);
        }
    }

    /// Tells the locator about a record cluster `no` just appended.
    fn located(&self, no: u32, c: &Shared, rec: &Record) {
        let covered = c.read().unwrap().index.covered_through;
        self.locator.write().unwrap().note(no, covered, rec);
    }

    /// Tells the locator about an archive block just written at `at`.
    /// Notes every block in `blocks`, written back to back from `at`, in the locator.
    fn located_archive(&self, at: (u32, u64), blocks: &[u8]) -> Result<()> {
        let mut o = 0;
        while o < blocks.len() {
            let (n, raw) = read_block_with(&blocks[o..], self.ctx.keys.as_deref()).ok_or(FormatError::BadChecksum)?;
            let recs = crate::locator::block_records(&raw, &self.ctx)?;
            let from = at.1 + o as u64;
            self.locator.write().unwrap().note_archive(at.0, from, from + n as u64, &recs);
            o += n;
        }
        Ok(())
    }

    /// Records as the archive keeps them: version records without their embedding.
    fn for_archive(&self, raw: &[u8]) -> Result<Vec<u8>> {
        let (mut out, mut o) = (Vec::with_capacity(raw.len()), 0);
        while o < raw.len() {
            let len = self.ctx.frame(&raw[o..]).ok_or(FormatError::BadChecksum)?;
            match self.ctx.parse(&raw[o..o + len])? {
                Record::Version(v) => out.extend(Record::Version(VersionRecord { embedding: Embedding::F16(Vec::new()), ..v }).encode()),
                // plain inside the archive: an encrypted store seals the whole block instead
                r => out.extend(r.encode()),
            }
            o += align8(len);
        }
        Ok(out)
    }

    /// The cluster, with an open segment to append to.
    fn open_cluster(&self, no: u32) -> Result<Shared> {
        if self.needs_recovery.load(Ordering::SeqCst) {
            return Err(Error::NeedsRecovery);
        }
        let c = self.cluster(no).ok_or(Error::NoSuchCluster(no))?;
        let need = {
            let g = c.read().unwrap();
            g.open.is_none().then(|| (g.dir.clone(), g.segments.last().map_or(1, |n| n + 1)))
        };
        if let Some((dir, seg)) = need {
            let s = new_segment(&dir, no, seg, &self.ctx)?;
            let mut g = c.write().unwrap();
            g.segments.push(seg);
            g.open = Some(s);
        }
        Ok(c)
    }

    /// Replaces a memory's current version (at `old`) with `rec` in one journal transaction that
    /// also copies the old version into the archive.
    /// Runs on the cluster's shard thread, so nothing else appends to it meanwhile.
    fn rewrite(&self, no: u32, rec: &Record, old: (u32, u64)) -> Result<(u32, u64)> {
        let Record::Version(v) = rec else { return Err(Error::BadInput("a rewrite writes a version")) };
        let c = self.open_cluster(no)?;
        let (file, seg, off, old_bytes) = {
            let g = c.read().unwrap();
            if g.entries.get(&v.memory_id)?.filter(|e| !e.deleted).map(|e| (e.segment_no, e.offset)) != Some(old) {
                return Err(Error::Stale);
            }
            let s = g.open.as_ref().unwrap();
            (s.file.clone(), s.no, s.len, g.read_raw(old.0, old.1, &self.ctx)?)
        };
        let old_plain = self.ctx.plain(&old_bytes)?.into_owned();
        if (KIND_ACCESS..=KIND_POINTER).contains(&old_plain[8]) {
            return Err(FormatError::Invalid("rewrite of a non-version record").into());
        }
        let bytes = self.ctx.stored(rec)?; // TooLarge before COMMIT: a decided step must not fail on its input
        sync_open(&c)?; // earlier plain writes first, so the journaled offset follows no gap
        let block = archive_block_with(&self.for_archive(&old_bytes)?, self.ctx.keys.as_deref());
        let mut j = self.journal.lock().unwrap();
        let (archive_no, aoff) = j.archive_end()?;
        let tx = j.next_tx();
        let archived = ArchivedVersion { version_id: id_at(&old_plain, 32), cluster_no: no, segment_no: old.0, offset: old.1 };
        j.log(tx, &[
            Entry::Begin(Vec::new()),
            Entry::Append { cluster_no: no, segment_no: seg, offset: off, version_id: v.version_id, bytes: bytes.clone() },
            Entry::Archive { archive_no, offset: aoff, versions: vec![archived], block: block.clone() },
            Entry::Commit,
        ])?;
        // Decided: recovery finishes it at the next open if a step below fails. Until then nothing
        // may append to the store, or it would take the journaled offset and be overwritten by the redo.
        let applied = (|| -> Result<(u32, u64)> {
            let pos = c.write().unwrap().append_stored(rec, &bytes, &self.ctx)?;
            self.located(no, &c, rec);
            debug_assert_eq!(pos, (seg, off));
            let at = j.archive_write(&block)?;
            self.located_archive(at, &block)?;
            durable_sync(&file)?;
            synced_open(&c, &file);
            j.log(tx, &[Entry::Applied])?;
            Ok(pos)
        })();
        drop(j);
        let pos = applied.inspect_err(|_| self.needs_recovery.store(true, Ordering::SeqCst))?;
        self.seal_open(&c, true);
        Ok(pos)
    }

    /// A cluster's live memories with their merged access state, the notes of each, and its
    /// replaced versions not yet archived (as raw records), for moving them elsewhere.
    #[allow(clippy::type_complexity)]
    pub(crate) fn gather(&self, c: &Shared) -> Result<(Vec<(VersionRecord, Vec<Record>)>, Vec<u8>, Vec<ArchivedVersion>)> {
        let g = c.read().unwrap();
        let entries = g.entries.all()?;
        let (mut memories, mut notes): (BTreeMap<Id, VersionRecord>, BTreeMap<Id, Vec<Record>>) = (BTreeMap::new(), BTreeMap::new());
        let (mut replaced, mut archived) = (Vec::new(), Vec::new());
        for &seg in &g.segments {
            let bytes = read_once(&g.seg_path(seg))?;
            for (off, rec) in self.ctx.scan(&bytes)?.records {
                let id = rec.memory_id();
                let Some(e) = entries.get(&id).filter(|e| !e.deleted && !e.pointer) else { continue };
                match rec {
                    Record::Version(v) if (e.segment_no, e.offset) == (seg, off) => {
                        memories.insert(id, VersionRecord { access_count: e.access_count, last_access: e.last_access, cluster_no: 0, ..v });
                    }
                    Record::Version(v) => {
                        let cur = g.read_record(e.segment_no, e.offset, &self.ctx)?;
                        if matches!(cur, Record::Version(ref cv) if !cv.older_in_archive && cv.version_id != v.version_id) {
                            let len = align8(u32_at(&bytes, off as usize + 4) as usize);
                            replaced.extend_from_slice(&bytes[off as usize..off as usize + len]);
                            archived.push(ArchivedVersion { version_id: v.version_id, cluster_no: g.no, segment_no: seg, offset: off });
                        }
                    }
                    Record::Small(SmallRecord { body: SmallBody::Note { .. }, .. }) => notes.entry(id).or_default().push(rec),
                    Record::Small(_) => {} // accesses are merged; pointers and tombstones stay behind
                }
            }
        }
        Ok((memories.into_iter().map(|(id, v)| (v, notes.remove(&id).unwrap_or_default())).collect(), replaced, archived))
    }

    /// `gather` over every cluster.
    #[allow(clippy::type_complexity)]
    pub(crate) fn everything(&self) -> Result<(Vec<(VersionRecord, Vec<Record>)>, Vec<u8>, Vec<ArchivedVersion>)> {
        let (mut all, mut replaced, mut archived) = (Vec::new(), Vec::new(), Vec::new());
        for c in self.clusters.read().unwrap().values() {
            let (m, r, a) = self.gather(c)?;
            all.extend(m);
            replaced.extend(r);
            archived.extend(a);
        }
        Ok((all, replaced, archived))
    }

    /// The model change's final step, in one journal transaction: archive the old clusters'
    /// replaced versions, move `clusters.next/` into place, replace `MANIFEST` (and its copy), and
    /// drop the locator and centroids, which name the old clusters. The caller then reopens.
    pub(crate) fn switch(&self, m: &Manifest, replaced: Vec<u8>, archived: Vec<ArchivedVersion>) -> Result<()> {
        let block = if replaced.is_empty() { None } else { Some(archive_block_with(&self.for_archive(&replaced)?, self.ctx.keys.as_deref())) };
        let bytes = m.to_bytes();
        let mut tmps = Vec::new();
        for path in ["MANIFEST", "MANIFEST.bak"] {
            let tmp = format!("tmp/{path}.{}", hex16(&new_id()));
            let mut f = File::create(self.root.join(&tmp))?;
            std::io::Write::write_all(&mut f, &bytes)?;
            durable_sync(&f)?;
            tmps.push((tmp, path));
        }
        let mut j = self.journal.lock().unwrap();
        let tx = j.next_tx();
        let mut log = vec![Entry::Begin(vec!["clusters.next".into()])];
        if let Some(block) = &block {
            let (archive_no, offset) = j.archive_end()?;
            log.push(Entry::Archive { archive_no, offset, versions: archived, block: block.clone() });
        }
        log.push(Entry::SwitchClusters);
        for (tmp, path) in &tmps {
            log.push(Entry::ReplaceFile { tmp: tmp.clone(), path: (*path).into(), crc: crc(&[&bytes]) });
        }
        log.extend(["locator.vv", "centroids.vv"].map(|p| Entry::Retire(p.into())));
        log.push(Entry::Commit);
        j.log(tx, &log)?;
        let applied = (|| -> Result<()> {
            if let Some(block) = &block {
                j.archive_write(block)?;
            }
            journal::switch_clusters(&self.root)?;
            for (tmp, path) in &tmps {
                fs::rename(self.root.join(tmp), self.root.join(path))?;
            }
            sync_dir(&self.root.join("tmp"))?;
            for p in ["locator.vv", "centroids.vv"] {
                match fs::remove_file(self.root.join(p)) {
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                    _ => {}
                }
            }
            sync_dir(&self.root)?;
            j.log(tx, &[Entry::Applied])
        })();
        drop(j);
        applied.inspect_err(|_| self.needs_recovery.store(true, Ordering::SeqCst))
    }

    /// Moves the given memories (and their notes) out of cluster `from` into `dests`, creating the
    /// destinations marked new, then retires `from`, all in one journal transaction.
    /// Runs with every shard paused.
    #[allow(clippy::type_complexity)]
    fn relocate(&self, from: u32, dests: Vec<(u32, bool, Vec<(VersionRecord, Vec<Record>)>)>, replaced: Vec<u8>, archived: Vec<ArchivedVersion>) -> Result<()> {
        let clusters_dir = self.root.join("clusters");
        let (mut targets, mut begin, mut steps) = (Vec::new(), Vec::new(), Vec::new());
        for (no, new, mems) in dests {
            let recs: Vec<Record> = mems.into_iter().flat_map(|(v, notes)| std::iter::once(Record::Version(VersionRecord { cluster_no: no, ..v })).chain(notes)).collect();
            let size: u64 = recs.iter().map(|r| self.ctx.stored_len(r) as u64).sum();
            let c = if new {
                // created and made durable before the transaction; BEGIN lists it for rollback
                let dir = clusters_dir.join(format!("c{no:08x}"));
                fs::create_dir(&dir)?;
                let seg = new_segment(&dir, no, 1, &self.ctx)?;
                sync_dir(&clusters_dir)?;
                let mut c = Cluster::empty(no, dir, self.ctx.embed.dims);
                (c.segments, c.open) = (vec![1], Some(seg));
                begin.push(format!("clusters/c{no:08x}"));
                steps.push(Entry::CreateCluster(no));
                Arc::new(RwLock::new(c))
            } else {
                let c = self.cluster(no).ok_or(Error::NoSuchCluster(no))?;
                if c.read().unwrap().open.as_ref().is_some_and(|s| s.len + size > self.ctx.seal_bytes) {
                    self.seal_open(&c, false); // every copy lands in one open segment
                }
                self.open_cluster(no)?
            };
            let (file, seg, start) = {
                let g = c.read().unwrap();
                let s = g.open.as_ref().unwrap();
                (s.file.clone(), s.no, s.len)
            };
            sync_open(&c)?;
            let recs = recs.into_iter().map(|r| Ok((self.ctx.stored(&r)?, r))).collect::<Result<Vec<_>>>()?.into_iter().map(|(b, r)| (r, b)).collect::<Vec<_>>();
            targets.push((no, new, c, file, seg, start, recs));
        }
        let mut j = self.journal.lock().unwrap();
        let tx = j.next_tx();
        let mut log = vec![Entry::Begin(begin)];
        log.append(&mut steps);
        for (no, _, _, _, seg, start, recs) in &targets {
            let mut off = *start;
            for (r, b) in recs {
                let version_id = if let Record::Version(v) = r { v.version_id } else { [0; 16] };
                log.push(Entry::Append { cluster_no: *no, segment_no: *seg, offset: off, version_id, bytes: b.clone() });
                off += b.len() as u64;
            }
        }
        let block = if replaced.is_empty() { None } else { Some(archive_block_with(&self.for_archive(&replaced)?, self.ctx.keys.as_deref())) };
        if let Some(block) = &block {
            let (archive_no, offset) = j.archive_end()?;
            log.push(Entry::Archive { archive_no, offset, versions: archived, block: block.clone() });
        }
        // the number of a retired cluster must never come back
        let mut m = self.manifest.clone();
        m.clusters.next_no = *self.next_cluster_no.lock().unwrap();
        let mbytes = m.to_bytes();
        let tmp = format!("tmp/MANIFEST.{}", hex16(&new_id()));
        {
            let mut f = File::create(self.root.join(&tmp))?;
            std::io::Write::write_all(&mut f, &mbytes)?;
            durable_sync(&f)?;
        }
        log.push(Entry::ReplaceFile { tmp: tmp.clone(), path: "MANIFEST".into(), crc: crc(&[&mbytes]) });
        log.push(Entry::Retire(format!("clusters/c{from:08x}")));
        log.push(Entry::Commit);
        j.log(tx, &log)?;
        let applied = (|| -> Result<()> {
            for (no, _, c, file, _, _, recs) in &targets {
                let no = *no;
                for (r, b) in recs {
                    c.write().unwrap().append_stored(r, b, &self.ctx)?;
                    self.located(no, c, r);
                }
                durable_sync(file)?;
                synced_open(c, file);
            }
            if let Some(block) = &block {
                let at = j.archive_write(block)?;
                self.located_archive(at, block)?;
            }
            fs::rename(self.root.join(&tmp), self.root.join("MANIFEST"))?;
            sync_dir(&self.root.join("tmp"))?;
            sync_dir(&self.root)?;
            {
                let mut map = self.clusters.write().unwrap();
                for (no, new, c, ..) in &targets {
                    if *new {
                        map.insert(*no, c.clone());
                    }
                }
                map.remove(&from); // readers that copied it find its files gone and skip it
            }
            fs::remove_dir_all(clusters_dir.join(format!("c{from:08x}")))?;
            sync_dir(&clusters_dir)?;
            j.log(tx, &[Entry::Applied])
        })();
        drop(j);
        applied.inspect_err(|_| self.needs_recovery.store(true, Ordering::SeqCst))?;
        for (_, _, c, ..) in &targets {
            self.seal_open(c, true);
        }
        Ok(())
    }

    /// Writes a cluster's planned fades (step 2) in one transaction, archiving each old version.
    /// A memory whose current version moved since it was planned keeps it. Runs with every shard paused.
    fn fade_parts(&self, no: u32, plans: &[&crate::sleep::FadePlan]) -> Result<Parts> {
        let Some(c) = self.cluster(no) else { return Ok(Default::default()) };
        let (mut recs, mut raw, mut archived) = (Vec::new(), Vec::new(), Vec::new());
        {
            let g = c.read().unwrap();
            // one read of the cluster's entries, not one search per fade (they come 8 or more at a time)
            let all = g.entries.all()?;
            for p in plans {
                let (id, at) = (p.version.memory_id, (p.planned.segment_no, p.planned.offset));
                if all.get(&id).is_some_and(|e| !e.deleted && (e.segment_no, e.offset) == at) {
                    raw.extend(g.read_raw(at.0, at.1, &self.ctx)?);
                    archived.push(ArchivedVersion { version_id: p.version.prev_version_id, cluster_no: no, segment_no: at.0, offset: at.1 });
                    recs.push(Record::Version(p.version.clone()));
                }
            }
        }
        Ok((recs, raw, archived))
    }

    /// Writes a planned level-3 merge (step 3): the merged memory and each member's final version
    /// (empty text, links = the merged memory), with the members' gists archived, in one
    /// transaction. Skipped if a member changed since it was planned. Runs with every shard paused.
    fn merge_parts(&self, plan: &crate::sleep::MergePlan) -> Result<Option<Parts>> {
        let no = plan.cluster;
        let Some(c) = self.cluster(no) else { return Ok(None) };
        let (mut raw, mut archived, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        {
            let g = c.read().unwrap();
            let ids: Vec<Id> = plan.members.iter().map(|m| m.0).collect();
            let now_entries = g.entries.get_many(&ids)?;
            for ((_, planned, _), e) in plan.members.iter().zip(now_entries) {
                match e {
                    Some(e) if !e.deleted && (e.segment_no, e.offset) == (planned.segment_no, planned.offset) => entries.push(e),
                    _ => return Ok(None),
                }
                raw.extend(g.read_raw(planned.segment_no, planned.offset, &self.ctx)?);
            }
        }
        let merged_id = new_id();
        let now = now_micros();
        let d = self.ctx.embed.dims as usize;
        let mut mean = vec![0f32; d];
        for (_, _, v) in &plan.members {
            let x = v.embedding.to_f32();
            let n = crate::memory::norm(&x).max(1e-12);
            mean.iter_mut().zip(&x).for_each(|(m, y)| *m += y / n);
        }
        let embedding = if self.ctx.embed.encoding == ENC_I8 { Embedding::from_f32_i8(&mean) } else { Embedding::from_f32_f16(&mean) };
        let mut times: Vec<i64> = entries.iter().flat_map(|e| e.last_access).filter(|t| *t != 0).collect();
        times.sort_unstable_by(|a, b| b.cmp(a));
        let first = &plan.members[0].2;
        let mut recs = vec![Record::Version(VersionRecord {
            class: if plan.members.iter().all(|m| m.2.class == first.class) { first.class } else { 0 },
            level: 3,
            source_kind: 4,
            trust: first.trust, // every member has it: merges never mix trust
            older_in_archive: false,
            memory_id: merged_id,
            version_id: new_id(),
            prev_version_id: [0; 16],
            created_at: now,
            first_seen: entries.iter().map(|e| e.first_seen).min().unwrap_or(0),
            last_access: [times.first().copied().unwrap_or(0), times.get(1).copied().unwrap_or(0), times.get(2).copied().unwrap_or(0)],
            access_count: entries.iter().map(|e| e.access_count).sum(),
            strength: 0.0,
            expires_at: 0,
            model_hash: self.manifest.model_hash(),
            cluster_no: no,
            importance: plan.members.iter().map(|m| m.2.importance).max().unwrap_or(0),
            session_no: 0,
            embedding,
            body: Body {
                text: Some(plan.text.clone()),
                sources: Some(plan.members.iter().map(|(id, _, v)| (*id, v.version_id)).collect()),
                // the members' shared agent, so the trust rules still know whose memory it is
                provenance: Some(match crate::sleep::merge_kind(&plan.members[0].2).2 {
                    Some(agent) => serde_json::json!({"derived": "merge", "agent": agent}).to_string(),
                    None => r#"{"derived":"merge"}"#.into(),
                }),
                keep: (!plan.keep.is_empty()).then(|| plan.keep.clone()),
                // the members' entities, so the merged memory keeps their connections
                keywords: keywords_with(&plan.text, &{
                    let mut t: Vec<String> = plan.members.iter().flat_map(|m| entity_terms(&m.2.body)).collect();
                    t.sort();
                    t.dedup();
                    t.extend(crate::sleep::merge_kind(&plan.members[0].2).3); // shared by every member
                    t
                }),
                ..Default::default()
            },
        })];
        for ((id, planned, v), e) in plan.members.iter().zip(&entries) {
            archived.push(ArchivedVersion { version_id: v.version_id, cluster_no: no, segment_no: planned.segment_no, offset: planned.offset });
            recs.push(Record::Version(VersionRecord {
                level: 3,
                source_kind: 4,
                older_in_archive: true,
                version_id: new_id(),
                prev_version_id: v.version_id,
                created_at: now,
                access_count: e.access_count,
                last_access: e.last_access,
                memory_id: *id,
                body: Body { text: Some(String::new()), links: Some(vec![merged_id]), provenance: v.body.provenance.clone(), ..Default::default() },
                ..v.clone()
            }));
        }
        Ok(Some((recs, raw, archived)))
    }

    /// Applies many clusters' parts in one transaction: a sleep's fades, or its merges, cost one
    /// journal commit and one sync per file touched, however many clusters they reach.
    fn journaled_parts(&self, parts: Vec<(u32, Parts)>) -> Result<()> {
        let (mut groups, mut raw, mut archived): (BTreeMap<u32, Vec<Record>>, Vec<u8>, Vec<ArchivedVersion>) = Default::default();
        for (no, (recs, r, a)) in parts {
            groups.entry(no).or_default().extend(recs);
            raw.extend(r);
            archived.extend(a);
        }
        if groups.values().all(Vec::is_empty) {
            return Ok(());
        }
        self.journaled_many(groups.into_iter().collect(), raw, archived, Vec::new(), Vec::new())
    }

    /// Appends each group's records to its cluster, archives `replaced`, and replaces each file in
    /// `replace` (a store-relative path, with its new bytes), all in one transaction. `extra`
    /// entries are logged before COMMIT. The caller is the only writer of those clusters.
    pub(crate) fn journaled_many(&self, groups: Vec<(u32, Vec<Record>)>, replaced: Vec<u8>, archived: Vec<ArchivedVersion>, extra: Vec<Entry>, replace: Vec<(String, Vec<u8>)>) -> Result<()> {
        let mut targets = Vec::new();
        for (no, recs) in groups.into_iter().filter(|(_, r)| !r.is_empty()) {
            // sealed once: the journal logs, and the segment receives, these very bytes
            let encoded: Vec<Vec<u8>> = recs.iter().map(|r| self.ctx.stored(r)).collect::<Result<_>>()?; // TooLarge before COMMIT, as for rewrites
            let size: u64 = encoded.iter().map(|b| b.len() as u64).sum();
            let c = self.open_cluster(no)?;
            if c.read().unwrap().open.as_ref().is_some_and(|s| s.len > SEGMENT_HEADER_LEN as u64 && s.len + size > self.ctx.seal_bytes) {
                self.seal_open(&c, false); // every record lands in one open segment
            }
            let c = self.open_cluster(no)?;
            let (file, seg, start) = {
                let g = c.read().unwrap();
                let s = g.open.as_ref().unwrap();
                (s.file.clone(), s.no, s.len)
            };
            sync_open(&c)?;
            targets.push((no, c, file, seg, start, recs, encoded));
        }
        let block = if replaced.is_empty() { None } else { Some(archive_block_with(&self.for_archive(&replaced)?, self.ctx.keys.as_deref())) };
        let mut tmps = Vec::new();
        for (_, bytes) in &replace {
            let tmp = format!("tmp/replace.{}", hex16(&new_id()));
            let mut f = File::create(self.root.join(&tmp))?;
            std::io::Write::write_all(&mut f, bytes)?;
            durable_sync(&f)?;
            tmps.push(tmp);
        }
        let mut j = self.journal.lock().unwrap();
        let tx = j.next_tx();
        let mut log = vec![Entry::Begin(Vec::new())];
        for (no, _, _, seg, start, recs, encoded) in &targets {
            let mut off = *start;
            for (r, b) in recs.iter().zip(encoded) {
                let version_id = if let Record::Version(v) = r { v.version_id } else { [0; 16] };
                log.push(Entry::Append { cluster_no: *no, segment_no: *seg, offset: off, version_id, bytes: b.clone() });
                off += b.len() as u64;
            }
        }
        if let Some(block) = &block {
            let (archive_no, offset) = j.archive_end()?;
            log.push(Entry::Archive { archive_no, offset, versions: archived, block: block.clone() });
        }
        log.extend(extra);
        for (tmp, (path, bytes)) in tmps.iter().zip(&replace) {
            log.push(Entry::ReplaceFile { tmp: tmp.clone(), path: path.clone(), crc: crc(&[bytes]) });
        }
        log.push(Entry::Commit);
        j.log(tx, &log)?;
        let applied = (|| -> Result<()> {
            for (no, c, file, _, _, recs, encoded) in &targets {
                for (r, b) in recs.iter().zip(encoded) {
                    c.write().unwrap().append_stored(r, b, &self.ctx)?;
                    self.located(*no, c, r);
                }
                durable_sync(file)?;
                synced_open(c, file);
            }
            if let Some(block) = &block {
                let at = j.archive_write(block)?;
                self.located_archive(at, block)?;
            }
            for (tmp, (path, _)) in tmps.iter().zip(&replace) {
                fs::rename(self.root.join(tmp), self.root.join(path))?;
            }
            if let Some((path, _)) = replace.first() {
                // shortcut: every replaced file of one transaction shares a folder
                sync_dir(&self.root.join("tmp"))?;
                sync_dir(self.root.join(path).parent().unwrap())?;
            }
            j.log(tx, &[Entry::Applied])
        })();
        drop(j);
        applied.inspect_err(|_| self.needs_recovery.store(true, Ordering::SeqCst))?;
        for (_, c, ..) in &targets {
            self.seal_open(c, true);
        }
        Ok(())
    }

    /// Splits a cluster above split_at into clusters near target_records by k-means (step 5).
    fn split(&self, no: u32) -> Result<bool> {
        let Some(c) = self.cluster(no) else { return Ok(false) };
        if c.read().unwrap().live <= self.manifest.clusters.split_at {
            return Ok(false);
        }
        let (mems, replaced, archived) = self.gather(&c)?;
        let d = self.ctx.embed.dims as usize;
        let data: Vec<f32> = mems.iter().flat_map(|(v, _)| { let x = v.embedding.to_f32(); let n = crate::memory::norm(&x).max(1e-12); x.into_iter().map(move |y| y / n) }).collect();
        let k = mems.len().div_ceil(self.manifest.clusters.target_records as usize).max(2);
        let cents = crate::memory::kmeans(&data, d, k, 25);
        let mut groups: Vec<Vec<(VersionRecord, Vec<Record>)>> = vec![Vec::new(); k];
        for (m, (b, ..)) in mems.into_iter().zip(crate::memory::assign(&data, d, &cents)) {
            groups[b].push(m);
        }
        let groups: Vec<_> = groups.into_iter().filter(|g| !g.is_empty()).collect();
        if groups.len() < 2 {
            return Ok(false); // k-means found no structure; moving it whole would repeat every sleep
        }
        self.recheck_pointed(&c)?;
        let mut dests = Vec::new();
        for g in groups {
            let mut next = self.next_cluster_no.lock().unwrap();
            dests.push((*next, true, g));
            *next += 1;
        }
        self.relocate(no, dests, replaced, archived)?;
        Ok(true)
    }

    /// Marks for pointer repair, in their homes, the memories whose pointers live in `c`: a split or
    /// merge drops them with the cluster.
    fn recheck_pointed(&self, c: &Shared) -> Result<()> {
        let mut pointed = Vec::new();
        {
            let (g, mut files) = (c.read().unwrap(), HashMap::new());
            for (id, e) in g.entries.all()?.iter().filter(|(_, e)| !e.deleted && e.pointer) {
                if let Record::Small(SmallRecord { body: SmallBody::Pointer { home_cluster, .. }, .. }) = g.read_record_in(e.segment_no, e.offset, &self.ctx, &mut files)? {
                    pointed.push((home_cluster, *id));
                }
            }
        }
        for (home, id) in pointed {
            if let Some(h) = self.cluster(home) {
                h.write().unwrap().fresh.insert(id);
            }
        }
        Ok(())
    }

    /// Moves a cluster below merge_below into its nearest other cluster (step 6).
    fn merge_cluster(&self, no: u32) -> Result<bool> {
        let Some(c) = self.cluster(no) else { return Ok(false) };
        let (live, centroid) = {
            let g = c.read().unwrap();
            (g.live, g.centroid.clone())
        };
        if live >= self.manifest.clusters.merge_below {
            return Ok(false);
        }
        let others: Vec<(u32, f32)> = self.clusters.read().unwrap().values().filter(|o| !Arc::ptr_eq(o, &c)).map(|o| { let g = o.read().unwrap(); (g.no, if g.live == 0 { f32::MIN } else { crate::memory::cosine(&centroid, &g.centroid) }) }).collect();
        let Some(&(into, _)) = others.iter().max_by(|a, b| a.1.total_cmp(&b.1)) else { return Ok(false) }; // the only cluster stays
        let (mems, replaced, archived) = self.gather(&c)?;
        self.recheck_pointed(&c)?;
        self.relocate(no, vec![(into, false, mems)], replaced, archived)?;
        Ok(true)
    }

    /// Compacts every sealed segment of cluster `no` whose current share is under compact_below
    ///, each in one journal transaction. Runs with every shard paused.
    // shortcut: reads every sealed segment on every sleep to measure its live share; track dead
    // bytes per segment in RAM if sleep on large stores gets slow.
    /// The writers pause once per segment compacted, not for the whole cluster.
    fn compact(&self, no: u32, txs: &[Sender<Job>]) -> Result<usize> {
        let Some(c) = self.cluster(no) else { return Ok(0) };
        let (sealed, dir) = {
            let g = c.read().unwrap();
            let open = g.open.as_ref().map(|s| s.no);
            (g.segments.iter().copied().filter(|s| Some(*s) != open).collect::<Vec<_>>(), g.dir.clone())
        };
        let mut done = 0;
        for seg in sealed {
            let _paused = pause_shards(self, txs);
            if c.read().unwrap().segments.contains(&seg) {
                done += self.compact_segment(&c, no, seg, &dir, false, None)? as usize;
            }
        }
        let _paused = pause_shards(self, txs);
        // a small cluster may never fill a segment, so a big enough open one is a candidate too
        let open = c.read().unwrap().open.as_ref().map(|s| (s.no, s.len));
        if let Some((seg, _)) = open.filter(|o| o.1 >= self.manifest.segments.compact_open_bytes) {
            done += self.compact_segment(&c, no, seg, &dir, true, None)? as usize;
        }
        c.write().unwrap().touched = false; // in this pause, so a later write marks it again
        Ok(done)
    }

    /// `purging` (the memories a delete's purge removes) compacts whatever the live share, and
    /// drops older versions made from them instead of archiving them.
    pub(crate) fn compact_segment(&self, c: &Shared, no: u32, seg: u32, dir: &Path, open: bool, purging: Option<&BTreeSet<Id>>) -> Result<bool> {
        let force = purging.is_some();
        let path = dir.join(format!("s{seg:08x}.vv"));
        let bytes = read_once(&path)?;
        let scan = self.ctx.scan(&bytes)?;
        if !scan.damaged.is_empty() {
            // kept aside and reported; the segment stays as it is, damage and all, unless a delete must purge it
            quarantine(dir, no, seg, &bytes, &scan.damaged)?;
            let mut g = c.write().unwrap();
            for &(at, len) in &scan.damaged {
                if !g.damaged.contains(&(seg, at, len)) {
                    g.damaged.push((seg, at, len));
                }
            }
            drop(g);
            if !force {
                return Ok(false);
            }
        }
        // a memory awaiting its purge keeps its version here: dropping it would leave no entry marking it
        if !force && scan.records.iter().any(|(_, r)| c.read().unwrap().doomed.contains(&r.memory_id())) {
            return Ok(false);
        }
        let entries = c.read().unwrap().entries.all()?;
        let (mut keep, mut replaced, mut archived) = (Vec::new(), Vec::new(), Vec::new());
        let mut accessed = BTreeSet::new(); // memories whose dropped access records live elsewhere
        for (off, rec) in &scan.records {
            let id = rec.memory_id();
            let e = entries.get(&id);
            let here = e.is_some_and(|e| (e.segment_no, e.offset) == (seg, *off));
            let alive = e.is_some_and(|e| !e.deleted);
            match rec {
                Record::Version(v) if here && alive => keep.push(Record::Version(VersionRecord { access_count: e.unwrap().access_count, last_access: e.unwrap().last_access, ..v.clone() })),
                // an older version made from a memory being purged goes with it
                Record::Version(v) if purging.is_some_and(|g| v.body.sources.as_ref().is_some_and(|s| s.iter().any(|(m, _)| g.contains(m)))) => {}
                // a replaced version goes to the archive unless the version that replaced it says an
                // older one is already there (rewrites and fades always archive)
                Record::Version(v) if alive && !e.unwrap().pointer => {
                    let cur = *entries.get(&id).unwrap();
                    let in_archive = match c.read().unwrap().read_record(cur.segment_no, cur.offset, &self.ctx)? {
                        Record::Version(cv) => cv.older_in_archive || cv.version_id == v.version_id, // an earlier copy
                        _ => false,
                    };
                    if !in_archive {
                        let len = align8(u32_at(&bytes, *off as usize + 4) as usize);
                        replaced.extend_from_slice(&bytes[*off as usize..*off as usize + len]);
                        archived.push(ArchivedVersion { version_id: v.version_id, cluster_no: no, segment_no: seg, offset: *off });
                    }
                }
                Record::Version(_) => {}
                Record::Small(s) => match &s.body {
                    SmallBody::Access | SmallBody::Uses { .. } => {
                        if alive && !here && e.is_some_and(|e| !e.pointer) {
                            accessed.insert(id);
                        }
                    }
                    SmallBody::Note { .. } if alive => keep.push(rec.clone()),
                    SmallBody::Note { .. } => {}
                    SmallBody::Tombstone { pointer_only: false } => keep.push(rec.clone()),
                    // only while the pointer has not been added back, or it would retire the new one
                    SmallBody::Tombstone { pointer_only: true } if e.is_none() => keep.push(rec.clone()),
                    SmallBody::Tombstone { .. } => {}
                    SmallBody::Pointer { .. } if here && alive && e.unwrap().pointer => keep.push(rec.clone()),
                    SmallBody::Pointer { .. } => {}
                },
            }
        }
        let live: usize = keep.iter().map(|r| self.ctx.stored_len(r)).sum();
        if !force && live as f64 >= self.manifest.segments.compact_below * (scan.end as f64 - SEGMENT_HEADER_LEN as f64) {
            return Ok(false);
        }
        if open {
            self.seal_open(c, false); // sealed first, so the copies go into a new open segment
            if c.read().unwrap().open.as_ref().is_some_and(|s| s.no == seg) {
                return Ok(false); // sealing failed; try again next sleep
            }
        }
        // Dropped access records must reach a header, or the counts would live only in the index:
        // copy a memory's current version too, unless its header already holds the merged state.
        for id in accessed {
            let e = *entries.get(&id).unwrap();
            if let Record::Version(v) = c.read().unwrap().read_record(e.segment_no, e.offset, &self.ctx)? {
                if (v.access_count, v.last_access) != (e.access_count, e.last_access) {
                    keep.push(Record::Version(VersionRecord { access_count: e.access_count, last_access: e.last_access, ..v }));
                }
            }
        }
        // sealed once: the journal logs, and the segment receives, these very bytes
        let encoded: Vec<Vec<u8>> = keep.iter().map(|r| self.ctx.stored(r)).collect::<Result<_>>()?;
        let live: usize = encoded.iter().map(Vec::len).sum();
        // every copy lands in one open segment, so the journaled offsets stay valid
        if c.read().unwrap().open.as_ref().is_some_and(|s| s.len + live as u64 > self.ctx.seal_bytes) {
            self.seal_open(c, false);
        }
        let c = self.open_cluster(no)?;
        let (file, oseg, start) = {
            let g = c.read().unwrap();
            let s = g.open.as_ref().unwrap();
            (s.file.clone(), s.no, s.len)
        };
        sync_open(&c)?;
        let mut j = self.journal.lock().unwrap();
        let tx = j.next_tx();
        let mut steps = vec![Entry::Begin(Vec::new())];
        let mut off = start;
        for (r, b) in keep.iter().zip(&encoded) {
            let version_id = if let Record::Version(v) = r { v.version_id } else { [0; 16] };
            steps.push(Entry::Append { cluster_no: no, segment_no: oseg, offset: off, version_id, bytes: b.clone() });
            off += b.len() as u64;
        }
        let block = if replaced.is_empty() { None } else { Some(archive_block_with(&self.for_archive(&replaced)?, self.ctx.keys.as_deref())) };
        if let Some(block) = &block {
            let (archive_no, offset) = j.archive_end()?;
            steps.push(Entry::Archive { archive_no, offset, versions: archived, block: block.clone() });
        }
        steps.push(Entry::Retire(format!("clusters/c{no:08x}/s{seg:08x}.vv")));
        steps.push(Entry::Commit);
        j.log(tx, &steps)?;
        let applied = (|| -> Result<()> {
            c.write().unwrap().append_stored_many(&keep, &encoded, &self.ctx)?;
            let covered = c.read().unwrap().index.covered_through;
            self.locator.write().unwrap().note_many(no, covered, &keep);
            if let Some(block) = &block {
                let at = j.archive_write(block)?;
                self.located_archive(at, block)?;
            }
            durable_sync(&file)?;
            synced_open(&c, &file);
            let mut g = c.write().unwrap();
            g.segments.retain(|s| *s != seg);
            g.caches_stale = true;
            drop(g);
            fs::remove_file(&path)?; // readers that copied the old index read the cluster again
            sync_dir(dir)?;
            j.log(tx, &[Entry::Applied])
        })();
        drop(j);
        applied.inspect_err(|_| self.needs_recovery.store(true, Ordering::SeqCst))?;
        self.seal_open(&c, true);
        Ok(true)
    }

    /// Adds pointers where a memory is now within boundary_margin of a second centroid, and
    /// retires pointers that no longer apply or lead to the wrong home.
    /// Runs with every shard paused; a missing pointer is harmless, so no journal is needed.
    /// New pointers are computed for memories indexed since the last sleep (and, after a reopen,
    /// for every memory); every pointer is still checked against its home.
    // shortcut: an older memory misses a pointer to a neighbour whose centroid drifted closer;
    // harmless (pointers only add recall), and it is found when the memory is next moved or rewritten.
    /// Each cluster with memories: (number, centroid).
    fn centroids(&self) -> Vec<(u32, Vec<f32>)> {
        self.clusters.read().unwrap().values().map(|c| c.read().unwrap()).filter(|g| g.live > 0).map(|g| (g.no, g.centroid.clone())).collect()
    }

    /// Marks for pointer repair every memory of the clusters nearest one that the splits and
    /// merges since `before` created or removed: their candidate clusters changed.
    fn check_neighbours(&self, before: &[(u32, Vec<f32>)]) {
        let now = self.centroids();
        let map = self.clusters.read().unwrap();
        let created = now.iter().filter(|(n, _)| !before.iter().any(|b| b.0 == *n));
        let removed = before.iter().filter(|(n, _)| !map.contains_key(n));
        for (_, at) in created.chain(removed) {
            let mut near: Vec<(u32, f32)> = now.iter().map(|(n, c)| (*n, crate::memory::cosine(at, c))).collect();
            near.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (n, _) in near.iter().take(crate::memory::SPILL_CANDIDATES + 1) {
                map[n].write().unwrap().fresh_all = true;
            }
        }
    }

    /// Pointer repair, planned without pausing the writers: the records to
    /// append, and the changed-since marks it checked. A pointer planned from a view a write has
    /// since changed is harmless (Write, step 6), and the next sleep repairs it.
    fn pointer_plan(&self) -> Result<PointerPlan> {
        let margin = self.manifest.clusters.boundary_margin as f32;
        let clusters: Vec<Shared> = self.clusters.read().unwrap().values().cloned().collect();
        let cents: Vec<(u32, Vec<f32>)> = clusters.iter().map(|c| c.read().unwrap()).filter(|g| g.live > 0).map(|g| (g.no, g.centroid.clone())).collect();
        // the cluster a memory homed in `home`, with embedding `x`, wants a pointer in (Write, step 6)
        let second_of = |home: u32, x: &[f32]| -> Option<u32> {
            let mut near: Vec<(u32, f32)> = cents.iter().map(|(n, cen)| (*n, crate::memory::cosine(x, cen))).collect();
            near.sort_by(|a, b| b.1.total_cmp(&a.1));
            let best = near.iter().find(|n| n.0 == home).map_or(near.first()?.1, |n| n.1.max(near[0].1));
            match self.manifest.clusters.spill_weight {
                Some(w) => {
                    let cand = |no: u32| cents.iter().find(|(n, _)| *n == no).map(|(_, c)| &c[..]);
                    let others = near.iter().filter(|n| n.0 != home).take(crate::memory::SPILL_CANDIDATES).filter_map(|n| cand(n.0).map(|c| (n.0, c)));
                    cand(home).and_then(|h| crate::memory::spill_pick(x, h, others, w as f32))
                }
                None => near.iter().find(|n| n.0 != home).filter(|n| n.1 >= best - margin).map(|n| n.0),
            }
        };
        // for memories of one home: whether each is live there, its version (if its embedding is in
        // the store's encoding), and whether it is checked; one open of the home's index for them all
        let home_versions = |home: u32, ids: &[Id]| -> Result<Vec<(bool, Option<VersionRecord>, bool)>> {
            let Some(h) = self.cluster(home) else { return Ok(vec![(false, None, false); ids.len()]) };
            let hg = h.read().unwrap();
            let mut files = HashMap::new();
            ids.iter().zip(hg.entries.get_many(ids)?).map(|(id, e)| {
                let checked = hg.fresh_all || hg.fresh.contains(id);
                let Some(e) = e.filter(|e| !e.deleted && !e.pointer) else { return Ok((false, None, checked)) };
                if !checked {
                    return Ok((true, None, false)); // live is all that matters for an unchecked memory
                }
                Ok(match hg.read_record_in(e.segment_no, e.offset, &self.ctx, &mut files)? {
                    Record::Version(v) if v.embedding.spec() == self.ctx.embed => (true, Some(v), checked),
                    _ => (true, None, checked),
                })
            }).collect()
        };
        // One cluster at a time, holding only that cluster's work: what the plan holds no longer
        // grows with the store, though a checked memory's pointer is decided twice (once from its
        // pointer, once from its home), at the cost of a second centroid ranking for it.
        // One closure per cluster, run on several threads: each reads only its own cluster's files
        // and ranks its own memories, and the results come back in cluster order, as one thread
        // would have made them.
        type Part = (Option<(u32, bool, BTreeSet<Id>, (u32, u64))>, Vec<(u32, Planned)>, Vec<(u32, Planned)>);
        let one = |c: &Shared| -> Result<Part> {
            let seen;
            let (mut retires, mut adds) = (Vec::new(), Vec::new());
            let (no, pointers) = {
                let g = c.read().unwrap();
                seen = Some((g.no, g.fresh_all, g.fresh.clone(), g.index.covered_through));
                let (mut ps, mut files) = (Vec::new(), HashMap::new());
                for (id, e) in g.entries.all()?.iter().filter(|(_, e)| !e.deleted && e.pointer) {
                    if let Record::Small(SmallRecord { body: SmallBody::Pointer { home_cluster, .. }, .. }) = g.read_record_in(e.segment_no, e.offset, &self.ctx, &mut files)? {
                        ps.push((*id, home_cluster));
                    }
                }
                (g.no, ps)
            };
            // its pointers: retired once their memory is gone from the home they name, or, if that
            // memory is checked, once it no longer wants a pointer here
            let mut by_home: BTreeMap<u32, Vec<Id>> = BTreeMap::new();
            for (id, home) in pointers {
                by_home.entry(home).or_default().push(id);
            }
            for (home, ids) in by_home {
                let unchanged = self.cluster(home).is_some_and(|h| {
                    let hg = h.read().unwrap();
                    !hg.fresh_all && hg.fresh.is_empty() && hg.checked_upto == Some(hg.index.covered_through)
                });
                if unchanged {
                    continue; // every memory these name was live there when last checked, and still is
                }
                for (id, (live, v, checked)) in ids.iter().copied().zip(home_versions(home, &ids)?) {
                    let unwanted = !live || (checked && v.is_none_or(|v| second_of(home, &v.embedding.to_f32()) != Some(no)));
                    if unwanted {
                        retires.push((no, Planned::Retire { id }));
                    }
                }
            }
            // its checked memories: a pointer added where one is wanted and missing
            let mine: Vec<(Id, u32, u64, Vec<f32>)> = {
                let g = c.read().unwrap();
                let (mut out, mut files) = (Vec::new(), HashMap::new());
                for (id, e) in g.entries.all()?.iter().filter(|(id, e)| !e.deleted && !e.pointer && (g.fresh_all || g.fresh.contains(*id))) {
                    if let Record::Version(v) = g.read_record_in(e.segment_no, e.offset, &self.ctx, &mut files)? {
                        if v.embedding.spec() == self.ctx.embed {
                            out.push((*id, e.segment_no, e.offset, v.embedding.to_f32()));
                        }
                    }
                }
                out
            };
            for (id, seg, off, x) in mine {
                let Some(pc) = second_of(no, &x) else { continue };
                let has = self.cluster(pc).is_some_and(|p| {
                    let pg = p.read().unwrap();
                    pg.entries.get(&id).ok().flatten().filter(|e| !e.deleted && e.pointer).is_some_and(|e| {
                        matches!(pg.read_record(e.segment_no, e.offset, &self.ctx), Ok(Record::Small(SmallRecord { body: SmallBody::Pointer { home_cluster, .. }, .. })) if home_cluster == no)
                    })
                });
                if !has {
                    adds.push((pc, Planned::Add { id, home: no, seg, off }));
                }
            }
            Ok((seen, retires, adds))
        };
        let threads = thread::available_parallelism().map_or(4, |n| n.get()).min(clusters.len().max(1));
        let mut parts: Vec<Option<Part>> = (0..clusters.len()).map(|_| None).collect();
        let done: Vec<Result<Vec<(usize, Part)>>> = thread::scope(|sc| {
            let hs: Vec<_> = (0..threads).map(|t| { let (one, clusters) = (&one, &clusters); sc.spawn(move || (t..clusters.len()).step_by(threads).map(|i| one(&clusters[i]).map(|p| (i, p))).collect()) }).collect();
            hs.into_iter().map(|h| h.join().expect("a pointer plan thread panicked")).collect()
        });
        for d in done {
            for (i, p) in d? {
                parts[i] = Some(p);
            }
        }
        let (mut seen, mut retires, mut adds) = (Vec::new(), Vec::new(), Vec::new());
        for (s, r, a) in parts.into_iter().flatten() {
            seen.extend(s);
            retires.extend(r);
            adds.extend(a);
        }
        // retires first: a pointer that changes home is retired, then added again
        let mut changes = retires;
        changes.extend(adds);
        changes.sort_by_key(|c| c.0); // stable: each cluster's changes keep their order
        Ok(PointerPlan { changes, seen })
    }


    /// Appends a pointer plan and syncs it, one cluster per pause of the writers, then clears the
    /// marks it checked; a memory written since keeps its mark for the next sleep.
    fn apply_pointers(&self, plan: PointerPlan, txs: &[Sender<Job>]) -> Result<(usize, usize)> {
        let (mut added, mut retired, mut files) = (0, 0, Vec::new());
        for group in plan.changes.chunk_by(|a, b| a.0 == b.0) {
            let pc = group[0].0;
            let _paused = pause_shards(self, txs);
            let Some(c) = self.cluster(pc) else { continue };
            // bare only where this sleep's save writes the vectors file: a bare pointer is too small
            // to bring a rewrite on, and one left in a tail costs recall a read of its home
            let bare = c.read().unwrap().cache_due(self.manifest.segments.cache_rewrite_share);
            for (_, change) in group {
                let rec = match *change {
                    Planned::Retire { id } => {
                        retired += 1;
                        Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: id, time: now_micros(), body: SmallBody::Tombstone { pointer_only: true } })
                    }
                    Planned::Add { id, home, seg, off } => {
                        // moved or rewritten since the plan read it: the next sleep repairs it (Write, step 6)
                        let Some(Record::Version(v)) = self.cluster(home).and_then(|h| h.read().unwrap().read_record(seg, off, &self.ctx).ok()) else { continue };
                        if v.memory_id != id || v.embedding.spec() != self.ctx.embed {
                            continue;
                        }
                        added += 1;
                        Record::Small(SmallRecord { source_kind: 4, trust: 3, memory_id: id, time: 0, body: SmallBody::Pointer { home_cluster: home, embedding: (!bare).then_some(v.embedding) } })
                    }
                };
                self.append(pc, &rec)?;
            }
            files.extend(self.cluster(pc).and_then(|c| c.read().unwrap().open.as_ref().map(|s| s.file.clone())));
        }
        // durable together, before the marks clear: a crash before this leaves no checked.vv, so the
        // next sleep checks every memory and adds back any pointer lost
        durable_sync_all(&files.iter().map(|f| &**f).collect::<Vec<_>>())?;
        let _paused = pause_shards(self, txs);
        let cl = &self.manifest.clusters;
        let mut checked = CheckedFile { boundary_margin: cl.boundary_margin, spill_weight: cl.spill_weight.unwrap_or(f64::NAN), ..Default::default() };
        for (no, all, ids, upto) in plan.seen {
            if let Some(c) = self.cluster(no) {
                let mut g = c.write().unwrap();
                g.fresh_all &= !all;
                g.fresh.retain(|id| !ids.contains(id));
                g.checked_upto = Some(upto);
                checked.clusters.insert(no, upto);
            }
        }
        // so the first sleep after an open checks only what came since, not every memory
        self.ctx.replace_cache(&self.root.join("checked.vv"), checked.encode(self.ctx.store_id))?;
        Ok((added, retired))
    }

    /// Seals the open segment: if it has reached seal_bytes, or (`only_if_full` false) if it holds
    /// any record. The footer's fsync runs outside the lock.
    fn seal_open(&self, c: &Shared, only_if_full: bool) {
        let s = {
            let mut g = c.write().unwrap();
            let due = g.open.as_ref().is_some_and(|s| if only_if_full { s.len >= self.ctx.seal_bytes } else { s.len > SEGMENT_HEADER_LEN as u64 });
            if due { g.open.take() } else { None }
        };
        if let Some(s) = s {
            if seal(&s, &self.ctx).is_err() {
                // keep it open so no newer segment follows an unsealed one; the next append retries
                c.write().unwrap().open = Some(s);
            }
        }
    }

    /// Writes changed indexes and the centroids file. Segments must already be durable.
    /// With `txs` (a sleep, writers running), the writers pause once per cluster rewritten and
    /// once for the store-wide files, never for the whole run; without (open, close), they aren't running.
    fn write_caches(&self, txs: Option<&[Sender<Job>]>) -> Result<()> {
        // they may cover records recovery will roll back
        if self.needs_recovery.load(Ordering::SeqCst) {
            return Ok(());
        }
        // Only once the new data is worth a rewrite
        let share = self.manifest.segments.cache_rewrite_share;
        let clusters = self.clusters.read().unwrap();
        let loc_saved = self.locator_saved.lock().unwrap().clone();
        // the store-wide cap: the share rule alone lets a store that grows a little
        // everywhere keep every new record's index entry and terms in RAM, replayed at each open
        let forced: BTreeSet<u32> = {
            let mut left: Vec<(f64, u64, u32)> = Vec::new(); // (share of new data, new bytes, cluster)
            for c in clusters.values() {
                let c = c.read().unwrap();
                if let Some((cov, ..)) = c.saved {
                    let (after, total) = c.bytes_after(cov);
                    if after > 0 && (after as f64) < share * total as f64 {
                        left.push((after as f64 / total.max(1) as f64, after, c.no));
                    }
                }
            }
            let cap = self.manifest.segments.cache_unsaved_mb.saturating_mul(1 << 20);
            let mut sum: u64 = left.iter().map(|x| x.1).sum();
            let mut out = BTreeSet::new();
            if sum > cap {
                left.sort_by(|a, b| b.0.total_cmp(&a.0));
                for (_, after, no) in left {
                    if sum <= cap / 2 {
                        break;
                    }
                    out.insert(no);
                    sum -= after;
                }
            }
            out
        };
        let (mut entries, mut any, mut loc_after, mut loc_total, mut written) = (Vec::new(), false, 0u64, 0u64, Vec::new());
        for c in clusters.values() {
            let _paused = txs.map(|t| pause_shards(self, t));
            let mut c = c.write().unwrap();
            let rewrite = c.terms_failed.swap(false, Ordering::Relaxed) || forced.contains(&c.no) || c.cache_due(share);
            if rewrite {
                let no = c.no;
                // the home's lock while this one's is held: never the same cluster's
                // each home's index and segments opened once for all its pointers here
                let home_embs = |asked: &[(u32, Id)]| -> Vec<Option<Embedding>> {
                    let mut out = vec![None; asked.len()];
                    let mut by_home: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
                    for (i, (h, _)) in asked.iter().enumerate() {
                        by_home.entry(*h).or_default().push(i);
                    }
                    for (home, is) in by_home {
                        let Some(h) = clusters.get(&home).filter(|_| home != no) else { continue }; // the map already locked above
                        let g = h.read().unwrap();
                        let ids: Vec<Id> = is.iter().map(|i| asked[*i].1).collect();
                        let Ok(es) = g.entries.get_many(&ids) else { continue };
                        let mut files = HashMap::new();
                        for (i, e) in is.into_iter().zip(es) {
                            let Some(e) = e.filter(|e| !e.deleted && !e.pointer) else { continue };
                            if let Ok(Record::Version(v)) = g.read_record_in(e.segment_no, e.offset, &self.ctx, &mut files) {
                                out[i] = Some(v.embedding);
                            }
                        }
                    }
                    out
                };
                let (vectors, terms) = c.cache_files(&self.ctx, &home_embs)?;
                let all = c.entries.all()?;
                let index = IndexFile { cluster_no: c.no, covered_through: c.index.covered_through, entries: all, terms: Default::default() };
                let id = self.ctx.store_id;
                // the three sections in one atomic replace
                let joined = CacheHeader::join(c.no, &index.encode(id), &vectors.encode(id), &terms.encode(id), id);
                // flushed together below: until then a power cut can leave one torn, its checksum
                // fails, and open reads that cluster's segments instead
                self.ctx.replace_cache_unflushed(&c.cache_path(), joined)?;
                written.push(c.cache_path());
                for old in ["index.vv", "vectors.vv", "terms.vv"] {
                    let _ = fs::remove_file(c.dir.join(old)); // a store from before cache.vv
                }
                let path = c.cache_path();
                c.entries.saved(path, id, self.ctx.keys.clone()); // RAM keeps none of them now
                c.index.terms.clear(); // in the terms file now
                (c.saved, c.caches_stale, c.index_dirty) = (Some((c.index.covered_through, c.live, c.centroid.clone())), false, false);
                any = true;
            }
            // the centroid as saved with the index, so catching up on open adds the rest once
            let (_, live, cen) = c.saved.as_ref().unwrap();
            let centroid = stored_centroid(cen, &self.ctx);
            entries.push(CentroidEntry { cluster_no: c.no, live_records: *live, centroid });
            let (after, total) = c.bytes_after(loc_saved.as_ref().and_then(|m| m.get(&c.no)).copied().unwrap_or((0, 0)));
            (loc_after, loc_total) = (loc_after + after, loc_total + total);
        }
        // durable before centroids.vv, which holds the centroids as saved with them
        if !written.is_empty() {
            let mut paths: Vec<&Path> = written.iter().map(|p| p.as_path()).collect();
            paths.extend(written.iter().filter_map(|p| p.parent()));
            paths.push(&self.ctx.tmp);
            let files = paths.iter().map(File::open).collect::<std::io::Result<Vec<_>>>()?;
            durable_sync_all(&files.iter().collect::<Vec<_>>())?;
        }
        let nos: BTreeSet<u32> = clusters.keys().copied().collect();
        // the store-wide files: a pause makes every append durable first, so none covers a record a crash could lose
        let _paused = txs.map(|t| pause_shards(self, t));
        let mut saved_nos = self.centroids_saved.lock().unwrap();
        if any || saved_nos.as_ref() != Some(&nos) {
            let file = CentroidsFile { model_hash: self.manifest.model_hash(), spec: self.ctx.embed, clusters: entries };
            self.ctx.replace_cache_if_changed(&self.root.join("centroids.vv"), file.encode(self.ctx.store_id))?;
            *saved_nos = Some(nos);
        }
        if loc_saved.is_none() || loc_after as f64 >= share * loc_total as f64 {
            // a row failed to read while noting: rebuilt from the records, not merged
            let failed = self.locator.read().unwrap().places_failed;
            let fresh = if failed { Some(crate::locator::rebuild(&self.root, &clusters, &self.ctx)?) } else { None };
            let mut l = self.locator.write().unwrap();
            if let Some(f) = fresh {
                *l = f; // shortcut: records noted between the rebuild and here are back at the next open; rare (a failed read)
            }
            // places.vv and words.vv first, so neither is older than the locator beside them
            let merge = |l: &LocatorFile| -> Result<(PlacesFile, WordsFile)> { Ok((crate::locator::all_places(l)?, WordsFile { words: crate::locator::all_words(&self.root, self.ctx.store_id, self.ctx.keys(), l)? })) };
            let (places, words) = match merge(&l) {
                Ok(m) => m,
                // a damaged row or list, found only now that open checks headers alone
                Err(_) => {
                    drop(l); // rebuilt outside the lock, as for a failed row above
                    let f = crate::locator::rebuild(&self.root, &clusters, &self.ctx)?;
                    l = self.locator.write().unwrap();
                    *l = f;
                    merge(&l)?
                }
            };
            self.ctx.replace_cache(&self.root.join("places.vv"), places.encode(self.ctx.store_id))?;
            self.ctx.replace_cache(&self.root.join("words.vv"), words.encode(self.ctx.store_id))?;
            let (noted, rows) = (std::mem::take(&mut l.terms), std::mem::take(&mut l.memories));
            if let Err(e) = self.ctx.replace_cache(&self.root.join("locator.vv"), l.encode(self.ctx.store_id)) {
                (l.terms, l.memories) = (noted, rows); // still in RAM; the files hold them too, which is harmless
                return Err(e.into());
            }
            l.words_all = false;
            l.places = Some((self.root.join("places.vv"), self.ctx.store_id, self.ctx.keys.clone()));
            l.places_last = places.memories.last_key_value().map(|(id, _)| *id).unwrap_or_default();
            *self.locator_saved.lock().unwrap() = Some(l.covered.clone());
        }
        let focus = encode_focus(&self.focus.lock().unwrap(), self.ctx.store_id);
        self.ctx.replace_cache_if_changed(&self.root.join("focus.vv"), focus)?;
        Ok(())
    }
}


pub(crate) enum Job {
    Append(u32, Record, Option<Sender<Result<(u32, u64)>>>),
    /// cluster, new version, position of the version it replaces
    Rewrite(u32, Record, (u32, u64), Sender<Result<(u32, u64)>>),
    Flush(Sender<Result<()>>),
    /// One use of a memory (recall returned it): counted at once, written later in a batch.
    Use(u32, Id, i64),
    /// Commit, report parked, then wait until the resume side is dropped.
    Pause(Sender<()>, Receiver<()>),
    /// Someone blocks on a waiting append: commit as soon as the group-commit rate allows.
    Hurry,
}

/// Resolves once an append is durable, after its group commit, to (segment_no, offset).
#[must_use = "an append is only known to be durable once its Pending resolves"]
pub struct Pending(Receiver<Result<(u32, u64)>>, std::sync::Weak<Sender<Job>>);

impl Pending {
    pub fn wait(self) -> Result<(u32, u64)> {
        match self.0.try_recv() {
            Ok(r) => return r,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return Err(Error::Closed),
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
        // weak, so an unresolved Pending never keeps a closed store's shard alive
        if let Some(tx) = self.1.upgrade() {
            let _ = tx.send(Job::Hurry);
        }
        self.0.recv().unwrap_or(Err(Error::Closed))
    }
}

/// Makes the shard's dirty segments durable, then answers everyone waiting on them.
/// A caller waiting for its append to be durable, and where the record went.
type Waiter = (Sender<Result<(u32, u64)>>, (u32, u64));

fn commit(inner: &Inner, dirty: &mut BTreeSet<u32>, waiting: &mut Vec<Waiter>) -> Result<()> {
    // every dirty open segment in one durable_sync_all: one drive flush on macOS, not one each
    let open: Vec<_> = std::mem::take(dirty)
        .into_iter()
        .filter_map(|no| inner.cluster(no))
        .filter_map(|c| c.read().unwrap().open.as_ref().map(|s| (s.file.clone(), s.synced.clone(), s.len)))
        .filter(|(_, synced, len)| synced.load(Ordering::Acquire) < *len)
        .collect();
    let res = durable_sync_all(&open.iter().map(|(f, ..)| &**f).collect::<Vec<&File>>());
    if res.is_ok() {
        for (_, synced, len) in &open {
            synced.fetch_max(*len, Ordering::AcqRel);
        }
    }
    for (done, pos) in waiting.drain(..) {
        let _ = done.send(match &res {
            Ok(()) => Ok(pos),
            Err(e) => Err(Error::Io(std::io::Error::new(e.kind(), e.to_string()))),
        });
    }
    res.map_err(Error::Io)
}

/// One shard thread: appends at once (readers see the record), acknowledges after the group commit.
fn shard_loop(inner: Arc<Inner>, rx: Receiver<Job>) {
    let group = Duration::from_millis(inner.manifest.durability.group_commit_ms);
    let (mut dirty, mut waiting, mut deadline) = (BTreeSet::new(), Vec::new(), None::<Instant>);
    // a waited-on write is queued: take what is already queued, then commit at once
    let mut hurry = false;
    // Clusters with only unacknowledged appends (access records). They may be lost in a crash, so
    // they wait for the next commit of their cluster or a flush rather than costing an fsync each.
    let mut lazy = BTreeSet::new();
    // uses counted in the index but not yet written
    let mut uses: BTreeMap<u32, IdMap<(u32, [i64; 3])>> = BTreeMap::new();
    let mut held = 0usize;
    loop {
        let job = match (hurry, deadline) {
            (true, _) => rx.try_recv().map_err(|e| match e {
                TryRecvError::Empty => RecvTimeoutError::Timeout,
                TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
            }),
            (false, None) => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            (false, Some(d)) => rx.recv_timeout(d.saturating_duration_since(Instant::now())),
        };
        match job {
            Ok(Job::Append(no, rec, done)) => {
                match inner.append(no, &rec) {
                    Ok(pos) => match done {
                        Some(d) => {
                            dirty.insert(no);
                            waiting.push((d, pos));
                            deadline.get_or_insert_with(|| Instant::now() + group);
                        }
                        None => {
                            lazy.insert(no);
                        }
                    },
                    Err(Error::NoSuchCluster(_)) if inner.forward(rec, &done) => {}
                    Err(e) => {
                        if let Some(d) = done {
                            let _ = d.send(Err(e));
                        }
                    }
                }
                // a steady stream of appends must not postpone the commit
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    let _ = commit(&inner, &mut dirty, &mut waiting);
                    deadline = None;
                }
            }
            Ok(Job::Use(no, id, time)) => {
                if let Some(c) = inner.cluster(no) {
                    let _ = c.write().unwrap().add_uses(id, time, 1); // uses MAY be lost
                }
                let m = uses.entry(no).or_default();
                let u = m.entry(id).or_insert_with(|| {
                    held += 1;
                    (0, [0; 3])
                });
                note_use(u, time);
                if held > 4096 {
                    inner.write_uses(&mut uses, &mut lazy);
                    held = 0;
                }
            }
            Ok(Job::Rewrite(no, rec, old, done)) => {
                // a rewrite copies the access state into its record: write the uses first, or a
                // catch-up after a crash would count them twice
                inner.write_uses(&mut uses, &mut lazy);
                held = 0;
                let _ = done.send(inner.rewrite(no, &rec, old));
            }
            Ok(Job::Flush(done)) => {
                inner.write_uses(&mut uses, &mut lazy);
                held = 0;
                dirty.append(&mut lazy);
                let _ = done.send(commit(&inner, &mut dirty, &mut waiting));
                deadline = None;
            }
            Ok(Job::Pause(parked, resume)) => {
                inner.write_uses(&mut uses, &mut lazy);
                held = 0;
                dirty.append(&mut lazy);
                let _ = commit(&inner, &mut dirty, &mut waiting);
                deadline = None;
                let _ = parked.send(());
                let _ = resume.recv();
            }
            // queued behind the appends it waits for, so a batch's are all in this commit, with
            // every other writer's queued meanwhile: concurrent writers share one sync
            Ok(Job::Hurry) if !waiting.is_empty() => hurry = true,
            Ok(Job::Hurry) => {}
            Err(RecvTimeoutError::Timeout) => {
                let _ = commit(&inner, &mut dirty, &mut waiting);
                (deadline, hurry) = (None, false);
            }
            Err(RecvTimeoutError::Disconnected) => {
                inner.write_uses(&mut uses, &mut lazy);
                dirty.append(&mut lazy);
                let _ = commit(&inner, &mut dirty, &mut waiting);
                return;
            }
        }
    }
}

/// Parks every shard writer, so the caller is the store's only writer until the guard drops.
/// Appends queue meanwhile; recall keeps running.
pub(crate) fn pause_shards<'a>(inner: &'a Inner, txs: &[Sender<Job>]) -> Paused<'a> {
    // One pause at a time: two would each park some shards and wait forever for the rest.
    let one = inner.maintaining.lock().unwrap();
    let (mut parked, mut resume) = (Vec::new(), Vec::new());
    for tx in txs {
        let (p_tx, p_rx) = channel();
        let (r_tx, r_rx) = channel();
        let _ = tx.send(Job::Pause(p_tx, r_rx));
        parked.push(p_rx);
        resume.push(r_tx);
    }
    for p in parked {
        let _ = p.recv();
    }
    Paused(resume, one)
}

/// While alive, every shard writer is parked; dropping it lets them run again (the senders drop
/// first, then the lock).
#[allow(dead_code)]
pub(crate) struct Paused<'a>(pub(crate) Vec<Sender<()>>, pub(crate) std::sync::MutexGuard<'a, ()>);

pub struct Store {
    pub(crate) inner: Arc<Inner>,
    shards: Vec<(Arc<Sender<Job>>, JoinHandle<()>)>,
    /// The owner's inbox drain thread and the sender that stops it.
    drain: Option<(Sender<()>, JoinHandle<()>)>,
    /// The owner's lock on `OWNER`; a guest holds its inbox's lock instead.
    _lock: Option<File>,
}

/// The `OWNER` lock if no other program holds it.
impl Store {
    /// Changes one setting of a store no program has open: `key` is a dotted path into
    /// `MANIFEST` (`cost.input_per_million_tokens`, `cache.tools.search`), `value` JSON, or a plain
    /// string. The store's identity (format, id, creation time, embedding model) can't be set here:
    /// changing the model has its own path (`change_model`). The new manifest is checked whole
    /// before it replaces the old one. Holds the owner lock throughout, so no program opens the
    /// store meanwhile.
    pub fn set_setting(root: &Path, key: &str, value: &str) -> Result<(), Error> {
        let _lock = owner_lock(root)?.ok_or(Error::Locked)?;
        let parts: Vec<&str> = key.split('.').collect();
        if parts.iter().any(|p| p.is_empty()) || matches!(parts[0], "format" | "format_major" | "format_minor" | "store_id" | "created_at" | "embedding" | "encryption") {
            return Err(Error::BadInput("not a setting that can be changed here"));
        }
        let mut v = serde_json::to_value(Manifest::load(root).map_err(Error::Manifest)?).map_err(|e| Error::Manifest(e.to_string()))?;
        let new: serde_json::Value = serde_json::from_str(value).unwrap_or_else(|_| serde_json::Value::String(value.into()));
        let mut at = &mut v;
        for p in &parts[..parts.len() - 1] {
            at = at.as_object_mut().ok_or(Error::BadInput("that path goes through a value, not a group"))?.entry(p.to_string()).or_insert_with(|| serde_json::json!({}));
        }
        at.as_object_mut().ok_or(Error::BadInput("that path goes through a value, not a group"))?.insert(parts[parts.len() - 1].into(), new);
        let m: Manifest = serde_json::from_value(v).map_err(|e| Error::Manifest(format!("not a valid setting: {e}")))?;
        // a key the manifest doesn't know would be dropped silently on save: refuse it instead
        let back = serde_json::to_value(&m).map_err(|e| Error::Manifest(e.to_string()))?;
        if parts.iter().try_fold(&back, |x, p| x.get(*p)).is_none() {
            return Err(Error::BadInput("no such setting"));
        }
        m.save(root)?;
        Ok(())
    }
}

pub(crate) fn owner_lock(root: &Path) -> Result<Option<File>, Error> {
    // checked first, so opening some other folder leaves no OWNER file and keeps its modes
    if !root.join("MANIFEST").exists() && !root.join("MANIFEST.bak").exists() {
        return Err(Error::Manifest(format!("{} is not a Varvo store: it has no MANIFEST", root.display())));
    }
    let f = OpenOptions::new().create(true).truncate(false).write(true).open(root.join("OWNER"))?;
    Ok(try_lock(&f)?.then_some(f))
}

/// Under the hidden `test-encrypt` feature, every store a test creates is encrypted with this
/// fixed key, and opens with it when no key is given, so the whole suite runs against encrypted
/// stores. Never for real use.
// shortcut: a fixed test key, never a real one; replaced when stores take a key from the caller
pub(crate) fn test_secret() -> Option<crate::crypto::Secret<'static>> {
    #[cfg(feature = "test-encrypt")]
    {
        const KEY: [u8; 32] = [0x5a; 32];
        Some(crate::crypto::Secret::External(&KEY))
    }
    #[cfg(not(feature = "test-encrypt"))]
    None
}

/// A store's keys as the test feature makes them, for tests that read its files directly; none
/// for a plain store, or without the feature.
#[doc(hidden)]
pub fn test_keys(m: &Manifest) -> Option<Arc<crate::crypto::Keys>> {
    let enc = m.encryption.as_ref()?;
    crate::crypto::Keys::open(m.store_id(), &test_secret()?, enc).ok().map(Arc::new)
}

/// The keys that open the store at `root`, for tools that read its files directly (`varvo
/// verify`): none for a plain store; `KeyNeeded` or `WrongKey` as for an open.
#[doc(hidden)]
pub fn unlock_keys(root: &Path, key: Option<crate::Key>) -> Result<Option<Arc<crate::crypto::Keys>>, Error> {
    unlock(&Manifest::load(root).map_err(Error::Manifest)?, None, key.as_ref())
}

/// A cache file's plain bytes, opened with `keys` if it is encrypted.
#[doc(hidden)]
pub fn read_cache_with(path: &Path, keys: Option<&crate::crypto::Keys>) -> std::io::Result<Vec<u8>> {
    crate::cachefile::read(path, keys)
}

/// A cache file's plain bytes, for tests that read one directly: opened with the test key of
/// the store above it if it is encrypted.
#[doc(hidden)]
pub fn test_read_cache(path: &Path) -> std::io::Result<Vec<u8>> {
    let root = path.ancestors().skip(1).find(|d| d.join("MANIFEST").exists()).ok_or(std::io::ErrorKind::NotFound)?;
    let m = Manifest::load(root).map_err(|e| std::io::Error::other(e.to_string()))?;
    crate::cachefile::read(path, test_keys(&m).as_deref())
}

/// Writes a cache file's plain bytes as the store would: sealed with the test key of the store
/// above it if it is encrypted (a plain cache file there is refused).
#[doc(hidden)]
pub fn test_write_cache(path: &Path, plain: Vec<u8>) -> std::io::Result<()> {
    let root = path.ancestors().skip(1).find(|d| d.join("MANIFEST").exists()).ok_or(std::io::ErrorKind::NotFound)?;
    let m = Manifest::load(root).map_err(|e| std::io::Error::other(e.to_string()))?;
    fs::write(path, crate::cachefile::seal(path, plain, test_keys(&m).as_deref()))
}

/// The keys that open the store `m` describes: `have`, already opened (a guest taking over), or
/// unwrapped from `key`. Refused without one for an encrypted store, or with one for a plain store.
fn unlock(m: &Manifest, have: Option<Arc<crate::crypto::Keys>>, key: Option<&crate::Key>) -> Result<Option<Arc<crate::crypto::Keys>>, Error> {
    let Some(enc) = &m.encryption else {
        return if key.is_some() { Err(Error::BadInput("that store is not encrypted")) } else { Ok(None) };
    };
    if have.is_some() {
        return Ok(have);
    }
    let secret = match key {
        Some(k) => k.secret(),
        None => test_secret().ok_or(Error::KeyNeeded)?,
    };
    match crate::crypto::Keys::open(m.store_id(), &secret, enc) {
        Ok(k) => {
            k.pages.set_cap((m.recall.decrypted_pages_mb as usize).saturating_mul(1 << 20));
            Ok(Some(Arc::new(k)))
        }
        Err(crate::crypto::CryptoError::WrongKey) => Err(Error::WrongKey),
        Err(e) => Err(Error::Manifest(format!("encryption: {e:?}"))),
    }
}

fn load_manifest(root: &Path, have: Option<Arc<crate::crypto::Keys>>, key: Option<&crate::Key>) -> Result<(Manifest, Ctx), Error> {
    let manifest = Manifest::load(root).map_err(Error::Manifest)?;
    if !manifest.writable() {
        return Err(Error::Manifest("store has a newer minor version".into()));
    }
    let ctx = Ctx {
        store_id: manifest.store_id(),
        embed: manifest.embed_spec(),
        max_record: manifest.segments.max_record_bytes as usize,
        seal_bytes: manifest.segments.seal_bytes,
        tmp: root.join("tmp"),
        rotation: manifest.embedding.rotation.map(|seed| Rotation::new(seed, manifest.embedding.dims as usize)),
        keys: unlock(&manifest, have, key)?,
        cold: RwLock::new(crate::cold::default()),
        vector_bits: if manifest.recall.vector_bits == 4 { 4 } else { 8 },
        rescore: manifest.recall.rescore as usize,
    };
    Ok((manifest, ctx))
}

/// Records to append to one cluster, the raw versions they replace, and where those were.
type Parts = (Vec<Record>, Vec<u8>, Vec<ArchivedVersion>);

/// (clusters, locator, focus, clock, a cache needs writing, what `locator.vv` covers if it was read)
type Loaded = (BTreeMap<u32, Cluster>, LocatorFile, Vec<FocusEntry>, Clock, bool, Option<BTreeMap<u32, (u32, u64)>>);

/// Every cluster, the locator, focus and the clock, from the files; `writable` is false for a
/// guest, which changes nothing on disk. The flag returned says whether a cache needs writing.
pub(crate) fn load(root: &Path, manifest: &Manifest, ctx: &Ctx, writable: bool) -> Result<Loaded, Error> {
    let mut centroids: BTreeMap<u32, (u32, Vec<f32>)> = crate::cachefile::read(&root.join("centroids.vv"), ctx.keys())
        .ok()
        .and_then(|b| CentroidsFile::decode(&b, ctx.store_id).ok())
        .filter(|f| f.model_hash == manifest.model_hash() && f.spec == ctx.embed)
        .map(|f| f.clusters.into_iter().map(|e| (e.cluster_no, (e.live_records, e.centroid.to_f32()))).collect())
        .unwrap_or_default();
    // a store from before session terms: its caches lack them, so they go and are rebuilt from the
    // records; the locator last, so a crash part-way does this again on the next open
    let old_sessions = crate::cachefile::read(&root.join("locator.vv"), ctx.keys()).ok().and_then(|b| LocatorFile::decode(&b, ctx.store_id).ok()).is_some_and(|l| !l.sessions.is_empty());
    if writable && old_sessions {
        for e in fs::read_dir(root.join("clusters"))?.flatten() {
            if fs::remove_file(e.path().join("cache.vv")).is_ok() {
                crate::os_io::sync_dir(&e.path())?;
            }
        }
        for f in ["words.vv", "places.vv", "locator.vv"] {
            let _ = fs::remove_file(root.join(f));
        }
        crate::os_io::sync_dir(root)?;
    }
    let mut todo = Vec::new();
    let mut centroids_complete = true;
    for e in fs::read_dir(root.join("clusters"))? {
        let e = e?;
        if let Some(no) = e.file_name().to_str().and_then(|n| parse_name(n, "c", "")) {
            let cen = centroids.remove(&no);
            centroids_complete &= cen.is_some();
            todo.push((no, e.path(), cen));
        }
    }
    // each cluster opens from its own folder only, so several at once: a cold disk serves their
    // small reads in parallel (221k memories, 440 clusters: 1.0 s one by one)
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
    let mut parts: Vec<Vec<_>> = (0..threads).map(|_| Vec::new()).collect();
    for (i, t) in todo.into_iter().enumerate() {
        parts[i % threads].push(t);
    }
    let opened: Vec<Result<Vec<(u32, Cluster)>, Error>> = std::thread::scope(|s| {
        let hs: Vec<_> = parts.into_iter().map(|part| s.spawn(move || part.into_iter().map(|(no, dir, cen)| Cluster::open(no, dir, ctx, cen, writable).map(|c| (no, c))).collect())).collect();
        hs.into_iter().map(|h| h.join().expect("a cluster open panicked")).collect()
    });
    let mut clusters = BTreeMap::new();
    for part in opened {
        clusters.extend(part?);
    }
    centroids_complete &= centroids.is_empty();
    // a cluster checked up to a point it still has needs checking only from there
    let cl = &manifest.clusters;
    let checked = if writable { crate::cachefile::read(&root.join("checked.vv"), ctx.keys()).ok().and_then(|b| CheckedFile::decode(&b, ctx.store_id).ok()) } else { None };
    // checked under other pointer settings: every memory is checked again
    let checked = checked.filter(|f| f.boundary_margin.to_bits() == cl.boundary_margin.to_bits() && f.spill_weight.to_bits() == cl.spill_weight.unwrap_or(f64::NAN).to_bits());
    for (no, (seg, off)) in checked.map(|f| f.clusters).unwrap_or_default() {
        if let Some(c) = clusters.get_mut(&no).filter(|c| seg == 0 || c.segments.contains(&seg)) {
            c.fresh = c.entries.all()?.iter().filter(|(_, e)| !e.deleted && !e.pointer && (e.segment_no, e.offset) >= (seg, off)).map(|(id, _)| *id).collect();
            (c.fresh_all, c.checked_upto) = (false, Some((seg, off)));
        }
    }
    let dirty = !centroids_complete || clusters.values().any(|c| c.index_dirty);
    let (locator, located, on_file) = crate::locator::open(root, ctx.store_id, &clusters, ctx)?;
    // losing the focus file never loses pinned memories
    let mut focus = crate::cachefile::read(&root.join("focus.vv"), ctx.keys()).ok().and_then(|b| decode_focus(&b, ctx.store_id).ok()).unwrap_or_default();
    // one cluster's index at a time, so RAM never holds the whole store's
    let mut newest = 0;
    for c in clusters.values() {
        let entries = c.entries.all()?;
        for (id, _) in entries.iter().filter(|(_, e)| !e.deleted && !e.pointer && e.class == CLASS_PINNED) {
            if !focus.iter().any(|f| f.memory_id == *id) {
                focus.push(FocusEntry { memory_id: *id, added_at: 0, pinned_until: i64::MAX });
            }
        }
        // The clock file is written only on close; after a crash, no record may be newer than the clock.
        newest = entries.values().map(|e| e.first_seen.max(e.last_access[0])).fold(newest, i64::max);
    }
    let saved = crate::cachefile::read(&root.join("clock.vv"), ctx.keys()).ok().and_then(|b| ClockFile::decode(&b, ctx.store_id).ok());
    let now = now_micros();
    let mut clock = Clock {
        agent_time: saved.map_or(0, |c| c.agent_time).max(newest).max(1), // zero means "no access" in headers
        last_wall_time: saved.map_or(now, |c| c.last_wall_time),
        idle_cap: manifest.strength.idle_cap_seconds as i64 * 1_000_000,
    };
    clock.tick(now);
    Ok((clusters, locator, focus, clock, dirty || located, on_file))
}

impl Store {
    /// Creates an empty store (mode 0700) and opens it.
    pub fn create(root: &Path, manifest: &Manifest) -> Result<Self, Error> {
        Store::create_with(root, manifest, None)
    }

    /// Creates an empty encrypted store and opens it: every file it
    /// writes is sealed with a new data key, which `key` wraps. Without that key, the store can't
    /// be opened again: keep it safe.
    pub fn create_encrypted(root: &Path, manifest: &Manifest, key: crate::Key) -> Result<Self, Error> {
        Store::create_with(root, manifest, Some(key))
    }

    fn create_with(root: &Path, manifest: &Manifest, key: Option<crate::Key>) -> Result<Self, Error> {
        if root.exists() && fs::read_dir(root)?.next().is_some() {
            return Err(Error::Exists);
        }
        if manifest.segments.max_record_bytes as usize > ARCHIVE_BLOCK_MAX {
            return Err(Error::BadInput("max_record_bytes above 64 MiB: a record must fit one archive block"));
        }
        let mut manifest = manifest.clone();
        if manifest.encryption.is_some() {
            return Err(Error::BadInput("a new store's encryption comes from create_encrypted, not the manifest"));
        }
        let (secret, kdf) = match &key {
            Some(k) => (Some(k.secret()), k.kdf()),
            None => (test_secret(), crate::crypto::Kdf::External { key_id: "test".into() }),
        };
        let mut keys = None;
        if let Some(secret) = secret {
            let (k, enc) = crate::crypto::Keys::create(manifest.store_id(), &secret, kdf).map_err(|e| Error::Manifest(format!("encryption: {e:?}")))?;
            k.pages.set_cap((manifest.recall.decrypted_pages_mb as usize).saturating_mul(1 << 20));
            (manifest.encryption, manifest.format_minor, keys) = (Some(enc), manifest.format_minor.max(2), Some(Arc::new(k)));
        }
        let manifest = &manifest;
        fs::DirBuilder::new().recursive(true).mode(0o700).create(root)?;
        fs::set_permissions(root, fs::Permissions::from_mode(0o700))?;
        for d in ["clusters", "archive", "journal", "tmp", "inbox"] {
            fs::create_dir(root.join(d))?;
        }
        manifest.save(root)?;
        sync_dir(root)?;
        let lock = owner_lock(root)?.ok_or(Error::Locked)?;
        Store::open_owner(root, lock, keys, None) // the keys just made: no second stretch of the passphrase
    }

    /// Opens a store as its owner and runs recovery: clean `tmp/`, recover open segments, rebuild
    /// missing caches, restore the agent clock. Then starts one writer thread per shard and the
    /// inbox drain. `Locked` if another program owns the store; use [`Store::join`] to share it.
    pub fn open(root: &Path) -> Result<Self, Error> {
        let lock = owner_lock(root)?.ok_or(Error::Locked)?;
        Store::open_owner(root, lock, None, None)
    }

    /// [`Store::open`] for an encrypted store, with its passphrase or outside key. `WrongKey` if
    /// it doesn't open the store.
    pub fn open_with_key(root: &Path, key: crate::Key) -> Result<Self, Error> {
        let lock = owner_lock(root)?.ok_or(Error::Locked)?;
        Store::open_owner(root, lock, None, Some(&key))
    }

    /// [`Store::join`] for an encrypted store, with its passphrase or outside key.
    pub fn join_with_key(root: &Path, key: crate::Key) -> Result<Self, Error> {
        Store::join_as(root, Some(&key))
    }

    /// Opens the store again as its owner, with the keys it already held.
    pub(crate) fn reopen(root: &Path, keys: Option<Arc<crate::crypto::Keys>>) -> Result<Self, Error> {
        let lock = owner_lock(root)?.ok_or(Error::Locked)?;
        Store::open_owner(root, lock, keys, None)
    }

    /// Wraps an encrypted store's data key with a new passphrase or outside key. The store
    /// must be closed, like for [`Store::set_setting`]; no file but `MANIFEST` and its copy changes. `WrongKey` if `old` doesn't open it.
    pub fn change_key(root: &Path, old: crate::Key, new: crate::Key) -> Result<(), Error> {
        let _lock = owner_lock(root)?.ok_or(Error::Locked)?;
        let mut m = Manifest::load(root).map_err(Error::Manifest)?;
        if m.encryption.is_none() {
            return Err(Error::BadInput("that store is not encrypted"));
        }
        let keys = unlock(&m, None, Some(&old))?.expect("an encrypted store");
        m.encryption = Some(keys.rewrap(&new.secret(), new.kdf()).map_err(|e| Error::Manifest(format!("encryption: {e:?}")))?);
        m.save(root)?;
        Ok(())
    }

    /// Opens a store as its owner if no other program does, otherwise as a guest that reads the
    /// files directly and queues its writes for the owner.
    pub fn join(root: &Path) -> Result<Self, Error> {
        Store::join_as(root, None)
    }

    fn join_as(root: &Path, key: Option<&crate::Key>) -> Result<Self, Error> {
        let lock = match owner_lock(root) {
            // a folder this program can't write (a read-only mount, a backup): a guest that only reads
            Err(Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem) => Err(()),
            r => Ok(r?),
        };
        match lock {
            Ok(Some(lock)) => Store::open_owner(root, lock, None, key),
            read_only => {
                let (manifest, ctx) = load_manifest(root, None, key)?;
                if manifest.format_minor < 3 && read_only.is_ok() {
                    // an older owner, which could not read the compressed text this guest would queue
                    return Err(Error::Manifest("the program that owns this store runs an older Varvo; update it, or open the store when it is closed".into()));
                }
                let guest = match read_only {
                    Err(()) => crate::guest::Guest::read_only(ctx.keys.clone()),
                    Ok(_) => crate::guest::Guest::create(root, ctx.store_id, ctx.keys.clone())?,
                };
                // the inbox exists before this check, so a model change either sees it or we see the change
                if Manifest::load(root).map_err(Error::Manifest)?.embedding.next.is_some() {
                    guest.remove(root);
                    return Err(Error::Locked);
                }
                let (clusters, locator, focus, clock, ..) = load(root, &manifest, &ctx, false)?;
                let inner = Arc::new(Inner {
                    root: root.to_owned(),
                    next_cluster_no: Mutex::new(0),
                    clusters: RwLock::new(clusters.into_iter().map(|(n, c)| (n, Arc::new(RwLock::new(c)))).collect()),
                    journal: Mutex::new(Journal::idle(root, ctx.store_id)),
                    manifest,
                    ctx,
                    clock: Mutex::new(clock),
                    needs_recovery: AtomicBool::new(false),
                    maintaining: Mutex::new(()),
                    shard_txs: Mutex::default(),
                    pending: Mutex::new(()),
                    locator_saved: Mutex::new(None),
                    centroids_saved: Mutex::new(None),
                    locator: RwLock::new(locator),
                    focus: Mutex::new(focus),
                    focus_homes: Mutex::default(),
            last_fresh: Mutex::default(),
                    guest: Some(guest),
                    tokens: Mutex::default(),
                    meter: crate::meter::Meter::start(root),
                });
                Ok(Store { inner, shards: Vec::new(), drain: None, _lock: None })
            }
        }
    }

    /// Whether this program owns the store; a guest queues its writes.
    pub fn is_owner(&self) -> bool {
        self.inner.guest.is_none()
    }

    /// A guest becomes the owner if the owner has exited or died: it runs recovery and drains every
    /// inbox, its own included. Returns whether this program is now the owner.
    pub fn take_over(&mut self) -> Result<bool, Error> {
        if self.is_owner() {
            return Ok(true);
        }
        let root = self.inner.root.clone();
        let Some(lock) = owner_lock(&root)? else { return Ok(false) };
        *self = Store::open_owner(&root, lock, self.inner.ctx.keys.clone(), None)?; // the keys it holds
        Ok(true)
    }

    fn open_owner(root: &Path, lock: File, have: Option<Arc<crate::crypto::Keys>>, key: Option<&crate::Key>) -> Result<Self, Error> {
        // only the owner may read or write it (on disk): a copy or an
        // unpacked archive can arrive with wider modes
        if fs::metadata(root)?.permissions().mode() & 0o077 != 0 {
            fs::set_permissions(root, fs::Permissions::from_mode(0o700))?;
        }
        // these are empty at rest, and copies (git, unpacked archives) drop empty folders
        if root.join("MANIFEST").exists() || root.join("MANIFEST.bak").exists() {
            for d in ["tmp", "journal", "archive", "inbox"] {
                if !root.join(d).is_dir() {
                    fs::create_dir(root.join(d))?;
                }
            }
        }
        // the key is checked first, so a wrong one changes nothing
        let (_, ctx) = load_manifest(root, have, key)?;
        journal::recover(root, ctx.store_id)?; // before tmp/ is cleaned: REPLACE_FILE may need it
        crate::model::abandon(root)?; // a model change that did not commit
        let (mut manifest, ctx) = load_manifest(root, ctx.keys, None)?; // recovery may have replaced it
        if manifest.format_minor < 3 {
            // this build writes compressed text, which older builds can't read: they refuse the store instead
            manifest.format_minor = 3;
            manifest.save(root)?;
        }
        let flags = ctx.flags();
        for e in fs::read_dir(&ctx.tmp)? {
            fs::remove_file(e?.path())?;
        }
        let (clusters, locator, focus, clock, dirty, on_file) = load(root, &manifest, &ctx, true)?;
        let (store_id, seal_bytes, archive_roll) = (ctx.store_id, ctx.seal_bytes, manifest.archive.file_mb << 20);
        let inner = Arc::new(Inner {
            root: root.to_owned(),
            next_cluster_no: Mutex::new(clusters.keys().last().map_or(1, |n| n + 1).max(manifest.clusters.next_no)),
            clusters: RwLock::new(clusters.into_iter().map(|(n, c)| (n, Arc::new(RwLock::new(c)))).collect()),
            manifest,
            ctx,
            clock: Mutex::new(clock),
            journal: Mutex::new(Journal::open(root, store_id, seal_bytes, archive_roll, flags)?),
            needs_recovery: AtomicBool::new(false),
            maintaining: Mutex::new(()),
            shard_txs: Mutex::default(),
            pending: Mutex::new(()),
            // a locator holding every word in RAM is written at the next chance, moving them to words.vv;
            // a small tail caught up at open waits, as one noted while running does
            locator_saved: Mutex::new(on_file.filter(|_| !locator.words_all && locator.places.is_some())),
            centroids_saved: Mutex::new(None),
            locator: RwLock::new(locator),
            focus: Mutex::new(focus),
            focus_homes: Mutex::default(),
            last_fresh: Mutex::default(),
            guest: None,
            tokens: Mutex::default(),
            meter: crate::meter::Meter::start(root),
        });
        if dirty {
            // caches only: on a full disk the store still opens, and the next sleep or close writes them
            let _ = inner.write_caches(None);
        }
        let n = thread::available_parallelism().map_or(4, |n| n.get());
        let shards: Vec<(Arc<Sender<Job>>, JoinHandle<()>)> = (0..n)
            .map(|_| {
                let (tx, rx) = channel();
                let i = inner.clone();
                (Arc::new(tx), thread::spawn(move || shard_loop(i, rx)))
            })
            .collect();
        *inner.shard_txs.lock().unwrap() = shards.iter().map(|(t, _)| Sender::clone(t)).collect();
        let (stop, stopped) = channel::<()>();
        let (i, txs) = (inner.clone(), shards.iter().map(|(t, _)| Sender::clone(t)).collect::<Vec<_>>());
        let drain = thread::spawn(move || crate::guest::drain_loop(&i, &txs, stopped));
        Ok(Store { inner, shards, drain: Some((stop, drain)), _lock: Some(lock) })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.inner.manifest
    }

    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn root(&self) -> &Path {
        &self.inner.root
    }

    /// Each cluster's live, non-pointer entries, one cluster copied at a time: sleep's planning
    /// needs only these, not a copy of every index with its word lists.
    pub(crate) fn live_entries(&self) -> impl Iterator<Item = (u32, Vec<(Id, IndexEntry)>)> + '_ {
        let nos: Vec<u32> = self.inner.clusters.read().unwrap().keys().copied().collect();
        nos.into_iter().filter_map(move |no| {
            let c = self.inner.cluster(no)?;
            let g = c.read().unwrap();
            // shortcut: a cluster whose index file can't be read is skipped this sleep and tried at the next
            Some((no, g.entries.all().ok()?.iter().filter(|(_, e)| !e.deleted && !e.pointer).map(|(i, e)| (*i, *e)).collect()))
        })
    }

    /// How many clusters the store has.
    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn cluster_count(&self) -> usize {
        self.inner.clusters.read().unwrap().len()
    }

    /// Every cluster's state, for tests and benchmarks. Panics if a record can't be read.
    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn clusters(&self) -> Vec<ClusterInfo> {
        self.inner.clusters.read().unwrap().values().map(|c| c.read().unwrap().info(&self.inner.ctx).unwrap()).collect()
    }

    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn cluster(&self, no: u32) -> Option<ClusterInfo> {
        self.inner.cluster(no).map(|c| c.read().unwrap().info(&self.inner.ctx).unwrap())
    }

    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn create_cluster(&self) -> Result<u32, Error> {
        if !self.is_owner() {
            return Err(Error::Guest);
        }
        self.inner.make_cluster(&mut self.inner.next_cluster_no.lock().unwrap())
    }

    /// Creates the first cluster if the store has none.
    pub(crate) fn ensure_cluster(&self) -> Result<()> {
        let mut next = self.inner.next_cluster_no.lock().unwrap();
        if self.inner.clusters.read().unwrap().is_empty() {
            self.inner.make_cluster(&mut next)?;
        }
        Ok(())
    }


    /// Writes a raw record as given, **with none of `write`'s checks**: no trust rules, no
    /// placement, no provenance check. For tests and tools that need an exact on-disk state; a
    /// program storing memories uses `write`, `rewrite_on_surprise` or `put_state`. (A guest's
    /// records are still checked by the owner when it drains them.) Readers see it as soon as the
    /// shard has appended it; it is durable when the returned [`Pending`] resolves.
    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn append_unchecked(&self, cluster_no: u32, rec: Record) -> Pending {
        self.append(cluster_no, rec)
    }

    /// Queues a record for its cluster's shard: the checked operations' way in.
    pub(crate) fn append(&self, cluster_no: u32, rec: Record) -> Pending {
        let (tx, rx) = channel();
        self.send(cluster_no, Job::Append(cluster_no, rec, Some(tx)));
        Pending(rx, self.shard_of(cluster_no))
    }

    /// The shard writing `cluster_no`, weakly: none for a guest, whose owner commits.
    fn shard_of(&self, cluster_no: u32) -> std::sync::Weak<Sender<Job>> {
        match self.inner.guest {
            Some(_) => std::sync::Weak::new(),
            None => self.shards.get(cluster_no as usize % self.shards.len().max(1)).map_or_else(std::sync::Weak::new, |(t, _)| Arc::downgrade(t)),
        }
    }

    /// Queues a record nobody waits for (access records); it may be lost in a crash.
    /// One use of a memory: its cluster's writer counts it now and writes it in a batch.
    pub(crate) fn record_use(&self, cluster_no: u32, id: Id, time: i64) {
        self.send(cluster_no, Job::Use(cluster_no, id, time));
    }

    pub(crate) fn append_unacknowledged(&self, cluster_no: u32, rec: Record) {
        self.send(cluster_no, Job::Append(cluster_no, rec, None));
    }

    fn send(&self, cluster_no: u32, job: Job) {
        if let Some(g) = &self.inner.guest {
            return g.queue(job);
        }
        let _ = self.shards[cluster_no as usize % self.shards.len()].0.send(job);
    }

    /// Parks every shard writer, so the caller is the store's only writer until the guard drops.
    /// Appends queue meanwhile; recall keeps running.
    pub(crate) fn shard_txs(&self) -> Vec<Sender<Job>> {
        self.shards.iter().map(|(t, _)| Sender::clone(t)).collect()
    }

    pub(crate) fn pause(&self) -> Paused<'_> {
        pause_shards(&self.inner, &self.shards.iter().map(|(t, _)| Sender::clone(t)).collect::<Vec<_>>())
    }


    /// Sleep steps 3 and 5–9, while paused: planned merges, cluster splits and merges,
    /// compaction, pointer repair, then the caches.
    /// Sleep step 2, while paused: each cluster's planned fades in one transaction.
    pub(crate) fn apply_fades(&self, fades: &[crate::sleep::FadePlan]) -> Result<usize, Error> {
        let mut by_cluster: BTreeMap<u32, Vec<&crate::sleep::FadePlan>> = BTreeMap::new();
        for f in fades {
            by_cluster.entry(f.cluster).or_default().push(f);
        }
        // clusters in order, at most max_per_pause fades a transaction, each under its own pause
        let (max, mut faded) = (self.manifest().sleep.max_per_pause.max(1) as usize, 0);
        let mut groups: Vec<Vec<(u32, Vec<&crate::sleep::FadePlan>)>> = vec![Vec::new()];
        let mut n = 0;
        for (no, fs) in by_cluster {
            if n > 0 && n + fs.len() > max {
                groups.push(Vec::new());
                n = 0;
            }
            n += fs.len();
            groups.last_mut().unwrap().push((no, fs));
        }
        for g in groups.into_iter().filter(|g| !g.is_empty()) {
            let _paused = self.pause();
            let mut parts = Vec::new();
            for (no, fs) in g {
                parts.push((no, self.inner.fade_parts(no, &fs)?));
            }
            faded += parts.iter().map(|(_, p)| p.0.len()).sum::<usize>();
            self.inner.journaled_parts(parts)?;
        }
        Ok(faded)
    }

    /// Steps 3 and 5–9, each under its own pause, so writes queued meanwhile are made durable
    /// between them: the writers wait for one step, never for the whole of sleep.
    pub(crate) fn maintain(&self, plans: &[crate::sleep::MergePlan]) -> Result<(usize, usize, usize, usize, usize), Error> {
        // stale once a cluster changes below; written again once the pointers are checked
        match fs::remove_file(self.inner.root.join("checked.vv")) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
        // first: a compaction that drops a deleted version would hide that it still needs purging
        let (purged, mut compacted) = {
            let _paused = self.pause();
            self.inner.purge()?
        };
        let mut merged = 0;
        for chunk in plans.chunks(self.manifest().sleep.max_per_pause.max(1) as usize) {
            let _paused = self.pause();
            let mut parts = Vec::new();
            for p in chunk {
                if let Some(m) = self.inner.merge_parts(p)? {
                    parts.push((p.cluster, m));
                }
            }
            merged += parts.len();
            self.inner.journaled_parts(parts)?;
        }
        // one pause per cluster that changes, so a write waits for one split, not all of them
        let before = self.inner.centroids();
        let c = &self.manifest().clusters;
        let reshape: Vec<u32> = self.inner.clusters.read().unwrap().values().map(|g| g.read().unwrap()).filter(|g| g.live > c.split_at || g.live < c.merge_below).map(|g| g.no).collect();
        for no in reshape {
            let _paused = self.pause();
            if !self.inner.split(no)? {
                self.inner.merge_cluster(no)?;
            }
        }
        {
            let _paused = self.pause();
            self.inner.check_neighbours(&before);
        }
        let touched: BTreeSet<u32> = self.inner.clusters.read().unwrap().values().map(|c| c.read().unwrap()).filter(|g| g.touched).map(|g| g.no).collect();
        let txs: Vec<Sender<Job>> = self.shards.iter().map(|(t, _)| Sender::clone(t)).collect();
        for &no in &touched {
            compacted += self.inner.compact(no, &txs)?;
        }
        let plan = self.inner.pointer_plan()?; // the long part, with the writers running
        let (added, retired) = self.inner.apply_pointers(plan, &txs)?;
        let txs: Vec<Sender<Job>> = self.shards.iter().map(|(t, _)| Sender::clone(t)).collect();
        self.inner.write_caches(Some(&txs))?;
        Ok((merged, compacted, added, retired, purged))
    }

    /// Queues a journaled rewrite of the version at `old` in its home cluster.
    pub(crate) fn rewrite(&self, cluster_no: u32, rec: Record, old: (u32, u64)) -> Pending {
        // a bare pointer's cached row holds the old version's embedding: a new pointer record
        // leaves that row unmatched, so recall scores the memory from its home's new version
        let pointer = match &rec {
            Record::Version(v) if self.is_owner() => self.inner.locator.read().unwrap().memory(&v.memory_id).map(|m| m.pointer).filter(|p| *p != 0 && *p != cluster_no).map(|p| {
                (p, SmallRecord { source_kind: v.source_kind, trust: v.trust, memory_id: v.memory_id, time: 0, body: SmallBody::Pointer { home_cluster: cluster_no, embedding: None } })
            }),
            _ => None,
        };
        let (tx, rx) = channel();
        self.send(cluster_no, Job::Rewrite(cluster_no, rec, old, tx));
        if let Some((p, ptr)) = pointer {
            self.append_unacknowledged(p, Record::Small(ptr));
        }
        Pending(rx, self.shard_of(cluster_no))
    }

    /// A memory's home cluster, merged index entry and current version, if it is live.
    pub fn current(&self, id: Id) -> Result<Option<(u32, IndexEntry, VersionRecord)>, Error> {
        self.inner.refresh()?;
        // a guest sees what it queued itself at once, as recall does
        if let Some((c, latest, gone)) = self.queued()? {
            if gone.contains(&id) {
                return Ok(None);
            }
            if let (Some(v), Some(e)) = (latest.get(&id), c.entries.get(&id)?) {
                return Ok(Some((v.cluster_no, e, v.clone())));
            }
        }
        let home = self.inner.locator.read().unwrap().memory(&id).map(|m| m.home);
        let Some(c) = home.and_then(|h| self.inner.cluster(h)) else { return Ok(None) };
        let g = c.read().unwrap();
        let Some(e) = g.entries.get(&id)?.filter(|e| !e.deleted && !e.pointer) else { return Ok(None) };
        Ok(match g.read_record(e.segment_no, e.offset, &self.inner.ctx)? {
            Record::Version(v) => Some((g.no, e, v)),
            _ => None,
        })
    }

    /// `current` for every live memory, sorted by id: for listing and export. Reads each cluster's
    /// index once and its records in file order, through one open of each segment.
    pub fn current_all(&self) -> Result<Vec<(Id, u32, IndexEntry, VersionRecord)>, Error> {
        if self.queued()?.is_some() {
            // a guest with writes of its own queued: each memory as `current` sees it
            let mut out = Vec::new();
            for (id, ..) in self.memories()? {
                if let Some((no, e, v)) = self.current(id)? {
                    out.push((id, no, e, v));
                }
            }
            return Ok(out);
        }
        self.inner.refresh()?;
        let mut out = Vec::new();
        for c in self.inner.clusters.read().unwrap().values() {
            let g = c.read().unwrap();
            let mut live: Vec<(Id, IndexEntry)> = g.entries.all()?.iter().filter(|(_, e)| !e.deleted && !e.pointer).map(|(id, e)| (*id, *e)).collect();
            live.sort_unstable_by_key(|(_, e)| (e.segment_no, e.offset));
            let mut files = HashMap::new();
            for (id, e) in live {
                if let Record::Version(v) = g.read_record_in(e.segment_no, e.offset, &self.inner.ctx, &mut files)? {
                    out.push((id, g.no, e, v));
                }
            }
        }
        out.sort_unstable_by_key(|m| m.0);
        Ok(out)
    }

    /// The records in the archive block at `offset` of archive file `archive_no`.
    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn read_archive(&self, archive_no: u32, offset: u64) -> Result<Vec<Record>, Error> {
        journal::read_archive(&self.inner.root, archive_no, offset, &self.inner.ctx)
    }

    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn read_record(&self, cluster_no: u32, seg: u32, off: u64) -> Result<Record, Error> {
        let c = self.inner.cluster(cluster_no).ok_or(Error::NoSuchCluster(cluster_no))?;
        let g = c.read().unwrap();
        g.read_record(seg, off, &self.inner.ctx)
    }

    /// Makes every record queued so far durable.
    pub fn flush(&self) -> Result<(), Error> {
        self.inner.meter.save();
        if let Some(g) = &self.inner.guest {
            return g.sync();
        }
        let waits: Vec<_> = self
            .shards
            .iter()
            .map(|(tx, _)| {
                let (t, r) = channel();
                let _ = tx.send(Job::Flush(t));
                r
            })
            .collect();
        waits.into_iter().try_for_each(|r| r.recv().unwrap_or(Err(Error::Closed)))
    }

    /// The agent clock, advanced to now.
    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn agent_time(&self) -> i64 {
        self.inner.clock.lock().unwrap().tick(now_micros())
    }

    /// Moves the agent clock forward without waiting, for simulations and tests. Never backward.
    #[doc(hidden)] // low level, for tests and tools: not part of the stable API
    pub fn advance_agent_clock(&self, micros: i64) {
        self.inner.clock.lock().unwrap().agent_time += micros.max(0);
    }

    fn stop(&mut self) {
        if let Some((stop, thread)) = self.drain.take() {
            drop(stop);
            let _ = thread.join();
        }
        self.inner.shard_txs.lock().unwrap().clear(); // or the shards' channels never disconnect
        for (tx, thread) in self.shards.drain(..) {
            drop(tx);
            let _ = thread.join();
        }
    }

    /// Flushes, stops the writers, then writes the caches and the clock. Dropping a store without
    /// closing is safe: queued records are still made durable, and the next open catches up.
    pub fn close(mut self) -> Result<(), Error> {
        if !self.is_owner() {
            return self.flush();
        }
        self.flush()?;
        self.stop();
        self.inner.write_caches(None)?;
        self.inner.save_tokens()?;
        let c = *self.inner.clock.lock().unwrap();
        let file = ClockFile { agent_time: c.agent_time, last_wall_time: c.last_wall_time };
        self.inner.ctx.replace_cache(&self.inner.root.join("clock.vv"), file.encode(self.inner.ctx.store_id))?;
        Ok(())
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.inner.meter.save(); // a program that just exits keeps its counts
        self.stop();
    }
}
