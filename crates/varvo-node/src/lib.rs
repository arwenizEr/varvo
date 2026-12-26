//! Varvo for Node.js and TypeScript (docs/guide/node.md): the core of the Python binding's API.
//! Calls run on the caller's thread, except `sleep`, which runs on the libuv pool.

use napi::bindgen_prelude::*;
use napi_derive::napi;
use varvo_core::format::{new_id, Id};
use varvo_core::{Manifest, NewMemory, RecallOpts};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn err(e: varvo_core::Error) -> Error {
    Error::from_reason(e.to_string())
}

fn hex(id: &Id) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

fn parse_hex(s: &str) -> Result<Id> {
    let bad = || Error::from_reason("not a 32-digit hex id");
    if s.len() != 32 || !s.is_ascii() {
        return Err(bad());
    }
    let mut id = [0u8; 16];
    for (i, b) in id.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
    }
    Ok(id)
}

/// An encrypted store's key: `passphrase`, or `key` (32 bytes) named `keyId`.
#[napi(object)]
pub struct KeyOptions {
    pub passphrase: Option<String>,
    pub key: Option<Buffer>,
    pub key_id: Option<String>,
}

enum OwnedKey {
    Pass(zeroize::Zeroizing<Vec<u8>>),
    Ext(String, zeroize::Zeroizing<[u8; 32]>),
}

impl OwnedKey {
    fn key(&self) -> varvo_core::Key<'_> {
        match self {
            OwnedKey::Pass(p) => varvo_core::Key::Passphrase(p),
            OwnedKey::Ext(id, k) => varvo_core::Key::External { id, key: k },
        }
    }
}

fn owned_key(o: Option<&KeyOptions>) -> Result<Option<OwnedKey>> {
    let Some(o) = o else { return Ok(None) };
    match (&o.passphrase, &o.key) {
        (None, None) => Ok(None),
        (Some(p), None) => Ok(Some(OwnedKey::Pass(zeroize::Zeroizing::new(p.as_bytes().to_vec())))),
        (None, Some(k)) => {
            let k: [u8; 32] = k.as_ref().try_into().map_err(|_| Error::from_reason("key is 32 bytes"))?;
            Ok(Some(OwnedKey::Ext(o.key_id.clone().unwrap_or_else(|| "external".into()), zeroize::Zeroizing::new(k))))
        }
        (Some(_), Some(_)) => Err(Error::from_reason("give passphrase or key, not both")),
    }
}

/// Options of a new store.
#[napi(object)]
pub struct CreateOptions {
    /// "int8" (the default) or "float16".
    pub encoding: Option<String>,
    pub target_records: Option<u32>,
    pub passphrase: Option<String>,
    pub key: Option<Buffer>,
    pub key_id: Option<String>,
    /// The int8 rotation's seed (SPEC #186): stores created with one seed from the same embeddings
    /// recall alike. A seed from the store's id by default.
    pub rotation_seed: Option<i64>,
}

/// How a memory is written; every field is optional.
#[napi(object)]
pub struct WriteOptions {
    /// 0 to 3; 3 (the user) by default.
    pub trust: Option<u8>,
    /// "user" (default), "agent", "tool", "web", "derived" or "system".
    pub source: Option<String>,
    /// JSON naming where the text came from.
    pub provenance: Option<String>,
    /// Exact strings every shorter version must still contain.
    pub keep: Option<Vec<String>>,
    /// 0 normal, 1 important, 2 critical.
    pub importance: Option<u8>,
    pub session_no: Option<i64>,
    /// "normal" (default), "pinned", "cache" or "episode".
    pub memory_class: Option<String>,
    pub entities: Option<Vec<String>>,
    /// A project or topic this memory belongs to: it may then feed that scope's brief.
    pub scope: Option<String>,
    /// The file the memory stands for: JSON with `type` ("image/png") and `uri`; the embedding
    /// is then the file's, from a model that puts text and files in one space.
    pub media: Option<String>,
}

/// One recalled memory. A `level` above 0 is a shortened version; `recallDetail` gives a fuller one.
#[napi(object)]
pub struct Hit {
    pub id: String,
    pub text: String,
    pub score: f64,
    pub similarity: f64,
    pub trust: u8,
    pub level: u8,
}

/// A recalled memory with what a citation needs.
#[napi(object)]
pub struct CitedHit {
    pub id: String,
    pub text: String,
    pub score: f64,
    pub similarity: f64,
    pub trust: u8,
    pub level: u8,
    pub version_id: String,
    pub source: String,
    pub provenance: String,
    /// Microseconds since 1970.
    pub created_at: i64,
    /// The file it stands for, if any: JSON with `type` and `uri`.
    pub media: Option<String>,
    /// A file named in its provenance's `anchors` changed since it was written: check before relying on it.
    pub stale: bool,
}

/// Which memories `search` may return; every field is optional.
#[napi(object)]
pub struct SearchOptions {
    pub k: Option<u32>,
    pub probe: Option<u32>,
    pub meaning_weight: Option<f64>,
    pub min_trust: Option<u8>,
    /// Memory classes: "normal", "pinned", "cache", "episode".
    pub classes: Option<Vec<String>>,
    /// Sources: "user", "agent", "tool", "web", "derived", "system".
    pub sources: Option<Vec<String>>,
    pub session: Option<i64>,
    pub created_after: Option<i64>,
    pub created_before: Option<i64>,
    /// Only what these named agents wrote.
    pub agents: Option<Vec<String>>,
    /// Only these kinds: "text", or a media type's first part ("image", "video").
    pub kinds: Option<Vec<String>>,
}

/// A memory connected to another, `depth` steps away.
#[napi(object)]
pub struct Related {
    pub id: String,
    pub depth: u32,
}

/// A named state's value and the version to pass to `putState`.
#[napi(object)]
pub struct State {
    pub value: String,
    pub version: String,
}

/// A memory in brief: id, text, trust.
#[napi(object)]
pub struct Item {
    pub id: String,
    pub text: String,
    pub trust: u8,
}

/// A scope's brief.
#[napi(object)]
pub struct Brief {
    pub id: String,
    pub text: String,
    pub trust: u8,
    pub created_at: i64,
    pub sources: Vec<String>,
    /// A source changed or went since it was written: write it again.
    pub stale: bool,
}

/// A turn's context: `stable` (every pinned memory, the same bytes while the pins don't change)
/// and `fresh`, what fits the rest of the budget, with each one's form ("full", "short", "cut").
#[napi(object)]
pub struct Context {
    pub stable: String,
    pub stable_hash: u32,
    pub fresh: Vec<Hit>,
    pub forms: Vec<String>,
    /// Per fresh memory: a file it is about changed since it was written.
    pub stale: Vec<bool>,
}

/// What a keyed write did: the memory's id, and "written", "seen", "replaced" or "noted".
#[napi(object)]
pub struct KeyedWrite {
    pub id: String,
    pub what: String,
}

/// A keyed fact: its key, text and memory id.
#[napi(object)]
pub struct KeyedFact {
    pub key: String,
    pub text: String,
    pub id: String,
}

fn keyed_fact((key, v): (String, varvo_core::format::VersionRecord)) -> KeyedFact {
    KeyedFact { key, id: hex(&v.memory_id), text: v.body.text.unwrap_or_default() }
}

/// What offloading or fetching back the archive did.
#[napi(object)]
pub struct ColdReport {
    pub files: u32,
    pub bytes: i64,
}

fn cold_report(r: varvo_core::ColdReport) -> ColdReport {
    ColdReport { files: r.files as u32, bytes: r.bytes as i64 }
}

/// The folder every store opened from now on fetches offloaded archive files from (open may
/// need it to rebuild from the records); null for none.
#[napi]
pub fn set_default_cold_archive(folder: Option<String>) {
    varvo_core::cold::set_default(folder.map(|f| std::sync::Arc::new(varvo_core::ColdFolder(f.into())) as _));
}

/// Files as a memory's anchors: a JSON list of each path, its size and modification time, for
/// `"anchors"` in a provenance; `search` marks a hit stale once one changes.
#[napi]
pub fn file_anchors(paths: Vec<String>) -> String {
    varvo_core::file_anchors(&paths.iter().map(std::path::Path::new).collect::<Vec<_>>()).to_string()
}

/// What a snapshot did.
#[napi(object)]
pub struct SnapshotReport {
    pub files: u32,
    pub copied: u32,
    pub extended: u32,
    pub removed: u32,
    pub bytes_written: i64,
}

fn item(v: varvo_core::format::VersionRecord) -> Item {
    Item { id: hex(&v.memory_id), text: v.body.text.unwrap_or_default(), trust: v.trust }
}

fn hit(h: varvo_core::Hit) -> Hit {
    Hit { id: hex(&h.memory_id), text: h.text, score: h.score, similarity: h.similarity as f64, trust: h.trust, level: h.level }
}

fn floats(e: &[f64]) -> Vec<f32> {
    e.iter().map(|x| *x as f32).collect()
}

/// A memory's current version.
#[napi(object)]
pub struct Version {
    pub text: String,
    pub level: u8,
    pub trust: u8,
}

/// What a sleep did.
#[napi(object)]
pub struct SleepReport {
    pub faded: u32,
    pub merged: u32,
    pub expired: u32,
    pub compacted: u32,
    pub purged: u32,
}

/// What a migration from Silt's format did.
#[napi(object)]
pub struct MigrateReport {
    pub memories: u32,
    pub segments: u32,
    pub records: u32,
    pub archive_blocks: u32,
    /// Keyed facts and cached answers whose key was computed again.
    pub keys_recomputed: u32,
}

/// What an encrypting copy did.
#[napi(object)]
pub struct EncryptReport {
    pub memories: u32,
    pub segments: u32,
    pub records: u32,
    pub archive_blocks: u32,
    /// Damaged stretches of the plain store's segments, left out (the plain store keeps them).
    pub damaged_skipped: u32,
}

/// A cached tool result: its text (null if the call returned nothing) and the memory's id.
#[napi(object)]
pub struct ToolResult {
    pub text: Option<String>,
    pub id: String,
}

/// How a tool result is cached: the environment it ran in, the files it read (it is stale once
/// any changes) and tags that `toolInvalidate` can clear it by.
#[napi(object)]
pub struct ToolOptions {
    pub env: Option<String>,
    pub depends_on: Option<Vec<String>>,
    pub tags: Option<Vec<String>>,
}

/// What the store saved and spent: every counter summed over every program, and the costs when
/// MANIFEST sets prices.
#[napi(object)]
pub struct Meter {
    pub counters: std::collections::HashMap<String, i64>,
    pub tokenizers: Vec<String>,
    pub recall_cost: Option<f64>,
    pub helper_cost: Option<f64>,
}

struct JsJudge<'a>(&'a Function<'a, FnArgs<(String, String)>, String>);

impl varvo_core::Judge for JsJudge<'_> {
    fn judge(&self, memory: &str, new: &str) -> varvo_core::Outcome {
        match self.0.call((memory.to_string(), new.to_string()).into()).unwrap_or_default().as_str() {
            "consistent" => varvo_core::Outcome::Consistent,
            "contradicts" => varvo_core::Outcome::Contradicts,
            _ => varvo_core::Outcome::Adds, // a judge that fails or says anything else: nothing overwritten
        }
    }
}

struct JsGister<'a>(&'a Function<'a, FnArgs<(String, u8, Vec<String>)>, String>);

impl JsGister<'_> {
    fn ask(&self, text: &str, level: u8, keep: &[String]) -> Option<String> {
        self.0.call((text.to_string(), level, keep.to_vec()).into()).ok().filter(|t| !t.trim().is_empty())
    }
}

impl varvo_core::Gister for JsGister<'_> {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String {
        self.ask(text, level, keep).unwrap_or_else(|| varvo_core::Truncate.shorten(text, level, keep))
    }
    fn merge(&self, texts: &[String], keep: &[String]) -> String {
        self.ask(&texts.join("\n"), 3, keep).unwrap_or_else(|| varvo_core::Truncate.merge(texts, keep))
    }
}

/// Runs a future to its end on this thread, parking between polls: for the libuv worker that waits
/// on a JavaScript promise the main thread resolves.
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    struct Unpark(std::thread::Thread);
    impl std::task::Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let mut f = std::pin::pin!(f);
    let waker = std::task::Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut cx = std::task::Context::from_waker(&waker);
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::park();
    }
}

type GistFn = napi::threadsafe_function::ThreadsafeFunction<FnArgs<(String, u8, Vec<String>)>, Either<String, Promise<String>>, FnArgs<(String, u8, Vec<String>)>, Status, false>;

/// A summarizer that may be async: called from sleep's worker thread, it runs on the main thread,
/// and the worker waits for its answer (or its promise's) while the event loop goes on.
struct AsyncGister(GistFn);

impl AsyncGister {
    fn ask(&self, text: &str, level: u8, keep: &[String]) -> Option<String> {
        block_on(async {
            match self.0.call_async_catch((text.to_string(), level, keep.to_vec()).into()).await? {
                Either::A(s) => Ok::<String, Error>(s),
                Either::B(p) => p.await,
            }
        })
        .ok()
        .filter(|t| !t.trim().is_empty())
    }
}

impl varvo_core::Gister for AsyncGister {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String {
        self.ask(text, level, keep).unwrap_or_else(|| varvo_core::Truncate.shorten(text, level, keep))
    }
    fn merge(&self, texts: &[String], keep: &[String]) -> String {
        self.ask(&texts.join("\n"), 3, keep).unwrap_or_else(|| varvo_core::Truncate.merge(texts, keep))
    }
}

fn report(r: varvo_core::SleepReport) -> SleepReport {
    SleepReport { faded: r.faded as u32, merged: r.merged as u32, expired: r.expired as u32, compacted: r.compacted as u32, purged: r.purged as u32 }
}

/// The store at a glance.
#[napi(object)]
pub struct Stats {
    pub memories: u32,
    pub clusters: u32,
    pub owner: bool,
    pub damaged: u32,
    pub agent_hours: f64,
}

const SOURCES: [&str; 6] = ["user", "agent", "tool", "web", "derived", "system"];
const CLASSES: [&str; 4] = ["normal", "pinned", "cache", "episode"];

fn position(names: &[&str], name: &str, what: &str) -> Result<u8> {
    names.iter().position(|n| *n == name).map(|i| i as u8).ok_or_else(|| Error::from_reason(format!("{what} is one of {}", names.join(", "))))
}

fn new_memory(text: String, embedding: &[f64], o: Option<&WriteOptions>) -> Result<NewMemory> {
    let mut m = NewMemory { text, embedding: embedding.iter().map(|x| *x as f32).collect(), trust: 3, provenance: r#"{"origin":"node"}"#.into(), ..Default::default() };
    if let Some(o) = o {
        m.source_kind = o.source.as_deref().map(|s| position(&SOURCES, s, "source")).transpose()?.unwrap_or(0);
        m.trust = o.trust.unwrap_or([3, 2, 1, 0, 3, 3][m.source_kind as usize]); // the most its source may claim
        if let Some(p) = &o.provenance {
            m.provenance = p.clone();
        }
        m.keep = o.keep.clone().unwrap_or_default();
        m.importance = o.importance.unwrap_or(0);
        m.session_no = o.session_no.unwrap_or(0).max(0) as u64;
        m.class = o.memory_class.as_deref().map(|c| position(&CLASSES, c, "memoryClass")).transpose()?.unwrap_or(0);
        m.entities = o.entities.clone().unwrap_or_default();
        m.media = o.media.clone();
        m.terms = o.scope.iter().map(|s| varvo_core::scope_term(s)).collect();
    }
    Ok(m)
}

/// A store. Close it when done: writes are durable after `flush` or `close`.
#[napi]
pub struct Store {
    inner: Option<Arc<varvo_core::Store>>,
    pending: Mutex<Vec<varvo_core::Pending>>,
}

#[napi]
impl Store {
    fn wrap(s: std::result::Result<varvo_core::Store, varvo_core::Error>) -> Result<Store> {
        Ok(Store { inner: Some(Arc::new(s.map_err(err)?)), pending: Mutex::default() })
    }

    fn store(&self) -> Result<&Arc<varvo_core::Store>> {
        self.inner.as_ref().ok_or_else(|| Error::from_reason("store is closed"))
    }

    /// Creates an empty store for embeddings of `dims` numbers from `modelId`; encrypted if a
    /// passphrase or key is given.
    #[napi(factory)]
    pub fn create(path: String, model_id: String, dims: u16, options: Option<CreateOptions>) -> Result<Store> {
        let mut m = Manifest::new(&model_id, dims, new_id(), varvo_core::store::now_micros());
        let mut key = None;
        if let Some(o) = &options {
            match o.encoding.as_deref() {
                None => {}
                Some(e @ ("float16" | "int8")) => m.embedding.encoding = e.into(),
                Some(_) => return Err(Error::from_reason("encoding is float16 or int8")),
            }
            if let Some(t) = o.target_records {
                m.clusters.target_records = t;
            }
            if let Some(s) = o.rotation_seed {
                m.embedding.rotation = Some(u64::try_from(s).map_err(|_| Error::from_reason("rotationSeed is 0 or more"))?);
            }
            key = owned_key(Some(&KeyOptions { passphrase: o.passphrase.clone(), key: o.key.as_ref().map(|b| b.to_vec().into()), key_id: o.key_id.clone() }))?;
        }
        let path = PathBuf::from(path);
        Store::wrap(match &key {
            Some(k) => varvo_core::Store::create_encrypted(&path, &m, k.key()),
            None => varvo_core::Store::create(&path, &m),
        })
    }

    /// Opens a store as its owner; an encrypted store needs its passphrase or key.
    #[napi(factory)]
    pub fn open(path: String, key: Option<KeyOptions>) -> Result<Store> {
        let path = PathBuf::from(path);
        Store::wrap(match owned_key(key.as_ref())? {
            Some(k) => varvo_core::Store::open_with_key(&path, k.key()),
            None => varvo_core::Store::open(&path),
        })
    }

    /// Opens as the owner if no other program has the store open, else as a guest whose writes
    /// the owner applies.
    #[napi(factory)]
    pub fn join(path: String, key: Option<KeyOptions>) -> Result<Store> {
        let path = PathBuf::from(path);
        Store::wrap(match owned_key(key.as_ref())? {
            Some(k) => varvo_core::Store::join_with_key(&path, k.key()),
            None => varvo_core::Store::join(&path),
        })
    }

    /// Wraps a closed encrypted store's data key with a new passphrase or key.
    #[napi]
    pub fn change_key(path: String, old: KeyOptions, next: KeyOptions) -> Result<()> {
        let old = owned_key(Some(&old))?.ok_or_else(|| Error::from_reason("give the store's passphrase or key"))?;
        let new = owned_key(Some(&next))?.ok_or_else(|| Error::from_reason("give a new passphrase or key"))?;
        varvo_core::Store::change_key(&PathBuf::from(path), old.key(), new.key()).map_err(err)
    }

    /// Copies the plain store at `path` into `to`, a new folder, as an encrypted store that `key`
    /// opens. The plain store is left as it was.
    #[napi]
    pub fn encrypt_into(path: String, to: String, key: KeyOptions) -> Result<EncryptReport> {
        let k = owned_key(Some(&key))?.ok_or_else(|| Error::from_reason("give a passphrase or key"))?;
        let r = varvo_core::Store::encrypt_into(&PathBuf::from(path), &PathBuf::from(to), k.key()).map_err(err)?;
        Ok(EncryptReport { memories: r.memories as u32, segments: r.segments as u32, records: r.records as u32, archive_blocks: r.archive_blocks as u32, damaged_skipped: r.damaged_skipped as u32 })
    }

    /// Copies the store at `path`, in Silt's format (Varvo's first name), into `to`, a new folder,
    /// in Varvo's; an encrypted one needs its `key`, which opens the copy too. The Silt store is
    /// left as it was.
    #[napi]
    pub fn migrate(path: String, to: String, key: Option<KeyOptions>) -> Result<MigrateReport> {
        let k = owned_key(key.as_ref())?;
        let r = varvo_core::Store::migrate(&PathBuf::from(path), &PathBuf::from(to), k.as_ref().map(|k| k.key())).map_err(err)?;
        Ok(MigrateReport { memories: r.memories as u32, segments: r.segments as u32, records: r.records as u32, archive_blocks: r.archive_blocks as u32, keys_recomputed: r.keys_recomputed as u32 })
    }

    /// Changes one setting of a closed store, by its dotted path in MANIFEST; `value` is JSON or
    /// a plain string.
    #[napi]
    pub fn set_setting(path: String, key: String, value: String) -> Result<()> {
        varvo_core::Store::set_setting(&PathBuf::from(path), &key, &value).map_err(err)
    }

    #[napi]
    pub fn is_owner(&self) -> Result<bool> {
        Ok(self.store()?.is_owner())
    }

    /// Writes one memory and returns its id; durable after `flush`.
    #[napi]
    pub fn write(&self, text: String, embedding: Vec<f64>, options: Option<WriteOptions>) -> Result<String> {
        let (id, p) = self.store()?.write(&new_memory(text, &embedding, options.as_ref())?).map_err(err)?;
        let mut held = self.pending.lock().unwrap();
        held.push(p);
        if held.len() >= 4096 {
            std::mem::take(&mut *held).into_iter().try_for_each(|p| p.wait().map(|_| ())).map_err(err)?;
        }
        Ok(hex(&id))
    }

    /// Writes many memories at once, durably, and returns their ids.
    #[napi]
    pub fn write_many(&self, texts: Vec<String>, embeddings: Vec<Vec<f64>>, options: Option<WriteOptions>) -> Result<Vec<String>> {
        if texts.len() != embeddings.len() {
            return Err(Error::from_reason("texts and embeddings differ in length"));
        }
        let ms = texts.into_iter().zip(&embeddings).map(|(t, e)| new_memory(t, e, options.as_ref())).collect::<Result<Vec<_>>>()?;
        Ok(self.store()?.write_many(&ms).map_err(err)?.iter().map(hex).collect())
    }

    /// The `k` memories best matching `text` and `embedding`, best first. `probe`: clusters read;
    /// `meaningWeight`: 0 keywords only to 1 meaning only.
    #[napi]
    pub fn recall(&self, text: String, embedding: Vec<f64>, k: Option<u32>, probe: Option<u32>, meaning_weight: Option<f64>) -> Result<Vec<Hit>> {
        let e: Vec<f32> = embedding.iter().map(|x| *x as f32).collect();
        let hits = self.store()?.recall(&text, &e, RecallOpts { k: k.unwrap_or(10) as usize, probe: probe.map(|p| p as usize), meaning_weight }).map_err(err)?;
        Ok(hits.into_iter().map(hit).collect())
    }

    /// Recall with filters; each hit carries what a citation needs.
    #[napi]
    pub fn search(&self, text: String, embedding: Vec<f64>, options: Option<SearchOptions>) -> Result<Vec<CitedHit>> {
        let o = options.unwrap_or(SearchOptions { k: None, probe: None, meaning_weight: None, min_trust: None, classes: None, sources: None, session: None, created_after: None, created_before: None, agents: None, kinds: None });
        let filter = varvo_core::Filter {
            min_trust: o.min_trust.unwrap_or(0),
            classes: o.classes.map(|c| c.iter().map(|n| position(&CLASSES, n, "class")).collect()).transpose()?,
            sources: o.sources.map(|c| c.iter().map(|n| position(&SOURCES, n, "source")).collect()).transpose()?,
            session: o.session.map(|s| s.max(0) as u64),
            created_after: o.created_after,
            created_before: o.created_before,
            agents: o.agents,
            kinds: o.kinds,
        };
        let opts = RecallOpts { k: o.k.unwrap_or(10) as usize, probe: o.probe.map(|p| p as usize), meaning_weight: o.meaning_weight };
        let hits = self.store()?.recall_with(&text, &floats(&embedding), opts, &filter, None).map_err(err)?;
        Ok(hits
            .into_iter()
            .map(|h| CitedHit { id: hex(&h.memory_id), version_id: hex(&h.version_id), source: SOURCES.get(h.source_kind as usize).copied().unwrap_or("?").into(), provenance: h.provenance.clone().unwrap_or_default(), created_at: h.created_at, media: h.media.clone(), stale: h.stale, text: h.text, score: h.score, similarity: h.similarity as f64, trust: h.trust, level: h.level })
            .collect())
    }

    /// The memories connected to one through links and shared entities, breadth first.
    #[napi]
    pub fn related(&self, id: String, depth: Option<u32>, limit: Option<u32>) -> Result<Vec<Related>> {
        let r = self.store()?.related(parse_hex(&id)?, depth.unwrap_or(2) as usize, limit.unwrap_or(50) as usize).map_err(err)?;
        Ok(r.iter().map(|(i, d)| Related { id: hex(i), depth: *d as u32 }).collect())
    }

    /// A named state's value and version, or null.
    #[napi]
    pub fn get_state(&self, name: String) -> Result<Option<State>> {
        Ok(self.store()?.get_state(&name).map_err(err)?.map(|(value, v)| State { value, version: hex(&v) }))
    }

    /// A fact that can change, with its key ("maya | city"): the memory holding the key is replaced,
    /// trust rules allowing, the old version archived (SPEC "Keyed facts").
    #[napi]
    pub fn write_keyed(&self, key: String, text: String, embedding: Vec<f64>, options: Option<WriteOptions>) -> Result<KeyedWrite> {
        let (id, what) = self.store()?.write_keyed(&key, &new_memory(text, &embedding, options.as_ref())?).map_err(err)?;
        let what = match what {
            varvo_core::Keyed::Written => "written",
            varvo_core::Keyed::Seen => "seen",
            varvo_core::Keyed::Replaced => "replaced",
            varvo_core::Keyed::Noted => "noted",
        };
        Ok(KeyedWrite { id: hex(&id), what: what.into() })
    }

    /// The keyed facts held about `subject`.
    #[napi]
    pub fn facts_about(&self, subject: String) -> Result<Vec<KeyedFact>> {
        Ok(self.store()?.facts_about(&subject).map_err(err)?.into_iter().map(keyed_fact).collect())
    }

    /// The walk: the keyed facts about the subjects `texts` name, then about what those name, up
    /// to `hops` times (default 2). Give them to the model as a list after the hits.
    #[napi]
    pub fn facts_named_in(&self, texts: Vec<String>, hops: Option<u32>) -> Result<Vec<KeyedFact>> {
        Ok(self.store()?.facts_named_in(&texts, hops.unwrap_or(2) as usize).map_err(err)?.into_iter().map(keyed_fact).collect())
    }

    /// Sets a named state if its version is still `expected` (null for a new one); returns the new
    /// version. Throws "Stale" if another write got there first: read it again and retry.
    #[napi]
    pub fn put_state(&self, name: String, value: String, embedding: Vec<f64>, expected: Option<String>, options: Option<WriteOptions>) -> Result<String> {
        let expected = expected.as_deref().map(parse_hex).transpose()?;
        let mut m = new_memory(value, &embedding, options.as_ref())?;
        if options.as_ref().and_then(|o| o.trust).is_none() {
            (m.trust, m.source_kind) = (2, 1); // the agent's own state, as in Python
        }
        Ok(hex(&self.store()?.put_state(&name, &m, expected).map_err(err)?))
    }

    /// A turn's context within `budget` characters (default 4000). `whole` gives faded memories
    /// their verbatim text, for a question about what the assistant said.
    #[napi]
    pub fn assemble_context(&self, text: String, embedding: Vec<f64>, budget: Option<u32>, whole: Option<bool>) -> Result<Context> {
        let c = self.store()?.assemble_context_full(&text, &floats(&embedding), budget.unwrap_or(4000) as usize, &|t: &str| t.len(), whole.unwrap_or(false)).map_err(err)?;
        let forms = c.forms.iter().map(|f| match f {
            varvo_core::Form::Full => "full".to_string(),
            varvo_core::Form::Short => "short".to_string(),
            varvo_core::Form::Cut => "cut".to_string(),
        });
        Ok(Context { stable: c.stable, stable_hash: c.stable_hash, forms: forms.collect(), stale: c.fresh.iter().map(|h| h.stale).collect(), fresh: c.fresh.into_iter().map(hit).collect() })
    }

    /// One session's memories in the order they were written.
    #[napi]
    pub fn replay(&self, session_no: i64) -> Result<Vec<Item>> {
        Ok(self.store()?.replay(session_no.max(0) as u64).map_err(err)?.into_iter().map(item).collect())
    }

    /// A cached tool result by its exact call, until it expires.
    #[napi]
    pub fn cache_get(&self, tool: String, args: String) -> Result<Option<Item>> {
        Ok(self.store()?.cache_get(&tool, &args).map_err(err)?.map(item))
    }

    /// What a brief of `scope` may be made from: trusted memories, strongest first.
    #[napi]
    pub fn brief_sources(&self, scope: String) -> Result<Vec<Item>> {
        Ok(self.store()?.brief_sources(&scope).map_err(err)?.into_iter().map(|(id, v)| Item { id: hex(&id), text: v.body.text.unwrap_or_default(), trust: v.trust }).collect())
    }

    /// Keeps the brief your model wrote from `sources` (ids from `briefSources`); returns its id.
    #[napi]
    pub fn brief_put(&self, scope: String, text: String, embedding: Vec<f64>, sources: Vec<String>) -> Result<String> {
        let ids = sources.iter().map(|s| parse_hex(s)).collect::<Result<Vec<_>>>()?;
        Ok(hex(&self.store()?.brief_put(&scope, &text, &floats(&embedding), &ids).map_err(err)?))
    }

    /// The scope's brief, or null.
    #[napi]
    pub fn brief(&self, scope: String) -> Result<Option<Brief>> {
        Ok(self.store()?.brief(&scope).map_err(err)?.map(|b| Brief { id: hex(&b.memory_id), text: b.text, trust: b.trust, created_at: b.created_at, sources: b.sources.iter().map(hex).collect(), stale: b.stale }))
    }

    /// A consistent copy into `path`, a folder that becomes a store of its own; again into the
    /// same folder, only what changed is copied. Writes go on meanwhile.
    #[napi]
    pub fn snapshot(&self, path: String) -> Result<SnapshotReport> {
        let r = self.store()?.snapshot(&PathBuf::from(path)).map_err(err)?;
        Ok(SnapshotReport { files: r.files as u32, copied: r.copied as u32, extended: r.extended as u32, removed: r.removed as u32, bytes_written: r.bytes_written as i64 })
    }

    /// Offloaded archive files go to, and are fetched from, this folder (one per store).
    #[napi]
    pub fn set_cold_archive(&self, folder: String) -> Result<()> {
        self.store()?.set_cold_archive(std::sync::Arc::new(varvo_core::ColdFolder(folder.into()))).map_err(err)
    }

    /// Moves every archive file but the newest to the cold archive, leaving a stub for each.
    #[napi]
    pub fn offload_archive(&self) -> Result<ColdReport> {
        self.store()?.offload_archive().map(cold_report).map_err(err)
    }

    /// Brings every offloaded archive file back into the store and removes its copy.
    #[napi]
    pub fn fetch_archive(&self) -> Result<ColdReport> {
        self.store()?.fetch_archive().map(cold_report).map_err(err)
    }

    /// The stored embedding of a memory holding exactly `text`, or null: reuse it instead of
    /// calling your model again.
    #[napi]
    pub fn embedding_for(&self, text: String) -> Result<Option<Vec<f64>>> {
        Ok(self.store()?.embedding_for(&text).map_err(err)?.map(|e| e.into_iter().map(f64::from).collect()))
    }

    /// A memory's current version, or null if it is gone.
    #[napi]
    pub fn current(&self, id: String) -> Result<Option<Version>> {
        Ok(self.store()?.current(parse_hex(&id)?).map_err(err)?.map(|(_, _, v)| Version { text: v.body.text.unwrap_or_default(), level: v.level, trust: v.trust }))
    }

    /// A fuller version of a faded memory: `level` 0 is the verbatim one (the default).
    #[napi]
    pub fn recall_detail(&self, id: String, level: Option<u8>) -> Result<Option<Version>> {
        Ok(self.store()?.recall_detail(parse_hex(&id)?, level).map_err(err)?.map(|v| Version { text: v.body.text.unwrap_or_default(), level: v.level, trust: v.trust }))
    }

    /// What the memory said before a source rewrote it: the version its current one replaced (a
    /// keyed fact replaced, a correction, an addition); `null` after a fade or merge, or for a first
    /// version. Counts no use.
    #[napi]
    pub fn replaced_version(&self, id: String) -> Result<Option<Version>> {
        Ok(self.store()?.replaced_version(parse_hex(&id)?).map_err(err)?.map(|v| Version { text: v.body.text.unwrap_or_default(), level: v.level, trust: v.trust }))
    }

    /// Deletes a memory; the next `sleep` removes its content from every file.
    #[napi]
    pub fn delete(&self, id: String) -> Result<()> {
        self.store()?.delete(parse_hex(&id)?).map_err(err)
    }

    /// Maintenance while the agent is idle: compaction, expiry, purging deleted memories, off the
    /// main thread. With `gist(text, level, keep)`, a string or a promise of one, faded memories are
    /// shortened by it; without, nothing fades.
    #[napi(ts_return_type = "Promise<SleepReport>", ts_args_type = "gist?: (text: string, level: number, keep: string[]) => string | Promise<string>")]
    pub fn sleep(&self, gist: Option<Function<FnArgs<(String, u8, Vec<String>)>, Either<String, Promise<String>>>>) -> Result<AsyncTask<Sleep>> {
        let gist = gist.map(|f| f.build_threadsafe_function().callee_handled::<false>().build()).transpose()?;
        Ok(AsyncTask::new(Sleep(self.store()?.clone(), gist, None)))
    }

    /// `sleep` with the built-in Dialogue fade, no model needed: conversation memories written as
    /// `user: ...` / `assistant: ...` turns keep the user's words whole and lose the replies first.
    /// `user` names the user's role, `"user"` by default.
    #[napi(ts_return_type = "Promise<SleepReport>")]
    pub fn sleep_dialogue(&self, user: Option<String>) -> Result<AsyncTask<Sleep>> {
        Ok(AsyncTask::new(Sleep(self.store()?.clone(), None, Some(user.unwrap_or_else(|| "user".into())))))
    }

    /// Makes every write so far durable.
    #[napi]
    pub fn flush(&self) -> Result<()> {
        self.store()?.flush().map_err(err)?;
        let pending = std::mem::take(&mut *self.pending.lock().unwrap());
        pending.into_iter().try_for_each(|p| p.wait().map(|_| ())).map_err(err)
    }

    /// Flushes and closes the store; it can't be used after.
    #[napi]
    pub fn close(&mut self) -> Result<()> {
        if self.inner.is_none() {
            return Ok(());
        }
        self.flush()?;
        let s = self.inner.take().unwrap();
        // a sleep still running holds the store: it closes when that finishes
        match Arc::try_unwrap(s) {
            Ok(s) => s.close().map_err(err),
            Err(_) => Ok(()),
        }
    }

    /// Moves the agent clock forward, as if the agent had worked that long (for demos and tests).
    #[napi]
    pub fn advance_agent_clock(&self, seconds: f64) -> Result<()> {
        self.store()?.advance_agent_clock((seconds * 1e6) as i64);
        Ok(())
    }

    /// Checks new information about a memory, asking `judge(memory, new)` for "consistent",
    /// "contradicts" or "adds", and acts on it under the trust rules: "accessed", "noted",
    /// "rewritten" or "conflict_noted".
    #[napi]
    pub fn rewrite_on_surprise(&self, id: String, text: String, embedding: Vec<f64>, judge: Function<FnArgs<(String, String)>, String>, options: Option<WriteOptions>) -> Result<String> {
        let m = new_memory(text, &embedding, options.as_ref())?;
        Ok(match self.store()?.rewrite_on_surprise(parse_hex(&id)?, &m, &JsJudge(&judge)).map_err(err)? {
            varvo_core::Action::Accessed => "accessed",
            varvo_core::Action::Noted => "noted",
            varvo_core::Action::Rewritten { .. } => "rewritten",
            varvo_core::Action::ConflictNoted => "conflict_noted",
        }
        .into())
    }

    /// One sleep pass with `gist(text, level, keep)` writing the shorter versions, on this thread:
    /// it blocks the event loop while it runs, and `gist` must answer synchronously. An error or an
    /// empty answer falls back to truncation.
    #[napi]
    pub fn sleep_with(&self, gist: Function<FnArgs<(String, u8, Vec<String>)>, String>) -> Result<SleepReport> {
        Ok(report(self.store()?.sleep(&JsGister(&gist)).map_err(err)?))
    }

    /// The working-memory list, oldest first; recall adds what it returns.
    #[napi]
    pub fn focus(&self) -> Result<Vec<String>> {
        Ok(self.store()?.focus().iter().map(|e| hex(&e.memory_id)).collect())
    }

    /// Keeps a memory in focus until agent time `until` (microseconds), or for good.
    #[napi]
    pub fn focus_pin(&self, id: String, until: Option<i64>) -> Result<()> {
        self.store()?.focus_pin(parse_hex(&id)?, until.unwrap_or(i64::MAX));
        Ok(())
    }

    #[napi]
    pub fn focus_remove(&self, id: String) -> Result<()> {
        self.store()?.focus_remove(parse_hex(&id)?);
        Ok(())
    }

    /// A cached result of this exact tool call, or null (the tool must be in MANIFEST's cache.tools).
    #[napi]
    pub fn tool_get(&self, tool: String, args: String, env: Option<String>) -> Result<Option<ToolResult>> {
        let env = env.unwrap_or_default();
        Ok(self.store()?.tool_get(&varvo_core::ToolCall { tool: &tool, args: &args, env: &env }).map_err(err)?.map(|r| ToolResult { text: r.text, id: hex(&r.memory_id) }))
    }

    /// Caches a tool's result (null: it returned nothing); returns its id.
    #[napi]
    pub fn tool_put(&self, tool: String, args: String, result: Option<String>, embedding: Vec<f64>, options: Option<ToolOptions>) -> Result<String> {
        let (env, files, tags) = match options {
            Some(o) => (o.env.unwrap_or_default(), o.depends_on.unwrap_or_default(), o.tags.unwrap_or_default()),
            None => (String::new(), Vec::new(), Vec::new()),
        };
        let files: Vec<&std::path::Path> = files.iter().map(std::path::Path::new).collect();
        let tags: Vec<&str> = tags.iter().map(String::as_str).collect();
        Ok(hex(&self.store()?.tool_put(&varvo_core::ToolCall { tool: &tool, args: &args, env: &env }, result.as_deref(), &floats(&embedding), &files, &tags).map_err(err)?))
    }

    /// Deletes every cached result holding this tag; returns how many.
    #[napi]
    pub fn tool_invalidate(&self, tag: String) -> Result<u32> {
        Ok(self.store()?.tool_invalidate(&tag).map_err(err)? as u32)
    }

    /// What the store saved and spent, summed over every program that used it.
    #[napi]
    pub fn meter(&self) -> Result<Meter> {
        let u = self.store()?.meter();
        Ok(Meter { counters: u.counters.into_iter().map(|(k, v)| (k, v as i64)).collect(), tokenizers: u.tokenizers, recall_cost: u.recall_cost, helper_cost: u.helper_cost })
    }

    /// The meter in Prometheus' text format, with the memories, clusters and damaged gauges:
    /// what a `/metrics` endpoint serves.
    #[napi]
    pub fn metrics(&self) -> Result<String> {
        self.store()?.metrics().map_err(err)
    }

    #[napi]
    pub fn stats(&self) -> Result<Stats> {
        let s = self.store()?;
        Ok(Stats { memories: s.memories().map_err(err)?.len() as u32, clusters: s.cluster_count() as u32, owner: s.is_owner(), damaged: s.damaged().len() as u32, agent_hours: s.agent_time() as f64 / 3.6e9 })
    }
}

/// A sleep off the main thread: with a JS summarizer, the built-in Dialogue fade, or neither.
pub struct Sleep(Arc<varvo_core::Store>, Option<GistFn>, Option<String>);

impl Task for Sleep {
    type Output = varvo_core::SleepReport;
    type JsValue = SleepReport;

    fn compute(&mut self) -> Result<Self::Output> {
        match self.1.take() {
            Some(f) => self.0.sleep(&AsyncGister(f)).map_err(err),
            None if self.2.is_some() => self.0.sleep(&varvo_core::Dialogue { user: self.2.clone().unwrap_or_default() }).map_err(err),
            None => self.0.sleep(&varvo_core::Keep).map_err(err),
        }
    }

    fn resolve(&mut self, _: Env, r: Self::Output) -> Result<Self::JsValue> {
        Ok(report(r))
    }
}
