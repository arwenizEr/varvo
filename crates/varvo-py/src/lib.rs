//! Python bindings for Varvo: just enough for the benchmarks.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use varvo_core::format::{new_id, Id};
use varvo_core::{Manifest, NewMemory, Pending, RecallOpts};
use std::path::PathBuf;

fn err(e: varvo_core::Error) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn hex(id: &Id) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

fn parse_hex(s: &str) -> Option<Id> {
    let mut id = [0u8; 16];
    for (i, b) in id.iter_mut().enumerate() {
        *b = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    (s.len() == 32).then_some(id)
}

fn memory(text: String, embedding: Vec<f32>, trust: u8, source_kind: u8, provenance: &str) -> NewMemory {
    NewMemory { text, embedding, class: 0, source_kind, trust, importance: 0, provenance: provenance.into(), session_no: 0, keep: Vec::new(), cache_key: None, links: Vec::new(), entities: Vec::new(), sources: Vec::new(), terms: Vec::new(), ttl_seconds: None, media: None }
}

/// (id, text, score, similarity, trust, level) of one recalled memory.
type HitRow = (String, String, f64, f32, u8, u8);

/// A class by name.
const SOURCE: [&str; 6] = ["user", "agent", "tool", "web", "derived", "system"];

fn source_no(name: &str) -> PyResult<u8> {
    SOURCE.iter().position(|n| *n == name).map(|i| i as u8).ok_or_else(|| PyRuntimeError::new_err(format!("unknown source {name}")))
}

fn class_no(name: &str) -> PyResult<u8> {
    Ok(match name {
        "normal" => 0,
        "pinned" => 1,
        "cache" => 2,
        "episode" => 3,
        _ => return Err(PyRuntimeError::new_err("memory_class is normal, pinned, cache or episode")),
    })
}

/// (id, text, trust) of a version.
/// Embeddings as a list of lists, or as one 2-D array (NumPy and anything with `astype` and
/// `tobytes`), `n` rows: an array crosses as one block of float32 bytes, not a float at a time.
fn rows(e: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<Vec<f32>>> {
    if !(e.hasattr("astype")? && e.hasattr("tobytes")?) {
        return e.extract();
    }
    let b = e.call_method1("astype", ("<f4",))?.call_method0("tobytes")?;
    let b = b.cast::<pyo3::types::PyBytes>()?.as_bytes();
    if n == 0 && b.is_empty() {
        return Ok(Vec::new());
    }
    if n == 0 || b.len() % (4 * n) != 0 {
        return Err(PyRuntimeError::new_err("embeddings: one row of float32 per text"));
    }
    Ok(b.chunks_exact(b.len() / n).map(|r| r.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).collect())
}

fn brief(v: varvo_core::format::VersionRecord) -> (String, String, u8) {
    (hex(&v.memory_id), v.body.text.unwrap_or_default(), v.trust)
}

/// A Python callable `judge(memory_text, new_text)` returning "consistent", "adds" or
/// "contradicts". Anything else, or a raised error, counts as "adds": kept as a note, nothing
/// overwritten.
struct PyJudge(Py<PyAny>);

impl varvo_core::Judge for PyJudge {
    fn judge(&self, memory: &str, new: &str) -> varvo_core::Outcome {
        let said = Python::attach(|py| self.0.call1(py, (memory, new)).and_then(|r| r.extract::<String>(py)).unwrap_or_default());
        match said.as_str() {
            "consistent" => varvo_core::Outcome::Consistent,
            "contradicts" => varvo_core::Outcome::Contradicts,
            _ => varvo_core::Outcome::Adds,
        }
    }
}

/// A Python callable `gist(text, level, keep)` that writes a shorter version (level 1 trims,
/// 2 gists, 3 merges several texts joined by newlines). An error or an empty reply falls back to
/// truncation; sleep itself checks that every keep string survived.
struct PyGister(Py<PyAny>);

impl PyGister {
    fn ask(&self, text: &str, level: u8, keep: &[String]) -> Option<String> {
        Python::attach(|py| self.0.call1(py, (text, level, keep.to_vec())).and_then(|r| r.extract::<String>(py)).ok()).filter(|t| !t.trim().is_empty())
    }
}

impl varvo_core::Gister for PyGister {
    fn shorten(&self, text: &str, level: u8, keep: &[String]) -> String {
        self.ask(text, level, keep).unwrap_or_else(|| varvo_core::Truncate.shorten(text, level, keep))
    }
    fn merge(&self, texts: &[String], keep: &[String]) -> String {
        self.ask(&texts.join("\n"), 3, keep).unwrap_or_else(|| varvo_core::Truncate.merge(texts, keep))
    }
}

/// A cold archive written in Python: an object with `put(name, data) -> location`,
/// `get(location) -> bytes` and `remove(location)`.
struct PyCold(Py<PyAny>);

impl varvo_core::ColdArchive for PyCold {
    fn put(&self, name: &str, bytes: &[u8]) -> std::io::Result<String> {
        Python::attach(|py| self.0.call_method1(py, "put", (name, pyo3::types::PyBytes::new(py, bytes))).and_then(|r| r.extract::<String>(py))).map_err(std::io::Error::other)
    }
    fn get(&self, location: &str) -> std::io::Result<Vec<u8>> {
        Python::attach(|py| self.0.call_method1(py, "get", (location,)).and_then(|r| r.extract::<Vec<u8>>(py))).map_err(std::io::Error::other)
    }
    fn remove(&self, location: &str) -> std::io::Result<()> {
        Python::attach(|py| self.0.call_method1(py, "remove", (location,)).map(|_| ())).map_err(std::io::Error::other)
    }
}

/// A folder path, or an object with put, get and remove.
fn cold_archive(py: Python<'_>, cold: Py<PyAny>) -> std::sync::Arc<dyn varvo_core::ColdArchive> {
    match cold.extract::<PathBuf>(py) {
        Ok(folder) => std::sync::Arc::new(varvo_core::ColdFolder(folder)),
        Err(_) => std::sync::Arc::new(PyCold(cold)),
    }
}

fn cold_report(r: varvo_core::ColdReport) -> std::collections::HashMap<&'static str, u64> {
    [("files", r.files as u64), ("bytes", r.bytes)].into()
}

#[pyclass(name = "Store", frozen)]
struct PyStore {
    /// Read-locked by every call, so calls from several threads (and a callback calling back into
    /// the store) run at once; only `close` and `take_over` take it whole.
    inner: std::sync::RwLock<Option<varvo_core::Store>>,
    /// Writes not yet known durable; `flush` waits for them and reports the first failure.
    pending: std::sync::Mutex<Vec<Pending>>,
}

struct StoreRef<'a>(std::sync::RwLockReadGuard<'a, Option<varvo_core::Store>>);

impl std::ops::Deref for StoreRef<'_> {
    type Target = varvo_core::Store;
    fn deref(&self) -> &varvo_core::Store {
        self.0.as_ref().expect("checked open in PyStore::store")
    }
}

impl PyStore {
    fn store(&self) -> PyResult<StoreRef<'_>> {
        let g = self.inner.read().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            return Err(PyRuntimeError::new_err("store is closed"));
        }
        Ok(StoreRef(g))
    }

    fn new(s: varvo_core::Store) -> Self {
        PyStore { inner: std::sync::RwLock::new(Some(s)), pending: Default::default() }
    }
}

/// A key from Python's arguments, held for one call and zeroed after it.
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

/// `passphrase`, or `key` (32 bytes) named `key_id`: at most one; none for a plain store.
fn owned_key(passphrase: Option<String>, key: Option<Vec<u8>>, key_id: Option<String>) -> PyResult<Option<OwnedKey>> {
    match (passphrase, key) {
        (None, None) => Ok(None),
        (Some(p), None) => Ok(Some(OwnedKey::Pass(zeroize::Zeroizing::new(p.into_bytes())))),
        (None, Some(k)) => {
            let k: [u8; 32] = k.as_slice().try_into().map_err(|_| PyRuntimeError::new_err("key is 32 bytes"))?;
            Ok(Some(OwnedKey::Ext(key_id.unwrap_or_else(|| "external".into()), zeroize::Zeroizing::new(k))))
        }
        (Some(_), Some(_)) => Err(PyRuntimeError::new_err("give passphrase or key, not both")),
    }
}

#[pymethods]
impl PyStore {
    #[staticmethod]
    #[pyo3(signature = (path, model_id, dims, target_records=None, strength_weight=None, encoding=None, passphrase=None, key=None, key_id=None, rotation_seed=None))]
    #[allow(clippy::too_many_arguments)]
    fn create(path: PathBuf, model_id: &str, dims: u16, target_records: Option<u32>, strength_weight: Option<f64>, encoding: Option<&str>, passphrase: Option<String>, key: Option<Vec<u8>>, key_id: Option<String>, rotation_seed: Option<u64>) -> PyResult<Self> {
        let mut m = Manifest::new(model_id, dims, new_id(), varvo_core::store::now_micros());
        match encoding {
            None => {}
            Some(e @ ("float16" | "int8")) => m.embedding.encoding = e.into(),
            Some(_) => return Err(PyRuntimeError::new_err("encoding is float16 or int8")),
        }
        if let Some(t) = target_records {
            m.clusters.target_records = t;
        }
        if let Some(w) = strength_weight {
            m.recall.strength_weight = w;
        }
        if rotation_seed.is_some() {
            m.embedding.rotation = rotation_seed; // stores built alike recall alike
        }
        let s = match owned_key(passphrase, key, key_id)? {
            Some(k) => varvo_core::Store::create_encrypted(&path, &m, k.key()),
            None => varvo_core::Store::create(&path, &m),
        };
        Ok(PyStore::new(s.map_err(err)?))
    }

    /// Copies the plain store at `path` into `to`, a new folder, as an encrypted store that the
    /// passphrase or key opens. Returns `memories`, `segments`, `records`, `archive_blocks` and
    /// `damaged_skipped`. The plain store is left as it was.
    #[staticmethod]
    #[pyo3(signature = (path, to, passphrase=None, key=None, key_id=None))]
    fn encrypt_into(path: PathBuf, to: PathBuf, passphrase: Option<String>, key: Option<Vec<u8>>, key_id: Option<String>) -> PyResult<std::collections::HashMap<&'static str, usize>> {
        let k = owned_key(passphrase, key, key_id)?.ok_or_else(|| PyRuntimeError::new_err("give passphrase or key"))?;
        let r = varvo_core::Store::encrypt_into(&path, &to, k.key()).map_err(err)?;
        Ok([("memories", r.memories), ("segments", r.segments), ("records", r.records), ("archive_blocks", r.archive_blocks), ("damaged_skipped", r.damaged_skipped)].into())
    }

    /// Copies the store at `path`, in Silt's format (Varvo's first name), into `to`, a new folder,
    /// in Varvo's; an encrypted one needs its passphrase or key, which opens the copy too. Returns
    /// `memories`, `segments`, `records`, `archive_blocks` and `keys_recomputed`. The Silt store
    /// is left as it was.
    #[staticmethod]
    #[pyo3(signature = (path, to, passphrase=None, key=None))]
    fn migrate(path: PathBuf, to: PathBuf, passphrase: Option<String>, key: Option<Vec<u8>>) -> PyResult<std::collections::HashMap<&'static str, usize>> {
        let k = owned_key(passphrase, key, None)?;
        let r = varvo_core::Store::migrate(&path, &to, k.as_ref().map(|k| k.key())).map_err(err)?;
        Ok([("memories", r.memories), ("segments", r.segments), ("records", r.records), ("archive_blocks", r.archive_blocks), ("keys_recomputed", r.keys_recomputed)].into())
    }

    /// Wraps an encrypted store's data key with a new passphrase or key; the store must be closed.
    #[staticmethod]
    #[pyo3(signature = (path, passphrase=None, key=None, new_passphrase=None, new_key=None, new_key_id=None))]
    fn change_key(path: PathBuf, passphrase: Option<String>, key: Option<Vec<u8>>, new_passphrase: Option<String>, new_key: Option<Vec<u8>>, new_key_id: Option<String>) -> PyResult<()> {
        let old = owned_key(passphrase, key, None)?.ok_or_else(|| PyRuntimeError::new_err("give the store's passphrase or key"))?;
        let new = owned_key(new_passphrase, new_key, new_key_id)?.ok_or_else(|| PyRuntimeError::new_err("give new_passphrase or new_key"))?;
        varvo_core::Store::change_key(&path, old.key(), new.key()).map_err(err)
    }

    /// Changes one setting of a closed store, by its dotted path in MANIFEST
    /// (`cost.input_per_million_tokens`, `cache.tools.search`); `value` is JSON or a plain string.
    #[staticmethod]
    fn set_setting(path: PathBuf, key: &str, value: &str) -> PyResult<()> {
        varvo_core::Store::set_setting(&path, key, value).map_err(err)
    }

    /// Opens as the owner; an encrypted store needs its `passphrase` or `key`.
    #[staticmethod]
    #[pyo3(signature = (path, passphrase=None, key=None))]
    fn open(path: PathBuf, passphrase: Option<String>, key: Option<Vec<u8>>) -> PyResult<Self> {
        let s = match owned_key(passphrase, key, None)? {
            Some(k) => varvo_core::Store::open_with_key(&path, k.key()),
            None => varvo_core::Store::open(&path),
        };
        Ok(PyStore::new(s.map_err(err)?))
    }

    /// Opens as the owner if no other program does, otherwise as a guest that queues its writes.
    #[staticmethod]
    #[pyo3(signature = (path, passphrase=None, key=None))]
    fn join(path: PathBuf, passphrase: Option<String>, key: Option<Vec<u8>>) -> PyResult<Self> {
        let s = match owned_key(passphrase, key, None)? {
            Some(k) => varvo_core::Store::join_with_key(&path, k.key()),
            None => varvo_core::Store::join(&path),
        };
        Ok(PyStore::new(s.map_err(err)?))
    }

    fn is_owner(&self) -> PyResult<bool> {
        Ok(self.store()?.is_owner())
    }

    /// A guest becomes the owner if the owner has gone. Returns whether this program owns the store.
    fn take_over(&self, py: Python<'_>) -> PyResult<bool> {
        self.flush(py)?;
        let mut g = self.inner.write().unwrap_or_else(|e| e.into_inner());
        g.as_mut().ok_or_else(|| PyRuntimeError::new_err("store is closed"))?.take_over().map_err(err)
    }

    /// Returns the new memory's id (hex). Durable after `flush`. `keep`: exact strings every
    /// shorter version must still contain; `importance`: 0 normal, 1 important, 2 critical.
    /// `memory_class`: "normal", "pinned" (never fades; trust 3 only), "cache" (expires; give
    /// `cache_key=(tool, args)` to find it with `cache_get`) or "episode". `session_no` groups
    /// memories for `replay`.
    #[pyo3(signature = (text, embedding, trust=3, source_kind=0, provenance="{\"origin\":\"python\"}", keep=Vec::new(), importance=0, session_no=0, memory_class="normal", cache_key=None, links=Vec::new(), entities=Vec::new(), scope=None, unique=false, media=None))]
    #[allow(clippy::too_many_arguments)] // mirrors NewMemory's fields
    fn write(&self, py: Python<'_>, text: String, embedding: Vec<f32>, trust: u8, source_kind: u8, provenance: &str, keep: Vec<String>, importance: u8, session_no: u64, memory_class: &str, cache_key: Option<(String, String)>, links: Vec<String>, entities: Vec<String>, scope: Option<String>, unique: bool, media: Option<String>) -> PyResult<String> {
        let cache_key = cache_key.map(|(tool, args)| varvo_core::lookups::cache_key(&tool, &args));
        let links = links.iter().map(|l| parse_hex(l).ok_or_else(|| PyRuntimeError::new_err("a link is a 32-digit hex id"))).collect::<PyResult<Vec<_>>>()?;
        let terms = scope.iter().map(|s| varvo_core::scope_term(s)).collect();
        let m = NewMemory { keep, importance, session_no, class: class_no(memory_class)?, cache_key, links, entities, terms, media, ..memory(text, embedding, trust, source_kind, provenance) };
        // unique: a memory already holding exactly this text is used instead
        let (id, p) = if unique {
            match py.detach(|| self.store()?.write_unique(&m).map_err(err))? {
                (id, varvo_core::Unique::Written(p)) => (id, p),
                (id, _) => return Ok(hex(&id)),
            }
        } else {
            py.detach(|| self.store()?.write(&m).map_err(err))?
        };
        let mut held = self.pending.lock().unwrap();
        held.push(p);
        // each resolves within one group commit: wait on them here, so the list stays short and a
        // failed write is reported soon, not at the next flush
        if held.len() >= 4096 {
            let full = std::mem::take(&mut *held);
            drop(held);
            py.detach(|| full.into_iter().try_for_each(|p| p.wait().map(|_| ())).map_err(err))?;
        }
        Ok(hex(&id))
    }

    /// A fact with a key, what it is about without its value ("maya | city"): a memory already
    /// holding the key is replaced, trust rules allowing, with the old version archived. Returns
    /// `(id, what)`: "written", "seen" (it said this already), "replaced", or "noted" (a less
    /// trusted source: a conflict note, the memory unchanged).
    #[pyo3(signature = (key, text, embedding, trust=3, source_kind=0, provenance="{\"origin\":\"python\"}", session_no=0, importance=0))]
    #[allow(clippy::too_many_arguments)]
    fn write_keyed(&self, py: Python<'_>, key: &str, text: String, embedding: Vec<f32>, trust: u8, source_kind: u8, provenance: &str, session_no: u64, importance: u8) -> PyResult<(String, &'static str)> {
        let m = NewMemory { session_no, importance, ..memory(text, embedding, trust, source_kind, provenance) };
        let (id, what) = py.detach(|| self.store()?.write_keyed(key, &m).map_err(err))?;
        Ok((hex(&id), match what {
            varvo_core::Keyed::Written => "written",
            varvo_core::Keyed::Seen => "seen",
            varvo_core::Keyed::Replaced => "replaced",
            varvo_core::Keyed::Noted => "noted",
        }))
    }

    /// The keyed facts held about `subject`, as `(key, text, id)`: show them to the model that
    /// writes keys, so it writes the same key again.
    fn facts_about(&self, subject: &str) -> PyResult<Vec<(String, String, String)>> {
        Ok(self.store()?.facts_about(subject).map_err(err)?.into_iter().map(|(k, v)| (k, v.body.text.unwrap_or_default(), hex(&v.memory_id))).collect())
    }

    /// The key a live keyed fact holds, or None for a memory written without one.
    fn key_of(&self, id: &str) -> PyResult<Option<String>> {
        let id = parse_hex(id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        self.store()?.key_of(id).map_err(err)
    }

    /// The held key a fact written with `key` would replace, or None: the key itself, or the same
    /// subject's key whose property words hold this one's or are held by them.
    fn key_held(&self, key: &str) -> PyResult<Option<String>> {
        self.store()?.key_held(key).map_err(err)
    }

    /// The subjects of keyed facts that `text` names (runs of one to five of its words, as written
    /// or without punctuation).
    #[pyo3(signature = (text, own=None))]
    fn subjects_named_in(&self, text: &str, own: Option<&str>) -> PyResult<Vec<String>> {
        Ok(self.store()?.subjects_named_in(text, own))
    }

    /// The keyed facts about the subjects `texts` name, then about the subjects those name, up to
    /// `hops` times (the walk), as `(key, text, id)`: for a question that names only the first
    /// entity of a chain. `min_trust`, `sources` and `agents` keep only the facts that pass, as in
    /// `search`.
    #[pyo3(signature = (texts, hops=2, min_trust=0, sources=None, agents=None))]
    fn facts_named_in(&self, py: Python<'_>, texts: Vec<String>, hops: usize, min_trust: u8, sources: Option<Vec<String>>, agents: Option<Vec<String>>) -> PyResult<Vec<(String, String, String)>> {
        let filter = varvo_core::Filter { min_trust, sources: sources.map(|v| v.iter().map(|n| source_no(n)).collect()).transpose()?, agents, ..Default::default() };
        Ok(py.detach(|| self.store()?.facts_named_in(&texts, hops).map_err(err))?.into_iter().filter(|(_, v)| filter.allows(v)).map(|(k, v)| (k, v.body.text.unwrap_or_default(), hex(&v.memory_id))).collect())
    }

    #[pyo3(signature = (texts, embeddings, trust=3, source_kind=0, provenance="{\"origin\":\"python\"}"))]
    fn write_many(&self, py: Python<'_>, texts: Vec<String>, embeddings: &Bound<'_, PyAny>, trust: u8, source_kind: u8, provenance: &str) -> PyResult<Vec<String>> {
        let embeddings = rows(embeddings, texts.len())?;
        if texts.len() != embeddings.len() {
            return Err(PyRuntimeError::new_err("texts and embeddings differ in length"));
        }
        let ms: Vec<NewMemory> = texts.into_iter().zip(embeddings).map(|(t, e)| memory(t, e, trust, source_kind, provenance)).collect();
        Ok(py.detach(|| self.store()?.write_many(&ms).map_err(err))?.iter().map(hex).collect())
    }

    /// Returns (id, text, score, similarity, trust, level) per hit, best first. A level above 0 is a
    /// shortened version; `recall_detail` returns a fuller one.
    #[pyo3(signature = (text, embedding, k=10, probe=None, meaning_weight=None))]
    fn recall(&self, py: Python<'_>, text: &str, embedding: Vec<f32>, k: usize, probe: Option<usize>, meaning_weight: Option<f64>) -> PyResult<Vec<HitRow>> {
        let hits = py.detach(|| self.store()?.recall(text, &embedding, RecallOpts { k, probe, meaning_weight }).map_err(err))?;
        Ok(hits.into_iter().map(|h| (hex(&h.memory_id), h.text, h.score, h.similarity, h.trust, h.level)).collect())
    }

    /// Recall with filters and an optional reranker, each hit a dict that can be cited: `id`,
    /// `text`, `score`, `similarity`, `trust`, `level`, `version_id`, `source`, `provenance`,
    /// `created_at`. `rerank(cue, texts) -> scores` scores the top `rerank_depth`, and the `k` it
    /// scores highest are returned; a reranker whose `with_ids` is true is called as
    /// `rerank(cue, texts, ids)`, ids being each hit's (memory id, version id). Sources are "user", "agent", "tool", "web", "derived", "system".
    #[pyo3(signature = (text, embedding, k=10, probe=None, meaning_weight=None, min_trust=0, classes=None, sources=None, session=None, created_after=None, created_before=None, rerank=None, rerank_depth=50, agents=None, kinds=None))]
    #[allow(clippy::too_many_arguments)] // mirrors the filter's fields
    fn search<'py>(&self, py: Python<'py>, text: &str, embedding: Vec<f32>, k: usize, probe: Option<usize>, meaning_weight: Option<f64>, min_trust: u8, classes: Option<Vec<String>>, sources: Option<Vec<String>>, session: Option<u64>, created_after: Option<i64>, created_before: Option<i64>, rerank: Option<Py<PyAny>>, rerank_depth: usize, agents: Option<Vec<String>>, kinds: Option<Vec<String>>) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
        let filter = varvo_core::Filter {
            min_trust,
            classes: classes.map(|c| c.iter().map(|n| class_no(n)).collect()).transpose()?,
            sources: sources.map(|v| v.iter().map(|n| source_no(n)).collect()).transpose()?,
            session,
            created_after,
            created_before,
            agents,
            kinds,
        };
        let failed: std::sync::Mutex<Option<PyErr>> = Default::default();
        // recall runs without the GIL; only the reranker's call takes it back
        let call = |cue: &str, hits: &[varvo_core::Hit]| -> Vec<f64> { Python::attach(|py| {
            let f = rerank.as_ref().unwrap();
            let texts: Vec<&str> = hits.iter().map(|h| h.text.as_str()).collect();
            // a reranker with `with_ids` also gets each hit's (memory id, version id), for its caches
            let with_ids = f.getattr(py, "with_ids").and_then(|w| w.is_truthy(py)).unwrap_or(false);
            let called = if with_ids {
                let ids: Vec<(String, String)> = hits.iter().map(|h| (hex(&h.memory_id), hex(&h.version_id))).collect();
                f.call1(py, (cue, texts, ids))
            } else {
                f.call1(py, (cue, texts))
            };
            match called.and_then(|r| r.extract::<Vec<f64>>(py)) {
                Ok(s) => s,
                Err(e) => {
                    *failed.lock().unwrap() = Some(e);
                    vec![0.0; hits.len()] // keeps recall's order; the error is raised below
                }
            }
        }) };
        let opts = RecallOpts { k, probe, meaning_weight };
        let hits = py.detach(|| {
            let r: Option<(varvo_core::Reranker, usize)> = rerank.is_some().then_some((&call as varvo_core::Reranker, rerank_depth));
            self.store()?.recall_with(text, &embedding, opts, &filter, r).map_err(err)
        })?;
        if let Some(e) = failed.lock().unwrap().take() {
            return Err(e);
        }
        hits.into_iter()
            .map(|h| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("id", hex(&h.memory_id))?;
                d.set_item("text", h.text)?;
                d.set_item("score", h.score)?;
                d.set_item("similarity", h.similarity)?;
                d.set_item("trust", h.trust)?;
                d.set_item("level", h.level)?;
                d.set_item("version_id", hex(&h.version_id))?;
                d.set_item("source", SOURCE.get(h.source_kind as usize).copied().unwrap_or("?"))?;
                d.set_item("provenance", h.provenance)?;
                d.set_item("created_at", h.created_at)?;
                d.set_item("media", h.media)?;
                d.set_item("stale", h.stale)?;
                Ok(d)
            })
            .collect()
    }

    /// Keeps a model's answer to `question`, made from the memories `sources` (ids); returns its id
    ///.
    fn answer_put(&self, py: Python<'_>, question: &str, model: &str, answer: &str, embedding: Vec<f32>, sources: Vec<String>) -> PyResult<String> {
        let ids = sources.iter().map(|l| parse_hex(l).ok_or_else(|| PyRuntimeError::new_err("a source is a 32-digit hex id"))).collect::<PyResult<Vec<_>>>()?;
        Ok(hex(&py.detach(|| self.store()?.answer_put(question, model, answer, &embedding, &ids).map_err(err))?))
    }

    /// The kept answer, or `None` if any of its sources changed, or (given `recalled`, the ids
    /// your recall returns now) they aren't exactly its sources.
    #[pyo3(signature = (question, model, recalled=None))]
    fn answer_get(&self, question: &str, model: &str, recalled: Option<Vec<String>>) -> PyResult<Option<String>> {
        let ids = recalled.map(|r| r.iter().map(|l| parse_hex(l).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))).collect::<PyResult<Vec<_>>>()).transpose()?;
        self.store()?.answer_get(question, model, ids.as_deref()).map_err(err)
    }

    /// `answer_get` for a question put another way: the exact question first, then an answer the
    /// same model made from exactly the memories `recalled` (your recall's ids for this question),
    /// still unchanged, whose embedding is close to this question's (`cache.answer_similarity`).
    fn answer_get_like(&self, question: &str, embedding: Vec<f32>, model: &str, recalled: Vec<String>) -> PyResult<Option<String>> {
        let ids = recalled.iter().map(|l| parse_hex(l).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))).collect::<PyResult<Vec<_>>>()?;
        self.store()?.answer_get_like(question, &embedding, model, &ids).map_err(err)
    }

    /// Every live memory about this entity, by id.
    fn with_entity(&self, name: &str) -> PyResult<Vec<String>> {
        Ok(self.store()?.with_entity(name).map_err(err)?.iter().map(hex).collect())
    }

    /// The memories connected to one through links and shared entities, breadth first:
    /// `(id, depth)` pairs, at most `limit`.
    #[pyo3(signature = (memory_id, depth=2, limit=50))]
    fn related(&self, memory_id: &str, depth: usize, limit: usize) -> PyResult<Vec<(String, usize)>> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        Ok(self.store()?.related(id, depth, limit).map_err(err)?.iter().map(|(i, d)| (hex(i), *d)).collect())
    }

    /// A named state's `(value, version)`, or `None`.
    fn get_state(&self, name: &str) -> PyResult<Option<(String, String)>> {
        Ok(self.store()?.get_state(name).map_err(err)?.map(|(t, v)| (t, hex(&v))))
    }

    /// Sets a named state to `value` if its version is still `expected` (None for a new one), and
    /// returns the new version. Raises "Stale" if another write got there first: read and retry.
    #[pyo3(signature = (name, value, embedding, expected=None, trust=2, source_kind=1, provenance="{\"origin\":\"python\"}"))]
    #[allow(clippy::too_many_arguments)]
    fn put_state(&self, py: Python<'_>, name: &str, value: String, embedding: Vec<f32>, expected: Option<&str>, trust: u8, source_kind: u8, provenance: &str) -> PyResult<String> {
        let expected = expected.map(|e| parse_hex(e).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex version"))).transpose()?;
        let m = memory(value, embedding, trust, source_kind, provenance);
        Ok(hex(&py.detach(|| self.store()?.put_state(name, &m, expected).map_err(err))?))
    }

    /// One sleep pass. `gist(text, level, keep)` writes the shorter versions; `gist="dialogue"` uses
    /// the built-in Dialogue fade (no model: a chat round keeps the user's words); without it nothing
    /// fades or merges (`Keep`), and the rest of the housekeeping still runs. `user` names the
    /// user's role for the Dialogue fade ("user" by default). Returns what it did.
    #[pyo3(signature = (gist=None, user="user"))]
    fn sleep(&self, py: Python<'_>, gist: Option<Py<PyAny>>, user: &str) -> PyResult<std::collections::HashMap<&'static str, usize>> {
        let dialogue = gist.as_ref().is_some_and(|g| Python::attach(|py| g.extract::<String>(py).is_ok_and(|s| s == "dialogue")));
        let r = py.detach(|| match gist {
            _ if dialogue => self.store()?.sleep(&varvo_core::Dialogue { user: user.into() }).map_err(err),
            Some(f) => self.store()?.sleep(&PyGister(f)).map_err(err),
            None => self.store()?.sleep(&varvo_core::Keep).map_err(err),
        })?;
        Ok([("faded", r.faded), ("merged", r.merged), ("expired", r.expired), ("compacted", r.compacted), ("pointers_added", r.pointers_added), ("pointers_retired", r.pointers_retired), ("purged", r.purged)].into())
    }

    /// Token vectors cached for each `(memory id, version id)` (hex) by `model`, `dims` numbers a
    /// token: little-endian float32 bytes (token count × dims), or None for a miss. A
    /// late-interaction reranker reads these instead of embedding the texts again.
    fn token_vectors<'py>(&self, py: Python<'py>, model: &str, dims: u16, asked: Vec<(String, String)>) -> PyResult<Vec<Option<Bound<'py, pyo3::types::PyBytes>>>> {
        let asked = asked.iter().map(|(m, v)| Ok((parse_hex(m).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?, parse_hex(v).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?))).collect::<PyResult<Vec<_>>>()?;
        let got = py.detach(|| self.store()?.token_vectors(model, dims, &asked).map_err(err))?;
        Ok(got.into_iter().map(|r| r.map(|r| pyo3::types::PyBytes::new(py, &r.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))).collect())
    }

    /// Keeps token vectors for later recalls: each `(memory id, version id, rows)`, rows as
    /// little-endian float32 bytes, `dims` numbers a token. Stored as int8 within
    /// `tokens.cache_mb` and the free-space floor. Returns how many were taken (0 for a guest).
    fn keep_token_vectors(&self, py: Python<'_>, model: &str, dims: u16, items: Vec<(String, String, Vec<u8>)>) -> PyResult<usize> {
        let items = items
            .into_iter()
            .map(|(m, v, b)| {
                let bad = || PyRuntimeError::new_err("not a 32-digit hex id");
                if b.len() % 4 != 0 {
                    return Err(PyRuntimeError::new_err("rows must be float32 bytes"));
                }
                Ok((parse_hex(&m).ok_or_else(bad)?, parse_hex(&v).ok_or_else(bad)?, b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let refs: Vec<(Id, Id, &[f32])> = items.iter().map(|(m, v, r)| (*m, *v, &r[..])).collect();
        py.detach(|| self.store()?.keep_token_vectors(model, dims, &refs).map_err(err))
    }

    /// Keeps a model's KV cache for one memory: `bytes` (any serialization) for the version
    /// `version_id` of `memory_id` (hex), under `key` (name the model and what came before the
    /// memory in the prompt). Replaces what the memory had. False, writing nothing, for a guest,
    /// with `kv.cache_mb` 0, past the budget, or near a full disk.
    fn kv_put(&self, py: Python<'_>, memory_id: &str, version_id: &str, key: &str, bytes: &[u8]) -> PyResult<bool> {
        let bad = || PyRuntimeError::new_err("not a 32-digit hex id");
        let (m, v) = (parse_hex(memory_id).ok_or_else(bad)?, parse_hex(version_id).ok_or_else(bad)?);
        py.detach(|| self.store()?.kv_put(m, v, key, bytes).map_err(err))
    }

    /// Keeps `bytes`, a model's KV for a prompt's fixed start, under `key` (name the model and the
    /// start). The same refusals as `kv_put`; evicted before memories' KV, least recently used first.
    fn kv_put_start(&self, py: Python<'_>, key: &str, bytes: &[u8]) -> PyResult<bool> {
        py.detach(|| self.store()?.kv_put_start(key, bytes).map_err(err))
    }

    /// The bytes `kv_put_start` kept under `key`, or None: never kept, evicted or damaged.
    fn kv_get_start<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Option<Bound<'py, pyo3::types::PyBytes>>> {
        let got = py.detach(|| self.store()?.kv_get_start(key).map_err(err))?;
        Ok(got.map(|b| pyo3::types::PyBytes::new(py, &b)))
    }

    /// The bytes `kv_put` kept for exactly (memory, version, key), or None: never kept, another
    /// version or key, evicted, damaged, or the memory deleted or changed since.
    fn kv_get<'py>(&self, py: Python<'py>, memory_id: &str, version_id: &str, key: &str) -> PyResult<Option<Bound<'py, pyo3::types::PyBytes>>> {
        let bad = || PyRuntimeError::new_err("not a 32-digit hex id");
        let (m, v) = (parse_hex(memory_id).ok_or_else(bad)?, parse_hex(version_id).ok_or_else(bad)?);
        let got = py.detach(|| self.store()?.kv_get(m, v, key).map_err(err))?;
        Ok(got.map(|b| pyo3::types::PyBytes::new(py, &b)))
    }

    /// Counts one use of each memory the agent actually used (hex ids), for strength; unknown ids are skipped. Returns how many counted.
    fn used(&self, py: Python<'_>, memory_ids: Vec<String>) -> PyResult<usize> {
        let ids = memory_ids.iter().map(|i| parse_hex(i).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))).collect::<PyResult<Vec<_>>>()?;
        py.detach(|| self.store()?.used(&ids).map_err(err))
    }

    /// Deletes a memory by its hex id; the next `sleep` removes its content from every file.
    fn delete(&self, py: Python<'_>, memory_id: &str) -> PyResult<()> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        py.detach(|| self.store()?.delete(id).map_err(err))
    }

    /// Checks new information about a memory and acts on the judge's verdict: "accessed", "noted", "rewritten" or "conflict_noted".
    #[pyo3(signature = (memory_id, text, embedding, judge, trust=3, source_kind=0, provenance="{\"origin\":\"python\"}"))]
    fn rewrite_on_surprise(&self, py: Python<'_>, memory_id: &str, text: String, embedding: Vec<f32>, judge: Py<PyAny>, trust: u8, source_kind: u8, provenance: &str) -> PyResult<&'static str> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        let m = memory(text, embedding, trust, source_kind, provenance);
        let judge = PyJudge(judge); // takes the GIL back only to ask
        Ok(match py.detach(|| self.store()?.rewrite_on_surprise(id, &m, &judge).map_err(err))? {
            varvo_core::Action::Accessed => "accessed",
            varvo_core::Action::Noted => "noted",
            varvo_core::Action::Rewritten { .. } => "rewritten",
            varvo_core::Action::ConflictNoted => "conflict_noted",
        })
    }

    /// A memory's current version as (text, level, trust), or None if it is gone.
    fn current(&self, memory_id: &str) -> PyResult<Option<(String, u8, u8)>> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        Ok(self.store()?.current(id).map_err(err)?.map(|(_, _, v)| (v.body.text.unwrap_or_default(), v.level, v.trust)))
    }

    /// A turn's context: `(stable, stable_hash, fresh, forms)`. `stable` is every pinned memory, one
    /// per line as `[trust N] text`, the same bytes while the pins don't change; `fresh` is recall's
    /// rows that fit the rest of `budget` characters, best first; `forms` says for each whether it
    /// is "full", "short" (a faded version) or "cut" (cut at a word boundary to fit).
    /// `count(text) -> int` measures the budget in your units, for example with the model's tokenizer.
    /// `whole=True` gives faded memories their verbatim text: for a question about what the
    /// assistant said, which a conversation faded to the user's words no longer holds.
    #[pyo3(signature = (text, embedding, budget=4000, count=None, whole=false))]
    fn assemble_context(&self, py: Python<'_>, text: &str, embedding: Vec<f32>, budget: usize, count: Option<Py<PyAny>>, whole: bool) -> PyResult<(String, u32, Vec<HitRow>, Vec<&'static str>, Vec<bool>)> {
        // a count that fails is taken as the text's length in characters
        let size = |t: &str| match &count {
            Some(f) => Python::attach(|py| f.call1(py, (t,)).and_then(|r| r.extract::<usize>(py)).unwrap_or(t.len())),
            None => t.len(),
        };
        let c = py.detach(|| self.store()?.assemble_context_full(text, &embedding, budget, &size, whole).map_err(err))?;
        let forms = c.forms.iter().map(|f| match f {
            varvo_core::Form::Full => "full",
            varvo_core::Form::Short => "short",
            varvo_core::Form::Cut => "cut",
        });
        let stale = c.fresh.iter().map(|h| h.stale).collect();
        Ok((c.stable, c.stable_hash, c.fresh.into_iter().map(|h| (hex(&h.memory_id), h.text, h.score, h.similarity, h.trust, h.level)).collect(), forms.collect(), stale))
    }

    /// A cached tool result by its exact call, as `(id, text, trust)`, until it expires.
    fn cache_get(&self, tool: &str, args: &str) -> PyResult<Option<(String, String, u8)>> {
        Ok(self.store()?.cache_get(tool, args).map_err(err)?.map(brief))
    }

    /// One session's memories in the order they were written, as `(id, text, trust)`.
    fn replay(&self, session_no: u64) -> PyResult<Vec<(String, String, u8)>> {
        Ok(self.store()?.replay(session_no).map_err(err)?.into_iter().map(brief).collect())
    }

    /// The working-memory list: ids, most recently added last. Recall adds what it returns.
    fn focus(&self) -> PyResult<Vec<String>> {
        Ok(self.store()?.focus().iter().map(|e| hex(&e.memory_id)).collect())
    }

    /// Keeps a memory in focus until agent time `until` (microseconds), or for good.
    #[pyo3(signature = (memory_id, until=None))]
    fn focus_pin(&self, memory_id: &str, until: Option<i64>) -> PyResult<()> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        self.store()?.focus_pin(id, until.unwrap_or(i64::MAX));
        Ok(())
    }

    fn focus_remove(&self, memory_id: &str) -> PyResult<()> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        self.store()?.focus_remove(id);
        Ok(())
    }

    /// One memory's current version in full, or None: a dict with `id`, `text`, `level`, `trust`,
    /// `source`, `provenance`, `created_at` and `version_id`.
    fn get<'py>(&self, py: Python<'py>, memory_id: &str) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        let Some((_, _, v)) = self.store()?.current(id).map_err(err)? else { return Ok(None) };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("id", memory_id)?;
        d.set_item("text", v.body.text.clone().unwrap_or_default())?;
        d.set_item("level", v.level)?;
        d.set_item("trust", v.trust)?;
        d.set_item("source", SOURCE.get(v.source_kind as usize).copied().unwrap_or("?"))?;
        d.set_item("provenance", v.body.provenance.clone())?;
        d.set_item("created_at", v.created_at)?;
        d.set_item("version_id", hex(&v.version_id))?;
        Ok(Some(d))
    }

    /// An older, fuller version from the archive: the newest at `level`, or with `None` the most
    /// detailed one, as `(text, level, trust)`; `None` if there is none. Counts as one use.
    #[pyo3(signature = (memory_id, level=None))]
    fn recall_detail(&self, memory_id: &str, level: Option<u8>) -> PyResult<Option<(String, u8, u8)>> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        Ok(self.store()?.recall_detail(id, level).map_err(err)?.map(|v| (v.body.text.unwrap_or_default(), v.level, v.trust)))
    }

    /// What the memory said before a source rewrote it (a keyed fact replaced, a correction or an
    /// addition): `(text, level, trust)`, or None for a first version, a fade or a merge.
    fn replaced_version(&self, memory_id: &str) -> PyResult<Option<(String, u8, u8)>> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        Ok(self.store()?.replaced_version(id).map_err(err)?.map(|v| (v.body.text.unwrap_or_default(), v.level, v.trust)))
    }

    /// Moves the agent clock forward, as if the agent had worked that long (for demos and tests).
    fn advance_agent_clock(&self, seconds: f64) -> PyResult<()> {
        self.store()?.advance_agent_clock((seconds * 1e6) as i64);
        Ok(())
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            self.store()?.flush().map_err(err)?;
            let pending = std::mem::take(&mut *self.pending.lock().unwrap());
            pending.into_iter().try_for_each(|p| p.wait().map(|_| ())).map_err(err)
        })
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        if self.store().is_ok() {
            self.flush(py)?;
        }
        let taken = self.inner.write().unwrap_or_else(|e| e.into_inner()).take();
        match taken {
            Some(s) => py.detach(|| s.close().map_err(err)),
            None => Ok(()),
        }
    }

    /// The store's embedding model id and dimensions, as its MANIFEST records them.
    fn model(&self) -> PyResult<(String, u16)> {
        let s = self.store()?;
        let e = &s.manifest().embedding;
        Ok((e.model_id.clone(), e.dims))
    }

    /// Every live memory's current version as columns, for Arrow, Parquet, DuckDB or Polars: a dict
    /// of equal-length lists (`id`, `version_id`, `text`, `class`, `level`, `trust`, `source`,
    /// `importance`, `session`, `created_at`, `access_count`, `provenance`), and with `embeddings`
    /// all embeddings as one bytes object of little-endian float32 rows (`embedding`), `dims` wide.
    /// What changed since `since`, a cursor this returned before: new memories, new versions,
    /// notes, conflicts and deletes, each once. Returns the changes (dicts) and the new cursor
    /// (bytes). With no cursor it starts at the store's beginning, or with `from_now` at the present
    /// (no changes returned). `text` adds each version's or note's text.
    #[pyo3(signature = (since=None, text=false, from_now=false))]
    fn changes<'py>(&self, py: Python<'py>, since: Option<Vec<u8>>, text: bool, from_now: bool) -> PyResult<(Vec<Bound<'py, pyo3::types::PyDict>>, Bound<'py, pyo3::types::PyBytes>)> {
        use varvo_core::watch::{ChangeKind, Watch};
        let s = self.store()?;
        let fresh = since.is_none();
        let mut w = match since {
            Some(b) => Watch::decode(&b).map_err(err)?,
            None => Watch::default(),
        };
        let got = py.detach(|| match from_now && fresh {
            true => s.watch_from_now().map(|n| { w = n; Vec::new() }),
            false => s.changes(&mut w, text),
        }).map_err(err)?;
        let rows = got.into_iter().map(|c| {
            let d = pyo3::types::PyDict::new(py);
            let kind = match c.kind {
                ChangeKind::Written => "written",
                ChangeKind::Replaced => "replaced",
                ChangeKind::Faded => "faded",
                ChangeKind::Merged => "merged",
                ChangeKind::Noted => "noted",
                ChangeKind::Conflict => "conflict",
                ChangeKind::Deleted => "deleted",
            };
            d.set_item("kind", kind)?;
            d.set_item("id", hex(&c.memory_id))?;
            d.set_item("version_id", c.version_id.as_ref().map(hex))?;
            d.set_item("prev_version_id", c.prev_version_id.as_ref().map(hex))?;
            d.set_item("source", SOURCE.get(c.source_kind as usize).copied().unwrap_or("?"))?;
            d.set_item("trust", c.trust)?;
            d.set_item("time", c.time)?;
            d.set_item("text", c.text)?;
            Ok(d)
        }).collect::<PyResult<Vec<_>>>()?;
        Ok((rows, pyo3::types::PyBytes::new(py, &w.encode())))
    }

    #[pyo3(signature = (embeddings=true))]
    fn columns<'py>(&self, py: Python<'py>, embeddings: bool) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let s = self.store()?;
        let rows: Vec<_> = py.detach(|| s.current_all().map_err(err))?.into_iter().map(|(id, _, e, v)| (id, e, v)).collect();
        let d = pyo3::types::PyDict::new(py);
        d.set_item("id", rows.iter().map(|r| hex(&r.0)).collect::<Vec<_>>())?;
        d.set_item("version_id", rows.iter().map(|r| hex(&r.2.version_id)).collect::<Vec<_>>())?;
        d.set_item("text", rows.iter().map(|r| r.2.body.text.as_deref().unwrap_or_default()).collect::<Vec<_>>())?;
        d.set_item("class", rows.iter().map(|r| ["normal", "pinned", "cache", "episode"].get(r.2.class as usize).copied().unwrap_or("?")).collect::<Vec<_>>())?;
        d.set_item("level", rows.iter().map(|r| r.2.level).collect::<Vec<_>>())?;
        d.set_item("trust", rows.iter().map(|r| r.2.trust).collect::<Vec<_>>())?;
        d.set_item("source", rows.iter().map(|r| SOURCE.get(r.2.source_kind as usize).copied().unwrap_or("?")).collect::<Vec<_>>())?;
        d.set_item("importance", rows.iter().map(|r| r.2.importance).collect::<Vec<_>>())?;
        d.set_item("session", rows.iter().map(|r| r.2.session_no).collect::<Vec<_>>())?;
        d.set_item("created_at", rows.iter().map(|r| r.2.created_at).collect::<Vec<_>>())?;
        d.set_item("access_count", rows.iter().map(|r| r.1.access_count).collect::<Vec<_>>())?;
        d.set_item("provenance", rows.iter().map(|r| r.2.body.provenance.as_deref()).collect::<Vec<_>>())?;
        let dims = s.manifest().embedding.dims as usize;
        d.set_item("dims", dims)?;
        if embeddings {
            let mut b = Vec::with_capacity(rows.len() * dims * 4);
            for r in &rows {
                b.extend(s.caller_embedding(&r.2.embedding).iter().flat_map(|x| x.to_le_bytes()));
            }
            d.set_item("embedding", pyo3::types::PyBytes::new(py, &b))?;
        }
        Ok(d)
    }

    /// The store at a glance: live memories, clusters, whether this program owns it, damaged
    /// stretches found in its segments since it opened, and the agent clock in hours.
    fn stats(&self) -> PyResult<std::collections::HashMap<&'static str, f64>> {
        let s = self.store()?;
        let memories = s.memories().map_err(err)?.len() as f64;
        Ok([("memories", memories), ("clusters", s.cluster_count() as f64), ("owner", s.is_owner() as u8 as f64), ("damaged", s.damaged().len() as f64), ("agent_hours", s.agent_time() as f64 / 3.6e9)].into())
    }

    /// A cached tool result for this call: None on a miss, else a dict with
    /// `text` (None if the call returned nothing) and `id`. The tool must be in cache.tools.
    #[pyo3(signature = (tool, args, env=""))]
    fn tool_get<'py>(&self, py: Python<'py>, tool: &str, args: &str, env: &str) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let Some(r) = self.store()?.tool_get(&varvo_core::ToolCall { tool, args, env }).map_err(err)? else { return Ok(None) };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("text", r.text)?;
        d.set_item("id", hex(&r.memory_id))?;
        Ok(Some(d))
    }

    /// Caches a tool's result (None: it returned nothing), valid while the files in `depends_on`
    /// are unchanged and no tag in `tags` is invalidated. Returns its id.
    #[pyo3(signature = (tool, args, result, embedding, env="", depends_on=Vec::new(), tags=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn tool_put(&self, py: Python<'_>, tool: &str, args: &str, result: Option<&str>, embedding: Vec<f32>, env: &str, depends_on: Vec<PathBuf>, tags: Vec<String>) -> PyResult<String> {
        let files: Vec<&std::path::Path> = depends_on.iter().map(|p| p.as_path()).collect();
        let tags: Vec<&str> = tags.iter().map(String::as_str).collect();
        Ok(hex(&py.detach(|| self.store()?.tool_put(&varvo_core::ToolCall { tool, args, env }, result, &embedding, &files, &tags).map_err(err))?))
    }

    /// What a brief of `scope` may be made from: `(id, text, trust)`, strongest first, trusted
    /// memories only.
    fn brief_sources(&self, scope: &str) -> PyResult<Vec<(String, String, u8)>> {
        Ok(self.store()?.brief_sources(scope).map_err(err)?.into_iter().map(|(id, v)| (hex(&id), v.body.text.unwrap_or_default(), v.trust)).collect())
    }

    /// Keeps the brief your model wrote from `sources` (ids from `brief_sources`); returns its id.
    fn brief_put(&self, py: Python<'_>, scope: &str, text: &str, embedding: Vec<f32>, sources: Vec<String>) -> PyResult<String> {
        let ids = sources.iter().map(|l| parse_hex(l).ok_or_else(|| PyRuntimeError::new_err("a source is a 32-digit hex id"))).collect::<PyResult<Vec<_>>>()?;
        Ok(hex(&py.detach(|| self.store()?.brief_put(scope, text, &embedding, &ids).map_err(err))?))
    }

    /// The scope's brief: a dict with `id`, `text`, `trust`, `created_at`, `sources`, `stale`; or None.
    fn brief<'py>(&self, py: Python<'py>, scope: &str) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let Some(b) = self.store()?.brief(scope).map_err(err)? else { return Ok(None) };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("id", hex(&b.memory_id))?;
        d.set_item("text", b.text)?;
        d.set_item("trust", b.trust)?;
        d.set_item("created_at", b.created_at)?;
        d.set_item("sources", b.sources.iter().map(hex).collect::<Vec<_>>())?;
        d.set_item("stale", b.stale)?;
        Ok(Some(d))
    }

    /// Takes a snapshot into `path`, a folder that becomes a store of its own; again into the same
    /// folder, it copies only what changed. Writes go on meanwhile. Returns what it did.
    fn snapshot(&self, py: Python<'_>, path: PathBuf) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        let r = py.detach(|| self.store()?.snapshot(&path).map_err(err))?;
        Ok([("files", r.files as u64), ("copied", r.copied as u64), ("extended", r.extended as u64), ("bytes_written", r.bytes_written), ("removed", r.removed as u64)].into())
    }

    /// Where offloaded archive files are fetched from and offloaded to: a folder path, or an
    /// object with `put(name, data) -> location`, `get(location) -> bytes` and `remove(location)`.
    fn set_cold_archive(&self, py: Python<'_>, cold: Py<PyAny>) -> PyResult<()> {
        self.store()?.set_cold_archive(cold_archive(py, cold)).map_err(err)
    }

    /// Moves every archive file but the newest to the cold archive, leaving a stub for each.
    fn offload_archive(&self) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        self.store()?.offload_archive().map(cold_report).map_err(err)
    }

    /// Brings every offloaded archive file back into the store and removes its copy.
    fn fetch_archive(&self) -> PyResult<std::collections::HashMap<&'static str, u64>> {
        self.store()?.fetch_archive().map(cold_report).map_err(err)
    }

    /// The stored embedding of a memory holding exactly `text`, or None: reuse it instead of
    /// calling your model again.
    fn embedding_for(&self, text: &str) -> PyResult<Option<Vec<f32>>> {
        self.store()?.embedding_for(text).map_err(err)
    }

    /// Deletes every cached result holding this tag; returns how many.
    fn tool_invalidate(&self, tag: &str) -> PyResult<usize> {
        self.store()?.tool_invalidate(tag).map_err(err)
    }

    /// What the store saved and spent: every counter summed over every program,
    /// `tokenizers`, and `recall_cost` and `helper_cost` (None unless MANIFEST sets prices).
    fn meter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let u = self.store()?.meter();
        let d = pyo3::types::PyDict::new(py);
        for (k, v) in &u.counters {
            d.set_item(k, v)?;
        }
        d.set_item("tokenizers", u.tokenizers)?;
        d.set_item("recall_cost", u.recall_cost)?;
        d.set_item("helper_cost", u.helper_cost)?;
        Ok(d)
    }

    /// The meter in Prometheus' text format, with memories, clusters and damaged stretches as
    /// gauges: what a `/metrics` endpoint serves.
    fn metrics(&self, py: Python<'_>) -> PyResult<String> {
        let s = self.store()?;
        py.detach(|| s.metrics()).map_err(err)
    }

    /// Counts tokens with `count(text) -> int` from now on (None: back to characters / 4). A count
    /// that fails counts as characters / 4.
    #[pyo3(signature = (count=None))]
    fn set_tokenizer(&self, count: Option<Py<PyAny>>) -> PyResult<()> {
        let f: Option<varvo_core::Tokenizer> = count.map(|c| -> varvo_core::Tokenizer {
            Box::new(move |t: &str| Python::attach(|py| c.call1(py, (t,)).and_then(|r| r.extract::<usize>(py)).unwrap_or_else(|_| t.chars().count().div_ceil(4))))
        });
        self.store()?.set_tokenizer(f);
        Ok(())
    }

    fn cluster_count(&self) -> PyResult<usize> {
        Ok(self.store()?.cluster_count())
    }
}

/// Every file under the store folder `root` holding `needle`, raw or in a decompressed archive
/// block: to check that a delete's purge left the content nowhere.
#[pyfunction]
fn files_holding(root: PathBuf, needle: &str) -> PyResult<Vec<String>> {
    let found = varvo_core::files_holding(&root, needle.as_bytes()).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(found.iter().map(|p| p.strip_prefix(&root).unwrap_or(p).display().to_string()).collect())
}

/// The cold archive every store opened from now on starts with (open may need it to rebuild
/// from the records): a folder path, an object with put, get and remove, or None.
#[pyfunction]
fn set_default_cold_archive(py: Python<'_>, cold: Option<Py<PyAny>>) {
    varvo_core::cold::set_default(cold.map(|c| cold_archive(py, c)));
}

/// Files as a memory's anchors: a JSON list of each path, its size and modification
/// time, for `"anchors"` in a provenance; recall marks a hit stale once one changes.
#[pyfunction]
fn file_anchors(paths: Vec<PathBuf>) -> String {
    varvo_core::file_anchors(&paths.iter().map(|p| p.as_path()).collect::<Vec<_>>()).to_string()
}

/// A text's marked strings, as sleep hands them to a gister beside the keep strings.
#[pyfunction]
fn marked_strings(text: &str) -> Vec<String> {
    varvo_core::marked_strings(text)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStore>()?;
    m.add_function(wrap_pyfunction!(set_default_cold_archive, m)?)?;
    m.add_function(wrap_pyfunction!(marked_strings, m)?)?;
    m.add_function(wrap_pyfunction!(file_anchors, m)?)?;
    m.add_function(wrap_pyfunction!(files_holding, m)?)
}
