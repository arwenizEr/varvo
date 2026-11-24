//! Python bindings for Silt: just enough for the benchmarks.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use silt_core::format::{new_id, Id};
use silt_core::{Manifest, NewMemory, Pending, RecallOpts};
use std::path::PathBuf;

fn err(e: silt_core::Error) -> PyErr {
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
    NewMemory { text, embedding, class: 0, source_kind, trust, importance: 0, provenance: provenance.into(), session_no: 0, keep: Vec::new(), cache_key: None }
}

#[pyclass(name = "Store")]
struct PyStore {
    inner: Option<silt_core::Store>,
    /// Writes not yet known durable; `flush` waits for them and reports the first failure.
    pending: std::sync::Mutex<Vec<Pending>>,
}

impl PyStore {
    fn store(&mut self) -> PyResult<&mut silt_core::Store> {
        self.inner.as_mut().ok_or_else(|| PyRuntimeError::new_err("store is closed"))
    }
}

#[pymethods]
impl PyStore {
    #[staticmethod]
    #[pyo3(signature = (path, model_id, dims, target_records=None, strength_weight=None, encoding=None))]
    fn create(path: PathBuf, model_id: &str, dims: u16, target_records: Option<u32>, strength_weight: Option<f64>, encoding: Option<&str>) -> PyResult<Self> {
        let mut m = Manifest::new(model_id, dims, new_id(), silt_core::store::now_micros());
        match encoding {
            None | Some("float16") => {}
            Some("int8") => m.embedding.encoding = "int8".into(),
            Some(_) => return Err(PyRuntimeError::new_err("encoding is float16 or int8")),
        }
        if let Some(t) = target_records {
            m.clusters.target_records = t;
        }
        if let Some(w) = strength_weight {
            m.recall.strength_weight = w;
        }
        Ok(PyStore { inner: Some(silt_core::Store::create(&path, &m).map_err(err)?), pending: Default::default() })
    }

    #[staticmethod]
    fn open(path: PathBuf) -> PyResult<Self> {
        Ok(PyStore { inner: Some(silt_core::Store::open(&path).map_err(err)?), pending: Default::default() })
    }

    /// Opens as the owner if no other program does, otherwise as a guest that queues its writes.
    #[staticmethod]
    fn join(path: PathBuf) -> PyResult<Self> {
        Ok(PyStore { inner: Some(silt_core::Store::join(&path).map_err(err)?), pending: Default::default() })
    }

    fn is_owner(&mut self) -> PyResult<bool> {
        Ok(self.store()?.is_owner())
    }

    /// A guest becomes the owner if the owner has gone. Returns whether this program owns the store.
    fn take_over(&mut self) -> PyResult<bool> {
        self.flush()?;
        self.store()?.take_over().map_err(err)
    }

    /// Returns the new memory's id (hex). Durable after `flush`.
    #[pyo3(signature = (text, embedding, trust=3, source_kind=0, provenance="{\"origin\":\"python\"}"))]
    fn write(&mut self, text: String, embedding: Vec<f32>, trust: u8, source_kind: u8, provenance: &str) -> PyResult<String> {
        let (id, p) = self.store()?.write(&memory(text, embedding, trust, source_kind, provenance)).map_err(err)?;
        self.pending.lock().unwrap().push(p);
        Ok(hex(&id))
    }

    #[pyo3(signature = (texts, embeddings, trust=3, source_kind=0, provenance="{\"origin\":\"python\"}"))]
    fn write_many(&mut self, texts: Vec<String>, embeddings: Vec<Vec<f32>>, trust: u8, source_kind: u8, provenance: &str) -> PyResult<Vec<String>> {
        if texts.len() != embeddings.len() {
            return Err(PyRuntimeError::new_err("texts and embeddings differ in length"));
        }
        let ms: Vec<NewMemory> = texts.into_iter().zip(embeddings).map(|(t, e)| memory(t, e, trust, source_kind, provenance)).collect();
        Ok(self.store()?.write_many(&ms).map_err(err)?.iter().map(hex).collect())
    }

    /// Returns (id, text, score, similarity, trust) per hit, best first.
    #[pyo3(signature = (text, embedding, k=10, probe=None, meaning_weight=None))]
    fn recall(&mut self, text: &str, embedding: Vec<f32>, k: usize, probe: Option<usize>, meaning_weight: Option<f64>) -> PyResult<Vec<(String, String, f64, f32, u8)>> {
        let hits = self.store()?.recall(text, &embedding, RecallOpts { k, probe, meaning_weight }).map_err(err)?;
        Ok(hits.into_iter().map(|h| (hex(&h.memory_id), h.text, h.score, h.similarity, h.trust)).collect())
    }

    /// One sleep pass with the built-in truncating helper. Returns what it did.
    fn sleep(&mut self) -> PyResult<std::collections::HashMap<&'static str, usize>> {
        let r = self.store()?.sleep(&silt_core::Truncate).map_err(err)?;
        Ok([("faded", r.faded), ("merged", r.merged), ("expired", r.expired), ("compacted", r.compacted), ("pointers_added", r.pointers_added), ("pointers_retired", r.pointers_retired), ("purged", r.purged)].into())
    }

    /// Deletes a memory by its hex id; the next `sleep` removes its content from every file.
    fn delete(&mut self, memory_id: &str) -> PyResult<()> {
        let id = parse_hex(memory_id).ok_or_else(|| PyRuntimeError::new_err("not a 32-digit hex id"))?;
        self.store()?.delete(id).map_err(err)
    }

    fn flush(&mut self) -> PyResult<()> {
        self.store()?.flush().map_err(err)?;
        let pending = std::mem::take(&mut *self.pending.lock().unwrap());
        pending.into_iter().try_for_each(|p| p.wait().map(|_| ())).map_err(err)
    }

    fn close(&mut self) -> PyResult<()> {
        if self.inner.is_some() {
            self.flush()?;
        }
        match self.inner.take() {
            Some(s) => s.close().map_err(err),
            None => Ok(()),
        }
    }

    fn cluster_count(&mut self) -> PyResult<usize> {
        Ok(self.store()?.clusters().len())
    }
}

#[pymodule]
fn silt_memory(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStore>()
}
