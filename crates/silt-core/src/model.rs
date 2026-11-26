//! Changing the embedding model (SPEC "Changing the embedding model"): every current version is
//! re-embedded into new clusters under `clusters.next/`, then one journal transaction switches.

use crate::format::*;
use crate::memory::{assign, kmeans, norm};
use crate::os_io::{durable_sync, sync_dir, try_lock};
use crate::store::Store;
use crate::Error;
use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;

type Result<T, E = Error> = std::result::Result<T, E>;

/// Removes what an unfinished change left: `clusters.next/` and `embedding.next`. Run after
/// recovery, which finishes a change that had committed.
pub(crate) fn abandon(root: &Path) -> Result<()> {
    for d in ["clusters.next", "clusters.old"] {
        if root.join(d).exists() && root.join("clusters").exists() {
            fs::remove_dir_all(root.join(d))?;
        }
    }
    let mut m = crate::Manifest::load(root).map_err(Error::Manifest)?;
    if m.embedding.next.take().is_some() {
        m.save(root)?;
    }
    Ok(())
}

impl Store {
    /// Re-embeds every memory with a new model and switches the store to it in one step. `embed`
    /// turns a version's text into the new model's vector (`dims` long). Returns the store reopened
    /// on the new model. On an error before the switch the store is still on the old model: open
    /// it again. Needs every guest gone (`Locked` otherwise).
    // shortcut: the memories written while the job ran are re-embedded with the writers paused;
    // loop the unpaused pass until that delta is small once stores are large.
    pub fn change_model(self, model_id: &str, dims: u16, embed: &dyn Fn(&str) -> Vec<f32>) -> Result<Store> {
        if !self.is_owner() {
            return Err(Error::Guest);
        }
        let root = self.inner.root.clone();
        let mut next = self.manifest().embedding.clone();
        (next.model_id, next.dims, next.next) = (model_id.into(), dims, None);
        if next.model_id == self.manifest().embedding.model_id || dims == 0 {
            return Err(Error::BadInput("the new model needs its own id and dims"));
        }
        let mut m = self.manifest().clone();
        m.embedding.next = Some(Box::new(next.clone()));
        m.save(&root)?;
        // after `next` is written: a guest that joins later sees it and refuses, so every guest
        // that could queue old-model writes has its inbox here already
        let built = (|| -> Result<_> {
            for e in fs::read_dir(root.join("inbox"))? {
                let p = e?.path();
                if p.extension().is_some_and(|x| x == "silt") && !try_lock(&File::open(&p)?)? {
                    return Err(Error::Locked); // a guest's queued writes would carry the old model
                }
            }
            crate::guest::drain_all(&self.inner, &self.shard_txs())?;
            for d in ["clusters.next", "clusters.old"] {
                let _ = fs::remove_dir_all(root.join(d));
            }

            // re-embed without any lock held, then again, paused, whatever changed meanwhile
            let mut vectors: HashMap<Id, Vec<f32>> = HashMap::new();
            for (v, _) in self.inner.everything()?.0 {
                vectors.insert(v.version_id, checked(embed(v.body.text.as_deref().unwrap_or("")), dims)?);
            }
            let paused = self.pause();
            self.inner.purge()?; // a deleted memory must not reach the new clusters
            let (memories, replaced, archived) = self.inner.everything()?;
            let d = dims as usize;
            // the new model's embeddings, in the store's rotated space at their own dims
            let rotation = next.rotation.map(|seed| Rotation::new(seed, d));
            let mut data = Vec::with_capacity(memories.len() * d);
            for (v, _) in &memories {
                let x = match vectors.remove(&v.version_id) {
                    Some(x) => x,
                    None => checked(embed(v.body.text.as_deref().unwrap_or("")), dims)?,
                };
                let x = match &rotation { Some(r) => r.apply(&x), None => x };
                let n = norm(&x).max(1e-12);
                data.extend(x.iter().map(|a| a / n));
            }
            let k = memories.len().div_ceil(self.manifest().clusters.target_records as usize);
            let cents = if k == 0 { Vec::new() } else { kmeans(&data, d, k, 25) };
            let near = assign(&data, d, &cents);
            let first = *self.inner.next_cluster_no.lock().unwrap();
            let spec = EmbedSpec { dims, encoding: self.manifest().embed_spec().encoding };
            let hash = { let mut n = m.clone(); n.embedding = next.clone(); n.model_hash() };
            let mut groups: Vec<Vec<(VersionRecord, Vec<Record>)>> = vec![Vec::new(); cents.len() / d];
            for (i, ((v, notes), (c, ..))) in memories.into_iter().zip(near).enumerate() {
                let x = &data[i * d..(i + 1) * d];
                let embedding = if spec.encoding == ENC_I8 { Embedding::from_f32_i8(x) } else { Embedding::from_f32_f16(x) };
                groups[c].push((VersionRecord { model_hash: hash, embedding, ..v }, notes));
            }
            let next_dir = root.join("clusters.next");
            fs::create_dir(&next_dir)?;
            let mut used = 0;
            for mems in groups.into_iter().filter(|g| !g.is_empty()) {
                let no = first + used; // numbered after empty groups are dropped
                let recs: Vec<Record> = mems.into_iter().flat_map(|(v, notes)| std::iter::once(Record::Version(VersionRecord { cluster_no: no, ..v })).chain(notes)).collect();
                write_cluster(&next_dir, no, &recs, &self.inner.ctx)?;
                used += 1;
            }
            sync_dir(&next_dir)?;
            sync_dir(&root)?;
            m.embedding = next;
            m.clusters.next_no = first + used;
            Ok((paused, replaced, archived))
        })();
        // before the switch nothing else changed: abandoning leaves the store on the old model
        let (paused, replaced, archived) = built.inspect_err(|_| {
            let _ = abandon(&root);
        })?;
        self.inner.switch(&m, replaced, archived)?;
        drop(paused);
        let keys = self.inner.ctx.keys.clone();
        drop(self);
        Store::reopen(&root, keys)
    }
}

fn checked(x: Vec<f32>, dims: u16) -> Result<Vec<f32>> {
    if x.len() != dims as usize || x.iter().any(|a| !a.is_finite()) {
        return Err(Error::BadInput("the new model's embedding has the wrong length or is not finite"));
    }
    Ok(x)
}

/// A new cluster folder holding `recs` in one segment, made durable.
// shortcut: one segment however large; the first append after the switch seals it if it is full.
fn write_cluster(parent: &Path, no: u32, recs: &[Record], ctx: &crate::store::Ctx) -> Result<()> {
    let dir = parent.join(format!("c{no:08x}"));
    fs::create_dir(&dir)?;
    let h = SegmentHeader { common: CommonHeader { flags: ctx.flags(), ..CommonHeader::new(file_type::SEGMENT, ctx.store_id) }, cluster_no: no, segment_no: 1, created_at: crate::store::now_micros() };
    let f = File::create(dir.join(format!("s{:08x}.silt", 1)))?;
    let mut b = h.encode().to_vec();
    recs.iter().for_each(|r| b.extend(ctx.encode(r)));
    f.write_all_at(&b, 0)?;
    durable_sync(&f)?;
    sync_dir(&dir)?;
    Ok(())
}
