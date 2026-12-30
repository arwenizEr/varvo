//! Per-memory KV caches in `kv/`: a model's keys and values for one memory's text, kept so a
//! reader loads them instead of reading the text again. The bytes are the caller's (safetensors,
//! an szp stream, anything); the store keys them by memory, version and the caller's key, bounds
//! them by `kv.cache_mb` and the free-space floor, purges them with the memory and evicts the
//! weakest at sleep. A cache only: anything missing, damaged or stale is a miss.

use crate::format::*;
use crate::store::{Inner, Store};
use crate::Error;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

type Result<T, E = Error> = std::result::Result<T, E>;

const HEAD: usize = 88;

fn dir(root: &Path) -> PathBuf {
    root.join("kv")
}

fn path(root: &Path, id: &Id) -> PathBuf {
    dir(root).join(format!("k{}.vv", id.iter().map(|b| format!("{b:02x}")).collect::<String>()))
}

/// A prompt start's file: `p` + the first 16 bytes of the key's SHA-256.
fn start_path(root: &Path, key: &str) -> PathBuf {
    use sha2::Digest;
    dir(root).join(format!("p{}.vv", sha2::Sha256::digest(key.as_bytes())[..16].iter().map(|b| format!("{b:02x}")).collect::<String>()))
}

/// The first 8 bytes of the SHA-256 of the caller's key.
fn key_hash(key: &str) -> [u8; 8] {
    use sha2::Digest;
    sha2::Sha256::digest(key.as_bytes())[..8].try_into().unwrap()
}

pub fn encode(store_id: Id, id: &Id, version: &Id, key: &str, payload: &[u8]) -> Vec<u8> {
    let mut b = CommonHeader::new(file_type::KV, store_id).encode().to_vec();
    b.extend_from_slice(id);
    b.extend_from_slice(version);
    b.extend_from_slice(&key_hash(key));
    b.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    b.extend_from_slice(payload);
    let c = crc(&[&b]);
    b.extend_from_slice(&c.to_le_bytes());
    b
}

/// The payload, if `b` is this store's KV file for exactly (id, version, key) and whole.
pub fn decode(b: &[u8], store_id: Id, id: &Id, version: &Id, key: &str) -> Option<Vec<u8>> {
    let h = CommonHeader::decode(b).ok()?;
    let body = b.len().checked_sub(4)?;
    let ok = h.file_type == file_type::KV
        && h.store_id == store_id
        && b.len() >= HEAD + 4
        && &b[40..56] == id
        && &b[56..72] == version
        && b[72..80] == key_hash(key)
        && u64::from_le_bytes(b[80..88].try_into().ok()?) == (body - HEAD) as u64
        && crc(&[&b[..body]]) == u32::from_le_bytes(b[body..].try_into().ok()?);
    ok.then(|| b[HEAD..body].to_vec())
}

/// Every KV file: (memory, path, size).
fn files(root: &Path) -> Vec<(Id, PathBuf, u64)> {
    fs::read_dir(dir(root))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let hex = name.strip_prefix('k')?.strip_suffix(".vv")?;
            let id: Id = (hex.len() == 32).then(|| (0..16).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()).collect::<Option<Vec<u8>>>())??.try_into().ok()?;
            Some((id, e.path(), e.metadata().ok()?.len()))
        })
        .collect()
}

/// Every prompt start's file: (path, size, last use).
fn starts(root: &Path) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
    fs::read_dir(dir(root))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.len() == 36 && n.starts_with('p') && n.ends_with(".vv")))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((e.path(), m.len(), m.modified().ok()?))
        })
        .collect()
}

/// Bytes held by every KV file but `except`.
fn held(root: &Path, except: &Path) -> u64 {
    files(root).iter().map(|f| (&f.1, f.2)).chain(starts(root).iter().map(|f| (&f.0, f.1))).filter(|f| f.0 != except).map(|f| f.1).sum()
}

impl Inner {
    /// The purge's part: a deleted memory's KV goes before the delete is finished.
    pub(crate) fn purge_kv(&self, gone: &BTreeSet<Id>) -> Result<()> {
        for id in gone {
            match fs::remove_file(path(&self.root, id)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
        }
        Ok(())
    }

    /// Sleep's part, with the writers paused: files of memories no longer live go; when space is
    /// wanted (below the free-space floor, or past 80% of `kv.cache_mb`, then down to 80%), prompt
    /// starts go first, least recently used first, then the weakest memories'.
    pub(crate) fn sleep_kv(&self, strength_of: &dyn Fn(&Id) -> Option<f64>) -> Result<()> {
        let mut live = Vec::new();
        for (id, p, n) in files(&self.root) {
            match strength_of(&id) {
                Some(s) if self.manifest.kv.cache_mb > 0 => live.push((s, id, p, n)),
                _ => fs::remove_file(p)?,
            }
        }
        live.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut starts = starts(&self.root);
        starts.sort_by_key(|s| s.2);
        let victims: Vec<(PathBuf, u64)> = starts.into_iter().map(|(p, n, _)| (p, n)).chain(live.into_iter().map(|(_, _, p, n)| (p, n))).collect();
        let (budget, mut held) = (self.manifest.kv.cache_mb << 20, victims.iter().map(|x| x.1).sum::<u64>());
        let over = held > budget / 5 * 4; // puts stop at the budget: trimming to 80% leaves room for new ones
        for (p, n) in victims {
            if !(self.room(0) && (!over || held <= budget / 5 * 4)) {
                fs::remove_file(p)?;
                held -= n;
            }
        }
        Ok(())
    }
}

impl Store {
    /// Keeps `bytes`, a model's KV for the version `version` of memory `id`, under `key` (name the
    /// model and whatever came before the memory in the prompt). Replaces what the memory had.
    /// Returns false, writing nothing, for a guest, with `kv.cache_mb` 0, past the budget, or when
    /// the disk would fall below the free-space floor.
    pub fn kv_put(&self, id: Id, version: Id, key: &str, bytes: &[u8]) -> Result<bool> {
        let inner = &self.inner;
        if !self.is_owner() || inner.manifest.kv.cache_mb == 0 {
            return Ok(false);
        }
        let plain = encode(inner.ctx.store_id, &id, &version, key, bytes);
        let p = path(&inner.root, &id);
        // shortcut: lists the folder per put; keep a running total if puts ever come by the thousand a second
        let held = held(&inner.root, &p);
        if held + plain.len() as u64 > inner.manifest.kv.cache_mb << 20 || !inner.room(plain.len() as u64 + 4096) {
            return Ok(false);
        }
        let d = dir(&inner.root);
        if !d.is_dir() {
            fs::create_dir(&d)?;
        }
        inner.ctx.replace_cache(&p, plain)?;
        Ok(true)
    }

    /// The bytes `kv_put` kept for exactly (memory, version, key), or `None`: never kept, another
    /// version or key, evicted, damaged, or the memory deleted or no longer at that version.
    pub fn kv_get(&self, id: Id, version: Id, key: &str) -> Result<Option<Vec<u8>>> {
        let inner = &self.inner;
        if self.current(id)?.is_none_or(|(_, _, v)| v.version_id != version) {
            return Ok(None); // a deleted memory's KV is never read, though its file waits for the purge
        }
        Ok(match crate::cachefile::read(&path(&inner.root, &id), inner.ctx.keys()) {
            Ok(b) => decode(&b, inner.ctx.store_id, &id, &version, key),
            Err(_) => None,
        })
    }
}

impl Store {
    /// Keeps `bytes`, a model's KV for a prompt's fixed start (the system prompt, whatever comes
    /// before the memories), under `key` (name the model and the start). Replaces what the key had.
    /// The same refusals as `kv_put`. Evicted before any memory's KV, least recently used first.
    pub fn kv_put_start(&self, key: &str, bytes: &[u8]) -> Result<bool> {
        let inner = &self.inner;
        if !self.is_owner() || inner.manifest.kv.cache_mb == 0 {
            return Ok(false);
        }
        let plain = encode(inner.ctx.store_id, &[0; 16], &[0; 16], key, bytes);
        let p = start_path(&inner.root, key);
        if held(&inner.root, &p) + plain.len() as u64 > inner.manifest.kv.cache_mb << 20 || !inner.room(plain.len() as u64 + 4096) {
            return Ok(false);
        }
        let d = dir(&inner.root);
        if !d.is_dir() {
            fs::create_dir(&d)?;
        }
        inner.ctx.replace_cache(&p, plain)?;
        Ok(true)
    }

    /// The bytes `kv_put_start` kept under `key`, or `None`: never kept, evicted or damaged. A hit
    /// marks the file used now, so eviction takes the starts unused longest.
    pub fn kv_get_start(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let inner = &self.inner;
        let p = start_path(&inner.root, key);
        let Ok(b) = crate::cachefile::read(&p, inner.ctx.keys()) else { return Ok(None) };
        let got = decode(&b, inner.ctx.store_id, &[0; 16], &[0; 16], key);
        if got.is_some() {
            // a guest may lack write access to the folder: the mark is a hint, never an error
            let _ = fs::File::options().write(true).open(&p).and_then(|f| f.set_modified(std::time::SystemTime::now()));
        }
        Ok(got)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_round_trips_and_every_flip_is_a_miss() {
        let (s, id, v) = ([1; 16], [2; 16], [3; 16]);
        let b = encode(s, &id, &v, "qwen|head", b"keys and values");
        assert_eq!(decode(&b, s, &id, &v, "qwen|head").as_deref(), Some(&b"keys and values"[..]));
        assert!(decode(&b, s, &id, &[4; 16], "qwen|head").is_none(), "another version");
        assert!(decode(&b, s, &id, &v, "qwen|other").is_none(), "another key");
        assert!(decode(&b, [9; 16], &id, &v, "qwen|head").is_none(), "another store");
        for i in 0..b.len() {
            let mut d = b.clone();
            d[i] ^= 0x40;
            assert!(decode(&d, s, &id, &v, "qwen|head").is_none(), "byte {i}");
        }
        assert!(decode(&b[..b.len() - 1], s, &id, &v, "qwen|head").is_none(), "cut short");
    }
}
