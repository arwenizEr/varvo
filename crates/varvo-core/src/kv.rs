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

    /// Sleep's part, with the writers paused: files of memories no longer live go; below the
    /// free-space floor the weakest go until there is room; past 80% of `kv.cache_mb`, the weakest
    /// go until 80% of it.
    pub(crate) fn sleep_kv(&self, strength_of: &dyn Fn(&Id) -> Option<f64>) -> Result<()> {
        let mut live = Vec::new();
        for (id, p, n) in files(&self.root) {
            match strength_of(&id) {
                Some(s) if self.manifest.kv.cache_mb > 0 => live.push((s, id, p, n)),
                _ => fs::remove_file(p)?,
            }
        }
        live.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (budget, mut held) = (self.manifest.kv.cache_mb << 20, live.iter().map(|x| x.3).sum::<u64>());
        let over = held > budget / 5 * 4; // puts stop at the budget: trimming to 80% leaves room for new ones
        for (_, _, p, n) in live {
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
        let held: u64 = files(&inner.root).iter().filter(|f| f.1 != p).map(|f| f.2).sum();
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
