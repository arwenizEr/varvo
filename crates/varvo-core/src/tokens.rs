//! Token vectors of late-interaction models (ColBERT and the like), cached in `tokens/` so a
//! reranker need not embed a memory's text again. A cache only: any file may go at any time, and
//! anything missing, damaged or stale is a miss, which the reranker answers by embedding the text.
//!
//! Files are generations (`t` + 8 hex digits, file_type 16), each written whole once and never
//! changed; a newer one wins. New vectors wait in RAM and are written as a generation once they
//! reach `tokens.batch_mb`, at sleep and at close. Every write first checks the budget
//! (`tokens.cache_mb`) and the free-space floor; sleep merges, evicts the weakest memories and,
//! below the floor, deletes the oldest generations.

use crate::format::*;
use crate::store::{Inner, Store};
use crate::Error;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

type Result<T, E = Error> = std::result::Result<T, E>;

pub(crate) const HEAD: usize = 64;
pub(crate) const ENTRY: usize = 48;

/// The first 8 bytes of the SHA-256 of a model's name: which model made a generation.
pub fn model_hash(name: &str) -> u64 {
    use sha2::Digest;
    u64::from_le_bytes(sha2::Sha256::digest(name.as_bytes())[..8].try_into().unwrap())
}

/// Rows of `dims` numbers as stored: each a scale `f32` (largest absolute value over 127), then
/// `dims` `i8`, then a CRC32C of all of it.
pub fn quantize(rows: &[f32], dims: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(rows.len() / dims * (4 + dims) + 4);
    for r in rows.chunks(dims) {
        let scale = r.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
        b.extend_from_slice(&scale.to_le_bytes());
        b.extend(r.iter().map(|x| if scale > 0.0 { (x / scale).round().clamp(-127.0, 127.0) as i8 as u8 } else { 0 }));
    }
    let c = crc(&[&b]);
    b.extend_from_slice(&c.to_le_bytes());
    b
}

/// A record's rows back as `f32`, or `None` if its checksum fails.
pub fn dequantize(rec: &[u8], dims: usize) -> Option<Vec<f32>> {
    let (rows, tail) = rec.split_at_checked(rec.len().checked_sub(4)?)?;
    if crc(&[rows]) != u32_at(tail, 0) || rows.len() % (4 + dims) != 0 {
        return None;
    }
    Some(rows.chunks(4 + dims).flat_map(|r| { let s = f32_at(r, 0); r[4..].iter().map(move |q| *q as i8 as f32 * s) }).collect())
}

/// One entry: the memory, the version whose text was embedded, and where its record is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenEntry {
    pub memory_id: Id,
    pub version_id: Id,
    pub offset: u64,
    pub tokens: u32,
}

/// A generation's header: entry count, dims and model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokensHeader {
    pub count: u32,
    pub dims: u16,
    pub model: u64,
}

/// A whole generation: `rows` maps a memory to (version, token count, record bytes as `quantize` gives them).
pub fn encode(store_id: Id, model: u64, dims: u16, rows: &BTreeMap<Id, (Id, u32, Vec<u8>)>) -> Vec<u8> {
    let mut b = CommonHeader::new(file_type::TOKENS, store_id).encode().to_vec();
    b.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    b.extend_from_slice(&dims.to_le_bytes());
    b.extend_from_slice(&[0, 0]);
    b.extend_from_slice(&model.to_le_bytes());
    let c = crc(&[&b]);
    b.extend_from_slice(&c.to_le_bytes());
    b.extend_from_slice(&[0; 4]);
    let mut at = (HEAD + ENTRY * rows.len()) as u64;
    for (id, (version, n, rec)) in rows {
        let start = b.len();
        b.extend_from_slice(id);
        b.extend_from_slice(version);
        b.extend_from_slice(&at.to_le_bytes());
        b.extend_from_slice(&n.to_le_bytes());
        let c = crc(&[&b[start..]]);
        b.extend_from_slice(&c.to_le_bytes());
        at += rec.len() as u64;
    }
    for (_, _, rec) in rows.values() {
        b.extend_from_slice(rec);
    }
    b
}

pub fn decode_header(b: &[u8], store_id: Id) -> Result<TokensHeader, FormatError> {
    let b = b.get(..HEAD).ok_or(FormatError::Truncated)?;
    let h = CommonHeader::decode(b)?;
    if h.file_type != file_type::TOKENS || h.store_id != store_id {
        return invalid("not this store's token vectors");
    }
    if crc(&[&b[..56]]) != u32_at(b, 56) {
        return Err(FormatError::BadChecksum);
    }
    if b[46..48] != [0, 0] || b[60..64] != [0; 4] {
        return invalid("reserved bytes not zero");
    }
    Ok(TokensHeader { count: u32_at(b, 40), dims: u16_at(b, 44), model: u64_at(b, 48) })
}

pub fn decode_entry(b: &[u8]) -> Result<TokenEntry, FormatError> {
    let b = b.get(..ENTRY).ok_or(FormatError::Truncated)?;
    if crc(&[&b[..44]]) != u32_at(b, 44) {
        return Err(FormatError::BadChecksum);
    }
    Ok(TokenEntry { memory_id: id_at(b, 0), version_id: id_at(b, 16), offset: u64_at(b, 32), tokens: u32_at(b, 40) })
}

/// A record's length in bytes.
pub fn record_len(tokens: u32, dims: u16) -> u64 {
    tokens as u64 * (4 + dims as u64) + 4
}

/// Vectors waiting in RAM to be written: one model's, by memory.
#[derive(Default)]
pub(crate) struct Unsaved {
    model: u64,
    dims: u16,
    rows: BTreeMap<Id, (Id, u32, Vec<u8>)>,
    bytes: usize,
}

fn dir(root: &Path) -> PathBuf {
    root.join("tokens")
}

/// The generations, oldest first.
fn generations(root: &Path) -> Vec<(u32, PathBuf)> {
    let mut v: Vec<(u32, PathBuf)> = fs::read_dir(dir(root))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some((crate::store::parse_name(&e.file_name().to_string_lossy(), "t", ".vv")?, e.path())))
        .collect();
    v.sort();
    v
}

fn size(p: &Path) -> u64 {
    fs::metadata(p).map_or(0, |m| m.len())
}

/// One generation's header and entries, read without filling the page cache; `None` if damaged.
fn table(inner: &Inner, p: &Path) -> Option<(TokensHeader, Vec<TokenEntry>)> {
    let f = crate::cachefile::CacheFile::open(p, inner.ctx.keys()).ok()?;
    let mut h = [0u8; HEAD];
    f.read_exact_at(&mut h, 0).ok()?;
    let h = decode_header(&h, inner.ctx.store_id).ok()?;
    let mut b = vec![0u8; ENTRY * h.count as usize];
    f.read_exact_at(&mut b, HEAD as u64).ok()?;
    let e: Option<Vec<TokenEntry>> = b.chunks(ENTRY).map(|c| decode_entry(c).ok()).collect();
    Some((h, e?))
}

impl Inner {
    fn floor(&self) -> u64 {
        let t = &self.manifest.tokens;
        let total = crate::os_io::space(&self.root).map_or(0, |(_, total)| total);
        ((total as f64 * t.free_floor_percent / 100.0) as u64).max(t.free_floor_mb << 20)
    }

    /// Whether `bytes` more fit the free-space floor.
    pub(crate) fn room(&self, bytes: u64) -> bool {
        crate::os_io::space(&self.root).is_ok_and(|(free, _)| free.saturating_sub(bytes) >= self.floor())
    }

    /// Writes a generation after the newest; nothing if it would pass the floor.
    fn write_generation(&self, model: u64, dims: u16, rows: &BTreeMap<Id, (Id, u32, Vec<u8>)>) -> Result<bool> {
        let plain = encode(self.ctx.store_id, model, dims, rows);
        if !self.room(plain.len() as u64 + 4096) {
            return Ok(false);
        }
        let d = dir(&self.root);
        if !d.is_dir() {
            fs::create_dir(&d)?;
        }
        let no = generations(&self.root).last().map_or(1, |(n, _)| n + 1);
        self.ctx.replace_cache(&d.join(format!("t{no:08x}.vv")), plain)?;
        Ok(true)
    }

    /// Writes the vectors waiting in RAM as a generation, if they fit the budget and the floor;
    /// either way they leave RAM.
    pub(crate) fn save_tokens(&self) -> Result<()> {
        let mut u = self.tokens.lock().unwrap();
        self.save_locked(&mut u)
    }

    fn save_locked(&self, u: &mut Unsaved) -> Result<()> {
        if u.rows.is_empty() {
            return Ok(());
        }
        let rows = std::mem::take(&mut u.rows);
        u.bytes = 0;
        let held: u64 = generations(&self.root).iter().map(|(_, p)| size(p)).sum();
        let new = (HEAD + rows.len() * ENTRY) as u64 + rows.values().map(|r| r.2.len() as u64).sum::<u64>();
        if held + new <= self.manifest.tokens.cache_mb << 20 {
            self.write_generation(u.model, u.dims, &rows)?;
        }
        Ok(())
    }

    /// The purge's part: every generation holding a purged memory is written again without it
    /// (or deleted, if that can't be written), and the ones waiting in RAM go.
    pub(crate) fn purge_tokens(&self, gone: &BTreeSet<Id>) -> Result<()> {
        let mut u = self.tokens.lock().unwrap();
        let before = u.rows.len();
        u.rows.retain(|id, _| !gone.contains(id));
        if u.rows.len() != before {
            u.bytes = u.rows.values().map(|r| r.2.len()).sum();
        }
        for (_, p) in generations(&self.root) {
            match table(self, &p) {
                Some((_, e)) if !e.iter().any(|e| gone.contains(&e.memory_id)) => {}
                Some(_) => self.rewrite_tokens(&[p], &|id| !gone.contains(id))?,
                None => fs::remove_file(&p)?,
            }
        }
        Ok(())
    }

    /// Writes the entries of `from` that `keep` keeps (the newest per memory) as generations of at
    /// most `tokens.generation_mb`, then deletes `from`. Below the floor, it only deletes.
    fn rewrite_tokens(&self, from: &[PathBuf], keep: &dyn Fn(&Id) -> bool) -> Result<()> {
        let cap = (self.manifest.tokens.generation_mb << 20).max(1);
        let (mut part, mut part_bytes, mut kind, mut room) = (BTreeMap::new(), 0u64, None, true);
        let mut taken: BTreeSet<Id> = BTreeSet::new();
        for p in from.iter().rev() {
            // one input in RAM at a time: a generation is at most generation_mb
            let Ok(b) = crate::cachefile::read_once(p, self.ctx.keys()) else { continue };
            let Ok(h) = decode_header(&b, self.ctx.store_id) else { continue };
            if !room || *kind.get_or_insert((h.model, h.dims)) != (h.model, h.dims) {
                continue;
            }
            for c in b.get(HEAD..HEAD + ENTRY * h.count as usize).unwrap_or_default().chunks(ENTRY) {
                let Ok(e) = decode_entry(c) else { continue };
                let Some(rec) = b.get(e.offset as usize..(e.offset + record_len(e.tokens, h.dims)) as usize) else { continue };
                if !keep(&e.memory_id) || !taken.insert(e.memory_id) || dequantize(rec, h.dims as usize).is_none() {
                    continue;
                }
                part_bytes += rec.len() as u64 + ENTRY as u64;
                part.insert(e.memory_id, (e.version_id, e.tokens, rec.to_vec()));
                if part_bytes >= cap {
                    room = room && self.write_generation(h.model, h.dims, &std::mem::take(&mut part))?;
                    part_bytes = 0;
                }
            }
        }
        if let (true, false, Some((m, d))) = (room, part.is_empty(), kind) {
            self.write_generation(m, d, &part)?;
        }
        for p in from {
            let _ = fs::remove_file(p);
        }
        Ok(())
    }

    /// Sleep's part, with the writers paused: below the floor, delete the oldest generations;
    /// drop other models' generations; evict the weakest memories past the budget; rewrite the
    /// generations mostly dead; merge the small ones.
    pub(crate) fn sleep_tokens(&self, strength_of: &dyn Fn(&Id) -> Option<f64>) -> Result<()> {
        let mut u = self.tokens.lock().unwrap();
        self.save_locked(&mut u)?;
        let t = &self.manifest.tokens;
        let mut gens = generations(&self.root);
        while !gens.is_empty() && !self.room(0) {
            fs::remove_file(&gens.remove(0).1)?;
        }
        if t.cache_mb == 0 {
            for (_, p) in gens {
                fs::remove_file(p)?;
            }
            return Ok(());
        }
        let mut tables = Vec::new();
        for (_, p) in gens {
            match table(self, &p) {
                Some((h, e)) => tables.push((p, h, e)),
                None => fs::remove_file(&p)?,
            }
        }
        let Some(newest) = tables.last().map(|x| x.1) else { return Ok(()) };
        let (mut keep, mut other) = (Vec::new(), Vec::new());
        for x in tables {
            if (x.1.model, x.1.dims) == (newest.model, newest.dims) { keep.push(x) } else { other.push(x.0) }
        }
        for p in other {
            fs::remove_file(p)?;
        }
        // alive: the newest entry of a live memory; then the weakest go until 80% of the budget
        let mut live: HashMap<Id, f64> = HashMap::new();
        for e in keep.iter().flat_map(|x| &x.2) {
            if let (std::collections::hash_map::Entry::Vacant(v), Some(s)) = (live.entry(e.memory_id), strength_of(&e.memory_id)) {
                v.insert(s);
            }
        }
        let mut alive: HashMap<Id, (usize, u64)> = HashMap::new();
        for (g, (_, h, es)) in keep.iter().enumerate().rev() {
            for e in es.iter().filter(|e| live.contains_key(&e.memory_id)) {
                alive.entry(e.memory_id).or_insert((g, record_len(e.tokens, h.dims) + ENTRY as u64));
            }
        }
        let budget = t.cache_mb << 20;
        let held: u64 = keep.iter().map(|(p, ..)| size(p)).sum();
        let over = held > budget;
        if over {
            let mut by: Vec<(f64, Id)> = alive.keys().map(|id| (live[id], *id)).collect();
            by.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut total: u64 = alive.values().map(|a| a.1).sum();
            for (_, id) in by {
                if total <= budget / 5 * 4 {
                    break;
                }
                total -= alive.remove(&id).unwrap().1;
            }
        }
        let small = (t.generation_mb << 20) / 4;
        let (mut dead, mut smalls) = (Vec::new(), Vec::new());
        for (g, (p, h, es)) in keep.iter().enumerate() {
            let all: u64 = es.iter().map(|e| record_len(e.tokens, h.dims)).sum();
            let kept: u64 = es.iter().filter(|e| alive.get(&e.memory_id).is_some_and(|a| a.0 == g)).map(|e| record_len(e.tokens, h.dims)).sum();
            if over || kept * 2 < all || all == 0 {
                dead.push(p.clone());
            } else if size(p) < small {
                smalls.push(p.clone());
            }
        }
        if smalls.len() > 4 {
            dead.append(&mut smalls);
            dead.sort();
        }
        if !dead.is_empty() {
            self.rewrite_tokens(&dead, &|id| alive.contains_key(id))?;
        }
        Ok(())
    }
}

impl Store {
    /// Writes the token vectors waiting in RAM now, as close and sleep do.
    #[doc(hidden)] // for tests
    pub fn save_tokens_for_tests(&self) {
        self.inner.save_tokens().unwrap();
    }

    /// The token vectors cached for each `(memory, version)` by the model `model` with `dims`
    /// numbers a token: row-major `f32`, token count × `dims`, or `None` for a miss (none kept,
    /// another version's, or damaged). Recall never reads these; a reranker does.
    pub fn token_vectors(&self, model: &str, dims: u16, asked: &[(Id, Id)]) -> Result<Vec<Option<Vec<f32>>>> {
        let (inner, m) = (&self.inner, model_hash(model));
        let mut out: Vec<Option<Vec<f32>>> = vec![None; asked.len()];
        {
            let u = inner.tokens.lock().unwrap();
            if (u.model, u.dims) == (m, dims) {
                for (o, (id, v)) in out.iter_mut().zip(asked) {
                    *o = u.rows.get(id).filter(|r| r.0 == *v).and_then(|r| dequantize(&r.2, dims as usize));
                }
            }
        }
        let mut gens = generations(&inner.root);
        gens.reverse();
        let mut seen: BTreeSet<Id> = out.iter().zip(asked).filter(|(o, _)| o.is_some()).map(|(_, a)| a.0).collect();
        for (_, p) in gens {
            if seen.len() == asked.len() {
                break;
            }
            let Ok(f) = crate::cachefile::CacheFile::open(&p, inner.ctx.keys()) else { continue };
            let mut h = [0u8; HEAD];
            let Some(h) = f.read_exact_at(&mut h, 0).ok().and_then(|_| decode_header(&h, inner.ctx.store_id).ok()) else { continue };
            if (h.model, h.dims) != (m, dims) {
                continue;
            }
            let entry = |i: u32| -> Option<TokenEntry> {
                let mut b = [0u8; ENTRY];
                f.read_exact_at(&mut b, HEAD as u64 + i as u64 * ENTRY as u64).ok()?;
                decode_entry(&b).ok()
            };
            for (o, (id, v)) in out.iter_mut().zip(asked) {
                if seen.contains(id) {
                    continue;
                }
                let (mut lo, mut hi) = (0u32, h.count);
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let Some(e) = entry(mid) else { break };
                    match e.memory_id.cmp(id) {
                        std::cmp::Ordering::Less => lo = mid + 1,
                        std::cmp::Ordering::Greater => hi = mid,
                        std::cmp::Ordering::Equal => {
                            seen.insert(*id); // the newest generation holding the memory decides
                            if e.version_id == *v {
                                let mut rec = vec![0u8; record_len(e.tokens, dims) as usize];
                                *o = f.read_exact_at(&mut rec, e.offset).ok().and_then(|_| dequantize(&rec, dims as usize));
                            }
                            break;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Keeps token vectors for later recalls: each `(memory, version, rows)`, rows row-major
    /// `f32`, `dims` numbers a token, stored as int8 with a scale per token. They wait in RAM
    /// and are written at `tokens.batch_mb`, at sleep and at close, within `tokens.cache_mb` and
    /// the free-space floor. Returns how many were taken: 0 for a guest or with the cache off.
    pub fn keep_token_vectors(&self, model: &str, dims: u16, items: &[(Id, Id, &[f32])]) -> Result<usize> {
        let inner = &self.inner;
        if !self.is_owner() || inner.manifest.tokens.cache_mb == 0 || dims == 0 {
            return Ok(0);
        }
        if items.iter().any(|(_, _, r)| r.is_empty() || r.len() % dims as usize != 0) {
            return Err(Error::BadInput("token vectors must be whole rows of dims numbers"));
        }
        let m = model_hash(model);
        let mut u = inner.tokens.lock().unwrap();
        if (u.model, u.dims) != (m, dims) {
            inner.save_locked(&mut u)?;
            (u.model, u.dims) = (m, dims);
        }
        for (id, v, rows) in items {
            let rec = quantize(rows, dims as usize);
            u.bytes += rec.len();
            if let Some(old) = u.rows.insert(*id, (*v, (rows.len() / dims as usize) as u32, rec)) {
                u.bytes -= old.2.len();
            }
        }
        if u.bytes as u64 >= inner.manifest.tokens.batch_mb << 20 {
            inner.save_locked(&mut u)?;
        }
        Ok(items.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> BTreeMap<Id, (Id, u32, Vec<u8>)> {
        let mut r = BTreeMap::new();
        for i in 0..3u8 {
            let v: Vec<f32> = (0..2 * 4).map(|j| (j as f32 - 3.5) * (i + 1) as f32 / 10.0).collect();
            r.insert([i + 1; 16], ([i + 9; 16], 2, quantize(&v, 4)));
        }
        r
    }

    #[test]
    fn a_generation_round_trips() {
        let sid = [7u8; 16];
        let b = encode(sid, model_hash("m"), 4, &rows());
        let h = decode_header(&b, sid).unwrap();
        assert_eq!(h, TokensHeader { count: 3, dims: 4, model: model_hash("m") });
        for (i, (id, (v, n, rec))) in rows().iter().enumerate() {
            let e = decode_entry(&b[HEAD + i * ENTRY..]).unwrap();
            assert_eq!((e.memory_id, e.version_id, e.tokens), (*id, *v, *n));
            assert_eq!(&b[e.offset as usize..(e.offset + record_len(e.tokens, 4)) as usize], &rec[..]);
        }
        assert_eq!(b.len() as u64, (HEAD + 3 * ENTRY) as u64 + 3 * record_len(2, 4));
    }

    #[test]
    fn int8_keeps_each_number_within_half_a_step() {
        let v: Vec<f32> = (0..96).map(|j| ((j * 37 % 19) as f32 - 9.0) / 7.0).collect();
        let back = dequantize(&quantize(&v, 96), 96).unwrap();
        let step = v.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
        assert!(v.iter().zip(&back).all(|(a, b)| (a - b).abs() <= step / 2.0 + 1e-6));
        assert_eq!(dequantize(&quantize(&[0.0; 4], 4), 4).unwrap(), vec![0.0; 4]);
    }

    #[test]
    fn every_flipped_byte_is_caught() {
        let sid = [7u8; 16];
        let b = encode(sid, model_hash("m"), 4, &rows());
        let entries_end = HEAD + 3 * ENTRY;
        for i in 0..b.len() {
            let mut x = b.clone();
            x[i] ^= 0x01;
            let caught = if i < HEAD {
                decode_header(&x, sid).is_err()
            } else if i < entries_end {
                decode_entry(&x[HEAD + (i - HEAD) / ENTRY * ENTRY..]).is_err()
            } else {
                // the record holding the byte fails its checksum
                (0..3).any(|k| {
                    let e = decode_entry(&x[HEAD + k * ENTRY..]).unwrap();
                    let r = e.offset as usize..(e.offset + record_len(e.tokens, 4)) as usize;
                    r.contains(&i) && dequantize(&x[r], 4).is_none()
                })
            };
            assert!(caught, "byte {i} flipped went unnoticed");
        }
    }
}
