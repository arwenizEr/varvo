//! Cache files rebuilt from segments: the cluster index (file_type 2) and centroids (file_type 3).

use super::{crc, file_type, i64_at, id_at, invalid, put, u16_at, u32_at, u64_at, CommonHeader, EmbedSpec, Embedding, FormatError, Id, Result};
use std::collections::{BTreeMap, BTreeSet};

pub const INDEX_ENTRY_LEN: usize = 80;
const INDEX_HEADER_LEN: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IndexEntry {
    pub segment_no: u32,
    pub offset: u64,
    pub first_seen: i64,
    pub last_access: [i64; 3],
    pub access_count: u32,
    pub class: u8,
    pub level: u8,
    pub trust: u8,
    pub deleted: bool,
    /// The memory's home is another cluster; segment/offset point at the pointer record.
    pub pointer: bool,
    pub importance: u8,
    pub expires_at: i64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct IndexFile {
    pub cluster_no: u32,
    /// (segment_no, end of the last record read in it).
    pub covered_through: (u32, u64),
    pub entries: BTreeMap<Id, IndexEntry>,
    pub terms: BTreeMap<String, BTreeSet<Id>>,
}

fn take<'a>(b: &'a [u8], o: &mut usize, n: usize) -> Result<&'a [u8]> {
    let s = b.get(*o..*o + n).ok_or(FormatError::Truncated)?;
    *o += n;
    Ok(s)
}

/// Splits off and checks the trailing file_crc.
fn checked(b: &[u8]) -> Result<&[u8]> {
    if b.len() < 4 {
        return Err(FormatError::Truncated);
    }
    let (body, tail) = b.split_at(b.len() - 4);
    if crc(&[body]) != u32_at(tail, 0) {
        return Err(FormatError::BadChecksum);
    }
    Ok(body)
}

fn with_crc(mut b: Vec<u8>) -> Vec<u8> {
    let c = crc(&[&b]);
    b.extend_from_slice(&c.to_le_bytes());
    b
}

impl IndexFile {
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        let mut b = vec![0u8; INDEX_HEADER_LEN];
        put(&mut b, 0, &CommonHeader::new(file_type::INDEX, store_id).encode());
        put(&mut b, 40, &self.cluster_no.to_le_bytes());
        put(&mut b, 44, &(self.entries.len() as u32).to_le_bytes());
        put(&mut b, 48, &self.covered_through.0.to_le_bytes());
        put(&mut b, 52, &(self.terms.len() as u32).to_le_bytes());
        put(&mut b, 56, &self.covered_through.1.to_le_bytes());
        for (id, e) in &self.entries {
            let mut x = [0u8; INDEX_ENTRY_LEN];
            put(&mut x, 0, id);
            put(&mut x, 16, &e.segment_no.to_le_bytes());
            put(&mut x, 24, &e.offset.to_le_bytes());
            put(&mut x, 32, &e.first_seen.to_le_bytes());
            for (i, t) in e.last_access.iter().enumerate() {
                put(&mut x, 40 + 8 * i, &t.to_le_bytes());
            }
            put(&mut x, 64, &e.access_count.to_le_bytes());
            x[68] = e.class;
            x[69] = e.level;
            x[70] = e.trust;
            x[71] = e.deleted as u8 | (e.pointer as u8) << 1 | e.importance << 2;
            put(&mut x, 72, &e.expires_at.to_le_bytes());
            b.extend_from_slice(&x);
        }
        for (term, ids) in &self.terms {
            b.extend_from_slice(&(term.len() as u32).to_le_bytes());
            b.extend_from_slice(term.as_bytes());
            b.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            ids.iter().for_each(|id| b.extend_from_slice(id));
        }
        with_crc(b)
    }

    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let b = checked(b)?;
        let h = CommonHeader::decode(b)?;
        if h.file_type != file_type::INDEX || h.store_id != store_id {
            return invalid("not this store's index");
        }
        if b.len() < INDEX_HEADER_LEN {
            return Err(FormatError::Truncated);
        }
        let mut o = INDEX_HEADER_LEN;
        let mut idx = IndexFile {
            cluster_no: u32_at(b, 40),
            covered_through: (u32_at(b, 48), u64_at(b, 56)),
            ..Default::default()
        };
        for _ in 0..u32_at(b, 44) {
            let x = take(b, &mut o, INDEX_ENTRY_LEN)?;
            let flags = x[71];
            if u32_at(x, 20) != 0 || flags >> 4 != 0 || flags >> 2 > 2 {
                return invalid("index entry reserved bits");
            }
            let e = IndexEntry {
                segment_no: u32_at(x, 16),
                offset: u64_at(x, 24),
                first_seen: i64_at(x, 32),
                last_access: [i64_at(x, 40), i64_at(x, 48), i64_at(x, 56)],
                access_count: u32_at(x, 64),
                class: x[68],
                level: x[69],
                trust: x[70],
                deleted: flags & 1 != 0,
                pointer: flags & 2 != 0,
                importance: flags >> 2,
                expires_at: i64_at(x, 72),
            };
            let id = id_at(x, 0);
            if idx.entries.last_key_value().is_some_and(|(k, _)| *k >= id) {
                return invalid("index entries not sorted");
            }
            idx.entries.insert(id, e);
        }
        for _ in 0..u32_at(b, 52) {
            let n = u32_at(take(b, &mut o, 4)?, 0) as usize;
            let term = std::str::from_utf8(take(b, &mut o, n)?).or_else(|_| invalid("utf-8"))?.to_owned();
            if idx.terms.last_key_value().is_some_and(|(k, _)| *k >= term) {
                return invalid("terms not sorted");
            }
            let mut ids = BTreeSet::new();
            for _ in 0..u32_at(take(b, &mut o, 4)?, 0) {
                let id = id_at(take(b, &mut o, 16)?, 0);
                if ids.last().is_some_and(|l| *l >= id) {
                    return invalid("term ids not sorted");
                }
                ids.insert(id);
            }
            idx.terms.insert(term, ids);
        }
        if o != b.len() {
            return invalid("trailing bytes");
        }
        Ok(idx)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CentroidEntry {
    pub cluster_no: u32,
    pub live_records: u32,
    pub centroid: Embedding,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CentroidsFile {
    pub model_hash: [u8; 8],
    pub spec: EmbedSpec,
    pub clusters: Vec<CentroidEntry>,
}

impl CentroidsFile {
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        let mut b = CommonHeader::new(file_type::CENTROIDS, store_id).encode().to_vec();
        b.extend_from_slice(&self.model_hash);
        b.extend_from_slice(&self.spec.dims.to_le_bytes());
        b.push(self.spec.encoding);
        b.extend_from_slice(&(self.clusters.len() as u32).to_le_bytes());
        for c in &self.clusters {
            assert_eq!(c.centroid.spec(), self.spec, "centroid encoding differs from the file's");
            b.extend_from_slice(&c.cluster_no.to_le_bytes());
            b.extend_from_slice(&c.live_records.to_le_bytes());
            c.centroid.encode(&mut b);
        }
        with_crc(b)
    }

    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let b = checked(b)?;
        let h = CommonHeader::decode(b)?;
        if h.file_type != file_type::CENTROIDS || h.store_id != store_id {
            return invalid("not this store's centroids");
        }
        let mut o = 40;
        let head = take(b, &mut o, 15)?;
        let spec = EmbedSpec { dims: u16_at(head, 8), encoding: head[10] };
        let vlen = Embedding::byte_len(spec).ok_or(FormatError::Invalid("embedding encoding"))?;
        let mut clusters = Vec::new();
        for _ in 0..u32_at(head, 11) {
            let x = take(b, &mut o, 8 + vlen)?;
            clusters.push(CentroidEntry { cluster_no: u32_at(x, 0), live_records: u32_at(x, 4), centroid: Embedding::decode(&x[8..], spec)? });
        }
        if o != b.len() {
            return invalid("trailing bytes");
        }
        Ok(CentroidsFile { model_hash: head[..8].try_into().unwrap(), spec, clusters })
    }
}

/// `clock.silt` (file_type 7): the agent clock, in microseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockFile {
    pub agent_time: i64,
    pub last_wall_time: i64,
}

impl ClockFile {
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        let mut b = CommonHeader::new(file_type::CLOCK, store_id).encode().to_vec();
        b.extend_from_slice(&self.agent_time.to_le_bytes());
        b.extend_from_slice(&self.last_wall_time.to_le_bytes());
        with_crc(b)
    }

    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let b = checked(b)?;
        let h = CommonHeader::decode(b)?;
        if h.file_type != file_type::CLOCK || h.store_id != store_id {
            return invalid("not this store's clock");
        }
        if b.len() != 56 {
            return invalid("clock length");
        }
        Ok(ClockFile { agent_time: i64_at(b, 40), last_wall_time: i64_at(b, 48) })
    }
}

/// One archived version as the locator lists it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchivedAt {
    pub version_id: Id,
    pub level: u8,
    pub archive_no: u32,
    pub offset: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocatorMemory {
    pub home: u32,
    /// Zero if none.
    pub pointer: u32,
    /// Oldest first.
    pub archived: Vec<ArchivedAt>,
}

/// `locator.silt` (file_type 8): where each memory, term, cache key and session lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocatorFile {
    /// How far each cluster's records were read: (segment_no, offset).
    pub covered: BTreeMap<u32, (u32, u64)>,
    /// How far the archive was read: (archive file number, offset).
    pub archive_covered: (u32, u64),
    pub memories: BTreeMap<Id, LocatorMemory>,
    pub terms: BTreeMap<String, BTreeSet<u32>>,
    pub cache_keys: BTreeMap<[u8; 32], Id>,
    /// Memory ids in write order (UUIDv7 order is creation order).
    pub sessions: BTreeMap<u64, BTreeSet<Id>>,
}

fn take_u32(b: &[u8], o: &mut usize) -> Result<u32> {
    Ok(u32_at(take(b, o, 4)?, 0))
}

fn take_u64(b: &[u8], o: &mut usize) -> Result<u64> {
    Ok(u64_at(take(b, o, 8)?, 0))
}

impl LocatorFile {
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        let mut b = CommonHeader::new(file_type::LOCATOR, store_id).encode().to_vec();
        let u32s = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        u32s(&mut b, self.covered.len() as u32);
        for (no, (seg, off)) in &self.covered {
            u32s(&mut b, *no);
            u32s(&mut b, *seg);
            b.extend_from_slice(&off.to_le_bytes());
        }
        u32s(&mut b, self.archive_covered.0);
        b.extend_from_slice(&self.archive_covered.1.to_le_bytes());
        u32s(&mut b, self.memories.len() as u32);
        for (id, m) in &self.memories {
            b.extend_from_slice(id);
            u32s(&mut b, m.home);
            u32s(&mut b, m.pointer);
            u32s(&mut b, m.archived.len() as u32);
            for a in &m.archived {
                b.extend_from_slice(&a.version_id);
                b.extend_from_slice(&[a.level, 0, 0, 0]);
                u32s(&mut b, a.archive_no);
                b.extend_from_slice(&a.offset.to_le_bytes());
            }
        }
        u32s(&mut b, self.terms.len() as u32);
        for (t, cs) in &self.terms {
            u32s(&mut b, t.len() as u32);
            b.extend_from_slice(t.as_bytes());
            u32s(&mut b, cs.len() as u32);
            cs.iter().for_each(|c| u32s(&mut b, *c));
        }
        u32s(&mut b, self.cache_keys.len() as u32);
        for (k, id) in &self.cache_keys {
            b.extend_from_slice(k);
            b.extend_from_slice(id);
        }
        u32s(&mut b, self.sessions.len() as u32);
        for (s, ids) in &self.sessions {
            b.extend_from_slice(&s.to_le_bytes());
            u32s(&mut b, ids.len() as u32);
            ids.iter().for_each(|id| b.extend_from_slice(id));
        }
        with_crc(b)
    }

    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let b = checked(b)?;
        let h = CommonHeader::decode(b)?;
        if h.file_type != file_type::LOCATOR || h.store_id != store_id {
            return invalid("not this store's locator");
        }
        let (mut l, mut o) = (LocatorFile::default(), 40);
        for _ in 0..take_u32(b, &mut o)? {
            let no = take_u32(b, &mut o)?;
            let seg = take_u32(b, &mut o)?;
            l.covered.insert(no, (seg, take_u64(b, &mut o)?));
        }
        l.archive_covered = (take_u32(b, &mut o)?, take_u64(b, &mut o)?);
        for _ in 0..take_u32(b, &mut o)? {
            let id = id_at(take(b, &mut o, 16)?, 0);
            let (home, pointer) = (take_u32(b, &mut o)?, take_u32(b, &mut o)?);
            let mut archived = Vec::new();
            for _ in 0..take_u32(b, &mut o)? {
                let version_id = id_at(take(b, &mut o, 16)?, 0);
                let lv = take(b, &mut o, 4)?;
                if lv[1..] != [0; 3] || lv[0] > 3 {
                    return invalid("archived level");
                }
                archived.push(ArchivedAt { version_id, level: lv[0], archive_no: take_u32(b, &mut o)?, offset: take_u64(b, &mut o)? });
            }
            l.memories.insert(id, LocatorMemory { home, pointer, archived });
        }
        for _ in 0..take_u32(b, &mut o)? {
            let n = take_u32(b, &mut o)? as usize;
            let t = std::str::from_utf8(take(b, &mut o, n)?).or_else(|_| invalid("utf-8"))?.to_owned();
            let cs = (0..take_u32(b, &mut o)?).map(|_| take_u32(b, &mut o)).collect::<Result<_>>()?;
            l.terms.insert(t, cs);
        }
        for _ in 0..take_u32(b, &mut o)? {
            let k: [u8; 32] = take(b, &mut o, 32)?.try_into().unwrap();
            l.cache_keys.insert(k, id_at(take(b, &mut o, 16)?, 0));
        }
        for _ in 0..take_u32(b, &mut o)? {
            let s = take_u64(b, &mut o)?;
            let ids = (0..take_u32(b, &mut o)?).map(|_| Ok(id_at(take(b, &mut o, 16)?, 0))).collect::<Result<_>>()?;
            l.sessions.insert(s, ids);
        }
        if o != b.len() {
            return invalid("trailing bytes");
        }
        Ok(l)
    }
}

/// One focus entry: a memory the agent is using now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FocusEntry {
    pub memory_id: Id,
    /// Agent clock.
    pub added_at: i64,
    /// Agent clock; never evicted before it; zero = not pinned.
    pub pinned_until: i64,
}

/// `focus.silt` (file_type 4).
pub fn encode_focus(entries: &[FocusEntry], store_id: Id) -> Vec<u8> {
    let mut b = CommonHeader::new(file_type::FOCUS, store_id).encode().to_vec();
    b.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        b.extend_from_slice(&e.memory_id);
        b.extend_from_slice(&e.added_at.to_le_bytes());
        b.extend_from_slice(&e.pinned_until.to_le_bytes());
    }
    with_crc(b)
}

pub fn decode_focus(b: &[u8], store_id: Id) -> Result<Vec<FocusEntry>> {
    let b = checked(b)?;
    let h = CommonHeader::decode(b)?;
    if h.file_type != file_type::FOCUS || h.store_id != store_id {
        return invalid("not this store's focus file");
    }
    let mut o = 40;
    let n = take_u32(b, &mut o)?;
    let entries = (0..n)
        .map(|_| {
            let x = take(b, &mut o, 32)?;
            Ok(FocusEntry { memory_id: id_at(x, 0), added_at: i64_at(x, 16), pinned_until: i64_at(x, 24) })
        })
        .collect::<Result<_>>()?;
    if o != b.len() {
        return invalid("trailing bytes");
    }
    Ok(entries)
}
