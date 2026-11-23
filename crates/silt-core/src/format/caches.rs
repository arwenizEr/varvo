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
