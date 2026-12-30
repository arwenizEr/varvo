//! Records in a segment: the version record and the 48-byte small records.

use super::{align8, crc, f32_at, i64_at, id_at, invalid, put, u16_at, u32_at, u64_at, Body, FormatError, Id, Result};

pub const SYNC: [u8; 4] = *b"RCD1";
pub const VERSION_HEADER_LEN: usize = 160;
pub const SMALL_LEN: usize = 48;

pub const KIND_VERSION: u8 = 1;
pub const KIND_ACCESS: u8 = 2;
pub const KIND_NOTE: u8 = 3;
pub const KIND_TOMBSTONE: u8 = 4;
pub const KIND_POINTER: u8 = 5;

pub const ENC_F16: u8 = 1;
pub const ENC_I8: u8 = 2;
/// 4 bits per dimension: a vectors file's rows only, never a record.
pub const ENC_I4: u8 = 3;

pub const CLASS_PINNED: u8 = 1;
pub const CLASS_CACHE: u8 = 2;
const FLAG_OLDER_IN_ARCHIVE: u8 = 0b10;

#[derive(Debug, Clone, PartialEq)]
pub enum Embedding {
    /// IEEE 754 binary16 bit patterns.
    F16(Vec<u16>),
    /// Each value = byte × scale.
    I8 { scale: f32, values: Vec<i8> },
}

/// How embeddings are stored where the record itself doesn't say (pointers: from `MANIFEST`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbedSpec {
    pub dims: u16,
    pub encoding: u8,
}

impl Embedding {
    pub fn from_f32_f16(v: &[f32]) -> Self {
        Embedding::F16(v.iter().map(|x| half::f16::from_f32(*x).to_bits()).collect())
    }

    pub fn from_f32_i8(v: &[f32]) -> Self {
        let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        let scale = if max > 0.0 { max / 127.0 } else { 1.0 };
        Embedding::I8 { scale, values: v.iter().map(|x| (x / scale).round().clamp(-127.0, 127.0) as i8).collect() }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            Embedding::F16(v) => {
                use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
                let mut out = vec![0.0; v.len()];
                v.reinterpret_cast::<half::f16>().convert_to_f32_slice(&mut out); // SIMD where the CPU has it
                out
            }
            Embedding::I8 { scale, values } => values.iter().map(|q| *q as f32 * scale).collect(),
        }
    }

    pub fn spec(&self) -> EmbedSpec {
        let (dims, encoding) = match self {
            Embedding::F16(v) => (v.len(), ENC_F16),
            Embedding::I8 { values, .. } => (values.len(), ENC_I8),
        };
        EmbedSpec { dims: u16::try_from(dims).expect("embedding over 65535 dims"), encoding }
    }

    pub fn byte_len(spec: EmbedSpec) -> Option<usize> {
        let d = spec.dims as usize;
        match spec.encoding {
            ENC_F16 => Some(2 * d),
            ENC_I8 => Some(4 + d),
            _ => None,
        }
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Embedding::F16(v) => v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            Embedding::I8 { scale, values } => {
                out.extend_from_slice(&scale.to_le_bytes());
                out.extend(values.iter().map(|q| *q as u8));
            }
        }
    }

    /// Encoded bytes straight to the floats `decode(..).to_f32()` gives, into a buffer `dims` long.
    pub fn decode_f32(b: &[u8], spec: EmbedSpec, out: &mut [f32]) -> Result<()> {
        if Self::byte_len(spec) != Some(b.len()) || out.len() != spec.dims as usize {
            return invalid("embedding length or encoding");
        }
        match spec.encoding {
            ENC_F16 => {
                // through a u16 buffer, so the slice conversion can use SIMD; the values are exact
                use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
                let mut bits = [0u16; 64];
                for (cb, co) in b.chunks(128).zip(out.chunks_mut(64)) {
                    let n = co.len();
                    bits[..n].iter_mut().zip(cb.as_chunks::<2>().0).for_each(|(w, c)| *w = u16::from_le_bytes(*c));
                    bits[..n].reinterpret_cast::<half::f16>().convert_to_f32_slice(co);
                }
            }
            _ => {
                let scale = f32_at(b, 0);
                b[4..].iter().zip(out).for_each(|(x, o)| *o = *x as i8 as f32 * scale);
            }
        }
        Ok(())
    }

    pub fn decode(b: &[u8], spec: EmbedSpec) -> Result<Self> {
        if Self::byte_len(spec) != Some(b.len()) {
            return invalid("embedding length or encoding");
        }
        Ok(match spec.encoding {
            ENC_F16 => Embedding::F16(b.as_chunks::<2>().0.iter().map(|c| u16_at(c, 0)).collect()),
            _ => Embedding::I8 { scale: f32_at(b, 0), values: b[4..].iter().map(|x| *x as i8).collect() },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VersionRecord {
    pub class: u8,
    pub level: u8,
    pub source_kind: u8,
    pub trust: u8,
    /// Flags bit 1: an older version of this memory is in the archive.
    pub older_in_archive: bool,
    pub memory_id: Id,
    pub version_id: Id,
    pub prev_version_id: Id,
    pub created_at: i64,
    pub first_seen: i64,
    pub last_access: [i64; 3],
    pub access_count: u32,
    pub strength: f32,
    pub expires_at: i64,
    pub model_hash: [u8; 8],
    pub cluster_no: u32,
    pub importance: u8,
    pub session_no: u64,
    pub embedding: Embedding,
    pub body: Body,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SmallBody {
    Access,
    /// An access record standing for `earlier` uses before its own; never zero.
    Uses { earlier: u32 },
    /// `conflict`: a contradiction from a less-trusted source, kept for the user to settle.
    Note { text: String, conflict: bool },
    /// `pointer_only`: retires this cluster's pointer to the memory, not the memory itself.
    Tombstone { pointer_only: bool },
    /// `embedding`: none in a bare pointer, which reads it from its home's record.
    Pointer { home_cluster: u32, embedding: Option<Embedding> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SmallRecord {
    pub source_kind: u8,
    pub trust: u8,
    pub memory_id: Id,
    /// Agent clock, except wall clock in tombstones.
    pub time: i64,
    pub body: SmallBody,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Record {
    Version(VersionRecord),
    Small(SmallRecord),
}

fn pad(mut b: Vec<u8>) -> Vec<u8> {
    b.resize(align8(b.len()), 0);
    b
}

impl Record {
    pub fn memory_id(&self) -> Id {
        match self {
            Record::Version(v) => v.memory_id,
            Record::Small(s) => s.memory_id,
        }
    }

    /// The record's bytes, zero-padded to 8.
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Record::Version(v) => v.encode(),
            Record::Small(s) => s.encode(),
        }
    }
}

impl VersionRecord {
    fn encode(&self) -> Vec<u8> {
        let mut tail = Vec::new();
        self.embedding.encode(&mut tail);
        let embed_len = tail.len();
        self.body.encode(&mut tail);
        let spec = self.embedding.spec();
        let mut h = vec![0u8; VERSION_HEADER_LEN];
        put(&mut h, 0, &SYNC);
        put(&mut h, 4, &((VERSION_HEADER_LEN + tail.len()) as u32).to_le_bytes());
        put(&mut h, 8, &(VERSION_HEADER_LEN as u16).to_le_bytes());
        h[10] = KIND_VERSION;
        h[11] = self.class;
        h[12] = self.level;
        h[13] = self.source_kind;
        h[14] = self.trust;
        h[15] = if self.older_in_archive { FLAG_OLDER_IN_ARCHIVE } else { 0 };
        put(&mut h, 16, &self.memory_id);
        put(&mut h, 32, &self.version_id);
        put(&mut h, 48, &self.prev_version_id);
        put(&mut h, 64, &self.created_at.to_le_bytes());
        put(&mut h, 72, &self.first_seen.to_le_bytes());
        for (i, t) in self.last_access.iter().enumerate() {
            put(&mut h, 80 + 8 * i, &t.to_le_bytes());
        }
        put(&mut h, 104, &self.access_count.to_le_bytes());
        put(&mut h, 108, &self.strength.to_le_bytes());
        put(&mut h, 112, &self.expires_at.to_le_bytes());
        put(&mut h, 120, &self.model_hash);
        put(&mut h, 128, &self.cluster_no.to_le_bytes());
        put(&mut h, 132, &spec.dims.to_le_bytes());
        h[134] = spec.encoding;
        h[135] = self.importance;
        put(&mut h, 136, &((tail.len() - embed_len) as u32).to_le_bytes());
        put(&mut h, 140, &crc(&[&tail]).to_le_bytes());
        put(&mut h, 144, &self.session_no.to_le_bytes());
        let c = crc(&[&h[..152], &h[156..]]);
        put(&mut h, 152, &c.to_le_bytes());
        h.extend_from_slice(&tail);
        pad(h)
    }

    fn parse(b: &[u8]) -> Result<Self> {
        let hl = u16_at(b, 8) as usize;
        let (class, level, source_kind, trust, flags, importance) = (b[11], b[12], b[13], b[14], b[15], b[135]);
        if b[10] != KIND_VERSION {
            return invalid("kind");
        }
        if class > 3 || level > 3 || source_kind > 5 || trust > 3 || importance > 2 {
            return invalid("field out of range");
        }
        if flags & !FLAG_OLDER_IN_ARCHIVE != 0 || b[156..hl].iter().any(|x| *x != 0) {
            return invalid("unknown flags or reserved bytes");
        }
        let expires_at = i64_at(b, 112);
        if class != CLASS_CACHE && expires_at != 0 {
            return invalid("expires_at outside cache class");
        }
        let spec = EmbedSpec { dims: u16_at(b, 132), encoding: b[134] };
        let el = Embedding::byte_len(spec).ok_or(super::FormatError::Invalid("embedding encoding"))?;
        let body_len = u32_at(b, 136) as usize;
        if hl + el + body_len != b.len() {
            return invalid("record_len does not match embedding + body");
        }
        Ok(VersionRecord {
            class,
            level,
            source_kind,
            trust,
            older_in_archive: flags != 0,
            memory_id: id_at(b, 16),
            version_id: id_at(b, 32),
            prev_version_id: id_at(b, 48),
            created_at: i64_at(b, 64),
            first_seen: i64_at(b, 72),
            last_access: [i64_at(b, 80), i64_at(b, 88), i64_at(b, 96)],
            access_count: u32_at(b, 104),
            strength: f32_at(b, 108),
            expires_at,
            model_hash: b[120..128].try_into().unwrap(),
            cluster_no: u32_at(b, 128),
            importance,
            session_no: u64_at(b, 144),
            embedding: Embedding::decode(&b[hl..hl + el], spec)?,
            body: Body::decode(&b[hl + el..])?,
        })
    }
}

impl SmallRecord {
    fn encode(&self) -> Vec<u8> {
        let mut b = vec![0u8; SMALL_LEN];
        let (kind, extra) = match &self.body {
            SmallBody::Access => (KIND_ACCESS, 0),
            SmallBody::Uses { earlier } => (KIND_ACCESS, *earlier),
            SmallBody::Note { text, conflict } => {
                put(&mut b, 36, &(text.len() as u32).to_le_bytes());
                b[11] = *conflict as u8;
                b.extend_from_slice(text.as_bytes());
                (KIND_NOTE, 0)
            }
            SmallBody::Tombstone { pointer_only } => {
                b[11] = *pointer_only as u8;
                (KIND_TOMBSTONE, 0)
            }
            SmallBody::Pointer { home_cluster, embedding } => {
                if let Some(e) = embedding {
                    e.encode(&mut b);
                }
                (KIND_POINTER, *home_cluster)
            }
        };
        let len = b.len() as u32;
        put(&mut b, 0, &SYNC);
        put(&mut b, 4, &len.to_le_bytes());
        b[8] = kind;
        b[9] = self.source_kind;
        b[10] = self.trust;
        put(&mut b, 12, &self.memory_id);
        put(&mut b, 28, &self.time.to_le_bytes());
        put(&mut b, 44, &extra.to_le_bytes());
        let c = crc(&[&b[..40], &b[44..]]);
        put(&mut b, 40, &c.to_le_bytes());
        pad(b)
    }

    fn parse(b: &[u8], pointer_embed: EmbedSpec) -> Result<Self> {
        let (kind, source_kind, trust) = (b[8], b[9], b[10]);
        if source_kind > 5 || trust > 3 || b[11] > (kind == KIND_NOTE || kind == KIND_TOMBSTONE) as u8 {
            return invalid("field out of range");
        }
        let text_len = u32_at(b, 36) as usize;
        let at44 = u32_at(b, 44);
        if kind != KIND_POINTER && kind != KIND_ACCESS && at44 != 0 {
            return invalid("reserved bytes not zero");
        }
        if kind != KIND_NOTE && text_len != 0 {
            return invalid("text_len outside note");
        }
        let body = match kind {
            KIND_ACCESS | KIND_TOMBSTONE if b.len() != SMALL_LEN => return invalid("record_len"),
            KIND_ACCESS if at44 == 0 => SmallBody::Access,
            KIND_ACCESS => SmallBody::Uses { earlier: at44 },
            KIND_TOMBSTONE => SmallBody::Tombstone { pointer_only: b[11] == 1 },
            KIND_NOTE if b.len() != SMALL_LEN + text_len => return invalid("record_len"),
            KIND_NOTE => SmallBody::Note { text: std::str::from_utf8(&b[SMALL_LEN..]).or_else(|_| invalid("utf-8"))?.to_owned(), conflict: b[11] == 1 },
            KIND_POINTER => SmallBody::Pointer {
                home_cluster: at44,
                embedding: if b.len() == SMALL_LEN { None } else { Some(Embedding::decode(&b[SMALL_LEN..], pointer_embed)?) },
            },
            _ => return invalid("kind"),
        };
        Ok(SmallRecord { source_kind, trust, memory_id: id_at(b, 12), time: i64_at(b, 28), body })
    }
}

/// Checks the sync, length, checksums and zero padding of the record at the start of `b`.
/// Returns its `record_len`, or `None` for a torn or damaged record.
pub fn frame(b: &[u8], max_record_bytes: usize) -> Option<usize> {
    // an encrypted record frames without the key: its sync, length, CRC and zero padding
    if b.len() >= 4 && &b[..4] == crate::crypto::RCE1 {
        let len = crate::crypto::rce1_len(b).filter(|l| *l <= max_record_bytes.saturating_add(crate::crypto::RCE1_OVERHEAD) && align8(*l) <= b.len())?;
        return b[len..align8(len)].iter().all(|x| *x == 0).then_some(len);
    }
    if b.len() < SMALL_LEN || b[..4] != SYNC {
        return None;
    }
    let len = u32_at(b, 4) as usize;
    if len < SMALL_LEN || len > max_record_bytes || align8(len) > b.len() {
        return None;
    }
    if b[len..align8(len)].iter().any(|x| *x != 0) {
        return None;
    }
    let ok = match b[8] {
        KIND_ACCESS..=KIND_POINTER => crc(&[&b[..40], &b[44..len]]) == u32_at(b, 40),
        _ => {
            let hl = u16_at(b, 8) as usize;
            hl >= VERSION_HEADER_LEN
                && hl.is_multiple_of(8)
                && hl <= len
                && crc(&[&b[..152], &b[156..hl]]) == u32_at(b, 152)
                && crc(&[&b[hl..len]]) == u32_at(b, 140)
        }
    };
    ok.then_some(len)
}

/// The embedding of a version or pointer record that passed [`frame`], without decoding the body.
pub fn embedding_of(b: &[u8], pointer_embed: EmbedSpec) -> Result<Option<Embedding>> {
    if b.len() >= 4 && &b[..4] == crate::crypto::RCE1 {
        return Err(FormatError::Encrypted); // its fields are sealed: open it first
    }
    match b[8] {
        KIND_POINTER if b.len() == SMALL_LEN => Ok(None), // a bare pointer: its home holds the embedding
        KIND_POINTER => Embedding::decode(&b[SMALL_LEN..], pointer_embed).map(Some),
        KIND_ACCESS..=KIND_TOMBSTONE => Ok(None),
        _ => {
            let (hl, spec) = (u16_at(b, 8) as usize, EmbedSpec { dims: u16_at(b, 132), encoding: b[134] });
            let el = Embedding::byte_len(spec).ok_or(super::FormatError::Invalid("embedding encoding"))?;
            b.get(hl..hl + el).ok_or(super::FormatError::Truncated).and_then(|e| Embedding::decode(e, spec)).map(Some)
        }
    }
}

/// Decodes a record that passed [`frame`]; `b` is exactly `record_len` bytes.
pub fn parse(b: &[u8], pointer_embed: EmbedSpec) -> Result<Record> {
    if b.len() >= 4 && &b[..4] == crate::crypto::RCE1 {
        return Err(FormatError::Encrypted);
    }
    match b[8] {
        KIND_ACCESS..=KIND_POINTER => SmallRecord::parse(b, pointer_embed).map(Record::Small),
        _ => VersionRecord::parse(b).map(Record::Version),
    }
}

/// `parse`, for a store that may be encrypted: an `RCE1` record is opened with `keys` first.
pub fn parse_with(b: &[u8], pointer_embed: EmbedSpec, keys: Option<&crate::crypto::Keys>) -> Result<Record> {
    if b.len() >= 4 && &b[..4] == crate::crypto::RCE1 {
        let mut plain = keys.ok_or(FormatError::Encrypted)?.open_record(b).map_err(|_| FormatError::Forged)?;
        plain.resize(align8(plain.len()), 0); // sealed unpadded; `frame` checks the zero padding
        let n = frame(&plain, usize::MAX).ok_or(FormatError::BadChecksum)?;
        return parse(&plain[..n], pointer_embed);
    }
    if keys.is_some() {
        // an encrypted store's records are all sealed: a plain one was put there without the key
        return Err(FormatError::Invalid("a plain record in an encrypted store"));
    }
    parse(b, pointer_embed)
}

/// The bytes to store for an encoded record: itself, or with `keys` its plain record, unpadded,
/// sealed as `RCE1`.
pub fn seal_with(b: Vec<u8>, keys: Option<&crate::crypto::Keys>) -> Vec<u8> {
    match keys {
        Some(k) => k.seal_record(&b[..u32_at(&b, 4) as usize]),
        None => b,
    }
}

/// The plain bytes of a stored record (unpadded): itself, or opened with `keys` if it is `RCE1`.
pub fn plain_with<'a>(b: &'a [u8], keys: Option<&crate::crypto::Keys>) -> Result<std::borrow::Cow<'a, [u8]>> {
    if b.len() >= 4 && &b[..4] == crate::crypto::RCE1 {
        return Ok(std::borrow::Cow::Owned(keys.ok_or(FormatError::Encrypted)?.open_record(b).map_err(|_| FormatError::Forged)?));
    }
    Ok(std::borrow::Cow::Borrowed(b))
}
