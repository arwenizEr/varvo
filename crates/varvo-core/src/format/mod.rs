//! Byte layouts of the format. Pure functions, no I/O.

mod body;
mod caches;
mod journal;
mod record;
mod rotation;
mod segment;
mod table;

pub use body::*;
pub use caches::*;
pub use journal::*;
pub use record::*;
pub use rotation::Rotation;
pub use segment::*;
pub use table::IdTable;

use std::fmt;

pub const MAGIC: [u8; 8] = [0x89, b'V', b'R', b'V', 0x0D, 0x0A, 0x1A, 0x0A];
/// The magic of a store written under the format's first name, Silt.
pub const SILT_MAGIC: [u8; 8] = [0x89, b'S', b'L', b'T', 0x0D, 0x0A, 0x1A, 0x0A];
pub const FORMAT_MAJOR: u16 = 0;
pub const FORMAT_MINOR: u16 = 1;
/// The highest minor version this build reads and writes: 2 adds encryption at rest, 3
/// compressed text (body tag 0x0007), which an owner open moves every store to.
pub const FORMAT_MINOR_MAX: u16 = 3;
/// Common header flag: the file is encrypted.
pub const FLAG_ENCRYPTED: u8 = 0x80;
pub const COMMON_HEADER_LEN: usize = 40;

/// `file_type` byte of the common header.
pub mod file_type {
    pub const SEGMENT: u8 = 1;
    pub const INDEX: u8 = 2;
    pub const CENTROIDS: u8 = 3;
    pub const FOCUS: u8 = 4;
    pub const JOURNAL: u8 = 5;
    pub const ARCHIVE: u8 = 6;
    pub const CLOCK: u8 = 7;
    pub const LOCATOR: u8 = 8;
    pub const INBOX: u8 = 9;
    pub const VECTORS: u8 = 10;
    pub const TERMS: u8 = 11;
    pub const WORDS: u8 = 12;
    pub const CACHE: u8 = 13;
    pub const PLACES: u8 = 14;
    pub const PURGE: u8 = 15;
    pub const TOKENS: u8 = 16;
    /// Terms with packed lists: varint gaps and occurrences (11 has fixed u32 pairs).
    pub const TERMS_PACKED: u8 = 17;
    /// Words with packed lists: varint gaps between cluster numbers (12 has u32s).
    pub const WORDS_PACKED: u8 = 18;
    pub const CHECKED: u8 = 19;
    /// Terms with compact slots: a 32-bit hash and the list's offset, each list led by its length.
    pub const TERMS_COMPACT: u8 = 20;
    /// Words with compact slots, as `TERMS_COMPACT`.
    pub const WORDS_COMPACT: u8 = 21;
    /// One memory's KV cache: the caller's bytes, keyed by version and the caller's key.
    pub const KV: u8 = 22;
}

/// A UUIDv7 in RFC 9562 byte order, so byte order is time order.
pub type Id = [u8; 16];

pub fn new_id() -> Id {
    *uuid::Uuid::now_v7().as_bytes()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    Truncated,
    BadMagic,
    BadChecksum,
    UnknownMajor(u16),
    UnknownCriticalTag(u16),
    Invalid(&'static str),
    /// An encrypted record or block, read without the store's key.
    Encrypted,
    /// An encrypted record or block whose tag fails: damaged, or not this store's.
    Forged,
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FormatError {}

pub type Result<T> = std::result::Result<T, FormatError>;

/// CRC32C over several byte ranges, as if they were one.
pub fn crc(parts: &[&[u8]]) -> u32 {
    parts.iter().fold(0, |c, p| crc32c::crc32c_append(c, p))
}

pub fn align8(n: usize) -> usize {
    (n + 7) & !7
}

pub(crate) fn invalid<T>(why: &'static str) -> Result<T> {
    Err(FormatError::Invalid(why))
}

pub(crate) fn put(b: &mut [u8], at: usize, v: &[u8]) {
    b[at..at + v.len()].copy_from_slice(v);
}

pub(crate) fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
pub(crate) fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub(crate) fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
pub(crate) fn i64_at(b: &[u8], o: usize) -> i64 {
    i64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
pub(crate) fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub(crate) fn id_at(b: &[u8], o: usize) -> Id {
    b[o..o + 16].try_into().unwrap()
}

/// The 40-byte header at offset 0 of every binary file. `format_major` is always 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommonHeader {
    pub format_minor: u16,
    pub file_type: u8,
    pub flags: u8,
    pub store_id: Id,
}

impl CommonHeader {
    pub fn new(file_type: u8, store_id: Id) -> Self {
        CommonHeader { format_minor: FORMAT_MINOR, file_type, flags: 0, store_id }
    }

    pub fn encode(&self) -> [u8; COMMON_HEADER_LEN] {
        let mut b = [0u8; COMMON_HEADER_LEN];
        put(&mut b, 0, &MAGIC);
        put(&mut b, 8, &FORMAT_MAJOR.to_le_bytes());
        put(&mut b, 10, &self.format_minor.to_le_bytes());
        b[12] = self.file_type;
        b[13] = self.flags;
        put(&mut b, 16, &self.store_id);
        let c = crc(&[&b[..32]]);
        put(&mut b, 32, &c.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        if b.len() < COMMON_HEADER_LEN {
            return Err(FormatError::Truncated);
        }
        if b[..8] != MAGIC {
            return Err(FormatError::BadMagic);
        }
        if crc(&[&b[..32]]) != u32_at(b, 32) {
            return Err(FormatError::BadChecksum);
        }
        let major = u16_at(b, 8);
        if major != FORMAT_MAJOR {
            return Err(FormatError::UnknownMajor(major));
        }
        if b[14..16] != [0; 2] || b[36..40] != [0; 4] {
            return invalid("reserved bytes not zero");
        }
        if !(file_type::SEGMENT..=file_type::KV).contains(&b[12]) {
            return invalid("file_type");
        }
        // Only the encrypted bit is defined; any other is unknown.
        if b[13] & !FLAG_ENCRYPTED != 0 {
            return invalid("flags");
        }
        Ok(CommonHeader { format_minor: u16_at(b, 10), file_type: b[12], flags: b[13], store_id: id_at(b, 16) })
    }
}
