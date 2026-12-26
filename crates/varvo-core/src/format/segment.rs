//! Segment file: header, records, optional seal footer, and the torn-write rule (SPEC "Segment").

use super::{align8, crc, file_type, frame, i64_at, invalid, put, u32_at, u64_at, CommonHeader, EmbedSpec, FormatError, Record, Result};

pub const SEGMENT_HEADER_LEN: usize = 64;
pub const SEAL_LEN: usize = 32;
const SEAL_MAGIC: [u8; 4] = *b"SEAL";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentHeader {
    pub common: CommonHeader,
    pub cluster_no: u32,
    pub segment_no: u32,
    pub created_at: i64,
}

impl SegmentHeader {
    pub fn encode(&self) -> [u8; SEGMENT_HEADER_LEN] {
        let mut b = [0u8; SEGMENT_HEADER_LEN];
        put(&mut b, 0, &self.common.encode());
        put(&mut b, 40, &self.cluster_no.to_le_bytes());
        put(&mut b, 44, &self.segment_no.to_le_bytes());
        put(&mut b, 48, &self.created_at.to_le_bytes());
        let c = crc(&[&b[..56]]);
        put(&mut b, 56, &c.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self> {
        if b.len() < SEGMENT_HEADER_LEN {
            return Err(FormatError::Truncated);
        }
        let common = CommonHeader::decode(b)?;
        if common.file_type != file_type::SEGMENT {
            return invalid("not a segment");
        }
        if crc(&[&b[..56]]) != u32_at(b, 56) {
            return Err(FormatError::BadChecksum);
        }
        if b[60..64] != [0; 4] {
            return invalid("reserved bytes not zero");
        }
        Ok(SegmentHeader { common, cluster_no: u32_at(b, 40), segment_no: u32_at(b, 44), created_at: i64_at(b, 48) })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealFooter {
    pub record_count: u32,
    /// Bytes from offset 64 to the footer.
    pub records_bytes: u64,
    pub sealed_at: i64,
}

impl SealFooter {
    pub fn encode(&self) -> [u8; SEAL_LEN] {
        let mut b = [0u8; SEAL_LEN];
        put(&mut b, 0, &SEAL_MAGIC);
        put(&mut b, 4, &self.record_count.to_le_bytes());
        put(&mut b, 8, &self.records_bytes.to_le_bytes());
        put(&mut b, 16, &self.sealed_at.to_le_bytes());
        let c = crc(&[&b[..24]]);
        put(&mut b, 24, &c.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8]) -> Option<Self> {
        let ok = b.len() == SEAL_LEN && b[..4] == SEAL_MAGIC && crc(&[&b[..24]]) == u32_at(b, 24) && b[28..] == [0; 4];
        ok.then(|| SealFooter { record_count: u32_at(b, 4), records_bytes: u64_at(b, 8), sealed_at: i64_at(b, 16) })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scan {
    pub header: SegmentHeader,
    /// Each record with its offset in the file.
    pub records: Vec<(u64, Record)>,
    /// End of the last good record. An open segment must be truncated here before appending.
    pub end: u64,
    pub seal: Option<SealFooter>,
    /// Damaged stretches as (offset, length): a bad record with a valid one after it, which
    /// reading skipped. A torn tail, with nothing valid after it, is not listed.
    pub damaged: Vec<(u64, u64)>,
}

/// Reads a whole segment file, by the torn-write rule: it stops at the first bad record if nothing
/// valid follows (a torn write), and skips to the next valid record if one does (damage, listed in
/// `damaged`). A record whose checksums pass but whose content is invalid is an error.
pub fn scan_segment(b: &[u8], pointer_embed: EmbedSpec, max_record_bytes: usize) -> Result<Scan> {
    scan_segment_with(b, pointer_embed, max_record_bytes, None)
}

/// `scan_segment` for a store that may be encrypted: `RCE1` records are opened with `keys`.
pub fn scan_segment_with(b: &[u8], pointer_embed: EmbedSpec, max_record_bytes: usize, keys: Option<&crate::crypto::Keys>) -> Result<Scan> {
    scan_segment_from(b, SEGMENT_HEADER_LEN, pointer_embed, max_record_bytes, keys)
}

/// `scan_segment_with` from the record boundary at `start` on: the bytes before it, but for the
/// header, are not looked at (an index already covers them; SPEC "Index").
pub fn scan_segment_from(b: &[u8], start: usize, pointer_embed: EmbedSpec, max_record_bytes: usize, keys: Option<&crate::crypto::Keys>) -> Result<Scan> {
    let header = SegmentHeader::decode(b)?;
    let seal = (b.len() >= SEGMENT_HEADER_LEN + SEAL_LEN)
        .then(|| SealFooter::decode(&b[b.len() - SEAL_LEN..]))
        .flatten()
        .filter(|f| f.records_bytes == (b.len() - SEGMENT_HEADER_LEN - SEAL_LEN) as u64);
    let limit = if seal.is_some() { b.len() - SEAL_LEN } else { b.len() };
    let (mut o, mut records, mut damaged) = (start.clamp(SEGMENT_HEADER_LEN, limit), Vec::new(), Vec::new());
    // in an encrypted store only sealed records count: a plain one is damage, never read
    let frame = |b: &[u8], max: usize| frame(b, max).filter(|_| keys.is_none() || b.starts_with(crate::crypto::RCE1));
    loop {
        while let Some(len) = frame(&b[o..limit], max_record_bytes) {
            records.push((o as u64, super::parse_with(&b[o..o + len], pointer_embed, keys)?));
            o += align8(len);
        }
        // a valid record further on means this one is damage, not a torn write (SPEC "Segment")
        match (o + 8..limit).step_by(8).find(|&p| frame(&b[p..limit], max_record_bytes).is_some()) {
            Some(next) => {
                damaged.push((o as u64, (next - o) as u64));
                o = next;
            }
            None => break,
        }
    }
    if let Some(f) = &seal {
        if o != limit {
            damaged.push((o as u64, (limit - o) as u64)); // a sealed segment has no torn tail
            o = limit;
        }
        if start <= SEGMENT_HEADER_LEN && damaged.is_empty() && f.record_count as usize != records.len() {
            return invalid("sealed segment damaged");
        }
    }
    Ok(Scan { header, records, end: o as u64, seal, damaged })
}
