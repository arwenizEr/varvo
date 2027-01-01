//! Cache files rebuilt from segments: the cluster index (file_type 2), centroids (file_type 3),
//! vectors (file_type 10) and terms (file_type 11).

use super::{align8, crc, file_type, i64_at, id_at, invalid, put, u16_at, u32_at, u64_at, CommonHeader, EmbedSpec, Embedding, FormatError, Id, Result};
use std::collections::{BTreeMap, BTreeSet};

pub const INDEX_ENTRY_LEN: usize = 80;
pub const INDEX_HEADER_LEN: usize = 64;

/// One 80-byte entry of an index file, after its reserved-bit checks.
pub fn decode_index_entry(x: &[u8]) -> Result<(Id, IndexEntry)> {
    let x = x.get(..INDEX_ENTRY_LEN).ok_or(FormatError::Truncated)?;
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
    Ok((id_at(x, 0), e))
}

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
    pub entries: super::IdTable<IndexEntry>,
    /// Each term's memory ids, sorted, for the versions indexed since the terms file was read (all
    /// of them when there is none). Not written to the index: the terms file holds the rest.
    pub terms: BTreeMap<String, Vec<Id>>,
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
        if u32_at(b, 52) != 0 {
            return invalid("index reserved field");
        }
        let mut o = INDEX_HEADER_LEN;
        let mut idx = IndexFile {
            cluster_no: u32_at(b, 40),
            covered_through: (u32_at(b, 48), u64_at(b, 56)),
            // bounded by what the bytes can hold, so a forged count can't reserve more
            entries: super::IdTable::with_capacity((u32_at(b, 44) as usize).min(b.len() / INDEX_ENTRY_LEN)),
            ..Default::default()
        };
        for _ in 0..u32_at(b, 44) {
            let (id, e) = decode_index_entry(take(b, &mut o, INDEX_ENTRY_LEN)?)?;
            if idx.entries.last_key_value().is_some_and(|(k, _)| *k >= id) {
                return invalid("index entries not sorted");
            }
            idx.entries.insert(id, e);
        }
        if o != b.len() {
            return invalid("trailing bytes");
        }
        Ok(idx)
    }
}

pub const TERMS_HEADER_LEN: usize = 72;
pub const TERMS_BLOCK_LEN: usize = 4096;
pub const TERMS_SLOTS: usize = 255;

/// How a terms or words file lays out its slots and lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lists {
    /// file_type 11 and 12: u32 items, 16-byte slots at most half full.
    Fixed,
    /// 17 and 18: varint items, 16-byte slots at most three quarters full.
    Packed,
    /// 20 and 21: as `Packed`, with 8-byte slots (a 32-bit hash and the list's offset) and each
    /// list led by its varint length, which the slot no longer holds.
    Compact,
}

impl Lists {
    pub fn slots_per_block(self) -> usize {
        if self == Lists::Compact { 511 } else { TERMS_SLOTS }
    }

    fn blocks(self, lists: usize) -> usize {
        if self == Lists::Fixed { (2 * lists).div_ceil(TERMS_SLOTS) } else { (4 * lists).div_ceil(3 * self.slots_per_block()) }.max(1)
    }

    fn too_full(self, count: u64, slots: u64) -> bool {
        if self == Lists::Fixed { count * 2 > slots } else { count * 4 > slots * 3 }
    }

    /// The part of a word's FNV-1a hash its slot holds; probing starts from the whole hash.
    pub fn slot_hash(self, h: u64) -> u64 {
        if self == Lists::Compact { h as u32 as u64 } else { h }
    }
}

/// Appends a list: its word, item count and items, then a CRC32C of all of it; a compact list
/// starts with the varint length of the rest.
fn put_list(lists: &mut Vec<u8>, word: &str, count: usize, items: &[u8], l: Lists) -> (usize, usize) {
    let start = lists.len();
    if l == Lists::Compact {
        let mut body = Vec::with_capacity(10 + word.len() + items.len());
        put_varint(&mut body, word.len() as u32);
        body.extend_from_slice(word.as_bytes());
        put_varint(&mut body, count as u32);
        body.extend_from_slice(items);
        put_varint(lists, (body.len() + 4) as u32);
        lists.extend_from_slice(&body);
    } else {
        lists.extend_from_slice(&(word.len() as u32).to_le_bytes());
        lists.extend_from_slice(word.as_bytes());
        lists.extend_from_slice(&(count as u32).to_le_bytes());
        lists.extend_from_slice(items);
    }
    let c = crc(&[&lists[start..]]);
    lists.extend_from_slice(&c.to_le_bytes());
    (start, lists.len() - start)
}

/// Puts a list in the first free slot from its hash.
fn put_slot(slots: &mut [(u64, u32, u32)], word: &str, at: usize, len: usize, l: Lists) {
    let h = term_hash(word.as_bytes());
    let mut i = (h % slots.len() as u64) as usize;
    while slots[i].1 != 0 {
        i = (i + 1) % slots.len();
    }
    slots[i] = (l.slot_hash(h), at as u32, if l == Lists::Compact { 0 } else { len as u32 });
}

/// The slot blocks, each with its CRC32C and zero padding to 4096 bytes.
fn put_slot_blocks(b: &mut Vec<u8>, slots: &[(u64, u32, u32)], l: Lists) {
    for block in slots.chunks(l.slots_per_block()) {
        let at = b.len();
        for (h, o, n) in block {
            if l == Lists::Compact {
                b.extend_from_slice(&(*h as u32).to_le_bytes());
                b.extend_from_slice(&o.to_le_bytes());
            } else {
                b.extend_from_slice(&h.to_le_bytes());
                b.extend_from_slice(&o.to_le_bytes());
                b.extend_from_slice(&n.to_le_bytes());
            }
        }
        let c = crc(&[&b[at..]]);
        b.extend_from_slice(&c.to_le_bytes());
        b.resize(at + TERMS_BLOCK_LEN, 0);
    }
}

/// A list's whole length and word, from the bytes at its start (`b` may run past its end), for a
/// compact list; a wide list's length is in its slot.
pub fn list_start(b: &[u8], l: Lists) -> Result<(Option<usize>, &[u8])> {
    let mut o = 0;
    if l == Lists::Compact {
        let rest = varint(b, &mut o)? as usize;
        let total = o + rest;
        let n = varint(b, &mut o)? as usize;
        return Ok((Some(total), b.get(o..o + n).ok_or(FormatError::Truncated)?));
    }
    let n = u32_at(b.get(..4).ok_or(FormatError::Truncated)?, 0) as usize;
    Ok((None, b.get(4..4 + n).ok_or(FormatError::Truncated)?))
}

/// A list's word and item count, after its length and CRC checks; `o` ends at its first item.
fn list_head<'a>(b: &'a [u8], o: &mut usize, l: Lists) -> Result<(&'a str, usize)> {
    if l == Lists::Compact {
        let rest = varint(b, o)? as usize;
        if *o + rest != b.len() + 4 {
            return invalid("list length");
        }
        let n = varint(b, o)? as usize;
        let word = std::str::from_utf8(take(b, o, n)?).or_else(|_| invalid("utf-8"))?;
        return Ok((word, varint(b, o)? as usize));
    }
    let n = u32_at(take(b, o, 4)?, 0) as usize;
    let word = std::str::from_utf8(take(b, o, n)?).or_else(|_| invalid("utf-8"))?;
    Ok((word, u32_at(take(b, o, 4)?, 0) as usize))
}

/// A cluster's terms file, built to be read one term at a time.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TermsFile {
    pub cluster_no: u32,
    pub covered: (u32, u64),
    /// The version each entry's terms came from, sorted by memory id.
    pub entries: Vec<TermsEntry>,
    /// Each term's (entry number, occurrences), by ascending entry number.
    pub terms: BTreeMap<String, Vec<(u32, u32)>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermsEntry {
    pub memory_id: Id,
    pub segment_no: u32,
    pub offset: u64,
    /// The version's terms with repeats: BM25's document length.
    pub tokens: u32,
}

/// FNV-1a, 64-bit: the term's slot hash.
pub fn term_hash(t: &[u8]) -> u64 {
    t.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TermsHeader {
    pub cluster_no: u32,
    pub entry_count: u32,
    pub covered: (u32, u64),
    pub block_count: u32,
    pub term_count: u32,
    pub lists: Lists,
}

impl TermsHeader {
    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let b = b.get(..TERMS_HEADER_LEN).ok_or(FormatError::Truncated)?;
        let h = CommonHeader::decode(b)?;
        let lists = match h.file_type {
            file_type::TERMS => Lists::Fixed,
            file_type::TERMS_PACKED => Lists::Packed,
            file_type::TERMS_COMPACT => Lists::Compact,
            _ => return invalid("not this store's terms file"),
        };
        if h.store_id != store_id {
            return invalid("not this store's terms file");
        }
        if crc(&[&b[..68]]) != u32_at(b, 68) {
            return Err(FormatError::BadChecksum);
        }
        let t = TermsHeader { cluster_no: u32_at(b, 40), entry_count: u32_at(b, 44), covered: (u32_at(b, 48), u64_at(b, 56)), block_count: u32_at(b, 52), term_count: u32_at(b, 64), lists };
        if t.block_count == 0 || lists.too_full(t.term_count as u64, t.slots()) {
            return invalid("terms block_count");
        }
        Ok(t)
    }

    /// Where the entries start, and their bytes with entries_crc.
    pub fn entries_at(&self) -> (u64, usize) {
        (TERMS_HEADER_LEN as u64, 32 * self.entry_count as usize + 8)
    }

    pub fn block_at(&self, block: u64) -> u64 {
        let (at, len) = self.entries_at();
        at + len as u64 + block * TERMS_BLOCK_LEN as u64
    }

    pub fn slots(&self) -> u64 {
        self.block_count as u64 * self.lists.slots_per_block() as u64
    }
}

/// The entries and their entries_crc.
pub fn decode_terms_entries(b: &[u8], h: &TermsHeader) -> Result<Vec<TermsEntry>> {
    let n = h.entry_count as usize;
    if b.len() != 32 * n + 8 {
        return Err(FormatError::Truncated);
    }
    if crc(&[&b[..32 * n]]) != u32_at(b, 32 * n) {
        return Err(FormatError::BadChecksum);
    }
    if u32_at(b, 32 * n + 4) != 0 {
        return invalid("terms entries reserved");
    }
    let mut out: Vec<TermsEntry> = Vec::with_capacity(n);
    for x in b[..32 * n].as_chunks::<32>().0 {
        let id = id_at(x, 0);
        if out.last().is_some_and(|l| l.memory_id >= id) {
            return invalid("terms entries not sorted");
        }
        out.push(TermsEntry { memory_id: id, segment_no: u32_at(x, 16), tokens: u32_at(x, 20), offset: u64_at(x, 24) });
    }
    Ok(out)
}

/// A slot block's slots: (hash, list offset, list length), all zero when empty; a compact slot
/// has a 32-bit hash and no length (0).
pub fn decode_terms_block(b: &[u8], l: Lists) -> Result<Vec<(u64, u32, u32)>> {
    check_terms_block(b, l)?;
    Ok((0..l.slots_per_block()).map(|j| block_slot(b, j, l)).collect())
}

/// A slot block's length, CRC and zero padding.
pub fn check_terms_block(b: &[u8], l: Lists) -> Result<()> {
    if b.len() != TERMS_BLOCK_LEN {
        return Err(FormatError::Truncated);
    }
    let n = l.slots_per_block() * if l == Lists::Compact { 8 } else { 16 };
    if crc(&[&b[..n]]) != u32_at(b, n) {
        return Err(FormatError::BadChecksum);
    }
    if b[n + 4..].iter().any(|x| *x != 0) {
        return invalid("terms block reserved");
    }
    Ok(())
}

/// Slot `j` of a checked block, as `decode_terms_block` gives it.
pub fn block_slot(b: &[u8], j: usize, l: Lists) -> (u64, u32, u32) {
    if l == Lists::Compact { (u32_at(b, 8 * j) as u64, u32_at(b, 8 * j + 4), 0) } else { (u64_at(b, 16 * j), u32_at(b, 16 * j + 8), u32_at(b, 16 * j + 12)) }
}

/// `varint`, for the locator's streaming check.
pub(crate) fn varint_at(b: &[u8], o: &mut usize) -> Result<u32> {
    varint(b, o)
}

/// A LEB128 varint of at most 5 bytes, below 2^32, with no needless zero byte at its end.
fn varint(b: &[u8], o: &mut usize) -> Result<u32> {
    let mut x = 0u64;
    for i in 0..5 {
        let c = *b.get(*o).ok_or(FormatError::Truncated)?;
        *o += 1;
        x |= ((c & 0x7f) as u64) << (7 * i);
        if c & 0x80 == 0 {
            return if c == 0 && i > 0 { invalid("varint not minimal") } else { u32::try_from(x).or_else(|_| invalid("varint")) };
        }
    }
    invalid("varint")
}

fn put_varint(v: &mut Vec<u8>, mut x: u32) {
    while x >= 0x80 {
        v.push(x as u8 | 0x80);
        x >>= 7;
    }
    v.push(x as u8);
}

/// A term list's term and (entry number, occurrences), after its checks; `entries` bounds the
/// numbers. Packed and compact lists hold varint gaps and occurrences, fixed ones u32 pairs.
pub fn decode_terms_list(b: &[u8], entries: u32, l: Lists) -> Result<(&str, Vec<(u32, u32)>)> {
    let b = checked(b)?;
    let mut o = 0;
    let (term, count) = list_head(b, &mut o, l)?;
    let nos: Vec<(u32, u32)> = if l != Lists::Fixed {
        let (mut nos, mut next) = (Vec::with_capacity(count.min(b.len() / 2)), 0u64);
        for _ in 0..count {
            let at = next + varint(b, &mut o)? as u64;
            nos.push((u32::try_from(at).or_else(|_| invalid("terms list entries"))?, varint(b, &mut o)?));
            next = at + 1;
        }
        if o != b.len() {
            return invalid("terms list length");
        }
        nos
    } else {
        if b.len() != o + 8 * count {
            return invalid("terms list length");
        }
        b[o..].as_chunks::<8>().0.iter().map(|x| (u32_at(x, 0), u32_at(x, 4))).collect()
    };
    if nos.windows(2).any(|w| w[0].0 >= w[1].0) || nos.last().is_some_and(|l| l.0 >= entries) || nos.iter().any(|n| n.1 == 0) {
        return invalid("terms list entries");
    }
    Ok((term, nos))
}

impl TermsFile {
    /// file_type 20, compact slots: what writers write.
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        self.encode_as(store_id, Lists::Compact)
    }

    /// An older layout, which readers still read (for tests and the conformance kit).
    #[doc(hidden)]
    pub fn encode_as(&self, store_id: Id, l: Lists) -> Vec<u8> {
        let blocks = l.blocks(self.terms.len());
        let lists_at = TERMS_HEADER_LEN + 32 * self.entries.len() + 8 + blocks * TERMS_BLOCK_LEN;
        let (mut slots, mut lists, mut items) = (vec![(0u64, 0u32, 0u32); blocks * l.slots_per_block()], Vec::new(), Vec::new());
        for (t, nos) in &self.terms {
            items.clear();
            let mut next = 0;
            nos.iter().for_each(|&(n, k)| {
                if l != Lists::Fixed {
                    put_varint(&mut items, n - next);
                    put_varint(&mut items, k);
                    next = n.wrapping_add(1); // sorted and unique: u32::MAX comes last
                } else {
                    items.extend_from_slice(&n.to_le_bytes());
                    items.extend_from_slice(&k.to_le_bytes());
                }
            });
            let (start, len) = put_list(&mut lists, t, nos.len(), &items, l);
            put_slot(&mut slots, t, lists_at + start, len, l);
        }
        let mut b = vec![0u8; TERMS_HEADER_LEN];
        let ft = match l {
            Lists::Fixed => file_type::TERMS,
            Lists::Packed => file_type::TERMS_PACKED,
            Lists::Compact => file_type::TERMS_COMPACT,
        };
        put(&mut b, 0, &CommonHeader::new(ft, store_id).encode());
        put(&mut b, 40, &self.cluster_no.to_le_bytes());
        put(&mut b, 44, &(self.entries.len() as u32).to_le_bytes());
        put(&mut b, 48, &self.covered.0.to_le_bytes());
        put(&mut b, 52, &(blocks as u32).to_le_bytes());
        put(&mut b, 56, &self.covered.1.to_le_bytes());
        put(&mut b, 64, &(self.terms.len() as u32).to_le_bytes());
        let c = crc(&[&b[..68]]);
        put(&mut b, 68, &c.to_le_bytes());
        let at = b.len();
        for e in &self.entries {
            let mut x = [0u8; 32];
            put(&mut x, 0, &e.memory_id);
            put(&mut x, 16, &e.segment_no.to_le_bytes());
            put(&mut x, 20, &e.tokens.to_le_bytes());
            put(&mut x, 24, &e.offset.to_le_bytes());
            b.extend_from_slice(&x);
        }
        let c = crc(&[&b[at..]]);
        b.extend_from_slice(&c.to_le_bytes());
        b.extend_from_slice(&[0; 4]);
        put_slot_blocks(&mut b, &slots, l);
        b.extend_from_slice(&lists);
        b
    }

    /// The whole file, every check included: each list must sit in the slot a reader finds it in.
    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let h = TermsHeader::decode(b, store_id)?;
        let (at, len) = h.entries_at();
        let entries = decode_terms_entries(b.get(at as usize..at as usize + len).ok_or(FormatError::Truncated)?, &h)?;
        let mut slots = Vec::new();
        for i in 0..h.block_count as u64 {
            let o = h.block_at(i) as usize;
            slots.extend(decode_terms_block(b.get(o..o + TERMS_BLOCK_LEN).ok_or(FormatError::Truncated)?, h.lists)?);
        }
        let mut f = TermsFile { cluster_no: h.cluster_no, covered: h.covered, entries, terms: BTreeMap::new() };
        let mut o = h.block_at(h.block_count as u64) as usize;
        let mut used = BTreeSet::new();
        while o < b.len() {
            let (total, term) = list_start(&b[o..], h.lists)?;
            // the slot a reader reaches first with this term's hash and this list's offset (and, in
            // a wide slot, its length)
            let hash = term_hash(term);
            let (mut i, mut probed) = ((hash % slots.len() as u64) as usize, 0);
            while (slots[i].0, slots[i].1) != (h.lists.slot_hash(hash), o as u32) {
                probed += 1;
                if slots[i].1 == 0 || probed == slots.len() {
                    return invalid("term list not in its slot");
                }
                i = (i + 1) % slots.len();
            }
            let len = total.unwrap_or(slots[i].2 as usize);
            let (term, nos) = decode_terms_list(b.get(o..o + len).ok_or(FormatError::Truncated)?, h.entry_count, h.lists)?;
            if f.terms.last_key_value().is_some_and(|(k, _)| k.as_str() >= term) {
                return invalid("terms not sorted");
            }
            used.insert(i);
            f.terms.insert(term.to_owned(), nos);
            o += len;
        }
        let full = slots.iter().filter(|s| s.1 != 0).count();
        if full != used.len() || full != h.term_count as usize || slots.iter().any(|s| s.1 == 0 && *s != (0, 0, 0)) {
            return invalid("terms slots");
        }
        Ok(f)
    }
}

pub const CACHE_HEADER_LEN: usize = 104;

/// `cache.vv` (file_type 13): where the cluster's index, vectors and
/// terms sections are, as (offset, length) from the start of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheHeader {
    pub cluster_no: u32,
    pub index: (u64, u64),
    pub vectors: (u64, u64),
    pub terms: (u64, u64),
}

impl CacheHeader {
    /// The three encoded sections joined into one file.
    pub fn join(cluster_no: u32, index: &[u8], vectors: &[u8], terms: &[u8], store_id: Id) -> Vec<u8> {
        let mut b = vec![0u8; CACHE_HEADER_LEN];
        put(&mut b, 0, &CommonHeader::new(file_type::CACHE, store_id).encode());
        put(&mut b, 40, &cluster_no.to_le_bytes());
        let mut at = CACHE_HEADER_LEN as u64;
        for (i, s) in [index, vectors, terms].iter().enumerate() {
            put(&mut b, 48 + 16 * i, &at.to_le_bytes());
            put(&mut b, 56 + 16 * i, &(s.len() as u64).to_le_bytes());
            at += s.len() as u64;
        }
        let c = crc(&[&b[..96]]);
        put(&mut b, 96, &c.to_le_bytes());
        [index, vectors, terms].iter().for_each(|s| b.extend_from_slice(s));
        b
    }

    /// The header alone (its first 104 bytes); each section checks itself when read.
    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let b = b.get(..CACHE_HEADER_LEN).ok_or(FormatError::Truncated)?;
        let h = CommonHeader::decode(b)?;
        if h.file_type != file_type::CACHE || h.store_id != store_id {
            return invalid("not this store's cluster cache");
        }
        if crc(&[&b[..96]]) != u32_at(b, 96) {
            return Err(FormatError::BadChecksum);
        }
        if u32_at(b, 44) != 0 || u32_at(b, 100) != 0 {
            return invalid("cluster cache reserved field");
        }
        let s = |i: usize| (u64_at(b, 48 + 16 * i), u64_at(b, 56 + 16 * i));
        let h = CacheHeader { cluster_no: u32_at(b, 40), index: s(0), vectors: s(1), terms: s(2) };
        // back to back after the header, in order
        if h.index.0 != CACHE_HEADER_LEN as u64 || h.vectors.0 != h.index.0 + h.index.1 || h.terms.0 != h.vectors.0 + h.vectors.1 {
            return invalid("cluster cache sections");
        }
        Ok(h)
    }

    /// The file's length the sections imply.
    pub fn len(&self) -> u64 {
        self.terms.0 + self.terms.1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == CACHE_HEADER_LEN as u64
    }
}

pub const PLACES_HEADER_LEN: usize = 56;
/// A row and an archived version in `places.vv` are both this long, checksum included.
pub const PLACES_ROW_LEN: usize = 36;

/// `places.vv` (file_type 14): each memory's home, pointer and archived versions,
/// in sorted fixed-size rows a reader finds by binary search.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlacesFile {
    pub memories: super::IdTable<LocatorMemory>,
}

fn crc_row(mut b: Vec<u8>) -> Vec<u8> {
    let c = crc(&[&b]);
    b.extend_from_slice(&c.to_le_bytes());
    b
}

fn checked_row(b: &[u8]) -> Result<&[u8]> {
    let b = b.get(..PLACES_ROW_LEN).ok_or(FormatError::Truncated)?;
    if crc(&[&b[..32]]) != u32_at(b, 32) {
        return Err(FormatError::BadChecksum);
    }
    Ok(&b[..32])
}

impl PlacesFile {
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        let archived: usize = self.memories.values().map(|m| m.archived.len()).sum();
        let mut b = vec![0u8; PLACES_HEADER_LEN];
        put(&mut b, 0, &CommonHeader::new(file_type::PLACES, store_id).encode());
        put(&mut b, 40, &(self.memories.len() as u32).to_le_bytes());
        put(&mut b, 44, &(archived as u32).to_le_bytes());
        let c = crc(&[&b[..48]]);
        put(&mut b, 48, &c.to_le_bytes());
        let mut first = 0u32;
        for (id, m) in &self.memories {
            let mut r = id.to_vec();
            [m.home, m.pointer, first, m.archived.len() as u32].iter().for_each(|v| r.extend_from_slice(&v.to_le_bytes()));
            b.extend(crc_row(r));
            first += m.archived.len() as u32;
        }
        for a in self.memories.values().flat_map(|m| &m.archived) {
            let mut r = a.version_id.to_vec();
            r.extend_from_slice(&[a.level, 0, 0, 0]);
            r.extend_from_slice(&a.archive_no.to_le_bytes());
            r.extend_from_slice(&a.offset.to_le_bytes());
            b.extend(crc_row(r));
        }
        b
    }

    /// The whole file, every rule checked.
    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let (rows, archived) = decode_places_header(b, store_id)?;
        let (rows, archived) = (rows as usize, archived as usize);
        if b.len() != PLACES_HEADER_LEN + (rows + archived) * PLACES_ROW_LEN {
            return invalid("places length");
        }
        let at = |i: usize| &b[PLACES_HEADER_LEN + i * PLACES_ROW_LEN..];
        let (mut out, mut next, mut last) = (PlacesFile::default(), 0usize, None::<Id>);
        for i in 0..rows {
            let (id, home, pointer, first, n) = decode_places_row(at(i))?;
            if last.is_some_and(|l| l >= id) || first as usize != next {
                return invalid("places row order");
            }
            let archived = (0..n as usize).map(|k| decode_places_archived(at(rows + next + k))).collect::<Result<Vec<_>>>()?;
            (next, last) = (next + n as usize, Some(id));
            out.memories.insert(id, LocatorMemory { home, pointer, archived });
        }
        if next != archived {
            return invalid("places archived count");
        }
        Ok(out)
    }
}

/// `places.vv`'s header: (row count, archived count).
pub fn decode_places_header(b: &[u8], store_id: Id) -> Result<(u32, u32)> {
    let b = b.get(..PLACES_HEADER_LEN).ok_or(FormatError::Truncated)?;
    let h = CommonHeader::decode(b)?;
    if h.file_type != file_type::PLACES || h.store_id != store_id {
        return invalid("not this store's places file");
    }
    if crc(&[&b[..48]]) != u32_at(b, 48) {
        return Err(FormatError::BadChecksum);
    }
    if u32_at(b, 52) != 0 {
        return invalid("places reserved field");
    }
    Ok((u32_at(b, 40), u32_at(b, 44)))
}

/// One row: (memory id, home, pointer, first archived, archived count).
pub fn decode_places_row(b: &[u8]) -> Result<(Id, u32, u32, u32, u32)> {
    let r = checked_row(b)?;
    Ok((id_at(r, 0), u32_at(r, 16), u32_at(r, 20), u32_at(r, 24), u32_at(r, 28)))
}

/// One archived version.
pub fn decode_places_archived(b: &[u8]) -> Result<ArchivedAt> {
    let r = checked_row(b)?;
    if r[17..20] != [0; 3] || r[16] > 3 {
        return invalid("archived level");
    }
    Ok(ArchivedAt { version_id: id_at(r, 0), level: r[16], archive_no: u32_at(r, 20), offset: u64_at(r, 24) })
}

pub const WORDS_HEADER_LEN: usize = 56;

/// `words.vv` (file_type 12): each word of the store and the clusters holding it,
/// in the terms file's hashed slot blocks, so a reader looks up one word without holding the rest.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct WordsFile {
    /// Each word's cluster numbers, ascending.
    pub words: BTreeMap<String, Vec<u32>>,
}

/// The header's block and word counts, and its lists' layout, after its checks.
pub fn decode_words_header(b: &[u8], store_id: Id) -> Result<(u32, u32, Lists)> {
    let b = b.get(..WORDS_HEADER_LEN).ok_or(FormatError::Truncated)?;
    let h = CommonHeader::decode(b)?;
    let lists = match h.file_type {
        file_type::WORDS => Lists::Fixed,
        file_type::WORDS_PACKED => Lists::Packed,
        file_type::WORDS_COMPACT => Lists::Compact,
        _ => return invalid("not this store's words file"),
    };
    if h.store_id != store_id {
        return invalid("not this store's words file");
    }
    if crc(&[&b[..48]]) != u32_at(b, 48) {
        return Err(FormatError::BadChecksum);
    }
    let (blocks, count) = (u32_at(b, 40), u32_at(b, 44));
    if blocks == 0 || lists.too_full(count as u64, blocks as u64 * lists.slots_per_block() as u64) || u32_at(b, 52) != 0 {
        return invalid("words header");
    }
    Ok((blocks, count, lists))
}

/// A word list: the word and its cluster numbers, after its checks. Packed and compact lists hold
/// varint gaps, fixed ones u32s.
pub fn decode_words_list(b: &[u8], l: Lists) -> Result<(&str, Vec<u32>)> {
    let b = checked(b)?;
    let mut o = 0;
    let (word, count) = list_head(b, &mut o, l)?;
    let cs: Vec<u32> = if l != Lists::Fixed {
        let (mut cs, mut next) = (Vec::with_capacity(count.min(b.len())), 0u64);
        for _ in 0..count {
            let c = next + varint(b, &mut o)? as u64;
            cs.push(u32::try_from(c).or_else(|_| invalid("words list clusters"))?);
            next = c + 1;
        }
        if o != b.len() {
            return invalid("words list length");
        }
        cs
    } else {
        if b.len() != o + 4 * count {
            return invalid("words list length");
        }
        b[o..].as_chunks::<4>().0.iter().map(|x| u32_at(x, 0)).collect()
    };
    if cs.windows(2).any(|w| w[0] >= w[1]) {
        return invalid("words list clusters");
    }
    Ok((word, cs))
}

impl WordsFile {
    /// file_type 21, compact slots: what writers write.
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        self.encode_as(store_id, Lists::Compact)
    }

    /// An older layout, which readers still read (for tests and the conformance kit).
    #[doc(hidden)]
    pub fn encode_as(&self, store_id: Id, l: Lists) -> Vec<u8> {
        let blocks = l.blocks(self.words.len());
        let lists_at = WORDS_HEADER_LEN + blocks * TERMS_BLOCK_LEN;
        let (mut slots, mut lists, mut items) = (vec![(0u64, 0u32, 0u32); blocks * l.slots_per_block()], Vec::new(), Vec::new());
        for (w, cs) in &self.words {
            items.clear();
            let mut next = 0;
            cs.iter().for_each(|&c| {
                if l != Lists::Fixed {
                    put_varint(&mut items, c - next);
                    next = c.wrapping_add(1); // sorted and unique: u32::MAX comes last
                } else {
                    items.extend_from_slice(&c.to_le_bytes());
                }
            });
            let (start, len) = put_list(&mut lists, w, cs.len(), &items, l);
            put_slot(&mut slots, w, lists_at + start, len, l);
        }
        let mut b = vec![0u8; WORDS_HEADER_LEN];
        let ft = match l {
            Lists::Fixed => file_type::WORDS,
            Lists::Packed => file_type::WORDS_PACKED,
            Lists::Compact => file_type::WORDS_COMPACT,
        };
        put(&mut b, 0, &CommonHeader::new(ft, store_id).encode());
        put(&mut b, 40, &(blocks as u32).to_le_bytes());
        put(&mut b, 44, &(self.words.len() as u32).to_le_bytes());
        let c = crc(&[&b[..48]]);
        put(&mut b, 48, &c.to_le_bytes());
        put_slot_blocks(&mut b, &slots, l);
        b.extend_from_slice(&lists);
        b
    }

    /// The whole file, every check included: each list must sit in the slot a reader finds it in.
    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let (blocks, count, lists) = decode_words_header(b, store_id)?;
        let mut slots = Vec::new();
        for i in 0..blocks as usize {
            let o = WORDS_HEADER_LEN + i * TERMS_BLOCK_LEN;
            slots.extend(decode_terms_block(b.get(o..o + TERMS_BLOCK_LEN).ok_or(FormatError::Truncated)?, lists)?);
        }
        let (mut f, mut o, mut used) = (WordsFile::default(), WORDS_HEADER_LEN + blocks as usize * TERMS_BLOCK_LEN, 0usize);
        while o < b.len() {
            let (total, word) = list_start(&b[o..], lists)?;
            // the slot a reader reaches first with this word's hash and this list's offset
            let hash = term_hash(word);
            let (mut i, mut probed) = ((hash % slots.len() as u64) as usize, 0);
            while (slots[i].0, slots[i].1) != (lists.slot_hash(hash), o as u32) {
                probed += 1;
                if slots[i].1 == 0 || probed == slots.len() {
                    return invalid("word list not in its slot");
                }
                i = (i + 1) % slots.len();
            }
            let len = total.unwrap_or(slots[i].2 as usize);
            let (word, cs) = decode_words_list(b.get(o..o + len).ok_or(FormatError::Truncated)?, lists)?;
            if f.words.last_key_value().is_some_and(|(w, _)| w.as_str() >= word) {
                return invalid("words not sorted");
            }
            used += 1;
            f.words.insert(word.to_owned(), cs);
            o += len;
        }
        let full = slots.iter().filter(|s| s.1 != 0).count();
        if full != used || full != count as usize || slots.iter().any(|s| s.1 == 0 && *s != (0, 0, 0)) {
            return invalid("words slots");
        }
        Ok(f)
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

/// `purge.vv` (file_type 15): the memories whose purge has not finished.
pub fn encode_purge(ids: &std::collections::BTreeSet<Id>, store_id: Id) -> Vec<u8> {
    let mut b = CommonHeader::new(file_type::PURGE, store_id).encode().to_vec();
    b.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    ids.iter().for_each(|id| b.extend_from_slice(id));
    with_crc(b)
}

pub fn decode_purge(b: &[u8], store_id: Id) -> Result<std::collections::BTreeSet<Id>> {
    let b = checked(b)?;
    let h = CommonHeader::decode(b)?;
    if h.file_type != file_type::PURGE || h.store_id != store_id {
        return invalid("not this store's purge list");
    }
    let mut o = 40;
    let n = u32_at(take(b, &mut o, 4)?, 0) as usize;
    let ids = take(b, &mut o, n.checked_mul(16).ok_or(FormatError::Invalid("purge count"))?)?;
    if o != b.len() {
        return invalid("trailing bytes");
    }
    Ok(ids.chunks(16).map(|c| c.try_into().unwrap()).collect())
}

/// `clock.vv` (file_type 7): the agent clock, in microseconds.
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

/// `checked.vv` (file_type 19): per cluster, the point (segment, offset) before which sleep last
/// checked every memory's spill pointer. A cache.
/// Valid only under the pointer settings it was checked with (`spill_weight` NaN for none).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CheckedFile {
    pub boundary_margin: f64,
    pub spill_weight: f64,
    pub clusters: BTreeMap<u32, (u32, u64)>,
}

impl CheckedFile {
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        let mut b = CommonHeader::new(file_type::CHECKED, store_id).encode().to_vec();
        b.extend_from_slice(&self.boundary_margin.to_le_bytes());
        b.extend_from_slice(&self.spill_weight.to_le_bytes());
        b.extend_from_slice(&(self.clusters.len() as u32).to_le_bytes());
        for (no, (seg, off)) in &self.clusters {
            b.extend_from_slice(&no.to_le_bytes());
            b.extend_from_slice(&seg.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
        }
        with_crc(b)
    }

    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let b = checked(b)?;
        let h = CommonHeader::decode(b)?;
        if h.file_type != file_type::CHECKED || h.store_id != store_id {
            return invalid("not this store's checked points");
        }
        if b.len() < 60 {
            return invalid("checked length");
        }
        let n = u32_at(b, 56) as usize;
        if b.len() != 60 + 16 * n {
            return invalid("checked length");
        }
        let f = |at: usize| f64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let mut clusters = BTreeMap::new();
        for i in 0..n {
            let at = 60 + 16 * i;
            let no = u32_at(b, at);
            if clusters.keys().next_back().is_some_and(|&last| last >= no) {
                return invalid("checked clusters out of order");
            }
            clusters.insert(no, (u32_at(b, at + 4), u64_at(b, at + 8)));
        }
        Ok(CheckedFile { boundary_margin: f(40), spill_weight: f(48), clusters })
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

/// `locator.vv` (file_type 8): where each memory, term, cache key and session lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocatorFile {
    /// How far each cluster's records were read: (segment_no, offset).
    pub covered: BTreeMap<u32, (u32, u64)>,
    /// How far the archive was read: (archive file number, offset).
    pub archive_covered: (u32, u64),
    /// In RAM, only the memories noted since `places.vv` was written, unless
    /// `places` is `None`. Written to this file empty. A tree, not a sorted table: a rebuild or a
    /// compaction notes memories in no id order, and a table would shift its rows for each.
    pub memories: BTreeMap<Id, LocatorMemory>,
    /// Not stored: `places.vv`, the store id and its keys, whose rows are the memories not in
    /// `memories`; `None` when `memories` holds them all (after a rebuild, or a store from before it).
    pub places: Option<(std::path::PathBuf, Id, Option<std::sync::Arc<crate::crypto::Keys>>)>,
    /// Not stored: the last memory id in `places.vv` when it was opened or written. A later id
    /// is not in it, so a new memory reads nothing (a newer file's rows reach a guest as records).
    pub places_last: Id,
    /// Not stored: a row could not be read while noting a record, so the next save rebuilds.
    pub places_failed: bool,
    /// Each term's cluster numbers, sorted: in RAM, only the terms noted since `words.vv` was
    /// written, unless `words_all`. Written to this file empty.
    pub terms: BTreeMap<String, Vec<u32>>,
    /// Not stored: `terms` holds every word (after a rebuild, or a store from before `words.vv`),
    /// so the next save replaces `words.vv` instead of adding to it.
    pub words_all: bool,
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
            let cs: Vec<u32> = (0..take_u32(b, &mut o)?).map(|_| take_u32(b, &mut o)).collect::<Result<_>>()?;
            if cs.windows(2).any(|w| w[0] >= w[1]) {
                return invalid("term clusters not ascending");
            }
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

/// `focus.vv` (file_type 4).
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

/// One row of a vectors file: whose embedding, from which record, and its bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorRow {
    pub memory_id: Id,
    pub segment_no: u32,
    pub offset: u64,
    /// Zero when the memory's home is this cluster.
    pub home: u32,
    /// Of the decoded float32 values, at least 1e-12.
    pub norm: f32,
    /// In the store's encoding.
    pub embedding: Vec<u8>,
}

/// `vectors.vv` (file_type 10): a cluster's live embeddings side by side.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorsFile {
    pub cluster_no: u32,
    pub covered: (u32, u64),
    pub spec: EmbedSpec,
    pub rows: Vec<VectorRow>,
}

/// A vectors-file row's embedding bytes: the records' encodings, or 4-bit.
pub fn row_embedding_len(spec: EmbedSpec) -> Option<usize> {
    match spec.encoding {
        super::ENC_I4 => Some(4 + (spec.dims as usize).div_ceil(2)),
        _ => Embedding::byte_len(spec),
    }
}

fn vector_stride(spec: EmbedSpec) -> Option<usize> {
    row_embedding_len(spec).map(|n| align8(36 + n))
}

/// A 4-bit row embedding: scale = the largest |value| / 7, then signed 4-bit
/// integers two to a byte, the first in the low bits.
pub fn int4(x: &[f32]) -> Vec<u8> {
    let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 7.0;
    let q = |v: f32| if scale > 0.0 { (v / scale).round().clamp(-7.0, 7.0) as i8 } else { 0 };
    let mut out = scale.to_le_bytes().to_vec();
    for pair in x.chunks(2) {
        let lo = (q(pair[0]) as u8) & 0x0f;
        let hi = pair.get(1).map_or(0, |v| (q(*v) as u8) & 0x0f);
        out.push(lo | (hi << 4));
    }
    out
}

impl VectorsFile {
    /// Rows are written sorted by memory id.
    pub fn encode(&self, store_id: Id) -> Vec<u8> {
        let stride = vector_stride(self.spec).expect("a known encoding");
        let mut b = CommonHeader::new(file_type::VECTORS, store_id).encode().to_vec();
        b.extend_from_slice(&self.cluster_no.to_le_bytes());
        b.extend_from_slice(&(self.rows.len() as u32).to_le_bytes());
        b.extend_from_slice(&self.covered.0.to_le_bytes());
        b.extend_from_slice(&self.spec.dims.to_le_bytes());
        b.extend_from_slice(&[self.spec.encoding, 0]);
        b.extend_from_slice(&self.covered.1.to_le_bytes());
        let mut rows: Vec<&VectorRow> = self.rows.iter().collect();
        rows.sort_by_key(|r| r.memory_id);
        for r in rows {
            let start = b.len();
            b.extend_from_slice(&r.memory_id);
            b.extend_from_slice(&r.segment_no.to_le_bytes());
            b.extend_from_slice(&r.home.to_le_bytes());
            b.extend_from_slice(&r.offset.to_le_bytes());
            b.extend_from_slice(&r.norm.to_le_bytes());
            b.extend_from_slice(&r.embedding);
            b.resize(start + stride, 0);
        }
        with_crc(b)
    }

    pub fn decode(b: &[u8], store_id: Id) -> Result<Self> {
        let v = VectorsView::new(b, store_id)?;
        Ok(VectorsFile {
            cluster_no: v.cluster_no,
            covered: v.covered,
            spec: v.spec,
            rows: (0..v.len()).map(|i| {
                let (memory_id, segment_no, offset, home, norm, e) = v.row(i);
                VectorRow { memory_id, segment_no, offset, home, norm, embedding: e.to_vec() }
            }).collect(),
        })
    }
}

/// A checked vectors file read in place, so recall copies no embedding bytes.
pub struct VectorsView<'a> {
    pub cluster_no: u32,
    pub covered: (u32, u64),
    pub spec: EmbedSpec,
    rows: &'a [u8],
    stride: usize,
    emb: usize,
}

impl<'a> VectorsView<'a> {
    pub fn new(b: &'a [u8], store_id: Id) -> Result<Self> {
        let b = checked(b)?;
        let h = CommonHeader::decode(b)?;
        if h.file_type != file_type::VECTORS || h.store_id != store_id {
            return invalid("not this store's vectors file");
        }
        if b.len() < 64 || b[55] != 0 {
            return invalid("vectors header");
        }
        let spec = EmbedSpec { dims: u16_at(b, 52), encoding: b[54] };
        let (emb, stride) = match (row_embedding_len(spec), vector_stride(spec)) {
            (Some(e), Some(s)) => (e, s),
            _ => return invalid("vectors encoding"),
        };
        let n = u32_at(b, 44) as usize;
        let rows = &b[64..];
        if rows.len() != n.checked_mul(stride).ok_or(FormatError::Truncated)? {
            return invalid("vectors row count");
        }
        let v = VectorsView { cluster_no: u32_at(b, 40), covered: (u32_at(b, 48), u64_at(b, 56)), spec, rows, stride, emb };
        for i in 0..n {
            let r = &rows[i * stride..(i + 1) * stride];
            if r[36 + emb..].iter().any(|x| *x != 0) || (i > 0 && rows[(i - 1) * stride..(i - 1) * stride + 16] >= r[..16]) {
                return invalid("vectors padding or order");
            }
        }
        Ok(v)
    }

    pub fn len(&self) -> usize {
        self.rows.len() / self.stride
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// (memory_id, segment_no, offset, home, norm, embedding bytes)
    pub fn row(&self, i: usize) -> (Id, u32, u64, u32, f32, &'a [u8]) {
        let r = &self.rows[i * self.stride..(i + 1) * self.stride];
        (id_at(r, 0), u32_at(r, 16), u64_at(r, 24), u32_at(r, 20), f32::from_bits(u32_at(r, 32)), &r[36..36 + self.emb])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_points_round_trip_and_catch_every_flip() {
        let f = CheckedFile { boundary_margin: 0.01, spill_weight: 1.0, clusters: [(1, (1, 40)), (7, (3, 1 << 33)), (u32::MAX, (0, 0))].into_iter().collect() };
        let b = f.encode([5; 16]);
        assert_eq!(b.len(), 60 + 3 * 16 + 4);
        assert_eq!(CheckedFile::decode(&b, [5; 16]).unwrap(), f);
        assert!(CheckedFile::decode(&b, [6; 16]).is_err(), "another store's");
        for i in 0..b.len() {
            let mut d = b.clone();
            d[i] ^= 0x40;
            assert!(CheckedFile::decode(&d, [5; 16]).is_err(), "byte {i}");
        }
        assert_eq!(CheckedFile::decode(&CheckedFile::default().encode([5; 16]), [5; 16]).unwrap(), CheckedFile::default());
    }

    fn file() -> TermsFile {
        let e = |i: u8| TermsEntry { memory_id: [i; 16], segment_no: 1, offset: 64 * i as u64, tokens: 9 };
        let mut terms = BTreeMap::new();
        terms.insert("porto".to_string(), vec![(0, 1), (1, 300), (2, 1)]);
        terms.insert("tea".to_string(), vec![(2, 7)]);
        terms.insert("x".repeat(200), vec![(0, u32::MAX)]);
        TermsFile { cluster_no: 3, covered: (1, 4096), entries: (0..3).map(e).collect(), terms }
    }

    #[test]
    fn every_terms_layout_reads_the_same_and_catches_every_flip() {
        let f = file();
        let all = [(Lists::Compact, file_type::TERMS_COMPACT), (Lists::Packed, file_type::TERMS_PACKED), (Lists::Fixed, file_type::TERMS)];
        assert_eq!(f.encode([7; 16]), f.encode_as([7; 16], Lists::Compact));
        for (l, ft) in all {
            let b = f.encode_as([7; 16], l);
            assert_eq!(b[12], ft);
            assert_eq!(TermsFile::decode(&b, [7; 16]).unwrap(), f);
            for i in 0..b.len() {
                let mut d = b.clone();
                d[i] ^= 0x40;
                assert!(TermsFile::decode(&d, [7; 16]).is_err(), "{l:?} byte {i}");
            }
        }
    }

    #[test]
    fn compact_slots_take_fewer_bytes_and_still_find_every_term() {
        // many short terms, as a cluster of short memories has: the slots and list heads dominate
        let mut f = TermsFile { cluster_no: 1, covered: (1, 64), entries: (0..200u8).map(|i| TermsEntry { memory_id: [i; 16], segment_no: 1, offset: 64, tokens: 3 }).collect(), ..Default::default() };
        for i in 0..2000u32 {
            f.terms.insert(format!("w{i}"), vec![(i % 200, 1)]);
        }
        let (compact, packed) = (f.encode_as([7; 16], Lists::Compact), f.encode_as([7; 16], Lists::Packed));
        assert!(compact.len() * 10 < packed.len() * 7, "{} against {}", compact.len(), packed.len());
        let h = TermsHeader::decode(&compact, [7; 16]).unwrap();
        let read = |at: u64, len: usize| -> std::result::Result<Vec<u8>, crate::Error> { Ok(compact[at as usize..at as usize + len].to_vec()) };
        for (t, nos) in &f.terms {
            let b = crate::store::hashed_list(&read, &|i| h.block_at(i), h.slots(), compact.len() as u64, h.lists, t).unwrap().unwrap();
            assert_eq!(&decode_terms_list(&b, h.entry_count, h.lists).unwrap().1, nos);
        }
        assert!(crate::store::hashed_list(&read, &|i| h.block_at(i), h.slots(), compact.len() as u64, h.lists, "absent").unwrap().is_none());
    }

    #[test]
    fn every_words_layout_reads_the_same_and_catches_every_flip() {
        let mut f = WordsFile::default();
        f.words.insert("porto".into(), vec![1, 2, 300, 70_000]);
        f.words.insert("tea".into(), vec![u32::MAX]);
        f.words.insert("text:00ff".into(), vec![9]);
        assert_eq!(f.encode([7; 16]), f.encode_as([7; 16], Lists::Compact));
        for (l, ft) in [(Lists::Compact, file_type::WORDS_COMPACT), (Lists::Packed, file_type::WORDS_PACKED), (Lists::Fixed, file_type::WORDS)] {
            let b = f.encode_as([7; 16], l);
            assert_eq!(b[12], ft);
            assert_eq!(WordsFile::decode(&b, [7; 16]).unwrap(), f);
            for i in 0..b.len() {
                let mut d = b.clone();
                d[i] ^= 0x40;
                assert!(WordsFile::decode(&d, [7; 16]).is_err(), "{l:?} byte {i}");
            }
        }
    }

    #[test]
    fn varints_round_trip_and_refuse_bad_ones() {
        for x in [0, 1, 127, 128, 300, 1 << 21, u32::MAX] {
            let mut v = Vec::new();
            put_varint(&mut v, x);
            let mut o = 0;
            assert_eq!((varint(&v, &mut o).unwrap(), o), (x, v.len()));
        }
        for bad in [&[0x80, 0x00][..], &[0xff, 0xff, 0xff, 0xff, 0x1f], &[0x80; 6], &[0x80]] {
            assert!(varint(bad, &mut 0).is_err(), "{bad:?}");
        }
    }
}
