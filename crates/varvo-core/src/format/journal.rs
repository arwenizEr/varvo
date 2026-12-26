//! Journal entries (file_type 5) and archive blocks (file_type 6), SPEC "Journal file" and "Archive".

use super::{crc, id_at, invalid, u32_at, u64_at, FormatError, Id, Result};

pub const JOURNAL_SYNC: [u8; 4] = *b"JRN1";
const ENTRY_HEAD: usize = 20;
const BLOCK_HEAD: usize = 12;

pub const ENTRY_BEGIN: u8 = 1;
pub const ENTRY_APPEND: u8 = 2;
pub const ENTRY_CREATE_CLUSTER: u8 = 3;
pub const ENTRY_SEAL: u8 = 4;
pub const ENTRY_ARCHIVE: u8 = 5;
pub const ENTRY_REPLACE_FILE: u8 = 6;
pub const ENTRY_RETIRE: u8 = 7;
pub const ENTRY_COMMIT: u8 = 8;
pub const ENTRY_APPLIED: u8 = 9;
pub const ENTRY_DRAIN: u8 = 10;
pub const ENTRY_SWITCH_CLUSTERS: u8 = 11;

/// One archived version's place in its segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchivedVersion {
    pub version_id: Id,
    pub cluster_no: u32,
    pub segment_no: u32,
    pub offset: u64,
}

// shortcut: DRAIN arrives with guest programs and their inboxes.
#[derive(Debug, Clone, PartialEq)]
pub enum Entry {
    /// Paths the transaction may create, relative to the store folder.
    Begin(Vec<String>),
    /// A record's full bytes, padding included, and where they go.
    Append { cluster_no: u32, segment_no: u32, offset: u64, version_id: Id, bytes: Vec<u8> },
    CreateCluster(u32),
    /// A seal footer and where it goes.
    Seal { cluster_no: u32, segment_no: u32, offset: u64, footer: [u8; 32] },
    /// A file or cluster folder to remove, relative to the store folder.
    Retire(String),
    /// A whole archive block and where it goes.
    Archive { archive_no: u32, offset: u64, versions: Vec<ArchivedVersion>, block: Vec<u8> },
    ReplaceFile { tmp: String, path: String, crc: u32 },
    Commit,
    Applied,
    /// An inbox (by guest id) and the offset this transaction drains it through.
    Drain { inbox: Id, offset: u64 },
    /// `clusters.next/` becomes `clusters/`, the old one going by way of `clusters.old/`.
    SwitchClusters,
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u32).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

/// Reads typed fields off the front of a payload.
struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            return Err(FormatError::Truncated);
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32_at(self.take(4)?, 0))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64_at(self.take(8)?, 0))
    }
    fn id(&mut self) -> Result<Id> {
        Ok(id_at(self.take(16)?, 0))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        std::str::from_utf8(self.take(n)?).map(str::to_owned).or_else(|_| invalid("utf-8"))
    }
}

impl Entry {
    pub fn encode(&self, tx_id: u64) -> Vec<u8> {
        let mut p = Vec::new();
        let kind = match self {
            Entry::Begin(paths) => {
                p.extend_from_slice(&(paths.len() as u32).to_le_bytes());
                paths.iter().for_each(|s| put_str(&mut p, s));
                ENTRY_BEGIN
            }
            Entry::Append { cluster_no, segment_no, offset, version_id, bytes } => {
                for v in [cluster_no, segment_no] {
                    p.extend_from_slice(&v.to_le_bytes());
                }
                p.extend_from_slice(&offset.to_le_bytes());
                p.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                p.extend_from_slice(&crc(&[bytes]).to_le_bytes());
                p.extend_from_slice(version_id);
                p.extend_from_slice(bytes);
                ENTRY_APPEND
            }
            Entry::Archive { archive_no, offset, versions, block } => {
                p.extend_from_slice(&archive_no.to_le_bytes());
                p.extend_from_slice(&offset.to_le_bytes());
                p.extend_from_slice(&(versions.len() as u32).to_le_bytes());
                for v in versions {
                    p.extend_from_slice(&v.version_id);
                    p.extend_from_slice(&v.cluster_no.to_le_bytes());
                    p.extend_from_slice(&v.segment_no.to_le_bytes());
                    p.extend_from_slice(&v.offset.to_le_bytes());
                }
                p.extend_from_slice(&(block.len() as u32).to_le_bytes());
                p.extend_from_slice(block);
                ENTRY_ARCHIVE
            }
            Entry::CreateCluster(no) => {
                p.extend_from_slice(&no.to_le_bytes());
                ENTRY_CREATE_CLUSTER
            }
            Entry::Seal { cluster_no, segment_no, offset, footer } => {
                for v in [cluster_no, segment_no] {
                    p.extend_from_slice(&v.to_le_bytes());
                }
                p.extend_from_slice(&offset.to_le_bytes());
                p.extend_from_slice(footer);
                ENTRY_SEAL
            }
            Entry::Retire(path) => {
                put_str(&mut p, path);
                ENTRY_RETIRE
            }
            Entry::ReplaceFile { tmp, path, crc } => {
                put_str(&mut p, tmp);
                put_str(&mut p, path);
                p.extend_from_slice(&crc.to_le_bytes());
                ENTRY_REPLACE_FILE
            }
            Entry::Commit => ENTRY_COMMIT,
            Entry::Applied => ENTRY_APPLIED,
            Entry::Drain { inbox, offset } => {
                p.extend_from_slice(inbox);
                p.extend_from_slice(&offset.to_le_bytes());
                ENTRY_DRAIN
            }
            Entry::SwitchClusters => ENTRY_SWITCH_CLUSTERS,
        };
        let mut b = Vec::with_capacity(ENTRY_HEAD + p.len() + 4);
        b.extend_from_slice(&JOURNAL_SYNC);
        b.extend_from_slice(&((ENTRY_HEAD + p.len() + 4) as u32).to_le_bytes());
        b.extend_from_slice(&tx_id.to_le_bytes());
        b.extend_from_slice(&[kind, 0, 0, 0]);
        b.extend_from_slice(&p);
        let c = crc(&[&b]);
        b.extend_from_slice(&c.to_le_bytes());
        b
    }

    fn decode(kind: u8, p: &[u8]) -> Result<Self> {
        let mut c = Cursor(p);
        let e = match kind {
            ENTRY_BEGIN => Entry::Begin((0..c.u32()?).map(|_| c.str()).collect::<Result<_>>()?),
            ENTRY_APPEND => {
                let (cluster_no, segment_no, offset, len, want) = (c.u32()?, c.u32()?, c.u64()?, c.u32()? as usize, c.u32()?);
                let version_id = c.id()?;
                let bytes = c.take(len)?.to_vec();
                if crc(&[&bytes]) != want {
                    return Err(FormatError::BadChecksum);
                }
                Entry::Append { cluster_no, segment_no, offset, version_id, bytes }
            }
            ENTRY_ARCHIVE => {
                let (archive_no, offset) = (c.u32()?, c.u64()?);
                let versions = (0..c.u32()?)
                    .map(|_| Ok(ArchivedVersion { version_id: c.id()?, cluster_no: c.u32()?, segment_no: c.u32()?, offset: c.u64()? }))
                    .collect::<Result<_>>()?;
                let n = c.u32()? as usize;
                Entry::Archive { archive_no, offset, versions, block: c.take(n)?.to_vec() }
            }
            ENTRY_CREATE_CLUSTER => Entry::CreateCluster(c.u32()?),
            ENTRY_SEAL => Entry::Seal { cluster_no: c.u32()?, segment_no: c.u32()?, offset: c.u64()?, footer: c.take(32)?.try_into().unwrap() },
            ENTRY_RETIRE => Entry::Retire(c.str()?),
            ENTRY_REPLACE_FILE => Entry::ReplaceFile { tmp: c.str()?, path: c.str()?, crc: c.u32()? },
            ENTRY_COMMIT => Entry::Commit,
            ENTRY_APPLIED => Entry::Applied,
            ENTRY_DRAIN => Entry::Drain { inbox: c.id()?, offset: c.u64()? },
            ENTRY_SWITCH_CLUSTERS => Entry::SwitchClusters,
            _ => return invalid("unknown journal entry type"),
        };
        if !c.0.is_empty() {
            return invalid("trailing payload bytes");
        }
        Ok(e)
    }
}

/// The entries of a journal file after its 40-byte header, with each one's offset, stopping at
/// the first damaged or torn entry.
pub fn read_entries(b: &[u8]) -> Vec<(usize, u64, Entry)> {
    let mut out = Vec::new();
    let mut o = 40;
    while b.len() >= o + ENTRY_HEAD + 4 && b[o..o + 4] == JOURNAL_SYNC {
        let len = u32_at(b, o + 4) as usize;
        if len < ENTRY_HEAD + 4 || o + len > b.len() || crc(&[&b[o..o + len - 4]]) != u32_at(b, o + len - 4) || b[o + 17..o + 20] != [0; 3] {
            break;
        }
        match Entry::decode(b[o + 16], &b[o + ENTRY_HEAD..o + len - 4]) {
            Ok(e) => out.push((o, u64_at(b, o + 8), e)),
            Err(_) => break,
        }
        o += len;
    }
    out
}

/// The most record bytes an archive block holds (SPEC "Archive"). A reader refuses a block that
/// claims more, so a crafted length field can't make it allocate without bound.
pub const ARCHIVE_BLOCK_MAX: usize = 64 << 20;

/// Whole records exactly as they were in their segment, compressed: one block, or several back to
/// back, each at most `ARCHIVE_BLOCK_MAX` of records, split between records.
pub fn archive_block(records: &[u8]) -> Vec<u8> {
    archive_block_with(records, None)
}

/// `archive_block`, sealing each block's compressed bytes with `keys` if given.
pub fn archive_block_with(records: &[u8], keys: Option<&crate::crypto::Keys>) -> Vec<u8> {
    let (mut out, mut start, mut o) = (Vec::new(), 0, 0);
    while o < records.len() {
        let len = super::frame(&records[o..], usize::MAX).map_or(records.len() - o, super::align8).min(records.len() - o);
        if o > start && o + len - start > ARCHIVE_BLOCK_MAX {
            out.extend(one_block(&records[start..o], keys));
            start = o;
        }
        o += len;
    }
    out.extend(one_block(&records[start..], keys));
    out
}

fn one_block(records: &[u8], keys: Option<&crate::crypto::Keys>) -> Vec<u8> {
    let c = zstd::bulk::compress(records, 3).expect("zstd compress of in-memory bytes");
    let c = match keys {
        Some(k) => k.seal_block(&c),
        None => c,
    };
    let mut b = Vec::with_capacity(BLOCK_HEAD + c.len());
    b.extend_from_slice(&(c.len() as u32).to_le_bytes());
    b.extend_from_slice(&(records.len() as u32).to_le_bytes());
    let k = crc(&[&b, &c]);
    b.extend_from_slice(&k.to_le_bytes());
    b.extend_from_slice(&c);
    b
}

/// The block at the start of `b`: its total length and the records' bytes, or `None` if torn or damaged.
pub fn read_block(b: &[u8]) -> Option<(usize, Vec<u8>)> {
    read_block_with(b, None)
}

/// The next archive block: its length and, unless it is damaged, its records. A damaged block is
/// stepped over only when its lengths lead to a whole block after it, so the blocks past damage in
/// the middle of a file stay readable; None at the end, or at damage nothing whole follows.
pub fn next_block(b: &[u8], keys: Option<&crate::crypto::Keys>) -> Option<(usize, Option<Vec<u8>>)> {
    if let Some((n, raw)) = read_block_with(b, keys) {
        return Some((n, Some(raw)));
    }
    let n = BLOCK_HEAD.checked_add(u32_at(b.get(..BLOCK_HEAD)?, 0) as usize)?;
    read_block_with(b.get(n..)?, keys).map(|_| (n, None))
}

/// `read_block` for a store that may be encrypted: the block is opened with `keys` first.
pub fn read_block_with(b: &[u8], keys: Option<&crate::crypto::Keys>) -> Option<(usize, Vec<u8>)> {
    if b.len() < BLOCK_HEAD {
        return None;
    }
    let (clen, raw) = (u32_at(b, 0) as usize, u32_at(b, 4) as usize);
    if raw > ARCHIVE_BLOCK_MAX {
        return None; // never written: refused before anything is allocated for it
    }
    let c = b.get(BLOCK_HEAD..BLOCK_HEAD + clen)?;
    if crc(&[&b[..8], c]) != u32_at(b, 8) {
        return None;
    }
    let opened;
    let c = match keys {
        Some(k) => {
            opened = k.open_block(c).ok()?;
            &opened[..]
        }
        None => c,
    };
    let out = zstd::bulk::decompress(c, raw).ok().filter(|o| o.len() == raw)?;
    Some((BLOCK_HEAD + clen, out))
}
