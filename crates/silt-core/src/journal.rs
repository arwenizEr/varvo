//! The journal and the archive (SPEC "Journal and crash recovery", "Archive").

use crate::format::*;
use crate::os_io::{durable_sync, sync_dir};
use crate::Error;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

type Result<T, E = Error> = std::result::Result<T, E>;

fn numbered(dir: &Path, prefix: &str, digits: usize, radix: u32) -> Result<Vec<(u64, PathBuf)>> {
    let mut v = Vec::new();
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        let n = p.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix(prefix)?.strip_suffix(".silt").map(str::to_owned));
        if let Some(n) = n.filter(|n| n.len() == digits).and_then(|n| u64::from_str_radix(&n, radix).ok()) {
            v.push((n, p));
        }
    }
    v.sort();
    Ok(v)
}

/// Creates a file holding only a common header, durably.
fn create_with_header(path: &Path, kind: u8, store_id: Id) -> Result<File> {
    let f = OpenOptions::new().read(true).write(true).create_new(true).open(path)?;
    f.write_all_at(&CommonHeader::new(kind, store_id).encode(), 0)?;
    durable_sync(&f)?;
    sync_dir(path.parent().unwrap())?;
    Ok(f)
}

/// Writes `bytes` at `offset` unless they are already there, then makes them durable.
fn redo_write(path: &Path, offset: u64, bytes: &[u8]) -> Result<()> {
    let f = OpenOptions::new().read(true).write(true).open(path)?;
    let len = f.metadata()?.len();
    if len < offset {
        return Err(FormatError::Invalid("journaled write lies past the end of its file").into());
    }
    let mut have = vec![0u8; bytes.len().min((len - offset) as usize)];
    f.read_exact_at(&mut have, offset)?;
    if have != bytes {
        f.write_all_at(bytes, offset)?;
        durable_sync(&f)?;
    }
    Ok(())
}

/// Recovery on open, steps 1–3 and 7: redo committed transactions that were not applied, delete
/// what uncommitted ones may have created, then delete the journal files.
pub(crate) fn recover(root: &Path, store_id: Id) -> Result<()> {
    let files = numbered(&root.join("journal"), "", 12, 10)?;
    for (_, path) in &files {
        let b = fs::read(path)?;
        if CommonHeader::decode(&b).map_or(true, |h| h.file_type != file_type::JOURNAL || h.store_id != store_id) {
            continue; // torn while being created: it holds no entries
        }
        let mut txs: BTreeMap<u64, Vec<Entry>> = BTreeMap::new();
        for (_, tx, e) in read_entries(&b) {
            txs.entry(tx).or_default().push(e);
        }
        for steps in txs.values() {
            let committed = steps.contains(&Entry::Commit);
            if committed && !steps.contains(&Entry::Applied) {
                for s in steps {
                    redo(root, store_id, s)?;
                }
            } else if !committed {
                for s in steps {
                    if let Entry::Begin(paths) = s {
                        for p in paths {
                            let p = root.join(p);
                            let _ = if p.is_dir() { fs::remove_dir_all(&p) } else { fs::remove_file(&p) };
                        }
                    }
                }
            }
        }
    }
    for (_, path) in &files {
        fs::remove_file(path)?;
    }
    sync_dir(&root.join("journal"))?;
    Ok(())
}

fn redo(root: &Path, store_id: Id, step: &Entry) -> Result<()> {
    match step {
        Entry::Append { cluster_no, segment_no, offset, bytes, .. } => {
            redo_write(&root.join(format!("clusters/c{cluster_no:08x}/s{segment_no:08x}.silt")), *offset, bytes)
        }
        Entry::Archive { archive_no, offset, block, .. } => {
            let path = root.join(format!("archive/a{archive_no:08x}.silt"));
            if !path.exists() {
                create_with_header(&path, file_type::ARCHIVE, store_id)?;
            }
            redo_write(&path, *offset, block)
        }
        Entry::ReplaceFile { tmp, path, crc: want } => {
            let (tmp, path) = (root.join(tmp), root.join(path));
            if fs::read(&path).is_ok_and(|b| crc(&[&b]) == *want) {
                return Ok(());
            }
            if !fs::read(&tmp).is_ok_and(|b| crc(&[&b]) == *want) {
                return Err(FormatError::Invalid("REPLACE_FILE has neither its result nor its temp file").into());
            }
            fs::rename(&tmp, &path)?;
            sync_dir(tmp.parent().unwrap())?;
            Ok(sync_dir(path.parent().unwrap())?)
        }
        Entry::Begin(_) | Entry::Commit | Entry::Applied => Ok(()),
    }
}

/// The open journal file and the current archive file. One lock covers both, so a transaction's
/// journal entries and its archive block cannot interleave with another's.
// shortcut: one archive file grows without limit; start a new one at seal_bytes once Delete
// rewrites archives (Phase 9).
pub(crate) struct Journal {
    root: PathBuf,
    store_id: Id,
    file: Option<(File, u64)>,
    next_file: u64,
    next_tx: u64,
    archive: Option<(u32, File, u64)>,
}

impl Journal {
    /// Opens after [`recover`]: finds the archive's valid end and cuts any torn tail.
    pub(crate) fn open(root: &Path, store_id: Id) -> Result<Self> {
        let mut archive = None;
        if let Some((no, path)) = numbered(&root.join("archive"), "a", 8, 16)?.pop() {
            let f = OpenOptions::new().read(true).write(true).open(&path)?;
            let b = fs::read(&path)?;
            let mut end = 40;
            while let Some((n, _)) = b.get(end..).and_then(read_block) {
                end += n;
            }
            if (end as u64) < b.len() as u64 {
                f.set_len(end as u64)?;
                durable_sync(&f)?;
            }
            archive = Some((no as u32, f, end as u64));
        }
        Ok(Journal { root: root.to_owned(), store_id, file: None, next_file: 1, next_tx: 1, archive })
    }

    pub(crate) fn next_tx(&mut self) -> u64 {
        self.next_tx += 1;
        self.next_tx - 1
    }

    /// Appends entries and makes them durable.
    pub(crate) fn log(&mut self, tx: u64, entries: &[Entry]) -> Result<()> {
        if self.file.is_none() {
            let path = self.root.join(format!("journal/{:012}.silt", self.next_file));
            self.next_file += 1;
            self.file = Some((create_with_header(&path, file_type::JOURNAL, self.store_id)?, 40));
        }
        let (f, len) = self.file.as_mut().unwrap();
        let bytes: Vec<u8> = entries.iter().flat_map(|e| e.encode(tx)).collect();
        f.write_all_at(&bytes, *len)?;
        *len += bytes.len() as u64;
        durable_sync(f)?;
        Ok(())
    }

    /// Where the next archive block goes, creating the first archive file if needed.
    pub(crate) fn archive_end(&mut self) -> Result<(u32, u64)> {
        if self.archive.is_none() {
            let f = create_with_header(&self.root.join("archive/a00000001.silt"), file_type::ARCHIVE, self.store_id)?;
            self.archive = Some((1, f, 40));
        }
        let (no, _, len) = self.archive.as_ref().unwrap();
        Ok((*no, *len))
    }

    /// Writes a block at the archive's end and makes it durable.
    pub(crate) fn archive_write(&mut self, block: &[u8]) -> Result<()> {
        let (_, f, len) = self.archive.as_mut().expect("archive_end first");
        f.write_all_at(block, *len)?;
        *len += block.len() as u64;
        durable_sync(f)?;
        Ok(())
    }
}

/// The records in one archive block.
pub(crate) fn read_archive(root: &Path, archive_no: u32, offset: u64, max_record: usize, spec: EmbedSpec) -> Result<Vec<Record>> {
    let b = fs::read(root.join(format!("archive/a{archive_no:08x}.silt")))?;
    let (_, raw) = b.get(offset as usize..).and_then(read_block).ok_or(FormatError::BadChecksum)?;
    let mut out = Vec::new();
    let mut o = 0;
    while o < raw.len() {
        let len = frame(&raw[o..], max_record).ok_or(FormatError::BadChecksum)?;
        out.push(parse(&raw[o..o + len], spec)?);
        o += align8(len);
    }
    Ok(out)
}
