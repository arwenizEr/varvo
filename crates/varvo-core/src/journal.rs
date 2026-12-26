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
        let n = p.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix(prefix)?.strip_suffix(".vv").map(str::to_owned));
        if let Some(n) = n.filter(|n| n.len() == digits).and_then(|n| u64::from_str_radix(&n, radix).ok()) {
            v.push((n, p));
        }
    }
    v.sort();
    Ok(v)
}

/// A journaled path inside the store. Anything else (absolute, `..`) is refused, so a damaged
/// journal can never delete or replace a file outside the store.
fn inside(root: &Path, p: &str) -> Result<PathBuf> {
    let rel = Path::new(p);
    if p.is_empty() || !rel.components().all(|c| matches!(c, std::path::Component::Normal(_))) {
        return Err(FormatError::Invalid("journal path outside the store").into());
    }
    Ok(root.join(rel))
}

/// Creates a file holding only a common header, durably.
fn create_with_header(path: &Path, kind: u8, store_id: Id, flags: u8) -> Result<File> {
    let f = OpenOptions::new().read(true).write(true).create_new(true).open(path)?;
    f.write_all_at(&CommonHeader { flags, ..CommonHeader::new(kind, store_id) }.encode(), 0)?;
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
                    redo(root, store_id, s, b.get(13).copied().unwrap_or(0) & FLAG_ENCRYPTED)?; // an encrypted store's journal says so
                }
            } else if !committed {
                for s in steps {
                    if let Entry::Begin(paths) = s {
                        for p in paths {
                            let p = inside(root, p)?;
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

fn redo(root: &Path, store_id: Id, step: &Entry, flags: u8) -> Result<()> {
    match step {
        Entry::Append { cluster_no, segment_no, offset, bytes, .. } => {
            redo_write(&root.join(format!("clusters/c{cluster_no:08x}/s{segment_no:08x}.vv")), *offset, bytes)
        }
        Entry::Archive { archive_no, offset, block, .. } => {
            let path = root.join(format!("archive/a{archive_no:08x}.vv"));
            // a file created after the commit may hold less than its header: a kill came first
            if fs::metadata(&path).map_or(true, |m| m.len() < COMMON_HEADER_LEN as u64) {
                let _ = fs::remove_file(&path);
                create_with_header(&path, file_type::ARCHIVE, store_id, flags)?;
            }
            redo_write(&path, *offset, block)
        }
        Entry::ReplaceFile { tmp, path, crc: want } => {
            let (tmp, path) = (inside(root, tmp)?, inside(root, path)?);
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
        Entry::CreateCluster(no) => Ok(fs::create_dir_all(root.join(format!("clusters/c{no:08x}")))?),
        Entry::Seal { cluster_no, segment_no, offset, footer } => {
            redo_write(&root.join(format!("clusters/c{cluster_no:08x}/s{segment_no:08x}.vv")), *offset, footer)
        }
        Entry::Retire(path) => {
            let p = inside(root, path)?;
            match if p.is_dir() { fs::remove_dir_all(&p) } else { fs::remove_file(&p) } {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
            Ok(sync_dir(p.parent().unwrap())?)
        }
        Entry::SwitchClusters => switch_clusters(root),
        Entry::Begin(_) | Entry::Commit | Entry::Applied | Entry::Drain { .. } => Ok(()),
    }
}

/// The open journal file and the current archive file. One lock covers both, so a transaction's
/// journal entries and its archive block cannot interleave with another's.
// shortcut: one archive file grows without limit; start a new one at seal_bytes once Delete
// rewrites archives.
pub(crate) struct Journal {
    root: PathBuf,
    store_id: Id,
    /// Start a new journal file once the current one is past this and fully applied.
    roll_bytes: u64,
    file: Option<(File, u64)>,
    next_file: u64,
    next_tx: u64,
    archive: Option<(u32, File, u64)>,
    /// The archive file's size at which the next one starts (`archive.file_mb`).
    archive_roll: u64,
    /// The common header flags of the files it creates: encrypted or not.
    flags: u8,
}

impl Journal {
    /// Opens after [`recover`]: finds the archive's valid end and cuts any torn tail. Blocks are
    /// checked by crc as they stream past, never decompressed, so memory use stays constant.
    pub(crate) fn open(root: &Path, store_id: Id, roll_bytes: u64, archive_roll: u64, flags: u8) -> Result<Self> {
        Ok(Journal { root: root.to_owned(), store_id, roll_bytes, file: None, next_file: 1, next_tx: 1, archive: open_archive(root)?, archive_roll, flags })
    }

    /// Reopens the archive after its file was replaced.
    pub(crate) fn reload_archive(&mut self) -> Result<()> {
        self.archive = open_archive(&self.root)?;
        Ok(())
    }

    /// Deletes every journal file; the caller makes sure every transaction in them is applied
    /// (delete needs this: their APPEND and ARCHIVE entries hold record bytes).
    pub(crate) fn retire_all(&mut self) -> Result<()> {
        self.file = None;
        for (_, p) in numbered(&self.root.join("journal"), "", 12, 10)? {
            fs::remove_file(p)?;
        }
        sync_dir(&self.root.join("journal"))?;
        Ok(())
    }
}

/// Moves `clusters.next/` into place. Safe to repeat from any point: while `clusters.next/`
/// exists the switch has not finished, and `clusters.old/` says whether the old one moved yet.
pub(crate) fn switch_clusters(root: &Path) -> Result<()> {
    let (cur, next, old) = (root.join("clusters"), root.join("clusters.next"), root.join("clusters.old"));
    if next.exists() {
        if !old.exists() {
            fs::rename(&cur, &old)?;
        }
        fs::rename(&next, &cur)?;
        sync_dir(root)?;
    }
    if old.exists() {
        fs::remove_dir_all(&old)?;
        sync_dir(root)?;
    }
    Ok(())
}

/// The newest archive file with its valid end, cutting any torn tail.
fn open_archive(root: &Path) -> Result<Option<(u32, File, u64)>> {
    let mut archive = None;
    if let Some((no, path)) = numbered(&root.join("archive"), "a", 8, 16)?.pop() {
        let f = OpenOptions::new().read(true).write(true).open(&path)?;
        let len = f.metadata()?.len();
        let mut r = std::io::BufReader::with_capacity(1 << 20, &f);
        std::io::Seek::seek(&mut r, std::io::SeekFrom::Start(40))?;
        let (mut end, mut head, mut body) = (40u64, [0u8; 12], Vec::new());
        while end + 12 <= len && std::io::Read::read_exact(&mut r, &mut head).is_ok() {
            let n = u32_at(&head, 0) as u64;
            if end + 12 + n > len {
                break;
            }
            body.resize(n as usize, 0);
            std::io::Read::read_exact(&mut r, &mut body)?;
            if crc(&[&head[..8], &body]) != u32_at(&head, 8) {
                break;
            }
            end += 12 + n;
        }
        if end < len {
            f.set_len(end)?;
            durable_sync(&f)?;
        }
        archive = Some((no as u32, f, end));
    }
    Ok(archive)
}

impl Journal {
    /// A journal that is never written, for a guest.
    pub(crate) fn idle(root: &Path, store_id: Id) -> Self {
        Journal { root: root.to_owned(), store_id, roll_bytes: u64::MAX, file: None, next_file: 1, next_tx: 1, archive: None, archive_roll: u64::MAX, flags: 0 }
    }

    pub(crate) fn next_tx(&mut self) -> u64 {
        self.next_tx += 1;
        self.next_tx - 1
    }

    /// Appends entries and makes them durable.
    pub(crate) fn log(&mut self, tx: u64, entries: &[Entry]) -> Result<()> {
        if self.file.is_none() {
            let path = self.root.join(format!("journal/{:012}.vv", self.next_file));
            self.next_file += 1;
            self.file = Some((create_with_header(&path, file_type::JOURNAL, self.store_id, self.flags)?, 40));
        }
        let (f, len) = self.file.as_mut().unwrap();
        let bytes: Vec<u8> = entries.iter().flat_map(|e| e.encode(tx)).collect();
        f.write_all_at(&bytes, *len)?;
        *len += bytes.len() as u64;
        durable_sync(f)?;
        // Every transaction here ends before the next begins, so after APPLIED the file is done.
        if entries.last() == Some(&Entry::Applied) && *len > self.roll_bytes {
            self.file = None;
            fs::remove_file(self.root.join(format!("journal/{:012}.vv", self.next_file - 1)))?;
        }
        Ok(())
    }

    /// Where the next archive block goes, creating the first archive file if needed.
    pub(crate) fn archive_end(&mut self) -> Result<(u32, u64)> {
        let next = match &self.archive {
            None => Some(1),
            Some((no, _, len)) if *len >= self.archive_roll => Some(no + 1),
            _ => None,
        };
        if let Some(no) = next {
            let f = create_with_header(&self.root.join(format!("archive/a{no:08x}.vv")), file_type::ARCHIVE, self.store_id, self.flags)?;
            sync_dir(&self.root.join("archive"))?;
            self.archive = Some((no, f, 40));
        }
        let (no, _, len) = self.archive.as_ref().unwrap();
        Ok((*no, *len))
    }

    /// Writes a block at the archive's end, makes it durable, and returns where it went.
    pub(crate) fn archive_write(&mut self, block: &[u8]) -> Result<(u32, u64)> {
        let (no, f, len) = self.archive.as_mut().expect("archive_end first");
        let at = (*no, *len);
        f.write_all_at(block, *len)?;
        *len += block.len() as u64;
        durable_sync(f)?;
        Ok(at)
    }
}

/// The records in one archive block.
pub(crate) fn read_archive(root: &Path, archive_no: u32, offset: u64, ctx: &crate::store::Ctx) -> Result<Vec<Record>> {
    let f = File::open(crate::cold::path(root, archive_no, ctx)?)?;
    let mut head = [0u8; 12];
    f.read_exact_at(&mut head, offset)?;
    let mut b = vec![0u8; 12 + u32_at(&head, 0) as usize];
    f.read_exact_at(&mut b, offset)?;
    let (_, raw) = read_block_with(&b, ctx.keys.as_deref()).ok_or(FormatError::BadChecksum)?;
    let mut out = Vec::new();
    let mut o = 0;
    while o < raw.len() {
        let len = ctx.frame(&raw[o..]).ok_or(FormatError::BadChecksum)?;
        out.push(ctx.parse_plain(&raw[o..o + len])?);
        o += align8(len);
    }
    Ok(out)
}

/// The archive files that hold a version of a memory in `gone`, each rebuilt without them:
/// (store-relative path, new bytes). Blocks without such a version are kept byte for byte.
pub(crate) fn archive_without(root: &Path, gone: &std::collections::BTreeSet<Id>, holding: &std::collections::BTreeSet<u32>, ctx: &crate::store::Ctx) -> Result<(Vec<(String, Vec<u8>)>, Vec<u32>)> {
    let (mut out, mut cold) = (Vec::new(), Vec::new());
    for no in crate::cold::numbers(root)? {
        // a cold file is fetched only if the locator says it holds a version of one of them
        let is_cold = crate::cold::is_cold(root, no);
        if is_cold && !holding.contains(&no) {
            continue;
        }
        let b = fs::read(crate::cold::path(root, no, ctx)?)?;
        let (mut new, mut o, mut changed) = (b[..40.min(b.len())].to_vec(), 40, false);
        while let Some((n, raw)) = b.get(o..).and_then(|x| next_block(x, ctx.keys.as_deref())) {
            // a damaged block stays as it was: its versions can't be read, so can't be told apart
            let Some(raw) = raw else {
                new.extend_from_slice(&b[o..o + n]);
                o += n;
                continue;
            };
            let mut kept = Vec::new();
            let mut r = 0;
            while r < raw.len() {
                let len = ctx.frame(&raw[r..]).ok_or(FormatError::BadChecksum)?;
                let rec = ctx.parse_plain(&raw[r..r + len])?;
                // its own versions, and older versions made from it (SPEC "Delete", step 2)
                let made_from = matches!(&rec, Record::Version(v) if v.body.sources.as_ref().is_some_and(|s| s.iter().any(|(m, _)| gone.contains(m))));
                if made_from || gone.contains(&rec.memory_id()) {
                    changed = true;
                } else {
                    kept.extend_from_slice(&raw[r..r + align8(len)]);
                }
                r += align8(len);
            }
            match kept.len() == raw.len() {
                true => new.extend_from_slice(&b[o..o + n]),
                false if !kept.is_empty() => new.extend(archive_block_with(&kept, ctx.keys.as_deref())),
                false => {}
            }
            o += n;
        }
        // a damaged block and what follows stay as they were: dropping them would lose other memories' versions
        new.extend_from_slice(&b[o.min(b.len())..]);
        if changed {
            out.push((format!("archive/a{no:08x}.vv"), new));
            // a stub a crash left beside the hot file still names a copy holding them
            if is_cold || crate::cold::has_stub(root, no) {
                cold.push(no);
            }
        }
    }
    Ok((out, cold))
}

#[cfg(test)]
mod switch_tests {
    use super::switch_clusters;
    use std::fs;

    /// From every state a crash can leave, redoing the switch ends with only the new clusters.
    #[test]
    fn the_switch_finishes_from_every_state() {
        for state in 0..4 {
            let root = std::env::temp_dir().join(format!("varvo-switch-{state}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            let (cur, next, old) = (root.join("clusters"), root.join("clusters.next"), root.join("clusters.old"));
            fs::create_dir_all(&cur).unwrap();
            fs::write(cur.join("a"), "old").unwrap();
            fs::create_dir_all(&next).unwrap();
            fs::write(next.join("b"), "new").unwrap();
            if state >= 1 {
                fs::rename(&cur, &old).unwrap(); // the old one moved aside
            }
            if state >= 2 {
                fs::rename(&next, &cur).unwrap(); // the new one in place
            }
            if state >= 3 {
                fs::remove_dir_all(&old).unwrap(); // done
            }
            switch_clusters(&root).unwrap();
            switch_clusters(&root).unwrap(); // and again: redo is safe to repeat
            assert_eq!(fs::read_to_string(cur.join("b")).unwrap(), "new", "state {state}");
            assert!(!cur.join("a").exists() && !next.exists() && !old.exists(), "state {state}");
            fs::remove_dir_all(&root).unwrap();
        }
    }
}
