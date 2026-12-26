//! Snapshots (SPEC "Snapshot"): a consistent point taken in one short pause, then an
//! incremental copy of the store's source of truth into a folder that is itself a store.

use crate::os_io::{atomic_replace, durable_sync, sync_dir, uncached};
use crate::store::{hex16, now_micros, Store};
use crate::Error;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

type Result<T, E = Error> = std::result::Result<T, E>;

/// What a snapshot did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SnapshotReport {
    /// Files in the snapshot.
    pub files: usize,
    /// Of those, copied whole (new or changed) and extended (only their new bytes).
    pub copied: usize,
    pub extended: usize,
    pub bytes_written: u64,
    /// Files removed from the snapshot because the store no longer has them.
    pub removed: usize,
}

/// One file of the snapshot: its length and the source file's identity when it was taken.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
struct Taken {
    len: u64,
    ino: u64,
    /// CRC32C of the last bytes up to `len` (at most 4096): ext4 hands a replaced file its old inode back.
    #[serde(default)]
    tail: u32,
}

fn tail(f: &File, len: u64) -> std::io::Result<u32> {
    let from = len.saturating_sub(4096);
    let mut b = vec![0u8; (len - from) as usize];
    f.read_exact_at(&mut b, from)?;
    Ok(crc32c::crc32c(&b))
}

fn listing_crc(files: &BTreeMap<String, Taken>) -> u32 {
    crc32c::crc32c(serde_json::to_string(files).unwrap().as_bytes()) // a BTreeMap serializes sorted
}

/// The previous `SNAPSHOT` of `dir`: its store id and files; `None` if missing or damaged.
fn previous(dir: &Path) -> Option<(String, BTreeMap<String, Taken>)> {
    let v: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("SNAPSHOT")).ok()?).ok()?;
    let files: BTreeMap<String, Taken> = serde_json::from_value(v.get("files")?.clone()).ok()?;
    (v.get("crc32c")?.as_u64()? == listing_crc(&files) as u64).then_some(())?;
    Some((v.get("store_id")?.as_str()?.to_owned(), files))
}

/// The files a snapshot holds, relative to the store folder (SPEC "Snapshot").
fn listed(root: &Path) -> Result<Vec<String>> {
    let mut out: Vec<String> = ["MANIFEST", "MANIFEST.bak", "focus.vv", "clock.vv", "purge.vv"].iter().filter(|f| root.join(f).exists()).map(|f| f.to_string()).collect();
    for (dir, prefix) in [("clusters", None), ("archive", Some('a'))] {
        let Ok(rd) = fs::read_dir(root.join(dir)) else { continue };
        for e in rd {
            let p = e?.path();
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            match prefix {
                Some(c) if name.starts_with(c) && (name.ends_with(".vv") || name.ends_with(".cold")) => out.push(format!("{dir}/{name}")),
                None if p.is_dir() => {
                    for s in fs::read_dir(&p)? {
                        let n = s?.file_name().to_string_lossy().into_owned();
                        if n.starts_with('s') && n.ends_with(".vv") {
                            out.push(format!("{dir}/{name}/{n}"));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Copies `len - from` bytes of `src` from `from` into `dst` at `from`, a megabyte at a time,
/// without filling the page cache.
fn copy_range(src: &File, dst: &File, from: u64, len: u64) -> Result<u64> {
    let mut buf = vec![0u8; 1 << 20];
    let mut at = from;
    while at < len {
        let n = ((len - at) as usize).min(buf.len());
        src.read_exact_at(&mut buf[..n], at)?;
        dst.write_all_at(&buf[..n], at)?;
        at += n as u64;
    }
    Ok(len - from)
}

impl Store {
    /// Takes a snapshot into `target`, a folder that becomes a store of its own (SPEC
    /// "Snapshot"): consistent at one point, copying only what changed since the last snapshot
    /// into the same folder. Writes go on meanwhile; maintenance waits until it is done.
    pub fn snapshot(&self, target: &Path) -> Result<SnapshotReport> {
        if !self.is_owner() {
            return Err(Error::Guest);
        }
        let root = &self.inner.root;
        // the folders a store has, empty where no listed file goes, and owner-only like the store
        for d in ["", "clusters", "archive", "journal", "tmp", "inbox"] {
            fs::create_dir_all(target.join(d))?;
        }
        fs::set_permissions(target, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
        let (root_c, target_c) = (fs::canonicalize(root)?, fs::canonicalize(target)?);
        if target_c.starts_with(&root_c) {
            return Err(Error::BadInput("a snapshot can't go inside the store"));
        }
        let store_id = hex16(&self.inner.ctx.store_id);
        let prev = previous(target);
        if prev.as_ref().is_some_and(|(id, _)| *id != store_id) {
            return Err(Error::BadInput("that folder holds a snapshot of another store"));
        }
        // the consistent point: every write durable, every inbox drained, then one pause to
        // measure; maintenance stays held off until the copy is done
        self.flush()?;
        crate::guest::drain_all(&self.inner, &self.shard_txs())?;
        let paused = self.pause();
        if self.inner.needs_recovery.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(Error::NeedsRecovery);
        }
        let mut now: BTreeMap<String, Taken> = BTreeMap::new();
        for f in listed(root)? {
            let m = fs::metadata(root.join(&f))?;
            now.insert(f, Taken { len: m.len(), ino: m.ino(), tail: 0 });
        }
        let crate::store::Paused(resume, _maintenance) = paused;
        drop(resume); // the writers run again; `_maintenance` keeps sleep's steps out until the end

        let before = prev.map(|p| p.1).unwrap_or_default();
        let mut report = SnapshotReport { files: now.len(), ..Default::default() };
        let mut dirs: Vec<PathBuf> = vec![target.to_owned()];
        for (f, t) in now.iter_mut() {
            let (src_path, dst_path) = (root.join(f), target.join(f));
            let parent = dst_path.parent().unwrap().to_owned();
            if !dirs.contains(&parent) {
                fs::create_dir_all(&parent)?;
                dirs.push(parent.clone());
            }
            let src = File::open(&src_path)?;
            let _ = uncached(&src);
            // the bytes up to `t.len` don't change while maintenance is held off
            t.tail = tail(&src, t.len)?;
            let have = fs::metadata(&dst_path).map(|m| m.len()).ok();
            match before.get(f) {
                // the same file, grown or not: only its new bytes
                Some(b) if b.ino == t.ino && b.len <= t.len && have == Some(b.len) && tail(&src, b.len)? == b.tail => {
                    if t.len > b.len {
                        let dst = OpenOptions::new().write(true).open(&dst_path)?;
                        report.bytes_written += copy_range(&src, &dst, b.len, t.len)?;
                        durable_sync(&dst)?;
                        report.extended += 1;
                    }
                }
                _ => {
                    let tmp = parent.join(format!(".{}.tmp", dst_path.file_name().unwrap().to_string_lossy()));
                    let dst = File::create(&tmp)?;
                    report.bytes_written += copy_range(&src, &dst, 0, t.len)?;
                    dst.set_len(t.len)?;
                    durable_sync(&dst)?;
                    fs::rename(&tmp, &dst_path)?;
                    report.copied += 1;
                }
            }
        }
        for f in before.keys().filter(|f| !now.contains_key(*f)) {
            if fs::remove_file(target.join(f)).is_ok() {
                report.removed += 1;
            }
        }
        for d in &dirs {
            sync_dir(d)?;
        }
        // last, so an interrupted snapshot leaves the previous listing, which no longer matches
        let v = serde_json::json!({"store_id": store_id, "taken_at": now_micros(), "files": now, "crc32c": listing_crc(&now)});
        atomic_replace(target, &target.join("SNAPSHOT"), v.to_string().as_bytes())?;
        Ok(report)
    }
}
