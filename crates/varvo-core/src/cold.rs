//! The cold archive (SPEC "Cold archive"): archive files other than the newest kept elsewhere,
//! a stub left in their place, and read back on demand through the program's [`ColdArchive`].

use crate::format::crc;
use crate::os_io::{atomic_replace, durable_sync, read_once, sync_dir};
use crate::store::{Ctx, Store};
use crate::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Result<T, E = Error> = std::result::Result<T, E>;

/// Where offloaded archive files go, given by the program that opens the store. `location` is
/// whatever `put` returned, kept in the stub.
pub trait ColdArchive: Send + Sync {
    /// Keeps `bytes`, an archive file named `name` (`aNNNNNNNN.vv`); returns where they are.
    fn put(&self, name: &str, bytes: &[u8]) -> io::Result<String>;
    /// The bytes at a location `put` returned.
    fn get(&self, location: &str) -> io::Result<Vec<u8>>;
    /// Removes them; a location already gone is not an error.
    fn remove(&self, location: &str) -> io::Result<()>;
}

static DEFAULT: std::sync::RwLock<Option<Arc<dyn ColdArchive>>> = std::sync::RwLock::new(None);

/// The cold archive every store this process opens from now on starts with: open may need one
/// already, to rebuild a locator from the records. [`Store::set_cold_archive`] overrides it per
/// store. `None` stops giving one.
pub fn set_default(cold: Option<Arc<dyn ColdArchive>>) {
    *DEFAULT.write().unwrap() = cold;
}

pub(crate) fn default() -> Option<Arc<dyn ColdArchive>> {
    DEFAULT.read().unwrap().clone()
}

/// A cold archive in a local folder (another disk, a network mount), one folder per store.
/// Locations are the files' absolute paths, so `get` and `remove` work from any folder.
pub struct ColdFolder(pub PathBuf);

impl ColdArchive for ColdFolder {
    fn put(&self, name: &str, bytes: &[u8]) -> io::Result<String> {
        fs::create_dir_all(&self.0)?;
        let path = fs::canonicalize(&self.0)?.join(name);
        let f = fs::File::create(&path)?;
        std::io::Write::write_all(&mut &f, bytes)?;
        durable_sync(&f)?;
        sync_dir(path.parent().unwrap())?;
        Ok(path.to_string_lossy().into_owned())
    }
    fn get(&self, location: &str) -> io::Result<Vec<u8>> {
        fs::read(location)
    }
    fn remove(&self, location: &str) -> io::Result<()> {
        match fs::remove_file(location) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

/// What offloading or fetching back did: how many archive files, and their bytes.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ColdReport {
    pub files: usize,
    pub bytes: u64,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Stub {
    file: String,
    len: u64,
    crc32c: u32,
    location: String,
}

fn hot(root: &Path, no: u32) -> PathBuf {
    root.join(format!("archive/a{no:08x}.vv"))
}
fn stub_path(root: &Path, no: u32) -> PathBuf {
    root.join(format!("archive/a{no:08x}.cold"))
}
/// A cold file fetched this session, kept until the next open cleans `tmp/`.
fn fetched(root: &Path, no: u32) -> PathBuf {
    root.join(format!("tmp/cold.a{no:08x}.vv"))
}

fn read_stub(root: &Path, no: u32) -> Result<Stub> {
    read_stub_at(&stub_path(root, no), no)
}

/// A stub's file name, length and location, if it is whole: for `varvo verify`.
pub fn stub_info(path: &Path) -> Result<(String, u64, String)> {
    let no = path.file_name().and_then(|n| crate::store::parse_name(&n.to_string_lossy(), "a", ".cold")).ok_or(Error::BadInput("not a stub's name"))?;
    let s = read_stub_at(path, no)?;
    if s.file != format!("a{no:08x}.vv") {
        return Err(Error::Cold(format!("a{no:08x}.cold names another file, {}", s.file)));
    }
    Ok((s.file, s.len, s.location))
}

fn read_stub_at(path: &Path, no: u32) -> Result<Stub> {
    let b = fs::read(path)?;
    let mut v: serde_json::Value = serde_json::from_slice(&b).map_err(|_| Error::Cold(format!("a{no:08x}.cold is not a stub")))?;
    let want = v.as_object_mut().and_then(|o| o.remove("checksum")).and_then(|c| c.as_u64());
    if want != Some(crc(&[v.to_string().as_bytes()]) as u64) {
        return Err(Error::Cold(format!("a{no:08x}.cold fails its checksum")));
    }
    serde_json::from_value(v).map_err(|_| Error::Cold(format!("a{no:08x}.cold is not a stub")))
}

fn write_stub(root: &Path, no: u32, s: &Stub) -> Result<()> {
    let mut v = serde_json::to_value(s).unwrap();
    let sum = crc(&[v.to_string().as_bytes()]);
    v["checksum"] = sum.into();
    Ok(atomic_replace(&root.join("tmp"), &stub_path(root, no), v.to_string().as_bytes())?)
}

/// Every archive file's number, hot or cold, in order.
pub(crate) fn numbers(root: &Path) -> Result<Vec<u32>> {
    let mut v = Vec::new();
    for e in fs::read_dir(root.join("archive"))? {
        let name = e?.file_name();
        let name = name.to_string_lossy();
        if let Some(n) = crate::store::parse_name(&name, "a", ".vv").or_else(|| crate::store::parse_name(&name, "a", ".cold")) {
            v.push(n);
        }
    }
    v.sort();
    v.dedup();
    Ok(v)
}

/// True if archive file `no` is offloaded (a stub, and no file beside it).
pub(crate) fn has_stub(root: &Path, no: u32) -> bool {
    stub_path(root, no).exists()
}

pub(crate) fn is_cold(root: &Path, no: u32) -> bool {
    !hot(root, no).exists() && stub_path(root, no).exists()
}

/// The length a cold file had, from its stub.
pub(crate) fn cold_len(root: &Path, no: u32) -> Result<u64> {
    Ok(read_stub(root, no)?.len)
}

fn get_checked(cold: &dyn ColdArchive, s: &Stub) -> Result<Vec<u8>> {
    let b = cold.get(&s.location).map_err(|e| Error::Cold(format!("{} at {}: {e}", s.file, s.location)))?;
    if b.len() as u64 != s.len || crc(&[&b]) != s.crc32c {
        return Err(Error::Cold(format!("{} at {} is not the file that was offloaded (length or checksum)", s.file, s.location)));
    }
    Ok(b)
}

/// The path to read archive file `no` from: the file, or for a cold one a checked copy fetched
/// into `tmp/` through the store's cold archive. Without one, an error that names the file.
pub(crate) fn path(root: &Path, no: u32, ctx: &Ctx) -> Result<PathBuf> {
    let p = hot(root, no);
    if p.exists() || !stub_path(root, no).exists() {
        return Ok(p); // a missing file errors where it is opened, as before
    }
    let f = fetched(root, no);
    if f.exists() {
        return Ok(f);
    }
    let s = read_stub(root, no)?;
    let Some(cold) = ctx.cold.read().unwrap().clone() else {
        return Err(Error::Cold(format!("archive file {} is offloaded to {}, and no cold archive is set to fetch it", s.file, s.location)));
    };
    atomic_replace(&root.join("tmp"), &f, &get_checked(&*cold, &s)?)?;
    Ok(f)
}

/// After a purge rewrote cold file `no` in place: its copy and stub go, and the fetched copy.
pub(crate) fn purged(root: &Path, no: u32, ctx: &Ctx) -> Result<()> {
    let _ = fs::remove_file(fetched(root, no));
    let s = read_stub(root, no)?;
    let cold = ctx.cold.read().unwrap().clone().ok_or_else(|| Error::Cold(format!("{} at {} must be removed, and no cold archive is set", s.file, s.location)))?;
    cold.remove(&s.location)?;
    fs::remove_file(stub_path(root, no))?;
    Ok(sync_dir(&root.join("archive"))?)
}

impl Store {
    /// Gives the store a cold archive: offloaded archive files are fetched through it when read,
    /// and [`Store::offload_archive`] puts files there. The owner also clears stubs a crash left
    /// stale (the file came back), removing their copies.
    pub fn set_cold_archive(&self, cold: Arc<dyn ColdArchive>) -> Result<()> {
        *self.inner.ctx.cold.write().unwrap() = Some(cold.clone());
        if !self.is_owner() {
            return Ok(());
        }
        let _one = self.inner.maintaining.lock().unwrap();
        let root = &self.inner.root;
        for no in numbers(root)? {
            if hot(root, no).exists() && stub_path(root, no).exists() {
                cold.remove(&read_stub(root, no)?.location)?;
                fs::remove_file(stub_path(root, no))?;
            }
        }
        Ok(sync_dir(&root.join("archive"))?)
    }

    /// Offloads every archive file but the newest to the cold archive: each is put there, read
    /// back and checked, then a stub replaces it.
    pub fn offload_archive(&self) -> Result<ColdReport> {
        if !self.is_owner() {
            return Err(Error::Guest);
        }
        let cold = self.inner.ctx.cold.read().unwrap().clone().ok_or(Error::BadInput("set a cold archive first"))?;
        let _one = self.inner.maintaining.lock().unwrap();
        let root = &self.inner.root;
        let all = numbers(root)?;
        let mut r = ColdReport::default();
        for &no in all.iter().rev().skip(1).rev().filter(|no| hot(root, **no).exists()) {
            let b = read_once(&hot(root, no))?;
            let name = format!("a{no:08x}.vv");
            let s = Stub { location: cold.put(&name, &b)?, file: name, len: b.len() as u64, crc32c: crc(&[&b]) };
            get_checked(&*cold, &s)?;
            write_stub(root, no, &s)?;
            fs::remove_file(hot(root, no))?;
            sync_dir(&root.join("archive"))?;
            (r.files, r.bytes) = (r.files + 1, r.bytes + s.len);
        }
        Ok(r)
    }

    /// Fetches every offloaded archive file back into the store, checked, and removes its copy
    /// and stub.
    pub fn fetch_archive(&self) -> Result<ColdReport> {
        if !self.is_owner() {
            return Err(Error::Guest);
        }
        let cold = self.inner.ctx.cold.read().unwrap().clone().ok_or(Error::BadInput("set a cold archive first"))?;
        let _one = self.inner.maintaining.lock().unwrap();
        let root = &self.inner.root;
        let mut r = ColdReport::default();
        for no in numbers(root)?.into_iter().filter(|no| stub_path(root, *no).exists()) {
            let s = read_stub(root, no)?;
            if !hot(root, no).exists() {
                let b = get_checked(&*cold, &s)?;
                atomic_replace(&root.join("tmp"), &hot(root, no), &b)?;
                (r.files, r.bytes) = (r.files + 1, r.bytes + s.len);
            }
            // the file is back, so the stub is stale: the copy goes first, then the stub
            cold.remove(&s.location)?;
            fs::remove_file(stub_path(root, no))?;
            let _ = fs::remove_file(fetched(root, no));
        }
        sync_dir(&root.join("archive"))?;
        Ok(r)
    }
}
