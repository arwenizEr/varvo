//! The only module that makes system calls that differ between macOS and Linux (CLAUDE.md, "Platform").

use std::fs::{self, File, TryLockError};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::path::Path;

fn check(r: libc::c_int) -> io::Result<()> {
    if r == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Forces a file's data to stable storage. On macOS plain fsync leaves it in the drive's cache.
/// Durable syncs so far in this process, for benchmarks that count them.
pub static SYNCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn durable_sync(f: &File) -> io::Result<()> {
    SYNCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_vendor = "apple")]
    return check(unsafe { libc::fcntl(f.as_raw_fd(), libc::F_FULLFSYNC) });
    #[cfg(not(target_vendor = "apple"))]
    return check(unsafe { libc::fdatasync(f.as_raw_fd()) });
}

/// `durable_sync` for several files at once. On macOS each is pushed to the drive (`fsync`), then
/// one F_FULLFSYNC asks the drive to flush all buffered data (fcntl(2)), so the files are as
/// durable as with one F_FULLFSYNC each, for one drive flush instead of one per file.
pub fn durable_sync_all(files: &[&File]) -> io::Result<()> {
    #[cfg(target_vendor = "apple")]
    {
        let Some((last, rest)) = files.split_last() else { return Ok(()) };
        for f in rest {
            check(unsafe { libc::fsync(f.as_raw_fd()) })?;
        }
        durable_sync(last)
    }
    #[cfg(not(target_vendor = "apple"))]
    files.iter().try_for_each(|f| durable_sync(f))
}

/// Plain fsync: on macOS it is not durable alone (`durable_sync_all` ends with a drive flush).
pub fn plain_fsync(f: &File) -> io::Result<()> {
    check(unsafe { libc::fsync(f.as_raw_fd()) })
}

/// Makes a folder's entries (creates, renames, deletes) durable.
pub fn sync_dir(path: &Path) -> io::Result<()> {
    let d = File::open(path)?;
    #[cfg(target_vendor = "apple")]
    return durable_sync(&d);
    #[cfg(not(target_vendor = "apple"))]
    return check(unsafe { libc::fsync(d.as_raw_fd()) });
}


/// Hint: don't keep this file in the page cache.
/// Reads a whole file for a one-time scan (sleep's maintenance, rebuilds) without leaving it in
/// the page cache, so the scan does not push out what recall keeps hot. On macOS the reads skip
/// the cache; on Linux the file's pages are dropped afterwards.
pub fn read_once(path: &Path) -> io::Result<Vec<u8>> {
    let f = File::open(path)?;
    #[cfg(target_vendor = "apple")]
    let _ = uncached(&f);
    let mut b = vec![0u8; f.metadata()?.len() as usize];
    std::os::unix::fs::FileExt::read_exact_at(&f, &mut b, 0)?;
    #[cfg(not(target_vendor = "apple"))]
    let _ = uncached(&f);
    Ok(b)
}

/// `read_once` of a file's first `head` bytes and of everything from `from` on; the bytes between
/// are left zero, never read (a segment whose start an index already covers).
pub fn read_once_tail(path: &Path, head: usize, from: u64) -> io::Result<Vec<u8>> {
    let f = File::open(path)?;
    #[cfg(target_vendor = "apple")]
    let _ = uncached(&f);
    let mut b = vec![0u8; f.metadata()?.len() as usize];
    let head = head.min(b.len());
    let from = (from as usize).clamp(head, b.len());
    std::os::unix::fs::FileExt::read_exact_at(&f, &mut b[..head], 0)?;
    std::os::unix::fs::FileExt::read_exact_at(&f, &mut b[from..], from as u64)?;
    #[cfg(not(target_vendor = "apple"))]
    let _ = uncached(&f);
    Ok(b)
}

pub fn uncached(f: &File) -> io::Result<()> {
    #[cfg(target_vendor = "apple")]
    return check(unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) });
    #[cfg(not(target_vendor = "apple"))]
    return fadvise(f, 0, 0, libc::POSIX_FADV_DONTNEED);
}

/// A hint that `len` bytes at `offset` will be read soon, so the OS starts reading them now:
/// several hinted reads then reach a cold disk together (`F_RDADVISE`, `POSIX_FADV_WILLNEED`).
/// Only a hint: an error changes nothing.
pub fn will_need(f: &File, offset: u64, len: u64) {
    #[cfg(target_vendor = "apple")]
    {
        let r = libc::radvisory { ra_offset: offset as libc::off_t, ra_count: len.min(i32::MAX as u64) as libc::c_int };
        let _ = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_RDADVISE, &r) };
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = fadvise(f, offset, len, libc::POSIX_FADV_WILLNEED);
}

#[cfg(not(target_vendor = "apple"))]
fn fadvise(f: &File, offset: u64, len: u64, advice: libc::c_int) -> io::Result<()> {
    match unsafe { libc::posix_fadvise(f.as_raw_fd(), offset as libc::off_t, len as libc::off_t, advice) } {
        0 => Ok(()),
        e => Err(io::Error::from_raw_os_error(e)),
    }
}

/// The free bytes an unprivileged program may still write on `path`'s filesystem, and its size.
pub fn space(path: &Path) -> io::Result<(u64, u64)> {
    let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    // macOS's statvfs counts blocks in 32 bits, too few for large disks: statfs there
    #[cfg(target_os = "macos")]
    unsafe {
        let mut s: libc::statfs = std::mem::zeroed();
        check(libc::statfs(c.as_ptr(), &mut s))?;
        Ok((s.f_bavail * s.f_bsize as u64, s.f_blocks * s.f_bsize as u64))
    }
    #[cfg(not(target_os = "macos"))]
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        check(libc::statvfs(c.as_ptr(), &mut s))?;
        Ok((s.f_bavail as u64 * s.f_frsize as u64, s.f_blocks as u64 * s.f_frsize as u64))
    }
}

/// Exclusive advisory lock (`flock` on Unix). `Ok(false)` if someone else holds it.
pub fn try_lock(f: &File) -> io::Result<bool> {
    match f.try_lock() {
        Ok(()) => Ok(true),
        Err(TryLockError::WouldBlock) => Ok(false),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

/// Write to `tmp_dir`, sync, rename over `final_path`, sync both folders.
pub fn atomic_replace(tmp_dir: &Path, final_path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_and_rename(tmp_dir, final_path, bytes, durable_sync)?;
    sync_dir(tmp_dir)?;
    sync_dir(final_path.parent().unwrap_or(Path::new(".")))
}

/// `atomic_replace` for a file a checksum guards, leaving the flush to the caller: the copy is
/// pushed to the drive (on macOS not yet durable) and renamed, and the caller later makes the
/// copies and both folders durable together with `durable_sync_all`.
pub fn replace_unflushed(tmp_dir: &Path, final_path: &Path, bytes: &[u8]) -> io::Result<()> {
    #[cfg(target_vendor = "apple")]
    return write_and_rename(tmp_dir, final_path, bytes, plain_fsync);
    #[cfg(not(target_vendor = "apple"))]
    return write_and_rename(tmp_dir, final_path, bytes, durable_sync);
}

fn write_and_rename(tmp_dir: &Path, final_path: &Path, bytes: &[u8], sync: fn(&File) -> io::Result<()>) -> io::Result<()> {
    let name = final_path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let rand: String = crate::format::new_id()[8..].iter().map(|b| format!("{b:02x}")).collect();
    let tmp = tmp_dir.join(format!("{name}.{rand}"));
    let written = File::create(&tmp).and_then(|mut f| {
        f.write_all(bytes)?;
        sync(&f)
    });
    if let Err(e) = written.and_then(|_| fs::rename(&tmp, final_path)) {
        let _ = fs::remove_file(&tmp); // on a full disk a half-written copy would keep the space
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_failed_replace_leaves_no_temporary_copy() {
        let d = std::env::temp_dir().join(format!("varvo-replace-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        assert!(super::atomic_replace(&d, &d.join("missing-folder/file"), b"bytes").is_err());
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0, "the copy is removed");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
