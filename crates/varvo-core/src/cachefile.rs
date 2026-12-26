//! Cache files (SPEC "Encryption at rest", Caches): written whole, read in pieces at the offsets
//! of the plain layout, whether a file is stored plain or in encrypted pages. Every cache file
//! goes through here, so no layout code knows whether the store is encrypted.

use crate::crypto::{Keys, PageCipher, PAGE_PLAIN, PAGE_STORED};
use crate::format::{crc, FLAG_ENCRYPTED};
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

const HEAD: usize = crate::format::COMMON_HEADER_LEN;
const BODY: u64 = HEAD as u64 + 16; // the header, then the salt
const TAG: u64 = (PAGE_STORED - PAGE_PLAIN) as u64;

/// The file's path relative to the store, which its page key is derived from: cache files are
/// in the store's folder or in a cluster's.
fn rel(path: &Path) -> String {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    match path.parent().filter(|p| p.parent().and_then(|g| g.file_name()).is_some_and(|g| g == "clusters")) {
        Some(c) => format!("clusters/{}/{name}", c.file_name().unwrap_or_default().to_string_lossy()),
        None => name.into_owned(),
    }
}

fn bad(why: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

/// `h` with the encrypted bit set or cleared and the common header's CRC made right again; the
/// layout's own checksums then see the plain bytes.
fn with_flag(h: &[u8], on: bool) -> [u8; HEAD] {
    let mut b: [u8; HEAD] = h.try_into().unwrap();
    b[13] = if on { b[13] | FLAG_ENCRYPTED } else { b[13] & !FLAG_ENCRYPTED };
    let c = crc(&[&b[..32]]);
    b[32..36].copy_from_slice(&c.to_le_bytes());
    b
}

/// The bytes to write for the plain file `plain` at `path`: itself, or sealed in pages.
pub(crate) fn seal(path: &Path, plain: Vec<u8>, keys: Option<&Keys>) -> Vec<u8> {
    match keys {
        Some(k) if plain.len() >= HEAD => {
            let mut b = plain;
            let h = with_flag(&b[..HEAD], true);
            b[..HEAD].copy_from_slice(&h);
            k.page_key(&rel(path)).seal_file(&b)
        }
        _ => plain,
    }
}

/// The plain bytes of the stored file `stored`, read from `path`.
pub(crate) fn unseal(path: &Path, stored: Vec<u8>, keys: Option<&Keys>) -> io::Result<Vec<u8>> {
    if stored.len() < HEAD || stored[13] & FLAG_ENCRYPTED == 0 {
        if keys.is_some() {
            // a plain cache in an encrypted store was put there without the key: rebuilt instead
            return Err(bad("a plain cache file in an encrypted store"));
        }
        return Ok(stored); // a plain file: the layout's own checks judge it
    }
    let k = keys.ok_or_else(|| bad("an encrypted cache file needs the store's key"))?;
    let mut b = k.page_key(&rel(path)).open_file(&stored).map_err(|_| bad("encrypted cache file damaged or forged"))?;
    b[..HEAD].copy_from_slice(&with_flag(&stored[..HEAD], false));
    Ok(b)
}

/// The whole plain file at `path`, read without filling the page cache (`os_io::read_once`).
pub(crate) fn read_once(path: &Path, keys: Option<&Keys>) -> io::Result<Vec<u8>> {
    unseal(path, crate::os_io::read_once(path)?, keys)
}

/// The whole plain file at `path`.
pub(crate) fn read(path: &Path, keys: Option<&Keys>) -> io::Result<Vec<u8>> {
    unseal(path, std::fs::read(path)?, keys)
}

type PageId = ([u8; 16], u64);

/// An encrypted store's decrypted cache pages, at most `cap` bytes. Eviction is CLOCK, close to
/// least recently used: a hit only marks its page under a read lock, so recall's threads don't
/// queue for each page. A page is known by its file's salt and its number: a file written again
/// has a new salt, so an old version's page is never served, and pages of files gone age out.
#[derive(Default)]
pub(crate) struct Pages {
    cap: AtomicUsize,
    held: RwLock<Held>,
}

struct Slot {
    page: Arc<[u8]>,
    used: AtomicBool,
}

#[derive(Default)]
struct Held {
    pages: HashMap<PageId, Slot>,
    ring: Vec<PageId>,
    hand: usize,
    bytes: usize,
}

impl Pages {
    pub(crate) fn set_cap(&self, bytes: usize) {
        self.cap.store(bytes, Ordering::Relaxed);
    }

    fn get(&self, id: &PageId) -> Option<Arc<[u8]>> {
        let h = self.held.read().unwrap();
        let s = h.pages.get(id)?;
        s.used.store(true, Ordering::Relaxed);
        Some(s.page.clone())
    }

    fn put(&self, id: PageId, page: Arc<[u8]>) {
        let cap = self.cap.load(Ordering::Relaxed);
        if page.len() > cap {
            return;
        }
        let mut h = self.held.write().unwrap();
        h.bytes += page.len();
        match h.pages.insert(id, Slot { page, used: AtomicBool::new(false) }) {
            Some(old) => h.bytes -= old.page.len(),
            None => h.ring.push(id),
        }
        while h.bytes > cap && !h.ring.is_empty() {
            let at = h.hand % h.ring.len();
            let victim = h.ring[at];
            if h.pages[&victim].used.swap(false, Ordering::Relaxed) {
                h.hand = at + 1; // used since the hand last passed: a second chance
                continue;
            }
            let gone = h.pages.remove(&victim).unwrap();
            h.bytes -= gone.page.len();
            h.ring.swap_remove(at);
            h.hand = at;
        }
    }
}

/// An open cache file, read at plain offsets.
pub(crate) struct CacheFile {
    file: File,
    /// An encrypted file's page cipher, salt, plain header, plain length, stored length, and the
    /// store's decrypted pages.
    sealed: Option<(PageCipher, [u8; 16], [u8; HEAD], u64, u64, Arc<Pages>)>,
}

impl CacheFile {
    /// Without keys, only the open: a plain store reads its files as before, at no extra cost.
    pub(crate) fn open(path: &Path, keys: Option<&Keys>) -> io::Result<CacheFile> {
        let file = File::open(path)?;
        let Some(k) = keys else { return Ok(CacheFile { file, sealed: None }) };
        let stored = file.metadata()?.len();
        let mut h = [0u8; HEAD];
        if stored < HEAD as u64 {
            return Err(bad("a cache file too short to be encrypted"));
        }
        file.read_exact_at(&mut h, 0)?;
        if h[13] & FLAG_ENCRYPTED == 0 {
            // a plain cache in an encrypted store was put there without the key: rebuilt instead
            return Err(bad("a plain cache file in an encrypted store"));
        }
        let mut salt = [0u8; 16];
        file.read_exact_at(&mut salt, HEAD as u64).map_err(|_| bad("encrypted cache file too short"))?;
        let pages = (stored - BODY).div_ceil(PAGE_STORED as u64);
        if (stored - BODY) % PAGE_STORED as u64 != 0 && (stored - BODY) % PAGE_STORED as u64 <= TAG {
            return Err(bad("encrypted cache file torn"));
        }
        let len = stored - 16 - pages * TAG;
        Ok(CacheFile { file, sealed: Some((k.page_key(&rel(path)), salt, with_flag(&h, false), len, stored, k.pages.clone())) })
    }

    /// The plain file's length.
    pub(crate) fn len(&self) -> io::Result<u64> {
        match &self.sealed {
            Some((_, _, _, len, ..)) => Ok(*len),
            None => Ok(self.file.metadata()?.len()),
        }
    }

    pub(crate) fn read_exact_at(&self, b: &mut [u8], at: u64) -> io::Result<()> {
        let Some((cipher, salt, head, len, stored, cache)) = &self.sealed else { return self.file.read_exact_at(b, at) };
        if at + b.len() as u64 > *len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let n = (HEAD as u64).saturating_sub(at).min(b.len() as u64) as usize;
        if n > 0 {
            b[..n].copy_from_slice(&head[at as usize..at as usize + n]);
        }
        if n == b.len() {
            return Ok(());
        }
        let (at, rest) = (at + n as u64 - HEAD as u64, &mut b[n..]);
        let (first, last) = (at / PAGE_PLAIN as u64, (at + rest.len() as u64 - 1) / PAGE_PLAIN as u64);
        let forged = || bad("encrypted cache file damaged or forged");
        // each page's part of the range goes straight into `rest`
        let mut place = |p: u64, page: &[u8]| -> io::Result<()> {
            let start = p * PAGE_PLAIN as u64;
            let (from, to) = (at.max(start), (at + rest.len() as u64).min(start + PAGE_PLAIN as u64));
            let src = page.get((from - start) as usize..(to - start) as usize).ok_or_else(forged)?;
            rest[(from - at) as usize..(to - at) as usize].copy_from_slice(src);
            Ok(())
        };
        let mut p = first;
        while p <= last {
            if let Some(page) = cache.get(&(*salt, p)) {
                place(p, &page)?;
                p += 1;
                continue;
            }
            // the run of pages not held, in one read
            let mut q = p;
            while q < last && cache.get(&(*salt, q + 1)).is_none() {
                q += 1;
            }
            let from = BODY + p * PAGE_STORED as u64;
            let mut raw = vec![0u8; (((q - p + 1) * PAGE_STORED as u64).min(stored.saturating_sub(from))) as usize]; // the last page is shorter
            self.file.read_exact_at(&mut raw, from)?;
            for (i, s) in raw.chunks(PAGE_STORED).enumerate() {
                let page: Arc<[u8]> = cipher.open_page(salt, p + i as u64, s).map_err(|_| forged())?.into();
                place(p + i as u64, &page)?;
                cache.put((*salt, p + i as u64), page);
            }
            p = q + 1;
        }
        Ok(())
    }
}

/// A `CacheFile` read in order from its start, for checks that stream a file through a buffer.
pub(crate) struct Stream<'a>(pub(crate) &'a CacheFile, pub(crate) u64, pub(crate) u64);

impl io::Read for Stream<'_> {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        let n = (self.2.saturating_sub(self.1) as usize).min(b.len());
        self.0.read_exact_at(&mut b[..n], self.1)?;
        self.1 += n as u64;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{file_type, CommonHeader};

    #[test]
    fn the_page_cache_keeps_to_its_cap_and_spares_pages_in_use() {
        let c = Pages::default();
        c.set_cap(3 * 100);
        let page = |b: u8| -> Arc<[u8]> { vec![b; 100].into() };
        for i in 0..3 {
            c.put(([0; 16], i), page(i as u8));
        }
        assert!(c.get(&([0; 16], 0)).is_some()); // used: spared once
        c.put(([0; 16], 3), page(3));
        assert!(c.get(&([0; 16], 0)).is_some() && c.get(&([0; 16], 1)).is_none(), "the unused one goes");
        assert_eq!(c.held.read().unwrap().bytes, 300);
        for i in 4..40 {
            c.put(([1; 16], i), page(1));
        }
        assert!(c.held.read().unwrap().bytes <= 300, "never over the cap");
        assert!(c.get(&([9; 16], 0)).is_none(), "another salt, another file");
        c.set_cap(0);
        c.put(([2; 16], 0), page(2));
        assert!(c.get(&([2; 16], 0)).is_none(), "a cap of 0 keeps none");
    }

    #[test]
    fn every_plain_range_reads_back_from_pages_and_a_flip_is_caught() {
        let dir = std::env::temp_dir().join(format!("varvo-cachefile-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("clusters/c00000002")).unwrap();
        let store = [3u8; 16];
        let (keys, _) = Keys::create(store, &crate::crypto::Secret::External(&[9; 32]), crate::crypto::Kdf::External { key_id: "t".into() }).unwrap();
        assert_eq!(rel(&dir.join("clusters/c00000002/cache.vv")), "clusters/c00000002/cache.vv");
        assert_eq!(rel(&dir.join("words.vv")), "words.vv");
        for size in [40, 41, 40 + PAGE_PLAIN, 40 + PAGE_PLAIN + 1, 3 * PAGE_PLAIN + 7] {
            let path = dir.join("clusters/c00000002/cache.vv");
            let mut plain = CommonHeader::new(file_type::SEGMENT, store).encode().to_vec();
            plain.extend((plain.len()..size).map(|i| (i * 31 % 251) as u8));
            std::fs::write(&path, seal(&path, plain.clone(), Some(&keys))).unwrap();
            assert_eq!(read(&path, Some(&keys)).unwrap(), plain, "whole, {size}");
            assert!(read(&path, None).is_err(), "no key, no bytes");
            let f = CacheFile::open(&path, Some(&keys)).unwrap();
            assert_eq!(f.len().unwrap(), size as u64);
            for (at, n) in [(0, size.min(70)), (30, (size - 30).min(20)), (size - 1, 1), (39, 1), (40, 0)] {
                let mut b = vec![0u8; n];
                f.read_exact_at(&mut b, at as u64).unwrap();
                assert_eq!(b, plain[at..at + n], "{size}: {at}+{n}");
            }
            if size >= 40 + PAGE_PLAIN + 4 {
                let mut b = vec![0u8; 8];
                f.read_exact_at(&mut b, (40 + PAGE_PLAIN - 4) as u64).unwrap(); // across a page boundary
                assert_eq!(b, plain[40 + PAGE_PLAIN - 4..40 + PAGE_PLAIN + 4]);
            }
            assert!(f.read_exact_at(&mut [0u8; 2], size as u64 - 1).is_err(), "past the end");
            keys.pages.set_cap(1 << 20); // the same reads again, now from and into the decrypted pages
            for _ in 0..2 {
                let f = CacheFile::open(&path, Some(&keys)).unwrap();
                let mut b = vec![0u8; size - 40];
                f.read_exact_at(&mut b, 40).unwrap();
                assert_eq!(b, plain[40..]);
            }
            keys.pages.set_cap(0);
            let mut d = std::fs::read(&path).unwrap();
            if d.len() > 60 {
                d[60] ^= 1;
                std::fs::write(&path, &d).unwrap();
                assert!(read(&path, Some(&keys)).is_err());
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
