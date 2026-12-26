//! Turning encryption on for an existing store (SPEC "Encryption at rest", Turning it on): a copy
//! into a new folder, every record and archive block sealed, checked by reopening it.

use crate::format::*;
use crate::os_io::{durable_sync, sync_dir};
use crate::store::Store;
use crate::{Error, Manifest};
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;
use std::sync::Arc;

type Result<T, E = Error> = std::result::Result<T, E>;

/// What an encrypting copy did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EncryptReport {
    /// Live memories, the same in both stores.
    pub memories: usize,
    pub segments: usize,
    pub records: usize,
    pub archive_blocks: usize,
    /// Damaged stretches of the plain store's segments, not copied (the plain store keeps them).
    pub damaged_skipped: usize,
}

fn write_durably(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = File::create(path)?;
    f.write_all(bytes)?;
    durable_sync(&f)?;
    Ok(())
}

impl Store {
    /// Copies the plain store at `src` into `dst`, a new or empty folder, as an encrypted store
    /// that `key` opens (SPEC "Encryption at rest", Turning it on). Ids and versions don't change;
    /// `src` is left as it was, and nothing else may open it meanwhile (`Locked` otherwise). The
    /// new store is opened once, which rebuilds its caches, and must hold as many memories.
    /// After a crash, delete `dst` and run it again.
    pub fn encrypt_into(src: &Path, dst: &Path, key: crate::Key) -> Result<EncryptReport> {
        // the owner's open and close run recovery and drain every inbox: the source of truth is
        // then the segments, the archive, MANIFEST, focus and clock alone
        let s = Store::open(src)?;
        let memories = s.memories()?.len();
        s.close()?;
        let _lock = crate::store::owner_lock(src)?.ok_or(Error::Locked)?;
        let mut m = Manifest::load(src).map_err(Error::Manifest)?;
        if m.encryption.is_some() {
            return Err(Error::BadInput("that store is already encrypted"));
        }
        if dst.exists() && fs::read_dir(dst)?.next().is_some() {
            return Err(Error::Exists);
        }
        let (keys, enc) = crate::crypto::Keys::create(m.store_id(), &key.secret(), key.kdf()).map_err(|e| Error::Manifest(format!("encryption: {e:?}")))?;
        keys.pages.set_cap((m.recall.decrypted_pages_mb as usize).saturating_mul(1 << 20));
        (m.encryption, m.format_minor) = (Some(enc), m.format_minor.max(2));
        let (spec, max) = (m.embed_spec(), m.segments.max_record_bytes as usize);
        fs::DirBuilder::new().recursive(true).mode(0o700).create(dst)?;
        for d in ["clusters", "archive", "journal", "tmp", "inbox"] {
            fs::create_dir_all(dst.join(d))?;
        }
        let mut r = EncryptReport { memories, ..Default::default() };

        let mut clusters: Vec<_> = fs::read_dir(src.join("clusters"))?.collect::<Result<_, _>>()?;
        clusters.sort_by_key(|e| e.file_name());
        for c in clusters.iter().filter(|c| c.path().is_dir()) {
            let to = dst.join("clusters").join(c.file_name());
            fs::create_dir(&to)?;
            let mut segs: Vec<_> = fs::read_dir(c.path())?.collect::<Result<_, _>>()?;
            segs.sort_by_key(|e| e.file_name());
            for seg in segs.iter().filter(|e| e.file_name().to_string_lossy().starts_with('s') && e.file_name().to_string_lossy().ends_with(".vv")) {
                let b = crate::os_io::read_once(&seg.path())?;
                let h = SegmentHeader::decode(&b)?;
                let scan = scan_segment(&b, spec, max)?; // checks every record before any is copied
                let mut out = SegmentHeader { common: CommonHeader { flags: FLAG_ENCRYPTED, ..h.common }, ..h }.encode().to_vec();
                for (off, _) in &scan.records {
                    let o = *off as usize;
                    let len = frame(&b[o..], max).ok_or(FormatError::BadChecksum)?;
                    out.extend(keys.seal_record(&b[o..o + len]));
                }
                let sealed = b.len() >= SEGMENT_HEADER_LEN + SEAL_LEN && SealFooter::decode(&b[b.len() - SEAL_LEN..]).is_some_and(|f| f.records_bytes == (b.len() - SEGMENT_HEADER_LEN - SEAL_LEN) as u64);
                if sealed {
                    let f = SealFooter::decode(&b[b.len() - SEAL_LEN..]).unwrap();
                    out.extend(SealFooter { record_count: scan.records.len() as u32, records_bytes: (out.len() - SEGMENT_HEADER_LEN) as u64, sealed_at: f.sealed_at }.encode());
                }
                write_durably(&to.join(seg.file_name()), &out)?;
                (r.segments, r.records, r.damaged_skipped) = (r.segments + 1, r.records + scan.records.len(), r.damaged_skipped + scan.damaged.len());
            }
            sync_dir(&to)?;
        }

        let mut archives: Vec<_> = fs::read_dir(src.join("archive"))?.collect::<Result<_, _>>()?;
        if archives.iter().any(|e| e.file_name().to_string_lossy().ends_with(".cold")) {
            return Err(Error::BadInput("part of the archive is offloaded: fetch it back first (fetch_archive)"));
        }
        archives.sort_by_key(|e| e.file_name());
        for a in archives.iter().filter(|e| e.file_name().to_string_lossy().starts_with('a') && e.file_name().to_string_lossy().ends_with(".vv")) {
            let b = crate::os_io::read_once(&a.path())?;
            let h = CommonHeader::decode(&b)?;
            let mut out = CommonHeader { flags: FLAG_ENCRYPTED, ..h }.encode().to_vec();
            let mut o = COMMON_HEADER_LEN;
            while let Some((n, raw)) = b.get(o..).and_then(read_block) {
                out.extend(archive_block_with(&raw, Some(&keys)));
                (o, r.archive_blocks) = (o + n, r.archive_blocks + 1);
            }
            if o != b.len() {
                return Err(FormatError::Invalid("archive damaged after its last good block: restore it first").into());
            }
            write_durably(&dst.join("archive").join(a.file_name()), &out)?;
        }

        for f in ["focus.vv", "clock.vv", "purge.vv"] {
            if let Ok(plain) = fs::read(src.join(f)) {
                write_durably(&dst.join(f), &crate::cachefile::seal(&dst.join(f), plain, Some(&keys)))?;
            }
        }
        if src.join("meter").is_dir() {
            fs::create_dir_all(dst.join("meter"))?;
            for e in fs::read_dir(src.join("meter"))? {
                let e = e?;
                if e.path().is_file() && !e.file_name().to_string_lossy().starts_with('.') {
                    fs::copy(e.path(), dst.join("meter").join(e.file_name()))?;
                }
            }
        }
        for d in ["clusters", "archive", "journal", "tmp", "inbox"] {
            sync_dir(&dst.join(d))?;
        }
        m.save(dst)?; // last: a folder without MANIFEST is plainly unfinished
        sync_dir(dst)?;

        // a guest that wrote to the plain store during the copy would be lost from the new one
        if fs::read_dir(src.join("inbox"))?.next().is_some() {
            return Err(Error::BadInput("another program wrote to the store during the copy: delete the new folder and run it again"));
        }
        let n = Store::reopen(dst, Some(Arc::new(keys)))?;
        let got = n.memories()?.len();
        n.close()?;
        if got != memories {
            return Err(Error::Manifest(format!("the encrypted copy holds {got} memories, not {memories}: delete it and run again")));
        }
        Ok(r)
    }
}
