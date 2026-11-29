//! Copying a store in Silt's format, Varvo's first name, into Varvo's (SPEC "Migrating a Silt
//! store"): new magic and file names, `varvo.` labels, and the keys that can be computed again.

use crate::crypto::Keys;
use crate::format::*;
use crate::lookups::cache_key;
use crate::os_io::{durable_sync, sync_dir};
use crate::store::Store;
use crate::{Error, Manifest};
use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::path::Path;
use std::sync::Arc;

type Result<T, E = Error> = std::result::Result<T, E>;

/// What a migration did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MigrateReport {
    /// Live memories, the same in both stores.
    pub memories: usize,
    pub segments: usize,
    pub records: usize,
    pub archive_blocks: usize,
    /// Keyed facts and cached answers whose key was computed again under `varvo.`.
    pub keys_recomputed: usize,
}

fn write_durably(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = File::create(path)?;
    f.write_all(bytes)?;
    durable_sync(&f)?;
    Ok(())
}

/// `b` with Varvo's magic and its common header's CRC made right; `Err` if it isn't a Silt file
/// of this store.
fn remagic(mut b: Vec<u8>, store_id: Id) -> Result<Vec<u8>> {
    if b.len() < COMMON_HEADER_LEN || b[..8] != SILT_MAGIC || b[16..32] != store_id {
        return Err(FormatError::Invalid("not a file of this Silt store").into());
    }
    b[..8].copy_from_slice(&MAGIC);
    let c = crc(&[&b[..32]]);
    b[32..36].copy_from_slice(&c.to_le_bytes());
    Ok(b)
}

/// `remagic` for a segment, whose own header CRC covers the magic too.
fn remagic_segment(b: Vec<u8>, store_id: Id) -> Result<Vec<u8>> {
    let mut b = remagic(b, store_id)?;
    if b.len() < SEGMENT_HEADER_LEN {
        return Err(FormatError::Truncated.into());
    }
    let c = crc(&[&b[..56]]);
    b[56..60].copy_from_slice(&c.to_le_bytes());
    Ok(b)
}

/// The key a keyed fact or a cached answer holds under `varvo.`, if it holds one under `silt.`.
fn new_key(body: &Body) -> Option<[u8; 32]> {
    let old = body.cache_key?;
    if let Some(key) = body.keywords.iter().flatten().find_map(|t| t.strip_prefix("key:")) {
        if cache_key("silt.fact", key) == old {
            return Some(cache_key("varvo.fact", key));
        }
    }
    let p: serde_json::Value = serde_json::from_str(body.provenance.as_deref()?).ok()?;
    let (model, q) = (p["model"].as_str()?, p["question"].as_str()?);
    (p["derived"] == "answer" && crate::lookups::answer_key_labelled("silt", model, q) == old).then(|| crate::lookups::answer_key_labelled("varvo", model, q))
}

impl Store {
    /// Copies the store at `src`, in Silt's format, into `dst`, a new or empty folder, in Varvo's
    /// (SPEC "Migrating a Silt store"). An encrypted store needs its `key`, which opens the copy
    /// too. Ids and versions don't change, and `src` is left as it was. The copy is opened once,
    /// which rebuilds its caches, and must hold as many memories. After a crash, delete `dst` and
    /// run it again.
    pub fn migrate(src: &Path, dst: &Path, key: Option<crate::Key>) -> Result<MigrateReport> {
        let _lock = crate::store::owner_lock(src)?.ok_or(Error::Locked)?;
        let read = |n: &str| fs::read(src.join(n)).map_err(|e| e.to_string()).and_then(|b| Manifest::from_silt_bytes(&b));
        let mut m = read("MANIFEST").or_else(|_| read("MANIFEST.bak")).map_err(Error::Manifest)?;
        if m.format != "silt" {
            return Err(Error::BadInput("that store is already in Varvo's format"));
        }
        if dst.exists() && fs::read_dir(dst)?.next().is_some() {
            return Err(Error::Exists);
        }
        if fs::read_dir(src.join("inbox")).is_ok_and(|mut d| d.next().is_some()) {
            return Err(Error::BadInput("memories wait in the store's inbox: open and close it with Silt first"));
        }
        if fs::read_dir(src.join("archive"))?.any(|e| e.is_ok_and(|e| e.file_name().to_string_lossy().ends_with(".cold"))) {
            return Err(Error::BadInput("part of the archive is offloaded: fetch it back with Silt first"));
        }
        let id = m.store_id();
        for e in fs::read_dir(src.join("journal"))? {
            let Ok(b) = remagic(fs::read(e?.path())?, id) else { continue }; // torn while being created: no entries
            let mut txs: std::collections::BTreeMap<u64, Vec<Entry>> = Default::default();
            for (_, tx, e) in read_entries(&b) {
                txs.entry(tx).or_default().push(e);
            }
            // what recovery would redo or undo (journal::recover) needs Silt's recovery first
            let pending = |s: &Vec<Entry>| match s.contains(&Entry::Commit) {
                true => !s.contains(&Entry::Applied),
                false => s.iter().any(|e| matches!(e, Entry::Begin(p) if !p.is_empty())),
            };
            if txs.values().any(pending) {
                return Err(Error::BadInput("a transaction in the journal was not applied: open and close the store with Silt first"));
            }
        }

        let secret = match key {
            Some(k) => Some(k.secret()),
            None => crate::store::test_secret(),
        };
        let (old, new) = match &m.encryption {
            Some(enc) => {
                let secret = secret.ok_or(Error::BadInput("that store is encrypted: give its key"))?;
                let old = Keys::open_labelled(id, &secret, enc, "silt").map_err(|_| Error::WrongKey)?;
                let new = old.relabelled("varvo");
                m.encryption = Some(new.rewrap(&secret, enc.kdf.clone()).map_err(|e| Error::Manifest(format!("encryption: {e:?}")))?);
                new.pages.set_cap((m.recall.decrypted_pages_mb as usize).saturating_mul(1 << 20));
                (Some(old), Some(new))
            }
            None => (None, None),
        };
        m.format = "varvo".into();
        let max = m.segments.max_record_bytes as usize;
        fs::DirBuilder::new().recursive(true).mode(0o700).create(dst)?;
        for d in ["clusters", "archive", "journal", "tmp", "inbox"] {
            fs::create_dir_all(dst.join(d))?;
        }
        let mut r = MigrateReport::default();

        let mut clusters: Vec<_> = fs::read_dir(src.join("clusters"))?.collect::<Result<_, _>>()?;
        clusters.sort_by_key(|e| e.file_name());
        for c in clusters.iter().filter(|c| c.path().is_dir()) {
            let to = dst.join("clusters").join(c.file_name());
            fs::create_dir(&to)?;
            let mut segs: Vec<_> = fs::read_dir(c.path())?.collect::<Result<_, _>>()?;
            segs.sort_by_key(|e| e.file_name());
            for seg in segs {
                let name = seg.file_name().to_string_lossy().into_owned();
                let Some(stem) = name.strip_suffix(".silt").filter(|n| n.starts_with('s')) else { continue }; // caches: rebuilt
                let b = remagic_segment(crate::os_io::read_once(&seg.path())?, id)?;
                SegmentHeader::decode(&b)?;
                let sealed = b.len() >= SEGMENT_HEADER_LEN + SEAL_LEN && SealFooter::decode(&b[b.len() - SEAL_LEN..]).is_some_and(|f| f.records_bytes == (b.len() - SEGMENT_HEADER_LEN - SEAL_LEN) as u64);
                let limit = if sealed { b.len() - SEAL_LEN } else { b.len() };
                let mut out = b[..SEGMENT_HEADER_LEN].to_vec();
                let mut o = SEGMENT_HEADER_LEN;
                // every byte is carried over in place, so offsets and damaged stretches stay where they were
                while o < limit {
                    let Some(len) = frame(&b[o..limit], max) else {
                        out.extend_from_slice(&b[o..o + 8.min(limit - o)]);
                        o += 8;
                        continue;
                    };
                    let stored = &b[o..o + len];
                    let mut plain = plain_with(stored, old.as_ref()).map_err(Error::from)?.into_owned();
                    let n = plain.len();
                    plain.resize(align8(n), 0);
                    if let Ok(Record::Version(mut v)) = parse(&plain[..n], m.embed_spec()) {
                        if let Some(k) = new_key(&v.body) {
                            v.body.cache_key = Some(k);
                            let e = Record::Version(v).encode();
                            if e.len() != plain.len() {
                                return Err(FormatError::Invalid("a record changed length when its key was computed again").into());
                            }
                            (plain, r.keys_recomputed) = (e, r.keys_recomputed + 1);
                        }
                    }
                    let mut rec = seal_with(plain, new.as_ref());
                    rec.resize(align8(rec.len()), 0);
                    if rec.len() != align8(len) {
                        return Err(FormatError::Invalid("a record changed length when sealed again").into());
                    }
                    out.extend(rec);
                    (o, r.records) = (o + align8(len), r.records + 1);
                }
                if sealed {
                    out.extend_from_slice(&b[limit..]);
                }
                write_durably(&to.join(format!("{stem}.vv")), &out)?;
                r.segments += 1;
            }
            sync_dir(&to)?;
        }

        let mut archives: Vec<_> = fs::read_dir(src.join("archive"))?.collect::<Result<_, _>>()?;
        archives.sort_by_key(|e| e.file_name());
        for a in archives {
            let name = a.file_name().to_string_lossy().into_owned();
            let Some(stem) = name.strip_suffix(".silt").filter(|n| n.starts_with('a')) else { continue };
            let b = remagic(crate::os_io::read_once(&a.path())?, id)?;
            let mut out = b[..COMMON_HEADER_LEN].to_vec();
            let mut o = COMMON_HEADER_LEN;
            while let Some((n, raw)) = b.get(o..).and_then(|x| read_block_with(x, old.as_ref())) {
                // a plain block is the same bytes; an encrypted one is sealed again under varvo.block
                out.extend(if new.is_some() { archive_block_with(&raw, new.as_ref()) } else { b[o..o + n].to_vec() });
                (o, r.archive_blocks) = (o + n, r.archive_blocks + 1);
            }
            if o != b.len() {
                return Err(FormatError::Invalid("archive damaged after its last good block: restore it first").into());
            }
            write_durably(&dst.join("archive").join(format!("{stem}.vv")), &out)?;
        }

        for f in ["focus", "clock"] {
            let Ok(stored) = fs::read(src.join(format!("{f}.silt"))) else { continue };
            let mut b = remagic(crate::cachefile::unseal(&src.join(format!("{f}.silt")), stored, old.as_ref())?, id)?;
            let n = b.len().saturating_sub(4);
            let c = crc(&[&b[..n]]); // the file_crc covers the magic too
            b[n..].copy_from_slice(&c.to_le_bytes());
            let path = dst.join(format!("{f}.vv"));
            write_durably(&path, &crate::cachefile::seal(&path, b, new.as_ref()))?;
        }
        for d in ["clusters", "archive", "journal", "tmp", "inbox"] {
            sync_dir(&dst.join(d))?;
        }
        m.save(dst)?; // last: a folder without MANIFEST is plainly unfinished
        sync_dir(dst)?;

        let s = Store::reopen(dst, new.map(Arc::new))?;
        r.memories = s.memories()?.len();
        s.close()?;
        Ok(r)
    }
}
