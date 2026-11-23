//! A store on disk: cluster folders, segments, cache files, and open-time recovery (SPEC "Store layout",
//! "Recovery on open"). Routing, recall and the journal come in later phases.

use crate::format::*;
use crate::manifest::Manifest;
use crate::os_io::{atomic_replace, durable_sync, sync_dir, try_lock};
use crate::Error;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, FileExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

type Result<T, E = Error> = std::result::Result<T, E>;

pub fn now_micros() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros() as i64)
}

/// Keyword tokens of a version, repeats kept: its `keywords` field, or words split from its text.
pub fn tokens_of(body: &Body) -> Vec<String> {
    match &body.keywords {
        Some(k) => k.iter().filter(|t| !t.is_empty()).cloned().collect(),
        None => tokens(body.text.as_deref().unwrap_or("")),
    }
}

/// Lowercase, split on anything not a letter or digit, drop terms under 2 characters (SPEC "Index").
pub fn tokens(text: &str) -> Vec<String> {
    text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|t| t.chars().count() >= 2).map(str::to_owned).collect()
}

/// Keyword-index terms of a version.
pub fn terms_of(body: &Body) -> BTreeSet<String> {
    tokens_of(body).into_iter().collect()
}

fn parse_name(name: &str, prefix: &str, suffix: &str) -> Option<u32> {
    let hex = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    (hex.len() == 8).then(|| u32::from_str_radix(hex, 16).ok()).flatten()
}

/// Store-wide values every cluster needs.
pub(crate) struct Ctx {
    pub(crate) store_id: Id,
    pub(crate) embed: EmbedSpec,
    pub(crate) max_record: usize,
    seal_bytes: u64,
    tmp: PathBuf,
}

struct OpenSegment {
    file: File,
    no: u32,
    len: u64,
    records: u32,
    unsynced: bool,
}

pub struct Cluster {
    pub no: u32,
    dir: PathBuf,
    pub index: IndexFile,
    /// Mean embedding of the live memories whose home is here.
    pub centroid: Vec<f32>,
    /// Live memories whose home is here (the centroid's weight).
    pub live: u32,
    segments: Vec<u32>,
    open: Option<OpenSegment>,
    index_dirty: bool,
}

impl Cluster {
    fn empty(no: u32, dir: PathBuf, dims: u16) -> Self {
        Cluster {
            no,
            dir,
            index: IndexFile { cluster_no: no, ..Default::default() },
            centroid: vec![0.0; dims as usize],
            live: 0,
            segments: Vec::new(),
            open: None,
            index_dirty: true,
        }
    }

    pub fn segments(&self) -> &[u32] {
        &self.segments
    }

    pub(crate) fn seg_path(&self, seg: u32) -> PathBuf {
        self.dir.join(format!("s{seg:08x}.silt"))
    }

    /// Loads the index and catches it up from the segments, or rebuilds it when it (or the
    /// centroid) is missing, damaged or ahead of the data. Applies the torn-write rule.
    fn open(no: u32, dir: PathBuf, ctx: &Ctx, centroid: Option<(u32, Vec<f32>)>) -> Result<Self, Error> {
        let mut c = Cluster::empty(no, dir, ctx.embed.dims);
        for e in fs::read_dir(&c.dir)? {
            if let Some(n) = e?.file_name().to_str().and_then(|n| parse_name(n, "s", ".silt")) {
                c.segments.push(n);
            }
        }
        c.segments.sort_unstable();
        let loaded = centroid.and_then(|cen| {
            let b = fs::read(c.dir.join("index.silt")).ok()?;
            let idx = IndexFile::decode(&b, ctx.store_id).ok()?;
            let (seg, _) = idx.covered_through;
            (idx.cluster_no == no && (seg == 0 || c.segments.contains(&seg))).then_some((idx, cen))
        });
        let mut from = (0, 0);
        if let Some((idx, (live, cen))) = loaded {
            from = idx.covered_through;
            (c.index, c.live, c.centroid, c.index_dirty) = (idx, live, cen, false);
        }
        let last = c.segments.last().copied();
        for seg in c.segments.clone().into_iter().filter(|s| *s >= from.0) {
            let bytes = fs::read(c.seg_path(seg))?;
            let scan = scan_segment(&bytes, ctx.embed, ctx.max_record)?;
            let h = scan.header;
            if h.common.store_id != ctx.store_id || h.cluster_no != no || h.segment_no != seg {
                return Err(FormatError::Invalid("segment belongs elsewhere").into());
            }
            if seg == from.0 && scan.end < from.1 {
                return Cluster::open(no, c.dir, ctx, None); // index claims more than the data holds
            }
            for (off, rec) in &scan.records {
                if (seg, *off) >= from {
                    c.apply(seg, *off, rec, ctx)?;
                    c.index_dirty = true;
                }
            }
            c.index.covered_through = (seg, scan.end);
            if scan.seal.is_none() {
                if Some(seg) != last {
                    return Err(FormatError::Invalid("unsealed segment before the last").into());
                }
                let file = OpenOptions::new().read(true).write(true).open(c.seg_path(seg))?;
                if scan.end < bytes.len() as u64 {
                    file.set_len(scan.end)?; // torn write
                    durable_sync(&file)?;
                }
                c.open = Some(OpenSegment { file, no: seg, len: scan.end, records: scan.records.len() as u32, unsynced: false });
            }
        }
        Ok(c)
    }

    /// Updates the index, terms and centroid for one record, in segment order (SPEC "Index").
    fn apply(&mut self, seg: u32, off: u64, rec: &Record, ctx: &Ctx) -> Result<(), Error> {
        let id = rec.memory_id();
        let old = self.index.entries.get(&id).copied();
        let home_live = old.filter(|e| !e.pointer && !e.deleted);
        match rec {
            Record::Version(v) => {
                if old.is_some_and(|e| e.deleted) {
                    // shortcut: a tombstoned pointer reads as a deleted memory, so a memory later moved
                    // home into this cluster would be ignored; tell the two apart when sleep moves memories (Phase 6).
                    return Ok(()); // a deleted memory never comes back
                }
                if let Some(o) = home_live {
                    self.unindex(id, o, ctx)?;
                }
                let mut e = IndexEntry {
                    segment_no: seg,
                    offset: off,
                    first_seen: v.first_seen,
                    last_access: v.last_access,
                    access_count: v.access_count,
                    class: v.class,
                    level: v.level,
                    trust: v.trust,
                    importance: v.importance,
                    expires_at: v.expires_at,
                    ..Default::default()
                };
                if let Some(o) = home_live.filter(|o| o.access_count > v.access_count) {
                    (e.access_count, e.last_access) = (o.access_count, o.last_access);
                }
                self.index.entries.insert(id, e);
                for t in terms_of(&v.body) {
                    self.index.terms.entry(t).or_default().insert(id);
                }
                self.centroid_add(&v.embedding, ctx, 1.0);
            }
            Record::Small(s) => match &s.body {
                SmallBody::Access => {
                    if home_live.is_some() {
                        let e = self.index.entries.get_mut(&id).unwrap();
                        e.access_count += 1;
                        let mut t = [e.last_access[0], e.last_access[1], e.last_access[2], s.time];
                        t.sort_unstable_by(|a, b| b.cmp(a));
                        e.last_access = [t[0], t[1], t[2]];
                    }
                }
                SmallBody::Note(_) => {}
                SmallBody::Tombstone => match old {
                    None => {
                        self.index.entries.insert(id, IndexEntry { segment_no: seg, offset: off, deleted: true, ..Default::default() });
                    }
                    Some(o) if !o.deleted => {
                        if home_live.is_some() {
                            self.unindex(id, o, ctx)?;
                        }
                        self.index.entries.get_mut(&id).unwrap().deleted = true;
                    }
                    _ => {}
                },
                SmallBody::Pointer { .. } => {
                    if old.is_none_or(|e| e.pointer && !e.deleted) {
                        self.index.entries.insert(id, IndexEntry { segment_no: seg, offset: off, pointer: true, ..Default::default() });
                    }
                }
            },
        }
        Ok(())
    }

    /// Drops the terms and centroid weight of a memory's current version.
    fn unindex(&mut self, id: Id, e: IndexEntry, ctx: &Ctx) -> Result<(), Error> {
        let Record::Version(v) = self.read_record(e.segment_no, e.offset, ctx)? else {
            return Err(FormatError::Invalid("index points at a non-version record").into());
        };
        for t in terms_of(&v.body) {
            if let Some(ids) = self.index.terms.get_mut(&t) {
                ids.remove(&id);
                if ids.is_empty() {
                    self.index.terms.remove(&t);
                }
            }
        }
        self.centroid_add(&v.embedding, ctx, -1.0);
        Ok(())
    }

    /// Adds (sign 1) or removes (sign -1) one embedding from the running mean.
    fn centroid_add(&mut self, e: &Embedding, ctx: &Ctx, sign: f32) {
        if e.spec().dims != ctx.embed.dims {
            return; // from another model; only fetched by id
        }
        let x = e.to_f32();
        let n = self.live as f32;
        if sign < 0.0 && self.live <= 1 {
            self.centroid.iter_mut().for_each(|c| *c = 0.0);
            self.live = 0;
            return;
        }
        let m = n + sign;
        for (c, x) in self.centroid.iter_mut().zip(x) {
            *c = (*c * n + sign * x) / m;
        }
        self.live = m as u32;
    }

    pub(crate) fn read_record(&self, seg: u32, off: u64, ctx: &Ctx) -> Result<Record, Error> {
        let f = File::open(self.seg_path(seg))?;
        let mut head = [0u8; 8];
        f.read_exact_at(&mut head, off)?;
        let len = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
        if len > ctx.max_record {
            return Err(FormatError::Invalid("record_len").into());
        }
        let mut b = vec![0u8; align8(len)];
        f.read_exact_at(&mut b, off)?;
        let n = frame(&b, ctx.max_record).ok_or(FormatError::BadChecksum)?;
        Ok(parse(&b[..n], ctx.embed)?)
    }

    fn new_segment(&mut self, ctx: &Ctx) -> Result<(), Error> {
        let no = self.segments.last().map_or(1, |n| n + 1);
        let h = SegmentHeader { common: CommonHeader::new(file_type::SEGMENT, ctx.store_id), cluster_no: self.no, segment_no: no, created_at: now_micros() };
        let path = self.seg_path(no);
        atomic_replace(&ctx.tmp, &path, &h.encode())?;
        let file = OpenOptions::new().read(true).write(true).open(&path)?;
        self.segments.push(no);
        self.open = Some(OpenSegment { file, no, len: SEGMENT_HEADER_LEN as u64, records: 0, unsynced: false });
        Ok(())
    }

    fn seal(&mut self) -> Result<(), Error> {
        let s = self.open.take().expect("open segment");
        let f = SealFooter { record_count: s.records, records_bytes: s.len - SEGMENT_HEADER_LEN as u64, sealed_at: now_micros() };
        s.file.write_all_at(&f.encode(), s.len)?;
        durable_sync(&s.file)?;
        Ok(())
    }
}

pub struct Store {
    root: PathBuf,
    pub manifest: Manifest,
    pub(crate) ctx: Ctx,
    pub(crate) clusters: BTreeMap<u32, Cluster>,
    // shortcut: max existing + 1, so a retired top cluster's number could be reused after a reopen;
    // record the high-water mark in MANIFEST or the journal once clusters retire (Phase 6).
    next_cluster_no: u32,
    _lock: File,
}

impl Store {
    /// Creates an empty store (mode 0700) and opens it.
    pub fn create(root: &Path, manifest: &Manifest) -> Result<Self, Error> {
        if root.exists() && fs::read_dir(root)?.next().is_some() {
            return Err(Error::Exists);
        }
        fs::DirBuilder::new().recursive(true).mode(0o700).create(root)?;
        fs::set_permissions(root, fs::Permissions::from_mode(0o700))?;
        for d in ["clusters", "archive", "journal", "tmp", "inbox"] {
            fs::create_dir(root.join(d))?;
        }
        manifest.save(root)?;
        sync_dir(root)?;
        Store::open(root)
    }

    /// Opens a store and runs recovery: clean `tmp/`, recover open segments, rebuild missing caches.
    // shortcut: holds the store LOCK for the whole session and no cluster LOCKs, since one process
    // writes; owner/guest locking and per-shard cluster locks arrive in Phases 4 and 8.
    pub fn open(root: &Path) -> Result<Self, Error> {
        let lock = OpenOptions::new().create(true).truncate(false).write(true).open(root.join("LOCK"))?;
        if !try_lock(&lock)? {
            return Err(Error::Locked);
        }
        let manifest = Manifest::load(root).map_err(Error::Manifest)?;
        if !manifest.writable() {
            return Err(Error::Manifest("store has a newer minor version".into()));
        }
        let ctx = Ctx {
            store_id: manifest.store_id(),
            embed: manifest.embed_spec(),
            max_record: manifest.segments.max_record_bytes as usize,
            seal_bytes: manifest.segments.seal_bytes,
            tmp: root.join("tmp"),
        };
        for e in fs::read_dir(&ctx.tmp)? {
            fs::remove_file(e?.path())?;
        }
        let mut centroids: BTreeMap<u32, (u32, Vec<f32>)> = fs::read(root.join("centroids.silt"))
            .ok()
            .and_then(|b| CentroidsFile::decode(&b, ctx.store_id).ok())
            .filter(|f| f.model_hash == manifest.model_hash() && f.spec == ctx.embed)
            .map(|f| f.clusters.into_iter().map(|e| (e.cluster_no, (e.live_records, e.centroid.to_f32()))).collect())
            .unwrap_or_default();
        let mut clusters = BTreeMap::new();
        let centroids_complete = {
            let mut all = true;
            for e in fs::read_dir(root.join("clusters"))? {
                let e = e?;
                if let Some(no) = e.file_name().to_str().and_then(|n| parse_name(n, "c", "")) {
                    let cen = centroids.remove(&no);
                    all &= cen.is_some();
                    clusters.insert(no, Cluster::open(no, e.path(), &ctx, cen)?);
                }
            }
            all && centroids.is_empty()
        };
        let next_cluster_no = clusters.keys().last().map_or(1, |n| n + 1);
        let mut store = Store { root: root.to_owned(), manifest, ctx, clusters, next_cluster_no, _lock: lock };
        if !centroids_complete || store.clusters.values().any(|c| c.index_dirty) {
            store.write_caches()?;
        }
        Ok(store)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn clusters(&self) -> impl Iterator<Item = &Cluster> {
        self.clusters.values()
    }

    pub fn cluster(&self, no: u32) -> Option<&Cluster> {
        self.clusters.get(&no)
    }

    pub fn create_cluster(&mut self) -> Result<u32, Error> {
        let no = self.next_cluster_no;
        let dir = self.root.join("clusters").join(format!("c{no:08x}"));
        fs::create_dir(&dir)?;
        sync_dir(&self.root.join("clusters"))?;
        self.clusters.insert(no, Cluster::empty(no, dir, self.ctx.embed.dims));
        self.next_cluster_no += 1;
        Ok(no)
    }

    /// Appends a record to a cluster's open segment and returns (segment_no, offset).
    /// Not durable until [`Store::flush`].
    pub fn append(&mut self, cluster_no: u32, rec: &Record) -> Result<(u32, u64), Error> {
        let bytes = rec.encode();
        if u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize > self.ctx.max_record {
            return Err(Error::TooLarge);
        }
        let Store { ctx, clusters, .. } = self;
        let c = clusters.get_mut(&cluster_no).ok_or(Error::NoSuchCluster(cluster_no))?;
        if c.open.is_none() {
            c.new_segment(ctx)?;
        }
        let s = c.open.as_mut().unwrap();
        let (seg, off) = (s.no, s.len);
        s.file.write_all_at(&bytes, off)?;
        s.len += bytes.len() as u64;
        s.records += 1;
        s.unsynced = true;
        let end = s.len;
        c.apply(seg, off, rec, ctx)?;
        c.index.covered_through = (seg, end);
        c.index_dirty = true;
        if end >= ctx.seal_bytes {
            c.seal()?;
        }
        Ok((seg, off))
    }

    pub fn read_record(&self, cluster_no: u32, seg: u32, off: u64) -> Result<Record, Error> {
        let c = self.clusters.get(&cluster_no).ok_or(Error::NoSuchCluster(cluster_no))?;
        c.read_record(seg, off, &self.ctx)
    }

    /// Makes every appended record durable.
    pub fn flush(&mut self) -> Result<(), Error> {
        for s in self.clusters.values_mut().filter_map(|c| c.open.as_mut()).filter(|s| s.unsynced) {
            durable_sync(&s.file)?;
            s.unsynced = false;
        }
        Ok(())
    }

    /// Writes changed indexes and the centroids file. Segments must already be durable.
    fn write_caches(&mut self) -> Result<(), Error> {
        for c in self.clusters.values_mut().filter(|c| c.index_dirty) {
            atomic_replace(&self.ctx.tmp, &c.dir.join("index.silt"), &c.index.encode(self.ctx.store_id))?;
            c.index_dirty = false;
        }
        let file = CentroidsFile {
            model_hash: self.manifest.model_hash(),
            spec: self.ctx.embed,
            clusters: self
                .clusters
                .values()
                .map(|c| CentroidEntry {
                    cluster_no: c.no,
                    live_records: c.live,
                    centroid: if self.ctx.embed.encoding == ENC_I8 { Embedding::from_f32_i8(&c.centroid) } else { Embedding::from_f32_f16(&c.centroid) },
                })
                .collect(),
        };
        atomic_replace(&self.ctx.tmp, &self.root.join("centroids.silt"), &file.encode(self.ctx.store_id))?;
        Ok(())
    }

    /// Flushes, then writes the caches. Dropping a store without closing is safe: the next open
    /// catches the caches up, as after a crash.
    pub fn close(mut self) -> Result<(), Error> {
        self.flush()?;
        self.write_caches()
    }
}
