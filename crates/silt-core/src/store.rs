//! A store on disk: cluster folders, segments, cache files, open-time recovery (SPEC "Store layout",
//! "Recovery on open"), shard writer threads with group commit, and the agent clock.

use crate::format::*;
use crate::manifest::Manifest;
use crate::os_io::{atomic_replace, durable_sync, sync_dir, try_lock};
use crate::Error;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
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
    file: Arc<File>,
    no: u32,
    len: u64,
    records: u32,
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

    fn info(&self) -> ClusterInfo {
        ClusterInfo { no: self.no, index: self.index.clone(), centroid: self.centroid.clone(), live: self.live, segments: self.segments.clone() }
    }

    pub(crate) fn segments(&self) -> &[u32] {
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
                c.open = Some(OpenSegment { file: Arc::new(file), no: seg, len: scan.end, records: scan.records.len() as u32 });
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

    /// Appends a record to the open segment, which the caller has made sure exists. Returns its
    /// position, and the segment if it is now full: the caller seals it outside the lock.
    fn append(&mut self, rec: &Record, ctx: &Ctx) -> Result<((u32, u64), Option<OpenSegment>)> {
        let bytes = rec.encode();
        if u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize > ctx.max_record {
            return Err(Error::TooLarge);
        }
        let s = self.open.as_mut().expect("open segment");
        let (seg, off) = (s.no, s.len);
        s.file.write_all_at(&bytes, off)?;
        s.len += bytes.len() as u64;
        s.records += 1;
        let end = s.len;
        if let Err(e) = self.apply(seg, off, rec, ctx) {
            // Undo, so the segment never holds a record the index skipped: later appends would move
            // covered_through past it and no reopen would catch it up. apply fails before changing anything.
            let s = self.open.as_mut().expect("open segment");
            (s.len, s.records) = (off, s.records - 1);
            s.file.set_len(off)?;
            return Err(e);
        }
        self.index.covered_through = (seg, end);
        self.index_dirty = true;
        Ok(((seg, off), if end >= ctx.seal_bytes { self.open.take() } else { None }))
    }
}

fn new_segment(dir: &Path, cluster_no: u32, no: u32, ctx: &Ctx) -> Result<OpenSegment> {
    let h = SegmentHeader { common: CommonHeader::new(file_type::SEGMENT, ctx.store_id), cluster_no, segment_no: no, created_at: now_micros() };
    let path = dir.join(format!("s{no:08x}.silt"));
    atomic_replace(&ctx.tmp, &path, &h.encode())?;
    let file = OpenOptions::new().read(true).write(true).open(&path)?;
    Ok(OpenSegment { file: Arc::new(file), no, len: SEGMENT_HEADER_LEN as u64, records: 0 })
}

fn seal(s: &OpenSegment) -> Result<()> {
    let f = SealFooter { record_count: s.records, records_bytes: s.len - SEGMENT_HEADER_LEN as u64, sealed_at: now_micros() };
    s.file.write_all_at(&f.encode(), s.len)?;
    durable_sync(&s.file)?;
    Ok(())
}

/// A copy of one cluster's in-RAM state, for tests and benchmarks.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterInfo {
    pub no: u32,
    pub index: IndexFile,
    pub centroid: Vec<f32>,
    pub live: u32,
    pub segments: Vec<u32>,
}

pub(crate) type Shared = Arc<RwLock<Cluster>>;

/// The agent clock (SPEC "Strength model"): it moves only while the store is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Clock {
    pub agent_time: i64,
    pub last_wall_time: i64,
    pub idle_cap: i64,
}

impl Clock {
    /// Adds the wall time since the last use, at most `idle_cap`, never a negative step.
    pub fn tick(&mut self, wall: i64) -> i64 {
        self.agent_time += (wall - self.last_wall_time).clamp(0, self.idle_cap);
        self.last_wall_time = wall;
        self.agent_time
    }
}

pub(crate) struct Inner {
    root: PathBuf,
    pub(crate) manifest: Manifest,
    pub(crate) ctx: Ctx,
    pub(crate) clusters: RwLock<BTreeMap<u32, Shared>>,
    // shortcut: max existing + 1, so a retired top cluster's number could be reused after a reopen;
    // record the high-water mark in MANIFEST or the journal once clusters retire (Phase 6).
    next_cluster_no: Mutex<u32>,
    clock: Mutex<Clock>,
}

impl Inner {
    pub(crate) fn cluster(&self, no: u32) -> Option<Shared> {
        self.clusters.read().unwrap().get(&no).cloned()
    }

    /// Appends through the cluster's lock without ever holding it during an fsync (SPEC "Readers").
    /// Only the cluster's shard thread calls this, so the open segment cannot change in between.
    fn append(&self, no: u32, rec: &Record) -> Result<(u32, u64)> {
        let c = self.cluster(no).ok_or(Error::NoSuchCluster(no))?;
        let need = {
            let g = c.read().unwrap();
            g.open.is_none().then(|| (g.dir.clone(), g.segments.last().map_or(1, |n| n + 1)))
        };
        if let Some((dir, seg)) = need {
            let s = new_segment(&dir, no, seg, &self.ctx)?;
            let mut g = c.write().unwrap();
            g.segments.push(seg);
            g.open = Some(s);
        }
        let (pos, full) = c.write().unwrap().append(rec, &self.ctx)?;
        if let Some(s) = full {
            if seal(&s).is_err() {
                // keep it open so no newer segment follows an unsealed one; the next append retries
                c.write().unwrap().open = Some(s);
            }
        }
        Ok(pos)
    }

    /// Writes changed indexes and the centroids file. Segments must already be durable.
    fn write_caches(&self) -> Result<()> {
        let clusters = self.clusters.read().unwrap();
        let mut entries = Vec::new();
        for c in clusters.values() {
            let mut c = c.write().unwrap();
            if c.index_dirty {
                atomic_replace(&self.ctx.tmp, &c.dir.join("index.silt"), &c.index.encode(self.ctx.store_id))?;
                c.index_dirty = false;
            }
            let centroid = if self.ctx.embed.encoding == ENC_I8 { Embedding::from_f32_i8(&c.centroid) } else { Embedding::from_f32_f16(&c.centroid) };
            entries.push(CentroidEntry { cluster_no: c.no, live_records: c.live, centroid });
        }
        let file = CentroidsFile { model_hash: self.manifest.model_hash(), spec: self.ctx.embed, clusters: entries };
        atomic_replace(&self.ctx.tmp, &self.root.join("centroids.silt"), &file.encode(self.ctx.store_id))?;
        Ok(())
    }
}

enum Job {
    Append(u32, Record, Option<Sender<Result<(u32, u64)>>>),
    Flush(Sender<Result<()>>),
}

/// Resolves once an append is durable, after its group commit, to (segment_no, offset).
#[must_use = "an append is only known to be durable once its Pending resolves"]
pub struct Pending(Receiver<Result<(u32, u64)>>);

impl Pending {
    pub fn wait(self) -> Result<(u32, u64)> {
        self.0.recv().unwrap_or(Err(Error::Closed))
    }
}

/// Makes the shard's dirty segments durable, then answers everyone waiting on them.
/// A caller waiting for its append to be durable, and where the record went.
type Waiter = (Sender<Result<(u32, u64)>>, (u32, u64));

fn commit(inner: &Inner, dirty: &mut BTreeSet<u32>, waiting: &mut Vec<Waiter>) -> Result<()> {
    let mut res = Ok(());
    for no in std::mem::take(dirty) {
        let file = inner.cluster(no).and_then(|c| c.read().unwrap().open.as_ref().map(|s| s.file.clone()));
        if let Some(Err(e)) = file.map(|f| durable_sync(&f)) {
            res = Err(e);
        }
    }
    for (done, pos) in waiting.drain(..) {
        let _ = done.send(match &res {
            Ok(()) => Ok(pos),
            Err(e) => Err(Error::Io(std::io::Error::new(e.kind(), e.to_string()))),
        });
    }
    res.map_err(Error::Io)
}

/// One shard thread: appends at once (readers see the record), acknowledges after the group commit.
fn shard_loop(inner: Arc<Inner>, rx: Receiver<Job>) {
    let group = Duration::from_millis(inner.manifest.durability.group_commit_ms);
    let (mut dirty, mut waiting, mut deadline) = (BTreeSet::new(), Vec::new(), None::<Instant>);
    // Clusters with only unacknowledged appends (access records). They may be lost in a crash, so
    // they wait for the next commit of their cluster or a flush rather than costing an fsync each.
    let mut lazy = BTreeSet::new();
    loop {
        let job = match deadline {
            None => rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some(d) => rx.recv_timeout(d.saturating_duration_since(Instant::now())),
        };
        match job {
            Ok(Job::Append(no, rec, done)) => {
                match inner.append(no, &rec) {
                    Ok(pos) => match done {
                        Some(d) => {
                            dirty.insert(no);
                            waiting.push((d, pos));
                            deadline.get_or_insert_with(|| Instant::now() + group);
                        }
                        None => {
                            lazy.insert(no);
                        }
                    },
                    Err(e) => {
                        if let Some(d) = done {
                            let _ = d.send(Err(e));
                        }
                    }
                }
                // a steady stream of appends must not postpone the commit
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    let _ = commit(&inner, &mut dirty, &mut waiting);
                    deadline = None;
                }
            }
            Ok(Job::Flush(done)) => {
                dirty.append(&mut lazy);
                let _ = done.send(commit(&inner, &mut dirty, &mut waiting));
                deadline = None;
            }
            Err(RecvTimeoutError::Timeout) => {
                let _ = commit(&inner, &mut dirty, &mut waiting);
                deadline = None;
            }
            Err(RecvTimeoutError::Disconnected) => {
                dirty.append(&mut lazy);
                let _ = commit(&inner, &mut dirty, &mut waiting);
                return;
            }
        }
    }
}

pub struct Store {
    pub(crate) inner: Arc<Inner>,
    shards: Vec<(Sender<Job>, JoinHandle<()>)>,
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

    /// Opens a store and runs recovery: clean `tmp/`, recover open segments, rebuild missing caches,
    /// restore the agent clock. Then starts one writer thread per shard.
    // shortcut: holds the store LOCK for the whole session and no cluster LOCKs, since one process
    // writes; owner/guest locking arrives in Phase 8.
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
        let mut centroids_complete = true;
        for e in fs::read_dir(root.join("clusters"))? {
            let e = e?;
            if let Some(no) = e.file_name().to_str().and_then(|n| parse_name(n, "c", "")) {
                let cen = centroids.remove(&no);
                centroids_complete &= cen.is_some();
                clusters.insert(no, Cluster::open(no, e.path(), &ctx, cen)?);
            }
        }
        centroids_complete &= centroids.is_empty();
        let dirty = !centroids_complete || clusters.values().any(|c| c.index_dirty);

        // The clock file is written only on close; after a crash, no record may be newer than the clock.
        let newest = clusters.values().flat_map(|c| c.index.entries.values()).map(|e| e.first_seen.max(e.last_access[0])).max().unwrap_or(0);
        let saved = fs::read(root.join("clock.silt")).ok().and_then(|b| ClockFile::decode(&b, ctx.store_id).ok());
        let now = now_micros();
        let mut clock = Clock {
            agent_time: saved.map_or(0, |c| c.agent_time).max(newest),
            last_wall_time: saved.map_or(now, |c| c.last_wall_time),
            idle_cap: manifest.strength.idle_cap_seconds as i64 * 1_000_000,
        };
        clock.tick(now);

        let inner = Arc::new(Inner {
            root: root.to_owned(),
            next_cluster_no: Mutex::new(clusters.keys().last().map_or(1, |n| n + 1)),
            clusters: RwLock::new(clusters.into_iter().map(|(n, c)| (n, Arc::new(RwLock::new(c)))).collect()),
            manifest,
            ctx,
            clock: Mutex::new(clock),
        });
        if dirty {
            inner.write_caches()?;
        }
        let n = thread::available_parallelism().map_or(4, |n| n.get());
        let shards = (0..n)
            .map(|_| {
                let (tx, rx) = channel();
                let i = inner.clone();
                (tx, thread::spawn(move || shard_loop(i, rx)))
            })
            .collect();
        Ok(Store { inner, shards, _lock: lock })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.inner.manifest
    }

    pub fn root(&self) -> &Path {
        &self.inner.root
    }

    pub fn clusters(&self) -> Vec<ClusterInfo> {
        self.inner.clusters.read().unwrap().values().map(|c| c.read().unwrap().info()).collect()
    }

    pub fn cluster(&self, no: u32) -> Option<ClusterInfo> {
        self.inner.cluster(no).map(|c| c.read().unwrap().info())
    }

    pub fn create_cluster(&self) -> Result<u32, Error> {
        self.make_cluster(&mut self.inner.next_cluster_no.lock().unwrap())
    }

    /// Creates the first cluster if the store has none (SPEC "Write", step 4).
    pub(crate) fn ensure_cluster(&self) -> Result<()> {
        let mut next = self.inner.next_cluster_no.lock().unwrap();
        if self.inner.clusters.read().unwrap().is_empty() {
            self.make_cluster(&mut next)?;
        }
        Ok(())
    }

    fn make_cluster(&self, next: &mut u32) -> Result<u32> {
        let no = *next;
        let dir = self.inner.root.join("clusters").join(format!("c{no:08x}"));
        fs::create_dir(&dir)?;
        sync_dir(&self.inner.root.join("clusters"))?;
        self.inner.clusters.write().unwrap().insert(no, Arc::new(RwLock::new(Cluster::empty(no, dir, self.inner.ctx.embed.dims))));
        *next += 1;
        Ok(no)
    }

    /// Queues a record for its cluster's shard. Readers see it as soon as the shard has appended it;
    /// it is durable when the returned [`Pending`] resolves.
    pub fn append(&self, cluster_no: u32, rec: Record) -> Pending {
        let (tx, rx) = channel();
        self.send(cluster_no, Job::Append(cluster_no, rec, Some(tx)));
        Pending(rx)
    }

    /// Queues a record nobody waits for (access records); it may be lost in a crash.
    pub(crate) fn append_unacknowledged(&self, cluster_no: u32, rec: Record) {
        self.send(cluster_no, Job::Append(cluster_no, rec, None));
    }

    fn send(&self, cluster_no: u32, job: Job) {
        let _ = self.shards[cluster_no as usize % self.shards.len()].0.send(job);
    }

    pub fn read_record(&self, cluster_no: u32, seg: u32, off: u64) -> Result<Record, Error> {
        let c = self.inner.cluster(cluster_no).ok_or(Error::NoSuchCluster(cluster_no))?;
        let g = c.read().unwrap();
        g.read_record(seg, off, &self.inner.ctx)
    }

    /// Makes every record queued so far durable.
    pub fn flush(&self) -> Result<(), Error> {
        let waits: Vec<_> = self
            .shards
            .iter()
            .map(|(tx, _)| {
                let (t, r) = channel();
                let _ = tx.send(Job::Flush(t));
                r
            })
            .collect();
        waits.into_iter().try_for_each(|r| r.recv().unwrap_or(Err(Error::Closed)))
    }

    /// The agent clock, advanced to now.
    pub fn agent_time(&self) -> i64 {
        self.inner.clock.lock().unwrap().tick(now_micros())
    }

    fn stop(&mut self) {
        for (tx, thread) in self.shards.drain(..) {
            drop(tx);
            let _ = thread.join();
        }
    }

    /// Flushes, stops the writers, then writes the caches and the clock. Dropping a store without
    /// closing is safe: queued records are still made durable, and the next open catches up.
    pub fn close(mut self) -> Result<(), Error> {
        self.flush()?;
        self.stop();
        self.inner.write_caches()?;
        let c = *self.inner.clock.lock().unwrap();
        let file = ClockFile { agent_time: c.agent_time, last_wall_time: c.last_wall_time };
        atomic_replace(&self.inner.ctx.tmp, &self.inner.root.join("clock.silt"), &file.encode(self.inner.ctx.store_id))?;
        Ok(())
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.stop();
    }
}
