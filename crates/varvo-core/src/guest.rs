//! Several programs on one store: a guest's
//! inbox and its view of the files, and the owner's drain of every inbox.

use crate::format::*;
use crate::memory::{NewMemory, TRUST_CAP};
use crate::os_io::{durable_sync, sync_dir, try_lock};
use crate::store::{hex16, load, note_use, now_micros, parse_name, pause_shards, use_records, IdMap, Inner, Job};
use crate::Error;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

type Result<T, E = Error> = std::result::Result<T, E>;

fn parse_id(hex: &str) -> Option<Id> {
    let mut id = [0u8; 16];
    for (i, b) in id.iter_mut().enumerate() {
        *b = u8::from_str_radix(hex.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    (hex.len() == 32 && hex16(&id) == hex).then_some(id)
}

fn mark_bytes(offset: u64) -> Vec<u8> {
    let mut b = offset.to_le_bytes().to_vec();
    let c = crc(&[&b]);
    b.extend_from_slice(&c.to_le_bytes());
    b
}

/// How far the owner has drained an inbox; 40 (just past the header) before its first drain.
fn read_mark(path: &Path) -> Result<u64> {
    match fs::read(path) {
        Ok(b) if b.len() == 12 && crc(&[&b[..8]]) == u32_at(&b, 8) => Ok(u64_at(&b, 0)),
        Ok(_) => Err(FormatError::BadChecksum.into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(40),
        Err(e) => Err(e.into()),
    }
}

/// A guest's inbox and what it queued that the owner has not drained yet.
// shortcut: one inbox file per guest session, never rolled over at seal_bytes; roll it once
// guests run for weeks.
pub(crate) struct Guest {
    id: Id,
    /// `None` for a read-only guest: a store in a folder this program can't write.
    inbox: Mutex<Option<(File, u64)>>,
    /// Versions queued here, with where each ends in the inbox, until the owner's mark passes them.
    pub(crate) mine: Mutex<Vec<(u64, VersionRecord)>>,
    /// Memories deleted here, likewise, so this guest's lookups by id stop finding them at once.
    pub(crate) gone: Mutex<Vec<(u64, Id)>>,
    refreshed: Mutex<Instant>,
    /// Uses counted since they were last queued, written in a batch as the owner's writer does.
    uses: Mutex<IdMap<(u32, [i64; 3])>>,
    /// An encrypted store's keys: the guest seals what it queues.
    keys: Option<std::sync::Arc<crate::crypto::Keys>>,
}

impl Guest {
    pub(crate) fn create(root: &Path, store_id: Id, keys: Option<std::sync::Arc<crate::crypto::Keys>>) -> Result<Guest> {
        let (id, dir) = (new_id(), root.join("inbox"));
        let new = dir.join(format!("{}.new", hex16(&id)));
        let f = OpenOptions::new().read(true).write(true).create_new(true).open(&new)?;
        // locked before it gets the name the owner looks for, so the owner never sees it unlocked
        if !try_lock(&f)? {
            return Err(Error::Locked);
        }
        let flags = if keys.is_some() { FLAG_ENCRYPTED } else { 0 };
        f.write_all_at(&CommonHeader { flags, ..CommonHeader::new(file_type::INBOX, store_id) }.encode(), 0)?;
        durable_sync(&f)?;
        fs::rename(&new, dir.join(format!("{}.vv", hex16(&id))))?;
        sync_dir(&dir)?;
        Ok(Guest { id, inbox: Mutex::new(Some((f, 40))), mine: Mutex::new(Vec::new()), gone: Mutex::new(Vec::new()), refreshed: Mutex::new(Instant::now()), uses: Mutex::default(), keys })
    }

    /// A guest that only reads: every write fails.
    pub(crate) fn read_only(keys: Option<std::sync::Arc<crate::crypto::Keys>>) -> Guest {
        Guest { id: new_id(), inbox: Mutex::new(None), mine: Mutex::new(Vec::new()), gone: Mutex::new(Vec::new()), refreshed: Mutex::new(Instant::now()), uses: Mutex::default(), keys }
    }

    /// Removes the inbox of a guest that gave up before writing anything.
    pub(crate) fn remove(self, root: &Path) {
        let _ = fs::remove_file(root.join(format!("inbox/{}.vv", hex16(&self.id))));
    }

    /// What a shard thread does for the owner, done to the inbox instead.
    pub(crate) fn queue(&self, job: Job) {
        match job {
            Job::Append(_, rec, done) => {
                let r = self.put(rec, done.is_some());
                if let Some(d) = done {
                    let _ = d.send(r);
                }
            }
            Job::Rewrite(_, rec, _, done) => drop(done.send(self.put(rec, true))),
            Job::Flush(done) => drop(done.send(self.sync())),
            Job::Pause(parked, _) => drop(parked.send(())),
            Job::Hurry => {} // a guest's writes are durable when put
            Job::Use(_, id, time) => {
                let mut u = self.uses.lock().unwrap();
                note_use(u.entry(id).or_default(), time);
                if u.len() > 4096 {
                    drop(u);
                    self.write_uses();
                }
            }
        }
    }

    /// Queues the counted uses; they MAY be lost in a crash, as the owner's are.
    pub(crate) fn write_uses(&self) {
        for (id, (n, newest)) in std::mem::take(&mut *self.uses.lock().unwrap()) {
            for rec in use_records(id, n, newest) {
                let _ = self.put(rec, false);
            }
        }
    }

    /// Appends a record to the inbox, made durable at once unless nobody waits for it.
    fn put(&self, rec: Record, durable: bool) -> Result<(u32, u64)> {
        let rec = match rec {
            Record::Small(SmallRecord { body: SmallBody::Pointer { .. }, .. }) => return Ok((0, 0)), // sleep adds pointers
            Record::Version(v) => Record::Version(VersionRecord { cluster_no: 0, ..v }),
            r => r,
        };
        let b = crate::format::seal_with(rec.encode(), self.keys.as_deref());
        let mut g = self.inbox.lock().unwrap();
        let Some(g) = g.as_mut() else { return Err(read_only()) };
        let at = g.1;
        g.0.write_all_at(&b, at)?;
        g.1 += b.len() as u64;
        if durable {
            durable_sync(&g.0)?;
        }
        match rec {
            Record::Version(v) => self.mine.lock().unwrap().push((g.1, v)),
            Record::Small(SmallRecord { body: SmallBody::Tombstone { pointer_only: false }, memory_id, .. }) => self.gone.lock().unwrap().push((g.1, memory_id)),
            _ => {}
        }
        Ok((0, at))
    }

    pub(crate) fn sync(&self) -> Result<()> {
        self.write_uses();
        match &*self.inbox.lock().unwrap() {
            Some((f, _)) => Ok(durable_sync(f)?),
            None => Ok(()),
        }
    }
}

fn read_only() -> Error {
    Error::Io(std::io::Error::new(std::io::ErrorKind::ReadOnlyFilesystem, "the store was opened read-only: this program can't write its folder"))
}

/// The owner's drain thread: every group commit, apply what is new in each inbox.
pub(crate) fn drain_loop(inner: &Inner, txs: &[Sender<Job>], stopped: Receiver<()>) {
    let every = Duration::from_millis(inner.manifest.durability.group_commit_ms.max(10));
    while let Err(RecvTimeoutError::Timeout) = stopped.recv_timeout(every) {
        // an error leaves the mark where it was, so the next tick tries the same records again
        let _ = drain_all(inner, txs);
    }
}

pub(crate) fn drain_all(inner: &Inner, txs: &[Sender<Job>]) -> Result<()> {
    if inner.needs_recovery.load(std::sync::atomic::Ordering::SeqCst) {
        return Err(Error::NeedsRecovery);
    }
    let dir = inner.root.join("inbox");
    let mut work = Vec::new();
    for e in fs::read_dir(&dir)? {
        let path = e?.path();
        let Some(id) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".vv")).and_then(parse_id) else { continue };
        let mark = format!("inbox/{}.mark", hex16(&id));
        // a damaged inbox or mark holds back only that inbox, never the others
        let Ok(from) = read_mark(&inner.root.join(&mark)) else { continue };
        let bytes = fs::read(&path)?;
        let Ok(h) = CommonHeader::decode(&bytes) else { continue };
        if h.file_type != file_type::INBOX || h.store_id != inner.ctx.store_id {
            continue;
        }
        // the owner never cuts a guest's file: it stops at the first record that fails its checks
        let (mut recs, mut o) = (Vec::new(), from as usize);
        while let Some(n) = bytes.get(o..).and_then(|b| inner.ctx.frame(b)) {
            match inner.ctx.parse(&bytes[o..o + n]) {
                Ok(r) => recs.push(r),
                Err(_) => break,
            }
            o += align8(n);
        }
        if recs.is_empty() {
            if try_lock(&File::open(&path)?)? {
                // drained and its guest is gone: the inbox first, so a lost mark never redrains it
                fs::remove_file(&path)?;
                let _ = fs::remove_file(inner.root.join(&mark));
                sync_dir(&dir)?;
            }
            continue;
        }
        work.push((id, recs, o as u64, mark));
    }
    if !work.is_empty() {
        let _paused = pause_shards(inner, txs);
        inner.drain(work)?;
    }
    Ok(())
}

/// (home cluster, current version id, its raw bytes, where they are if on disk)
type Current = (u32, Id, Vec<u8>, Option<(u32, u64)>);

impl Inner {
    /// A memory's home, current version id and raw bytes, if it is live.
    fn current_raw(&self, id: Id) -> Result<Option<Current>> {
        let Some(home) = self.locator.read().unwrap().memory(&id).map(|m| m.home) else { return Ok(None) };
        let Some(c) = self.cluster(home) else { return Ok(None) };
        let g = c.read().unwrap();
        let Some(e) = g.entries.get(&id)?.filter(|e| !e.deleted && !e.pointer) else { return Ok(None) };
        let raw = g.read_raw(e.segment_no, e.offset, &self.ctx)?;
        Ok(Some((home, id_at(&self.ctx.plain(&raw)?, 32), raw, Some((e.segment_no, e.offset)))))
    }

    /// Applies each inbox's new records, and moves its mark to where they end, all in one
    /// transaction. Runs with every shard paused.
    fn drain(&self, work: Vec<(Id, Vec<Record>, u64, String)>) -> Result<()> {
        let agent = self.clock.lock().unwrap().tick(now_micros()); // activity from any program
        let mut groups: BTreeMap<u32, Vec<Record>> = BTreeMap::new();
        let mut batch: HashMap<Id, Current> = HashMap::new();
        let (mut replaced, mut archived, mut drains, mut marks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (inbox, recs, end, mark) in work {
            drains.push(Entry::Drain { inbox, offset: end });
            marks.push((mark, mark_bytes(end)));
            for rec in recs {
                let id = rec.memory_id();
                let cur = match batch.get(&id) {
                    Some(c) => Some(c.clone()),
                    None => self.current_raw(id)?,
                };
                match rec {
                    Record::Version(v) => {
                        let m = NewMemory {
                            text: v.body.text.clone().unwrap_or_default(),
                            embedding: v.embedding.to_f32(),
                            class: v.class,
                            source_kind: v.source_kind,
                            trust: v.trust,
                            importance: v.importance,
                            provenance: v.body.provenance.clone().unwrap_or_default(),
                            session_no: v.session_no,
                            keep: v.body.keep.clone().unwrap_or_default(),
                            cache_key: v.body.cache_key,
                            links: v.body.links.clone().unwrap_or_default(),
                            entities: Vec::new(), // only checked here; the queued record keeps its keywords
                            sources: v.body.sources.clone().unwrap_or_default(),
                            terms: Vec::new(),
                            ttl_seconds: None,
                            media: v.body.media.clone(),
                        };
                        if v.embedding.spec() != self.ctx.embed || v.model_hash != self.manifest.model_hash() || self.check(&m).is_err() {
                            continue; // the owner checks trust exactly as for its own writes
                        }
                        let (home, rec) = match cur {
                            None if v.prev_version_id == [0; 16] => {
                                let home = match self.nearest(&m.embedding, 1).first() {
                                    Some((no, _)) => *no,
                                    None => self.make_cluster(&mut self.next_cluster_no.lock().unwrap())?,
                                };
                                (home, Record::Version(VersionRecord { cluster_no: home, ..v }))
                            }
                            // the trust rules again, on the owner's side: a guest's own check can't be relied on
                            Some((home, current, raw, _)) if v.prev_version_id == current && !self.ctx.frame(&raw).and_then(|n| self.ctx.parse(&raw[..n]).ok()).is_some_and(|r| matches!(&r, Record::Version(cv) if crate::surprise::may_replace(v.trust, &m.provenance, cv))) => {
                                (home, Record::Small(SmallRecord { source_kind: v.source_kind, trust: v.trust, memory_id: id, time: agent, body: SmallBody::Note { text: m.text, conflict: true } }))
                            }
                            Some((home, current, raw, at)) if v.prev_version_id == current => {
                                replaced.extend_from_slice(&raw);
                                let (segment_no, offset) = at.unwrap_or((0, 0)); // (0, 0): written earlier in this drain
                                archived.push(ArchivedVersion { version_id: current, cluster_no: home, segment_no, offset });
                                (home, Record::Version(VersionRecord { cluster_no: home, ..v }))
                            }
                            // someone changed the memory first: the queued version is kept as a note
                            Some((home, ..)) => (home, Record::Small(SmallRecord { source_kind: v.source_kind, trust: v.trust, memory_id: id, time: agent, body: SmallBody::Note { text: m.text, conflict: false } })),
                            None => continue, // a rewrite of a memory that is gone
                        };
                        if let Record::Version(nv) = &rec {
                            batch.insert(id, (home, nv.version_id, rec.encode(), None));
                        }
                        groups.entry(home).or_default().push(rec);
                    }
                    Record::Small(s) => {
                        let trusted = s.source_kind <= 5 && s.trust <= TRUST_CAP[s.source_kind as usize];
                        if let (Some((home, ..)), true, false) = (cur, trusted, matches!(s.body, SmallBody::Pointer { .. })) {
                            groups.entry(home).or_default().push(Record::Small(s));
                        }
                    }
                }
            }
        }
        self.journaled_many(groups.into_iter().collect(), replaced, archived, drains, marks)
    }

    /// A guest's view catches up with what the owner wrote, at most once per group commit: records
    /// past where it stopped in each cluster, and new archive blocks. When clusters or segments
    /// have come or gone, it reloads everything.
    // shortcut: lists every cluster folder per refresh; keep a change counter in a shared file
    // once stores reach thousands of clusters.
    pub(crate) fn refresh(&self) -> Result<()> {
        let Some(g) = &self.guest else { return Ok(()) };
        {
            let mut t = g.refreshed.lock().unwrap();
            if t.elapsed() < Duration::from_millis(self.manifest.durability.group_commit_ms) {
                return Ok(());
            }
            *t = Instant::now();
        }
        g.write_uses();
        // read before the segments: whatever the mark covers is already in them
        let mark = read_mark(&self.root.join(format!("inbox/{}.mark", hex16(&g.id))))?;
        let caught_up = self.on_disk().and_then(|d| match d {
            Some(d) => self.catch_up(&d).map(|_| true),
            None => Ok(false),
        });
        if !caught_up.unwrap_or(false) {
            let (clusters, locator, ..) = load(&self.root, &self.manifest, &self.ctx, false)?;
            *self.clusters.write().unwrap() = clusters.into_iter().map(|(n, c)| (n, Arc::new(RwLock::new(c)))).collect();
            *self.locator.write().unwrap() = locator;
        }
        g.mine.lock().unwrap().retain(|(end, _)| *end > mark);
        g.gone.lock().unwrap().retain(|(end, _)| *end > mark);
        Ok(())
    }

    /// Each cluster's segments on disk, or `None` if the cluster set changed or a segment this view
    /// knows was retired.
    fn on_disk(&self) -> Result<Option<BTreeMap<u32, Vec<u32>>>> {
        let mut out = BTreeMap::new();
        for e in fs::read_dir(self.root.join("clusters"))? {
            let e = e?;
            let Some(no) = e.file_name().to_str().and_then(|n| parse_name(n, "c", "")) else { continue };
            let mut segs = Vec::new();
            for s in fs::read_dir(e.path())? {
                if let Some(n) = s?.file_name().to_str().and_then(|n| parse_name(n, "s", ".vv")) {
                    segs.push(n);
                }
            }
            segs.sort_unstable();
            out.insert(no, segs);
        }
        let map = self.clusters.read().unwrap();
        let same = map.keys().eq(out.keys()) && map.iter().all(|(no, c)| c.read().unwrap().segments().iter().all(|s| out[no].contains(s)));
        Ok(same.then_some(out))
    }

    fn catch_up(&self, on_disk: &BTreeMap<u32, Vec<u32>>) -> Result<()> {
        let mut noted = false;
        for (no, c) in self.clusters.read().unwrap().iter() {
            let recs = c.write().unwrap().catch_up(&on_disk[no], &self.ctx)?;
            let mut loc = self.locator.write().unwrap();
            recs.iter().for_each(|(end, r)| loc.note(*no, *end, r));
            // uses move nothing: only versions, pointers and tombstones change a memory's home or pointer
            noted |= recs.iter().any(|(_, r)| !matches!(r, Record::Small(SmallRecord { body: SmallBody::Access | SmallBody::Uses { .. }, .. })));
        }
        if noted {
            // replayed cluster by cluster, so home and pointer come from the indexes
            let indexes = self.clusters.read().unwrap().iter().map(|(no, c)| Ok((*no, c.read().unwrap().entries.all()?))).collect::<Result<Vec<_>>>()?;
            crate::locator::settle(&mut self.locator.write().unwrap(), indexes.into_iter().map(Ok))?;
        }
        crate::locator::catch_up_archive(&mut self.locator.write().unwrap(), &self.root, &self.ctx)?;
        Ok(())
    }
}
