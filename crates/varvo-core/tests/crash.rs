//! kill -9 tests (slow): `cargo test --test crash -- --ignored`.
//! A child process writes and prints each memory id once its flush returned; the parent kills it
//! at a random moment, reopens the store, and checks every acknowledged memory is there and intact.

use varvo_core::format::*;
use varvo_core::{Manifest, Store};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

const ENV: &str = "VARVO_CRASH_DIR";
const DIMS: u16 = 8;

fn hex(id: &Id) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

fn version(id: Id) -> Record {
    Record::Version(VersionRecord {
        class: 0,
        level: 0,
        source_kind: 0,
        trust: 3,
        older_in_archive: false,
        memory_id: id,
        version_id: new_id(),
        prev_version_id: [0; 16],
        created_at: 0,
        first_seen: 0,
        last_access: [0; 3],
        access_count: 0,
        strength: 0.0,
        expires_at: 0,
        model_hash: [0; 8],
        cluster_no: 0,
        importance: 0,
        session_no: 0,
        embedding: Embedding::from_f32_f16(&(0..DIMS).map(|i| (id[15] as f32 + i as f32).cos()).collect::<Vec<_>>()),
        body: Body::text(&format!("memory {}", hex(&id))),
    })
}

/// Runs only as the child of `kill_9_never_loses_an_acknowledged_write`.
#[test]
#[ignore]
fn child_writer() {
    let Ok(dir) = std::env::var(ENV) else { return };
    let root = std::path::Path::new(&dir);
    let s = if root.join("MANIFEST").exists() {
        Store::open(root).unwrap()
    } else {
        let mut m = Manifest::new("crash-embed", DIMS, new_id(), 0);
        m.segments.seal_bytes = 8192;
        Store::create(root, &m).unwrap()
    };
    while s.clusters().len() < 4 {
        s.create_cluster().unwrap();
    }
    let mut out = std::io::stdout().lock();
    loop {
        let batch: Vec<Id> = (0..500).map(|_| new_id()).collect();
        let pending: Vec<_> = batch.iter().map(|id| s.append_unchecked(1 + id[15] as u32 % 4, version(*id))).collect();
        for p in pending {
            p.wait().unwrap(); // acknowledged only after its group commit
        }
        for id in &batch {
            writeln!(out, "ack {}", hex(id)).unwrap();
        }
        out.flush().unwrap();
    }
}

#[test]
#[ignore]
fn kill_9_never_loses_an_acknowledged_write() {
    let dir = std::env::temp_dir().join(format!("varvo-crash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut acked: Vec<String> = Vec::new();
    for run in 0..30 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_writer", "--ignored", "--nocapture"])
            .env(ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = seen.clone();
        let reader = std::thread::spawn(move || {
            BufReader::new(stdout)
                .lines()
                .map_while(|l| l.ok())
                // only acks count: the harness's own "running 1 test" comes first
                .filter_map(|l| l.strip_prefix("ack ").map(str::to_owned))
                .inspect(|_| { counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed); })
                .collect::<Vec<_>>()
        });
        if run == 0 {
            // a busy machine can take longer than any fixed delay to start the child: wait for its first ack
            let t = std::time::Instant::now();
            while seen.load(std::sync::atomic::Ordering::Relaxed) == 0 && t.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        std::thread::sleep(Duration::from_millis(if run == 0 { 1000 } else { 50 + new_id()[15] as u64 * 2 }));
        child.kill().unwrap(); // SIGKILL on Unix
        child.wait().unwrap();
        let got = reader.join().unwrap();
        assert!(!got.is_empty() || run > 0, "child wrote nothing in its first second; is it running?");
        acked.extend(got);

        let s = Store::open(&dir).unwrap();
        let found: std::collections::HashMap<String, (u32, IndexEntry)> =
            s.clusters().into_iter().flat_map(|c| c.index.entries.into_iter().map(move |(id, e)| (hex(&id), (c.no, e)))).collect();
        for h in &acked {
            let &(c, e) = found.get(h).unwrap_or_else(|| panic!("run {run}: acknowledged memory {h} lost"));
            let Record::Version(v) = s.read_record(c, e.segment_no, e.offset).unwrap() else { panic!("not a version") };
            assert_eq!(v.body.text.unwrap(), format!("memory {h}"), "run {run}: memory {h} wrong");
        }
    }
    eprintln!("{} acknowledged memories across 30 kills, none lost or wrong", acked.len());
    std::fs::remove_dir_all(&dir).unwrap();
}

const REWRITE_ENV: &str = "VARVO_REWRITE_DIR";

struct AlwaysContradicts;
impl varvo_core::Judge for AlwaysContradicts {
    fn judge(&self, _: &str, _: &str) -> varvo_core::Outcome {
        varvo_core::Outcome::Contradicts
    }
}

fn rewrite_mem(text: String) -> varvo_core::NewMemory {
    let seed = new_id();
    let embedding = (0..DIMS as usize).map(|i| seed[8 + i] as f32 - 127.5).collect();
    varvo_core::NewMemory { text, embedding, class: 0, source_kind: 0, trust: 3, importance: 0, provenance: r#"{"origin":"crash"}"#.into(), session_no: 0, keep: Vec::new(), cache_key: None, links: Vec::new(), entities: Vec::new(), sources: Vec::new(), terms: Vec::new(), ttl_seconds: None, media: None }
}

/// Runs only as the child of `kill_9_during_rewrites_applies_each_fully_or_not_at_all`.
/// Prints every live memory at start, then rewrites memories back to back, printing before and after.
#[test]
#[ignore]
fn child_rewriter() {
    let Ok(dir) = std::env::var(REWRITE_ENV) else { return };
    let root = std::path::Path::new(&dir);
    let s = if root.join("MANIFEST").exists() {
        Store::open(root).unwrap()
    } else {
        let mut m = Manifest::new("crash-embed", DIMS, new_id(), 0);
        m.segments.seal_bytes = 8192;
        Store::create(root, &m).unwrap()
    };
    let mut out = std::io::stdout().lock();
    if s.clusters().is_empty() {
        let pending: Vec<_> = (0..40).map(|i| s.write(&rewrite_mem(format!("seed {i}"))).unwrap().1).collect();
        for p in pending {
            p.wait().unwrap();
        }
    }
    let ids: Vec<Id> = s.clusters().iter().flat_map(|c| c.index.entries.iter().filter(|(_, e)| !e.pointer && !e.deleted).map(|(id, _)| *id)).collect();
    for id in &ids {
        writeln!(out, "have {} {}", hex(id), s.current(*id).unwrap().unwrap().2.body.text.unwrap()).unwrap();
    }
    out.flush().unwrap();
    for n in 0..u64::MAX {
        let id = ids[new_id()[15] as usize % ids.len()];
        let text = format!("v{n} {}", hex(&new_id()));
        writeln!(out, "try {} {text}", hex(&id)).unwrap();
        out.flush().unwrap();
        if let varvo_core::Action::Rewritten { .. } = s.rewrite_on_surprise(id, &rewrite_mem(text.clone()), &AlwaysContradicts).unwrap() {
            writeln!(out, "ok {} {text}", hex(&id)).unwrap();
            out.flush().unwrap();
        }
    }
}

#[test]
#[ignore]
fn kill_9_during_rewrites_applies_each_fully_or_not_at_all() {
    use std::collections::{HashMap, HashSet};
    let dir = std::env::temp_dir().join(format!("varvo-crash-rewrite-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut given: HashMap<String, Vec<String>> = HashMap::new(); // every text a memory was given, in order
    let mut last_ok: HashMap<String, String> = HashMap::new();
    let (mut checked, mut oks, mut in_flight) = (0, 0, 0);
    // a watcher across every kill: each version reported once, every acknowledged rewrite among them
    let (mut watch, mut reported) = (varvo_core::watch::Watch::default(), HashMap::new());
    for run in 0..30 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_rewriter", "--ignored", "--nocapture"])
            .env(REWRITE_ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = seen.clone();
        let reader = std::thread::spawn(move || {
            BufReader::new(stdout)
                .lines()
                .map_while(|l| l.ok())
                // only the child's lines count: the harness's own "running 1 test" comes first
                .filter(|l| ["have ", "try ", "ok "].iter().any(|p| l.starts_with(p)))
                .inspect(|_| { counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed); })
                .collect::<Vec<_>>()
        });
        if run == 0 {
            // a busy machine can take longer than any fixed delay to start the child: wait for its first ack
            let t = std::time::Instant::now();
            while seen.load(std::sync::atomic::Ordering::Relaxed) == 0 && t.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        std::thread::sleep(Duration::from_millis(if run == 0 { 600 } else { 50 + new_id()[15] as u64 * 2 }));
        child.kill().unwrap();
        child.wait().unwrap();
        let lines = reader.join().unwrap();
        in_flight += lines.last().is_some_and(|l| l.starts_with("try ")) as u32;
        for line in lines {
            let Some((kind, rest)) = line.split_once(' ') else { continue };
            let Some((id, text)) = rest.split_once(' ') else { continue };
            match kind {
                "have" | "try" => {
                    let texts = given.entry(id.into()).or_default();
                    if !texts.iter().any(|t| t == text) {
                        texts.push(text.into());
                    }
                }
                "ok" => {
                    oks += 1;
                    last_ok.insert(id.into(), text.into());
                }
                _ => {}
            }
        }
        assert!(!given.is_empty(), "child wrote nothing; is it running?");

        let s = Store::open(&dir).unwrap();
        assert_eq!(std::fs::read_dir(dir.join("journal")).unwrap().count(), 0, "run {run}: journal not cleared");
        for c in s.changes(&mut watch, true).unwrap() {
            let (h, text) = (hex(&c.memory_id), c.text.unwrap_or_default());
            assert!(given.get(&h).is_some_and(|t| t.contains(&text)), "run {run}: a change to {h} with text it was never given: {text}");
            assert!(reported.insert(c.version_id.unwrap(), text).is_none(), "run {run}: a version of {h} reported twice");
        }
        for (h, ok) in &last_ok {
            assert!(reported.values().any(|t| t == ok), "run {run}: acknowledged rewrite of {h} not reported");
        }
        let mut archived = HashSet::new();
        if let Ok(b) = std::fs::read(dir.join("archive/a00000001.vv")) {
            let (mut o, keys) = (40, varvo_core::store::test_keys(s.manifest()));
            while let Some((n, raw)) = read_block_with(&b[o..], keys.as_deref()) {
                archived.insert(<Id>::try_from(&raw[32..48]).unwrap()); // rewrites archive one version per block
                o += n;
            }
            assert_eq!(o, b.len(), "run {run}: archive has a torn tail after recovery");
        }
        for (h, texts) in &given {
            let id: Id = (0..16).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect::<Vec<_>>().try_into().unwrap();
            let (_, _, v) = s.current(id).unwrap().unwrap_or_else(|| panic!("run {run}: memory {h} lost"));
            let text = v.body.text.unwrap();
            let at = texts.iter().position(|t| *t == text).unwrap_or_else(|| panic!("run {run}: {h} holds text it was never given: {text}"));
            if let Some(ok) = last_ok.get(h) {
                assert!(at >= texts.iter().position(|t| t == ok).unwrap(), "run {run}: acknowledged rewrite of {h} lost");
            }
            assert!(!archived.contains(&v.version_id), "run {run}: {h}'s current version is archived: half applied");
            assert!(reported.contains_key(&v.version_id), "run {run}: {h}'s current version never reported");
            if v.prev_version_id != [0; 16] {
                assert!(archived.contains(&v.prev_version_id), "run {run}: {h} was rewritten but its old version is not archived");
            }
            checked += 1;
        }
    }
    assert!(in_flight >= 10, "only {in_flight} kills caught a rewrite in flight");
    eprintln!("{oks} acknowledged rewrites; {in_flight} of 30 kills hit a rewrite in flight; {checked} memory checks: every rewrite fully applied or absent");
    std::fs::remove_dir_all(&dir).unwrap();
}

const SLEEP_ENV: &str = "VARVO_SLEEP_DIR";
const FILLER: &str = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon";

fn original(h: &str) -> String {
    format!("memory {h} {FILLER}")
}

/// Runs only as the child of `kill_9_during_sleep_loses_nothing`: write, use, let time pass, sleep.
#[test]
#[ignore]
fn child_sleeper() {
    let Ok(dir) = std::env::var(SLEEP_ENV) else { return };
    let root = std::path::Path::new(&dir);
    let s = if root.join("MANIFEST").exists() {
        Store::open(root).unwrap()
    } else {
        let mut m = Manifest::new("crash-embed", DIMS, new_id(), 0);
        m.segments.seal_bytes = 8192;
        (m.clusters.target_records, m.clusters.split_at, m.clusters.merge_below) = (16, 32, 4);
        m.sleep.merge_similarity = 0.9;
        m.recall.vector_bits = std::env::var("VARVO_CRASH_BITS").ok().and_then(|b| b.parse().ok()).unwrap_or(8);
        Store::create(root, &m).unwrap()
    };
    let mut out = std::io::stdout().lock();
    for round in 0..u64::MAX {
        let batch: Vec<(Id, varvo_core::Pending)> = (0..40)
            .map(|i| {
                let seed = new_id();
                let topic = (round as usize * 3 + i) % 5;
                let embedding = (0..DIMS as usize).map(|d| if d == topic { 4.0 } else { 0.0 } + seed[d] as f32 / 512.0).collect();
                let id_text = original(&hex(&seed));
                let (id, p) = s.write(&varvo_core::NewMemory { text: id_text, embedding, trust: 3, provenance: r#"{"origin":"crash"}"#.into(), ..Default::default() }).unwrap();
                writeln!(out, "text {} {}", hex(&id), hex(&seed)).unwrap();
                (id, p)
            })
            .collect();
        for (id, p) in batch {
            p.wait().unwrap();
            writeln!(out, "ack {}", hex(&id)).unwrap();
        }
        out.flush().unwrap();
        s.advance_agent_clock(30 * 3_600_000_000);
        writeln!(out, "sleep").unwrap();
        out.flush().unwrap();
        s.sleep(&varvo_core::Truncate).unwrap();
        writeln!(out, "slept").unwrap();
        out.flush().unwrap();
    }
}

#[test]
#[ignore]
fn kill_9_during_sleep_loses_nothing() {
    sleep_crash(8);
}

/// The same with 4-bit vectors files: the caches sleep writes are
/// the other encoding, and recall rescores from the records.
#[test]
#[ignore]
fn kill_9_during_sleep_with_4_bit_vectors_loses_nothing() {
    sleep_crash(4);
}

/// Every live pointer, by memory: (the cluster it is in, the home it names).
fn pointers_of(s: &Store) -> std::collections::HashMap<Id, Vec<(u32, u32)>> {
    let mut out: std::collections::HashMap<Id, Vec<(u32, u32)>> = std::collections::HashMap::new();
    for c in s.clusters() {
        for seg in &c.segments {
            let b = std::fs::read(s.root().join(format!("clusters/c{:08x}/s{seg:08x}.vv", c.no))).unwrap();
            for (off, r) in scan_segment_with(&b, s.manifest().embed_spec(), 1 << 20, varvo_core::store::test_keys(s.manifest()).as_deref()).unwrap().records {
                let live = c.index.entries.get(&r.memory_id()).is_some_and(|e| e.pointer && !e.deleted && (e.segment_no, e.offset) == (*seg, off));
                if let (true, Record::Small(SmallRecord { memory_id, body: SmallBody::Pointer { home_cluster, .. }, .. })) = (live, r) {
                    out.entry(memory_id).or_default().push((c.no, home_cluster));
                }
            }
        }
    }
    out
}

fn sleep_crash(bits: u8) {
    use std::collections::HashMap;
    let dir = std::env::temp_dir().join(format!("varvo-crash-sleep-{bits}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (mut seeds, mut acked): (HashMap<String, String>, Vec<String>) = (HashMap::new(), Vec::new());
    let (mut in_sleep, mut checks, mut derived) = (0, 0, 0);
    for run in 0..30 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_sleeper", "--ignored", "--nocapture"])
            .env(SLEEP_ENV, &dir)
            .env("VARVO_CRASH_BITS", bits.to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let seen = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = seen.clone();
        let reader = std::thread::spawn(move || {
            BufReader::new(stdout)
                .lines()
                .map_while(|l| l.ok())
                // only the child's lines count: the harness's own "running 1 test" comes first
                .filter(|l| ["text ", "ack ", "sleep", "slept"].iter().any(|p| l.starts_with(p)))
                .inspect(|_| {
                    counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                })
                .collect::<Vec<_>>()
        });
        if run == 0 {
            // a busy machine can take longer than any fixed delay to start the child: wait for its first ack
            let t = std::time::Instant::now();
            while seen.load(std::sync::atomic::Ordering::Relaxed) == 0 && t.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        // a loaded machine can let every short kill land before a sleep finishes: then wait longer
        let wait = if run == 0 { 1500 } else if derived == 0 && run >= 10 { 3000 } else { 100 + new_id()[15] as u64 * 3 };
        std::thread::sleep(Duration::from_millis(wait));
        child.kill().unwrap();
        child.wait().unwrap();
        let lines = reader.join().unwrap();
        in_sleep += lines.last().is_some_and(|l| l == "sleep") as u32;
        for l in &lines {
            let mut w = l.split(' ');
            match (w.next(), w.next(), w.next()) {
                (Some("text"), Some(id), Some(seed)) => drop(seeds.insert(id.into(), seed.into())),
                (Some("ack"), Some(id), None) => acked.push(id.into()),
                _ => {}
            }
        }
        assert!(!acked.is_empty(), "child acknowledged nothing; is it running?");

        let s = Store::open(&dir).unwrap();
        assert_eq!(std::fs::read_dir(dir.join("journal")).unwrap().count(), 0, "run {run}: journal not cleared");
        let parse = |h: &str| -> Id { (0..16).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect::<Vec<_>>().try_into().unwrap() };
        for h in &acked {
            let want = original(&seeds[h]);
            let (_, _, v) = s.current(parse(h)).unwrap().unwrap_or_else(|| panic!("run {run}: acknowledged memory {h} lost"));
            let text = v.body.text.clone().unwrap();
            if text.is_empty() {
                let m = v.body.links.as_ref().and_then(|l| l.first()).unwrap_or_else(|| panic!("run {run}: {h} emptied without a merge"));
                let (_, _, mv) = s.current(*m).unwrap().unwrap_or_else(|| panic!("run {run}: {h} merged into a memory that is gone"));
                assert!(mv.body.text.unwrap().contains(&format!("memory {}", seeds[h])), "run {run}: merged text lost {h}");
                derived += 1;
            } else {
                let (t, o): (Vec<&str>, Vec<&str>) = (text.split_whitespace().collect(), want.split_whitespace().collect());
                assert!(t.len() <= o.len() && t == o[..t.len()], "run {run}: {h} holds {text:?}");
                derived += (t.len() < o.len()) as u32;
            }
            checks += 1;
        }
        // pointers a kill lost are found again: after one sleep, each live memory has one, naming its home
        s.sleep(&varvo_core::Truncate).unwrap();
        let (ps, many) = (pointers_of(&s), s.clusters().len() > 1);
        for h in &acked {
            if let Some((home, ..)) = s.current(parse(h)).unwrap() {
                let p = ps.get(&parse(h)).cloned().unwrap_or_default();
                assert!(p.iter().all(|x| x.1 == home) && (p.len() == 1 || (!many && p.is_empty())), "run {run}: {h} at home {home} has pointers {p:?}");
            }
        }
        s.close().unwrap();
    }
    assert!(in_sleep >= 5, "only {in_sleep} kills landed in a sleep");
    assert!(derived > 0, "nothing faded or merged; the test did not exercise sleep");
    eprintln!("{} acknowledged memories; {in_sleep} of 30 kills landed in a sleep; {checks} checks, {derived} of them on faded or merged memories: nothing lost", acked.len());
    std::fs::remove_dir_all(&dir).unwrap();
}

const ENCRYPT_ENV: &str = "VARVO_CRASH_ENCRYPT";

/// Runs only as the child of `kill_9_during_an_encrypting_copy_leaves_the_plain_store_whole`.
#[test]
#[ignore]
fn child_encrypter() {
    let Ok(dir) = std::env::var(ENCRYPT_ENV) else { return };
    let root = std::path::Path::new(&dir);
    println!("go");
    std::io::stdout().flush().unwrap();
    Store::encrypt_into(&root.join("plain"), &root.join("sealed"), varvo_core::Key::External { id: "k", key: &[9; 32] }).unwrap();
    println!("done");
}

#[test]
#[ignore]
fn kill_9_during_an_encrypting_copy_leaves_the_plain_store_whole() {
    if cfg!(feature = "test-encrypt") {
        return; // no plain store there
    }
    let dir = std::env::temp_dir().join(format!("varvo-crash-encrypt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let plain = dir.join("plain");
    let mut m = Manifest::new("crash-embed", DIMS, new_id(), 0);
    (m.segments.seal_bytes, m.clusters.target_records) = (16384, 200);
    let s = Store::create(&plain, &m).unwrap();
    let texts: Vec<varvo_core::NewMemory> = (0..4000u32)
        .map(|i| varvo_core::NewMemory { text: format!("memory {i} {FILLER}"), embedding: (0..DIMS).map(|d| ((i * 7 + d as u32) as f32 * 0.31).sin()).collect(), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() })
        .collect();
    let ids = s.write_many(&texts).unwrap();
    s.sleep(&varvo_core::Keep).unwrap();
    s.close().unwrap();
    let segments = || -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut out: Vec<_> = std::fs::read_dir(plain.join("clusters")).unwrap().flat_map(|c| std::fs::read_dir(c.unwrap().path()).unwrap()).map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_string_lossy().starts_with('s')).map(|p| (p.clone(), std::fs::read(&p).unwrap())).collect();
        out.sort();
        out
    };
    let key = varvo_core::Key::External { id: "k", key: &[9; 32] };
    let mut finished = 0;
    for run in 0..12 {
        let _ = std::fs::remove_dir_all(dir.join("sealed"));
        let before = segments();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_encrypter", "--ignored", "--nocapture"])
            .env(ENCRYPT_ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        while lines.next().is_some_and(|l| l.unwrap() != "go") {}
        std::thread::sleep(Duration::from_millis(run * 25));
        child.kill().unwrap();
        child.wait().unwrap();
        // the plain store: every memory, and segments byte for byte as they were
        assert_eq!(segments(), before, "run {run}: the plain store's segments changed");
        let s = unlocked(|| Store::open(&plain));
        assert_eq!(s.memories().unwrap().len(), ids.len(), "run {run}");
        drop(s);
        // the copy: whole and opening, or deleted and made again
        let sealed = dir.join("sealed");
        let opened = sealed.join("MANIFEST").exists() && Store::open_with_key(&sealed, key).map(|s| s.memories().map(|m| m.len()).unwrap_or(0) == ids.len()).unwrap_or(false);
        if opened {
            finished += 1;
        } else {
            let _ = std::fs::remove_dir_all(&sealed);
            assert_eq!(unlocked(|| Store::encrypt_into(&plain, &sealed, key)).memories, ids.len(), "run {run}: again after the crash");
        }
    }
    assert!(finished < 12, "every copy finished before the kill: the test never crashed one");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `f`'s result, tried again for up to 2 s while it is `Locked`: tests run in parallel, and a
/// child another test spawns holds a copy of every open file until it execs, the lock's included.
fn unlocked<T>(f: impl Fn() -> std::result::Result<T, varvo_core::Error>) -> T {
    for _ in 0..200 {
        match f() {
            Err(varvo_core::Error::Locked) => std::thread::sleep(Duration::from_millis(10)),
            r => return r.unwrap(),
        }
    }
    f().unwrap()
}

const COLD_ENV: &str = "VARVO_CRASH_COLD";

/// Runs only as the child of `kill_9_during_offload_and_fetch_loses_no_archived_version`.
#[test]
#[ignore]
fn child_offloader() {
    let Ok(dir) = std::env::var(COLD_ENV) else { return };
    let root = std::path::Path::new(&dir);
    let s = Store::open(&root.join("store")).unwrap();
    s.set_cold_archive(std::sync::Arc::new(varvo_core::ColdFolder(root.join("far")))).unwrap();
    println!("go");
    std::io::stdout().flush().unwrap();
    loop {
        s.offload_archive().unwrap();
        s.fetch_archive().unwrap();
    }
}

#[test]
#[ignore]
fn kill_9_during_offload_and_fetch_loses_no_archived_version() {
    struct Contradicts;
    impl varvo_core::Judge for Contradicts {
        fn judge(&self, _: &str, _: &str) -> varvo_core::Outcome {
            varvo_core::Outcome::Contradicts
        }
    }
    let dir = std::env::temp_dir().join(format!("varvo-crash-cold-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let root = dir.join("store");
    let mut m = Manifest::new("crash-embed", DIMS, new_id(), 0);
    m.archive.file_mb = 0; // a file per sleep that archives
    let s = Store::create(&root, &m).unwrap();
    let emb = |i: u32| (0..DIMS).map(|d| ((i * 7 + d as u32) as f32 * 0.31).sin()).collect::<Vec<f32>>();
    let mem = |text: String, i: u32| varvo_core::NewMemory { text, embedding: emb(i), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() };
    let ids = s.write_many(&(0..40u32).map(|i| mem(format!("old {i} {FILLER}"), i)).collect::<Vec<_>>()).unwrap();
    for (i, id) in ids.iter().enumerate() {
        s.rewrite_on_surprise(*id, &mem(format!("new {i}"), i as u32 + 1000), &Contradicts).unwrap();
        if i % 2 == 1 {
            s.sleep(&varvo_core::Keep).unwrap();
        }
    }
    s.close().unwrap();
    varvo_core::cold::set_default(Some(std::sync::Arc::new(varvo_core::ColdFolder(dir.join("far")))));
    for run in 0..12 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_offloader", "--ignored", "--nocapture"])
            .env(COLD_ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        while lines.next().is_some_and(|l| l.unwrap() != "go") {}
        std::thread::sleep(Duration::from_millis(run * 15));
        child.kill().unwrap();
        child.wait().unwrap();
        // every archived version reads back, hot or through its stub; then both directions work
        let s = Store::open(&root).unwrap();
        s.set_cold_archive(std::sync::Arc::new(varvo_core::ColdFolder(dir.join("far")))).unwrap();
        for (i, id) in ids.iter().enumerate() {
            let v = s.recall_detail(*id, None).unwrap().unwrap_or_else(|| panic!("run {run}: memory {i} lost its archived version"));
            assert!(v.body.text.unwrap().starts_with(&format!("old {i} ")), "run {run}");
        }
        s.offload_archive().unwrap();
        s.fetch_archive().unwrap();
        s.close().unwrap();
    }
    varvo_core::cold::set_default(None);
    std::fs::remove_dir_all(&dir).unwrap();
}

const MIGRATE_ENV: &str = "VARVO_CRASH_MIGRATE";

/// Runs only as the child of `kill_9_during_a_migration_leaves_the_silt_store_whole`: migrates
/// the Silt store again and again, each time into a new folder, until it is killed.
#[test]
#[ignore]
fn child_migrator() {
    let Ok(dir) = std::env::var(MIGRATE_ENV) else { return };
    let root = std::path::Path::new(&dir);
    println!("go");
    std::io::stdout().flush().unwrap();
    for n in 0.. {
        Store::migrate(&root.join("silt"), &root.join(format!("v{n}")), None).unwrap();
    }
}

#[test]
#[ignore]
fn kill_9_during_a_migration_leaves_the_silt_store_whole() {
    let dir = std::env::temp_dir().join(format!("varvo-crash-migrate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("silt");
    std::fs::create_dir_all(&dir).unwrap();
    let status = Command::new("cp").arg("-R").arg(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/silt-stores/plain")).arg(&src).status().unwrap();
    assert!(status.success());
    let files = || -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut out: Vec<_> = Command::new("find").arg(&src).args(["-type", "f", "!", "-name", "OWNER"]).output().unwrap().stdout.split(|b| *b == b'\n').filter(|l| !l.is_empty()).map(|l| std::path::PathBuf::from(String::from_utf8_lossy(l).into_owned())).map(|p| (p.clone(), std::fs::read(&p).unwrap())).collect();
        out.sort();
        out
    };
    let before = files();
    let (mut whole, mut cut) = (0, 0);
    // a fast machine can finish copies between kills: keep killing, at times spread finely, until
    // a kill has landed both inside a copy and between copies
    for run in 0..200u64 {
        if run >= 24 && cut > 0 && whole > 0 {
            break;
        }
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_migrator", "--ignored", "--nocapture"])
            .env(MIGRATE_ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        while lines.next().is_some_and(|l| l.unwrap() != "go") {}
        std::thread::sleep(Duration::from_micros(run * 7_919 % 312_000));
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(files(), before, "run {run}: the Silt store changed");
        // every copy: whole and opening with all its memories, or without MANIFEST and made again
        let copies: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.file_name().unwrap().to_string_lossy().starts_with('v')).collect();
        for c in copies {
            if c.join("MANIFEST").exists() {
                let s = Store::open(&c).unwrap();
                assert_eq!(s.get_state("step").unwrap().map(|(v, _)| v).as_deref(), Some("3"), "run {run}: {}", c.display());
                s.close().unwrap();
                whole += 1;
            } else {
                std::fs::remove_dir_all(&c).unwrap();
                assert!(Store::migrate(&src, &c, None).unwrap().memories > 0, "run {run}: again after the crash");
                cut += 1;
            }
            std::fs::remove_dir_all(&c).unwrap();
        }
    }
    assert!(cut > 0 && whole > 0, "{whole} whole, {cut} cut: the kills never landed in a copy");
    std::fs::remove_dir_all(&dir).unwrap();
}

const PURGE_ENV: &str = "VARVO_CRASH_PURGE";

/// Runs only as the child of `kill_9_during_purges_leaves_no_deleted_text`: writes a marked
/// memory, rewrites it (an archived version), deletes it and sleeps, until killed. Prints each
/// marker once its delete has returned.
#[test]
#[ignore]
fn child_purger() {
    let Ok(dir) = std::env::var(PURGE_ENV) else { return };
    struct Contradicts;
    impl varvo_core::Judge for Contradicts {
        fn judge(&self, _: &str, _: &str) -> varvo_core::Outcome {
            varvo_core::Outcome::Contradicts
        }
    }
    let s = Store::open(std::path::Path::new(&dir)).unwrap();
    let n: u32 = std::env::var("VARVO_CRASH_RUN").unwrap().parse().unwrap();
    let emb = |i: u32| (0..DIMS).map(|d| ((i * 7 + d as u32) as f32 * 0.31).sin()).collect::<Vec<f32>>();
    let mem = |text: String, i: u32| varvo_core::NewMemory { text, embedding: emb(i), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() };
    println!("go");
    std::io::stdout().flush().unwrap();
    for i in 0.. {
        let mark = format!("gone{n}x{i}q");
        let (id, p) = s.write(&mem(format!("{mark} {FILLER}"), i)).unwrap();
        p.wait().unwrap();
        s.rewrite_on_surprise(id, &mem(format!("{mark} again"), i + 1), &Contradicts).unwrap();
        s.flush().unwrap();
        s.delete(id).unwrap();
        println!("{mark}");
        std::io::stdout().flush().unwrap();
        s.sleep(&varvo_core::Keep).unwrap();
    }
}

#[test]
#[ignore]
fn kill_9_during_purges_leaves_no_deleted_text() {
    let dir = std::env::temp_dir().join(format!("varvo-crash-purge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let s = Store::create(&dir, &Manifest::new("crash-embed", DIMS, new_id(), 0)).unwrap();
    let keep = s.write_many(&(0..20u32).map(|i| varvo_core::NewMemory { text: format!("kept {i} {FILLER}"), embedding: (0..DIMS).map(|d| ((i + d as u32) as f32).cos()).collect(), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }).collect::<Vec<_>>()).unwrap();
    s.close().unwrap();
    let mut marks = Vec::new();
    for run in 0..16u64 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_purger", "--ignored", "--nocapture"])
            .env(PURGE_ENV, &dir)
            .env("VARVO_CRASH_RUN", run.to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        while lines.next().is_some_and(|l| l.unwrap() != "go") {}
        let reader = std::thread::spawn(move || lines.map_while(|l| l.ok()).collect::<Vec<String>>());
        std::thread::sleep(Duration::from_millis(40 + run * 23));
        child.kill().unwrap();
        child.wait().unwrap();
        marks.extend(reader.join().unwrap());
        // the next sleep finishes whatever purge the kill cut short
        let s = Store::open(&dir).unwrap();
        s.sleep(&varvo_core::Keep).unwrap();
        for id in &keep {
            assert!(s.current(*id).unwrap().is_some(), "run {run}: a kept memory was lost");
        }
        s.close().unwrap();
        for m in &marks {
            assert_eq!(varvo_core::files_holding(&dir, m.as_bytes()).unwrap(), Vec::<std::path::PathBuf>::new(), "run {run}: {m} was deleted");
        }
    }
    assert!(!marks.is_empty(), "no delete ran");
    std::fs::remove_dir_all(&dir).unwrap();
}

const TOKENS_ENV: &str = "VARVO_CRASH_TOKENS";

/// A memory's token vectors, made from its id: 40 tokens of 8 numbers.
fn token_rows(id: &Id) -> Vec<f32> {
    (0..40 * 8).map(|j| (id[j % 16] as f32 - 128.0) / 64.0 + (j / 16) as f32 / 100.0).collect()
}

/// Runs only as the child of `kill_9_during_token_writes_and_merges_never_serves_wrong_vectors`:
/// keep, write, delete one, sleep (merges and purges), again and again.
#[test]
#[ignore]
fn child_token_keeper() {
    let Ok(dir) = std::env::var(TOKENS_ENV) else { return };
    let root = std::path::Path::new(&dir);
    let s = if root.join("MANIFEST").exists() {
        Store::open(root).unwrap()
    } else {
        let mut m = Manifest::new("crash-embed", DIMS, new_id(), 0);
        (m.tokens.free_floor_percent, m.tokens.free_floor_mb, m.tokens.generation_mb) = (0.0, 0, 1);
        Store::create(root, &m).unwrap()
    };
    let mut out = std::io::stdout().lock();
    for round in 0..u64::MAX {
        let ids = s.write_many(&(0..20).map(|i| varvo_core::NewMemory { text: format!("note {round} {i}"), embedding: (0..DIMS).map(|d| ((d as u64 + round) % 3) as f32).collect(), trust: 3, provenance: r#"{"origin":"crash"}"#.into(), ..Default::default() }).collect::<Vec<_>>()).unwrap();
        let at: Vec<(Id, Id)> = ids.iter().map(|id| (*id, s.current(*id).unwrap().unwrap().2.version_id)).collect();
        let rows: Vec<Vec<f32>> = at.iter().map(|(id, _)| token_rows(id)).collect();
        let items: Vec<(Id, Id, &[f32])> = at.iter().zip(&rows).map(|((id, v), r)| (*id, *v, &r[..])).collect();
        s.keep_token_vectors("colbert", 8, &items).unwrap();
        s.save_tokens_for_tests();
        for (id, v) in &at {
            writeln!(out, "kept {} {}", hex(id), hex(v)).unwrap();
        }
        if round % 3 == 2 {
            s.delete(at[0].0).unwrap();
        }
        out.flush().unwrap();
        s.sleep(&varvo_core::Truncate).unwrap(); // merges past four small generations, purges
    }
}

#[test]
#[ignore]
fn kill_9_during_token_writes_and_merges_never_serves_wrong_vectors() {
    let dir = std::env::temp_dir().join(format!("varvo-crash-tokens-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let parse = |h: &str| -> Id { (0..16).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect::<Vec<_>>().try_into().unwrap() };
    let mut kept = Vec::new();
    let (mut hits, mut misses) = (0, 0);
    for run in 0..20 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_token_keeper", "--ignored", "--nocapture"])
            .env(TOKENS_ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let reader = std::thread::spawn(move || BufReader::new(stdout).lines().map_while(|l| l.ok()).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(if run == 0 { 1500 } else { 150 + new_id()[15] as u64 * 2 }));
        child.kill().unwrap();
        child.wait().unwrap();
        for l in reader.join().unwrap() {
            let w: Vec<&str> = l.split(' ').collect();
            if let ["kept", id, v] = w[..] {
                kept.push((parse(id), parse(v)));
            }
        }
        let s = unlocked(|| Store::open(&dir));
        let got = s.token_vectors("colbert", 8, &kept).unwrap();
        for ((id, _), g) in kept.iter().zip(&got) {
            match g {
                Some(r) => {
                    let want = token_rows(id);
                    assert!(r.len() == want.len() && r.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 2.0 / 127.0 * 2.0), "run {run}: wrong vectors served");
                    hits += 1;
                }
                None => misses += 1,
            }
        }
        s.close().unwrap();
    }
    assert!(hits > 0, "nothing was ever served: the test did not exercise the cache");
    eprintln!("{} kept, {hits} served right after a kill, {misses} misses, nothing wrong", kept.len());
    std::fs::remove_dir_all(&dir).unwrap();
}

const KV_ENV: &str = "VARVO_CRASH_KV";

/// A memory's KV bytes, made from its id: 64 KB.
fn kv_bytes(id: &Id) -> Vec<u8> {
    (0..64 << 10).map(|j: usize| id[j % 16] ^ (j / 16) as u8).collect()
}

/// A prompt start's KV bytes, made from its number: 32 KB.
fn start_bytes(n: u64) -> Vec<u8> {
    (0..32 << 10).map(|j: usize| (j as u64 * 31 + n * 7) as u8).collect()
}

/// Runs only as the child of `kill_9_during_kv_puts_and_evictions_never_serves_wrong_bytes`: put
/// memories' KV and a prompt start's, delete one, sleep (purges, evicts past a 1 MB budget), again and again.
#[test]
#[ignore]
fn child_kv_keeper() {
    let Ok(dir) = std::env::var(KV_ENV) else { return };
    let root = std::path::Path::new(&dir);
    let s = if root.join("MANIFEST").exists() {
        Store::open(root).unwrap()
    } else {
        let mut m = Manifest::new("crash-embed", DIMS, new_id(), 0);
        (m.tokens.free_floor_percent, m.tokens.free_floor_mb, m.kv.cache_mb) = (0.0, 0, 1);
        Store::create(root, &m).unwrap()
    };
    let mut out = std::io::stdout().lock();
    for round in 0..u64::MAX {
        let ids = s.write_many(&(0..10).map(|i| varvo_core::NewMemory { text: format!("note {round} {i}"), embedding: (0..DIMS).map(|d| ((d as u64 + round) % 3) as f32).collect(), trust: 3, provenance: r#"{"origin":"crash"}"#.into(), ..Default::default() }).collect::<Vec<_>>()).unwrap();
        for id in &ids {
            let v = s.current(*id).unwrap().unwrap().2.version_id;
            if s.kv_put(*id, v, "model|head", &kv_bytes(id)).unwrap() {
                writeln!(out, "kept {} {}", hex(id), hex(&v)).unwrap();
            }
        }
        s.kv_put_start(&format!("model|start {}", round % 4), &start_bytes(round % 4)).unwrap();
        if round % 3 == 2 {
            s.delete(ids[0]).unwrap();
        }
        out.flush().unwrap();
        s.sleep(&varvo_core::Truncate).unwrap();
    }
}

#[test]
#[ignore]
fn kill_9_during_kv_puts_and_evictions_never_serves_wrong_bytes() {
    let dir = std::env::temp_dir().join(format!("varvo-crash-kv-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let parse = |h: &str| -> Id { (0..16).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect::<Vec<_>>().try_into().unwrap() };
    let mut kept = Vec::new();
    let (mut hits, mut misses) = (0, 0);
    for run in 0..20 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_kv_keeper", "--ignored", "--nocapture"])
            .env(KV_ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let reader = std::thread::spawn(move || BufReader::new(stdout).lines().map_while(|l| l.ok()).collect::<Vec<_>>());
        std::thread::sleep(Duration::from_millis(if run == 0 { 1500 } else { 150 + new_id()[15] as u64 * 2 }));
        child.kill().unwrap();
        child.wait().unwrap();
        for l in reader.join().unwrap() {
            let w: Vec<&str> = l.split(' ').collect();
            if let ["kept", id, v] = w[..] {
                kept.push((parse(id), parse(v)));
            }
        }
        let s = unlocked(|| Store::open(&dir));
        for (id, v) in &kept {
            match s.kv_get(*id, *v, "model|head").unwrap() {
                Some(b) => {
                    assert!(b == kv_bytes(id), "run {run}: wrong bytes served");
                    hits += 1;
                }
                None => misses += 1,
            }
        }
        for n in 0..4 {
            if let Some(b) = s.kv_get_start(&format!("model|start {n}")).unwrap() {
                assert!(b == start_bytes(n), "run {run}: wrong start bytes served");
            }
        }
        assert!(std::fs::read_dir(dir.join("kv")).map_or(0, |d| d.count()) <= 21, "run {run}: the budget (1 MB) held, with what one round adds before its sleep, and the 4 starts");
        s.close().unwrap();
    }
    assert!(hits > 0, "nothing was ever served: the test did not exercise the cache");
    eprintln!("{} kept, {hits} served right after a kill, {misses} misses, nothing wrong", kept.len());
    std::fs::remove_dir_all(&dir).unwrap();
}
