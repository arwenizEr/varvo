//! kill -9 tests (slow): `cargo test --test crash -- --ignored`.
//! A child process writes and prints each memory id once its flush returned; the parent kills it
//! at a random moment, reopens the store, and checks every acknowledged memory is there and intact.

use silt_core::format::*;
use silt_core::{Manifest, Store};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

const ENV: &str = "SILT_CRASH_DIR";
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
        let pending: Vec<_> = batch.iter().map(|id| s.append(1 + id[15] as u32 % 4, version(*id))).collect();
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
    let dir = std::env::temp_dir().join(format!("silt-crash-{}", std::process::id()));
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
        let reader = std::thread::spawn(move || {
            BufReader::new(stdout).lines().map_while(|l| l.ok()).filter_map(|l| l.strip_prefix("ack ").map(str::to_owned)).collect::<Vec<_>>()
        });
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

const REWRITE_ENV: &str = "SILT_REWRITE_DIR";

struct AlwaysContradicts;
impl silt_core::Judge for AlwaysContradicts {
    fn judge(&self, _: &str, _: &str) -> silt_core::Outcome {
        silt_core::Outcome::Contradicts
    }
}

fn rewrite_mem(text: String) -> silt_core::NewMemory {
    let seed = new_id();
    let embedding = (0..DIMS as usize).map(|i| seed[8 + i] as f32 - 127.5).collect();
    silt_core::NewMemory { text, embedding, class: 0, source_kind: 0, trust: 3, importance: 0, provenance: r#"{"origin":"crash"}"#.into(), session_no: 0, keep: Vec::new() }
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
        if let silt_core::Action::Rewritten { .. } = s.rewrite_on_surprise(id, &rewrite_mem(text.clone()), &AlwaysContradicts).unwrap() {
            writeln!(out, "ok {} {text}", hex(&id)).unwrap();
            out.flush().unwrap();
        }
    }
}

#[test]
#[ignore]
fn kill_9_during_rewrites_applies_each_fully_or_not_at_all() {
    use std::collections::{HashMap, HashSet};
    let dir = std::env::temp_dir().join(format!("silt-crash-rewrite-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut given: HashMap<String, Vec<String>> = HashMap::new(); // every text a memory was given, in order
    let mut last_ok: HashMap<String, String> = HashMap::new();
    let (mut checked, mut oks, mut in_flight) = (0, 0, 0);
    for run in 0..30 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_rewriter", "--ignored", "--nocapture"])
            .env(REWRITE_ENV, &dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let reader = std::thread::spawn(move || BufReader::new(stdout).lines().map_while(|l| l.ok()).collect::<Vec<_>>());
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
        let mut archived = HashSet::new();
        if let Ok(b) = std::fs::read(dir.join("archive/a00000001.silt")) {
            let mut o = 40;
            while let Some((n, raw)) = read_block(&b[o..]) {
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
