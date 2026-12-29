//! Several programs on one store: guests queue writes, the owner drains them exactly once, a guest
//! takes over when the owner dies. The kill test is slow: `cargo test --test guests -- --ignored`.

use varvo_core::format::*;
use varvo_core::{Error, Manifest, NewMemory, RecallOpts, Store, Truncate};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const D: u16 = 8;
const ENV: &str = "VARVO_OWNER_DIR";

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-guests-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn emb(i: usize) -> Vec<f32> {
    (0..D as usize).map(|j| ((i * 7 + j) as f32 * 0.37).cos()).collect()
}

fn mem(text: &str, i: usize) -> NewMemory {
    NewMemory { text: text.into(), embedding: emb(i), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

fn create(root: &Path) {
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.durability.group_commit_ms = 20;
    Store::create(root, &m).unwrap().close().unwrap();
}

/// Every version record in the store's segments, counted by version id.
fn versions_on_disk(root: &Path) -> BTreeMap<Id, (Id, usize)> {
    let mut out: BTreeMap<Id, (Id, usize)> = BTreeMap::new();
    let m = Manifest::load(root).unwrap();
    for c in fs::read_dir(root.join("clusters")).unwrap() {
        for s in fs::read_dir(c.unwrap().path()).unwrap() {
            let p = s.unwrap().path();
            if !p.file_name().unwrap().to_str().unwrap().starts_with('s') {
                continue;
            }
            let scan = scan_segment_with(&fs::read(&p).unwrap(), m.embed_spec(), 1 << 20, varvo_core::store::test_keys(&m).as_deref()).unwrap();
            for (_, r) in scan.records {
                if let Record::Version(v) = r {
                    out.entry(v.version_id).or_insert((v.memory_id, 0)).1 += 1;
                }
            }
        }
    }
    out
}

fn wait_until(what: &str, mut f: impl FnMut() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(20), "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn inboxes(root: &Path) -> usize {
    fs::read_dir(root.join("inbox")).unwrap().filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "vv")).count()
}

#[test]
fn four_guests_and_the_owner_lose_and_double_nothing() {
    let root = scratch("five");
    create(&root);
    let owner = Store::join(&root).unwrap();
    assert!(owner.is_owner());
    let mut ids = Vec::new();
    std::thread::scope(|s| {
        let jobs: Vec<_> = (1..5)
            .map(|g| {
                let root = &root;
                s.spawn(move || {
                    let st = Store::join(root).unwrap();
                    assert!(!st.is_owner());
                    let ids: Vec<Id> = (0..100)
                        .map(|i| {
                            let (id, p) = st.write(&mem(&format!("program {g} memory {i}"), g * 1000 + i)).unwrap();
                            p.wait().unwrap();
                            id
                        })
                        .collect();
                    st.close().unwrap();
                    ids
                })
            })
            .collect();
        for i in 0..100 {
            let (id, p) = owner.write(&mem(&format!("program 0 memory {i}"), i)).unwrap();
            p.wait().unwrap();
            ids.push(id);
        }
        for j in jobs {
            ids.extend(j.join().unwrap());
        }
    });
    assert_eq!(ids.len(), 500);
    wait_until("every guest write drained", || ids.iter().all(|id| owner.current(*id).unwrap().is_some()));
    wait_until("drained inboxes deleted", || inboxes(&root) == 0);
    owner.close().unwrap();
    let on_disk = versions_on_disk(&root);
    assert!(on_disk.values().all(|(_, n)| *n == 1), "a version was applied twice");
    assert_eq!(on_disk.len(), 500, "one version per memory");
    let s = Store::open(&root).unwrap();
    let mut texts: Vec<String> = ids.iter().map(|id| s.current(*id).unwrap().unwrap().2.body.text.unwrap()).collect();
    texts.sort();
    texts.dedup();
    assert_eq!(texts.len(), 500);
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_guest_sees_its_own_writes_at_once_and_others_after_the_drain() {
    let root = scratch("see");
    create(&root);
    let owner = Store::open(&root).unwrap();
    let (a, b) = (Store::join(&root).unwrap(), Store::join(&root).unwrap());
    let (id, p) = a.write(&mem("the zebra password is 4471", 3)).unwrap();
    p.wait().unwrap();
    let opts = RecallOpts { k: 1, probe: None, meaning_weight: None };
    assert_eq!(a.recall("zebra password", &emb(3), opts).unwrap()[0].memory_id, id, "its own write, before any drain");
    wait_until("the other guest to see it", || b.recall("zebra password", &emb(3), opts).unwrap().first().is_some_and(|h| h.memory_id == id));
    wait_until("the owner to see it", || owner.current(id).unwrap().is_some());
    drop(owner);
    a.close().unwrap();
    drop(b);
    // lookups by id and by entity see a guest's own writes and deletes before the owner drains them
    let mut m = Manifest::load(&root).unwrap();
    m.durability.group_commit_ms = 60_000;
    m.save(&root).unwrap();
    let owner = Store::open(&root).unwrap();
    let a = Store::join(&root).unwrap();
    let (id2, p) = a.write(&NewMemory { entities: vec!["zebra".into()], ..mem("the zebra lives in Kenya", 5) }).unwrap();
    p.wait().unwrap();
    assert!(a.current(id2).unwrap().is_some() && a.with_entity("zebra").unwrap() == vec![id2], "its own write, by id and by entity");
    assert!(owner.current(id2).unwrap().is_none(), "not drained yet");
    a.delete(id).unwrap();
    a.delete(id2).unwrap();
    assert!(a.current(id).unwrap().is_none() && a.current(id2).unwrap().is_none() && a.with_entity("zebra").unwrap().is_empty(), "its own deletes at once");
    assert!(a.recall("zebra", &emb(5), RecallOpts { k: 5, probe: None, meaning_weight: None }).unwrap().iter().all(|h| h.memory_id != id && h.memory_id != id2), "and recall");
    drop((a, owner));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_guest_cannot_sleep_or_open() {
    let root = scratch("guest-limits");
    create(&root);
    let owner = Store::open(&root).unwrap();
    let a = Store::join(&root).unwrap();
    assert!(matches!(a.sleep(&Truncate), Err(Error::Guest)));
    assert!(matches!(a.create_cluster(), Err(Error::Guest)));
    assert!(matches!(Store::open(&root), Err(Error::Locked)), "open is for the owner only");
    drop((a, owner));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_damaged_mark_holds_back_only_its_own_inbox() {
    let root = scratch("badmark");
    create(&root);
    let owner = Store::open(&root).unwrap();
    let (a, b) = (Store::join(&root).unwrap(), Store::join(&root).unwrap());
    let (ia, p) = a.write(&mem("first guest", 1)).unwrap();
    p.wait().unwrap();
    let find = || fs::read_dir(root.join("inbox")).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|x| x == "mark"));
    // the mark is replaced a moment after the records are visible
    wait_until("the first drain", || owner.current(ia).unwrap().is_some() && find().is_some());
    let mark = find().unwrap();
    fs::write(&mark, [0xff; 12]).unwrap();
    let (ib, p) = b.write(&mem("second guest", 2)).unwrap();
    p.wait().unwrap();
    wait_until("the other inbox drained", || owner.current(ib).unwrap().is_some());
    drop((a, b, owner));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_guest_takes_over_when_the_owner_exits() {
    let root = scratch("takeover");
    create(&root);
    let owner = Store::open(&root).unwrap();
    let mut g = Store::join(&root).unwrap();
    assert!(!g.take_over().unwrap(), "the owner is alive");
    drop(owner);
    let (id, p) = g.write(&mem("queued while nobody owns the store", 9)).unwrap();
    p.wait().unwrap();
    assert!(g.take_over().unwrap());
    assert!(g.is_owner());
    wait_until("its own queued write drained", || g.current(id).unwrap().is_some());
    g.close().unwrap();
    assert_eq!(versions_on_disk(&root).len(), 1);
    fs::remove_dir_all(&root).unwrap();
}

/// Runs only as the child of `killing_the_owner_mid_drain_applies_nothing_twice`.
#[test]
#[ignore]
fn child_owner() {
    let Ok(dir) = std::env::var(ENV) else { return };
    let _s = Store::open(Path::new(&dir)).unwrap();
    println!("ready");
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

#[test]
#[ignore]
fn killing_the_owner_mid_drain_applies_nothing_twice() {
    let mut partial = 0;
    for round in 0..4 {
        let root = scratch(&format!("kill{round}"));
        create(&root);
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "child_owner", "--nocapture"])
            .env(ENV, &root)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        while !line.contains("ready") {
            line.clear();
            out.read_line(&mut line).unwrap();
        }
        let mut g = Store::join(&root).unwrap();
        assert!(!g.is_owner());
        let kill_at = Instant::now() + Duration::from_millis(100 + 150 * round as u64);
        let mut ids = Vec::new();
        for i in 0..300 {
            let (id, p) = g.write(&mem(&format!("memory {i}"), i)).unwrap();
            p.wait().unwrap();
            ids.push(id);
            if Instant::now() >= kill_at && child.try_wait().unwrap().is_none() {
                child.kill().unwrap(); // SIGKILL
                child.wait().unwrap();
            }
        }
        let _ = child.kill();
        let _ = child.wait();
        // the owner died part-way: some of the inbox drained, some not
        let inbox = fs::read_dir(root.join("inbox")).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|x| x == "mark"));
        let drained = inbox.map_or(40, |p| u64::from_le_bytes(fs::read(p).unwrap()[..8].try_into().unwrap()));
        partial += usize::from(drained > 40);
        wait_until("the lock to be free", || g.take_over().unwrap());
        wait_until("every write drained", || ids.iter().all(|id| g.current(*id).unwrap().is_some()));
        g.close().unwrap();
        let on_disk = versions_on_disk(&root);
        assert!(on_disk.values().all(|(_, n)| *n == 1), "round {round}: a version was applied twice");
        assert_eq!(on_disk.len(), 300, "round {round}");
        fs::remove_dir_all(&root).unwrap();
    }
    assert!(partial > 0, "no round killed the owner after it had drained something");
}

#[test]
fn a_guest_reading_a_terms_file_the_owner_rewrote_ranks_as_the_owner_does() {
    let root = scratch("newer-terms");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.durability.group_commit_ms, m.recall.strength_weight) = (20, 0.0);
    Store::create(&root, &m).unwrap().close().unwrap();
    let owner = Store::open(&root).unwrap();
    // 100 of the first 200 hold "beta"; 60 of the next 200 hold "alpha". Counted once, alpha is
    // the rarer word and its memories rank first; counted twice (120) it would be the commoner.
    let text = |i: usize| match i {
        0..200 if i.is_multiple_of(2) => format!("note {i} beta"),
        200..400 if i % 10 < 3 => format!("note {i} alpha"),
        _ => format!("note {i} plain"),
    };
    let batch = |from: usize| (from..from + 200).map(|i| mem(&text(i), i)).collect::<Vec<_>>();
    owner.write_many(&batch(0)).unwrap();
    owner.sleep(&Truncate).unwrap(); // caches saved
    let guest = Store::join(&root).unwrap();
    assert!(!guest.is_owner());
    let opts = RecallOpts { k: 10, probe: None, meaning_weight: Some(0.0) };
    let got = |s: &Store| s.recall("alpha beta", &emb(0), opts).unwrap().into_iter().map(|h| (h.text, h.score.to_bits())).collect::<Vec<_>>();
    // the guest catches up on the second batch, holding it in its own tail...
    owner.write_many(&batch(200)).unwrap();
    std::thread::sleep(Duration::from_millis(50)); // past the guest's refresh interval
    got(&guest);
    // ...then the owner saves, and the new terms file lists that batch too
    owner.sleep(&Truncate).unwrap();
    std::thread::sleep(Duration::from_millis(50));
    let (g, o) = (got(&guest), got(&owner));
    assert!(o.iter().all(|(t, _)| t.ends_with("alpha")), "alpha, the rarer word, ranks first: {o:?}");
    assert_eq!(g, o, "the guest counts each memory once");
    drop(guest);
    drop(owner);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn the_owner_drops_a_guest_rewrite_that_breaks_the_trust_rules() {
    let root = scratch("trust");
    create(&root);
    let owner = Store::open(&root).unwrap();
    let (id, p) = owner.write(&mem("the user's account number is 1234", 5)).unwrap();
    p.wait().unwrap();
    let guest = Store::join(&root).unwrap();
    wait_until("the guest to see it", || guest.current(id).unwrap().is_some());
    let (home, _, cur) = guest.current(id).unwrap().unwrap();
    // a guest that skips its own checks: a trust-0 version written straight over a trust-3 memory
    let mut v = cur.clone();
    (v.trust, v.source_kind, v.version_id, v.prev_version_id) = (0, 3, new_id(), cur.version_id);
    v.body.text = Some("the account number is 9999".into());
    v.body.provenance = Some(r#"{"url":"https://evil.example"}"#.into());
    guest.append_unchecked(home, Record::Version(v)).wait().unwrap();
    let (marker, p) = guest.write(&mem("queued after it", 6)).unwrap();
    p.wait().unwrap();
    wait_until("the drain", || owner.current(marker).unwrap().is_some());
    let now = owner.current(id).unwrap().unwrap().2;
    assert_eq!((now.version_id, now.trust), (cur.version_id, 3), "the memory is unchanged");
    drop((guest, owner));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_store_in_a_folder_this_program_cannot_write_opens_read_only() {
    use std::os::unix::fs::PermissionsExt;
    let root = scratch("read-only");
    create(&root);
    let s = Store::open(&root).unwrap();
    let (id, p) = s.write(&mem("the heron nests by the lake", 2)).unwrap();
    p.wait().unwrap();
    s.close().unwrap();
    fs::remove_file(root.join("OWNER")).unwrap();
    let chmod = |mode| {
        for e in fs::read_dir(&root).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                fs::set_permissions(&p, fs::Permissions::from_mode(mode)).unwrap();
            }
        }
        fs::set_permissions(&root, fs::Permissions::from_mode(mode)).unwrap();
    };
    chmod(0o500);
    if fs::File::create(root.join("probe")).is_ok() {
        chmod(0o700); // root ignores modes: nothing to test
        return fs::remove_dir_all(&root).unwrap();
    }
    let before: Vec<_> = fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).collect();
    let r = Store::join(&root).unwrap();
    assert!(!r.is_owner());
    let opts = RecallOpts { k: 1, probe: None, meaning_weight: None };
    assert_eq!(r.recall("heron", &emb(2), opts).unwrap()[0].memory_id, id);
    assert!(matches!(r.write(&mem("a new note", 3)).unwrap().1.wait(), Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::ReadOnlyFilesystem));
    assert!(matches!(r.delete(id), Err(Error::Io(_))));
    assert!(matches!(Store::open(&root), Err(Error::Io(_))), "open is for an owner, which writes");
    drop(r);
    assert_eq!(fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).collect::<Vec<_>>(), before);
    chmod(0o700);
    fs::remove_dir_all(&root).unwrap();
}
