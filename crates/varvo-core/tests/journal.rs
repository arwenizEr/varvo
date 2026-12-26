//! Journal transactions, the archive, rewrite on surprise, trust rules.

use varvo_core::format::*;
use varvo_core::{Action, Error, Judge, Manifest, NewMemory, Outcome, Store};
use std::cell::Cell;
use std::fs;
use std::path::{Path, PathBuf};

const D: u16 = 4;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-journal-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn store(name: &str) -> (Store, PathBuf) {
    let root = scratch(name);
    (Store::create(&root, &Manifest::new("test-embed", D, new_id(), 0)).unwrap(), root)
}

/// source_kind 0 user / 2 tool / 3 web; trust follows.
fn mem(text: &str, e: [f32; 4], source_kind: u8, trust: u8) -> NewMemory {
    NewMemory { text: text.into(), embedding: e.to_vec(), class: 0, source_kind, trust, importance: 0, provenance: r#"{"origin":"test"}"#.into(), session_no: 0, keep: Vec::new(), cache_key: None, links: Vec::new(), entities: Vec::new(), sources: Vec::new(), terms: Vec::new(), ttl_seconds: None, media: None }
}

struct Says(Outcome, Cell<u32>);
impl Judge for Says {
    fn judge(&self, _memory: &str, _new: &str) -> Outcome {
        self.1.set(self.1.get() + 1);
        self.0
    }
}
fn says(o: Outcome) -> Says {
    Says(o, Cell::new(0))
}

const PARIS: [f32; 4] = [1.0, 0.2, 0.0, 0.0];
const BERLIN: [f32; 4] = [0.6, 0.8, 0.0, 0.0];

fn text_of(s: &Store, id: Id) -> String {
    s.current(id).unwrap().unwrap().2.body.text.unwrap()
}

/// Notes in a cluster's segments, as (text, conflict).
fn notes(root: &Path) -> Vec<(String, bool)> {
    let m = Manifest::load(root).unwrap();
    let mut out = Vec::new();
    for e in fs::read_dir(root.join("clusters/c00000001")).unwrap() {
        let p = e.unwrap().path();
        if p.file_name().unwrap().to_str().unwrap().starts_with('s') {
            let scan = scan_segment_with(&fs::read(&p).unwrap(), m.embed_spec(), 1 << 20, varvo_core::store::test_keys(&m).as_deref()).unwrap();
            for (_, r) in scan.records {
                if let Record::Small(SmallRecord { body: SmallBody::Note { text, conflict }, .. }) = r {
                    out.push((text, conflict));
                }
            }
        }
    }
    out
}

#[test]
fn a_less_trusted_contradiction_becomes_a_conflict_note() {
    let (s, root) = store("trust");
    let (id, p) = s.write(&mem("user lives in Paris", PARIS, 0, 3)).unwrap();
    p.wait().unwrap();
    let web = mem("user lives in Berlin", BERLIN, 3, 0);
    assert_eq!(s.rewrite_on_surprise(id, &web, &says(Outcome::Contradicts)).unwrap(), Action::ConflictNoted);
    assert_eq!(text_of(&s, id), "user lives in Paris", "trust 0 never changes a trust-3 memory");
    assert_eq!(notes(&root), vec![("user lives in Berlin".to_string(), true)], "the disagreement stays visible");
    assert!(!root.join("archive/a00000001.vv").exists(), "nothing was archived");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn an_equally_trusted_contradiction_rewrites_and_archives_the_old_version() {
    let (s, root) = store("rewrite");
    let (id, p) = s.write(&mem("user lives in Paris", PARIS, 0, 3)).unwrap();
    let (seg, off) = p.wait().unwrap();
    for t in 1..=2 {
        s.append_unchecked(1, Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: id, time: t, body: SmallBody::Access })).wait().unwrap();
    }
    let Record::Version(old) = s.read_record(1, seg, off).unwrap() else { panic!() };
    let action = s.rewrite_on_surprise(id, &mem("user lives in Berlin", BERLIN, 0, 3), &says(Outcome::Contradicts)).unwrap();
    let Action::Rewritten { version_id } = action else { panic!("{action:?}") };

    let (_, e, v) = s.current(id).unwrap().unwrap();
    assert_eq!((v.version_id, v.prev_version_id, v.body.text.as_deref()), (version_id, old.version_id, Some("user lives in Berlin")));
    assert!(v.older_in_archive);
    assert_eq!((v.access_count, e.access_count, v.first_seen), (2, 2, old.first_seen), "access state is kept");
    let archived = s.read_archive(1, 40).unwrap();
    let kept = VersionRecord { embedding: Embedding::F16(Vec::new()), ..old };
    assert_eq!(archived, vec![Record::Version(kept)], "the old version is in the archive, all but its embedding");
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn near_copies_skip_the_judge_and_additions_become_notes() {
    let (s, root) = store("fast");
    let (id, p) = s.write(&mem("User  prefers tea", PARIS, 0, 3)).unwrap();
    p.wait().unwrap();
    let judge = says(Outcome::Contradicts);
    assert_eq!(s.rewrite_on_surprise(id, &mem("user prefers TEA", [0.0, 0.0, 1.0, 0.0], 0, 3), &judge).unwrap(), Action::Accessed);
    assert_eq!(s.rewrite_on_surprise(id, &mem("same meaning", PARIS, 0, 3), &judge).unwrap(), Action::Accessed);
    assert_eq!(judge.1.get(), 0, "the judge was never asked");
    assert_eq!(s.rewrite_on_surprise(id, &mem("green tea too", BERLIN, 2, 1), &says(Outcome::Adds)).unwrap(), Action::Noted);
    assert_eq!(notes(&root), vec![("green tea too".to_string(), false)]);
    assert_eq!(text_of(&s, id), "User  prefers tea");
    assert!(matches!(s.rewrite_on_surprise(new_id(), &mem("x", PARIS, 0, 3), &judge), Err(Error::NotFound)));
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn writes_that_break_a_trust_rule_are_refused() {
    let (s, root) = store("refuse");
    let refused = |m: NewMemory| matches!(s.write(&m), Err(Error::Trust(_)));
    assert!(refused(mem("web page claims trust 3", PARIS, 3, 3)));
    assert!(refused(mem("tool claims trust 2", PARIS, 2, 2)));
    assert!(refused(NewMemory { class: CLASS_PINNED, ..mem("tool pins", PARIS, 2, 1) }));
    assert!(refused(NewMemory { importance: 1, ..mem("tool marks itself important", PARIS, 2, 1) }));
    assert!(refused(NewMemory { provenance: "{}".into(), ..mem("no provenance", PARIS, 0, 3) }));
    assert!(refused(NewMemory { provenance: "not json".into(), ..mem("bad provenance", PARIS, 0, 3) }));
    assert!(s.write(&NewMemory { class: CLASS_PINNED, importance: 2, ..mem("user pins", PARIS, 0, 3) }).is_ok());
    assert!(s.write(&NewMemory { importance: 1, ..mem("agent conclusion", PARIS, 1, 2) }).is_ok());
    // the user's pin is out of the agent's reach (trust only goes down)
    let (pinned, p) = s.write(&NewMemory { class: CLASS_PINNED, ..mem("never forget", BERLIN, 0, 3) }).unwrap();
    p.wait().unwrap();
    assert_eq!(s.rewrite_on_surprise(pinned, &mem("forget it", PARIS, 1, 2), &says(Outcome::Contradicts)).unwrap(), Action::ConflictNoted);
    // the agent pins its own state and updates it; a tool can't
    let (state, p) = s.write(&NewMemory { class: CLASS_PINNED, ..mem("task: step 3 of 7 done", BERLIN, 1, 2) }).unwrap();
    p.wait().unwrap();
    assert_eq!(s.rewrite_on_surprise(state, &mem("task: step 9 done", PARIS, 2, 1), &says(Outcome::Contradicts)).unwrap(), Action::ConflictNoted);
    assert!(matches!(s.rewrite_on_surprise(state, &mem("task: step 4 of 7 done", PARIS, 1, 2), &says(Outcome::Contradicts)).unwrap(), Action::Rewritten { .. }));
    assert_eq!(s.current(state).unwrap().unwrap().2.class, CLASS_PINNED, "still pinned");
    fs::remove_dir_all(&root).unwrap();
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for e in fs::read_dir(from).unwrap() {
        let p = e.unwrap().path();
        let t = to.join(p.file_name().unwrap());
        if p.is_dir() {
            copy_dir(&p, &t);
        } else {
            fs::copy(&p, &t).unwrap();
        }
    }
}

/// Builds the store as it was at a crash point: `before` (the store before the transaction) plus
/// the first `keep` bytes of the journal the transaction wrote.
fn crashed_at(before: &Path, journal: &[u8], keep: usize, name: &str) -> PathBuf {
    let root = scratch(name);
    copy_dir(before, &root);
    fs::write(root.join("journal/000000000001.vv"), &journal[..keep]).unwrap();
    root
}

#[test]
fn recovery_applies_a_committed_transaction_fully_or_drops_it() {
    let (s, before) = store("recover");
    let (id, p) = s.write(&mem("user lives in Paris", PARIS, 0, 3)).unwrap();
    p.wait().unwrap();
    s.close().unwrap();

    let after = scratch("recover-after");
    copy_dir(&before, &after);
    let s = Store::open(&after).unwrap();
    s.rewrite_on_surprise(id, &mem("user lives in Berlin", BERLIN, 0, 3), &says(Outcome::Contradicts)).unwrap();
    drop(s); // like a crash once the transaction is done: the journal stays
    let journal = fs::read(after.join("journal/000000000001.vv")).unwrap();
    let entries = read_entries(&journal);
    assert_eq!(entries.len(), 5, "BEGIN, APPEND, ARCHIVE, COMMIT, APPLIED");
    let at = |i: usize| entries[i].0;
    let seg = after.join("clusters/c00000001/s00000001.vv");
    let applied_len = fs::metadata(&seg).unwrap().len();

    // Crash after COMMIT, before anything was applied: recovery redoes it all.
    let r = crashed_at(&before, &journal, at(4), "recover-redo");
    let s = Store::open(&r).unwrap();
    assert_eq!(text_of(&s, id), "user lives in Berlin");
    assert_eq!(s.read_archive(1, 40).unwrap().len(), 1);
    assert_eq!(fs::metadata(r.join("clusters/c00000001/s00000001.vv")).unwrap().len(), applied_len);
    assert_eq!(fs::read_dir(r.join("journal")).unwrap().count(), 0, "journal cleared");
    drop(s);

    // Crash before COMMIT, or in the middle of writing it: nothing happened.
    for keep in [at(3), at(3) + 10] {
        let r = crashed_at(&before, &journal, keep, "recover-drop");
        let s = Store::open(&r).unwrap();
        assert_eq!(text_of(&s, id), "user lives in Paris");
        assert!(s.read_archive(1, 40).is_err(), "no archive block");
        drop(s);
        fs::remove_dir_all(&r).unwrap();
    }

    // Crash after applying, before APPLIED: redoing is harmless.
    let mut half = fs::read(after.join("journal/000000000001.vv")).unwrap();
    half.truncate(at(4));
    fs::write(after.join("journal/000000000001.vv"), &half).unwrap();
    let s = Store::open(&after).unwrap();
    assert_eq!(text_of(&s, id), "user lives in Berlin");
    assert_eq!(s.read_archive(1, 40).unwrap().len(), 1);
    assert_eq!(fs::metadata(&seg).unwrap().len(), applied_len, "nothing appended twice");
    drop(s);
    for p in [before, after, r] {
        fs::remove_dir_all(p).unwrap();
    }
}

#[test]
fn journal_entries_round_trip_and_detect_damage() {
    let entries = vec![
        Entry::Begin(vec!["clusters/c00000002".into()]),
        Entry::Append { cluster_no: 3, segment_no: 4, offset: 64, version_id: new_id(), bytes: vec![7; 24] },
        Entry::Archive { archive_no: 1, offset: 40, versions: vec![ArchivedVersion { version_id: new_id(), cluster_no: 3, segment_no: 1, offset: 64 }], block: archive_block(&[1; 48]) },
        Entry::ReplaceFile { tmp: "tmp/x.1".into(), path: "centroids.vv".into(), crc: 9 },
        Entry::CreateCluster(7),
        Entry::Seal { cluster_no: 7, segment_no: 2, offset: 4096, footer: [3; 32] },
        Entry::Retire("clusters/c00000003/s00000001.vv".into()),
        Entry::Commit,
        Entry::Applied,
    ];
    let mut b = vec![0u8; 40];
    for e in &entries {
        b.extend(e.encode(42));
    }
    let got: Vec<Entry> = read_entries(&b).into_iter().map(|(_, tx, e)| { assert_eq!(tx, 42); e }).collect();
    assert_eq!(got, entries);
    for i in 40..b.len() {
        let mut d = b.clone();
        d[i] ^= 0x04;
        assert!(read_entries(&d) != read_entries(&b), "flip at byte {i} went unnoticed");
    }
    let block = archive_block(&[5; 100]);
    assert_eq!(read_block(&block), Some((block.len(), vec![5; 100])));
    for i in 0..block.len() {
        let mut d = block.clone();
        d[i] ^= 0x04;
        assert!(read_block(&d).is_none(), "block byte {i}");
    }
}

#[test]
fn an_oversized_rewrite_is_refused_before_commit_and_later_writes_survive() {
    let (s, root) = store("oversize");
    let (id, p) = s.write(&mem("user lives in Paris", PARIS, 0, 3)).unwrap();
    p.wait().unwrap();
    let huge = mem(&"x".repeat(2 << 20), BERLIN, 0, 3);
    assert!(matches!(s.rewrite_on_surprise(id, &huge, &says(Outcome::Contradicts)), Err(Error::TooLarge)));
    let (later, p) = s.write(&mem("written after the refused rewrite", BERLIN, 0, 3)).unwrap();
    p.wait().unwrap();
    drop(s); // crash-like: the next open runs recovery over this journal
    let s = Store::open(&root).unwrap();
    assert_eq!(text_of(&s, later), "written after the refused rewrite", "no journaled redo overwrote it");
    assert_eq!(text_of(&s, id), "user lives in Paris");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn recovery_refuses_journal_paths_outside_the_store() {
    for bad in ["../outside.txt", "/tmp/varvo-should-not-delete", ""] {
        let (s, root) = store("paths");
        let store_id = s.manifest().store_id();
        s.close().unwrap();
        let outside = root.parent().unwrap().join("outside.txt");
        fs::write(&outside, b"keep me").unwrap();
        let mut j = CommonHeader::new(file_type::JOURNAL, store_id).encode().to_vec();
        j.extend(Entry::Begin(vec![bad.into()]).encode(1)); // uncommitted: recovery would delete it
        fs::write(root.join("journal/000000000001.vv"), j).unwrap();
        assert!(Store::open(&root).is_err(), "{bad:?} accepted");
        assert_eq!(fs::read(&outside).unwrap(), b"keep me");
        fs::remove_file(&outside).unwrap();
        fs::remove_dir_all(&root).unwrap();
    }
}

#[test]
fn a_torn_archive_tail_is_cut_on_open_and_the_journal_stays_small() {
    let root = scratch("archive-tail");
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    m.segments.seal_bytes = 4096; // journal files roll over at this size too
    let s = Store::create(&root, &m).unwrap();
    let (id, p) = s.write(&mem("v0", PARIS, 0, 3)).unwrap();
    p.wait().unwrap();
    for i in 1..=40 {
        let e = if i % 2 == 0 { PARIS } else { BERLIN };
        assert!(matches!(s.rewrite_on_surprise(id, &mem(&format!("v{i}"), e, 0, 3), &says(Outcome::Contradicts)).unwrap(), Action::Rewritten { .. }));
    }
    let journal: u64 = fs::read_dir(root.join("journal")).unwrap().map(|e| e.unwrap().metadata().unwrap().len()).sum();
    assert!(journal < 2 * 4096, "journal kept {journal} bytes for 40 applied rewrites");
    drop(s);

    let archive = root.join("archive/a00000001.vv");
    let good = fs::metadata(&archive).unwrap().len();
    let mut b = fs::read(&archive).unwrap();
    b.extend_from_slice(&[0x55; 30]);
    fs::write(&archive, b).unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(fs::metadata(&archive).unwrap().len(), good, "torn tail cut");
    assert_eq!(text_of(&s, id), "v40");
    assert_eq!(s.read_archive(1, 40).unwrap().len(), 1, "blocks still read by offset");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_too_large_memory_is_refused_at_write_and_a_batch_writes_nothing() {
    let (s, root) = store("too-large");
    let big = "word ".repeat(300_000); // 1.5 MB, over the 1 MiB record limit
    assert!(matches!(s.write(&mem(&big, PARIS, 0, 3)), Err(Error::TooLarge)), "at write, not at wait");
    let batch = vec![mem("small one", PARIS, 0, 3), mem(&big, BERLIN, 0, 3)];
    assert!(matches!(s.write_many(&batch), Err(Error::TooLarge)));
    s.flush().unwrap();
    assert!(s.recall("small one", &PARIS, varvo_core::RecallOpts { k: 5, probe: None, meaning_weight: None }).unwrap().is_empty(), "none of the batch was written");
    fs::remove_dir_all(&root).unwrap();
}

/// A kill while the first archive file is being created, after its transaction committed, leaves
/// it empty: recovery writes its header again and redoes the block, instead of refusing to open.
#[test]
fn recovery_redoes_a_block_into_an_archive_file_left_empty() {
    let (s, root) = store("empty-archive");
    let (id, p) = s.write(&mem("I live in Paris", PARIS, 0, 3)).unwrap();
    p.wait().unwrap();
    s.rewrite_on_surprise(id, &mem("I live in Berlin", BERLIN, 0, 3), &says(Outcome::Contradicts)).unwrap();
    s.close().unwrap();
    let a1 = root.join("archive/a00000001.vv");
    let b = fs::read(&a1).unwrap();
    let store_id = Manifest::load(&root).unwrap().store_id();
    // the journal as the kill left it: the archiving transaction committed, not applied
    let mut j = CommonHeader { flags: b[13], ..CommonHeader::new(file_type::JOURNAL, store_id) }.encode().to_vec();
    for e in [Entry::Begin(Vec::new()), Entry::Archive { archive_no: 1, offset: 40, versions: Vec::new(), block: b[40..].to_vec() }, Entry::Commit] {
        j.extend(e.encode(7));
    }
    fs::write(root.join("journal/000000000001.vv"), j).unwrap();
    fs::write(&a1, b"").unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(fs::read(&a1).unwrap(), b, "header and block back in place");
    assert_eq!(s.recall_detail(id, None).unwrap().map(|v| v.body.text.unwrap()).as_deref(), Some("I live in Paris"));
    s.close().unwrap();
}

/// The same kill with nothing journaled yet: an empty newest archive file is no reason to refuse to open.
#[test]
fn an_empty_newest_archive_file_without_a_journal_opens() {
    let (s, root) = store("empty-archive-alone");
    let (id, p) = s.write(&mem("I live in Paris", PARIS, 0, 3)).unwrap();
    p.wait().unwrap();
    s.rewrite_on_surprise(id, &mem("I live in Berlin", BERLIN, 0, 3), &says(Outcome::Contradicts)).unwrap();
    s.close().unwrap();
    fs::write(root.join("archive/a00000002.vv"), b"").unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.recall_detail(id, None).unwrap().map(|v| v.body.text.unwrap()).as_deref(), Some("I live in Paris"));
    let (id2, p) = s.write(&mem("I work at the museum", PARIS, 0, 3)).unwrap();
    p.wait().unwrap();
    s.rewrite_on_surprise(id2, &mem("I work at the library", BERLIN, 0, 3), &says(Outcome::Contradicts)).unwrap();
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert_eq!(s.recall_detail(id2, None).unwrap().map(|v| v.body.text.unwrap()).as_deref(), Some("I work at the museum"));
    s.close().unwrap();
}
