//! The `varvo` command against a real store.
use varvo_core::{format::new_id, Manifest, NewMemory, Store};
use std::path::PathBuf;
use std::process::Command;

fn varvo(args: &[&str]) -> (bool, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_varvo")).args(args).output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&o.stdout).into_owned())
}

#[test]
fn export_ls_and_verify_read_a_store_and_find_damage() {
    let root: PathBuf = std::env::temp_dir().join(format!("varvo-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let mem = |t: &str, e: [f32; 4]| NewMemory { text: t.into(), embedding: e.to_vec(), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() };
    s.write_many(&[mem("the vault code is zx4471", [1.0, 0.0, 0.0, 0.0]), mem("a memory with an escape \u{1b}[31m inside", [0.0, 1.0, 0.0, 0.0])]).unwrap();
    s.close().unwrap();
    let r = root.to_str().unwrap();

    let (ok, out) = varvo(&["export", r]);
    assert!(ok && out.lines().count() == 2, "{out}");
    let lines: Vec<serde_json::Value> = out.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(lines.iter().any(|l| l["text"] == "the vault code is zx4471" && l["trust"] == 3 && l["source"] == "user"));
    let (_, listed) = varvo(&["ls", r]);
    assert!(!listed.contains('\u{1b}'), "no terminal escape reaches the screen");
    let (_, found) = varvo(&["search", r, "zx4471"]);
    assert!(found.contains("the vault code is zx4471"));

    assert!(varvo(&["verify", r]).0, "a sound store verifies");
    let (ok, trail) = varvo(&["log", r]);
    assert!(ok && trail.lines().count() == 2 && trail.contains("write") && trail.contains("the vault code is zx4471"), "{trail}");
    let (ok, out) = varvo(&["repair", r]);
    assert!(ok && out.contains("2 memories"), "{out}");
    let vault = lines.iter().find(|l| l["text"] == "the vault code is zx4471").unwrap()["id"].as_str().unwrap().to_string();
    let (ok, out) = varvo(&["forget", r, &vault]);
    assert!(ok && out.contains("in no file"), "{out}");
    assert!(varvo_core::files_holding(&root, b"zx4471").unwrap().is_empty());
    assert_eq!(varvo(&["export", r]).1.lines().count(), 1);
    let dir = std::fs::read_dir(root.join("clusters")).unwrap().next().unwrap().unwrap().path();
    let seg = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).find(|p| p.file_name().unwrap().to_str().unwrap().starts_with('s')).unwrap();
    let mut b = std::fs::read(&seg).unwrap();
    b[100] ^= 0xff; // inside the first record: a later one is still good, so this is damage, not a torn tail
    std::fs::write(&seg, b).unwrap();
    let (ok, out) = varvo(&["verify", r]);
    assert!(!ok && out.contains("DAMAGED"), "{out}");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn meter_sums_the_counts_and_prices_them_only_when_asked() {
    let root: PathBuf = std::env::temp_dir().join(format!("varvo-cli-meter-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_many(&[NewMemory { text: "the vault code is zx4471".into(), embedding: vec![1.0, 0.0, 0.0, 0.0], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }]).unwrap();
    s.close().unwrap();
    let r = root.to_str().unwrap();
    let first = varvo(&["meter", r]).1;
    assert!(first.lines().any(|l| l.starts_with("memories_written") && l.trim_end().ends_with(" 1")) && !first.contains("recalls"), "{first}");
    varvo(&["search", r, "zx4471"]); // a recall, in the command's own program
    let (ok, out) = varvo(&["meter", r]);
    assert!(ok && out.lines().any(|l| l.starts_with("recalls") && l.trim_end().ends_with(" 1")), "{out}");
    assert!(out.contains("no price set"), "no price unless the user sets one: {out}");
    let (ok, out) = varvo(&["meter", r, "--prometheus"]);
    assert!(ok && out.lines().any(|l| l == "varvo_recalls_total 1") && out.lines().any(|l| l == "varvo_recall_seconds_count 1"), "{out}");
    let (ok, out) = varvo(&["set", r, "cost.input_per_million_tokens", "3.0"]);
    assert!(ok && out.contains("= 3.0"), "{out}");
    let (_, out) = varvo(&["meter", r]);
    assert!(out.contains("estimate, at the prices in MANIFEST"), "{out}");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn export_then_import_restores_memories_and_their_connections() {
    use varvo_core::format::CLASS_CACHE;
    let base = std::env::temp_dir().join(format!("varvo-cli-import-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (from, to, other) = (base.join("from"), base.join("to"), base.join("other"));
    let s = Store::create(&from, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let mem = |t: &str, e: [f32; 4]| NewMemory { text: t.into(), embedding: e.to_vec(), trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() };
    let w = |m: NewMemory| {
        let (id, p) = s.write(&m).unwrap();
        p.wait().unwrap();
        id
    };
    let a = w(NewMemory { entities: vec!["Priya".into()], terms: vec![varvo_core::scope_term("billing")], ..mem("Priya runs billing", [1.0, 0.0, 0.0, 0.0]) });
    let photo = r#"{"type":"image/png","uri":"team.png"}"#;
    w(NewMemory { links: vec![a], entities: vec!["Priya".into()], media: Some(photo.into()), ..mem("Priya's team ships Friday", [0.9, 0.1, 0.0, 0.0]) });
    s.brief_put("billing", "Billing is Priya's.", &[1.0, 0.0, 0.0, 0.0], &[a]).unwrap();
    s.put_state("deploy", &NewMemory { source_kind: 1, trust: 2, ..mem("step 2 of 5", [0.0, 1.0, 0.0, 0.0]) }, None).unwrap();
    w(NewMemory { class: CLASS_CACHE, cache_key: Some(varvo_core::lookups::cache_key("weather", "{}")), ..mem("sunny", [0.0, 0.0, 1.0, 0.0]) });
    w(NewMemory { class: CLASS_CACHE, cache_key: Some(varvo_core::lookups::cache_key("old", "{}")), ttl_seconds: Some(1), ..mem("stale", [0.0, 0.0, 0.0, 1.0]) });
    s.close().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let (ok, dump) = varvo(&["export", from.to_str().unwrap()]);
    assert!(ok && dump.lines().count() == 6, "{dump}");
    let file = base.join("dump.jsonl");
    std::fs::write(&file, &dump).unwrap();

    Store::create(&to, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap().close().unwrap();
    let (ok, out) = varvo(&["import", to.to_str().unwrap(), file.to_str().unwrap()]);
    assert!(ok && out.contains("imported 5 memories; 1 expired cache results skipped"), "{out}");
    let s = Store::open(&to).unwrap();
    let priya = s.with_entity("priya").unwrap();
    assert_eq!(priya.len(), 2, "entities came along");
    let first = priya.iter().copied().find(|id| s.current(*id).unwrap().unwrap().2.body.text.as_deref() == Some("Priya runs billing")).unwrap();
    assert!(s.related(first, 1, 10).unwrap().len() == 1, "and the connection");
    assert!(priya.iter().any(|id| s.current(*id).unwrap().unwrap().2.body.media.as_deref() == Some(photo)), "and the file a memory stands for");
    let b = s.brief("billing").unwrap().expect("the brief, with its source mapped to the new id");
    assert_eq!((b.text.as_str(), b.sources.clone(), b.stale), ("Billing is Priya's.", vec![first], false));
    assert_eq!(s.get_state("deploy").unwrap().unwrap().0, "step 2 of 5", "named state by its key");
    assert_eq!(s.cache_get("weather", "{}").unwrap().unwrap().body.text.as_deref(), Some("sunny"));
    // the embeddings came back in the caller's space: recall by meaning finds each memory again
    for (cue, text) in [([1.0f32, 0.0, 0.0, 0.0], "Priya runs billing"), ([0.0, 1.0, 0.0, 0.0], "step 2 of 5")] {
        let hit = &s.recall("", &cue, varvo_core::RecallOpts { k: 1, probe: None, meaning_weight: Some(1.0) }).unwrap()[0];
        assert_eq!(hit.text, text, "recall by meaning after import");
    }
    s.close().unwrap();

    // another model's embeddings are refused; a cap on trust is applied
    Store::create(&other, &Manifest::new("another-model", 4, new_id(), 0)).unwrap().close().unwrap();
    let (ok, _) = varvo(&["import", other.to_str().unwrap(), file.to_str().unwrap()]);
    assert!(!ok, "another model");
    let capped = base.join("capped");
    Store::create(&capped, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap().close().unwrap();
    let (ok, out) = varvo(&["import", capped.to_str().unwrap(), file.to_str().unwrap(), "--max-trust", "0"]);
    assert!(ok, "{out}");
    let s = Store::open(&capped).unwrap();
    assert!(s.memories().unwrap().iter().all(|(id, _, _)| s.current(*id).unwrap().unwrap().2.trust == 0), "every memory at trust 0");
    drop(s);
    // a mistyped flag is refused, never ignored; a bad line anywhere imports nothing
    let strict = base.join("strict");
    Store::create(&strict, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap().close().unwrap();
    for bad in [&["--max-trust=9"][..], &["--maxtrust", "0"], &["--max-trust", "zero"], &["extra"]] {
        let (ok, out) = varvo(&[&["import", strict.to_str().unwrap(), file.to_str().unwrap()][..], bad].concat());
        assert!(!ok, "{bad:?}: {out}");
    }
    let broken = base.join("broken.jsonl");
    std::fs::write(&broken, format!("{dump}not json\n")).unwrap();
    let (ok, out) = varvo(&["import", strict.to_str().unwrap(), broken.to_str().unwrap(), "--max-trust=0"]);
    assert!(!ok && out.is_empty(), "{out}");
    assert!(Store::open(&strict).unwrap().memories().unwrap().is_empty(), "the store is as it was");
    std::fs::remove_dir_all(&base).unwrap();
}

#[test]
fn snapshot_copies_a_store_that_opens() {
    let base = std::env::temp_dir().join(format!("varvo-cli-snap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let (root, snap) = (base.join("store"), base.join("snap"));
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_many(&[NewMemory { text: "the vault code is zx4471".into(), embedding: vec![1.0, 0.0, 0.0, 0.0], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }]).unwrap();
    s.close().unwrap();
    let (ok, out) = varvo(&["snapshot", root.to_str().unwrap(), snap.to_str().unwrap()]);
    assert!(ok && out.starts_with("snapshot of "), "{out}");
    let (ok, out) = varvo(&["snapshot", root.to_str().unwrap(), snap.to_str().unwrap()]);
    // each command opens and closes the store, which rewrites the small clock and focus files: only those
    let written: u64 = out.trim().split(", ").find_map(|p| p.strip_suffix(" bytes written").and_then(|n| n.trim().parse().ok())).unwrap();
    assert!(ok && written < 1000, "the second copies only the small files that changed: {out}");
    let (_, found) = varvo(&["search", snap.to_str().unwrap(), "zx4471"]);
    assert!(found.contains("the vault code is zx4471"), "the snapshot opens as a store: {found}");
    std::fs::remove_dir_all(&base).unwrap();
}

#[test]
fn an_encrypted_store_is_read_with_its_key_from_the_environment_and_rekeyed() {
    let root: PathBuf = std::env::temp_dir().join(format!("varvo-cli-enc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let key = varvo_core::Key::Passphrase(b"cli phrase");
    let s = Store::create_encrypted(&root, &Manifest::new("test-embed", 4, new_id(), 0), key).unwrap();
    let mem = NewMemory { text: "the boat is called qx5521".into(), embedding: vec![1.0, 0.0, 0.0, 0.0], trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() };
    s.write_many(&[mem]).unwrap();
    s.close().unwrap();
    let r = root.to_str().unwrap();
    let run = |args: &[&str], env: &[(&str, &str)]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_varvo"));
        c.args(args).env_remove("VARVO_PASSPHRASE").env_remove("VARVO_KEY_FILE").env_remove("VARVO_NEW_PASSPHRASE").env_remove("VARVO_NEW_KEY_FILE");
        let o = c.envs(env.iter().copied()).output().unwrap();
        (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
    };
    let pass = [("VARVO_PASSPHRASE", "cli phrase")];

    let (ok, out) = run(&["ls", r], &[]);
    assert!(!ok && out.contains("VARVO_PASSPHRASE"), "without the key it says how to give it: {out}");
    assert!(!run(&["ls", r], &[("VARVO_PASSPHRASE", "wrong")]).0);
    let (ok, out) = run(&["search", r, "qx5521"], &pass);
    assert!(ok && out.contains("the boat is called qx5521"), "{out}");
    let (ok, out) = run(&["verify", r], &pass);
    assert!(ok && !out.contains("DAMAGED"), "{out}");
    assert!(!run(&["verify", r], &[]).0, "verify needs the key too");
    let (ok, out) = run(&["info", r], &pass);
    assert!(ok && out.contains("yes, with a passphrase"), "{out}");
    let (ok, out) = run(&["log", r], &pass);
    assert!(ok && out.contains("qx5521"), "{out}");

    // a new key from a file of 64 hex digits
    let keyfile = root.with_extension("key");
    std::fs::write(&keyfile, format!("{}\n", "ab".repeat(32))).unwrap();
    let kf = keyfile.to_str().unwrap();
    let (ok, out) = run(&["change-key", r], &[("VARVO_PASSPHRASE", "cli phrase"), ("VARVO_NEW_KEY_FILE", kf)]);
    assert!(ok, "{out}");
    assert!(!run(&["ls", r], &pass).0, "the old passphrase stops working");
    let (ok, out) = run(&["search", r, "qx5521"], &[("VARVO_KEY_FILE", kf)]);
    assert!(ok && out.contains("qx5521"), "{out}");
    assert!(run(&["verify", r], &[("VARVO_KEY_FILE", kf)]).0);
    // a plain store, copied into an encrypted one
    let plain = root.with_extension("plain");
    let s = Store::create(&plain, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_many(&[NewMemory { text: "a plain note pz8871".into(), embedding: vec![0.0, 1.0, 0.0, 0.0], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }]).unwrap();
    s.close().unwrap();
    let (p, sealed) = (plain.to_str().unwrap(), root.with_extension("sealed"));
    assert!(!run(&["encrypt", p, sealed.to_str().unwrap()], &[]).0, "needs the new key");
    let (ok, out) = run(&["encrypt", p, sealed.to_str().unwrap()], &[("VARVO_NEW_KEY_FILE", kf)]);
    assert!(ok && out.contains("1 memories"), "{out}");
    assert!(varvo_core::files_holding(&sealed, b"pz8871").unwrap().is_empty());
    let (ok, out) = run(&["search", sealed.to_str().unwrap(), "pz8871"], &[("VARVO_KEY_FILE", kf)]);
    assert!(ok && out.contains("a plain note pz8871"), "{out}");
    for d in [&root, &plain, &sealed] {
        std::fs::remove_dir_all(d).unwrap();
    }
    std::fs::remove_file(&keyfile).unwrap();
}

/// Snapshots to S3: run only with an endpoint to test against, for example SeaweedFS's
/// (`docs/guide/operations.md`): VARVO_S3_TEST=s3://bucket/prefix plus VARVO_S3_ENDPOINT and keys.
#[test]
fn snapshots_to_object_storage_push_restore_and_keep_one_writer() {
    let Ok(url) = std::env::var("VARVO_S3_TEST") else { return };
    let root: PathBuf = std::env::temp_dir().join(format!("varvo-cli-s3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let url = format!("{url}/{}", std::process::id());
    let run = |args: &[&str], staging: &str| {
        let o = Command::new(env!("CARGO_BIN_EXE_varvo")).args(args).env("VARVO_SNAPSHOT_STAGING", root.join(staging)).output().unwrap();
        (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
    };
    let a = root.join("a");
    let s = Store::create(&a, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    s.write_many(&[NewMemory { text: "pushed from a".into(), embedding: vec![1.0, 0.0, 0.0, 0.0], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }]).unwrap();
    s.close().unwrap();
    let (ok, out) = run(&["snapshot", a.to_str().unwrap(), &url], "sa");
    assert!(ok && out.contains("uploaded"), "{out}");
    let (ok, out) = run(&["snapshot", a.to_str().unwrap(), &url], "sa");
    // the segment is not sent again; only a small file the open and close rewrote (focus) may be
    assert!(ok && (out.contains(" 0 uploaded") || out.contains(" 1 uploaded")), "nothing written, almost nothing sent: {out}");
    let b = root.join("b");
    let (ok, out) = run(&["restore", &url, b.to_str().unwrap()], "sb");
    assert!(ok, "{out}");
    let (ok, found) = run(&["search", b.to_str().unwrap(), "pushed"], "sb");
    assert!(ok && found.contains("pushed from a"), "{found}");
    let s = Store::open(&b).unwrap();
    s.write_many(&[NewMemory { text: "written in b".into(), embedding: vec![0.0, 1.0, 0.0, 0.0], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }]).unwrap();
    s.close().unwrap();
    assert!(run(&["snapshot", b.to_str().unwrap(), &url], "sb").0, "the restored copy continues");
    // a file rewritten at the same length (MANIFEST after a setting) still reaches the bucket
    Store::set_setting(&b, "recall.meaning_weight", "0.6").unwrap();
    Store::set_setting(&b, "recall.meaning_weight", "0.7").unwrap();
    assert!(run(&["snapshot", b.to_str().unwrap(), &url], "sb").0);
    let c = root.join("c");
    assert!(run(&["restore", &url, c.to_str().unwrap()], "sc").0);
    assert_eq!(std::fs::read(c.join("MANIFEST")).unwrap(), std::fs::read(b.join("MANIFEST")).unwrap(), "the bucket holds the MANIFEST as it is now");
    let (ok, out) = run(&["snapshot", a.to_str().unwrap(), &url], "sa");
    assert!(!ok && out.contains("another copy"), "the old copy is refused: {out}");
    std::fs::remove_dir_all(&root).unwrap();
}

/// `archive-offload` to a folder, or to S3 when VARVO_S3_TEST names a bucket: any command reads the
/// offloaded files back, `forget` purges their copies, `archive-fetch` brings them home.
#[test]
fn archive_offload_fetch_and_forget_through_the_cold_archive() {
    struct Contradicts;
    impl varvo_core::Judge for Contradicts {
        fn judge(&self, _: &str, _: &str) -> varvo_core::Outcome {
            varvo_core::Outcome::Contradicts
        }
    }
    let base: PathBuf = std::env::temp_dir().join(format!("varvo-cli-cold-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let mut targets = vec![base.join("far").to_string_lossy().into_owned()];
    if let Ok(url) = std::env::var("VARVO_S3_TEST") {
        targets.push(format!("{url}/cold-{}", std::process::id()));
    }
    for (t, target) in targets.iter().enumerate() {
        let root = base.join(format!("store{t}"));
        let mut m = Manifest::new("test-embed", 4, new_id(), 0);
        m.archive.file_mb = 0;
        let s = Store::create(&root, &m).unwrap();
        let mem = |t: &str, e: [f32; 4]| NewMemory { text: t.into(), embedding: e.to_vec(), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() };
        let ids = s.write_many(&[mem("the old code is qv81", [1.0, 0.0, 0.0, 0.0]), mem("an old place", [0.0, 1.0, 0.0, 0.0])]).unwrap();
        s.rewrite_on_surprise(ids[0], &mem("the code changed", [0.0, 0.0, 1.0, 0.0]), &Contradicts).unwrap();
        s.sleep(&varvo_core::Keep).unwrap();
        s.rewrite_on_surprise(ids[1], &mem("a new place", [0.0, 0.0, 0.0, 1.0]), &Contradicts).unwrap();
        s.sleep(&varvo_core::Keep).unwrap();
        s.close().unwrap();
        let r = root.to_str().unwrap();
        let (ok, out) = varvo(&["archive-offload", r, target]);
        assert!(ok && out.contains("offloaded 1 archive files"), "{target}: {out}");
        assert!(root.join("archive/a00000001.cold").exists());
        let (ok, out) = varvo(&["verify", r]);
        assert!(ok && out.contains("archive/a00000001.cold  offloaded"), "{out}");
        let stub = std::fs::read(root.join("archive/a00000001.cold")).unwrap();
        std::fs::write(root.join("archive/a00000001.cold"), String::from_utf8_lossy(&stub).replace("\"len\":", "\"len\":1")).unwrap();
        let (ok, out) = varvo(&["verify", r]);
        assert!(!ok && out.contains("DAMAGED  archive/a00000001.cold"), "a changed stub fails its checksum: {out}");
        std::fs::write(root.join("archive/a00000001.cold"), stub).unwrap();
        std::fs::remove_file(root.join("locator.vv")).unwrap();
        assert!(varvo(&["info", r]).0, "{target}: opening rebuilds the locator through the stub");
        let id: String = ids[0].iter().map(|b| format!("{b:02x}")).collect();
        let (ok, out) = varvo(&["forget", r, &id]);
        assert!(ok && out.contains("in no file"), "{target}: {out}");
        assert!(root.join("archive/a00000001.vv").exists() && !root.join("archive/a00000001.cold").exists(), "{target}: purged in place");
        assert!(varvo_core::files_holding(&root, b"qv81").unwrap().is_empty());
        let (ok, out) = varvo(&["archive-offload", r, target]);
        assert!(ok, "{out}");
        let (ok, out) = varvo(&["archive-fetch", r]);
        assert!(ok && out.contains("fetched back 1"), "{target}: {out}");
    }
    assert!(!base.join("far").exists() || std::fs::read_dir(base.join("far")).unwrap().next().is_none(), "fetching back removes the copies");
    std::fs::remove_dir_all(&base).unwrap();
}

#[test]
fn export_graph_lists_keyed_facts_and_what_they_name() {
    let root: PathBuf = std::env::temp_dir().join(format!("varvo-cli-graph-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let s = Store::create(&root, &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let fact = |t: &str| NewMemory { text: t.into(), embedding: vec![1.0, 0.0, 0.0, 0.0], trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() };
    s.write_keyed("Our Mutual Friend | author", &fact("The author of Our Mutual Friend is Charles Darwin.")).unwrap();
    s.write_keyed("Charles Darwin | spouse", &fact("Charles Darwin is married to Amala \"Paul\".")).unwrap();
    s.write_many(&[fact("an ordinary memory")]).unwrap();
    s.close().unwrap();
    let r = root.to_str().unwrap();
    let (ok, out) = varvo(&["export", r, "--graph"]);
    let rows: Vec<&str> = out.lines().collect();
    assert!(ok && rows.len() == 3 && rows[0] == "subject,property,text,id,names", "{out}");
    assert!(rows.iter().any(|l| l.starts_with("\"our mutual friend\",\"author\"") && l.ends_with(",\"charles darwin\"")), "an edge to the subject it names: {out}");
    assert!(rows.iter().any(|l| l.contains("Amala \"\"Paul\"\"")), "quotes doubled in CSV: {out}");
    let (ok, cy) = varvo(&["export", r, "--graph", "--cypher"]);
    assert!(ok && cy.lines().count() == 2 && cy.contains("MERGE (f)-[:NAMES]->(o)"), "{cy}");
    std::fs::remove_dir_all(&root).unwrap();
}
