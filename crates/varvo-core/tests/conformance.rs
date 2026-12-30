//! The conformance kit (`conformance/`): segment files with known bytes and their expected
//! decoded values, so other implementations of the format can check themselves. This test builds
//! every case from fixed inputs and checks the committed files match byte for byte, and that this
//! implementation decodes them to the expected values. `VARVO_WRITE_KIT=1` writes the kit afresh.
use serde_json::{json, Value};
use varvo_core::format::*;
use std::fs;
use std::path::PathBuf;

const STORE: Id = [0x11; 16];
const SPEC: EmbedSpec = EmbedSpec { dims: 4, encoding: ENC_I8 };
const MAX: usize = 1 << 20;

fn id(n: u8) -> Id {
    let mut b = [0u8; 16];
    b[0] = 0x01;
    b[15] = n;
    b
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn emb() -> Embedding {
    Embedding::I8 { scale: 0.5, values: vec![1, -2, 3, -4] }
}

fn emb_json(e: &Embedding) -> Value {
    match e {
        Embedding::I8 { scale, values } => json!({"encoding": "int8", "scale": scale, "values": values}),
        Embedding::F16(v) => json!({"encoding": "float16", "bits": v}),
    }
}

/// The version record and one of each small record, all fixed.
fn records() -> Vec<Record> {
    let v = VersionRecord {
        class: 0,
        level: 0,
        source_kind: 0,
        trust: 3,
        older_in_archive: false,
        memory_id: id(1),
        version_id: id(2),
        prev_version_id: [0; 16],
        created_at: 1_790_000_000_000_000,
        first_seen: 3_600_000_000,
        last_access: [7_200_000_000, 0, 0],
        access_count: 1,
        strength: 0.25,
        expires_at: 0,
        model_hash: [1, 2, 3, 4, 5, 6, 7, 8],
        cluster_no: 1,
        importance: 1,
        session_no: 42,
        embedding: emb(),
        body: Body {
            text: Some("The user's locker is 4471 in building C".into()),
            provenance: Some(r#"{"origin":"chat"}"#.into()),
            keep: Some(vec!["4471".into(), "building C".into()]),
            links: Some(vec![id(9)]),
            ..Default::default()
        },
    };
    let small = |body| Record::Small(SmallRecord { source_kind: 5, trust: 3, memory_id: id(1), time: 9_000_000_000, body });
    vec![
        Record::Version(v),
        small(SmallBody::Uses { earlier: 2 }),
        Record::Small(SmallRecord { source_kind: 3, trust: 0, memory_id: id(1), time: 9_100_000_000, body: SmallBody::Note { text: "a web page says building D".into(), conflict: true } }),
        small(SmallBody::Tombstone { pointer_only: true }),
        Record::Small(SmallRecord { source_kind: 0, trust: 3, memory_id: id(1), time: 0, body: SmallBody::Pointer { home_cluster: 7, embedding: Some(emb()) } }),
        Record::Small(SmallRecord { source_kind: 4, trust: 3, memory_id: id(1), time: 0, body: SmallBody::Pointer { home_cluster: 7, embedding: None } }),
    ]
}

fn rec_json(r: &Record) -> Value {
    match r {
        Record::Version(v) => json!({
            "kind": "version", "class": v.class, "level": v.level, "source_kind": v.source_kind, "trust": v.trust,
            "older_in_archive": v.older_in_archive, "memory_id": hex(&v.memory_id), "version_id": hex(&v.version_id),
            "prev_version_id": hex(&v.prev_version_id), "created_at": v.created_at, "first_seen": v.first_seen,
            "last_access": v.last_access, "access_count": v.access_count, "strength": v.strength, "expires_at": v.expires_at,
            "model_hash": hex(&v.model_hash), "cluster_no": v.cluster_no, "importance": v.importance, "session_no": v.session_no,
            "embedding": emb_json(&v.embedding),
            "body": {"text": v.body.text, "provenance": v.body.provenance, "keep": v.body.keep,
                     "links": v.body.links.as_ref().map(|l| l.iter().map(|i| hex(i)).collect::<Vec<_>>())},
        }),
        Record::Small(s) => {
            let mut o = json!({"source_kind": s.source_kind, "trust": s.trust, "memory_id": hex(&s.memory_id), "time": s.time});
            let extra = match &s.body {
                SmallBody::Access => json!({"kind": "access", "earlier": 0}),
                SmallBody::Uses { earlier } => json!({"kind": "access", "earlier": earlier}),
                SmallBody::Note { text, conflict } => json!({"kind": "note", "text": text, "conflict": conflict}),
                SmallBody::Tombstone { pointer_only } => json!({"kind": "tombstone", "pointer_only": pointer_only}),
                SmallBody::Pointer { home_cluster, embedding } => json!({"kind": "pointer", "home_cluster": home_cluster, "embedding": embedding.as_ref().map(emb_json)}),
            };
            o.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            o
        }
    }
}

/// A segment of these records: its bytes, and each record's offset.
fn segment(recs: &[Record], sealed: bool) -> (Vec<u8>, Vec<u64>) {
    let h = SegmentHeader { common: CommonHeader::new(file_type::SEGMENT, STORE), cluster_no: 1, segment_no: 1, created_at: 1_790_000_000_000_000 };
    let (mut b, mut offs) = (h.encode().to_vec(), Vec::new());
    for r in recs {
        offs.push(b.len() as u64);
        b.extend(r.encode());
        b.resize(b.len().div_ceil(8) * 8, 0);
    }
    if sealed {
        let f = SealFooter { record_count: recs.len() as u32, records_bytes: (b.len() - SEGMENT_HEADER_LEN) as u64, sealed_at: 1_790_000_100_000_000 };
        b.extend(f.encode());
    }
    (b, offs)
}

/// Every case: (file name, bytes, expected).
fn cases() -> Vec<(String, Vec<u8>, Value)> {
    let recs = records();
    let all: Vec<Value> = recs.iter().map(rec_json).collect();
    let expect = |outcome: &str, offs: &[u64], keep: &[usize], end: u64, sealed: bool, damaged: Value| {
        json!({"outcome": outcome, "sealed": sealed, "end": end, "damaged": damaged,
               "records": keep.iter().map(|&i| { let mut r = all[i].clone(); r["offset"] = json!(offs[i]); r }).collect::<Vec<_>>()})
    };
    let mut out = Vec::new();
    let (open, offs) = segment(&recs, false);
    out.push(("segment-open.vv".into(), open.clone(), expect("read", &offs, &[0, 1, 2, 3, 4, 5], open.len() as u64, false, json!([]))));
    let (sealed, offs_s) = segment(&recs, true);
    out.push(("segment-sealed.vv".into(), sealed.clone(), expect("read", &offs_s, &[0, 1, 2, 3, 4, 5], (sealed.len() - SEAL_LEN) as u64, true, json!([]))));
    // a crash's unfinished write: the first 30 bytes of another record, nothing valid after
    let mut torn = open.clone();
    torn.extend(&recs[1].encode()[..30]);
    out.push(("segment-torn-tail.vv".into(), torn, expect("torn_tail", &offs, &[0, 1, 2, 3, 4, 5], open.len() as u64, false, json!([]))));
    // damage: one byte flipped inside the note; the records after it are still read
    let mut dam = open.clone();
    dam[offs[2] as usize + 20] ^= 0xff;
    out.push(("segment-damaged-record.vv".into(), dam, expect("damaged", &offs, &[0, 1, 3, 4, 5], open.len() as u64, false, json!([[offs[2], offs[3] - offs[2]]]))));
    // a record whose checksums pass but whose content is invalid: the segment is refused
    let bad = Record::Version(VersionRecord { body: Body { unknown_optional: vec![(0x0100, vec![1])], ..Default::default() }, ..match &recs[0] { Record::Version(v) => v.clone(), _ => unreachable!() } });
    let (refused, _) = segment(&[bad], false);
    out.push(("segment-unknown-critical-tag.vv".into(), refused, json!({"outcome": "refuse", "reason": "unknown critical tag 0x0100"})));
    // a text long enough to be stored compressed (body tag 0x0007, one zstd frame)
    let long = Record::Version(VersionRecord { body: Body { text: Some("The user's locker is 4471 in building C, next to the north stairs. ".repeat(6)), ..Default::default() }, ..match &recs[0] { Record::Version(v) => v.clone(), _ => unreachable!() } });
    let (packed, offs_p) = segment(std::slice::from_ref(&long), false);
    let at = offs_p[0] as usize + 160 + emb_len();
    assert_eq!(u16::from_le_bytes([packed[at], packed[at + 1]]), TAG_TEXT_ZSTD, "the text is stored compressed");
    let mut r = rec_json(&long);
    r["offset"] = json!(offs_p[0]);
    out.push(("segment-compressed-text.vv".into(), packed.clone(), json!({"outcome": "read", "sealed": false, "end": packed.len() as u64, "damaged": [], "records": [r]})));
    out
}

/// The embedding's bytes in a record.
fn emb_len() -> usize {
    let mut b = Vec::new();
    emb().encode(&mut b);
    b.len()
}

/// The store's small fixed-layout files: (file name, bytes, expected values).
fn file_cases() -> Vec<(String, Vec<u8>, Value)> {
    let mut out = Vec::new();
    let clock = ClockFile { agent_time: 36_000_000_000, last_wall_time: 1_790_000_000_000_000 };
    out.push(("clock.vv".into(), clock.encode(STORE), json!({"agent_time": clock.agent_time, "last_wall_time": clock.last_wall_time})));
    let focus = vec![FocusEntry { memory_id: id(1), added_at: 3_600_000_000, pinned_until: 0 }, FocusEntry { memory_id: id(3), added_at: 0, pinned_until: i64::MAX }];
    out.push(("focus.vv".into(), encode_focus(&focus, STORE), json!({"entries": focus.iter().map(|f| json!({"memory_id": hex(&f.memory_id), "added_at": f.added_at, "pinned_until": f.pinned_until})).collect::<Vec<_>>()})));
    let cen = CentroidsFile { model_hash: [1, 2, 3, 4, 5, 6, 7, 8], spec: SPEC, clusters: vec![CentroidEntry { cluster_no: 1, live_records: 12, centroid: emb() }, CentroidEntry { cluster_no: 4, live_records: 0, centroid: Embedding::I8 { scale: 0.0, values: vec![0; 4] } }] };
    out.push(("centroids.vv".into(), cen.encode(STORE), json!({"model_hash": hex(&cen.model_hash), "dims": 4, "encoding": "int8",
        "clusters": cen.clusters.iter().map(|c| json!({"cluster_no": c.cluster_no, "live_records": c.live_records, "centroid": emb_json(&c.centroid)})).collect::<Vec<_>>()})));
    let mut places = PlacesFile::default();
    places.memories.insert(id(1), LocatorMemory { home: 1, pointer: 4, archived: vec![ArchivedAt { version_id: id(5), level: 0, archive_no: 1, offset: 40 }, ArchivedAt { version_id: id(6), level: 1, archive_no: 1, offset: 4026 }] });
    places.memories.insert(id(3), LocatorMemory { home: 4, pointer: 0, archived: vec![] });
    out.push(("places.vv".into(), places.encode(STORE), json!({"memories": places.memories.iter().map(|(i, m)| json!({"memory_id": hex(i), "home": m.home, "pointer": m.pointer,
        "archived": m.archived.iter().map(|a| json!({"version_id": hex(&a.version_id), "level": a.level, "archive_no": a.archive_no, "offset": a.offset})).collect::<Vec<_>>()})).collect::<Vec<_>>()})));
    // enough words for three slot blocks and probing past collisions, some not ASCII, some the
    // derived terms (entity:, session:) a store also keeps there
    let mut words = WordsFile::default();
    for i in 0..300u32 {
        words.words.insert(format!("word{i:03}"), vec![1 + i % 7, 9 + i % 3]);
    }
    for (w, cs) in [("çay", vec![2]), ("日本", vec![3, 5]), ("entity:priya raman", vec![1]), ("session:7", vec![4, 6, 8])] {
        words.words.insert(w.into(), cs);
    }
    out.push(("words.vv".into(), words.encode(STORE), json!({"words": words.words})));
    // the same from older stores: file_type 18's 16-byte slots, and 12's u32 cluster numbers with half the slots empty
    out.push(("words-packed.vv".into(), words.encode_as(STORE, Lists::Packed), json!({"words": words.words})));
    out.push(("words-older.vv".into(), words.encode_as(STORE, Lists::Fixed), json!({"words": words.words})));

    // the locator as written now (memories, words and sessions empty: they live elsewhere), and one
    // from an older store that still holds them, which a reader must accept
    let loc_json = |l: &LocatorFile| json!({
        "covered": l.covered.iter().map(|(no, (s, o))| json!([no, s, o])).collect::<Vec<_>>(),
        "archive_covered": [l.archive_covered.0, l.archive_covered.1],
        "memories": l.memories.iter().map(|(i, m)| json!({"memory_id": hex(i), "home": m.home, "pointer": m.pointer,
            "archived": m.archived.iter().map(|a| json!({"version_id": hex(&a.version_id), "level": a.level, "archive_no": a.archive_no, "offset": a.offset})).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        "terms": l.terms,
        "cache_keys": l.cache_keys.iter().map(|(k, i)| json!([hex(k), hex(i)])).collect::<Vec<_>>(),
        "sessions": l.sessions.iter().map(|(s, ids)| json!([s, ids.iter().map(|i| hex(i)).collect::<Vec<_>>()])).collect::<Vec<_>>(),
    });
    let mut now = LocatorFile::default();
    now.covered.insert(1, (2, 4096));
    now.covered.insert(4, (1, 64));
    now.archive_covered = (1, 4026);
    now.cache_keys.insert([0xaa; 32], id(2));
    out.push(("locator.vv".into(), now.encode(STORE), loc_json(&now)));
    let mut old = now.clone();
    old.memories.insert(id(1), LocatorMemory { home: 1, pointer: 4, archived: vec![ArchivedAt { version_id: id(5), level: 0, archive_no: 1, offset: 40 }] });
    old.terms.insert("tea".into(), vec![1, 4]);
    old.sessions.insert(7, [id(1), id(3)].into_iter().collect());
    out.push(("locator-older.vv".into(), old.encode(STORE), loc_json(&old)));

    // a journal: one transaction committed and applied, with every entry kind but ARCHIVE (whose
    // block needs zstd), a second begun and never committed, then a torn last entry
    let rec_bytes = records()[0].encode();
    let tx1 = vec![
        Entry::Begin(vec!["clusters/c00000009".into(), "tmp/places.vv.1a2b".into()]),
        Entry::CreateCluster(9),
        Entry::Append { cluster_no: 9, segment_no: 1, offset: 64, version_id: id(7), bytes: rec_bytes.clone() },
        Entry::Seal { cluster_no: 9, segment_no: 1, offset: 64 + rec_bytes.len() as u64, footer: [0x5a; 32] },
        Entry::ReplaceFile { tmp: "tmp/places.vv.1a2b".into(), path: "places.vv".into(), crc: 0x1234_5678 },
        Entry::Retire("clusters/c00000002".into()),
        Entry::Drain { inbox: id(8), offset: 4096 },
        Entry::SwitchClusters,
        Entry::Commit,
        Entry::Applied,
    ];
    let mut journal = CommonHeader::new(file_type::JOURNAL, STORE).encode().to_vec();
    for e in &tx1 {
        journal.extend(e.encode(1));
    }
    journal.extend(Entry::Begin(vec![]).encode(2));
    journal.extend(Entry::CreateCluster(10).encode(2));
    let torn = Entry::Commit.encode(2);
    journal.extend(&torn[..torn.len() - 3]); // a crash mid-write
    let entry_json = |tx: u64, e: &Entry| -> Value {
        let mut j = match e {
            Entry::Begin(p) => json!({"type": "BEGIN", "paths": p}),
            Entry::CreateCluster(c) => json!({"type": "CREATE_CLUSTER", "cluster_no": c}),
            Entry::Append { cluster_no, segment_no, offset, version_id, bytes } => json!({"type": "APPEND", "cluster_no": cluster_no, "segment_no": segment_no, "offset": offset, "length": bytes.len(), "version_id": hex(version_id), "record": rec_json(&records()[0])}),
            Entry::Seal { cluster_no, segment_no, offset, footer } => json!({"type": "SEAL", "cluster_no": cluster_no, "segment_no": segment_no, "offset": offset, "footer": hex(footer)}),
            Entry::ReplaceFile { tmp, path, crc } => json!({"type": "REPLACE_FILE", "tmp": tmp, "path": path, "crc": crc}),
            Entry::Retire(p) => json!({"type": "RETIRE", "path": p}),
            Entry::Drain { inbox, offset } => json!({"type": "DRAIN", "inbox": hex(inbox), "offset": offset}),
            Entry::SwitchClusters => json!({"type": "SWITCH_CLUSTERS"}),
            Entry::Commit => json!({"type": "COMMIT"}),
            Entry::Applied => json!({"type": "APPLIED"}),
            Entry::Archive { .. } => unreachable!(),
        };
        j["tx_id"] = json!(tx);
        j
    };
    let mut want: Vec<Value> = tx1.iter().map(|e| entry_json(1, e)).collect();
    want.push(entry_json(2, &Entry::Begin(vec![])));
    want.push(entry_json(2, &Entry::CreateCluster(10)));
    let end = journal.len() - (torn.len() - 3);
    out.push(("journal.vv".into(), journal, json!({"entries": want, "read_through": end, "committed": [1], "applied": [1]})));

    // the archive: two blocks, versions kept without their embedding
    let archived: Vec<Record> = records().into_iter().map(|r| match r {
        Record::Version(v) => Record::Version(VersionRecord { embedding: Embedding::F16(Vec::new()), ..v }),
        r => r,
    }).collect();
    let raw = |rs: &[Record]| rs.iter().flat_map(|r| r.encode()).collect::<Vec<u8>>();
    let mut archive = CommonHeader::new(file_type::ARCHIVE, STORE).encode().to_vec();
    let mut blocks = Vec::new();
    for part in [&archived[..1], &archived[1..]] {
        archive.extend(varvo_core::format::archive_block(&raw(part)));
        let mut at = 0u64;
        blocks.push(json!({"records": part.iter().map(|r| { let mut j = rec_json(r); j["offset"] = json!(at); at += r.encode().len() as u64; j }).collect::<Vec<_>>()}));
    }
    out.push(("archive.vv".into(), archive, json!({"blocks": blocks})));

    // a cluster's cache: an index of a live memory, a pointer to a memory homed elsewhere and a
    // deleted one; vectors for the first two; terms for the live one
    let entry = |segment_no, offset, class, level, trust, deleted, pointer, importance| IndexEntry { segment_no, offset, first_seen: 1_000, last_access: [5_000, 4_000, 0], access_count: 2, class, level, trust, deleted, pointer, importance, expires_at: 0 };
    let mut index = IndexFile { cluster_no: 3, covered_through: (2, 4096), ..Default::default() };
    index.entries.insert(id(1), entry(1, 64, 0, 1, 3, false, false, 2));
    index.entries.insert(id(2), entry(2, 512, 0, 0, 2, false, true, 0));
    index.entries.insert(id(4), entry(1, 1024, 2, 0, 1, true, false, 0));
    let row = |m: Id, segment_no, offset, home| {
        let e = emb();
        let mut embedding = Vec::new();
        e.encode(&mut embedding);
        let x = e.to_f32();
        VectorRow { memory_id: m, segment_no, offset, home, norm: x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12), embedding }
    };
    let vectors = VectorsFile { cluster_no: 3, covered: (2, 4096), spec: SPEC, rows: vec![row(id(1), 1, 64, 0), row(id(2), 2, 512, 7)] };
    let mut terms = TermsFile { cluster_no: 3, covered: (2, 4096), ..Default::default() };
    terms.entries.push(TermsEntry { memory_id: id(1), segment_no: 1, offset: 64, tokens: 5 });
    terms.terms.insert("tea".into(), vec![(0, 2)]);
    terms.terms.insert("session:7".into(), vec![(0, 1)]);
    let bytes = CacheHeader::join(3, &index.encode(STORE), &vectors.encode(STORE), &terms.encode(STORE), STORE);
    let packed = CacheHeader::join(3, &index.encode(STORE), &vectors.encode(STORE), &terms.encode_as(STORE, Lists::Packed), STORE);
    let older = CacheHeader::join(3, &index.encode(STORE), &vectors.encode(STORE), &terms.encode_as(STORE, Lists::Fixed), STORE);
    let e_json = |m: &Id, e: &IndexEntry| json!({"memory_id": hex(m), "segment_no": e.segment_no, "offset": e.offset, "first_seen": e.first_seen, "last_access": e.last_access,
        "access_count": e.access_count, "class": e.class, "level": e.level, "trust": e.trust, "deleted": e.deleted, "pointer": e.pointer, "importance": e.importance, "expires_at": e.expires_at});
    let cache_json = json!({
        "cluster_no": 3,
        "index": {"covered_through": [2, 4096], "entries": index.entries.iter().map(|(m, e)| e_json(m, e)).collect::<Vec<_>>()},
        "vectors": {"covered": [2, 4096], "dims": 4, "encoding": "int8", "rows": vectors.rows.iter().map(|r| json!({"memory_id": hex(&r.memory_id), "segment_no": r.segment_no, "offset": r.offset, "home": r.home,
            "norm": (r.norm as f64 * 1e6).round() / 1e6, "embedding": emb_json(&emb())})).collect::<Vec<_>>()},
        "terms": {"covered": [2, 4096], "entries": [{"memory_id": hex(&id(1)), "segment_no": 1, "offset": 64, "tokens": 5}], "terms": {"session:7": [[0, 1]], "tea": [[0, 2]]}},
    });
    out.push(("cache.vv".into(), bytes, cache_json.clone()));
    // the same cache from older stores: its terms section in file_type 17's 16-byte slots, and in 11's fixed u32 lists
    out.push(("cache-packed.vv".into(), packed, cache_json.clone()));
    out.push(("cache-older.vv".into(), older, cache_json));
    out
}

#[test]
fn the_small_files_match_their_bytes_and_decode() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../conformance/files");
    let write = std::env::var("VARVO_WRITE_KIT").is_ok();
    if write {
        fs::create_dir_all(&dir).unwrap();
    }
    for (name, bytes, want) in file_cases() {
        let exp = dir.join(name.replace(".vv", ".json"));
        if write {
            fs::write(dir.join(&name), &bytes).unwrap();
            fs::write(&exp, serde_json::to_string_pretty(&want).unwrap() + "\n").unwrap();
        }
        assert_eq!(fs::read(dir.join(&name)).unwrap(), bytes, "{name}: the committed bytes are what the encoders write");
        assert_eq!(serde_json::from_str::<Value>(&fs::read_to_string(&exp).unwrap()).unwrap(), want, "{name}");
        // and this implementation reads them back (byte-flip tests for each are in store.rs and lookups.rs)
        let ok = match name.as_str() {
            "clock.vv" => ClockFile::decode(&bytes, STORE).is_ok(),
            "focus.vv" => decode_focus(&bytes, STORE).is_ok(),
            "centroids.vv" => CentroidsFile::decode(&bytes, STORE).is_ok(),
            "locator.vv" | "locator-older.vv" => LocatorFile::decode(&bytes, STORE).is_ok(),
            "journal.vv" => read_entries(&bytes).len() == 12,
            "archive.vv" => {
                let (mut o, mut n) = (40, 0);
                while let Some((len, _)) = bytes.get(o..).and_then(read_block) {
                    (o, n) = (o + len, n + 1);
                }
                n == 2 && o == bytes.len()
            }
            "words.vv" | "words-packed.vv" | "words-older.vv" => WordsFile::decode(&bytes, STORE).is_ok_and(|w| serde_json::to_value(&w.words).unwrap() == want["words"]),
            "cache.vv" | "cache-packed.vv" | "cache-older.vv" => CacheHeader::decode(&bytes, STORE).is_ok_and(|h| {
                let part = |(at, len): (u64, u64)| &bytes[at as usize..(at + len) as usize];
                IndexFile::decode(part(h.index), STORE).is_ok() && VectorsFile::decode(part(h.vectors), STORE).is_ok() && TermsFile::decode(part(h.terms), STORE).is_ok_and(|t| t.terms.len() == 2)
            }),
            _ => PlacesFile::decode(&bytes, STORE).is_ok(),
        };
        assert!(ok, "{name} decodes");
    }
}

#[test]
fn the_conformance_kit_matches_its_files_and_decodes_as_expected() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../conformance/segments");
    let write = std::env::var("VARVO_WRITE_KIT").is_ok();
    if write {
        fs::create_dir_all(&dir).unwrap();
    }
    for (name, bytes, want) in cases() {
        let exp = dir.join(name.replace(".vv", ".json"));
        if write {
            fs::write(dir.join(&name), &bytes).unwrap();
            fs::write(&exp, serde_json::to_string_pretty(&want).unwrap() + "\n").unwrap();
        }
        assert_eq!(fs::read(dir.join(&name)).unwrap(), bytes, "{name}: the committed bytes are what the encoders write");
        assert_eq!(serde_json::from_str::<Value>(&fs::read_to_string(&exp).unwrap()).unwrap(), want, "{name}: expected values");
        // and this implementation agrees
        match scan_segment(&bytes, SPEC, MAX) {
            Err(_) => assert_eq!(want["outcome"], "refuse", "{name}"),
            Ok(s) => {
                let got: Vec<Value> = s.records.iter().map(|(o, r)| { let mut v = rec_json(r); v["offset"] = json!(o); v }).collect();
                assert_eq!(json!(got), want["records"], "{name}: records");
                assert_eq!((s.end, s.seal.is_some(), json!(s.damaged)), (want["end"].as_u64().unwrap(), want["sealed"].as_bool().unwrap(), want["damaged"].clone()), "{name}");
            }
        }
    }
}

/// A whole store as a crash and a dead guest leave it (`conformance/store/`): a committed
/// transaction not yet applied in the journal, and a guest's inbox not yet drained. Its files hold
/// random ids and times, so it is written once (`VARVO_WRITE_KIT_STORE=1`), not rebuilt each run;
/// the test opens a copy and checks the state open must reach
/// (`conformance/store.json`).
#[test]
fn a_store_left_mid_transaction_with_a_guest_inbox_opens_to_the_expected_state() {
    use varvo_core::{Judge, Manifest, NewMemory, Outcome, Store};
    let kit = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../conformance");
    let copy = |from: &std::path::Path, to: &std::path::Path| {
        fn walk(a: &std::path::Path, b: &std::path::Path) {
            fs::create_dir_all(b).unwrap();
            for e in fs::read_dir(a).unwrap() {
                let p = e.unwrap().path();
                let t = b.join(p.file_name().unwrap());
                if p.is_dir() { walk(&p, &t) } else { fs::copy(&p, &t).unwrap(); }
            }
        }
        walk(from, to)
    };
    let tmp = std::env::temp_dir().join(format!("varvo-kit-store-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    if std::env::var("VARVO_WRITE_KIT_STORE").is_ok() {
        struct Contradicts;
        impl Judge for Contradicts {
            fn judge(&self, _: &str, _: &str) -> Outcome {
                Outcome::Contradicts
            }
        }
        let mem = |t: &str, e: [f32; 4]| NewMemory { text: t.into(), embedding: e.to_vec(), trust: 3, provenance: r#"{"origin":"kit"}"#.into(), ..Default::default() };
        let (before, after, guest) = (tmp.join("before"), tmp.join("after"), tmp.join("guest"));
        let s = Store::create(&before, &Manifest::new("kit-model", 4, new_id(), 0)).unwrap();
        let mut ids = Vec::new();
        for (t, e) in [("The user lives in Paris", [1.0, 0.0, 0.0, 0.0]), ("The user drinks tea", [0.0, 1.0, 0.0, 0.0]), ("The office is on floor 3", [0.0, 0.0, 1.0, 0.0])] {
            let (id, p) = s.write(&mem(t, e)).unwrap();
            p.wait().unwrap();
            ids.push(id);
        }
        s.close().unwrap();
        // the transaction: a rewrite, journaled; the store is kept as it was before it, plus the
        // journal cut after COMMIT, so nothing of it is applied yet
        copy(&before, &after);
        let s = Store::open(&after).unwrap();
        assert!(matches!(s.rewrite_on_surprise(ids[0], &mem("The user lives in Berlin", [0.6, 0.0, 0.0, 0.8]), &Contradicts).unwrap(), varvo_core::Action::Rewritten { .. }));
        drop(s);
        let jpath = fs::read_dir(after.join("journal")).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|x| x == "vv")).expect("the journal stays after a drop");
        let journal = fs::read(&jpath).unwrap();
        let entries = read_entries(&journal);
        let applied = entries.iter().position(|(_, _, e)| matches!(e, Entry::Applied)).unwrap();
        // the guest's queued write, in a copy whose owner waits a minute before draining
        copy(&before, &guest);
        Store::set_setting(&guest, "durability.group_commit_ms", "60000").unwrap(); // so the owner doesn't drain the inbox before it is copied
        let owner = Store::open(&guest).unwrap();
        let g = Store::join(&guest).unwrap();
        let (gid, p) = g.write(&mem("The guest noted the printer is broken", [0.0, 0.0, 0.0, 1.0])).unwrap();
        p.wait().unwrap();
        let inbox: Vec<_> = fs::read_dir(guest.join("inbox")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "vv")).collect();
        assert_eq!(inbox.len(), 1);
        let inbox_bytes = fs::read(&inbox[0]).unwrap();
        std::mem::forget((g, owner)); // never drained: the guest is gone, as after a crash
        let out = kit.join("store");
        let _ = fs::remove_dir_all(&out);
        copy(&before, &out);
        fs::create_dir_all(out.join("journal")).unwrap();
        fs::write(out.join("journal").join(jpath.file_name().unwrap()), &journal[..entries[applied].0]).unwrap();
        fs::create_dir_all(out.join("inbox")).unwrap();
        fs::write(out.join("inbox").join(inbox[0].file_name().unwrap()), &inbox_bytes).unwrap();
        let want = json!({
            "memories": [
                {"id": hex(&ids[0]), "text": "The user lives in Berlin", "trust": 3, "level": 0, "versions_archived": 1},
                {"id": hex(&ids[1]), "text": "The user drinks tea", "trust": 3, "level": 0, "versions_archived": 0},
                {"id": hex(&ids[2]), "text": "The office is on floor 3", "trust": 3, "level": 0, "versions_archived": 0},
                {"id": hex(&gid), "text": "The guest noted the printer is broken", "trust": 3, "level": 0, "versions_archived": 0},
            ],
            "journal_after_open": 0,
            "inboxes_after_open": 0,
        });
        fs::write(kit.join("store.json"), serde_json::to_string_pretty(&want).unwrap() + "\n").unwrap();
    }
    // as committed: one transaction committed and not applied, one inbox not drained
    let jfile = fs::read_dir(kit.join("store/journal")).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|x| x == "vv")).unwrap();
    let j = fs::read(jfile).unwrap();
    let kinds: Vec<_> = read_entries(&j).into_iter().map(|(_, _, e)| e).collect();
    assert!(kinds.iter().any(|e| matches!(e, Entry::Commit)) && !kinds.iter().any(|e| matches!(e, Entry::Applied)), "committed, not applied");
    let want: Value = serde_json::from_str(&fs::read_to_string(kit.join("store.json")).unwrap()).unwrap();
    let work = tmp.join("open");
    let _ = fs::remove_dir_all(&work);
    copy(&kit.join("store"), &work);
    let s = Store::open(&work).unwrap();
    let count = |d: &str| fs::read_dir(work.join(d)).map(|r| r.filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "vv")).count()).unwrap_or(0);
    assert_eq!(count("journal"), 0, "recovery applied the transaction and cleared the journal");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while s.memories().unwrap().len() < want["memories"].as_array().unwrap().len() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(20)); // the inbox drains at the first group commit
    }
    let mut got = Vec::new();
    for (id, _, _) in s.memories().unwrap() {
        let (_, _, v) = s.current(id).unwrap().unwrap();
        let archived = (0..4).filter(|l| s.recall_detail(id, Some(*l)).unwrap().is_some()).count();
        got.push(json!({"id": hex(&id), "text": v.body.text, "trust": v.trust, "level": v.level, "versions_archived": archived}));
    }
    let mut want_m = want["memories"].as_array().unwrap().clone();
    want_m.sort_by_key(|m| m["id"].as_str().unwrap().to_string());
    assert_eq!(got, want_m, "the state after open");
    while count("inbox") > 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(20)); // a drained inbox whose guest has gone is removed
    }
    assert_eq!(count("inbox"), 0, "the inbox drained and removed");
    s.close().unwrap();
    fs::remove_dir_all(&tmp).unwrap();
}
