//! Format tests: every record kind round-trips, every single-byte
//! flip is detected, and cutting a segment at any offset keeps exactly the records before it.

use varvo_core::format::*;

const MAX: usize = 1 << 20;
const DIMS: u16 = 8;
const PTR: EmbedSpec = EmbedSpec { dims: DIMS, encoding: ENC_F16 };
const STORE: Id = [7; 16];

fn vec8(seed: f32) -> Vec<f32> {
    (0..DIMS).map(|i| (i as f32 + seed).sin()).collect()
}

fn version(embedding: Embedding, body: Body, class: u8) -> Record {
    Record::Version(VersionRecord {
        class,
        level: 1,
        source_kind: 2,
        trust: 3,
        older_in_archive: true,
        memory_id: new_id(),
        version_id: new_id(),
        prev_version_id: new_id(),
        created_at: 1_795_420_800_000_000,
        first_seen: 1_000_000,
        last_access: [3_000_000, 2_000_000, 1_000_000],
        access_count: 3,
        strength: -4.25,
        expires_at: if class == 2 { 1_796_000_000_000_000 } else { 0 },
        model_hash: [1, 2, 3, 4, 5, 6, 7, 8],
        cluster_no: 0x412,
        importance: 2,
        session_no: 42,
        embedding,
        body,
    })
}

fn small(body: SmallBody) -> Record {
    Record::Small(SmallRecord { source_kind: 1, trust: 2, memory_id: new_id(), time: 123_456_789, body })
}

/// One record of every kind, with every body field set somewhere.
fn samples() -> Vec<Record> {
    let full = Body {
        text: Some("User prefers tea — çay".into()),
        sources: Some(vec![(new_id(), new_id()), (new_id(), new_id())]),
        provenance: Some(r#"{"origin":"chat","session":"s1"}"#.into()),
        links: Some(vec![new_id()]),
        keep: Some(vec!["Paris".into(), "2026-11-23".into(), "".into()]),
        cache_key: None,
        keywords: Some(vec!["tea".into(), "user".into()]),
        attributes: Some("{}".into()),
        media: Some(r#"{"type":"image/png","uri":"photos/a.png"}"#.into()),
        unknown_optional: vec![(0x4100, vec![9, 9, 9])],
    };
    let cache = Body { text: Some("tool result".into()), cache_key: Some([0xAB; 32]), ..Default::default() };
    vec![
        version(Embedding::from_f32_f16(&vec8(0.0)), full, 0),
        version(Embedding::from_f32_i8(&vec8(1.0)), cache, 2),
        version(Embedding::F16(vec![]), Body { text: Some(String::new()), links: Some(vec![]), ..Default::default() }, 3),
        small(SmallBody::Access),
        small(SmallBody::Uses { earlier: 41 }),
        small(SmallBody::Note { text: "adds: also likes green tea".into(), conflict: false }),
        small(SmallBody::Note { text: String::new(), conflict: true }),
        small(SmallBody::Tombstone { pointer_only: false }),
        small(SmallBody::Tombstone { pointer_only: true }),
        small(SmallBody::Pointer { home_cluster: 77, embedding: Some(Embedding::from_f32_f16(&vec8(2.0))) }),
        small(SmallBody::Pointer { home_cluster: 77, embedding: None }),
    ]
}

fn decode(b: &[u8]) -> Result<Record> {
    let len = frame(b, MAX).ok_or(FormatError::BadChecksum)?;
    parse(&b[..len], PTR)
}

#[test]
fn media_field_bytes_match_the_spec() {
    // U16 tag 0x4003, u32 length, the UTF-8 JSON
    let json = r#"{"type":"image/png","uri":"a.png"}"#;
    let mut b = Vec::new();
    Body { media: Some(json.into()), ..Default::default() }.encode(&mut b);
    let mut want = vec![0x03, 0x40];
    want.extend_from_slice(&(json.len() as u32).to_le_bytes());
    want.extend_from_slice(json.as_bytes());
    assert_eq!(b, want);
    assert_eq!(Body::decode(&b).unwrap().media.as_deref(), Some(json));
}

#[test]
fn every_record_kind_round_trips() {
    for r in samples() {
        let b = r.encode();
        assert_eq!(b.len() % 8, 0);
        assert_eq!(decode(&b).unwrap(), r);
    }
}

#[test]
fn every_byte_flip_is_detected() {
    for r in samples() {
        let b = r.encode();
        for i in 0..b.len() {
            for x in 1..=255u8 {
                let mut d = b.clone();
                d[i] ^= x;
                assert!(decode(&d).is_err(), "flip {x:#x} at byte {i} of {r:?} went unnoticed");
            }
        }
    }
}

#[test]
fn headers_and_footer_detect_every_flip() {
    let h = SegmentHeader { common: CommonHeader::new(file_type::SEGMENT, STORE), cluster_no: 3, segment_no: 9, created_at: 5 };
    let f = SealFooter { record_count: 2, records_bytes: 400, sealed_at: 6 };
    let (hb, fb) = (h.encode(), f.encode());
    assert_eq!(SegmentHeader::decode(&hb).unwrap(), h);
    assert_eq!(SealFooter::decode(&fb).unwrap(), f);
    assert_eq!(&hb[..8], &[0x89, b'V', b'R', b'V', 0x0D, 0x0A, 0x1A, 0x0A]);
    for i in 0..hb.len() {
        for x in 1..=255u8 {
            let mut d = hb;
            d[i] ^= x;
            assert!(SegmentHeader::decode(&d).is_err(), "header byte {i}");
        }
    }
    for i in 0..fb.len() {
        for x in 1..=255u8 {
            let mut d = fb;
            d[i] ^= x;
            assert!(SealFooter::decode(&d).is_none(), "footer byte {i}");
        }
    }
}

fn segment(sealed: bool) -> (Vec<u8>, Vec<(u64, Record)>) {
    let h = SegmentHeader { common: CommonHeader::new(file_type::SEGMENT, STORE), cluster_no: 1, segment_no: 1, created_at: 0 };
    let mut b = h.encode().to_vec();
    let mut recs = Vec::new();
    for r in samples() {
        recs.push((b.len() as u64, r.clone()));
        b.extend(r.encode());
    }
    if sealed {
        let f = SealFooter { record_count: recs.len() as u32, records_bytes: (b.len() - 64) as u64, sealed_at: 1 };
        b.extend(f.encode());
    }
    (b, recs)
}

#[test]
fn a_sealed_segment_with_a_wrong_count_but_whole_records_reads_whole() {
    // a build that sealed segments opened from their tail wrote too small a count
    let (mut b, recs) = segment(true);
    let f = SealFooter { record_count: 1, records_bytes: (b.len() - 64 - SEAL_LEN) as u64, sealed_at: 1 };
    let at = b.len() - SEAL_LEN;
    b[at..].copy_from_slice(&f.encode());
    let s = scan_segment(&b, PTR, MAX).unwrap();
    assert_eq!(s.records, recs);
    assert!(s.seal.is_some() && s.damaged.is_empty());
}

#[test]
fn cutting_a_segment_keeps_exactly_the_records_before_the_cut() {
    for sealed in [false, true] {
        let (b, recs) = segment(sealed);
        for cut in 0..=b.len() {
            let s = scan_segment(&b[..cut], PTR, MAX);
            if cut < SEGMENT_HEADER_LEN {
                assert!(s.is_err());
                continue;
            }
            let s = s.unwrap();
            let want: Vec<_> = recs.iter().filter(|(o, r)| *o as usize + r.encode().len() <= cut).cloned().collect();
            assert_eq!(s.records, want, "cut at {cut}");
            assert_eq!(s.seal.is_some(), sealed && cut == b.len());
            assert_eq!(s.end as usize, want.last().map_or(64, |(o, r)| *o as usize + r.encode().len()));
        }
    }
}

#[test]
fn a_damaged_record_in_a_sealed_segment_is_reported_not_refused() {
    let (mut b, recs) = segment(true);
    let n = b.len();
    b[n - 40] ^= 1; // inside the last record: footer still valid, records no longer fill it
    let s = scan_segment(&b, PTR, MAX).unwrap();
    let last = recs.last().unwrap().0;
    assert_eq!(s.records, recs[..recs.len() - 1], "every other record still read");
    assert_eq!(s.damaged, [(last, (n - SEAL_LEN) as u64 - last)], "the stretch, listed");
    assert!(s.seal.is_some());
}

#[test]
fn checksum_valid_but_invalid_record_refuses_segment_instead_of_truncating() {
    // An unknown critical tag (0x0100) slipped in through the optional list.
    let bad = version(Embedding::F16(vec![]), Body { unknown_optional: vec![(0x0100, vec![1])], ..Default::default() }, 0);
    assert_eq!(decode(&bad.encode()), Err(FormatError::UnknownCriticalTag(0x0100)));
    let (mut b, _) = segment(false);
    b.extend(bad.encode());
    assert!(scan_segment(&b, PTR, MAX).is_err());
}

#[test]
fn body_rejects_duplicate_and_overrunning_fields() {
    let field = |tag: u16, v: &[u8]| [&tag.to_le_bytes()[..], &(v.len() as u32).to_le_bytes(), v].concat();
    assert!(Body::decode(&[field(1, b"a"), field(1, b"b")].concat()).is_err());
    assert!(Body::decode(&field(1, b"abc")[..8]).is_err());
    assert!(Body::decode(&field(TAG_LINKS, &[0; 15])).is_err());
    // Any order is accepted; unknown optional tags are kept.
    let b = Body::decode(&[field(0x4999, b"x"), field(1, b"hi")].concat()).unwrap();
    assert_eq!(b.text.as_deref(), Some("hi"));
    assert_eq!(b.unknown_optional, vec![(0x4999, b"x".to_vec())]);
}

#[test]
fn embeddings_convert_within_precision() {
    let v = vec8(0.5);
    for (e, tol) in [(Embedding::from_f32_f16(&v), 1e-3), (Embedding::from_f32_i8(&v), 1.0 / 127.0)] {
        for (a, b) in v.iter().zip(e.to_f32()) {
            assert!((a - b).abs() <= tol, "{a} vs {b}");
        }
    }
}

#[test]
fn ids_are_uuidv7_and_sort_by_time() {
    let ids: Vec<Id> = (0..1000).map(|_| new_id()).collect();
    assert!(ids.iter().all(|id| id[6] >> 4 == 7 && id[8] >> 6 == 0b10));
    assert!(ids.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn vectors_file_round_trips_and_every_flipped_byte_is_caught() {
    let store = new_id();
    for spec in [EmbedSpec { dims: 5, encoding: ENC_F16 }, EmbedSpec { dims: 5, encoding: ENC_I8 }, EmbedSpec { dims: 5, encoding: ENC_I4 }] {
        let rows: Vec<VectorRow> = (0..4u8)
            .map(|i| {
                let x: Vec<f32> = (0..5).map(|j| (i as f32 - j as f32) * 0.3).collect();
                let mut embedding = Vec::new();
                match spec.encoding {
                    ENC_F16 => Embedding::from_f32_f16(&x).encode(&mut embedding),
                    ENC_I8 => Embedding::from_f32_i8(&x).encode(&mut embedding),
                    _ => embedding = int4(&x), // a vectors file's 4-bit rows
                }
                VectorRow { memory_id: new_id(), segment_no: i as u32 + 1, offset: 64 + i as u64 * 200, home: (i % 2) as u32 * 7, norm: 1.5 + i as f32, embedding }
            })
            .collect();
        let f = VectorsFile { cluster_no: 9, covered: (3, 4096), spec, rows };
        let b = f.encode(store);
        let back = VectorsFile::decode(&b, store).unwrap();
        let mut want = f.rows.clone();
        want.sort_by_key(|r| r.memory_id);
        assert_eq!((back.cluster_no, back.covered, back.spec, back.rows), (9, (3, 4096), spec, want));
        assert_eq!(back_len(&b, spec), b.len(), "layout as specified");
        for i in 0..b.len() {
            let mut d = b.clone();
            d[i] ^= 0x01;
            assert!(VectorsFile::decode(&d, store).is_err(), "byte {i} of {:?}", spec);
        }
        assert!(VectorsFile::decode(&b, new_id()).is_err(), "another store's file");
        // decode_f32 gives exactly what decode + to_f32 gives (records' encodings only)
        for r in f.rows.iter().filter(|_| spec.encoding != ENC_I4) {
            let mut out = vec![0f32; 5];
            Embedding::decode_f32(&r.embedding, spec, &mut out).unwrap();
            assert_eq!(out, Embedding::decode(&r.embedding, spec).unwrap().to_f32());
        }
    }
}

/// 64-byte header, rows of 36 + embedding bytes rounded up to 8, a 4-byte crc.
fn back_len(b: &[u8], spec: EmbedSpec) -> usize {
    let stride = (36 + row_embedding_len(spec).unwrap()).div_ceil(8) * 8;
    64 + stride * u32::from_le_bytes(b[44..48].try_into().unwrap()) as usize + 4
}

/// The 4-bit layout of The scale, then signed nibbles, the first low.
#[test]
fn int4_rows_are_laid_out_as_the_spec_says() {
    let b = int4(&[0.7, -0.35, 0.0, 0.1, -0.7]);
    let scale = f32::from_le_bytes(b[..4].try_into().unwrap());
    assert!((scale - 0.1).abs() < 1e-7);
    // 7 and -4 (-3.5 rounds away from zero), then 0 and 1, then -7 and a zero high half
    assert_eq!(&b[4..], &[0x07 | (0x0c << 4), 1 << 4, 0x09]);
    assert_eq!(row_embedding_len(EmbedSpec { dims: 5, encoding: ENC_I4 }), Some(4 + 3));
    assert_eq!(int4(&[0.0, 0.0]), [0, 0, 0, 0, 0], "all zero: scale 0");
}

#[test]
fn archive_blocks_are_split_at_the_limit_and_a_larger_claim_is_refused() {
    // about 70 MB of records: two blocks, split between records, each within the limit
    // an optional field, stored as given (a text this long would be compressed)
    let one = version(Embedding::F16(vec![]), Body { unknown_optional: vec![(0x4fff, vec![b'x'; 900_000])], ..Default::default() }, 0).encode();
    let mut records = Vec::new();
    for _ in 0..78 {
        records.extend(&one);
        records.resize(records.len().div_ceil(8) * 8, 0);
    }
    let blocks = archive_block(&records);
    let (mut o, mut back) = (0, Vec::new());
    while o < blocks.len() {
        let (n, raw) = read_block(&blocks[o..]).expect("each block reads");
        assert!(raw.len() <= ARCHIVE_BLOCK_MAX);
        back.extend(raw);
        o += n;
    }
    assert!(o > 0 && back == records, "every record, in order, in more than one block");
    assert!(read_block(&blocks).unwrap().1.len() < records.len(), "it was split");

    // a crafted block whose checksum passes but which claims more than the limit
    let c = vec![0u8; 16];
    let mut b = Vec::new();
    b.extend_from_slice(&(c.len() as u32).to_le_bytes());
    b.extend_from_slice(&((ARCHIVE_BLOCK_MAX + 1) as u32).to_le_bytes());
    let k = crc32c::crc32c_append(crc32c::crc32c(&b), &c);
    b.extend_from_slice(&k.to_le_bytes());
    b.extend_from_slice(&c);
    assert!(read_block(&b).is_none(), "refused before allocating for it");
}

/// `purge.vv`: round-trips, byte for byte as specified, and every flip is caught.
#[test]
fn the_purge_list_round_trips_and_detects_every_flip() {
    let ids: std::collections::BTreeSet<Id> = [[1; 16], [9; 16]].into();
    let b = encode_purge(&ids, STORE);
    assert_eq!(b.len(), 40 + 4 + 32 + 4);
    assert_eq!((b[12], &b[40..44]), (file_type::PURGE, &2u32.to_le_bytes()[..]));
    assert_eq!(&b[44..60], &[1; 16]);
    assert_eq!(decode_purge(&b, STORE).unwrap(), ids);
    assert!(decode_purge(&b, [8; 16]).is_err(), "another store's");
    assert!(decode_purge(&encode_purge(&Default::default(), STORE), STORE).unwrap().is_empty());
    for i in 0..b.len() {
        for x in 1..=255u8 {
            let mut d = b.clone();
            d[i] ^= x;
            assert!(decode_purge(&d, STORE).is_err(), "flip {x:#x} at byte {i}");
        }
    }
}
