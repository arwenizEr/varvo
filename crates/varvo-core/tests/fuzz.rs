//! A mutation fuzzer for every parser, with no outside tools: the files of a real store are
//! mutated and fed to each decoder, which must never panic and never ask for a huge allocation
//!. `cargo test --test fuzz` runs a short pass; `FUZZ_SECS=600 cargo test --release
//! --test fuzz -- --ignored` runs for as long as asked.
use varvo_core::format::*;
use varvo_core::{Manifest, NewMemory, Store, Truncate};
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Remembers the largest single allocation, so a decoder trusting a length field shows up.
struct Counting;
static LARGEST: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LARGEST.fetch_max(l.size(), Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        LARGEST.fetch_max(l.size(), Ordering::Relaxed);
        System.alloc_zeroed(l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        LARGEST.fetch_max(n, Ordering::Relaxed);
        System.realloc(p, l, n)
    }
}
#[global_allocator]
static A: Counting = Counting;

/// No decode may ask for more than this at once: every file in the seed store is far smaller.
const ALLOC_LIMIT: usize = 256 << 20;
const D: u16 = 16;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// A store with every kind of file: segments, caches, the locator files, an archive, a journal.
const KV_KEY: &str = "fuzz-model|start";

fn seeds() -> (Id, Vec<(String, Vec<u8>)>) {
    let root = std::env::temp_dir().join(format!("varvo-fuzz-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mut m = Manifest::new("fuzz", D, new_id(), 0);
    (m.clusters.target_records, m.sleep.fade_batch) = (32, 1);
    (m.tokens.free_floor_percent, m.tokens.free_floor_mb) = (0.0, 0); // KV and token files on any disk
    let s = Store::create(&root, &m).unwrap();
    let id = s.manifest().store_id();
    let v = |i: usize| (0..D as usize).map(|j| ((i * 7 + j * 3) as f32 * 0.37).sin()).collect::<Vec<f32>>();
    let mems: Vec<NewMemory> = (0..200).map(|i| NewMemory { text: format!("note {i} about topic{} and code{}", i % 11, i % 37), embedding: v(i), trust: 3, keep: vec![format!("code{}", i % 37)], provenance: r#"{"o":1}"#.into(), ..Default::default() }).collect();
    let ids = s.write_many(&mems).unwrap();
    s.delete(ids[3]).unwrap();
    let version = |i: usize| s.current(ids[i]).unwrap().unwrap().2.version_id;
    assert!(s.kv_put(ids[0], version(0), KV_KEY, &[7u8; 300]).unwrap());
    assert!(s.kv_put_start(KV_KEY, &[9u8; 200]).unwrap());
    let rows: Vec<Vec<f32>> = (0..4).map(|i| (0..3 * 8).map(|j| ((i * 5 + j) % 13) as f32 / 6.0 - 1.0).collect()).collect();
    let items: Vec<(Id, Id, &[f32])> = (0..4).map(|i| (ids[i + 10], version(i + 10), &rows[i][..])).collect();
    assert_eq!(s.keep_token_vectors("fuzz-tokens", 8, &items).unwrap(), 4);
    let mut w = varvo_core::watch::Watch::default();
    s.changes(&mut w, false).unwrap();
    let watch = w.encode();
    s.advance_agent_clock(60 * 3_600_000_000);
    s.sleep(&Truncate).unwrap();
    s.close().unwrap();
    let mut out = Vec::new();
    let mut stack: Vec<PathBuf> = vec![root.clone()];
    while let Some(d) = stack.pop() {
        for e in fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(b) = fs::read(&p) {
                out.push((p.file_name().unwrap().to_string_lossy().into_owned(), b));
            }
        }
    }
    fs::remove_dir_all(&root).unwrap();
    out.push(("watch".into(), watch));
    for kind in ["k", "p", "t"] {
        assert!(out.iter().any(|(n, _)| n.starts_with(kind) && n.ends_with(".vv")), "no {kind} file to fuzz");
    }
    assert!(out.iter().any(|(n, _)| n.ends_with(".json")), "no meter file to fuzz");
    out.sort();
    (id, out)
}

/// Every decoder that could read this kind of file, results ignored: only panics matter.
fn decode_all(name: &str, b: &[u8], id: Id) {
    let spec = EmbedSpec { dims: D, encoding: ENC_I8 };
    let _ = scan_segment(b, spec, 1 << 20);
    let _ = CommonHeader::decode(b);
    let _ = read_entries(b);
    let mut o = 40; // archive blocks start after the common header
    while let Some((n, raw)) = b.get(o..).and_then(read_block) {
        let _ = (raw.len(), o);
        o += n.max(1);
    }
    if let Ok(h) = CacheHeader::decode(b, id) {
        let part = |(at, len): (u64, u64)| b.get(at as usize..(at as usize).saturating_add(len as usize)).unwrap_or(&[]);
        let _ = IndexFile::decode(part(h.index), id);
        let _ = TermsFile::decode(part(h.terms), id);
        let _ = VectorsFile::decode(part(h.vectors), id);
        let _ = VectorsView::new(part(h.vectors), id);
    }
    // KV files: the ids and key hash are taken from the bytes, so the checks behind them are reached
    let at = |r: std::ops::Range<usize>| -> Id { b.get(r).and_then(|x| x.try_into().ok()).unwrap_or([0; 16]) };
    let _ = varvo_core::kv::decode(b, id, &at(40..56), &at(56..72), KV_KEY);
    let _ = varvo_core::kv::decode(b, id, &[0; 16], &[0; 16], KV_KEY);
    let _ = varvo_core::tokens::decode_header(b, id);
    for e in b.get(64..).unwrap_or(&[]).chunks(48) {
        let _ = varvo_core::tokens::decode_entry(e);
    }
    let _ = varvo_core::tokens::dequantize(b, 8);
    let _ = varvo_core::MeterFile::decode(b);
    let _ = varvo_core::watch::Watch::decode(b);
    let _ = decode_purge(b, id);
    let _ = CheckedFile::decode(b, id);
    match name {
        "MANIFEST" | "MANIFEST.bak" => drop(Manifest::from_bytes(b)),
        _ => {
            let _ = IndexFile::decode(b, id);
            let _ = TermsFile::decode(b, id);
            let _ = VectorsView::new(b, id);
            let _ = CentroidsFile::decode(b, id);
            let _ = LocatorFile::decode(b, id);
            let _ = WordsFile::decode(b, id);
            let _ = decode_words_header(b, id);
            for l in [Lists::Fixed, Lists::Packed, Lists::Compact] {
                let _ = decode_words_list(b, l);
                let _ = list_start(b, l);
                let _ = decode_terms_block(b, l);
            }
            let _ = PlacesFile::decode(b, id);
            let _ = decode_places_header(b, id);
            let _ = decode_places_row(b);
            let _ = decode_places_archived(b);
            let _ = decode_focus(b, id);
            let _ = ClockFile::decode(b, id);
            for l in [Lists::Fixed, Lists::Packed, Lists::Compact] {
                let _ = decode_terms_list(b, 1 << 16, l);
            }
        }
    }
}

fn mutate(b: &[u8], other: &[u8], r: &mut Rng) -> Vec<u8> {
    let mut d = b.to_vec();
    for _ in 0..1 + r.below(4) {
        if d.is_empty() {
            break;
        }
        match r.below(6) {
            0 => {
                let i = r.below(d.len());
                d[i] ^= 1 << r.below(8);
            }
            1 => {
                let i = r.below(d.len());
                d[i] = r.next() as u8;
            }
            // a length or count field set to something huge or odd, at an aligned spot
            2 if d.len() >= 4 => {
                let i = r.below(d.len() / 4) * 4;
                let v: u32 = [u32::MAX, u32::MAX / 2, 1 << 30, 0, 1, 0x8000_0000][r.below(6)];
                d[i..i + 4].copy_from_slice(&v.to_le_bytes());
            }
            3 => d.truncate(r.below(d.len())),
            4 => d.extend((0..1 + r.below(64)).map(|_| r.next() as u8)),
            // a stretch of another file spliced in
            _ if !other.is_empty() => {
                let (at, from) = (r.below(d.len()), r.below(other.len()));
                let n = (1 + r.below(256)).min(other.len() - from).min(d.len() - at);
                d[at..at + n].copy_from_slice(&other[from..from + n]);
            }
            _ => {}
        }
    }
    d
}

fn u32_at(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
}

fn put32(d: &mut [u8], at: usize, v: u32) {
    d[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn crc(parts: &[&[u8]]) -> u32 {
    parts.iter().fold(0, |c, p| crc32c::crc32c_append(c, p))
}

/// Recomputes the checksums a reader checks first, as someone crafting a file would, so the
/// mutation reaches the parsing behind them: archive blocks, segment records, a trailing file CRC.
fn fix_checksums(name: &str, d: &mut [u8]) {
    let n = d.len();
    if name.starts_with('a') && name.ends_with(".vv") {
        let mut o = 40;
        while o + 12 <= n {
            let clen = u32_at(d, o) as usize;
            let Some(end) = (o + 12).checked_add(clen).filter(|e| *e <= n) else { break };
            let k = crc(&[&d[o..o + 8], &d[o + 12..end]]);
            put32(d, o + 8, k);
            o = end;
        }
    } else if name.starts_with('s') && name.ends_with(".vv") {
        let mut o = 64;
        while o + 48 <= n {
            if &d[o..o + 4] != b"RCD1" {
                o += 8;
                continue;
            }
            let len = (u32_at(d, o + 4) as usize).min(n - o);
            if len < 48 {
                o += 8;
                continue;
            }
            if (2..=5).contains(&d[o + 8]) {
                let k = crc(&[&d[o..o + 40], &d[o + 44..o + len]]);
                put32(d, o + 40, k);
            } else if len >= 160 {
                let hl = (u16::from_le_bytes([d[o + 8], d[o + 9]]) as usize).clamp(160, len);
                let kb = crc(&[&d[o + hl..o + len]]);
                put32(d, o + 140, kb);
                let kh = crc(&[&d[o..o + 152], &d[o + 156..o + hl]]);
                put32(d, o + 152, kh);
            }
            o += len.div_ceil(8) * 8;
        }
    } else if name.starts_with('t') && name.len() == 12 && n >= 64 {
        // token vectors: the header's CRC, then each 48-byte entry's
        let k = crc(&[&d[..56]]);
        put32(d, 56, k);
        let mut o = 64;
        while o + 48 <= n {
            let k = crc(&[&d[o..o + 44]]);
            put32(d, o + 44, k);
            o += 48;
        }
    } else if n >= 44 {
        let k = crc(&[&d[..n - 4]]);
        put32(d, n - 4, k);
    }
}

fn run(budget: Duration, iterations: usize) {
    let (id, seeds) = seeds();
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let (start, mut done) = (Instant::now(), 0);
    while done < iterations && start.elapsed() < budget {
        let (name, b) = &seeds[r.below(seeds.len())];
        let other = &seeds[r.below(seeds.len())].1;
        let mut d = mutate(b, other, &mut r);
        if r.below(2) == 0 {
            fix_checksums(name, &mut d);
        }
        LARGEST.store(0, Ordering::Relaxed);
        if catch_unwind(AssertUnwindSafe(|| decode_all(name, &d, id))).is_err() {
            let p = std::env::temp_dir().join(format!("varvo-fuzz-crash-{done}-{name}"));
            fs::write(&p, &d).unwrap();
            panic!("a decoder panicked on a mutated {name}; input saved to {}", p.display());
        }
        let big = LARGEST.load(Ordering::Relaxed);
        assert!(big <= ALLOC_LIMIT, "a decoder asked for {big} bytes at once on a mutated {name}");
        done += 1;
    }
    println!("{done} mutated inputs in {:.1} s, no panic, no allocation over {} MiB", start.elapsed().as_secs_f64(), ALLOC_LIMIT >> 20);
}

#[test]
fn no_parser_panics_or_overallocates_on_mutated_files() {
    run(Duration::from_secs(20), 20_000);
}

#[test]
#[ignore]
fn fuzz_for_as_long_as_asked() {
    let secs = std::env::var("FUZZ_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    run(Duration::from_secs(secs), usize::MAX);
}
