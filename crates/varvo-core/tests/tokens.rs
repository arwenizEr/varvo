//! The token-vector cache: kept across a reopen, only for the version and model asked, within the
//! budget and the free-space floor, merged and pruned by sleep, and gone after a delete's purge.

use std::fs;
use std::path::{Path, PathBuf};
use varvo_core::format::*;
use varvo_core::{Manifest, NewMemory, Store, Truncate};

const D: u16 = 4;
const T: u16 = 8; // numbers per token vector

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-tokens-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

fn manifest() -> Manifest {
    let mut m = Manifest::new("test-embed", D, new_id(), 0);
    (m.tokens.free_floor_percent, m.tokens.free_floor_mb) = (0.0, 0);
    m
}

fn mem(i: usize) -> NewMemory {
    let a = i as f32 * 0.37;
    NewMemory { text: format!("note {i}"), embedding: vec![a.cos(), a.sin(), 0.3, 0.2], trust: 3, provenance: r#"{"origin":"test"}"#.into(), ..Default::default() }
}

/// `n` token vectors for memory `i`.
fn rows(i: usize, n: usize) -> Vec<f32> {
    (0..n * T as usize).map(|j| ((i * 31 + j * 7) % 23) as f32 / 11.0 - 1.0).collect()
}

fn written(s: &Store, n: usize) -> Vec<(Id, Id)> {
    written_with(s, n, 0)
}

fn written_with(s: &Store, n: usize, importance: u8) -> Vec<(Id, Id)> {
    let ids = s.write_many(&(0..n).map(|i| NewMemory { importance, ..mem(i) }).collect::<Vec<_>>()).unwrap();
    ids.into_iter().map(|id| (id, s.current(id).unwrap().unwrap().2.version_id)).collect()
}

fn keep(s: &Store, model: &str, at: &[(Id, Id)], tokens: usize) {
    let r: Vec<Vec<f32>> = (0..at.len()).map(|i| rows(i, tokens)).collect();
    let items: Vec<(Id, Id, &[f32])> = at.iter().zip(&r).map(|((id, v), r)| (*id, *v, &r[..])).collect();
    assert_eq!(s.keep_token_vectors(model, T, &items).unwrap(), at.len());
}

fn close_enough(got: &[f32], want: &[f32]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1.0 / 127.0)
}

fn generations(root: &Path) -> usize {
    fs::read_dir(root.join("tokens")).map_or(0, |d| d.count())
}

#[test]
fn kept_vectors_come_back_after_a_reopen_for_that_version_and_model_only() {
    let root = scratch("reopen");
    let s = Store::create(&root, &manifest()).unwrap();
    let at = written(&s, 5);
    keep(&s, "colbert", &at, 3);
    // from RAM, before any write
    assert!(s.token_vectors("colbert", T, &at).unwrap().iter().all(|r| r.is_some()));
    s.close().unwrap();
    assert_eq!(generations(&root), 1);
    let s = Store::open(&root).unwrap();
    let got = s.token_vectors("colbert", T, &at).unwrap();
    for (i, g) in got.iter().enumerate() {
        assert!(close_enough(g.as_ref().unwrap(), &rows(i, 3)), "memory {i}");
    }
    // another version, another model, other dims, a memory never kept: misses
    let other = [(at[0].0, new_id()), (new_id(), new_id())];
    assert_eq!(s.token_vectors("colbert", T, &other).unwrap(), vec![None, None]);
    assert!(s.token_vectors("another", T, &at).unwrap().iter().all(|r| r.is_none()));
    assert!(s.token_vectors("colbert", T + 1, &at).unwrap().iter().all(|r| r.is_none()));
    // a newer generation wins: memory 0 kept again for a new version
    let newer = [(at[0].0, new_id())];
    keep(&s, "colbert", &newer, 2);
    s.close().unwrap();
    let s = Store::open(&root).unwrap();
    assert!(s.token_vectors("colbert", T, &at[..1]).unwrap()[0].is_none());
    assert!(close_enough(s.token_vectors("colbert", T, &newer).unwrap()[0].as_ref().unwrap(), &rows(0, 2)));
    assert!(s.keep_token_vectors("colbert", T, &[(at[0].0, at[0].1, &[1.0; 3][..])]).is_err(), "rows must be whole");
    s.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_guest_or_a_cache_turned_off_keeps_nothing() {
    let root = scratch("off");
    let mut m = manifest();
    m.tokens.cache_mb = 0;
    let s = Store::create(&root, &m).unwrap();
    let at = written(&s, 2);
    let r = rows(0, 2);
    assert_eq!(s.keep_token_vectors("colbert", T, &[(at[0].0, at[0].1, &r[..])]).unwrap(), 0);
    s.close().unwrap();
    assert_eq!(generations(&root), 0);
    Store::set_setting(&root, "tokens.cache_mb", "16").unwrap();
    let owner = Store::open(&root).unwrap();
    let guest = Store::join(&root).unwrap();
    assert_eq!(guest.keep_token_vectors("colbert", T, &[(at[0].0, at[0].1, &r[..])]).unwrap(), 0);
    // a guest reads what the owner wrote
    keep(&owner, "colbert", &at, 2);
    owner.close().unwrap();
    assert!(guest.token_vectors("colbert", T, &at).unwrap().iter().all(|r| r.is_some()));
    guest.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn nothing_is_written_below_the_free_space_floor_and_sleep_frees_it() {
    let root = scratch("floor");
    let s = Store::create(&root, &manifest()).unwrap();
    let at = written(&s, 3);
    keep(&s, "colbert", &at, 2);
    s.close().unwrap();
    assert_eq!(generations(&root), 1);
    // a floor of the whole disk: nothing more is written, and sleep deletes what is there
    Store::set_setting(&root, "tokens.free_floor_percent", "100").unwrap();
    let s = Store::open(&root).unwrap();
    keep(&s, "colbert", &at, 3);
    s.close().unwrap();
    assert_eq!(generations(&root), 1);
    let s = Store::open(&root).unwrap();
    s.sleep(&Truncate).unwrap();
    assert_eq!(generations(&root), 0);
    assert!(s.token_vectors("colbert", T, &at).unwrap().iter().all(|r| r.is_none()));
    s.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn over_the_budget_sleep_keeps_the_strongest_and_merges_small_generations() {
    let root = scratch("budget");
    let s = Store::create(&root, &manifest()).unwrap();
    // eight sessions of eight memories, about 0.25 MB each
    let mut all = Vec::new();
    for round in 0..8 {
        let at = written_with(&s, 8, if round == 0 { 2 } else { 0 });
        let r: Vec<Vec<f32>> = (0..8).map(|i| rows(round * 8 + i, 4000)).collect();
        let items: Vec<(Id, Id, &[f32])> = at.iter().zip(&r).map(|((id, v), r)| (*id, *v, &r[..])).collect();
        s.keep_token_vectors("colbert", T, &items).unwrap();
        s.save_tokens_for_tests();
        all.extend(at);
    }
    assert_eq!(generations(&root), 8);
    s.sleep(&Truncate).unwrap(); // more than four small generations: merged into one
    assert_eq!(generations(&root), 1);
    assert!(s.token_vectors("colbert", T, &all).unwrap().iter().all(|r| r.is_some()));
    s.close().unwrap();
    Store::set_setting(&root, "tokens.cache_mb", "1").unwrap();
    let s = Store::open(&root).unwrap();
    s.sleep(&Truncate).unwrap();
    let held: u64 = fs::read_dir(root.join("tokens")).unwrap().map(|e| e.unwrap().metadata().unwrap().len()).sum();
    assert!(held <= 1 << 20, "{held} bytes held over a 1 MB budget");
    let got = s.token_vectors("colbert", T, &all).unwrap();
    assert!(got[..8].iter().all(|r| r.is_some()), "the strongest (most important) memories keep theirs");
    assert!(got.iter().filter(|r| r.is_some()).count() < all.len());
    s.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_deleted_memory_s_vectors_are_gone_after_the_purge() {
    let root = scratch("delete");
    let s = Store::create(&root, &manifest()).unwrap();
    let at = written(&s, 4);
    keep(&s, "colbert", &at, 2);
    s.save_tokens_for_tests();
    keep(&s, "colbert", &at[..2], 2); // and one waiting in RAM
    s.delete(at[1].0).unwrap();
    s.sleep(&Truncate).unwrap();
    let got = s.token_vectors("colbert", T, &at).unwrap();
    assert!(got[1].is_none());
    assert!(got[0].is_some() && got[2].is_some() && got[3].is_some());
    assert!(varvo_core::files_holding(&root.join("tokens"), &at[1].0).unwrap().is_empty());
    s.close().unwrap();
    let _ = fs::remove_dir_all(&root);
}
