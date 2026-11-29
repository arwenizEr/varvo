//! Embedding rotation (SPEC "Embedding rotation"): new stores keep embeddings rotated, recall
//! compares cues in the same space, and the order of results is that of the unrotated store.

use varvo_core::format::*;
use varvo_core::{Manifest, NewMemory, RecallOpts, Store};
use std::fs;

const D: usize = 16;

fn v(i: usize) -> Vec<f32> {
    (0..D).map(|j| ((i * 37 + j * 11) as f32 * 0.013).sin() + if j == i % D { 2.0 } else { 0.0 }).collect()
}

fn store(name: &str, rotation: Option<u64>) -> (Store, std::path::PathBuf) {
    let root = std::env::temp_dir().join(format!("varvo-rotation-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mut m = Manifest::new("test-embed", D as u16, new_id(), 0);
    m.embedding.rotation = rotation;
    (Store::create(&root, &m).unwrap(), root)
}

#[test]
fn rotated_and_plain_stores_rank_alike_and_store_different_bytes() {
    let (rot, r1) = store("on", Some(42));
    let (plain, r2) = store("off", None);
    let mems: Vec<NewMemory> = (0..60).map(|i| NewMemory { text: format!("memory {i}"), embedding: v(i), trust: 3, provenance: r#"{"o":1}"#.into(), ..Default::default() }).collect();
    let a = rot.write_many(&mems).unwrap();
    let b = plain.write_many(&mems).unwrap();

    // stored: the rotated vector (int8 of it), not the one given
    let want = Rotation::new(42, D).apply(&v(3));
    let got = rot.current(a[3]).unwrap().unwrap().2.embedding.to_f32();
    let cos = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>() / (x.iter().map(|p| p * p).sum::<f32>().sqrt() * y.iter().map(|q| q * q).sum::<f32>().sqrt());
    assert!(cos(&got, &want) > 0.999, "stored in the rotated space: {}", cos(&got, &want));
    assert!(cos(&plain.current(b[3]).unwrap().unwrap().2.embedding.to_f32(), &v(3)) > 0.999, "a store without a seed keeps them as given");

    // the cue is rotated too: the nearest memory is found either way
    for i in [0, 7, 33, 59] {
        let o = RecallOpts { k: 3, probe: None, meaning_weight: Some(1.0) };
        let top = |s: &Store, ids: &[Id]| ids.iter().position(|id| *id == s.recall("", &v(i), o).unwrap()[0].memory_id);
        assert_eq!((top(&rot, &a), top(&plain, &b)), (Some(i), Some(i)), "cue {i}");
    }
    for d in [r1, r2] {
        fs::remove_dir_all(d).unwrap();
    }
}
