//! Anchors (SPEC "Anchors"): a memory naming files is marked stale on recall once one changes or goes.

use std::fs;
use std::path::Path;
use varvo_core::format::*;
use varvo_core::{file_anchors, Manifest, NewMemory, RecallOpts, Store, Truncate};

#[test]
fn a_hit_is_stale_once_an_anchor_changes_or_goes() {
    let root = std::env::temp_dir().join(format!("varvo-anchors-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let (cfg, gone) = (root.join("config.toml"), root.join("old.rs"));
    fs::write(&cfg, "retries = 3").unwrap();
    fs::write(&gone, "fn main() {}").unwrap();
    let s = Store::create(&root.join("s"), &Manifest::new("test-embed", 4, new_id(), 0)).unwrap();
    let write = |text: &str, files: &[&Path], e: [f32; 4]| {
        let prov = serde_json::json!({"origin": "test", "anchors": file_anchors(files)}).to_string();
        let (id, p) = s.write(&NewMemory { text: text.into(), embedding: e.to_vec(), trust: 3, provenance: prov, ..Default::default() }).unwrap();
        p.wait().unwrap();
        id
    };
    let a = write("retries are set to 3 in config.toml", &[&cfg], [1.0, 0.0, 0.0, 0.0]);
    let b = write("old.rs holds the entry point", &[&gone], [0.0, 1.0, 0.0, 0.0]);
    let plain = write("the team meets on Mondays", &[], [0.0, 0.0, 1.0, 0.0]);
    let stale = |s: &Store| -> Vec<bool> {
        let hits = s.recall("", &[1.0, 1.0, 1.0, 0.0], RecallOpts { k: 3, probe: Some(100), meaning_weight: Some(1.0) }).unwrap();
        [a, b, plain].iter().map(|id| hits.iter().find(|h| h.memory_id == *id).unwrap().stale).collect()
    };
    assert_eq!(stale(&s), [false, false, false]);
    std::thread::sleep(std::time::Duration::from_millis(20));
    fs::write(&cfg, "retries = 5").unwrap();
    fs::remove_file(&gone).unwrap();
    assert_eq!(stale(&s), [true, true, false]);
    // a fade carries the provenance, and so the anchors, over
    s.advance_agent_clock(1000 * 3_600_000_000);
    s.sleep(&Truncate).unwrap();
    assert!(s.current(a).unwrap().unwrap().2.level > 0, "faded");
    assert_eq!(stale(&s), [true, true, false]);
    s.close().unwrap();
    fs::remove_dir_all(&root).unwrap();
}
