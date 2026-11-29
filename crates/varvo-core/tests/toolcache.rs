//! The tool cache (SPEC "Tool cache"): opt-in tools, normalized keys, lifetimes, empty results,
//! validators and tags.

use varvo_core::format::*;
use varvo_core::manifest::ToolCache;
use varvo_core::{Error, Manifest, Store, ToolCall};
use std::fs;
use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("varvo-tools-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    p
}

const E: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

fn store(root: &std::path::Path) -> Store {
    let mut m = Manifest::new("t", 4, new_id(), 0);
    m.cache.tools.insert("search".into(), ToolCache { version: "1".into(), ttl_seconds: 3600, empty_ttl_seconds: 1 });
    m.cache.tools.insert("read_file".into(), ToolCache { version: "1".into(), ttl_seconds: 3600, empty_ttl_seconds: 60 });
    Store::create(root, &m).unwrap()
}

fn call<'a>(tool: &'a str, args: &'a str) -> ToolCall<'a> {
    ToolCall { tool, args, env: "" }
}

#[test]
fn only_listed_tools_and_the_same_call_find_a_result() {
    let root = scratch("keys");
    let s = store(&root);
    assert!(matches!(s.tool_put(&call("send_email", "{}"), Some("sent"), &E, &[], &[]), Err(Error::BadInput(_))), "a tool not opted in");
    assert!(matches!(s.tool_get(&call("send_email", "{}")), Err(Error::BadInput(_))));
    s.tool_put(&call("search", r#"{"q": "rust", "n": 5}"#), Some("10 results"), &E, &[], &[]).unwrap();
    let hit = s.tool_get(&call("search", r#"{"n":5,"q":"rust"}"#)).unwrap().expect("the same JSON, keys in another order");
    assert_eq!(hit.text.as_deref(), Some("10 results"));
    assert!(s.tool_get(&call("search", r#"{"q":"rust","n":6}"#)).unwrap().is_none(), "other arguments");
    assert!(s.tool_get(&ToolCall { env: "/other/repo", ..call("search", r#"{"q":"rust","n":5}"#) }).unwrap().is_none(), "another environment");
    s.tool_put(&call("search", "  plain   text args "), Some("r"), &E, &[], &[]).unwrap();
    assert!(s.tool_get(&call("search", "plain text args")).unwrap().is_some(), "non-JSON: whitespace collapsed");
    // a new result for the same call replaces the old one
    let first = hit.memory_id;
    s.tool_put(&call("search", r#"{"q":"rust","n":5}"#), Some("11 results"), &E, &[], &[]).unwrap();
    assert_eq!(s.tool_get(&call("search", r#"{"q":"rust","n":5}"#)).unwrap().unwrap().text.as_deref(), Some("11 results"));
    assert!(s.current(first).unwrap().is_none(), "the old result is deleted");
    // a new tool version misses
    s.close().unwrap();
    let mut m = Manifest::load(&root).unwrap();
    m.cache.tools.get_mut("search").unwrap().version = "2".into();
    m.save(&root).unwrap();
    let s = Store::open(&root).unwrap();
    assert!(s.tool_get(&call("search", r#"{"q":"rust","n":5}"#)).unwrap().is_none(), "version 2 doesn't reuse version 1");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn empty_results_expire_sooner_and_changed_files_or_tags_drop_a_result() {
    let root = scratch("validity");
    let s = store(&root);
    // nothing found: cached, as nothing, for the short lifetime
    s.tool_put(&call("search", r#"{"q":"zzz"}"#), None, &E, &[], &[]).unwrap();
    let empty = s.tool_get(&call("search", r#"{"q":"zzz"}"#)).unwrap().expect("an empty result is a hit");
    assert_eq!(empty.text, None);
    std::thread::sleep(std::time::Duration::from_millis(1100));
    assert!(s.tool_get(&call("search", r#"{"q":"zzz"}"#)).unwrap().is_none(), "past empty_ttl_seconds");

    // a file the result depends on
    let f = root.join("notes.txt");
    fs::write(&f, "v1").unwrap();
    let missing = root.join("not-yet.txt");
    s.tool_put(&call("read_file", r#"{"path":"notes.txt"}"#), Some("v1"), &E, &[f.as_path(), missing.as_path()], &[]).unwrap();
    assert!(s.tool_get(&call("read_file", r#"{"path":"notes.txt"}"#)).unwrap().is_some(), "unchanged files: a hit");
    fs::write(&f, "version two").unwrap();
    assert!(s.tool_get(&call("read_file", r#"{"path":"notes.txt"}"#)).unwrap().is_none(), "the file changed");
    s.tool_put(&call("read_file", r#"{"path":"notes.txt"}"#), Some("version two"), &E, &[f.as_path(), missing.as_path()], &[]).unwrap();
    fs::write(&missing, "now here").unwrap();
    assert!(s.tool_get(&call("read_file", r#"{"path":"notes.txt"}"#)).unwrap().is_none(), "a file that appeared");

    // tags, for what stat can't see
    s.tool_put(&call("search", r#"{"q":"orders"}"#), Some("3 orders"), &E, &[], &["orders"]).unwrap();
    s.tool_put(&call("search", r#"{"q":"users"}"#), Some("2 users"), &E, &[], &["users"]).unwrap();
    assert_eq!(s.tool_invalidate("Orders").unwrap(), 1);
    assert!(s.tool_get(&call("search", r#"{"q":"orders"}"#)).unwrap().is_none());
    assert!(s.tool_get(&call("search", r#"{"q":"users"}"#)).unwrap().is_some(), "another tag is untouched");

    // cached(): the tool runs once for two calls
    let runs = std::cell::Cell::new(0);
    for _ in 0..2 {
        let r = s.tool_cached(&call("search", r#"{"q":"once"}"#), &E, || {
            runs.set(runs.get() + 1);
            Ok((Some("ran".into()), vec![], vec![]))
        });
        assert_eq!(r.unwrap().as_deref(), Some("ran"));
    }
    assert_eq!(runs.get(), 1);
    let m = s.meter().counters;
    assert!(m["tool_cache_hits"] >= 4 && m["tool_cache_misses"] >= 4, "{m:?}");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn settings_change_only_on_a_closed_store_and_only_real_ones() {
    let root = scratch("set");
    let s = Store::create(&root, &Manifest::new("t", 4, new_id(), 0)).unwrap();
    assert!(matches!(Store::set_setting(&root, "cost.input_per_million_tokens", "3"), Err(Error::Locked)), "not while it is open");
    s.close().unwrap();
    Store::set_setting(&root, "cache.tools.search", r#"{"version":"1","ttl_seconds":60}"#).unwrap();
    Store::set_setting(&root, "cost.input_per_million_tokens", "3.5").unwrap();
    let m = Manifest::load(&root).unwrap();
    assert_eq!((m.cache.tools["search"].ttl_seconds, m.cache.tools["search"].empty_ttl_seconds, m.cost.input_per_million_tokens), (60, 300, Some(3.5)));
    for (k, v) in [("embedding.dims", "8"), ("store_id", "x"), ("recall.no_such", "1"), ("recall.meaning_weight", "\"lots\""), ("", "1")] {
        assert!(Store::set_setting(&root, k, v).is_err(), "{k} = {v} must be refused");
    }
    assert_eq!(Manifest::load(&root).unwrap(), m, "a refused change leaves MANIFEST as it was");
    let s = Store::open(&root).unwrap();
    assert!(s.tool_put(&call("search", "{}"), Some("ok"), &E, &[], &[]).is_ok(), "the tool is opted in now");
    drop(s);
    fs::remove_dir_all(&root).unwrap();
}
