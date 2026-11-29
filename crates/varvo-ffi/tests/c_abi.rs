//! The C ABI from C: compiles `examples/basic.c` against the static library and runs it.

use std::path::PathBuf;
use std::process::Command;

/// Builds `examples/<name>.c` against the static library and runs it on a new folder: its stdout.
fn run_example(name: &str) -> String {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    // the static library cargo built for this run, in the profile folder above the test binary
    // `cargo test` doesn't build it, so build it here, in this test's profile
    let exe_path = std::env::current_exe().unwrap();
    let release = exe_path.components().any(|c| c.as_os_str() == "release");
    // once for all the tests: builds running at the same time would relink the library under
    // another test's compiler
    static BUILT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    let lib = BUILT.get_or_init(|| {
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let mut build = Command::new(cargo);
        build.args(["build", "-q", "-p", "varvo-ffi"]).current_dir(&crate_dir);
        if release {
            build.arg("--release");
        }
        assert!(build.status().unwrap().success(), "building libvarvo_ffi.a");
        exe_path.ancestors().map(|a| a.join("libvarvo_ffi.a")).find(|p| p.exists()).expect("libvarvo_ffi.a beside the test's profile folder")
    });
    let tmp = std::env::temp_dir().join(format!("varvo-ffi-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let exe = tmp.join(name);
    let mut cc = Command::new("cc");
    cc.arg(crate_dir.join(format!("examples/{name}.c"))).arg("-I").arg(crate_dir.join("include")).arg(&lib).arg("-o").arg(&exe);
    cc.args(if cfg!(target_os = "macos") { &["-framework", "CoreFoundation", "-framework", "Security"][..] } else { &["-lpthread", "-ldl", "-lm"][..] });
    let built = cc.output().unwrap();
    assert!(built.status.success(), "cc: {}", String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).arg(tmp.join("store")).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{text}{}", String::from_utf8_lossy(&out.stderr));
    std::fs::remove_dir_all(&tmp).unwrap();
    text
}

#[test]
fn a_c_program_writes_recalls_and_deletes() {
    let text = run_example("basic");
    assert!(text.contains("The user prefers tea (trust 3)") && text.contains("refused: yes"), "{text}");
}

#[test]
fn a_c_program_uses_an_encrypted_store() {
    let text = run_example("encrypted");
    assert!(text.contains("no key: KeyNeeded") && text.contains("wrong key: WrongKey"), "{text}");
    assert!(text.contains("read back: a sealed note") && text.contains("copied: a plain note"), "{text}");
}

#[test]
fn a_c_program_uses_state_rewrites_snapshots_and_the_rest() {
    let text = run_example("more");
    assert!(text.contains("stale: refused") && text.contains("state: booking, current version yes"), "{text}");
    assert!(text.contains("rewrite: 2 (judge asked 1)") && text.contains("now: Maya moved to Porto"), "{text}");
    assert!(text.contains("faded: Lives in Porto") && !text.contains("summarizer asked 0"), "{text}");
    assert!(text.contains("filtered: trusted only") && text.contains("context: json"), "{text}");
    assert!(text.contains("tool: miss none, hit sunny (found 1), invalidated 1") && text.contains("brief: 0 sources, none") && text.contains("cold: offloaded and fetched back") && text.contains("dialogue sleep: ok") && text.contains("keyed: replaced, walked") && text.contains("own cold: put, checked, fetched back, removed"), "{text}");
    assert!(text.contains("stats: json") && text.contains("meter: json") && text.contains("snapshot: Lives in Porto"), "{text}");
}

#[test]
fn varvo_migrate_copies_a_silt_store() {
    use std::ffi::CString;
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../varvo-core/tests/silt-stores");
    let tmp = std::env::temp_dir().join(format!("varvo-ffi-migrate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    for (kind, key) in [("plain", None), ("encrypted", Some([7u8; 32]))] {
        let src = tmp.join(kind);
        assert!(Command::new("cp").arg("-R").arg(fixtures.join(kind)).arg(&src).status().unwrap().success());
        let (s, d) = (CString::new(src.to_str().unwrap()).unwrap(), CString::new(tmp.join(format!("{kind}-copy")).to_str().unwrap()).unwrap());
        let k = key.as_ref().map_or(std::ptr::null(), |k| k.as_ptr());
        assert_eq!(unsafe { varvo_ffi::varvo_migrate(s.as_ptr(), d.as_ptr(), std::ptr::null(), k) }, 0, "{kind}");
        assert!(tmp.join(format!("{kind}-copy/MANIFEST")).exists());
    }
    std::fs::remove_dir_all(&tmp).unwrap();
}
