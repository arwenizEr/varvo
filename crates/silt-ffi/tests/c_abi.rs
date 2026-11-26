//! The C ABI from C: compiles `examples/basic.c` against the static library and runs it.

use std::path::PathBuf;
use std::process::Command;

#[test]
fn a_c_program_writes_recalls_and_deletes() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    // the static library cargo built for this run, in the profile folder above the test binary
    // `cargo test` doesn't build it, so build it here, in this test's profile
    let exe_path = std::env::current_exe().unwrap();
    let release = exe_path.components().any(|c| c.as_os_str() == "release");
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut build = Command::new(cargo);
    build.args(["build", "-q", "-p", "silt-ffi"]).current_dir(&crate_dir);
    if release {
        build.arg("--release");
    }
    assert!(build.status().unwrap().success(), "building libsilt_ffi.a");
    let lib = exe_path.ancestors().map(|a| a.join("libsilt_ffi.a")).find(|p| p.exists()).expect("libsilt_ffi.a beside the test's profile folder");
    let tmp = std::env::temp_dir().join(format!("silt-ffi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let exe = tmp.join("basic");
    let mut cc = Command::new("cc");
    cc.arg(crate_dir.join("examples/basic.c")).arg("-I").arg(crate_dir.join("include")).arg(&lib).arg("-o").arg(&exe);
    cc.args(if cfg!(target_os = "macos") { &["-framework", "CoreFoundation", "-framework", "Security"][..] } else { &["-lpthread", "-ldl", "-lm"][..] });
    let built = cc.output().unwrap();
    assert!(built.status.success(), "cc: {}", String::from_utf8_lossy(&built.stderr));
    let out = Command::new(&exe).arg(tmp.join("store")).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{text}{}", String::from_utf8_lossy(&out.stderr));
    assert!(text.contains("The user prefers tea (trust 3)") && text.contains("refused: yes"), "{text}");
    std::fs::remove_dir_all(&tmp).unwrap();
}
