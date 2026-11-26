"""The examples in README.md and docs/guide run, and print what their comments say.

Python blocks that import silt_memory run in a fresh interpreter; on each `print(...)  # text`
line, the printed line must equal `text`. Rust blocks holding `fn main` are built as a small
crate against crates/silt-core (sharing the repo's target folder) and run. Fragments that are
not whole programs (most of api.md) are not run.

    bench/.venv/bin/python bench/tests/test_docs.py
"""

import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs/guide").glob("*.md"))]


def blocks(lang):
    for doc in DOCS:
        for m in re.finditer(rf"```{lang}\n(.*?)```", doc.read_text(), re.S):
            yield doc.relative_to(ROOT), m.group(1)


def expected(code):
    """The text after `#` on each print line, in order."""
    return [m.group(1).strip() for m in re.finditer(r"^\s*print\(.*\)\s*#\s*(.+)$", code, re.M)]


def run_python(where, code):
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, f"{where}: failed\n{out.stderr}"
    got = out.stdout.splitlines()
    want = expected(code)
    assert got[: len(want)] == want, f"{where}: printed {got}, the comments say {want}"


def run_rust(where, code):
    with tempfile.TemporaryDirectory() as d:
        crate = pathlib.Path(d)
        (crate / "src").mkdir()
        (crate / "src/main.rs").write_text(code)
        (crate / "Cargo.toml").write_text(
            '[package]\nname = "doc-example"\nversion = "0.0.0"\nedition = "2021"\n\n'
            f'[dependencies]\nsilt-core = {{ path = "{ROOT / "crates/silt-core"}" }}\n\n[workspace]\n'
        )
        out = subprocess.run(["cargo", "run", "-q", "--release"], cwd=crate, capture_output=True, text=True, timeout=1800,
                             env={**__import__("os").environ, "CARGO_TARGET_DIR": str(ROOT / "target/doc-examples")})
        assert out.returncode == 0, f"{where}: failed\n{out.stderr[-3000:]}"


def main():
    n = 0
    for where, code in blocks("python"):
        if "import silt_memory" in code:
            run_python(where, code)
            n += 1
    for where, code in blocks("rust"):
        if "fn main" in code:
            run_rust(where, code)
            n += 1
    assert n >= 4, f"only {n} runnable examples found: the docs lost theirs, or this test lost track of them"
    print(f"ok: {n} examples")


if __name__ == "__main__":
    main()
