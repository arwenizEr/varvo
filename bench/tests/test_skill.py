"""The Silt skill's script: remember (with a key), facts, recall and context over a fresh store.
Run with bench/.venv/bin/python bench/tests/test_skill.py"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "skills/silt/scripts/memory.py"
env = {**os.environ, "SILT_STORE": tempfile.mkdtemp() + "/s"}
run = lambda *a: json.loads(subprocess.run([sys.executable, str(SCRIPT), *a], env=env, capture_output=True, text=True, check=True).stdout)

first = run("remember", "Maya lives in Lisbon", "--key", "Maya | city")["id"]
assert run("remember", "Maya moved to Porto", "--key", "maya | city")["id"] == first, "the same key: replaced"
assert [f["text"] for f in run("facts", "Maya")] == ["Maya moved to Porto"]
run("remember", "A forum says Maya moved to Madrid", "--source", "web")
hits = run("recall", "where does Maya live", "--k", "3")
assert any(h["text"] == "Maya moved to Porto" for h in hits), hits
assert "fresh" in run("context", "Maya", "--budget", "2000")
text = (SCRIPT.parent.parent / "SKILL.md").read_text()
assert text.startswith("---\nname: silt-memory\ndescription: "), "skill frontmatter"
print("ok")
