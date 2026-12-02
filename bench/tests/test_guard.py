"""The guard around local models: a second process is refused, as is a load with too little memory, and
the STOP file ends a run. Run with bench/.venv/bin/python bench/tests/test_guard.py"""
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import answer

answer.DATA = pathlib.Path(tempfile.mkdtemp())
answer.STOP = answer.DATA / "STOP"


def refused(why, **kw):
    try:
        answer.guard(**kw)
    except SystemExit as e:
        assert why in str(e), e
        return
    raise AssertionError(f"not refused: {why}")


answer.memory_free = lambda: 60
answer.guard(loading=True)
other = f"import sys, pathlib; sys.path.insert(0, {str(pathlib.Path(answer.__file__).parent)!r}); import answer; answer.DATA = pathlib.Path({str(answer.DATA)!r}); answer.guard()"
r = subprocess.run([sys.executable, "-c", other], capture_output=True, text=True)
assert r.returncode == 1 and "another benchmark" in r.stderr, r.stderr
answer.memory_free = lambda: 40
refused("memory is free", loading=True)
answer.guard()  # enough to go on, not to load
answer.memory_free = lambda: 5
refused("memory is free")
answer.memory_free = lambda: 60
answer.STOP.touch()
refused("stopped by")
# a cached answer needs no model, so neither the guard nor the STOP file stops it
import hashlib
name = answer.LLM.split(":", 1)[1]
f = answer.DATA / "llm_cache" / hashlib.sha256(name.encode()).hexdigest()[:12] / (hashlib.sha256(b"4\0hello").hexdigest() + ".txt")
f.parent.mkdir(parents=True)
f.write_text("cached")
assert answer.ask("hello", 4) == ("cached", 0, 0)
assert not answer._local
print("ok")
