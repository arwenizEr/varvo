"""The Varvo skill's script: remember (with a key), facts, recall and context over a fresh store.
Run with bench/.venv/bin/python bench/tests/test_skill.py"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "skills/varvo/scripts/memory.py"
env = {**os.environ, "VARVO_STORE": tempfile.mkdtemp() + "/s"}
run = lambda *a: json.loads(subprocess.run([sys.executable, str(SCRIPT), *a], env=env, capture_output=True, text=True, check=True).stdout)

first = run("remember", "Maya lives in Lisbon", "--key", "Maya | city")["id"]
assert run("remember", "Maya moved to Porto", "--key", "maya | city")["id"] == first, "the same key: replaced"
assert [f["text"] for f in run("facts", "Maya")] == ["Maya moved to Porto"]
run("remember", "A forum says Maya moved to Madrid", "--source", "web")
hits = run("recall", "where does Maya live", "--k", "3")
assert any(h["text"] == "Maya moved to Porto" for h in hits), hits
assert "fresh" in run("context", "Maya", "--budget", "2000")
# offload: a long output is kept, its tail printed; recall finds a line from its middle
log = "\n".join(f"line {i}: step {i} passed" for i in range(300)).replace("step 150 passed", "step 150 FAILED: disk quota exceeded")
out = json.loads(subprocess.run([sys.executable, str(SCRIPT), "offload", "--tail", "5"], input=log, env=env, capture_output=True, text=True, check=True).stdout)
assert out["lines"] == 300 and out["tail"].splitlines()[-1] == "line 299: step 299 passed" and out["ids"]
assert any("disk quota" in h["text"] for h in run("recall", "why did step 150 fail", "--k", "3"))
# --command starts every stored part
out = json.loads(subprocess.run([sys.executable, str(SCRIPT), "offload", "--tail", "5", "--command", "make deploy-7"], input=log, env=env, capture_output=True, text=True, check=True).stdout)
hits = run("recall", "make deploy-7 step 150", "--k", "20")
assert len(out["ids"]) > 1 and {h["id"] for h in hits if h["text"].startswith("$ make deploy-7\n")} == set(out["ids"]), hits
# precompact: the transcript's messages are kept, tool results left out
t = pathlib.Path(tempfile.mkdtemp()) / "t.jsonl"
t.write_text("\n".join(json.dumps(x) for x in [
    {"type": "user", "message": {"role": "user", "content": "Use the staging bucket varvo-stage-7 for uploads"}},
    {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Noted: uploads go to varvo-stage-7."}, {"type": "tool_use", "name": "Bash", "input": {}}]}},
    {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "secret tool output"}]}},
    {"type": "user", "isMeta": True, "message": {"role": "user", "content": "Reminder injected: the staging bucket is public"}},
]) + "\nnot json\n" + "\n".join(json.dumps(x) for x in [{"message": "oops"}, {"message": {"role": "user", "content": 5}}, ["a list"]]) + "\n")
hook = json.dumps({"session_id": "s1", "transcript_path": str(t), "hook_event_name": "PreCompact"})
out = json.loads(subprocess.run([sys.executable, str(SCRIPT), "precompact"], input=hook, env=env, capture_output=True, text=True, check=True).stdout)
assert out["kept"] == 3, out
hits = run("recall", "which bucket do uploads go to", "--k", "5")
trust = {h["text"].split(":")[0]: h["trust"] for h in hits}
assert trust.get("user") == 3 and trust.get("assistant") == 1 and trust.get("harness") == 1, trust
assert any("varvo-stage-7" in h["text"] for h in hits) and not any("secret tool output" in h["text"] for h in hits)
# precompact again, and a Stop hook after more messages: each message is stored once
assert json.loads(subprocess.run([sys.executable, str(SCRIPT), "precompact"], input=hook, env=env, capture_output=True, text=True, check=True).stdout)["kept"] == 0
with t.open("a") as f:
    f.write(json.dumps({"type": "user", "message": {"role": "user", "content": "Deploys need the approval of the on-call lead"}}) + "\n")
stop = hook.replace("PreCompact", "Stop")
assert json.loads(subprocess.run([sys.executable, str(SCRIPT), "stop"], input=stop, env=env, capture_output=True, text=True, check=True).stdout)["kept"] == 1
assert json.loads(subprocess.run([sys.executable, str(SCRIPT), "stop"], input=stop, env=env, capture_output=True, text=True, check=True).stdout)["kept"] == 0
# the count is kept beside the store, never as a memory that context would show
assert not any(h["text"].strip().isdigit() for h in run("recall", "3", "--k", "20"))
# no session id: one count per transcript file, so another transcript is kept from its start
t2 = pathlib.Path(tempfile.mkdtemp()) / "t2.jsonl"
t2.write_text(json.dumps({"message": {"role": "user", "content": "The release train leaves on Wednesdays"}}) + "\n")
nosid = json.dumps({"transcript_path": str(t2), "hook_event_name": "Stop"})
assert json.loads(subprocess.run([sys.executable, str(SCRIPT), "stop"], input=nosid, env=env, capture_output=True, text=True, check=True).stdout)["kept"] == 1
# sessionstart prints text a harness puts before the first turn
start = subprocess.run([sys.executable, str(SCRIPT), "sessionstart"], input=json.dumps({"session_id": "s2", "cwd": "/work/varvo-stage", "hook_event_name": "SessionStart"}), env=env, capture_output=True, text=True, check=True).stdout
assert start.startswith("Long-term memory (varvo).") and "varvo-stage-7" in start, start
# --file anchors a memory: recall marks it stale once the file changes
cfg = pathlib.Path(tempfile.mkdtemp()) / "deploy.toml"
cfg.write_text("region = 'eu-west-2'")
run("remember", "Deploys go to eu-west-2, set in deploy.toml", "--file", str(cfg))
hit = lambda: next(h for h in run("recall", "which region do deploys go to", "--k", "3") if "eu-west-2" in h["text"])
assert "stale" not in hit()
cfg.write_text("region = 'us-east-1'")
assert "stale" in hit()
ctx = run("context", "which region do deploys go to")
assert any(f.get("stale") for f in ctx["fresh"] if "eu-west-2" in f["text"]), ctx
text = (SCRIPT.parent.parent / "SKILL.md").read_text()
assert text.startswith("---\nname: varvo\ndescription: "), "skill frontmatter"
# a store from an older script kept the count as named state: it moves to the file, the state goes
import varvo
from varvo.mcp_server import MODEL
_m = varvo.Memory.open(env["VARVO_STORE"], model=MODEL)
_m.state_put("transcript:old1", "2")
_m.close()
t3 = pathlib.Path(tempfile.mkdtemp()) / "t3.jsonl"
t3.write_text("\n".join(json.dumps({"message": {"role": "user", "content": c}}) for c in ["already kept one", "already kept two", "The staging cluster is in Frankfurt"]) + "\n")
old = json.dumps({"session_id": "old1", "transcript_path": str(t3), "hook_event_name": "Stop"})
assert json.loads(subprocess.run([sys.executable, str(SCRIPT), "stop"], input=old, env=env, capture_output=True, text=True, check=True).stdout)["kept"] == 1
assert json.loads(subprocess.run([sys.executable, str(SCRIPT), "stop"], input=old, env=env, capture_output=True, text=True, check=True).stdout)["kept"] == 0, "the count survives the state's removal"
_m = varvo.Memory.open(env["VARVO_STORE"], model=MODEL)
assert _m.state_get("transcript:old1") is None
_m.close()
print("ok")
