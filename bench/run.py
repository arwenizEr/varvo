"""Varvo benchmarks. Usage:
    python3 bench/run.py fsync [seconds per mode]
    python3 bench/run.py writes [seconds per mode]
    python3 bench/run.py year [days]
    python3 bench/run.py ram [memories]   # heap held after opening a store, and its peak while opening
    python3 bench/run.py deletion [memories] [secrets]   # deleted secrets are in no file and no lookup
    python3 bench/run.py poison [facts]   # web, tool, agent and guest attacks change no trusted fact
    bench/.venv/bin/python bench/run.py recall [--cold | --cold-image]   # needs the venv and the binding, see bench/README.md
    bench/.venv/bin/python bench/run.py locomo
    bench/.venv/bin/python bench/run.py grow [batch]
    bench/.venv/bin/python bench/run.py strength [weights...]   # LoCoMo retrieval by recall.strength_weight, clock moving
    bench/.venv/bin/python bench/run.py all [--paid]   # every benchmark in order; --paid adds the long model runs (longmemeval, locomo_qa)

Results go to bench/results/<name>_<date>.json with the machine they ran on.
"""

import datetime
import json
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def machine():
    if platform.system() == "Darwin":
        disk = [l.split(":", 1)[1].strip() for l in sh("diskutil", "info", "disk0").splitlines() if "Media Name" in l]
        fs = [l.split(":", 1)[1].strip() for l in sh("diskutil", "info", "/").splitlines() if "File System Personality" in l]
        return {
            "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
            "ram_gb": int(sh("sysctl", "-n", "hw.memsize")) // 2**30,
            "disk": disk[0] if disk else "unknown",
            "filesystem": fs[0] if fs else "unknown",
            "os": "macOS " + platform.mac_ver()[0],
        }
    return {"chip": platform.processor(), "os": platform.platform()}


def example(name, *args):
    subprocess.run(["cargo", "build", "--release", "--example", name], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "bench") as d:
        out = sh(str(ROOT / "target/release/examples" / name), d, *args)
    return json.loads(out)


def fsync(seconds="3"):
    return example("fsync_bench", seconds)


def writes(seconds="3"):
    return example("write_bench", seconds)


def year(days="365"):
    return example("year_sim", days)


def guests(memories="20000"):
    return example("guests_bench", memories)


def ram(memories="500000"):
    return {"sessions": example("open_ram", memories), "no sessions": example("open_ram", memories, "nosession")}


def deletion(memories="20000", secrets="100"):
    return example("deletion_bench", memories, secrets)


def poison(facts="200"):
    return example("poison_bench", facts)


def benchmarks(name):
    if name in ("fsync", "writes", "year", "guests", "ram", "deletion", "poison"):
        return {"fsync": fsync, "writes": writes, "year": year, "guests": guests, "ram": ram, "deletion": deletion, "poison": poison}
    import answer
    import mab
    import fade_llm
    import mem0_base
    import quantum
    import route
    import latent
    import int4
    import int4_domains
    import int4_cold
    import keyer_data
    import tokens
    import mab_ar
    import mab_lang
    import gate
    import hooks
    import compact
    import images
    import noise
    import sessions
    import static_embed
    import kv_reuse
    import whole_cue
    import answers_like
    import prefix
    import demo
    import domains
    import encryption
    import lme_m
    import scale
    import strength
    import theory
    import keys_add
    import iterative
    import forgeteval
    import beam
    import graphrag
    import memtrap
    import mquake
    import retrieval  # numpy, torch: only in the venv

    return {"recall": retrieval.recall, "locomo": retrieval.locomo, "grow": retrieval.grow, "longmemeval": answer.longmemeval, "locomo_qa": answer.locomo_qa, "mab": mab.mab, "mab_chains": mab.mab_chains, "fade_llm": fade_llm.fade_llm, "mem0_mab": mem0_base.mem0_mab, "quantum": quantum.quantum, "route": route.route, "latent": latent.latent, "int4": int4.int4, "int4_domains": int4_domains.int4_domains, "int4_cold": int4_cold.int4_cold, "answers_like": answers_like.answers_like, "whole_cue": whole_cue.whole_cue, "static_embed": static_embed.static_embed, "kv_reuse": kv_reuse.kv_reuse, "kv_budget": kv_reuse.kv_budget, "mab_ar": mab_ar.mab_ar, "mab_eventqa": mab_ar.mab_eventqa, "mab_ttl": mab_ar.mab_ttl, "mab_recsys": mab_ar.mab_recsys, "mab_lang": mab_lang.mab_lang, "key_agreement": mab_lang.key_agreement, "alias_fuzzy": mab_lang.alias_fuzzy, "walk_cost": mab_lang.walk_cost, "merge_misses": mab_lang.merge_misses, "confirm_prompts": mab_lang.confirm_prompts, "gate": gate.gate, "gate_llm": gate.gate_llm, "rerank_answers": gate.rerank_answers, "hooks": hooks.hooks, "cut_details": hooks.cut_details, "cut_named": hooks.cut_named, "compact": compact.compact, "images": images.images, "lme_sessions": sessions.lme_sessions, "session_context": sessions.session_context, "lme_mmr": sessions.lme_mmr, "lme_windows": sessions.lme_windows, "keys_add": keys_add.keys_add, "iterative": iterative.iterative, "forgeteval": forgeteval.forgeteval, "beam": beam.beam, "graphrag": graphrag.graphrag, "memtrap": memtrap.memtrap, "mquake": mquake.mquake, "image_models": images.image_models, "rotation_noise": noise.rotation_noise, "tokens": tokens.tokens, "keyer_data": keyer_data.keyer_data, "prefix": prefix.prefix, "lme_m": lme_m.lme_m, "demo": demo.demo, "domains": domains.domains, "scale": scale.scale, "strength": strength.strength, "encryption": encryption.encryption, "theory": theory.theory}


# `all`, in this order: the free ones (local compute, downloaded data), then those that call Claude.
FREE = ["fsync", "writes", "year", "guests", "ram", "deletion", "poison", "recall", "locomo", "strength", "grow", "encryption", "scale", "lme_m", "domains", "demo"]
PAID = [("longmemeval", ["varvo,rag", "500", "20"]), ("locomo_qa", ["varvo,rag,full", "600", "20"])]


def run(name, args):
    result = {"benchmark": name, "date": datetime.date.today().isoformat(), "machine": machine(), "result": benchmarks(name)[name](*args)}
    out = ROOT / "bench/results" / f"{name}_{result['date']}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("wrote", out.relative_to(ROOT))
    return out


def main():
    name, args = sys.argv[1], sys.argv[2:]
    if name != "all":
        run(name, args)
        return
    plan = [(n, []) for n in FREE] + (PAID if "--paid" in args else [])
    done = []
    for n, a in plan:
        t0 = time.time()
        try:
            done.append((n, "ok", str(run(n, a).relative_to(ROOT)), time.time() - t0))
        except Exception as e:  # one failure doesn't stop the rest; the summary names it
            done.append((n, "FAILED", f"{type(e).__name__}: {e}", time.time() - t0))
    for n, status, what, s in done:
        print(f"{n:12} {status:7} {s / 60:6.1f} min  {what}")
    sys.exit(any(d[1] != "ok" for d in done))


if __name__ == "__main__":
    main()
