"""Silt benchmarks. Usage:
    python3 bench/run.py fsync [seconds per mode]
    python3 bench/run.py writes [seconds per mode]
    python3 bench/run.py year [days]
    bench/.venv/bin/python bench/run.py recall [--cold]   # needs the venv and the binding, see bench/README.md
    bench/.venv/bin/python bench/run.py locomo
    bench/.venv/bin/python bench/run.py grow [batch]

Results go to bench/results/<name>_<date>.json with the machine they ran on.
"""

import datetime
import json
import pathlib
import platform
import subprocess
import sys
import tempfile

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


def example(name, seconds):
    subprocess.run(["cargo", "build", "--release", "--example", name], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "bench") as d:
        out = sh(str(ROOT / "target/release/examples" / name), d, seconds)
    return json.loads(out)


def fsync(seconds="3"):
    return example("fsync_bench", seconds)


def writes(seconds="3"):
    return example("write_bench", seconds)


def year(days="365"):
    return example("year_sim", days)


def guests(memories="20000"):
    return example("guests_bench", memories)


def benchmarks():
    if sys.argv[1] in ("fsync", "writes", "year", "guests"):
        return {"fsync": fsync, "writes": writes, "year": year, "guests": guests}
    import answer
    import demo
    import domains
    import lme_m
    import scale
    import retrieval  # numpy, torch: only in the venv

    return {"recall": retrieval.recall, "locomo": retrieval.locomo, "grow": retrieval.grow, "longmemeval": answer.longmemeval, "locomo_qa": answer.locomo_qa, "lme_m": lme_m.lme_m, "demo": demo.demo, "domains": domains.domains, "scale": scale.scale}


def main():
    name, args = sys.argv[1], sys.argv[2:]
    result = {"benchmark": name, "date": datetime.date.today().isoformat(), "machine": machine(), "result": benchmarks()[name](*args)}
    out = ROOT / "bench/results" / f"{name}_{result['date']}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
