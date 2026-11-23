"""Silt benchmarks. Usage:
    python3 bench/run.py fsync [seconds per mode]
    bench/.venv/bin/python bench/run.py recall [--cold]   # needs the venv and the binding, see bench/README.md
    bench/.venv/bin/python bench/run.py locomo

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


def fsync(seconds="3"):
    subprocess.run(["cargo", "build", "--release", "--example", "fsync_bench"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "bench") as d:
        out = sh(str(ROOT / "target/release/examples/fsync_bench"), d, seconds)
    return json.loads(out)


def benchmarks():
    if sys.argv[1] == "fsync":
        return {"fsync": fsync}
    import retrieval  # numpy, torch: only in the venv

    return {"recall": retrieval.recall, "locomo": retrieval.locomo}


def main():
    name, args = sys.argv[1], sys.argv[2:]
    result = {"benchmark": name, "date": datetime.date.today().isoformat(), "machine": machine(), "result": benchmarks()[name](*args)}
    out = ROOT / "bench/results" / f"{name}_{result['date']}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
