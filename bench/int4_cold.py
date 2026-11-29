"""Cold recall with 8- and 4-bit vectors files (SPEC "Vectors"): the 221k-sentence store of
`bench/run.py encryption`, its page cache emptied (`sudo purge`) before every query, so each recall
reads its clusters from the disk. Half the vector bytes should help most here. Run it in a terminal:
it asks for the password once.

    python3 bench/run.py int4_cold
"""
import subprocess
import time

import silt_memory
from int4 import PATH, rebuild, vectors_bytes
from retrieval import keep_sudo, ms
from encryption import setup


def int4_cold(queries="60", probe="12"):
    keep_sudo()
    _, _, _, texts, qemb, _ = setup()
    out = {"queries": int(queries), "probe": int(probe), "runs": {}}
    for bits in (8, 4):
        rebuild(bits)
        s = silt_memory.Store.open(str(PATH))
        times = []
        for qi in range(int(queries)):
            subprocess.run(["sudo", "-n", "purge"], check=True)
            t = time.perf_counter()
            s.recall("", qemb[qi].tolist(), k=10, probe=int(probe), meaning_weight=1.0)
            times.append(time.perf_counter() - t)
        s.close()
        out["runs"][f"{bits} bits"] = {"vectors_mb": round(vectors_bytes(PATH) / 1e6, 1), **ms(times)}
        print(bits, out["runs"][f"{bits} bits"], flush=True)
    rebuild(8)
    return out
