"""varvo.kv_torch without a model: RoPE re-rotation composes and matches the formula, and 8-bit
packing round-trips within half a step in MLX's byte layout. Skipped without torch."""
import sys

try:
    import torch
except ImportError:
    print("skip: kv_torch (no torch)")
    sys.exit(0)
import numpy as np
from varvo import kv_torch

g = torch.Generator().manual_seed(0)
k = torch.randn(1, 2, 5, 64, generator=g) * 30
base = 1e6
# rotating by a then by b is rotating by a + b, and by 0 changes nothing
ab = kv_torch._rerotate(kv_torch._rerotate(k, 7, base, 64), 11, base, 64)
assert (ab - kv_torch._rerotate(k, 18, base, 64)).abs().max() < 1e-3
assert kv_torch._rerotate(k, 0, base, 64) is k
# and it is RoPE's half-split rotation: the first pair turns by delta radians at frequency 1
one = kv_torch._rerotate(k, 3, base, 64)
c, s = np.cos(3.0), np.sin(3.0)
assert abs(one[0, 0, 0, 0].item() - (k[0, 0, 0, 0].item() * c - k[0, 0, 0, 32].item() * s)) < 1e-3

q, sc, b = kv_torch._quantize(k)
assert q.dtype == np.uint32 and q.shape == (1, 2, 5, 16) and sc.shape == b.shape == (1, 2, 5, 1)
assert q.view(np.uint8)[0, 0, 0, 0] == round(((k[0, 0, 0, 0] - k[0, 0, 0].min()) / sc[0, 0, 0, 0].astype(np.float32)).item())  # first value, low byte
back = kv_torch._dequantize(q, sc, b)
assert (back - k).abs().max() <= sc.max() * 0.51 + 0.1, (back - k).abs().max()
print("ok: kv_torch")
