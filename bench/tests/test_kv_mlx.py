"""varvo.kv_mlx with a tiny random Qwen2 (no download): one memory's KV loaded from the store after
the prompt's start gives the same logits as reading start and memory together; a second join reads
the store instead of the model, the start included; another version is computed again. Skipped without MLX.
    bench/.venv/bin/python bench/tests/test_kv_mlx.py"""
import os
import tempfile

try:
    import mlx.core as mx
    from mlx_lm.models import qwen2
    from mlx_lm.models.cache import make_prompt_cache
except ImportError:
    print("skipped: no MLX")
    raise SystemExit(0)

import varvo
from varvo.kv_mlx import Joiner


class Tok:
    """Bytes as tokens."""

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


mx.random.seed(0)
model = qwen2.Model(qwen2.ModelArgs(model_type="qwen2", hidden_size=256, num_hidden_layers=2, intermediate_size=512, num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=256, num_key_value_heads=2))
mx.eval(model.parameters())
tok = Tok()


def logits(ids, cache):
    return model(mx.array(ids)[None], cache=cache)[0, -1]


store = varvo.Store.create(os.path.join(tempfile.mkdtemp(), "s"), "m", 4)
a = store.write("first memory", [1, 0, 0, 0], 3, 0, '{"origin":"t"}', [], 0, 0, "normal", None, [], [], None, False, None)
b = store.write("second memory", [0, 1, 0, 0], 3, 0, '{"origin":"t"}', [], 0, 0, "normal", None, [], [], None, False, None)
store.flush()
va = store.search("first", [1, 0, 0, 0], 1)[0]["version_id"]
vb = store.search("second", [0, 1, 0, 0], 1)[0]["version_id"]
head, pa, pb, tail = "System: notes follow.\n", "first memory\n", "second memory\n", "Q?"

try:
    import szp  # noqa: F401
    packings = ((16, 1e-2, None), (8, 5e-2, None), (8, 5e-2, "szp"))
except ImportError:
    packings = ((16, 1e-2, None), (8, 5e-2, None))
for bits, tol, comp in packings:
    j = Joiner(model, tok, store, "tiny" + (comp or ""), bits, compress=comp)
    # one memory after the start: loading it is reading it
    full = make_prompt_cache(model)
    want = logits(tok.encode(head + pa + tail), full)
    got = logits(tok.encode(tail), j.join(head, [(a, va, pa)]))
    assert mx.allclose(got, want, atol=tol).item(), (bits, mx.abs(got - want).max().item())
    assert store.kv_get(a, va, j.key(head)) is not None, "kept in the store"
    # two memories: the second is moved to its place; a join from the store alone gives the same
    first = logits(tok.encode(tail), j.join(head, [(a, va, pa), (b, vb, pb)]))
    calls, orig = [], qwen2.Model.__call__
    real = model.__call__
    model.__class__.__call__ = lambda self, *x, **k: (calls.append(1), real(*x, **k))[1]
    again = logits(tok.encode(tail), Joiner(model, tok, store, "tiny" + (comp or ""), bits, compress=comp).join(head, [(a, va, pa), (b, vb, pb)]))
    qwen2.Model.__call__ = orig
    assert len(calls) == 1, f"only the tail is read, not the start or the memories: {len(calls)} calls"
    assert mx.array_equal(first, again).item(), (bits, mx.abs(first - again).max().item())
    assert store.kv_get(a, va, j.key("another start")) is None
    assert (store.kv_get(a, va, j.key(head))[:3] in (b"SZC", b"SZP")) == (comp == "szp"), "kept compressed only when asked"
print("ok")
