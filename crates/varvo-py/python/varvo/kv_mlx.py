"""Load recalled memories' KV caches from the store instead of reading their text again (MLX).

Each memory's keys and values are computed once, right after the prompt's fixed start, and kept in
the store (`Store.kv_put`). A later prompt that holds the same start and recalled memories loads
them, turns each memory's keys to its place in the prompt, and joins them: the model then reads
only the question. On 100 EventQA questions (~424-token passages) with Qwen2.5-7B on an M1, 8 bits
answered 72% against 74% for the whole prompt, with the first token after 2.3 s instead of 33.8 s,
at 13 MB a passage; 16 bits answered 70% at twice the bytes, and 4 bits lost answers. So 8 bits
(default) or 16.

    from mlx_lm import load
    model, tok = load("mlx-community/Qwen2.5-7B-Instruct-4bit")
    kv = varvo.kv_mlx.Joiner(model, tok, store, "Qwen2.5-7B-Instruct-4bit")
    cache = kv.join(head, [(hit["id"], hit["version_id"], piece) for hit, piece in ...])
    # then run the rest of the prompt (the question) with `prompt_cache=cache`

The pieces are the exact prompt text of each memory (with its separator), in prompt order, so
the joined prompt reads `head + piece 1 + piece 2 + ...`. Each memory attends only to the start
and itself: models whose every layer is full attention (Qwen2.5, Llama) join; models with linear
attention layers keep a state that can't be joined.
"""
import hashlib
import io

import numpy as np


def _rerotate(keys, delta, base, dims):
    """Keys already rotated by RoPE for their positions, rotated on by `delta` positions."""
    import mlx.core as mx

    if delta == 0:
        return keys
    b, h, n, d = keys.shape
    return mx.fast.rope(keys.reshape(b, h, n, 1, d), dims, traditional=False, base=base, scale=1.0, offset=delta).reshape(b, h, n, d)


class Joiner:
    """Joins stored per-memory KV caches after a fixed prompt start, computing and storing misses.
    `name` names the model in the store's key; `bits` is 8 or 16."""

    def __init__(self, model, tokenizer, store, name: str, bits: int = 8):
        if bits not in (16, 8):
            raise ValueError("bits must be 16 or 8")
        self.model, self.tok, self.store, self.name, self.bits = model, tokenizer, store, name, bits
        args = model.args
        self.base = getattr(args, "rope_theta", 10000.0)
        self.dims = getattr(args, "head_dim", None) or args.hidden_size // args.num_attention_heads
        self._head = None  # (text, token ids, per-layer (keys, values))

    def _run(self, ids, cache):
        import mlx.core as mx

        self.model(mx.array(ids)[None], cache=cache)
        mx.eval([x.keys for x in cache] + [x.values for x in cache])

    def _start(self, head):
        from mlx_lm.models.cache import make_prompt_cache

        if self._head is None or self._head[0] != head:
            ids = self.tok.encode(head, add_special_tokens=False)
            # kept like a memory's KV, so a new process doesn't compute the start again either
            packed = self.store.kv_get_start(self._start_key(head))
            if packed is None:
                c = make_prompt_cache(self.model)
                self._run(ids, c)
                # 16 bits whatever `bits` is: one file, which every memory's KV follows
                packed = self._pack([(x.keys[..., : len(ids), :], x.values[..., : len(ids), :]) for x in c], 16)
                self.store.kv_put_start(self._start_key(head), packed)
            # the stored precision either way, so the first prompt answers as later ones do
            self._head = (head, ids, self._unpack(packed))
        return self._head

    def _cache(self, kv):
        from mlx_lm.models.cache import make_prompt_cache

        c = make_prompt_cache(self.model)
        for x, (k, v) in zip(c, kv):
            x.state = (k, v, k.shape[2])
        return c

    def _pack(self, layers, bits=None) -> bytes:
        import mlx.core as mx

        bits = bits or self.bits
        out = {"dtype": np.array(str(layers[0][0].dtype).rsplit(".", 1)[-1])}
        for i, (k, v) in enumerate(layers):
            for nm, a in (("k", k), ("v", v)):
                if bits == 16:
                    out[f"{i}{nm}"] = np.array(a.astype(mx.float16))
                else:
                    q, s, b = mx.quantize(a, group_size=64, bits=8)
                    out[f"{i}{nm}q"], out[f"{i}{nm}s"], out[f"{i}{nm}b"] = np.array(q), np.array(s.astype(mx.float16)), np.array(b.astype(mx.float16))
        buf = io.BytesIO()
        np.savez(buf, **out)
        return buf.getvalue()

    def _unpack(self, data: bytes, dtype=None):
        import mlx.core as mx

        z = np.load(io.BytesIO(data))
        dtype = getattr(mx, str(z["dtype"])) if "dtype" in z else dtype
        layers = []
        for i in range(len(self.model.layers)):
            if "0kq" not in z:
                layers.append(tuple(mx.array(z[f"{i}{nm}"]).astype(dtype) for nm in "kv"))
            else:
                layers.append(tuple(mx.dequantize(mx.array(z[f"{i}{nm}q"]), mx.array(z[f"{i}{nm}s"]), mx.array(z[f"{i}{nm}b"]), group_size=64, bits=8).astype(dtype) for nm in "kv"))
        return layers

    def key(self, head: str) -> str:
        """The store key: the model, the prompt start and the bits."""
        return f"{self.name}|{hashlib.sha256(head.encode()).hexdigest()[:16]}|{self.bits}"

    def _start_key(self, head: str) -> str:
        """The start's key: the model and the start; always 16 bits, so no bits in it."""
        return f"{self.name}|{hashlib.sha256(head.encode()).hexdigest()[:16]}|start"

    def piece_kv(self, head: str, memory_id: str, version_id: str, piece: str):
        """One memory's per-layer (keys, values) at the positions right after `head`, from the store
        or computed and kept."""
        _, h_ids, h_kv = self._start(head)
        dtype, key = h_kv[0][0].dtype, self.key(head)
        got = self.store.kv_get(memory_id, version_id, key)
        if got is not None:
            return self._unpack(got, dtype)
        c = self._cache(h_kv)
        self._run(self.tok.encode(piece, add_special_tokens=False), c)
        layers = [(x.keys[..., len(h_ids): x.offset, :], x.values[..., len(h_ids): x.offset, :]) for x in c]
        packed = self._pack(layers)
        self.store.kv_put(memory_id, version_id, key, packed)
        return self._unpack(packed, dtype)  # what later joins will load, so the first join answers as they do

    def join(self, head: str, pieces):
        """A prompt cache holding `head` then each `(memory id, version id, piece text)` in order;
        run the rest of the prompt on it."""
        import mlx.core as mx

        _, h_ids, h_kv = self._start(head)
        ks, vs = [[k] for k, _ in h_kv], [[v] for _, v in h_kv]
        pos = len(h_ids)
        for mid, vid, piece in pieces:
            layers = self.piece_kv(head, mid, vid, piece)
            for i, (k, v) in enumerate(layers):
                ks[i].append(_rerotate(k, pos - len(h_ids), self.base, self.dims))
                vs[i].append(v)
            pos += layers[0][0].shape[2]
        return self._cache([(mx.concatenate(k, axis=2), mx.concatenate(v, axis=2)) for k, v in zip(ks, vs)])
