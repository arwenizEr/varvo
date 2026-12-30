"""Load recalled memories' KV caches from the store instead of reading their text again (PyTorch).

The same as `varvo.kv_mlx`, for a Hugging Face `transformers` model on any device PyTorch runs on
(CPU, CUDA, Apple's MPS), so Linux and Windows machines join kept KV too. The files have the same
layout (safetensors; 8 bits in groups of 64 with MLX's names), but each joiner reads only what
its own model wrote: `name` is part of the key.

    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    kv = varvo.kv_torch.Joiner(model, tok, store, "Qwen2.5-0.5B-Instruct")
    cache = kv.join(head, [(hit["id"], hit["version_id"], piece) for hit, piece in ...])
    # then run the question on it: model(question_ids, past_key_values=cache)

Each memory attends only to the start and itself: models whose every layer is full attention
with rotary positions (Qwen2.5, Llama) join; models with linear attention layers can't.
"""
import hashlib

import numpy as np

from .kv_mlx import _read_safetensors, _safetensors


def _rerotate(keys, delta, base, dims):
    """Keys already rotated by RoPE for their positions, rotated on by `delta` positions (the
    half-split layout Hugging Face models use)."""
    import torch

    if delta == 0:
        return keys
    inv = 1.0 / (base ** (torch.arange(0, dims, 2, dtype=torch.float64, device=keys.device) / dims))
    ang = torch.cat([inv, inv]) * delta
    cos, sin = ang.cos().to(torch.float32), ang.sin().to(torch.float32)
    k = keys.to(torch.float32)
    half = torch.cat([-k[..., dims // 2 :], k[..., : dims // 2]], dim=-1)
    return (k * cos + half * sin).to(keys.dtype)


def _quantize(a, group=64):
    """8 bits in groups of `group` along the last axis, as MLX does: (packed uint32, scales, biases)."""
    import torch

    x = a.to(torch.float32).reshape(*a.shape[:-1], a.shape[-1] // group, group)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    scale = ((hi - lo) / 255).clamp_min(1e-8)
    q = ((x - lo) / scale).round().clamp(0, 255).to(torch.uint8).reshape(a.shape)
    q = q.cpu().numpy().view(np.uint32)  # four values to a word, the first in the low byte
    return q, scale.squeeze(-1).to(torch.float16).cpu().numpy(), lo.squeeze(-1).to(torch.float16).cpu().numpy()


def _dequantize(q, scales, biases, group=64):
    import torch

    v = torch.from_numpy(np.ascontiguousarray(q).view(np.uint8)).to(torch.float32)
    v = v.reshape(*v.shape[:-1], v.shape[-1] // group, group)
    s, b = (torch.from_numpy(np.ascontiguousarray(x)).to(torch.float32)[..., None] for x in (scales, biases))
    return (v * s + b).reshape(*v.shape[:-2], -1)


class Joiner:
    """Joins stored per-memory KV caches after a fixed prompt start, computing and storing misses.
    `name` names the model in the store's key; `bits` is 8 or 16; `compress="szp"` as in
    `varvo.kv_mlx.Joiner`."""

    def __init__(self, model, tokenizer, store, name: str, bits: int = 8, compress=None):
        if bits not in (16, 8):
            raise ValueError("bits must be 16 or 8")
        if compress not in (None, "szp"):
            raise ValueError('compress must be None or "szp"')
        if compress:
            import szp  # noqa: F401  (fail here, not at the first put)
        self.model, self.tok, self.store, self.name, self.bits, self.compress = model, tokenizer, store, name, bits, compress
        c = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        rope = getattr(c, "rope_parameters", None) or {}
        self.base = rope.get("rope_theta") or getattr(c, "rope_theta", 10000.0)
        self.dims = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.layers = c.num_hidden_layers
        self._head = None  # (text, token ids, per-layer (keys, values))

    def _cache(self, kv):
        from transformers import DynamicCache

        c = DynamicCache(config=self.model.config)
        for i, (k, v) in enumerate(kv):
            c.update(k, v, i)
        return c

    def _run(self, ids, kv):
        """Per-layer (keys, values) after reading `ids` on top of `kv` (None: from nothing)."""
        import torch

        c = self._cache(kv or [])
        with torch.no_grad():
            self.model(torch.tensor([ids], device=self.model.device), past_key_values=c, use_cache=True)
        return [(c.layers[i].keys, c.layers[i].values) for i in range(self.layers)]

    def _start(self, head):
        if self._head is None or self._head[0] != head:
            ids = self.tok.encode(head, add_special_tokens=False)
            # kept like a memory's KV, so a new process doesn't compute the start again either
            packed = self.store.kv_get_start(self._start_key(head))
            if packed is None:
                # 16 bits whatever `bits` is: one file, which every memory's KV follows
                packed = self._pack(self._run(ids, None), 16)
                self.store.kv_put_start(self._start_key(head), packed)
            # the stored precision either way, so the first prompt answers as later ones do
            self._head = (head, ids, self._unpack(packed))
        return self._head

    def _pack(self, layers, bits=None) -> bytes:
        import torch

        bits = bits or self.bits
        out = {}
        for i, (k, v) in enumerate(layers):
            for nm, a in (("k", k), ("v", v)):
                if bits == 16:
                    out[f"{i}.{nm}"] = a.to(torch.float16).cpu().numpy()
                else:
                    out[f"{i}.{nm}.weight"], out[f"{i}.{nm}.scales"], out[f"{i}.{nm}.biases"] = _quantize(a)
        data = _safetensors(out, {"dtype": str(layers[0][0].dtype).rsplit(".", 1)[-1]})
        if self.compress == "szp":
            import szp

            data = szp.compress(data, level=1)
        return data

    def _unpack(self, data: bytes, dtype=None):
        import torch

        if data[:3] in (b"SZC", b"SZP"):
            import szp

            data = bytes(szp.decompress(data))
        z, meta = _read_safetensors(data)
        dtype = getattr(torch, meta["dtype"]) if "dtype" in meta else dtype
        dev, layers = self.model.device, []
        for i in range(self.layers):
            if "0.k.weight" not in z:
                layers.append(tuple(torch.from_numpy(np.ascontiguousarray(z[f"{i}.{nm}"])).to(dev, dtype) for nm in "kv"))
            else:
                layers.append(tuple(_dequantize(*(z[f"{i}.{nm}.{p}"] for p in ("weight", "scales", "biases"))).to(dev, dtype) for nm in "kv"))
        return layers

    def key(self, head: str) -> str:
        """The store key: the model, the prompt start and the bits."""
        return f"{self.name}|{hashlib.sha256(head.encode()).hexdigest()[:16]}|{self.bits}|st"

    def _start_key(self, head: str) -> str:
        """The start's key: the model and the start; always 16 bits, so no bits in it."""
        return f"{self.name}|{hashlib.sha256(head.encode()).hexdigest()[:16]}|start|st"

    def piece_kv(self, head: str, memory_id: str, version_id: str, piece: str):
        """One memory's per-layer (keys, values) at the positions right after `head`, from the store
        or computed and kept."""
        _, h_ids, h_kv = self._start(head)
        dtype, key = h_kv[0][0].dtype, self.key(head)
        got = self.store.kv_get(memory_id, version_id, key)
        if got is not None:
            return self._unpack(got, dtype)
        n = len(h_ids)
        layers = [(k[..., n:, :], v[..., n:, :]) for k, v in self._run(self.tok.encode(piece, add_special_tokens=False), h_kv)]
        packed = self._pack(layers)
        self.store.kv_put(memory_id, version_id, key, packed)
        return self._unpack(packed, dtype)  # what later joins will load, so the first join answers as they do

    def join(self, head: str, pieces):
        """A `DynamicCache` holding `head` then each `(memory id, version id, piece text)` in order;
        run the rest of the prompt on it."""
        import torch

        _, h_ids, h_kv = self._start(head)
        ks, vs = [[k] for k, _ in h_kv], [[v] for _, v in h_kv]
        pos = len(h_ids)
        for mid, vid, piece in pieces:
            layers = self.piece_kv(head, mid, vid, piece)
            for i, (k, v) in enumerate(layers):
                ks[i].append(_rerotate(k, pos - len(h_ids), self.base, self.dims))
                vs[i].append(v)
            pos += layers[0][0].shape[2]
        return self._cache([(torch.cat(k, dim=2), torch.cat(v, dim=2)) for k, v in zip(ks, vs)])
