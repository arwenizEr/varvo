"""KV bytes per token from model configs: grouped-query attention, multi-head latent attention, and
a multimodal config. Run with bench/.venv/bin/python bench/tests/test_kv.py"""
import json
import pathlib

from silt_memory import kv

# Qwen2.5-7B-Instruct's config as published: 28 layers, 28 heads, 4 KV heads, hidden 3584
qwen = {"num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4, "hidden_size": 3584}
assert kv.bytes_per_token(qwen) == 57344
assert kv.tokens_for(256 * 2**20, qwen) == 4681
# multi-head latent attention, as in DeepSeek-V2-Lite: 27 layers, a 512 latent and 64 rotary dims
mla = {"num_hidden_layers": 27, "num_attention_heads": 16, "hidden_size": 2048, "kv_lora_rank": 512, "qk_rope_head_dim": 64}
assert kv.bytes_per_token(mla) == 27 * 576 * 2
assert kv.bytes_per_token({"text_config": qwen}) == 57344, "a multimodal model's language part"
assert kv.bytes_per_token({**qwen, "head_dim": 64}) == 28 * 2 * 4 * 64 * 2, "an explicit head_dim wins"
# the local model the benchmarks ran, if it is downloaded
found = sorted(pathlib.Path.home().glob(".cache/huggingface/hub/models--mlx-community--Qwen2.5-7B-Instruct-4bit/snapshots/*/config.json"))
if found:
    assert kv.bytes_per_token(json.loads(found[0].read_text())) == 57344
print("ok")
