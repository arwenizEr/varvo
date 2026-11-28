"""What a context costs in the model's KV cache, from the model's own config (SPEC "Context and the
model's KV cache"): so a context budget can be set from the memory a session may spend.

    import json, silt_memory
    config = json.load(open("Qwen2.5-7B-Instruct/config.json"))
    silt_memory.kv.bytes_per_token(config)            # 57344
    silt_memory.kv.tokens_for(256 * 2**20, config)    # 4681 tokens fit in 256 MB of KV
"""


def bytes_per_token(config: dict, bytes_per_value: int = 2) -> int:
    """KV bytes one token takes, from a Hugging Face `config.json`. With multi-head latent
    attention (a `kv_lora_rank`, as DeepSeek's models have), one compressed vector and its rotary
    part per layer; otherwise keys and values for every KV head (grouped-query attention)."""
    c = config.get("text_config", config)  # a multimodal model keeps its language model's here
    layers = c["num_hidden_layers"]
    if c.get("kv_lora_rank"):
        return layers * (c["kv_lora_rank"] + c.get("qk_rope_head_dim", 0)) * bytes_per_value
    heads = c["num_attention_heads"]
    kv_heads = c.get("num_key_value_heads") or heads
    head_dim = c.get("head_dim") or c["hidden_size"] // heads
    return layers * 2 * kv_heads * head_dim * bytes_per_value


def tokens_for(kv_bytes: int, config: dict, bytes_per_value: int = 2) -> int:
    """How many tokens of context fit in `kv_bytes` of KV cache for this model."""
    return kv_bytes // bytes_per_token(config, bytes_per_value)
