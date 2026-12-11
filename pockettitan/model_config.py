"""Model config helpers without torch (the MLX install has none)."""


def flatten_config(cfg):
    """Qwen4: text_config values at the top level, plus rope_theta / partial_rotary_factor. Others: unchanged."""
    if cfg.get("model_type") != "qwen4_moe" or "text_config" not in cfg:
        return cfg
    t = dict(cfg["text_config"])
    rope = t.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"rope_type {rope['rope_type']!r} is not supported")
    eos = t.get("eos_token_id")
    t["ngram_eos"] = eos[0] if isinstance(eos, list) else eos  # n-gram hashing uses the text_config's
    t.update({k: v for k, v in cfg.items() if k in ("model_type", "quantization", "eos_token_id")})
    t.update(rope_theta=rope.get("rope_theta"), partial_rotary_factor=rope.get("partial_rotary_factor", 1.0))
    return t


def expert_group_size(cfg):
    """Group size of the routed experts of an MLX checkpoint (all must agree; MLX may override it per tensor)."""
    q = cfg.get("quantization") or {}  # not quantized: check_model reports it; sizes use MLX's default of 64
    d = q.get("group_size", 64)
    gs = {v.get("group_size", d) for k, v in q.items() if isinstance(v, dict) and ".switch_mlp." in k}
    gs = gs or {d}
    if len(gs) != 1:
        raise ValueError(f"experts with different group sizes: {sorted(gs)}")
    return gs.pop()
