"""Equivalence of pockettitan/torch_next.py (Qwen3-Next) with the Hugging Face transformers reference, on CPU.

A tiny random Qwen3-Next (4 layers, full attention every 2nd layer, 8 experts top-2, shared expert, Gated
DeltaNet with Hk != Hv) is quantized in the MLX format (affine, group 64, 4-bit weights, 8-bit router and
shared-expert gate, bf16 scales/biases, MLX layouts: norms stored as 1 + w, conv1d [C, K, 1], stacked
switch_mlp experts) and written as MLX-style safetensors. The HF model gets exactly the dequantized weights
and runs in fp32 with its pure-torch paths (no fla / causal-conv1d installed or used; HF prefill uses its
chunked gated-delta rule, ours the plain recurrence, so they agree to fp32 rounding, not bit for bit).

Checks:
1. static forward, fp32 activations vs HF fp32: relative logit error < 1e-4 and same top-1 everywhere;
2. token-by-token step() with explicit per-layer state vs the static forward;
3. chunked prefill (prefix with state, then the rest) vs static;
4. HF's own cached decode vs our step (fp32), to check the state semantics against HF's cache.
All checks are in fp32 activations; the bf16 numbers (MLX-like activations) are printed for information only:
bf16 rounding is strongly amplified by the random tiny model (as in test_torch_equivalence.py).

python tests/test_next_equivalence.py      (CPU only)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pockettitan.torch_next as tn  # noqa: E402
from test_torch_equivalence import GS, quantize  # noqa: E402

D, I, SI, E, K, L, V = 256, 128, 128, 8, 2, 4, 512
CFG = dict(vocab_size=V, hidden_size=D, intermediate_size=512, moe_intermediate_size=I,
           shared_expert_intermediate_size=SI, num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=2,
           head_dim=64, partial_rotary_factor=0.25, rope_theta=10000000, rms_norm_eps=1e-6,
           linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=64,
           linear_conv_kernel_dim=4, full_attention_interval=2, num_experts=E, num_experts_per_tok=K,
           norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], tie_word_embeddings=False,
           max_position_embeddings=4096, hidden_act="silu")
OFFSET_NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight",
                ".q_norm.weight", ".k_norm.weight")  # HF x*(1+w); MLX stores 1+w


def build(d):
    """Random HF model -> MLX checkpoint in d; returns the HF model loaded with the exact dequantized weights."""
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM
    hf_cfg = Qwen3NextConfig(**CFG)
    assert hf_cfg.layer_types == ["linear_attention", "full_attention"] * 2, hf_cfg.layer_types
    hf = Qwen3NextForCausalLM(hf_cfg).float().eval()
    sd = hf.state_dict()
    mlx, new = {}, {}
    quant = {"group_size": GS, "bits": 4, "mode": "affine"}

    def put(name, w, bits=4):
        words, s, b, deq, _ = quantize(w, bits)
        mlx[f"{name}.weight"], mlx[f"{name}.scales"], mlx[f"{name}.biases"] = words, s, b
        return deq

    for k, v in sd.items():
        if k.endswith(OFFSET_NORMS):
            m = (1 + 0.2 * torch.randn_like(v)).to(torch.bfloat16)
            mlx[k], new[k] = m, m.float() - 1  # exact: 1 + (m - 1) == m in fp32
        elif k.endswith("linear_attn.norm.weight"):
            m = (1 + 0.2 * torch.randn_like(v)).to(torch.bfloat16)
            mlx[k], new[k] = m, m.float()
        elif k.endswith("A_log"):
            m = torch.empty_like(v).uniform_(0.5, 8).log().to(torch.bfloat16)
            mlx[k], new[k] = m, m.float()
        elif k.endswith("dt_bias"):
            m = torch.randn_like(v).to(torch.bfloat16)
            mlx[k], new[k] = m, m.float()
        elif k.endswith("conv1d.weight"):  # HF [C, 1, K] -> MLX [C, K, 1]
            m = (torch.randn_like(v) * 0.5).to(torch.bfloat16)
            mlx[k], new[k] = m.moveaxis(2, 1).contiguous(), m.float()
        elif ".mlp.experts." in k:
            continue
        else:
            w = torch.randn_like(v) * (0.5 if "embed" in k else 1.0) / v.shape[-1] ** 0.5
            name = k[: -len(".weight")]
            bits = 8 if k.endswith((".mlp.gate.weight", ".mlp.shared_expert_gate.weight")) else 4
            if bits == 8:
                quant[name] = {"group_size": GS, "bits": 8}
            new[k] = put(name, w, bits)
    for l in range(L):
        parts = {"gate_proj": (I, D), "up_proj": (I, D), "down_proj": (D, I)}
        deqs = {}
        for p, shp in parts.items():
            qs = [quantize(torch.randn(*shp) / shp[-1] ** 0.5, 4) for _ in range(E)]
            n = f"model.layers.{l}.mlp.switch_mlp.{p}"
            for j, t in enumerate(("weight", "scales", "biases")):
                mlx[f"{n}.{t}"] = torch.stack([x[j] for x in qs])
            deqs[p] = torch.stack([x[3] for x in qs])
        new[f"model.layers.{l}.mlp.experts.gate_up_proj"] = torch.cat([deqs["gate_proj"], deqs["up_proj"]], 1)
        new[f"model.layers.{l}.mlp.experts.down_proj"] = deqs["down_proj"]
    missing = set(sd) - set(new)
    assert not missing, missing
    hf.load_state_dict(new)
    save_file({k: v.contiguous() for k, v in mlx.items()}, str(d / "model.safetensors"))
    json.dump(dict(CFG, model_type="qwen3_next", quantization=quant), open(d / "config.json", "w"))
    return hf


def cmp(name, ours, ref, tol):
    rel = ((ours - ref).norm() / ref.norm()).item()
    agree = (ours.argmax(-1) == ref.argmax(-1)).float().mean().item()
    passed = (rel < tol and agree == 1.0) if tol else True
    verdict = ("PASS" if passed else "FAIL") if tol else "info"
    print(f"{name:44s} rel logit err {rel:.2e}  top-1 agreement {agree:.3f}  {verdict}")
    return passed


def main():
    torch.manual_seed(0)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    ids = torch.randint(0, V, (2, 80))  # > 64 so HF's chunked rule spans 2 chunks
    ok = True
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        hf = build(d)
        with torch.no_grad():
            ref = hf(ids).logits.float()
        for dt in (torch.float32, torch.bfloat16):
            tn.BF = dt
            eng = tn.Qwen3NextMoE(d, device="cpu")
            tag = "fp32" if dt == torch.float32 else "bf16"
            static = eng.logits(eng.hidden(ids))
            if dt == torch.float32:
                ok &= cmp("static fp32 vs HF fp32", static, ref, 1e-4)
            else:
                cmp("static bf16 vs HF fp32 (informational)", static, ref, None)
            # token-by-token decode with explicit state vs static
            st = eng.new_state(B=ids.shape[0])
            steps = torch.stack([eng.logits(eng.step(ids[:, t], st)) for t in range(ids.shape[1])], 1)
            ok &= cmp(f"step {tag} vs static {tag}", steps, static, 1e-4 if dt == torch.float32 else None)
            # chunked prefill: 30 tokens, then 50 tokens, on the same state
            st = eng.new_state(B=ids.shape[0])
            ch = torch.cat([eng.logits(eng.forward(ids[:, :30], st)), eng.logits(eng.forward(ids[:, 30:], st))], 1)
            ok &= cmp(f"chunked prefill {tag} vs static {tag}", ch, static, 1e-4 if dt == torch.float32 else None)
            if dt == torch.float32:
                # HF cached decode: prefill 40 tokens then 1 token at a time; ours the same
                with torch.no_grad():
                    out = hf(ids[:, :40], use_cache=True)
                    cache, got = out.past_key_values if hasattr(out, "past_key_values") else out.cache, [out.logits]
                    for t in range(40, 80):
                        o = hf(ids[:, t:t + 1], cache=cache, use_cache=True)
                        got.append(o.logits)
                hfdec = torch.cat(got, 1).float()
                st = eng.new_state(B=ids.shape[0])
                mine = [eng.logits(eng.forward(ids[:, :40], st))] + [eng.logits(eng.step(ids[:, t], st))[:, None] for t in range(40, 80)]
                ok &= cmp("step fp32 vs HF cached decode fp32", torch.cat(mine, 1), hfdec, 1e-4)
            del eng
    tn.BF = torch.bfloat16
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
