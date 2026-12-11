"""Equivalence of pockettitan/torch_model.py with the Hugging Face transformers Qwen3-MoE reference.

A tiny random Qwen3-MoE is quantized in the MLX format (affine, group 64, 4-bit weights, 8-bit router,
bf16 scales/biases), written as MLX-style safetensors, and run by torch_model.Qwen3MoE. The HF model
gets exactly the dequantized weights (fp32) and runs in fp32. Our engine keeps bf16 activations like
MLX; with fp32 activations it must match the reference exactly (relative logit error < 1e-3, same
top-1 everywhere), which checks the architecture; bf16 numbers are printed for information. Also
checked: the bit-plane truncation path: with tau > 1 every expert uses the midpoint
reconstruction 4k + 1.5, checked against an HF model loaded with those reconstructed weights.

python tests/test_torch_equivalence.py
"""
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pockettitan.torch_model import Qwen3MoE  # noqa: E402

GS = 64


def quantize(w, bits):
    """MLX-style affine quantization: returns packed uint32 codes, bf16 scales, bf16 biases, and the
    exact dequantized fp32 weights s*q + b (with s, b already rounded to bf16)."""
    out_f, in_f = w.shape
    g = w.reshape(out_f, in_f // GS, GS)
    mn, mx = g.amin(-1), g.amax(-1)
    s = ((mx - mn) / (2 ** bits - 1)).clamp_min(1e-8).to(torch.bfloat16)
    b = mn.to(torch.bfloat16)
    q = torch.round((g - b.float()[..., None]) / s.float()[..., None]).clamp(0, 2 ** bits - 1).to(torch.int64)
    deq = (q.float() * s.float()[..., None] + b.float()[..., None]).reshape(out_f, in_f)
    q = q.reshape(out_f, in_f // (32 // bits), 32 // bits)
    words = (q << (torch.arange(32 // bits) * bits)).sum(-1)
    return words.to(torch.int64).to(torch.uint32), s, b, deq, q.reshape(out_f, in_f)


def main(fp32=False):
    if fp32:
        import pockettitan.torch_model as tm
        tm.BF = torch.float32
    torch.manual_seed(0)
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    H, I, E, L, V = 256, 128, 16, 3, 512
    cfg = dict(vocab_size=V, hidden_size=H, intermediate_size=512, moe_intermediate_size=I, num_hidden_layers=L,
               num_attention_heads=8, num_key_value_heads=2, head_dim=64, num_experts=E, num_experts_per_tok=4,
               norm_topk_prob=True, rope_theta=10000000, rms_norm_eps=1e-6, tie_word_embeddings=False,
               decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=4096)
    hf = Qwen3MoeForCausalLM(Qwen3MoeConfig(**cfg)).float().eval()
    sd = hf.state_dict()
    with torch.no_grad():  # larger, non-trivial weights (default init is tiny)
        for k in sd:
            if k.endswith("norm.weight"):
                sd[k].copy_(1 + 0.2 * torch.randn_like(sd[k]))
            else:
                sd[k].copy_(torch.randn_like(sd[k]) * (0.5 if "embed" in k else 1.0) / sd[k].shape[-1] ** 0.5)

    mlx, new, new2 = {}, {}, {}
    quant = {"group_size": GS, "bits": 4}

    def put(name, w, bits=4):
        words, s, b, deq, _ = quantize(w, bits)
        mlx[f"{name}.weight"], mlx[f"{name}.scales"], mlx[f"{name}.biases"] = words, s, b
        return deq

    for k, v in sd.items():
        if k.endswith("norm.weight"):
            mlx[k] = v.to(torch.bfloat16)
            new[k] = new2[k] = v.to(torch.bfloat16).float()
        elif ".mlp.experts." in k:
            continue
        elif ".mlp.gate." in k:
            quant[k[: -len(".weight")]] = {"group_size": GS, "bits": 8}
            new[k] = new2[k] = put(k[: -len(".weight")], v, 8)
        else:
            new[k] = new2[k] = put(k[: -len(".weight")], v)
    for l in range(L):
        gu = sd[f"model.layers.{l}.mlp.experts.gate_up_proj"]  # [E, 2I, H]: gate then up
        dn = sd[f"model.layers.{l}.mlp.experts.down_proj"]      # [E, H, I]
        parts = {"gate_proj": gu[:, :I], "up_proj": gu[:, I:], "down_proj": dn}
        deqs, deqs2 = {}, {}
        for p, W in parts.items():
            ws, ss, bs, ds, d2 = [], [], [], [], []
            for e in range(E):
                words, s, b, deq, q = quantize(W[e], 4)
                ws.append(words), ss.append(s), bs.append(b), ds.append(deq)
                # midpoint 2-bit reconstruction, with the bias rounded in bf16 exactly as the engine does
                b2 = (b + s * 1.5)
                d2.append(((q & 0xC).float().reshape(q.shape[0], -1, GS) * s.float()[..., None]
                           + b2.float()[..., None]).reshape(q.shape))
            n = f"model.layers.{l}.mlp.switch_mlp.{p}"
            mlx[f"{n}.weight"], mlx[f"{n}.scales"], mlx[f"{n}.biases"] = torch.stack(ws), torch.stack(ss), torch.stack(bs)
            deqs[p], deqs2[p] = torch.stack(ds), torch.stack(d2)
        for tgt, dd in ((new, deqs), (new2, deqs2)):
            tgt[f"model.layers.{l}.mlp.experts.gate_up_proj"] = torch.cat([dd["gate_proj"], dd["up_proj"]], 1)
            tgt[f"model.layers.{l}.mlp.experts.down_proj"] = dd["down_proj"]

    ids = torch.randint(0, V, (2, 48))
    ok = True
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        save_file({k: v.contiguous() for k, v in mlx.items()}, str(d / "model.safetensors"))
        json.dump(dict(cfg, model_type="qwen3_moe", quantization=quant), open(d / "config.json", "w"))
        eng = Qwen3MoE(d)
        for name, weights, tau in (("exact 4-bit", new, 0.0), ("all 2-bit midpoint", new2, 1.1)):
            hf.load_state_dict(weights)
            with torch.no_grad():
                ref = hf(ids).logits.float()
                ours = eng.logits(eng.hidden(ids, tau=tau)).cpu()
            rel = ((ours - ref).norm() / ref.norm()).item()
            agree = (ours.argmax(-1) == ref.argmax(-1)).float().mean().item()
            passed = (rel < 1e-3 and agree == 1.0) if fp32 else True  # bf16: informational (chaotic tiny model)
            ok &= passed
            print(f"{name:20s} rel logit err {rel:.4f}  top-1 agreement {agree:.3f}  {'PASS' if passed else 'FAIL'}")
        del eng
    print("ALL PASS" if ok else "SOME FAILED")
    return ok



def fast_check():
    """pockettitan/fast.py (fused kernels, address table, VRAM cache) vs the static forward, tiny model,
    bf16: decode token by token (teacher forced) and compare per-position logits."""
    import pockettitan.torch_model as tm
    tm.BF = torch.bfloat16
    from pockettitan.fast import FastMoE
    torch.manual_seed(1)
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: F401
    H, I, E, L, V = 256, 128, 16, 3, 512
    cfg = dict(vocab_size=V, hidden_size=H, intermediate_size=512, moe_intermediate_size=I, num_hidden_layers=L,
               num_attention_heads=8, num_key_value_heads=2, head_dim=64, num_experts=E, num_experts_per_tok=4,
               norm_topk_prob=True, rope_theta=10000000, rms_norm_eps=1e-6, tie_word_embeddings=False)
    mlx, quant = {}, {"group_size": GS, "bits": 4}
    def put(n, shape, bits=4, scale=1.0):
        words, s, b, _, _ = quantize(torch.randn(*shape) * scale / shape[-1] ** 0.5, bits)
        mlx[f"{n}.weight"], mlx[f"{n}.scales"], mlx[f"{n}.biases"] = words, s, b
    put("model.embed_tokens", (V, H), scale=8)
    put("lm_head", (V, H))
    mlx["model.norm.weight"] = (1 + 0.2 * torch.randn(H)).to(torch.bfloat16)
    for l in range(L):
        p = f"model.layers.{l}."
        for n, shp in (("q_proj", (512, H)), ("k_proj", (128, H)), ("v_proj", (128, H)), ("o_proj", (H, 512))):
            put(p + "self_attn." + n, shp)
        put(p + "mlp.gate", (E, H), 8)
        quant[p + "mlp.gate"] = {"group_size": GS, "bits": 8}
        for n in ("self_attn.q_norm", "self_attn.k_norm"):
            mlx[p + n + ".weight"] = (1 + 0.2 * torch.randn(64)).to(torch.bfloat16)
        for n in ("input_layernorm", "post_attention_layernorm"):
            mlx[p + n + ".weight"] = (1 + 0.2 * torch.randn(H)).to(torch.bfloat16)
        for n, shp in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            parts = [quantize(torch.randn(*shp) / shp[-1] ** 0.5, 4) for _ in range(E)]
            for j, t in enumerate(("weight", "scales", "biases")):
                mlx[f"{p}mlp.switch_mlp.{n}.{t}"] = torch.stack([x[j] for x in parts])
    ids = torch.randint(0, V, (1, 40))
    ok = True
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        save_file({k: v.contiguous() for k, v in mlx.items()}, str(d / "model.safetensors"))
        json.dump(dict(cfg, model_type="qwen3_moe", quantization=quant), open(d / "config.json", "w"))
        ref = Qwen3MoE(d)
        want = ref.logits(ref.hidden(ids)[0]).cpu()
        from pockettitan.pack_pc import main as pack
        pack(d)
        EB = json.load(open(d / "experts_pc.json"))["blob_bytes"]
        gb = lambda n: n * EB / 1e9 + 1e-12
        # (A slots, B slots): all in pinned RAM; few A + all others B; few A + few B (rest on disk: file reads,
        # prefetch, evictions, B->A swaps)
        for nA, nB, cpu in ((0, L * E, False), (6, L * E - 6, False), (6, 12, False), (6, L * E - 6, True), (6, 12, True)):
            f = FastMoE(d, vram_gb=gb(nA), ram_gb=gb(nB), cpu_experts=cpu, log=None)
            h0 = f.prefill(ids[0, :8].tolist())
            got = [f.logits(h0)]
            for t in ids[0, 8:-1].tolist():
                got.append(f.logits(f.step(t)))
                f.update_cache()
            got = torch.stack(got).cpu()
            w = want[7:-1]
            rel = ((got - w).norm() / w.norm()).item()
            agree = (got.argmax(-1) == w.argmax(-1)).float().mean().item()
            passed = rel < 0.02 and agree >= 0.95
            ok &= passed
            st = f.stats
            print(f"fast decode{' + CPU experts' if cpu else ''}, A={f.nA} B={f.nB} C={L * E - f.nA - f.nB}: rel logit err {rel:.4f} top-1 agreement "
                  f"{agree:.3f}; file reads {f.file.bytes_read // EB} swaps {st['swaps']} syncs {st['syncs']} "
                  f"{'PASS' if passed else 'FAIL'}")
            f.close()
            del f
    return ok


if __name__ == "__main__":
    import pockettitan.torch_model as tm
    print("fp32 activations (must match the reference exactly):")
    ok = main(fp32=True)
    tm.BF = torch.bfloat16
    print("bf16 activations as in MLX (informational: bf16 rounding is amplified by random weights):")
    main(fp32=False)
    print("fast decode engine (pockettitan/fast.py) vs static forward, bf16:")
    ok &= fast_check()
    sys.exit(0 if ok else 1)
