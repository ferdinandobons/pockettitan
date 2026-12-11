"""Equivalence of pockettitan/torch_qwen4.py (Qwen4-MoE) with the Hugging Face transformers reference, on CPU.

A tiny random Qwen4-MoE (5 layers: 3 linear, 2 full attention; 4 hyper-connection streams; PLE before layer 2;
8 experts top-2) is converted to the MLX 4-bit layout (the transforms of mlx-lm's qwen4_exp/checkpoint.py) and HF
gets exactly the dequantized weights, in fp32. The token ids contain EOS tokens (n-gram segments).

Checks (fp32 activations, relative logit error < TOL and same top-1 everywhere):
1. static forward vs HF, with the QSA indexer inactive (budget > context) and active (budget 32, context 90);
2. token-by-token step(), and chunked prefill, vs static; step vs HF's own cached decode;
3. a fresh state after a run gives the same result as the first run (reset);
4. HF itself: the indexer changes nothing at positions < budget + r - 1, and changes the result from there on;
5. the n-gram rows of the real config's hash (primes, multipliers) equal HF's;
6. negative controls: breaking one piece (PLE, stream weights, EOS rule, gate, rope, QSA...) must be detected.

python tests/test_qwen4_equivalence.py      (CPU only)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":  # (test_fast_qwen4.py --gpu imports this file)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty string would unset the variable on Windows
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pockettitan.torch_next as tn  # noqa: E402
import pockettitan.torch_qwen4 as tq  # noqa: E402
from test_torch_equivalence import GS, quantize  # noqa: E402

TOL = 1e-4
D, I, E, L, V, HC, LR, EOS = 256, 128, 8, 5, 512, 4, 64, 7
TYPES = ["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"]
TEXT = dict(vocab_size=V, hidden_size=D, moe_intermediate_size=I, shared_expert_intermediate_size=128,
            num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=64,
            linear_conv_kernel_dim=4, num_experts=E, num_experts_per_tok=2, layer_types=TYPES, hc_count=HC,
            hc_lowrank=LR, ple_layer_ids=[2], ple_embed_dim=256, ple_conv_kernel_size=4, ngram_size=3,
            heads_per_ngram=2, ngram_vocab_size_base=101, make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4,
            indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=32, indexer_compress_ratio=4,
            output_gate_type="sigmoid", hidden_act="silu", attention_bias=False, tie_word_embeddings=False,
            max_position_embeddings=4096, eos_token_id=EOS, bos_token_id=None, pad_token_id=None,
            rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25,
                                 mrope_section=[3, 3, 2], mrope_interleaved=True))
FOLD = ("q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight", "hc_norm.weight",
        "norm_key.weight", "norm_query.weight", "norm_conv.weight")  # HF x * (1 + w); MLX stores 1 + w


def build(d, **over):
    """Random HF model -> MLX 4-bit checkpoint in d; returns the HF model with the exact dequantized weights."""
    from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
    text = dict(TEXT, **over)
    hf = Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**text)).float().eval()
    sd, mlx, new = hf.state_dict(), {}, {}
    inject = {}

    def put(name, w):
        words, s, b, deq, _ = quantize(w, 4)
        mlx[f"{name}.weight"], mlx[f"{name}.scales"], mlx[f"{name}.biases"] = words, s, b
        return deq

    for k, v in sd.items():
        if v.dtype == torch.long:  # n-gram hash constants
            new[k] = v
        elif k.endswith(FOLD):
            m = (1 + 0.2 * torch.randn_like(v)).to(torch.bfloat16)
            mlx[k], new[k] = m, m.float() - 1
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
        elif k.endswith("mlp.gate.weight"):  # router: not quantized
            m = (torch.randn_like(v) / D ** 0.5 * 4).to(torch.bfloat16)
            mlx[k], new[k] = m, m.float()
        elif k.endswith("ngram_embedding.weight"):  # one padded table -> one table per hash head
            w, base, start = torch.randn_like(v), k[: -len("weight")], 0
            for h, n in enumerate(tq._primes_from(text["ngram_vocab_size_base"], 2 * text["heads_per_ngram"])):
                w[start:start + n] = put(f"{base}{h}", w[start:start + n])
                start += n
            new[k] = w
        elif ".mlp.experts." in k:
            continue
        elif k.endswith("block_inject_weight.weight"):
            inject[k] = torch.randn_like(v) / v.shape[-1] ** 0.5 * 4
        else:
            gain = 4 if "input_mix" in k else 1  # larger, so that the sigmoids are not all 1/2
            w = torch.randn_like(v) * (0.5 if "embed" in k else gain) / v.shape[-1] ** 0.5
            if k.endswith("input_mix_weight_down.weight"):
                new[k] = w  # quantized below, with its block_inject rows
            else:
                new[k] = put(k[: -len(".weight")], w)
    for k in [k for k in new if k.endswith("input_mix_weight_down.weight")]:
        ik = k.replace("input_mix_weight_down", "block_inject_weight")
        rows = torch.cat([new[k], inject[ik]]) if ik in inject else new[k]
        deq = put(k[: -len(".weight")], rows)
        new[k] = deq[:LR]
        if ik in inject:
            new[ik] = deq[LR:]
    for l in range(L):
        deqs = {}
        for p, shp in {"gate_proj": (I, D), "up_proj": (I, D), "down_proj": (D, I)}.items():
            qs = [quantize(torch.randn(*shp) / shp[-1] ** 0.5, 4) for _ in range(E)]
            for j, t in enumerate(("weight", "scales", "biases")):
                mlx[f"model.layers.{l}.mlp.switch_mlp.{p}.{t}"] = torch.stack([x[j] for x in qs])
            deqs[p] = torch.stack([x[3] for x in qs])
        new[f"model.layers.{l}.mlp.experts.gate_up_proj"] = torch.cat([deqs["gate_proj"], deqs["up_proj"]], 1)
        new[f"model.layers.{l}.mlp.experts.down_proj"] = deqs["down_proj"]
    assert set(sd) == set(new), set(sd) ^ set(new)
    hf.load_state_dict(new)
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in mlx.items()}, str(d / "model.safetensors"))
    json.dump(dict(model_type="qwen4_moe", eos_token_id=[3, EOS], text_config=dict(text, model_type="qwen4_moe_text"),
                   quantization=dict(group_size=GS, bits=4, mode="affine")), open(d / "config.json", "w"))
    return hf


def sample_ids(B, T):
    ids = torch.randint(0, V, (B, T))
    for j in range(B):  # EOS inside the sequence, alone, in a row, and repeated n-grams
        ids[j, [5, 20, 21, 50]] = EOS
        ids[j, 60:70] = ids[j, 30:40]
    return ids


def err(a, b):
    return ((a - b).norm() / b.norm()).item()


def cmp(name, ours, ref, tol=TOL):
    rel, agree = err(ours, ref), (ours.argmax(-1) == ref.argmax(-1)).float().mean().item()
    passed = rel < tol and agree == 1.0
    print(f"{name:58s} rel logit err {rel:.2e}  top-1 agreement {agree:.3f}  {'PASS' if passed else 'FAIL'}", flush=True)
    return passed


@torch.no_grad()
def hf_cached(hf, ids, n):
    out = hf(ids[:, :n], use_cache=True)
    cache, got = out.cache, [out.logits]
    for t in range(n, ids.shape[1]):
        got.append(hf(ids[:, t:t + 1], cache=cache, use_cache=True).logits)
    return torch.cat(got, 1).float()


def steps(eng, ids, n=0):
    """prefill n tokens at once, then one token at a time, on a fresh state -> logits [B, T, V]."""
    st = eng.new_state(B=ids.shape[0])
    out = [eng.logits(eng.forward(ids[:, :n], st))] if n else []
    out += [eng.logits(eng.step(ids[:, t], st))[:, None] for t in range(n, ids.shape[1])]
    return torch.cat(out, 1)


def negative_controls(eng, ids, ref):
    """Each deliberate error must move the logits by much more than TOL."""
    ok, hcm = True, tq.hc_mix

    def control(name, obj, attr, val):
        nonlocal ok
        old = getattr(obj, attr)
        setattr(obj, attr, val)
        try:
            e = err(eng.logits(eng.hidden(ids)), ref)
        finally:
            setattr(obj, attr, old)
        good = e > 20 * TOL
        ok &= good
        print(f"  control: {name:48s} rel logit err {e:.2e}  {'detected' if good else 'NOT DETECTED'}", flush=True)

    real_ids = eng.ngram.ids
    control("no PLE term", eng, "ple", lambda i, H, *a: torch.zeros_like(H))
    control("no EOS rule in the n-grams", eng.ngram, "eos", -1)
    control("wrong hash multiplier order", eng.ngram, "mult", eng.ngram.mult[::-1])
    control("wrong head order", eng.ngram, "ids", lambda h: real_ids(h).flip(-1) % 101)
    control("no dilation in the PLE conv", tq, "silu_conv", lambda x, w, dil, f=tq.silu_conv: f(
        x if dil == 1 else x[..., x.shape[-2] - ids.shape[1] - w.shape[1] + 1:, :], w, 1))
    control("stream weights all 1", tq, "hc_mix", lambda *a: (lambda x, j: (x, None if j is None else torch.ones_like(j)))(*hcm(*a)))
    control("linear-attention gate silu instead of sigmoid", eng, "gate_act", torch.nn.functional.silu)
    control("wrong rotary frequencies", eng, "inv_freq", eng.inv_freq * 3)
    control("QSA off", eng, "qsa_mask", lambda *a: None)
    control("QSA budget + 1 block", eng, "iblocks", eng.iblocks + 1)
    return ok


def check_hash():
    """Hash constants of the real shape (config of mlx-community/Qwen4-35B-A3B-4bit-text) against HF's code."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hm
    base, vocab, heads = 10_000_000, 248320, 16
    sizes = tq._primes_from(base, heads)
    ok = sizes == [hm._find_nth_prime_after(base - 1, h + 1) for h in range(heads)]
    ng = tq.NGram.__new__(tq.NGram)
    ng.n, ng.eos, ng.hp, ng.heads, ng.sizes = 3, 248044, 8, heads, sizes
    half = ((1 << 63) - 1) // vocab // 2
    ng.mult = [2 * (tq._splitmix64((1234 + tq._GAMMA * (s + 1)) & tq._M64) % half) + 1 for s in range(3)]
    ok &= ng.mult == hm._build_layer_multipliers(vocab, 3, 0, 1234).tolist()

    class Cfg:
        ngram_size, heads_per_ngram, vocab_size, ngram_vocab_size_base, seed = 3, 8, vocab, base, 1234
        eos_token_id, make_ngram_vocab_size_divisible_by = 248044, 512
    with torch.device("meta"):
        m = hm.Qwen4MoeTextNGramEmbedding(Cfg, 2048, 1)
    m.layer_multipliers = torch.tensor(ng.mult)
    m.ngram_heads_vocab_sizes, m.ngram_heads_offsets = torch.tensor(m.head_vocab_sizes), torch.tensor(m.head_offsets)
    seen = []

    class Emb(torch.nn.Module):  # records the row ids instead of holding 160M rows
        weight = torch.zeros(1)

        def forward(self, x):
            seen.append(x)
            return torch.zeros(*x.shape, 1)
    m.ngram_embedding = Emb()
    ids = torch.randint(0, vocab, (2, 64))
    ids[0, [3, 9, 10]] = 248044
    m(ids, None)
    hist = torch.cat([torch.full((2, 2), 248044), ids], 1)
    ok &= bool((ng.ids(hist) + torch.tensor(m.head_offsets) == seen[0]).all())
    print(f"{'n-gram rows with the real hash constants vs HF':58s} {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    torch.manual_seed(0)
    torch.set_num_threads(4)
    ok = check_hash()
    ids = sample_ids(2, 90)
    tn.BF = torch.float32
    with tempfile.TemporaryDirectory() as tmp:
        for budget in (4096, 32):
            d = Path(tmp) / f"b{budget}"
            torch.manual_seed(1)
            hf = build(d, indexer_budget=budget)
            tag = "QSA inactive" if budget > 90 else "QSA active"
            with torch.no_grad():
                ref = hf(ids).logits.float()
            ok &= tq.check_checkpoint(d)
            eng = tq.Qwen4MoE(d)
            static = eng.logits(eng.hidden(ids))
            ok &= cmp(f"{tag}: static vs HF", static, ref)
            one = steps(eng, ids)
            ok &= cmp(f"{tag}: token by token vs static", one, static)
            ok &= cmp(f"{tag}: prefill 41 + token by token vs static", steps(eng, ids, 41), static)
            ok &= cmp(f"{tag}: prefill 1 + token by token vs HF cached", steps(eng, ids, 1), hf_cached(hf, ids, 1))
            ok &= cmp(f"{tag}: prefill 41 + token by token vs HF cached", steps(eng, ids, 41), hf_cached(hf, ids, 41))
            again = steps(eng, ids)
            ok &= bool(torch.equal(again, one))
            print(f"{tag + ': fresh state after a run, bit-identical':58s} {'PASS' if torch.equal(again, one) else 'FAIL'}")
            if budget == 32:
                ok &= negative_controls(eng, ids, ref)
                edge = budget + 4 - 1  # first affected position
                dif = (ref - wide).abs().amax(-1).amax(0)
                good = dif[:edge].max() < 1e-4 * wide.abs().max() and dif[edge] > 1e-3
                ok &= bool(good)
                print(f"HF: indexer no-op below position {edge} (max diff {dif[:edge].max():.1e}), active at it "
                      f"({dif[edge]:.1e})  {'PASS' if good else 'FAIL'}")
            else:
                wide = ref
            eng.close()
            del eng, hf
    tn.BF = torch.bfloat16
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
