"""Qwen3.8-Flash-Next path (model_type qwen4_exp): pockettitan/convert_qwen4_exp.py + the Qwen4 engines on a tiny model.

A tiny random Qwen4-Exp (the Qwen4 test's shapes) is written in the layout of mlx-community/Qwen3.8-Flash-Next-4bit:
`language_model.` prefix, 4-bit group 32, an 8-bit group-64 router, block_inject_weight apart from
input_mix_weight_down, the n-gram table as `split_ngram_parts` equal row shards of one padded table (plus HF's
offset / size buffers). It is converted, then:
1. the converted checkpoint passes torch_qwen4.check_checkpoint;
2. the reference pockettitan/torch_qwen4.py equals HF transformers' Qwen4ExpForCausalLM (fp32, rel < 1e-4, same top-1);
3. negative controls: a wrong expert group size, a router read as unquantized-like (bits 4), shards in the wrong
   order, block_inject rows dropped: each must be detected;
4. --gpu: packed experts (group 32, 3,072,000-byte-like blobs) on the fast engine (Triton kernels, CUDA graphs) with
   GPU experts and with CPU experts (csrc/moe_cpu.c, G = 32), vs the reference (bf16: rel < 0.05, top-1 >= 0.9), and
   the same run with the group size forced to 64 must fail.

python tests/test_qwen4_exp.py [--gpu]
"""
import json
import os
import sys
import tempfile
from pathlib import Path

GPU = "--gpu" in sys.argv
if not GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pockettitan.torch_next as tn  # noqa: E402
import pockettitan.torch_qwen4 as tq  # noqa: E402
from pockettitan import convert_qwen4_exp, pack_qwen4  # noqa: E402
import test_qwen4_equivalence as te  # noqa: E402

TOL, G4, PARTS = 1e-4, 32, 4
D, E, L = te.D, te.E, te.L
# like Flash-Next (640 / 640 / 320), sizes that are not powers of 2: the GPU kernels must not run past a row
I, LR = 160, 96
OVER = dict(moe_intermediate_size=I, shared_expert_intermediate_size=I, hc_lowrank=LR)


def quantize(w, bits, gs):
    """MLX-style affine quantization with group size gs: words, bf16 scales, bf16 biases, exact fp32 dequant."""
    out_f, in_f = w.shape
    g = w.reshape(out_f, in_f // gs, gs)
    mn, mx = g.amin(-1), g.amax(-1)
    s = ((mx - mn) / (2 ** bits - 1)).clamp_min(1e-8).to(torch.bfloat16)
    b = mn.to(torch.bfloat16)
    q = torch.round((g - b.float()[..., None]) / s.float()[..., None]).clamp(0, 2 ** bits - 1).to(torch.int64)
    deq = (q.float() * s.float()[..., None] + b.float()[..., None]).reshape(out_f, in_f)
    q = q.reshape(out_f, in_f // (32 // bits), 32 // bits)
    words = (q << (torch.arange(32 // bits) * bits)).sum(-1)
    return words.to(torch.int64).to(torch.uint32), s, b, deq


def build(d):
    """Random HF Qwen4-Exp -> checkpoint in the Qwen3.8-Flash-Next MLX layout in d; returns the HF model."""
    from transformers.models.qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
    text = dict(te.TEXT, split_ngram_parts=PARTS, **OVER)
    hf = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(**text)).float().eval()
    sd, mlx, new, qcfg = hf.state_dict(), {}, {}, dict(group_size=G4, bits=4, mode="affine")
    P = "language_model."

    def put(name, w, bits=4, gs=G4):
        words, s, b, deq = quantize(w, bits, gs)
        mlx[f"{P}{name}.weight"], mlx[f"{P}{name}.scales"], mlx[f"{P}{name}.biases"] = words, s, b
        if (bits, gs) != (4, G4):
            qcfg[P + name] = dict(group_size=gs, bits=bits, mode="affine")
        return deq

    for k, v in sd.items():
        if v.dtype == torch.long:  # n-gram hash constants: HF stores two of them in the checkpoint
            new[k] = v
            if k.endswith(("ngram_heads_offsets", "ngram_heads_vocab_sizes")):
                mlx[P + k] = v
        elif k.endswith(te.FOLD):  # stored as w in this layout (the converter adds 1); w = m - 1 is exact in bf16
            m = (1 + 0.2 * torch.randn_like(v)).clamp(0.5, 1.99).to(torch.bfloat16)  # in [0.5, 2): m - 1 exact
            w = (m.float() - 1).to(torch.bfloat16)
            assert torch.equal(w.float() + 1, m.float())
            mlx[P + k], new[k] = w, w.float()
        elif k.endswith(("linear_attn.norm.weight", "A_log", "dt_bias")):
            m = ((1 + 0.2 * torch.randn_like(v)) if k.endswith("norm.weight") else
                 torch.empty_like(v).uniform_(0.5, 8).log() if k.endswith("A_log") else torch.randn_like(v))
            m = m.to(torch.bfloat16)
            mlx[P + k], new[k] = m, m.float()
        elif k.endswith("conv1d.weight"):
            m = (torch.randn_like(v) * 0.5).to(torch.bfloat16)
            mlx[P + k], new[k] = m.moveaxis(2, 1).contiguous(), m.float()
        elif k.endswith("mlp.gate.weight"):  # router: 8-bit, group 64
            new[k] = put(k[:-len(".weight")], torch.randn_like(v) / D ** 0.5 * 4, 8, 64)
        elif k.endswith("ngram_embedding.weight"):  # one padded table, stored as PARTS equal row shards
            w = torch.randn_like(v)
            rows = v.shape[0] // PARTS
            assert rows * PARTS == v.shape[0]
            base = k[:-len("weight")]
            for s in range(PARTS):
                w[s * rows:(s + 1) * rows] = put(f"{base}shards.{s}", w[s * rows:(s + 1) * rows])
            new[k] = w
        elif ".mlp.experts." in k:
            continue
        else:
            gain = 4 if ("input_mix" in k or "block_inject" in k) else 1
            w = torch.randn_like(v) * (0.5 if "embed" in k else gain) / v.shape[-1] ** 0.5
            new[k] = put(k[:-len(".weight")], w)
    for l in range(L):
        deqs = {}
        for p, shp in {"gate_proj": (I, D), "up_proj": (I, D), "down_proj": (D, I)}.items():
            qs = [quantize(torch.randn(*shp) / shp[-1] ** 0.5, 4, G4) for _ in range(E)]
            for j, t in enumerate(("weight", "scales", "biases")):
                mlx[f"{P}model.layers.{l}.mlp.switch_mlp.{p}.{t}"] = torch.stack([x[j] for x in qs])
            deqs[p] = torch.stack([x[3] for x in qs])
        new[f"model.layers.{l}.mlp.experts.gate_up_proj"] = torch.cat([deqs["gate_proj"], deqs["up_proj"]], 1)
        new[f"model.layers.{l}.mlp.experts.down_proj"] = deqs["down_proj"]
    assert set(sd) == set(new), set(sd) ^ set(new)
    hf.load_state_dict(new)
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in mlx.items()}, str(d / "model.safetensors"))
    json.dump(dict(model_type="qwen4_exp", eos_token_id=[3, te.EOS], text_config=dict(text, model_type="qwen4_exp_text"),
                   quantization=qcfg, quantization_config=qcfg), open(d / "config.json", "w"))
    return hf


def main():
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ok = True
    # a control that stops an engine inside its constructor leaves files open until exit (Windows cannot delete them)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src, dst = Path(tmp) / "src", Path(tmp) / "dst"
        hf = build(src)
        convert_qwen4_exp.main(src, dst)
        good = tq.check_checkpoint(dst)
        ok &= good
        print(f"converted checkpoint layout {'PASS' if good else 'FAIL'}")
        ids = te.sample_ids(2, 90)
        with torch.no_grad():
            ref = hf(ids).logits.float()
        tn.BF = torch.float32  # fp32 activations, as the HF reference (bf16 differs by ~5e-2 on a random model)
        m = tq.Qwen4MoE(dst)
        ok &= te.cmp("torch_qwen4 on the converted file vs HF Qwen4-Exp", m.logits(m.hidden(ids)), ref)
        ok &= te.cmp("torch_qwen4 step() vs HF Qwen4-Exp", te.steps(m, ids, 40), ref)
        m.close()

        def control(name, fn):
            """A control may also be stopped by a loader check (an exception): that counts as detected."""
            nonlocal ok
            try:
                with fn():
                    mm = tq.Qwen4MoE(dst)
                    try:
                        e = te.err(mm.logits(mm.hidden(ids)), ref)
                    finally:
                        mm.close()  # its open files would stop the next conversion on Windows
            except (ValueError, AssertionError, RuntimeError, KeyError, IndexError, AttributeError) as ex:
                e = float("inf")
                print(f"    (stopped by {type(ex).__name__}: {str(ex)[:80]})")
            good = e > 20 * TOL
            ok &= good
            print(f"  control: {name:46s} rel logit err {e:.2e}  {'detected' if good else 'NOT DETECTED'}", flush=True)

        import contextlib

        @contextlib.contextmanager
        def edit_config(f):
            c = json.load(open(dst / "config.json"))
            json.dump(f(json.loads(json.dumps(c))), open(dst / "config.json", "w"))
            try:
                yield
            finally:
                json.dump(c, open(dst / "config.json", "w"))

        def gate4(c):
            for k in [k for k in c["quantization"] if k.endswith("mlp.gate")]:
                c["quantization"][k] = dict(c["quantization"][k], bits=4, group_size=32)
            return c

        @contextlib.contextmanager
        def patched(obj, attr, val):
            old = getattr(obj, attr)
            setattr(obj, attr, val)
            try:
                yield
            finally:
                setattr(obj, attr, old)

        ST = convert_qwen4_exp.STFile
        real_slice, real_tensor = ST.get_slice, ST.get_tensor
        swap = lambda n: n.replace(".shards.0.", ".shards.X.").replace(".shards.1.", ".shards.0.").replace(".shards.X.", ".shards.1.")
        flip = ("get_slice", lambda self, n: real_slice(self, swap(n)))
        cut = ("get_tensor", lambda self, n: real_tensor(self, n)[:0] if ".block_inject_weight." in n else real_tensor(self, n))

        @contextlib.contextmanager
        def reconvert(how):
            with patched(ST, *how):
                convert_qwen4_exp.main(src, dst)
            try:
                yield
            finally:
                convert_qwen4_exp.main(src, dst)

        control("router read with 4 bits / group 32", lambda: edit_config(gate4))
        control("group size 64 everywhere", lambda: edit_config(lambda c: dict(c, quantization=dict(
            c["quantization"], group_size=64))))
        control("n-gram shards 0 and 1 swapped", lambda: reconvert(flip))
        control("block_inject rows dropped", lambda: reconvert(cut))
        nofold = ("get_tensor", lambda self, n: (real_tensor(self, n) + 1).to(torch.bfloat16)
                  if n.endswith(te.FOLD) else real_tensor(self, n))  # as if the file held 1 + w already
        control("norms folded twice (1 + 1 + w)", lambda: reconvert(nofold))
        tn.BF = torch.bfloat16
        if GPU:
            ok &= gpu_checks(dst, ids[0, :64].tolist())
    print("ALL PASS" if ok else "FAILED")
    return ok


def gpu_checks(d, ids):
    from pockettitan import fast_qwen4
    pack_qwen4.main(d)
    lay = json.load(open(d / "experts_pc.json"))
    print(f"packed: blob {lay['blob_bytes']} B, group {lay.get('group_size', 64)}")
    m = tq.Qwen4MoE(d)
    R = te.steps(m, torch.tensor([ids]))[0]
    m.close()
    ok = lay.get("group_size") == G4
    EB, GB = lay["blob_bytes"], 1e-9

    def run(**kw):
        eng = fast_qwen4.FastQwen4(d, **dict(dict(max_ctx=96, log=None), **kw))
        try:
            return torch.stack([eng.logits(eng.step(t)).float().cpu().view(-1) for t in ids])
        finally:
            eng.close()

    for name, kw in [("GPU experts", dict(vram_gb=1.0, ram_gb=0.0)),
                     ("CPU experts (C kernel, G = 32), disk misses", dict(vram_gb=12 * EB * GB, ram_gb=8 * EB * GB,
                                                                          cpu_experts=True, cpu_threads=2))]:
        X = run(**kw)
        rel, top = te.err(X, R), (X.argmax(-1) == R.argmax(-1)).float().mean().item()
        good = rel < 0.05 and top >= 0.9
        ok &= good
        print(f"fast engine, {name:44s} rel {rel:.2e} top-1 {top:.3f}  {'PASS' if good else 'FAIL'}", flush=True)
        js = d / "experts_pc.json"
        bad = dict(lay)
        bad.pop("group_size")
        json.dump(bad, open(js, "w"))
        try:
            Xb = run(**kw)
            e = te.err(Xb, R)
        except (AssertionError, RuntimeError) as ex:
            e = float("inf")
            print(f"    (raised {type(ex).__name__})")
        finally:
            json.dump(lay, open(js, "w"))
        good = e > 0.2
        ok &= good
        print(f"  control: {name}, group read as 64: rel {e:.2e}  {'detected' if good else 'NOT DETECTED'}", flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
