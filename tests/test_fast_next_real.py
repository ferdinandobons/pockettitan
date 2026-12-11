"""FastNext (pockettitan/fast_next.py, the tiered decode engine for Qwen3-Next) vs the reference static forward
(pockettitan/torch_next.py) on the real 80B checkpoint, teacher-forced on a WikiText-2 snippet.

python tests/test_fast_next_real.py [--tokens 48]
Configs: small VRAM/RAM tiers so that most experts come from the file, GPU-only and CPU-expert modes.
Pass: mean relative logit error < 0.05 and top-1 agreement >= 0.9 (bf16 decode vs static batched forward;
the 30B engine gives 0.013 / 1.000 on the tiny model).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.miss_policy import expert_W, next_layer_experts  # noqa: E402
from bench.torch_quality import wikitext_ids  # noqa: E402
from pockettitan.st_reader import SafetensorsReader  # noqa: E402

MODEL = Path(__file__).resolve().parents[2] / "models" / "Qwen3-Next-80B-A3B-Instruct-4bit"


@torch.no_grad()
def reference(ids):
    from pockettitan.torch_next import Qwen3NextMoE
    ref = Qwen3NextMoE(MODEL, device="cuda")
    rd, cur = SafetensorsReader(MODEL), {}

    def expert(i, e):  # whole layer to the GPU once (plain reads, no mmap working set)
        if cur.get("i") != i:
            cur.clear()
            cur.update(i=i, X=next_layer_experts(ref, rd, i))
        return expert_W(ref, i, e, 0, cur["X"])
    ref.expert = expert
    h = ref.hidden(torch.tensor([ids]))[0]
    lg = torch.stack([ref.logits(h[t:t + 1])[0] for t in range(len(ids))]).cpu()
    del ref, cur
    torch.cuda.empty_cache()
    return lg


@torch.no_grad()
def engine(ids, **kw):
    from pockettitan.fast_next import FastNext
    eng = FastNext(MODEL, max_ctx=256, **kw)
    out = []
    for t in ids:
        out.append(eng.logits(eng.step(t)).cpu())
        eng.update_cache()
    st = dict(eng.stats)
    eng.close()
    del eng
    torch.cuda.empty_cache()
    return torch.stack(out), st


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=48)
    a = p.parse_args()
    from transformers import AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    ids = wikitext_ids(AutoTokenizer.from_pretrained(MODEL))[1000:1000 + a.tokens]
    R = reference(ids)
    ok = True
    for name, kw in [("GPU tiers A=1.5GB B=3GB", dict(vram_gb=1.5, ram_gb=3.0)),
                     ("CPU experts A=1.5GB B=3GB", dict(vram_gb=1.5, ram_gb=3.0, cpu_experts=True))]:
        X, st = engine(ids, **kw)
        rel = ((X - R).norm(dim=-1) / R.norm(dim=-1)).mean().item()
        top1 = (X.argmax(-1) == R.argmax(-1)).float().mean().item()
        good = rel < 0.05 and top1 >= 0.9
        ok &= good
        print(f"{name}: rel logit err {rel:.4f} top-1 agreement {top1:.3f}; file reads {st['missC'] + st['prefetch']} "
              f"{'PASS' if good else 'FAIL'}", flush=True)
    print("ALL PASS" if ok else "SOME FAIL")
