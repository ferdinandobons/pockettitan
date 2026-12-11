"""Build a tiny random Qwen3-MoE, quantize it like mlx-community does, pack it and check that
pockettitan produces the same logits as mlx-lm (prefill and token-by-token decode).

Run: python tests/test_equivalence.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3_moe import Model, ModelArgs
from mlx_lm.utils import load_model

from pockettitan import pack
from pockettitan.engine import Engine

cfg = dict(model_type="qwen3_moe", hidden_size=256, num_hidden_layers=4, intermediate_size=512,
           num_attention_heads=4, num_experts=16, num_experts_per_tok=4, decoder_sparse_step=1,
           mlp_only_layers=[], moe_intermediate_size=128, rms_norm_eps=1e-6, vocab_size=512,
           num_key_value_heads=2, head_dim=64, rope_theta=1e6, tie_word_embeddings=False,
           max_position_embeddings=4096, norm_topk_prob=True)

tmp = Path(tempfile.mkdtemp())
src, dst = tmp / "mlx", tmp / "packed"
src.mkdir()
mx.random.seed(0)
m = Model(ModelArgs.from_dict(cfg))
nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, mod: hasattr(mod, "to_quantized") and (
            not p.endswith("mlp.gate") or {"group_size": 64, "bits": 8}))
q = {"group_size": 64, "bits": 4}
q.update({f"model.layers.{i}.mlp.gate": {"group_size": 64, "bits": 8} for i in range(4)})
cfg["quantization"] = q
w = dict(tree_flatten(m.parameters()))
# keep float32 scales: bf16 rounding would flip near-tie routing decisions in a random model
mx.save_safetensors(str(src / "model.safetensors"), w)
json.dump(cfg, open(src / "config.json", "w"))
# borrow a tokenizer (only needed by the Engine constructor)
tok_src = Path(sys.argv[1]) if len(sys.argv) > 1 else None
pack.main(str(src), str(dst))
if tok_src:
    for f in tok_src.glob("tok*"):
        shutil.copy(f, dst)
else:
    import mlx_lm.utils as U
    U.load_tokenizer = lambda *a, **k: None

ref, _ = load_model(src)
eng = Engine(dst, cache_gb=0.01, threads=4)  # tiny cache -> forces evictions and SSD reads
ids = mx.array([[1, 5, 9, 33, 100, 7, 2, 400]])

# 1) every MoE block must match mlx-lm's SwitchGLU up to bf16 rounding
x = mx.random.normal((1, 8, cfg["hidden_size"]))
for l in range(cfg["num_hidden_layers"]):
    r = ref.model.layers[l].mlp(x)
    for T in (8, 1):  # prefill path and decode path
        s = eng.model.model.layers[l].mlp(x[:, :T], x[:, :T])
        rel = (mx.abs(r[:, :T] - s).max() / mx.abs(r[:, :T]).max()).item()
        assert rel < 1e-4, f"layer {l} T={T} rel diff {rel}"
print("per-block relative diff < 1e-4 on all layers, prefill and decode")

# 2) end to end: same greedy tokens, prefill + decode with KV cache, tiny cache forcing evictions
c1, c2 = make_prompt_cache(ref), make_prompt_cache(eng.model)
a, b = ref(ids, cache=c1), eng.model(ids, cache=c2)
same = mx.array_equal(a.argmax(-1), b.argmax(-1)).item()
for t in [3, 17, 250, 8, 99]:
    x = mx.array([[t]])
    same &= ref(x, cache=c1).argmax(-1).item() == eng.model(x, cache=c2).argmax(-1).item()
print("greedy tokens identical:", same, "| hits", eng.stats.hits, "misses", eng.stats.misses,
      "prefetch hits", eng.stats.prefetch_hits)
assert same, "MISMATCH"
print("OK: pockettitan matches mlx-lm")

# 3) approximate tiers run and degrade gracefully (static = rule applied to every expert)
import subprocess
subprocess.run([sys.executable, "-m", "pockettitan.pack_lowbit", str(dst), "--bits", "3"], check=True,
               cwd=Path(__file__).resolve().parents[1])
a = ref(ids)
for kw in [dict(low_bits=3, low_tau=1.1), dict(skip_tau=0.1), dict(low_bits=3, low_tau=0.3, skip_tau=0.1)]:
    e2 = Engine(dst, cache_gb=0.01, threads=4, static=True, **kw)
    b = e2.model(ids)
    rel = (mx.abs(a - b).max() / mx.abs(a).max()).item()
    agree = mx.mean(a.argmax(-1) == b.argmax(-1)).item()
    print(f"  static {kw}: rel logit diff {rel:.3f}, argmax agreement {agree:.2f}, "
          f"skipped {e2.stats.skipped}, low loads {e2.stats.low_loads}")


# 4) three-plane format: in-place conversion keeps the 4-bit model exact; level 1 / 2 equal the
#    static "top 2 bits" / "top 3 bits" views computed from the 4-bit file
from pockettitan import bitplane
bp = tmp / "planes"
shutil.copytree(dst, bp)
bitplane.main(bp)
x = mx.random.normal((1, 1, cfg["hidden_size"]))
eb = Engine(bp, cache_gb=0.01, threads=4)
for l in range(cfg["num_hidden_layers"]):
    r = ref.model.layers[l].mlp(x)
    b = eb.model.model.layers[l].mlp(x, x)
    assert (mx.abs(r - b).max() / mx.abs(r).max()).item() < 1e-4, "planes full read not exact"
for level, want_eng in ((3, None), (1, Engine(dst, cache_gb=0.01, threads=4, static=True, msb_tau=1.1)),
                        (2, Engine(dst, cache_gb=0.01, threads=4, static=True, msb3_tau=1.1))):
    ep = Engine(bp, cache_gb=0.01, threads=4, err_budget=0.0)
    ep.allocate = lambda have, scores, lv=level: [lv] * len(have)
    for l in range(cfg["num_hidden_layers"]):
        want = ref.model.layers[l].mlp(x) if want_eng is None else want_eng.model.model.layers[l].mlp(x, x)
        got = ep.model.model.layers[l].mlp(x, x)
        rel = (mx.abs(want - got).max() / mx.abs(want).max()).item()
        assert rel < 1e-3, f"level {level} layer {l} rel {rel}"
    print(f"planes level {level}: matches reference on all layers; reads {dict(ep.stats.reads)}")
c1 = make_prompt_cache(ref)
ep = Engine(bp, cache_gb=0.0015, threads=4, err_budget=0.0)  # tiny budget: downgrades + evictions
c2 = make_prompt_cache(ep.model)
same = mx.array_equal(ref(ids, cache=c1).argmax(-1), ep.model(ids, cache=c2).argmax(-1)).item()
for t in [3, 17, 250, 8, 99]:
    xx = mx.array([[t]])
    same &= ref(xx, cache=c1).argmax(-1).item() == ep.model(xx, cache=c2).argmax(-1).item()
print("planes exact end-to-end greedy identical:", same, "| downgrades", ep.lcache.downgrades,
      "evictions", ep.lcache.evictions, "level uses", dict(ep.stats.level_uses))
assert same
ep = Engine(bp, cache_gb=0.0015, threads=4, err_budget=0.01)
c2 = make_prompt_cache(ep.model); ep.model(ids, cache=c2)
for t in [3, 17, 250, 8, 99]:
    ep.model(mx.array([[t]]), cache=c2)
print("planes err_budget=0.01 level uses:", dict(ep.stats.level_uses), "reads", dict(ep.stats.reads))
print("OK: bit-plane format")

# 5) lossless self-speculative decoding: draft = same model with only the experts already in RAM
#    (any level, missing ones skipped), verify = one exact batched forward; the output must be
#    the exact greedy output token for token, whatever the draft proposes.
prompt, N = [1, 5, 9, 33, 100, 7, 2, 400], 40
c1 = make_prompt_cache(ref)
t = ref(mx.array([prompt]), cache=c1)[0, -1].argmax().item()
want = [t]
for _ in range(N - 1):
    t = ref(mx.array([[t]]), cache=c1)[0, -1].argmax().item()
    want.append(t)
for gb in (0.0015, 0.05):  # tiny: downgrades/evictions, draft skips many experts; large: all cached
    plain = Engine(bp, cache_gb=gb, threads=4, err_budget=0.0).generate(prompt, N, verbose=False)["tokens"]
    assert plain == want, f"exact planes engine differs from mlx-lm (budget {gb})"
    for gamma in (1, 2, 4):
        es = Engine(bp, cache_gb=gb, threads=4, err_budget=0.0)
        r = es.generate_speculative(prompt, N, gamma=gamma, verbose=False)
        assert r["tokens"] == plain, f"speculative != greedy (budget {gb} GB, gamma {gamma})"
        assert r["draft_ssd_bytes"] == 0, "draft read the SSD"
        print(f"  spec budget {gb} GB gamma {gamma}: identical; rounds {r['rounds']}, mean accepted "
              f"{r['mean_accepted']:.2f}, tok/round {r['tokens_per_round']:.2f}, draft used/skipped "
              f"{r['draft_used']}/{r['draft_skipped']}, levels {r['level_uses']}")
es = Engine(dst, cache_gb=0.002, threads=4)  # plain 4-bit file and ExpertCache: draft uses cached experts
r = es.generate_speculative(prompt, N, gamma=4, verbose=False)
assert r["tokens"] == want and r["draft_ssd_bytes"] == 0
print(f"  spec on plain 4-bit cache: identical; mean accepted {r['mean_accepted']:.2f}")
# draft from mixed levels: warm the cache with an approximate run (err_budget > 0 leaves experts
# at 2/3 bits), then decode speculatively; the verify pass still uses 4 bits for every expert
es = Engine(bp, cache_gb=0.05, threads=4, err_budget=0.05)
cw = make_prompt_cache(es.model)
es.model(mx.array([[3, 17, 250]]), cache=cw)
for t in [3, 17, 250, 8, 99, 5, 6, 7]:
    es.model(mx.array([[t]]), cache=cw)
r = es.generate_speculative(prompt, N, gamma=4, verbose=False)
assert r["tokens"] == want and r["draft_ssd_bytes"] == 0
assert any(k in r["level_uses"] for k in ("draft1", "draft2")), r["level_uses"]
print(f"  spec from mixed-level cache: identical; mean accepted {r['mean_accepted']:.2f}, levels {r['level_uses']}")
# the draft path on its own: zero reads, zero submissions, cache untouched
es = Engine(bp, cache_gb=0.0015, threads=4, err_budget=0.0)
c2 = make_prompt_cache(es.model)
es.model(mx.array([prompt]), cache=c2)
before = (es.store.bytes_read, dict(es.stats.reads), list(es.lcache.d.items()), es.lcache.used)
es.draft = True
for t in [3, 17, 250, 8, 99]:
    es.model(mx.array([[t]]), cache=c2)
es.draft = False
after = (es.store.bytes_read, dict(es.stats.reads), list(es.lcache.d.items()), es.lcache.used)
assert before[:2] == after[:2] and before[3] == after[3] and not es.pinflight
assert [(k, v[0]) for k, v in before[2]] == [(k, v[0]) for k, v in after[2]]
assert es.stats.draft_skipped > 0 and es.stats.draft_used > 0
print("draft mode: zero expert reads; used", es.stats.draft_used, "skipped", es.stats.draft_skipped)
print("OK: self-speculative decoding is lossless")
shutil.rmtree(tmp)
