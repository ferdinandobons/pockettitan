"""analysis/sleep.py on the tiny Qwen4 (CPU, fp32): forward equals the reference, gradients equal finite differences. python tests/test_sleep.py"""
import os, sys, tempfile
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import pockettitan.torch_model as tm
import pockettitan.torch_next as tn
tn.BF = tm.BF = torch.float32
import analysis.miss_policy as mp
mp.BF = torch.float32
import analysis.sleep as S
import test_qwen4_equivalence as te
from pockettitan.st_reader import SafetensorsReader

torch.manual_seed(0); torch.set_num_threads(4)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
    te.build(d)
    m, rd, ids = S.Net(d), SafetensorsReader(d), te.sample_ids(2, 100)
    ref = S.tq.Qwen4MoE.forward(m, ids)
    full = S.Student(m, rd, torch.arange(m.E).expand(m.L, -1))
    rel = lambda a, b: float((a - b).norm() / b.norm())
    e1, e2 = rel(m.final(full.hidden(ids)).detach(), ref), rel(S.teacher(m, rd, [ids])[0], ref)
    e3 = rel(m.final(full.hidden(ids, S.new_adapter(m, 4))).detach(), ref)
    stu = S.Student(m, rd, torch.stack([torch.randperm(m.E)[:m.E // 2] for _ in range(m.L)]))
    A = S.new_adapter(m, 4)
    with torch.no_grad():
        for k, v in A.items():
            v += 0.02 * torch.randn_like(v)

    def kl():
        return S.kl_grad(m, m.final(stu.hidden(ids, A)).detach().flatten(0, 1), ref.flatten(0, 1))[0]
    tr = []
    S.backward(stu, ids, A, tr, stu.hidden(ids, A, tr), ref)
    bad = []
    for k, v in A.items():
        g, u = v.grad.clone(), v.grad / v.grad.norm()
        fd = []
        for eps in (3e-3, 1e-3):
            with torch.no_grad():
                v += eps * u; hi = kl(); v -= 2 * eps * u; lo = kl(); v += eps * u
            fd.append((hi - lo) / (2 * eps))
        best = min(abs(f / float(g.norm()) - 1) for f in fd)
        print(f"{k:5s} |grad| {float(g.norm()):.5f} finite differences {fd}")
        bad.append(best > 0.05)
    print("forward errors", e1, e2, e3)
    m.close()
    ok = max(e1, e2, e3) < 1e-3 and not any(bad)
    print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
