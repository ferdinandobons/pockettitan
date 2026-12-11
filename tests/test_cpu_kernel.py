"""pockettitan/csrc/moe_cpu.c vs the GPU kernel path (pockettitan/kernels.py + fast.py glue) on real expert blobs
(first experts of layer 0 of experts_pc.bin), and on random blobs with group size 32 and 64 (vs the GPU kernel
and an fp32 dequantized reference). Also times the CPU kernel.
python tests/test_cpu_kernel.py [<model dir>]"""
import ctypes, json, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pockettitan.cpu_ext import load  # noqa: E402
from pockettitan.kernels import qmv2, pack_blob  # noqa: E402
from pockettitan.torch_model import dequant  # noqa: E402

BF = torch.bfloat16
m = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "models/Qwen3-30B-A3B-Instruct-2507-4bit"
lay = json.load(open(m / "experts_pc.json"))
assert lay["format"] == "pc-blob-v1", "this test reads the v1 layout"
D, I, GU, EB = lay["hidden"], lay["inter"], lay["gate_up_bytes"], lay["blob_bytes"]
G = lay.get("group_size", 64)
n = 8
with open(m / "experts_pc.bin", "rb") as f:
    host = torch.frombuffer(bytearray(f.read(n * 16 * EB)), dtype=torch.uint8).clone().pin_memory()
dev = host.cuda()
torch.manual_seed(0)
h = (torch.randn(D) * 0.5).to(BF)
w = torch.softmax(torch.randn(n), 0)
f = load()
ok = True
for sel in (list(range(n)), [3], [5, 9, 1]):
    addr_h = [host.data_ptr() + e * EB for e in sel]
    addr_d = torch.tensor([dev.data_ptr() + e * EB for e in sel], device="cuda")
    ww = w[:len(sel)] / w[:len(sel)].sum()
    gu = qmv2(h.cuda(), addr_d, 2 * I, D, 4, gs=G)
    act = (F.silu(gu[:, :I]) * gu[:, I:]).contiguous()
    y = qmv2(act, addr_d, D, I, 4, aoff=GU, gs=G)
    ref = (y * ww.cuda().to(BF)[:, None]).float().sum(0).cpu()
    out = torch.zeros(D)
    scratch = torch.zeros(n * (3 * I + D) + D + 4096)
    A = (ctypes.c_int64 * len(sel))(*addr_h)
    W = (ctypes.c_float * len(sel))(*ww.tolist())
    rc = f(h.data_ptr(), A, W, len(sel), D, I, GU, out.data_ptr(), scratch.data_ptr(), 12, G)
    rel = ((out - ref).norm() / ref.norm()).item()
    ok &= rc == 0 and rel < 2e-2
    print(f"experts {sel}: rc {rc} rel err vs GPU {rel:.5f}")

def rand_mat(o, i, g):
    """Random MLX-style 4-bit matrix: int32 words [o, i/8], bf16 scales and biases [o, i/g]."""
    words = torch.randint(-2 ** 31, 2 ** 31, (o, i // 8), dtype=torch.int64).to(torch.int32)
    return words, (torch.rand(o, i // g) * 0.02 + 0.001).to(BF), (torch.randn(o, i // g) * 0.01).to(BF)


for g in (32, 64):  # random blobs, both group sizes
    d_, i_, ne = 256, 128, 3
    mats = [(rand_mat(2 * i_, d_, g), rand_mat(d_, i_, g)) for _ in range(ne)]
    blobs = [torch.cat([pack_blob(*a), pack_blob(*b)]) for a, b in mats]
    gu_b = blobs[0].numel() - pack_blob(*mats[0][1]).numel()
    hb = torch.stack(blobs).pin_memory()
    hh = (torch.randn(d_) * 0.5).to(BF)
    ww = torch.softmax(torch.randn(ne), 0)
    ref = torch.zeros(d_)
    for (a, b), wt in zip(mats, ww):
        gu = (hh.float() @ dequant(*a, 4, g).T).to(BF).float()
        act = (F.silu(gu[:i_]).to(BF).float() * gu[i_:]).to(BF).float()
        ref += ((act @ dequant(*b, 4, g).T).to(BF).float() * wt.to(BF).float()).to(BF).float()
    o2 = torch.zeros(d_)
    sc = torch.zeros(ne * (3 * i_ + d_) + d_ + 4096)
    A = (ctypes.c_int64 * ne)(*[hb.data_ptr() + e * hb.shape[1] for e in range(ne)])
    W = (ctypes.c_float * ne)(*ww.tolist())
    rc = f(hh.data_ptr(), A, W, ne, d_, i_, gu_b, o2.data_ptr(), sc.data_ptr(), 4, g)
    rel = ((o2 - ref).norm() / ref.norm()).item()
    hd = hb.cuda()
    ad = torch.tensor([hd.data_ptr() + e * hb.shape[1] for e in range(ne)], device="cuda")
    gq = qmv2(hh.cuda(), ad, 2 * i_, d_, 4, gs=g)
    yq = qmv2((F.silu(gq[:, :i_]) * gq[:, i_:]).contiguous(), ad, d_, i_, 4, aoff=gu_b, gs=g)
    rg = ((yq * ww.cuda().to(BF)[:, None]).float().sum(0).cpu() - ref).norm().item() / ref.norm().item()
    bad = f(hh.data_ptr(), A, W, ne, d_, i_, gu_b, o2.data_ptr(), sc.data_ptr(), 4, 48)
    ok &= rc == 0 and rel < 1e-2 and rg < 2e-2 and bad == -1
    print(f"random blobs, group {g}: CPU rel err vs fp32 reference {rel:.5f}, GPU kernel {rg:.5f}, bad group rc {bad}")
for th in (6, 12, 24):
    A = (ctypes.c_int64 * 8)(*[host.data_ptr() + e * EB for e in range(8, 16)])
    W = (ctypes.c_float * 8)(*([0.125] * 8))
    for _ in range(3):
        f(h.data_ptr(), A, W, 8, D, I, GU, out.data_ptr(), scratch.data_ptr(), th, G)
    t = time.perf_counter(); R = 50
    for r in range(R):
        A2 = (ctypes.c_int64 * 8)(*[host.data_ptr() + ((r * 8 + e) % (16 * n)) * EB for e in range(8)])
        f(h.data_ptr(), A2, W, 8, D, I, GU, out.data_ptr(), scratch.data_ptr(), th, G)
    dt = (time.perf_counter() - t) / R
    print(f"threads {th}: 8 experts in {dt * 1e3:.2f} ms = {8 * EB / dt / 1e9:.1f} GB/s")
print("PASS" if ok else "FAIL")
