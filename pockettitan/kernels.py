"""Fused dequantize + matrix-vector kernels (Triton) for batch-1 decoding on the MLX affine format.

A quantized matrix is one contiguous blob: codes [OUT, IN*BITS/32] uint32 (little-end first) | scales
[OUT, IN/G] bf16 | biases [OUT, IN/G] bf16. The kernel receives, for every item (e.g. each of the 8 routed
experts), a 64-bit BYTE ADDRESS of its blob. The address may point to GPU memory or to pinned host memory
(CUDA unified addressing: the kernel then reads the blob over PCIe, "zero-copy"), so a decode step needs no
host decision about where an expert is: a device-side address table is enough.

Numerics follow MLX quantized_matmul: weights s*q + b evaluated in fp32, fp32 accumulation, bf16 output.
Per item, DROP low bits of every 4-bit code can be cleared and rebuilt at the bucket midpoint
(q_hat = q_top + (2^DROP - 1)/2), with the bias b + s*beta rounded in bf16 exactly as Engine.msb_view does.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _qmv(X, xs, ADDR, aoff, DROP, Y, ys, OUT, IN,
         BITS: tl.constexpr, G: tl.constexpr, BO: tl.constexpr, BI: tl.constexpr):
    pid = tl.program_id(0)
    e = tl.program_id(1)
    PER: tl.constexpr = 32 // BITS
    raw = tl.load(ADDR + e)
    base = raw + aoff
    drop = tl.load(DROP + e)
    wp = base.to(tl.pointer_type(tl.int32))
    sp = (base + OUT * (IN // PER) * 4).to(tl.pointer_type(tl.bfloat16))
    bp = sp + OUT * (IN // G)
    code_mask = ((1 << BITS) - 1) - ((1 << drop) - 1)
    beta = ((1 << drop) - 1).to(tl.float32) * 0.5
    rows = pid * BO + tl.arange(0, BO)
    rmask = (rows < OUT) & (raw != 0)  # address 0: item skipped (output 0, no memory traffic)
    acc = tl.zeros([BO], dtype=tl.float32)
    shifts = tl.arange(0, PER) * BITS
    for k in range(0, IN, BI):
        # each code word is loaded once and unpacked in registers: [BO, BI/PER] -> [BO, BI/G, G]
        w = tl.load(wp + rows[:, None] * (IN // PER) + (k // PER + tl.arange(0, BI // PER))[None, :],
                    mask=rmask[:, None], other=0)
        q = (w[:, :, None] >> shifts[None, None, :]) & code_mask
        q = tl.reshape(q, [BO, BI // G, G]).to(tl.float32)
        x = tl.reshape(tl.load(X + e * xs + k + tl.arange(0, BI)).to(tl.float32), [BI // G, G])
        # sum_i (s q_i + b) x_i = s * sum_i q_i x_i + b * sum_i x_i  (one scale/bias load per group)
        dot = tl.sum(q * x[None, :, :], axis=2)
        xsum = tl.sum(x, axis=1)
        gi = rows[:, None] * (IN // G) + (k // G + tl.arange(0, BI // G))[None, :]
        s = tl.load(sp + gi, mask=rmask[:, None], other=0.0).to(tl.float32)
        b = tl.load(bp + gi, mask=rmask[:, None], other=0.0).to(tl.float32)
        b = (b + (s * beta).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        acc += tl.sum(dot * s + b * xsum[None, :], axis=1)
    tl.store(Y + e * ys + rows, acc.to(tl.bfloat16), mask=rmask)


def blob_bytes(out_f, in_f, bits, gs=64):
    return out_f * in_f * bits // 8 + 2 * out_f * (in_f // gs) * 2


def fit_bi(in_f, BI, bits):
    """Largest power-of-2 input block <= BI that divides in_f (the kernels have no tail mask: a block that runs past
    the row would read the next row's codes and inputs, silently; e.g. Flash-Next's 640 / 320 inputs)."""
    per = 32 // bits
    b = 1 << (min(BI, in_f).bit_length() - 1)
    while b > per and in_f % b:
        b //= 2
    if in_f % b or b < per:
        raise ValueError(f"no input block for in_f = {in_f}, {bits} bits")
    return b


def qmv(x, addr, out_f, in_f, bits=4, drop=None, aoff=0, gs=64, out=None, BO=32, BI=256, warps=4, stages=2):
    """x: [n, IN] bf16 (one input row per item) or [IN] (shared by all items); addr: int64 [n] device
    tensor of blob byte addresses; drop: int32 [n] (bits cleared per item) or None. Returns [n, OUT] bf16."""
    n = addr.numel()
    xs = 0 if x.dim() == 1 else x.stride(0)
    if drop is None:
        drop = torch.zeros(n, dtype=torch.int32, device=addr.device)
    if out is None:
        out = torch.empty(n, out_f, dtype=torch.bfloat16, device=addr.device)
    BI = fit_bi(in_f, BI, bits)
    _qmv[(triton.cdiv(out_f, BO), n)](x, xs, addr, aoff, drop, out, out.stride(0), out_f, in_f,
                                     BITS=bits, G=gs, BO=BO, BI=BI, num_warps=warps, num_stages=stages)
    return out


def pack_blob(words, scales, biases):
    """Contiguous uint8 blob from the three MLX tensors of one matrix (any device)."""
    return torch.cat([words.contiguous().view(torch.uint8).reshape(-1),
                      scales.contiguous().view(torch.uint8).reshape(-1),
                      biases.contiguous().view(torch.uint8).reshape(-1)])


@triton.jit
def _qmv2(X, xs, ADDR, aoff, DROP, Y, ys, OUT, IN,
          BITS: tl.constexpr, G: tl.constexpr, BO: tl.constexpr, BI: tl.constexpr):
    """Same contract as _qmv; no 3-D reshapes: the PER codes of each word are processed as PER strided
    slices, and scales/biases are gathered per word column (cached reloads of the same group)."""
    pid = tl.program_id(0)
    e = tl.program_id(1)
    PER: tl.constexpr = 32 // BITS
    NW: tl.constexpr = BI // PER
    raw = tl.load(ADDR + e)
    base = raw + aoff
    drop = tl.load(DROP + e)
    wp = base.to(tl.pointer_type(tl.int32))
    sp = (base + OUT * (IN // PER) * 4).to(tl.pointer_type(tl.bfloat16))
    bp = sp + OUT * (IN // G)
    code_mask = ((1 << BITS) - 1) - ((1 << drop) - 1)
    beta = ((1 << drop) - 1).to(tl.float32) * 0.5
    rows = pid * BO + tl.arange(0, BO)
    rmask = (rows < OUT) & (raw != 0)  # address 0: item skipped (output 0, no memory traffic)
    acc = tl.zeros([BO, NW], dtype=tl.float32)
    for k in range(0, IN, BI):
        c = k // PER + tl.arange(0, NW)                      # word columns
        w = tl.load(wp + rows[:, None] * (IN // PER) + c[None, :], mask=rmask[:, None], other=0)
        dot = tl.zeros([BO, NW], dtype=tl.float32)
        xsum = tl.zeros([NW], dtype=tl.float32)
        for j in tl.static_range(PER):
            xj = tl.load(X + e * xs + c * PER + j).to(tl.float32)
            qj = ((w >> (j * BITS)) & code_mask).to(tl.float32)
            dot += qj * xj[None, :]
            xsum += xj
        gi = rows[:, None] * (IN // G) + (c // (G // PER))[None, :]
        s = tl.load(sp + gi, mask=rmask[:, None], other=0.0).to(tl.float32)
        b = tl.load(bp + gi, mask=rmask[:, None], other=0.0).to(tl.float32)
        b = (b + (s * beta).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        acc += dot * s + b * xsum[None, :]
    tl.store(Y + e * ys + rows, tl.sum(acc, axis=1).to(tl.bfloat16), mask=rows < OUT)  # zeros if skipped


def qmv2(x, addr, out_f, in_f, bits=4, drop=None, aoff=0, gs=64, out=None, BO=32, BI=256, warps=4, stages=2):
    n = addr.numel()
    xs = 0 if x.dim() == 1 else x.stride(0)
    if drop is None:
        drop = torch.zeros(n, dtype=torch.int32, device=addr.device)
    if out is None:
        out = torch.empty(n, out_f, dtype=torch.bfloat16, device=addr.device)
    BI = fit_bi(in_f, BI, bits)
    _qmv2[(triton.cdiv(out_f, BO), n)](x, xs, addr, aoff, drop, out, out.stride(0), out_f, in_f,
                                      BITS=bits, G=gs, BO=BO, BI=BI, num_warps=warps, num_stages=stages)
    return out
