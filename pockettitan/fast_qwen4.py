"""Batch-1 decoding of Qwen4-MoE (35B-A3B, text only) with the three-tier expert store of pockettitan/fast.py.

Differences from FastNext (numerics follow pockettitan/torch_qwen4.py, the reference):
- hyper-connections: the residual buffer x_d holds hc streams [hc * D] (so the saves of x_d at graph capture and in
  the runahead fork cover it); G1 also writes the stream weights inj_d that G2 uses to add the MoE output;
- PLE: step() hashes the last tokens, reads the n-gram rows from disk (NGram) into emb_d; the PLE layer's G1 shifts
  its conv state ple_s (undone at graph capture and after a fork);
- QSA indexer: only if max_ctx > budget + r - 1 (2051), below which it changes nothing and is not even loaded. Its
  buffers (raw keys ik, block keys bk) are rewritten identically at a given position, like the KV cache, so they
  need no undo;
- next-layer router guess: the router of layer i+1 on what layer i+1's own MoE mixer makes of the current streams.
Not supported: defer_cap (a late contribution would get another layer's stream weights).
"""
import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from pockettitan import fast, fused as fz
from pockettitan import torch_qwen4 as tq
from pockettitan.fast import qmv2, shape_cfg
from pockettitan.fast_next import FastNext, _delta_step
from pockettitan.pack_qwen4 import flat_json
from pockettitan.torch_model import BF


class FastQwen4(FastNext):
    batch_prefill = True  # layer-major prompt reading (_chunk below; E74 on the 80B, E84 here)
    act_hook, keep_hidden, router_log = None, False, None  # analysis hooks of _chunk (P-series)
    def __init__(self, path, *, max_ctx=2048, **kw):
        if kw.get("defer_cap"):
            raise NotImplementedError("defer_cap (inject-on-arrival) is not supported with hyper-connections")
        self.max_ctx = max_ctx  # _load_resident needs it
        with flat_json(fast):  # FastMoE reads config.json: lift text_config to the top level
            super().__init__(path, max_ctx=max_ctx, **kw)

    # ------------------------------------------------------------------ weights and state
    def _gate(self, get, mat, name):
        """Router: dense weights kept as they are (Qwen4); an MLX-quantized one (Flash-Next, 8-bit) is read by the
        Triton kernel in place, logits rounded to bf16 as in MLX's quantized matmul, then fp32 (dequantizing it at
        every call, ~100 times per token, or keeping 250 MB of fp32 copies in VRAM, would both cost more)."""
        try:
            get(name + ".scales")
        except KeyError:
            return tq.DenseGate(get(name + ".weight").to(self.dev))
        m = mat(name)
        return SimpleNamespace(mv=lambda x: m.mv(x).float())

    def _load_resident(self, get, mat):
        c, dev = self.cfg, self.dev
        tq.check_config(c)
        self.hc, self.lr = c["hc_count"], c["hc_lowrank"]
        self.rd = int(self.hd * c["partial_rotary_factor"])
        self.Hk, self.Hv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.Dk, self.Dv, self.Kc = c["linear_key_head_dim"], c["linear_value_head_dim"], c["linear_conv_kernel_dim"]
        self.key_dim, self.value_dim = self.Hk * self.Dk, self.Hv * self.Dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.gate_act = torch.sigmoid if c.get("output_gate_type") == "sigmoid" else F.silu
        self.ih, self.ihd, self.ir = c["indexer_n_heads"], c["indexer_head_dim"], c["indexer_compress_ratio"]
        self.iblocks = c["indexer_budget"] // self.ir
        self.qsa = self.max_ctx > self.iblocks * self.ir + self.ir - 1
        self.ple_at, self.dil = c["ple_layer_ids"][0] - 1, c["ngram_size"]
        self.ple_len = (c["ple_conv_kernel_size"] - 1) * self.dil
        self.ngram = tq.NGram(self.path, c)
        dv = lambda n: get(n).to(dev)
        mv = lambda n: mat(n).mv
        def hcon(n):
            rows = get(n + "input_mix_weight_down.scales").shape[0]
            want = self.lr + (0 if "hyper_connection_mixer" in n else self.hc)
            if rows != want:  # block_inject rows missing or extra (see pockettitan/convert_qwen4_exp.py)
                raise ValueError(f"{n}input_mix_weight_down: {rows} rows, expected {want}")
            Md, Mu = mat(n + "input_mix_weight_down"), mat(n + "input_mix_weight_up")
            return dict(n=dv(n + "hc_norm.weight").view(self.hc, self.D), down=Md.mv, up=Mu.mv,
                        T=dict(n=dv(n + "hc_norm.weight").view(self.hc, self.D), down=lambda x: self._mm(Md, x),
                               up=lambda x: self._mm(Mu, x)))  # T: the same mixer on [T, ...] rows
        self.embed, self.head = self._embed_table(mat), mat("lm_head")
        self.mixer = hcon("model.hyper_connection_mixer.")
        self.layers, nf, nl = [], 0, 0
        for i, kind in enumerate(c["layer_types"]):
            p = f"model.layers.{i}."
            full = kind in tq.FULL
            P = dict(full=full, hca=hcon(p + "attn_hyper_connection."), hcm=hcon(p + "mlp_hyper_connection."),
                     gate=self._gate(get, mat, p + "mlp.gate"), sgate=mat(p + "mlp.shared_expert_gate"),
                     sg=mat(p + "mlp.shared_expert.gate_proj"), su=mat(p + "mlp.shared_expert.up_proj"),
                     sd=mat(p + "mlp.shared_expert.down_proj"))
            if full:
                a = p + "self_attn."
                P.update(j=nf, q=mat(a + "q_proj"), k=mat(a + "k_proj"), v=mat(a + "v_proj"), o=mat(a + "o_proj"),
                         qn=dv(a + "q_norm.weight"), kn=dv(a + "k_norm.weight"))
                if self.qsa:
                    a += "indexer."
                    P["idx"] = dict(qk=mat(a + "index_qk_proj"), qn=dv(a + "q_layernorm.weight"),
                                    kn=dv(a + "k_layernorm.weight"))
                nf += 1
            else:
                a = p + "linear_attn."
                P.update(j=nl, qkv=mat(a + "in_proj_qkv"), z=mat(a + "in_proj_z"), b=mat(a + "in_proj_b"),
                         a=mat(a + "in_proj_a"), out=mat(a + "out_proj"), conv=tq.conv_weight(dv(a + "conv1d.weight")),
                         A=-dv(a + "A_log").float().exp(), dt=dv(a + "dt_bias").float(), gn=dv(a + "norm.weight"))
                nl += 1
            if i == self.ple_at:
                a = p + "ple."
                nw = lambda n: dv(a + n + ".weight").view(self.hc, self.D)
                Mk, Mv = mat(a + "key_proj"), mat(a + "value_proj")
                P["ple"] = dict(key=Mk.mv, value=Mv.mv, nk=nw("norm_key"), nq=nw("norm_query"), nc=nw("norm_conv"),
                                conv=tq.conv_weight(dv(a + "conv1d.weight")),
                                Tkey=lambda x: self._mm(Mk, x), Tvalue=lambda x: self._mm(Mv, x))
            self.layers.append(P)
        self.nfull, self.nlin = nf, nl
        self.inv_freq = (c["rope_theta"] ** (-torch.arange(0, self.rd, 2, dtype=torch.float32) / self.rd)).to(dev)

    def _alloc_state(self, max_ctx):
        super()._alloc_state(max_ctx)
        dev, C = self.dev, self.hc * self.D
        self.x_d = torch.zeros(C, dtype=BF, device=dev)
        self.inj_d = torch.zeros(self.hc, dtype=BF, device=dev)
        self.emb_d = torch.zeros(self.cfg["ple_embed_dim"], dtype=BF, device=dev)
        self.ple_s = torch.zeros(self.ple_len, C, dtype=BF, device=dev)
        self.hist = [self.ngram.eos] * (self.ngram.n - 1)
        if self.qsa:
            nb = -(-max_ctx // self.ir)
            self.ik = torch.zeros(self.nfull, nb * self.ir, self.ihd, dtype=BF, device=dev)
            self.bk = torch.zeros(self.nfull, nb, self.ihd, dtype=BF, device=dev)
            self.rr = torch.arange(self.ir, device=dev)

    def reset(self):
        super().reset()
        self.ple_s.zero_()
        self.hist = [self.ngram.eos] * (self.ngram.n - 1)

    def _state(self):
        return super()._state() + [self.ple_s, self.inj_d]

    def snapshot(self):
        return dict(super().snapshot(), hist=list(self.hist))

    def restore(self, snap):
        super().restore(snap)
        self.hist = list(snap["hist"])

    def _prefix(self, n):
        d = super()._prefix(n)
        if self.qsa:  # the indexer's keys: per token, and per block of ir tokens
            d.update(ik=self.ik[:, :n].cpu(), bk=self.bk[:, :-(-n // self.ir)].cpu())
        return d

    def _load_prefix(self, d):
        super()._load_prefix(d)
        if self.qsa:
            self.ik[:, :d["pos"]].copy_(d["ik"])
            self.bk[:, :d["bk"].shape[1]].copy_(d["bk"])

    def prefix_bytes(self, n):
        extra = (self.ik[:, :1].numel() * n + self.bk[:, :1].numel() * -(-n // self.ir)) * 2 if self.qsa else 0
        return super().prefix_bytes(n) + extra

    def close(self):
        super().close()
        self.ngram.close()

    def _snap_states(self, layers):
        out = super()._snap_states(layers) + [(self.inj_d, self.inj_d.clone())]
        if self.ple_at in layers:
            out.append((self.ple_s, self.ple_s.clone()))
        return out

    def _graph(self, key, fn):
        if self.use_graphs and key not in self.graphs:  # capturing runs fn once: undo its PLE conv shift too
            sv = self.ple_s.clone()
            r = super()._graph(key, fn)
            self.ple_s.copy_(sv)
            return r
        return super()._graph(key, fn)

    @torch.no_grad()
    def step(self, tok):
        t = int(self.tok_d) if tok is None else int(tok)
        hist = self.hist + [t]
        self.emb_d.copy_(self.ngram.rows(self.ngram.ids(torch.tensor([hist])))[0, 0])
        h = super().step(tok)
        self.hist = hist[1:]
        return h

    # ------------------------------------------------------------------ blocks (one token)
    def _ple(self, P, H):
        v, vn = tq.ple_gate(H, self.emb_d, P, self.eps)
        xin = torch.cat([self.ple_s, vn[None]])
        self.ple_s.copy_(xin[1:])
        return v + tq.silu_conv(xin, P["conv"], self.dil)[0]

    def _index(self, P, h, S):
        """QSA: store this token's index key; the positions it may attend to (bool [S]), or None for all."""
        X, j, r = P["idx"], P["j"], self.ir
        qk = X["qk"].mv(h)
        self.ik[j].index_copy_(0, self.pos_d, qk[None, self.ih * self.ihd:])
        blk = self.pos_d // r
        kb = fz.norm(self.ik[j].index_select(0, blk * r + self.rr).float().mean(0).to(BF), X["kn"], self.eps)
        kb = self._rope_at(kb[None], *fz.rope_angles(blk * r, self.inv_freq))
        self.bk[j].index_copy_(0, blk, kb)  # rewritten until the block is complete; masked until then
        nb = -(-S // r)
        if nb <= self.iblocks:
            return None
        q = self._prope(fz.norm(qk[:self.ih * self.ihd].view(self.ih, -1), X["qn"], self.eps))
        scores = (q.float() @ self.bk[j, :nb].float().T).relu().sum(0) / math.sqrt(self.ihd)
        done = (self.pos_d + 1) // r
        m = tq.qsa_blocks(scores, done, self.iblocks).repeat_interleave(r)[:S]
        return m | ((self.ar[:S] >= done * r) & (self.ar[:S] <= self.pos_d))

    def _rope_at(self, x, c, s):
        xf, h = x.float(), self.rd // 2
        x1, x2 = xf[..., :h], xf[..., h:self.rd]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, xf[..., self.rd:]], -1).to(BF)

    def _full_attn(self, P, h, S):
        allowed = self._index(P, h, S) if self.qsa else None
        if allowed is None:
            return super()._full_attn(P, h, S)
        ar, self.ar = self.ar, torch.where(allowed, 0, self.max_ctx)  # attend() masks positions with ar > pos
        try:
            return super()._full_attn(P, h, S)
        finally:
            self.ar = ar

    def _lin_attn(self, P, h):
        r, j = self.Hv // self.Hk, P["j"]
        xin = torch.cat([self.conv_s[j], P["qkv"].mv(h)[None]], 0)
        self.conv_s[j].copy_(xin[1:])
        co = tq.silu_conv(xin, P["conv"], 1)[0].float()
        q, k, v = torch.split(co, [self.key_dim, self.key_dim, self.value_dim])
        q = q.view(self.Hk, self.Dk).repeat_interleave(r, 0)
        k = k.view(self.Hk, self.Dk).repeat_interleave(r, 0)
        v = v.view(self.Hv, self.Dv)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * self.Dk ** -0.5
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(P["b"].mv(h).float())
        gd = (P["A"] * F.softplus(P["a"].mv(h).float() + P["dt"])).exp()
        out = torch.empty(self.Hv, self.Dv, dtype=torch.float32, device=self.dev)
        _delta_step[(self.Hv, self.Dv // 32)](self.rec_s[j], q.contiguous(), k.contiguous(), v.contiguous(),
                                              gd.contiguous(), beta.contiguous(), out, DK=self.Dk, DV=self.Dv, BV=32)
        o = fz.norm(out.to(BF), P["gn"], self.eps)
        z = P["z"].mv(h).view(self.Hv, self.Dv)
        return P["out"].mv((o.float() * self.gate_act(z.float())).to(BF).reshape(-1))

    # ------------------------------------------------------------------ prompt, layer by layer (E84)
    def _mixT(self, H, G):
        return tq.hc_mix(H, G["T"], self.lr, self.eps)

    def _pleT(self, P, H, ids):
        hist = self.hist + list(ids)
        emb = self.ngram.rows(self.ngram.ids(torch.tensor([hist])))[0].to(self.dev)  # [T, De]
        v, vn = tq.ple_gate(H, emb, dict(P, key=P["Tkey"], value=P["Tvalue"]), self.eps)
        xin = torch.cat([self.ple_s, vn])
        self.ple_s.copy_(xin[-self.ple_len:])
        return v + tq.silu_conv(xin, P["conv"], self.dil)

    def _qsa_T(self, P, h, p0, cos, sin):
        """Index keys of the chunk into ik / bk; the allowed-position mask [T, S] where QSA selects, else None."""
        X, j, r, T = P["idx"], P["j"], self.ir, h.shape[0]
        S = p0 + T
        qk = self._mm(X["qk"], h)
        self.ik[j, p0:S] = qk[:, self.ih * self.ihd:]
        b0, b1 = p0 // r, (S - 1) // r + 1
        blk = torch.arange(b0, b1, device=self.dev)
        kb = self.ik[j, b0 * r:b1 * r].float().view(b1 - b0, r, -1).mean(1).to(BF)
        c, s_ = fz.rope_angles(blk * r, self.inv_freq)
        self.bk[j, b0:b1] = self._rope_at(fz._rms(kb, X["kn"], self.eps), c, s_)
        pos = torch.arange(p0, S, device=self.dev)
        if -(-S // r) <= self.iblocks:
            return None
        q = self._prope_T(fz._rms(qk[:, :self.ih * self.ihd].view(T, self.ih, -1), X["qn"], self.eps), cos, sin)
        nb = -(-S // r)
        scores = torch.einsum("thd,bd->tb", q.float(), self.bk[j, :nb].float()).relu() / math.sqrt(self.ihd)
        done = ((pos + 1) // r)[:, None]
        m = tq.qsa_blocks(scores, done, self.iblocks).repeat_interleave(r, -1)[:, :S]
        col = torch.arange(S, device=self.dev)
        m = m | ((col >= done * r) & (col <= pos[:, None]))
        small = (pos + 1 + r - 1) // r <= self.iblocks  # queries whose own context is still short: plain causal
        return torch.where(small[:, None], col <= pos[:, None], m)

    def _full_attn_T(self, P, h, p0, cos, sin):
        allowed = self._qsa_T(P, h, p0, cos, sin) if self.qsa else None
        if allowed is None:
            return super()._full_attn_T(P, h, p0, cos, sin)
        T = h.shape[0]
        qg = self._mm(P["q"], h).view(T, self.H, 2 * self.hd)
        q, gate = qg[..., :self.hd], qg[..., self.hd:].reshape(T, -1)
        q = self._prope_T(fz._rms(q, P["qn"], self.eps), cos, sin)
        k = self._prope_T(fz._rms(self._mm(P["k"], h).view(T, self.KV, self.hd), P["kn"], self.eps), cos, sin)
        v = self._mm(P["v"], h).view(T, self.KV, self.hd)
        j, S = P["j"], p0 + T
        self.kc[j, :, p0:S] = k.transpose(0, 1)
        self.vc[j, :, p0:S] = v.transpose(0, 1)
        K, V = self.kc[j, :, :S].float(), self.vc[j, :, :S].float()
        o = torch.empty(T, self.H * self.hd, dtype=BF, device=self.dev)
        qb = max(1, (64 << 20) // (self.H * S * 4))
        for r in range(0, T, qb):
            qq = q[r:r + qb].float().view(-1, self.KV, self.H // self.KV, self.hd)
            att = torch.einsum("tkgd,ksd->tkgs", qq, K) * self.hd ** -0.5
            att.masked_fill_(~allowed[r:r + qb, None, None, :], float("-inf"))
            o[r:r + qb] = torch.einsum("tkgs,ksd->tkgd", torch.softmax(att, -1), V).to(BF).reshape(qq.shape[0], -1)
        o = (o.float() * torch.sigmoid(gate.float())).to(BF)
        return self._mm(P["o"], o)

    def _lin_attn_T(self, P, h):
        T, r, j = h.shape[0], self.Hv // self.Hk, P["j"]
        xin = torch.cat([self.conv_s[j], self._mm(P["qkv"], h)], 0)
        self.conv_s[j].copy_(xin[T:])
        co = tq.silu_conv(xin, P["conv"], 1).float()
        q, k, v = torch.split(co, [self.key_dim, self.key_dim, self.value_dim], -1)
        q = q.reshape(T, self.Hk, self.Dk).repeat_interleave(r, 1)
        k = k.reshape(T, self.Hk, self.Dk).repeat_interleave(r, 1)
        v = v.reshape(T, self.Hv, self.Dv).contiguous()
        q = (q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * self.Dk ** -0.5).contiguous()
        k = (k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)).contiguous()
        beta = torch.sigmoid(self._mm(P["b"], h).float()).contiguous()
        gd = (P["A"] * F.softplus(self._mm(P["a"], h).float() + P["dt"])).exp().contiguous()
        out = torch.empty(T, self.Hv, self.Dv, dtype=torch.float32, device=self.dev)
        st, grid = self.rec_s[j], (self.Hv, self.Dv // 32)
        for t in range(T):  # the recurrence, token by token, with the decode kernel
            _delta_step[grid](st, q[t], k[t], v[t], gd[t], beta[t], out[t], DK=self.Dk, DV=self.Dv, BV=32)
        o = fz.norm(out.to(BF), P["gn"], self.eps)
        z = self._mm(P["z"], h).view(T, self.Hv, self.Dv)
        return self._mm(P["out"], (o.float() * self.gate_act(z.float())).to(BF).reshape(T, -1))

    @torch.no_grad()
    def _chunk(self, ids):
        """FastNext._chunk with the streams, the n-gram term and QSA (exact; routing goes to route_log)."""
        T, p0 = len(ids), self.pos
        assert p0 + T < self.max_ctx, "context full"
        assert not self.restrict, "restricted routing is decode-only"
        dev = self.dev
        H = self.embed.rows(torch.tensor(ids, device=dev)).repeat(1, self.hc)
        cos, sin = fz.rope_angles(torch.arange(p0, p0 + T, device=dev), self.inv_freq)
        R = torch.zeros(T, self.L, 3, self.k, dtype=torch.long)
        for i, P in enumerate(self.layers):
            if "ple" in P:
                H = H + self._pleT(P["ple"], H, ids)
            h, inj = self._mixT(H, P["hca"])
            a = self._full_attn_T(P, h, p0, cos, sin) if P["full"] else self._lin_attn_T(P, h)
            H = tq.hc_inject(H, a, inj)
            h2, inj = self._mixT(H, P["hcm"])
            sh = self._mm(P["sd"], F.silu(self._mm(P["sg"], h2)) * self._mm(P["su"], h2))
            y = torch.sigmoid(self._mm(P["sgate"], h2).float()) * sh.float()
            g = torch.softmax(P["gate"].mv(h2).float(), -1)
            if self.router_log is not None:  # analysis only: full router probabilities [T, E] per layer
                self.router_log.setdefault(i, []).append(g.half().cpu())
            sc, inds = torch.topk(g, self.k, dim=-1)
            sc = sc / sc.sum(-1, keepdim=True)
            w = sc.to(BF)
            inA = torch.zeros(self.E, dtype=torch.bool)
            for e, blob in self._expert_blobs(i, torch.unique(inds).tolist()):
                inA[e] = self.loc.get((i, e), (None,))[0] == "A"
                rows, slot = torch.nonzero(inds == e, as_tuple=True)
                W = self._expert_weights(blob)
                gu = (h2[rows].float() @ W[0].T).to(BF)
                act = F.silu(gu[:, :self.I]) * gu[:, self.I:]
                r = None
                if self.act_hook is not None:  # analysis only (P-series): may return a new act, or ("out", output)
                    r = self.act_hook(i, e, act, W, rows=rows, x=h2[rows], w=w[rows, slot], pos=self.pos)
                    if not isinstance(r, tuple):
                        act, r = r, None
                out = r[1].to(BF) if r is not None else (act.float() @ W[1].T).to(BF)
                y.index_add_(0, rows, (out * w[rows, slot, None]).float())
            H = tq.hc_inject(H, y.to(BF), inj)
            ic = inds.cpu()
            R[:, i, 0] = ic
            R[:, i, 1] = inA[ic].long()
        if self.keep_hidden:  # analysis only: final hidden state of every chunk position
            self.hidden_T = self._mixT(H, self.mixer)[0]
        self.hist = (self.hist + list(ids))[-(self.ngram.n - 1):]
        self.pos += T
        self.route_log.extend(R.unbind(0))
        self.update_cache()

    # ------------------------------------------------------------------ graphs
    def _mix(self, H, G):
        return tq.hc_mix(H, G, self.lr, self.eps)

    def _g1(self, i, S):
        P, last = self.layers[i], i + 1 == self.L

        def run():
            if i == 0:
                self.x_d.copy_(self._emb().repeat(self.hc))
                c, s_ = fz.rope_angles(self.pos_d, self.inv_freq)
                self.cos_d.copy_(c)
                self.sin_d.copy_(s_)
            H = self.x_d
            if "ple" in P:
                H = H + self._ple(P["ple"], H)
            h, inj = self._mix(H, P["hca"])
            H = tq.hc_inject(H, self._full_attn(P, h, S) if P["full"] else self._lin_attn(P, h), inj)
            h2, inj = self._mix(H, P["hcm"])
            self.x_d.copy_(H)
            self.h_d.copy_(h2)
            self.inj_d.copy_(inj)
            sh = P["sd"].mv((F.silu(P["sg"].mv(h2)) * P["su"].mv(h2)))
            self.extra_d.copy_(torch.sigmoid(P["sgate"].mv(h2).float()) * sh.float())
            lg = P["gate"].mv(h2)
            inds, sc = self._topk(lg, self.k, self.allowed[i] if self.restrict else None)
            self.inds_d.copy_(inds)
            self.sc_d.copy_(sc)
            if self.sub_ranks:
                self._spares(lg)
            if self.cpu:
                self.h_h.copy_(h2, non_blocking=True)
                self.sc_h.copy_(sc, non_blocking=True)
            if last:
                self.route_h[i, :self.k].copy_(inds, non_blocking=True)
                return
            gs, ws = [inds], []
            for dd in range(1, self.look + 1):  # guesses: layer i+dd's mixer and router on the current streams
                if i + dd < self.L:
                    Pd = self.layers[i + dd]
                    g, w = self._topk(Pd["gate"].mv(self._mix(H, Pd["hcm"])[0]), self.k)
                else:
                    g, w = inds, torch.zeros_like(sc)  # past the last layer: weight 0, never fetched
                gs.append(g)
                ws.append(w)
            self.route_h[i].copy_(torch.cat(gs), non_blocking=True)
            self.gsc_h[i].copy_(torch.cat(ws), non_blocking=True)
        return run

    def _add_moe(self, i, y):
        """Add the MoE output y (fp32 [D]) to the streams; after the last layer, the final hidden state."""
        x = tq.hc_inject(self.x_d, y.to(BF), self.inj_d)
        self.x_d.copy_(x)
        if i == self.L - 1:
            self.hN_d.copy_(self._mix(x, self.mixer)[0])

    def _g2(self, i):  # FastMoE._g2 with _add_moe
        def run():
            self.table[i].copy_(self.tab_h[i], non_blocking=True)
            inds, sc, h = self.inds_d, self.sc_d, self.h_d
            addr = self.table[i, inds]
            inA = (addr >= self.A0) & (addr < self.A1)
            drop = self.zero_drop if self.tau is None else torch.where((sc < self.tau) & ~inA, 2, 0).to(torch.int32)
            gu = qmv2(h, addr, 2 * self.I, self.D, 4, drop, gs=self.EG, **shape_cfg(2 * self.I, self.D, 4, "gate_up"))
            y = qmv2(fz.swiglu(gu, self.I), addr, self.D, self.I, 4, drop, aoff=self.GU, gs=self.EG,
                     **shape_cfg(self.D, self.I, 4, "down"))
            self._add_moe(i, fz.weighted_sum(y, sc) + self.extra_d)
            self.rbuf[i].copy_(torch.stack([inds, inA.long(), drop.long()]))
        return run

    def _g2b(self, i):
        def run():
            self.y_d.copy_(self.y_h, non_blocking=True)
            self._add_moe(i, self.ya_d + self.y_d)
        return run


def make_engine(path, **kw):
    """fast_next.make_engine plus Qwen4."""
    import json
    from pathlib import Path
    from pockettitan.fast_next import make_engine as base
    mt = json.load(open(Path(path) / "config.json"))["model_type"]
    return FastQwen4(path, **kw) if mt == "qwen4_moe" else base(path, **kw)
