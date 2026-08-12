"""PyTorch port of the Needle 2 Simple Attention Network forward pass.

Mirrors needle-upstream/needle/model/architecture.py (inference path: causal +
optional sliding-window mask, quant=False, no MTP / contrastive / confidence
heads). Engram n-gram hash indices are computed on the host and passed in as a
model input (exact uint32 arithmetic is awkward in ONNX runtimes).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cq import CQ_GROUP, cq_pack, walsh as _cq_walsh
from needle.model.quantize import _cq_codebook_np

ENGRAM_CONV_TAPS = 4
ENGRAM_SUB_DIM = 128
ENGRAM_SEED = 0x9E3779B9
ENGRAM_PRIME = 0x01000193
MASK32 = 0xFFFFFFFF


class Config:
    def __init__(self, **kw):
        self.vocab_size = kw.get("vocab_size", 8192)
        self.d_model = kw.get("d_model", 512)
        self.attn_dim = kw.get("attn_dim", 0) or self.d_model
        self.num_heads = kw.get("num_heads", 8)
        self.num_kv_heads = kw.get("num_kv_heads", 4)
        self.num_layers = kw.get("num_layers", 27)
        self.max_seq_len = kw.get("max_seq_len", 2048)
        self.rope_theta = kw.get("rope_theta", 100000.0)
        self.engram_orders = tuple(kw.get("engram_orders", (2, 3)))
        self.engram_heads = kw.get("engram_heads", 0) or max(
            1, self.d_model // (len(self.engram_orders) * ENGRAM_SUB_DIM))
        self.engram_slots = kw.get("engram_slots", 8192)
        self.engram_layers = tuple(kw.get("engram_layers", (2, 15)))
        self.mhc_lanes = kw.get("mhc_lanes", 4)
        self.kv_window = kw.get("kv_window", 0)

    @property
    def head_dim(self):
        return self.attn_dim // self.num_heads

    @property
    def num_tables(self):
        return len(self.engram_orders) * self.engram_heads


def engram_indices_np(tokens, orders, heads, slots):
    """tokens: int array [T] (or [B,T]). Returns int32 [..., num_tables].

    Exact port of architecture.engram_indices using wrapping uint32 math.
    """
    u = np.asarray(tokens, dtype=np.uint32)
    idx = []
    for oi, order in enumerate(orders):
        for h in range(heads):
            seed = np.uint32((ENGRAM_SEED * (oi * heads + h + 1)) & MASK32)
            acc = np.full_like(u, seed)
            for j in range(order):
                shifted = np.concatenate(
                    [np.zeros(u.shape[:-1] + (j,), np.uint32), u[..., :u.shape[-1] - j] if j else u],
                    axis=-1) if j else u
                acc = (acc ^ shifted) * np.uint32(ENGRAM_PRIME)  # uint32 wraps naturally
            acc = acc ^ (acc >> np.uint32(15))
            idx.append((acc % np.uint32(slots)).astype(np.int32))
    return np.stack(idx, axis=-1)


def _shift_right(x, offset):
    """Shift along the time axis, zero-padding the front.

    Time is axis 1 for [B, T] and axis 2 for [sites, B, T, C].
    """
    if offset == 0:
        return x
    tdim = 1 if x.dim() == 2 else 2
    pad = [0, 0] * (x.dim() - 1 - tdim) + [offset, 0]
    out = F.pad(x, pad)
    slc = [slice(None)] * x.dim()
    slc[tdim] = slice(0, x.shape[tdim])
    return out[tuple(slc)]


def _rms_unit(x, eps=1e-6):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)


def _walsh_matrix(n):
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return torch.from_numpy((H / np.sqrt(n)).astype(np.float32))


def _sinkhorn(logits, iters=20):
    log_K = logits
    for _ in range(iters):
        log_K = log_K - torch.logsumexp(log_K, dim=-1, keepdim=True)
        log_K = log_K - torch.logsumexp(log_K, dim=-2, keepdim=True)
    return torch.exp(log_K)


class NeedleModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        n, L, C = cfg.mhc_lanes, cfg.num_layers, cfg.d_model
        nC = n * C
        S = cfg.num_tables

        def p(*shape):
            return nn.Parameter(torch.zeros(*shape), requires_grad=False)

        self.embedding = p(cfg.vocab_size, C)
        # per-layer weights (stacked on axis 0 like the flax scan)
        self.norm_in = p(L, C)
        self.q_proj = p(L, C, cfg.attn_dim)
        self.k_proj = p(L, C, cfg.num_kv_heads * cfg.head_dim)
        self.v_proj = p(L, C, cfg.num_kv_heads * cfg.head_dim)
        self.q_norm = p(L, cfg.head_dim)
        self.k_norm = p(L, cfg.head_dim)
        self.gate_proj = p(L, C, cfg.attn_dim)
        self.out_proj = p(L, cfg.attn_dim, C)
        self.post_norm = p(L, cfg.attn_dim)
        self.attn_gate = p(L)
        self.pre_hada = p(L, C)
        self.hd1 = p(L, 1 << (C - 1).bit_length())
        self.hd2 = p(L, 1 << (C - 1).bit_length())
        self.hd3 = p(L, 1 << (C - 1).bit_length())
        # mHC hyper-connection weights
        self.mhc_phi_pre = p(L, nC, n)
        self.mhc_phi_post = p(L, nC, n)
        self.mhc_phi_res = p(L, nC, n * n)
        self.mhc_b_pre = p(L, n)
        self.mhc_b_post = p(L, n)
        self.mhc_b_res = p(L, n, n)
        self.mhc_a_pre = p(L)
        self.mhc_a_post = p(L)
        self.mhc_a_res = p(L)
        # engram sites
        self.eng_tables = p(len(cfg.engram_layers), S, cfg.engram_slots, C // S)
        self.eng_key_proj = p(len(cfg.engram_layers), C, C)
        self.eng_value_proj = p(len(cfg.engram_layers), C, C)
        self.eng_taps = p(len(cfg.engram_layers), ENGRAM_CONV_TAPS, C)
        self.final_norm = p(C)

        lane = torch.eye(n)[torch.arange(L) % n]
        self.register_buffer("pre_off", 8 * lane - 4, persistent=False)
        self.register_buffer("post_off", -4 * (1 - lane), persistent=False)
        self.register_buffer("walsh", _walsh_matrix(1 << (C - 1).bit_length()),
                             persistent=False)
        cos, sin = self._rope(cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # CQ (Cactus Quants) in-graph dequant state; populated by enable_cq()
        self._cq_meta = {}   # name -> (bits, transposed, last_dim)
        self._cq_cache = None
        self.register_buffer("cq_h", torch.from_numpy(_cq_walsh(CQ_GROUP)),
                             persistent=False)
        for b in (2, 4):
            cb = torch.from_numpy(_cq_codebook_np(b, CQ_GROUP))
            self.register_buffer(f"cq_cb{b}", cb, persistent=False)
            divs = torch.from_numpy(
                (1 << (np.arange(8 // b) * b)).astype(np.int32))
            self.register_buffer(f"cq_div{b}", divs, persistent=False)

    def _rope(self, seq_len):
        hd = self.cfg.head_dim
        freqs = 1.0 / (self.cfg.rope_theta **
                       (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        t = torch.arange(seq_len, dtype=torch.float32)
        angles = torch.outer(t, freqs)
        return torch.cos(angles), torch.sin(angles)

    # ---- CQ (Cactus Quants) in-graph dequant ----

    # name -> transposed convention (official: "kernel"/"mhc_phi" leaves are
    # quantized with groups along the reduction axis, i.e. transposed)
    CQ_LEAVES = {
        "embedding": False,
        "q_proj": True, "k_proj": True, "v_proj": True,
        "gate_proj": True, "out_proj": True,
        "mhc_phi_pre": True, "mhc_phi_post": True, "mhc_phi_res": True,
        "eng_tables": False, "eng_key_proj": True, "eng_value_proj": True,
    }

    def enable_cq(self, default_bits):
        """Pack the matmul weights with Cactus Quants and replace them with
        packed indices + fp16 norms; forward() dequantizes in-graph.

        Bit widths follow the official needle2 scheme: token embedding and
        mHC phi matrices at 4 bits, everything else at `default_bits`
        (4 -> the official default build, 2 -> the shipped needle2.cact).
        """
        for name, transposed in self.CQ_LEAVES.items():
            bits = default_bits
            if name == "embedding" or name.startswith("mhc_phi"):
                bits = 4
            p = getattr(self, name)
            w = p.detach().numpy()
            if transposed:
                w = np.swapaxes(w, -1, -2)
            packed, norms = cq_pack(w, bits)
            del self._parameters[name]
            self.register_buffer(name + "_packed", torch.from_numpy(packed))
            self.register_buffer(name + "_norms",
                                 torch.from_numpy(norms))  # fp16, as shipped
            self._cq_meta[name] = (bits, transposed, w.shape[-1])

    def _cq_dequant(self, name):
        bits, transposed, D = self._cq_meta[name]
        packed = getattr(self, name + "_packed").to(torch.int32)
        divs = getattr(self, f"cq_div{bits}")
        cb = getattr(self, f"cq_cb{bits}")
        idx = (packed.unsqueeze(-1) // divs) % (1 << bits)
        idx = idx.reshape(*packed.shape[:-1], -1)  # [..., Dp]
        unit = cb[idx]
        G = unit.shape[-1] // CQ_GROUP
        norms = getattr(self, name + "_norms").float()
        rot = unit.reshape(*unit.shape[:-1], G, CQ_GROUP) * norms.unsqueeze(-1)
        w = (rot @ self.cq_h).reshape(unit.shape)[..., :D]
        return w.transpose(-1, -2) if transposed else w

    def _w(self, name):
        """Weight accessor: fp32 parameter, or in-graph CQ dequant (cached
        per forward pass)."""
        if not self._cq_meta:
            return getattr(self, name)
        if self._cq_cache is None:
            self._cq_cache = {}
        if name not in self._cq_cache:
            self._cq_cache[name] = (self._cq_dequant(name)
                                    if name in self._cq_meta
                                    else getattr(self, name))
        return self._cq_cache[name]

    def _zcrms(self, x, scale, eps=1e-6):
        rms = torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        return (1.0 + scale) * x / rms

    def _apply_rope(self, x, T):
        # x: [B, H, T, hd]
        half = x.shape[-1] // 2
        cos = self.rope_cos[:T][None, None]
        sin = self.rope_sin[:T][None, None]
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def _engram_kv(self, engram_idx, T, valid=None):
        """engram_idx: [B, T, S] int64 -> (ek, ev) each [sites, B, T, C]

        valid: optional [B, T] float mask — 1 for positions whose token
        history is real (used by the decode-step sliding token window).
        Defaults to all-ones (full-sequence prefill, no padding).
        """
        cfg = self.cfg
        B = engram_idx.shape[0]
        S = cfg.num_tables
        dilation = max(cfg.engram_orders)
        # validity: position t has a complete n-gram of order o iff t >= o-1
        if valid is None:
            valid = torch.ones(B, T, device=engram_idx.device)
        ngram_ok = torch.stack(
            [_shift_right(valid, o - 1) for o in cfg.engram_orders
             for _ in range(cfg.engram_heads)], dim=-1)  # [B, T, S]
        tap_ok = torch.stack(
            [_shift_right(valid, j * dilation) for j in range(ENGRAM_CONV_TAPS)])  # [4, B, T]
        # gather-friendly table fetch: out[s, b, t, tab] = tables[s, tab, idx[b,t,tab]]
        eng_tables = self._w("eng_tables")
        sites = len(cfg.engram_layers)
        slots, sub = eng_tables.shape[2], eng_tables.shape[3]
        R = sites * S
        tab_flat = eng_tables.reshape(R, slots, sub)
        g = engram_idx.long().reshape(B * T, S).t()  # [S, B*T]
        gi = g.unsqueeze(0).expand(sites, S, B * T).reshape(R, B * T)
        fetched = torch.gather(tab_flat, 1, gi[..., None].expand(R, B * T, sub))
        fetched = fetched.reshape(sites, S, B, T, sub).permute(0, 2, 3, 1, 4)
        fetched = fetched * ngram_ok[None, ..., None]
        e = fetched.reshape(sites, B, T, S * sub)
        k = torch.einsum("sbtg,sgD->sbtD", e, self._w("eng_key_proj"))
        v = torch.einsum("sbtg,sgD->sbtD", e, self._w("eng_value_proj"))
        tv = torch.zeros_like(v)
        for j in range(ENGRAM_CONV_TAPS):
            tv = tv + self.eng_taps[:, j][:, None, None] * _shift_right(
                v, j * dilation) * tap_ok[j][None, ..., None]
        return k, tv

    def _attention(self, h, i, T):
        cfg = self.cfg
        B = h.shape[0]
        H, KV, hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        q = (h @ self._w("q_proj")[i]).reshape(B, T, H, hd).transpose(1, 2)
        k = (h @ self._w("k_proj")[i]).reshape(B, T, KV, hd).transpose(1, 2)
        v = (h @ self._w("v_proj")[i]).reshape(B, T, KV, hd).transpose(1, 2)
        q = self._zcrms(q, self.q_norm[i])
        k = self._zcrms(k, self.k_norm[i])
        q = self._apply_rope(q, T)
        k = self._apply_rope(k, T)
        reps = H // KV
        if reps > 1:
            k = k.repeat_interleave(reps, dim=1)
            v = v.repeat_interleave(reps, dim=1)
        aw = q @ k.transpose(-1, -2) / math.sqrt(hd)
        # causal + sliding-window mask, computed dynamically from T
        pos = torch.arange(T, device=h.device)
        allow = pos[:, None] >= pos[None, :]
        if cfg.kv_window:
            allow = allow & ((pos[:, None] - pos[None, :]) < cfg.kv_window)
        aw = aw.masked_fill(~allow, torch.finfo(torch.float32).min)
        aw = F.softmax(aw, dim=-1)
        out = (aw @ v).transpose(1, 2).reshape(B, T, cfg.attn_dim)
        out = out * torch.sigmoid(h @ self._w("gate_proj")[i])
        return out @ self._w("out_proj")[i]

    def _hadamard(self, h, i):
        C = self.cfg.d_model
        n = self.walsh.shape[0]
        z = h
        if n > C:
            z = F.pad(z, (0, n - C))
        z = (self.hd1[i] * z) @ self.walsh
        z = F.silu(self.hd2[i] * z) @ self.walsh
        return (self.hd3[i] * z)[..., :C]

    def _block(self, bx, i, T):
        skip = bx
        h = self._zcrms(bx, self.norm_in[i])
        attn = self._attention(h, i, T)
        attn = self._zcrms(attn, self.post_norm[i])
        x = skip + torch.sigmoid(self.attn_gate[i]) * attn
        skip = x
        h = self._zcrms(x, self.pre_hada[i])
        return skip + self._hadamard(h, i)

    def forward(self, tokens, engram_idx):
        """tokens: [B, T] int64; engram_idx: [B, T, S] int64 -> logits [B, T, V]"""
        cfg = self.cfg
        B, T = tokens.shape
        n, C = cfg.mhc_lanes, cfg.d_model
        self._cq_cache = None  # fresh dequant cache per forward pass
        emb = self._w("embedding")
        x = emb[tokens] * math.sqrt(C)
        ekv = self._engram_kv(engram_idx, T) if cfg.engram_layers else None
        x = x[:, :, None, :].expand(B, T, n, C).contiguous()
        site_of = {layer: s for s, layer in enumerate(cfg.engram_layers)}
        for i in range(cfg.num_layers):
            xf = x.float()
            nx = _rms_unit(xf.reshape(B, T, n * C))
            hpre = torch.sigmoid(self.mhc_a_pre[i] * (nx @ self._w("mhc_phi_pre")[i])
                                 + self.mhc_b_pre[i] + self.pre_off[i])
            u = torch.einsum("btn,btnc->btc", hpre, xf)
            bx = u
            if ekv is not None and i in site_of:
                ek, ev = ekv
                s = site_of[i]
                alpha = torch.sigmoid(
                    (_rms_unit(u) * _rms_unit(ek[s])).sum(-1) / math.sqrt(C))
                bx = u + alpha[..., None] * ev[s]
            y = self._block(bx, i, T) - u
            hpost = 2 * torch.sigmoid(
                self.mhc_a_post[i] * (nx @ self._w("mhc_phi_post")[i])
                + self.mhc_b_post[i] + self.post_off[i])
            res = nx @ self._w("mhc_phi_res")[i]
            hres = _sinkhorn(self.mhc_a_res[i] * res.reshape(B, T, n, n)
                             + self.mhc_b_res[i])
            x = (torch.einsum("btij,btjc->btic", hres, xf)
                 + hpost[..., None] * y[:, :, None, :])
        x = x.mean(dim=2)
        x = self._zcrms(x, self.final_norm)
        return x @ emb.t()

    # ---- KV-cache dual-graph path (prefill / decode step) ----

    def _attn_qkv(self, h, i, pos0, T):
        """Project + norm + rope at positions pos0..pos0+T-1.
        Returns q [B,H,T,hd], k/v [B,KV,T,hd]."""
        cfg = self.cfg
        B = h.shape[0]
        H, KV, hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        q = (h @ self._w("q_proj")[i]).reshape(B, T, H, hd).transpose(1, 2)
        k = (h @ self._w("k_proj")[i]).reshape(B, T, KV, hd).transpose(1, 2)
        v = (h @ self._w("v_proj")[i]).reshape(B, T, KV, hd).transpose(1, 2)
        q = self._zcrms(q, self.q_norm[i])
        k = self._zcrms(k, self.k_norm[i])
        half = hd // 2
        pos = torch.arange(pos0, pos0 + T, device=h.device)
        cos = self.rope_cos.index_select(0, pos)[None, None]
        sin = self.rope_sin.index_select(0, pos)[None, None]

        def rope(x):
            x1, x2 = x[..., :half], x[..., half:]
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

        return rope(q), rope(k), v

    def _attend(self, h, i, q, k_all, v_all, pos0, T):
        """Attention of q against the full cache k_all/v_all [B,KV,P,hd]
        with causal + sliding-window mask; gate + out_proj."""
        cfg = self.cfg
        B = h.shape[0]
        H, KV, hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        reps = H // KV
        if reps > 1:
            k_all = k_all.repeat_interleave(reps, dim=1)
            v_all = v_all.repeat_interleave(reps, dim=1)
        aw = q @ k_all.transpose(-1, -2) / math.sqrt(hd)  # [B,H,T,P]
        P = k_all.shape[2]
        qpos = torch.arange(pos0, pos0 + T, device=h.device)[:, None]
        kpos = torch.arange(P, device=h.device)[None, :]
        allow = kpos <= qpos
        if cfg.kv_window:
            allow = allow & ((qpos - kpos) < cfg.kv_window)
        aw = aw.masked_fill(~allow, torch.finfo(torch.float32).min)
        aw = F.softmax(aw, dim=-1)
        out = (aw @ v_all).transpose(1, 2).reshape(B, T, cfg.attn_dim)
        out = out * torch.sigmoid(h @ self._w("gate_proj")[i])
        return out @ self._w("out_proj")[i]

    def _block_kv(self, bx, i, pos0, T, past_k=None, past_v=None):
        """Block with KV cache. Returns (x, k_all, v_all)."""
        skip = bx
        h = self._zcrms(bx, self.norm_in[i])
        q, k, v = self._attn_qkv(h, i, pos0, T)
        if past_k is not None:
            k_all = torch.cat([past_k, k], dim=2)
            v_all = torch.cat([past_v, v], dim=2)
        else:
            k_all, v_all = k, v
        attn = self._attend(h, i, q, k_all, v_all, pos0, T)
        attn = self._zcrms(attn, self.post_norm[i])
        x = skip + torch.sigmoid(self.attn_gate[i]) * attn
        skip = x
        h = self._zcrms(x, self.pre_hada[i])
        return skip + self._hadamard(h, i), k_all, v_all

    def _stack_kv(self, x, ekv, block_fn):
        """The mHC layer loop shared by prefill and step.
        x: embedded [B,T,C]. Returns (hidden [B,T,C], present_k, present_v)
        with presents stacked [L,B,KV,P,hd]."""
        cfg = self.cfg
        B, T = x.shape[0], x.shape[1]
        n, C = cfg.mhc_lanes, cfg.d_model
        x = x[:, :, None, :].expand(B, T, n, C).contiguous()
        site_of = {layer: s for s, layer in enumerate(cfg.engram_layers)}
        pk, pv = [], []
        for i in range(cfg.num_layers):
            xf = x.float()
            nx = _rms_unit(xf.reshape(B, T, n * C))
            hpre = torch.sigmoid(self.mhc_a_pre[i] * (nx @ self._w("mhc_phi_pre")[i])
                                 + self.mhc_b_pre[i] + self.pre_off[i])
            u = torch.einsum("btn,btnc->btc", hpre, xf)
            bx = u
            if ekv is not None and i in site_of:
                ek, ev = ekv
                s = site_of[i]
                alpha = torch.sigmoid(
                    (_rms_unit(u) * _rms_unit(ek[s])).sum(-1) / math.sqrt(C))
                bx = u + alpha[..., None] * ev[s]
            y, k_all, v_all = block_fn(bx, i)
            y = y - u
            hpost = 2 * torch.sigmoid(
                self.mhc_a_post[i] * (nx @ self._w("mhc_phi_post")[i])
                + self.mhc_b_post[i] + self.post_off[i])
            res = nx @ self._w("mhc_phi_res")[i]
            hres = _sinkhorn(self.mhc_a_res[i] * res.reshape(B, T, n, n)
                             + self.mhc_b_res[i])
            x = (torch.einsum("btij,btjc->btic", hres, xf)
                 + hpost[..., None] * y[:, :, None, :])
            pk.append(k_all)
            pv.append(v_all)
        x = x.mean(dim=2)
        x = self._zcrms(x, self.final_norm)
        return x, torch.stack(pk), torch.stack(pv)

    def forward_prefill(self, tokens, engram_idx):
        """Full prompt. Returns (logits [B,T,V], present_k, present_v)."""
        cfg = self.cfg
        T = tokens.shape[1]
        self._cq_cache = None
        emb = self._w("embedding")
        x = emb[tokens] * math.sqrt(cfg.d_model)
        ekv = self._engram_kv(engram_idx, T) if cfg.engram_layers else None
        hidden, pk, pv = self._stack_kv(
            x, ekv, lambda bx, i: self._block_kv(bx, i, 0, T))
        return hidden @ emb.t(), pk, pv

    def forward_step(self, token, eng_idx_win, hist_valid, past_k, past_v):
        """One decode step. token [B,1] at position P = past length;
        eng_idx_win [B,W,S] and hist_valid [B,W] cover the last W tokens
        (engram n-gram + conv-tap history). past_* [L,B,KV,P,hd].
        Returns (logits [B,1,V], present_k, present_v)."""
        cfg = self.cfg
        P = past_k.shape[3]
        self._cq_cache = None
        emb = self._w("embedding")
        x = emb[token] * math.sqrt(cfg.d_model)
        ekv = None
        if cfg.engram_layers:
            ek, ev = self._engram_kv(eng_idx_win, eng_idx_win.shape[1],
                                     valid=hist_valid)
            ekv = (ek[:, :, -1:], ev[:, :, -1:])  # only the current position
        hidden, pk, pv = self._stack_kv(
            x, ekv, lambda bx, i: self._block_kv(bx, i, P, 1,
                                                 past_k[i], past_v[i]))
        return hidden @ emb.t(), pk, pv


def load_flax_params(pkl_path):
    """Load needle2.pkl -> (config, flat dict of np.float32 arrays)."""
    import pickle

    with open(pkl_path, "rb") as f:
        ckpt = pickle.load(f)
    assert ckpt.get("format_version") == 2, "expected format-v2 checkpoint"
    cfg = Config(**ckpt["config"])

    def flatten(tree, prefix=""):
        out = {}
        for k, v in tree.items():
            name = f"{prefix}/{k}" if prefix else k
            if isinstance(v, dict):
                out.update(flatten(v, name))
            else:
                out[name] = np.asarray(v, np.float32)
        return out

    return cfg, flatten(ckpt["params"])


def load_model(pkl_path):
    cfg, flat = load_flax_params(pkl_path)
    model = NeedleModel(cfg)

    def t(name):
        return torch.from_numpy(np.ascontiguousarray(flat[name]))

    with torch.no_grad():
        model.embedding.copy_(t("embedding/embedding"))
        b = "stack/layers/block"
        sa = f"{b}/self_attn"
        model.norm_in.copy_(t(f"{b}/ZCRMSNorm_0/scale"))
        model.q_proj.copy_(t(f"{sa}/q_proj/kernel"))
        model.k_proj.copy_(t(f"{sa}/k_proj/kernel"))
        model.v_proj.copy_(t(f"{sa}/v_proj/kernel"))
        model.q_norm.copy_(t(f"{sa}/q_norm/scale"))
        model.k_norm.copy_(t(f"{sa}/k_norm/scale"))
        model.gate_proj.copy_(t(f"{sa}/gate_proj/kernel"))
        model.out_proj.copy_(t(f"{sa}/out_proj/kernel"))
        model.post_norm.copy_(t(f"{b}/post_attn_norm/scale"))
        model.attn_gate.copy_(t(f"{b}/attn_gate"))
        model.pre_hada.copy_(t(f"{b}/pre_hada_norm/scale"))
        model.hd1.copy_(t(f"{b}/hadamard_mlp/d1"))
        model.hd2.copy_(t(f"{b}/hadamard_mlp/d2"))
        model.hd3.copy_(t(f"{b}/hadamard_mlp/d3"))
        st = "stack"
        for name in ("mhc_phi_pre", "mhc_phi_post", "mhc_phi_res", "mhc_b_pre",
                     "mhc_b_post", "mhc_b_res", "mhc_a_pre", "mhc_a_post",
                     "mhc_a_res"):
            getattr(model, name).copy_(t(f"{st}/{name}"))
        model.final_norm.copy_(t("stack/final_norm/scale"))
        for s in range(len(cfg.engram_layers)):
            ep = f"engrams_{s}"
            model.eng_tables[s].copy_(t(f"{ep}/embedding"))
            model.eng_key_proj[s].copy_(t(f"{ep}/key_proj/kernel"))
            model.eng_value_proj[s].copy_(t(f"{ep}/value_proj/kernel"))
            model.eng_taps[s].copy_(t(f"{ep}/taps"))
    model.eval()
    return cfg, model
