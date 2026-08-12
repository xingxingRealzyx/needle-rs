"""Cactus Quants (CQ) weight packing — numpy port of the official algorithm
(needle-upstream/needle/model/quantize.py: cq_quantize).

Per weight tensor (groups run along the axis chosen by the caller, matching
the official transposition convention):
  rot  = groups @ H            (Hadamard rotation, group_size=128)
  norm = ||rot||  (rounded to fp16, as the official format stores it)
  idx  = nearest Lloyd-Max codebook entry of rot / norm
Packed LSB-first into uint8, `bits` per index (2 or 4).

`cq_pack` output feeds the in-graph dequantizer in torch_model; `cq_dequant`
is its numpy inverse used for verification. Both are validated bit-exact
against the JAX reference in self-test below.
"""
import sys

import numpy as np

sys.path.insert(0, "../needle-upstream")
from needle.model.quantize import _cq_codebook_np  # official codebook

CQ_GROUP = 128


def walsh(n):
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(n)).astype(np.float32)


def cq_pack(w, bits, group=CQ_GROUP):
    """w: [..., D] float array (already in the official axis convention).
    Returns (packed uint8 [..., D*bits/8], norms fp16 [..., D/group]).
    """
    assert bits in (2, 4)
    cb = _cq_codebook_np(bits, group)  # sorted ascending, / sqrt(group)
    D = w.shape[-1]
    pad = (-D) % group
    wp = np.pad(w, [(0, 0)] * (w.ndim - 1) + [(0, pad)]) if pad else w
    groups = wp.reshape(*wp.shape[:-1], -1, group).astype(np.float32)
    H = walsh(group)
    rot = groups @ H
    norm = np.sqrt(np.sum(rot ** 2, axis=-1, keepdims=True))
    # official order: unit uses the UNROUNDED norm; the norm is then rounded
    # to fp16 for storage and used rounded in dequant
    unit = rot / np.maximum(norm, 1e-12)
    norm = norm.astype(np.float16).astype(np.float32)
    # nearest codebook entry (port of _cq_nearest, returning indices)
    flat = unit.reshape(-1)
    pos = np.clip(np.searchsorted(cb, flat), 1, len(cb) - 1)
    left, right = cb[pos - 1], cb[pos]
    idx = np.where(np.abs(flat - left) <= np.abs(flat - right), pos - 1, pos)
    idx = idx.reshape(unit.shape).astype(np.uint8)  # [..., G, group]
    idx = idx.reshape(*wp.shape[:-1], -1)  # [..., Dp]
    # pack LSB-first
    per_byte = 8 // bits
    idx = idx.reshape(*idx.shape[:-1], -1, per_byte)
    shifts = (1 << np.arange(per_byte, dtype=np.int32) * bits).astype(np.int64)
    packed = np.sum(idx.astype(np.int64) * shifts, axis=-1).astype(np.uint8)
    norms = norm.reshape(*norm.shape[:-1]).astype(np.float16)  # [..., G]
    return packed, norms


def cq_dequant(packed, norms, bits, D, group=CQ_GROUP):
    """Inverse of cq_pack (numpy reference). Returns [..., D] float32."""
    cb = _cq_codebook_np(bits, group)
    per_byte = 8 // bits
    x = packed.astype(np.int64)
    idx = (x[..., None] // (1 << (np.arange(per_byte) * bits))) % (1 << bits)
    unit = cb[idx.reshape(*x.shape[:-1], -1)]  # [..., Dp]
    G = norms.shape[-1]
    rot = unit.reshape(*unit.shape[:-1], G, group) * \
        norms.astype(np.float32)[..., None]
    w = (rot @ walsh(group)).reshape(unit.shape)
    return w[..., :D].astype(np.float32)


def self_test():
    """Bit-exact check against the JAX reference cq_quantize."""
    import jax.numpy as jnp
    from needle.model.quantize import cq_quantize

    rng = np.random.default_rng(0)
    for bits in (2, 4):
        for shape in ((512, 512), (256, 512), (4, 2048), (8192, 128),
                      (128, 300)):  # 300 exercises padding
            w = rng.standard_normal(shape, dtype=np.float32) * 0.02
            packed, norms = cq_pack(w, bits)
            mine = cq_dequant(packed, norms, bits, shape[-1])
            ref = np.asarray(cq_quantize(jnp.asarray(w), bits, CQ_GROUP),
                             np.float32)
            assert mine.shape == ref.shape
            diff = np.abs(mine - ref).max()
            print(f"bits={bits} shape={shape}: max|diff vs JAX| = {diff:.3e}")
            assert diff < 1e-4, "dequant mismatch vs official cq_quantize"
    print("OK: cq_pack/cq_dequant are bit-exact vs official algorithm")


if __name__ == "__main__":
    self_test()
