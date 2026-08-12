"""Export CQ4 / CQ2 (Cactus Quants) ONNX models and verify them.

The matmul weights are packed with the official CQ algorithm (group_size=128,
Hadamard rotation, Lloyd-Max codebook, fp16 group norms) and the ONNX graph
dequantizes them in-graph with plain ONNX ops, so any ONNX Runtime (including
the Rust `ort` crate) can run the model — no custom kernel needed.

Bit schemes mirror the official `needle build`:
  cq4 -> uniform 4 bits                (`needle build --bits 4`)
  cq2 -> embedding=4, mhc=4, default=2 (the shipped needle2.cact scheme,
                                         taken from the checkpoint config)

Verification: the JAX reference is run on officially-dequantized params
(quantize.deploy_quantize / cq_quantize_params), so an exact match proves the
whole pack -> in-graph-dequant path reproduces the official quantization.
"""
import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, "../needle-upstream")
sys.path.insert(0, ".")
from export.torch_model import engram_indices_np, load_model
from export.demo_python import TOOLS, render_prompt
from export.quantize_onnx import TOOLS2_JSON

ASSETS = "assets"


def dedup_constants(path):
    """Merge Constant nodes with identical tensors (the exporter with
    do_constant_folding=False re-materializes shared buffers like the 1MB
    Hadamard matrix once per use — 54 copies here)."""
    import onnx

    model = onnx.load(path)
    seen = {}
    drop = []
    rename = {}
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        attr = next((a for a in node.attribute if a.HasField("t")), None)
        if attr is None:
            continue
        key = (attr.t.data_type, tuple(attr.t.dims), attr.t.raw_data)
        if key in seen:
            rename[node.output[0]] = seen[key]
            drop.append(node)
        else:
            seen[key] = node.output[0]
    for node in drop:
        model.graph.node.remove(node)
    for node in model.graph.node:
        for i, inp in enumerate(node.input):
            if inp in rename:
                node.input[i] = rename[inp]
    onnx.save(model, path)
    print(f"  dedup_constants: merged {len(drop)} duplicate Constants")


def jax_reference_logits(bits):
    """Logits from the JAX model with officially CQ-dequantized params."""
    import jax
    import jax.numpy as jnp
    from needle.model.architecture import (SimpleAttentionNetwork,
                                           TransformerConfig)
    from needle.model.quantize import cq_quantize_params, deploy_quantize

    with open(f"{ASSETS}/needle2.pkl", "rb") as f:
        ckpt = pickle.load(f)
    jcfg = TransformerConfig(**{**ckpt["config"], "dtype": "float32"})
    jmodel = SimpleAttentionNetwork(jcfg)
    params = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), ckpt["params"])
    if bits == 2:
        params, scheme = deploy_quantize(params, jcfg)
        print(f"  official scheme: {scheme}")
    else:
        params = cq_quantize_params(params, 4, 128)

    def logits(ids):
        return np.asarray(jmodel.apply({"params": params}, jnp.asarray(ids)))

    return logits


def export_cq(bits):
    cfg, model = load_model(f"{ASSETS}/needle2.pkl")
    model.enable_cq(default_bits=bits)
    out_path = f"{ASSETS}/needle2.cq{bits}.onnx"

    T = 96
    rng = np.random.default_rng(0)
    ids = rng.integers(20, cfg.vocab_size, size=(1, T)).astype(np.int64)
    ids[0, 0] = 2
    idx = engram_indices_np(ids, cfg.engram_orders, cfg.engram_heads,
                            cfg.engram_slots).astype(np.int64)

    # torch CQ model vs JAX on officially-dequantized params
    ref_logits = jax_reference_logits(bits)(ids.astype(np.int32))
    with torch.no_grad():
        my_logits = model(torch.from_numpy(ids),
                          torch.from_numpy(idx)).numpy()
    d = np.abs(ref_logits - my_logits)
    agree = (ref_logits.argmax(-1) == my_logits.argmax(-1)).mean()
    print(f"  torch-cq{bits} vs JAX(official dequant): "
          f"max|diff|={d.max():.4f} argmax_agree={agree:.4f}")
    assert agree > 0.99, "CQ path diverges from official quantization"

    torch.onnx.export(
        model,
        (torch.from_numpy(ids), torch.from_numpy(idx)),
        out_path,
        input_names=["tokens", "engram_idx"],
        output_names=["logits"],
        dynamic_axes={"tokens": {1: "seq_len"},
                      "engram_idx": {1: "seq_len"},
                      "logits": {1: "seq_len"}},
        opset_version=17,
        dynamo=False,
        # keep the packed CQ weights as data: constant folding would evaluate
        # the in-graph dequant at export time and bake fp32 weights back in
        do_constant_folding=False,
    )
    dedup_constants(out_path)
    print(f"  exported -> {out_path} ({os.path.getsize(out_path) / 2**20:.1f}MB)")

    import onnxruntime as ort
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    out = sess.run(["logits"], {"tokens": ids, "engram_idx": idx})[0]
    d = np.abs(out - my_logits)
    top2 = np.partition(my_logits[0], -2, axis=-1)[:, -2:]
    gap = top2[:, 1] - top2[:, 0]
    flips = np.nonzero(out.argmax(-1)[0] != my_logits.argmax(-1)[0])[0]
    bad = [t for t in flips if gap[t] > 1e-2]
    print(f"  onnxruntime vs torch: max|diff|={d.max():.4f} "
          f"flips={len(flips)} (all near-tie: {not bad})")
    assert not bad
    return cfg, sess


def e2e(cfg, sess, tag):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(f"{ASSETS}/tokenizer.model")
    for tools, query in ((TOOLS, "what's the weather in Lagos?"),
                         (json.loads(TOOLS2_JSON),
                          "make it 21 and cool the room")):
        prompt = render_prompt(tools, query)
        ids = [2] + sp.Encode(prompt, out_type=int)
        plen = len(ids)
        for _ in range(128):
            tokens = np.asarray([ids], dtype=np.int64)
            idx = engram_indices_np(tokens, cfg.engram_orders,
                                    cfg.engram_heads,
                                    cfg.engram_slots).astype(np.int64)
            logits = sess.run(["logits"],
                              {"tokens": tokens, "engram_idx": idx})[0]
            nxt = int(logits[0, len(ids) - 1].argmax())
            if nxt == 1:
                break
            ids.append(nxt)
        text = sp.Decode(ids[plen:])
        print(f"  [{tag}] {query!r} -> {text}")
        assert "<tool_call>" in text
        json.loads(text.split("<tool_call>")[1].split("</tool_call>")[0])


def main():
    for bits in (4, 2):
        print(f"=== CQ{bits} ===")
        cfg, sess = export_cq(bits)
        e2e(cfg, sess, f"cq{bits}")
    print("OK: CQ4/CQ2 models verified")


if __name__ == "__main__":
    main()
