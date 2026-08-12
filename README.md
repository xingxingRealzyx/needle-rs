# needle-rs

[中文文档](README.zh-CN.md)

A **Rust + ONNX** reimplementation of [needle](https://github.com/cactus-compute/needle)
(Needle 2, a 45M-parameter Simple Attention Network for tool calling):

1. **Rust implementation** — `src/`: a pure-Rust SentencePiece BPE tokenizer,
   the engram n-gram hash, needle chat-template rendering, and a greedy decode
   loop.
2. **ONNX model** — `export/`: a layer-by-layer PyTorch port of the JAX/Flax
   reference (`architecture.py`), verified against JAX (max |diff| ≈ 3e-3,
   100% argmax agreement), exported to `assets/needle2.onnx` (fp32, dynamic
   sequence length).
3. **ort inference demo** — loads the ONNX model with
   [`ort`](https://crates.io/crates/ort) (the Rust ONNX Runtime bindings) and
   runs tool-calling inference end to end.

## Layout

```
assets/    config.json / tokenizer.{model,vocab} / needle2.pkl (from HF)
           + the generated .onnx models (gitignored, see below)
export/    torch_model.py (PyTorch port)   verify_torch.py (JAX parity check)
           export_onnx.py (export + onnxruntime check)   demo_python.py (reference demo)
           quantize_onnx.py (INT8 dynamic quantization + verification)
           cq.py (official Cactus Quants packer)   export_cq.py (CQ4/CQ2 export)
           export_kv.py (KV-cache prefill/step pair + int4 MatMulNBits)
src/       main.rs (CLI + generation loop)   tokenizer.rs (BPE)   engram.rs (hash)
```

## Reproduce

```bash
# assets from HuggingFace (Cactus-Compute/needle2)
HF=https://huggingface.co/Cactus-Compute/needle2/resolve/main
curl -L -o assets/config.json      $HF/config.json
curl -L -o assets/tokenizer.model  $HF/tokenizer/tokenizer.model
curl -L -o assets/tokenizer.vocab  $HF/tokenizer/tokenizer.vocab
curl -L -o assets/needle2.pkl      $HF/weights/needle2.pkl

# Python side (uv venv: torch onnx onnxruntime onnxscript sentencepiece jax flax pydantic)
python export/verify_torch.py   # torch vs JAX numerical parity
python export/export_onnx.py    # export ONNX + verify with onnxruntime
python export/demo_python.py    # Python reference demo
python export/quantize_onnx.py  # INT8 quantization + verification
python export/export_cq.py      # CQ4/CQ2 (official Cactus Quants) + verification
python export/export_kv.py      # KV-cache graph pair (+ int4) + verification

# Rust side
cargo test --release            # tokenizer matches sentencepiece token-for-token
cargo build --release
# KV-cache mode (default; fast): prefix resolves to .prefill.onnx + .step.onnx
./target/aarch64-apple-darwin/release/needle-rs --model assets/needle2.kv \
    --query "what's the weather in Lagos?"
# single-graph mode (reference): pass the .onnx file directly
./target/aarch64-apple-darwin/release/needle-rs --model assets/needle2.cq2.onnx \
    --query "what's the weather in Lagos?"
```

## Performance (KV-cache mode)

`export/export_kv.py` exports a **prefill + decode-step graph pair**
(`needle2.kv.*` fp32, `needle2.kv4.*` int4 MatMulNBits-HQQ). Run with
`--model assets/needle2.kv` (no `.onnx` suffix resolves the pair). Measured on
an Apple-silicon MacBook (CPU, single session):

| model | size | prefill | decode |
|---|---|---|---|
| single-graph (no cache) | 253MB | — | ~33 tok/s (degrades as O(T)) |
| `kv` (fp32, KV cache) | 2×237MB | ~2300 tok/s | **~165-190 tok/s** |
| `kv4` (int4 MatMulNBits) | 2×73MB | ~1500 tok/s | ~55-63 tok/s |
| official `.cact` engine | 14MB | ~4300 tok/s | ~850 tok/s |

Notes:

- The fp32 KV pair is the fast path on ORT CPU; the int4 MatMulNBits CPU
  kernel is currently *slower* than fp32 GEMV at batch-1 shapes (both default
  and `accuracy_level=4` kernels) — use kv4 for footprint, kv for speed.
- Decode is bound by per-op dispatch overhead (the step graph has ~2.5k tiny
  ops, e.g. the 20-iteration Sinkhorn unrolled per layer; it does not converge
  early, so the iteration count is model math and cannot be reduced). Closing
  the remaining ~4-5x to the official engine needs fused custom kernels like
  their C++ mega-kernel — out of scope for a generic-runtime demo.
- The KV path is numerically exact vs the full-recompute reference (prefill
  max|diff| = 0 in torch; near-tie-only flips through ORT).

## Quantization

Three quantized variants are available alongside the fp32 export:

| model | scheme | size | notes |
|---|---|---|---|
| `needle2.onnx` | fp32 | 253MB | reference |
| `needle2.int8.onnx` | ORT dynamic INT8, per-channel | 157MB | ~30% faster single-graph |
| `needle2.cq4.onnx` | Cactus Quants 4-bit | 24MB | official `--bits 4` scheme |
| `needle2.cq2.onnx` | Cactus Quants 2-bit | 15MB | official shipped scheme |
| `needle2.kv4.*.onnx` | int4 MatMulNBits (HQQ), KV pair | 2×73MB | smallest KV-cache variant |

**INT8** (`export/quantize_onnx.py`): onnxruntime dynamic quantization,
per-channel weights, runtime activation quantization. The final logits matmul
(`hidden @ embedding.T`) is the most quantization-sensitive op and stays in
fp32 (`nodes_to_exclude`).

**CQ4 / CQ2** (`export/export_cq.py`): the official Cactus Quants algorithm
(group_size=128, in-group Hadamard rotation, Lloyd-Max unit-sphere codebook,
fp16 group norms), reused from the upstream repo. Bit schemes mirror
`needle build`: cq4 = uniform 4 bits; cq2 = `embedding=4,mhc=4,default=2`
(the shipped `needle2.cact` scheme, read from the checkpoint config). Weights
are stored as packed uint8 indices + fp16 norms and **dequantized in-graph**
with plain ONNX ops (Div/Mod/Gather/MatMul), so any ONNX Runtime — including
the Rust `ort` crate — runs them without a custom kernel. The packer is
validated bit-exact against the official JAX `cq_quantize`, and the exported
graphs match the JAX reference running on officially-dequantized params
(100% argmax agreement). 15MB (cq2) is within 1MB of the official 14MB
`.cact`; cq2 is also the fastest single-graph variant (~2x vs fp32) because
the packed weights slash memory traffic.

Accuracy: the model was QAT-trained for exactly these numerics, so both CQ
variants produce correct tool calls on real prompts. Without the official
grammar-constrained decoder the model occasionally duplicates a call, and the
free-text `<think>` section can drift between variants — the first emitted
call is the reliable output.

Run any variant with `--model assets/<file>`.

## Design notes

- **Engram hash lives on the host**: the table-lookup indices need exact
  wrapping-uint32 arithmetic, which is unreliable inside an ONNX graph, so the
  model takes `tokens [1,T]` and `engram_idx [1,T,4]` as inputs and the hash is
  computed in Rust/Python.
- **Sliding-window attention**: the checkpoint was trained with
  `kv_window=256`; the ONNX graph masks with `causal & (q_pos - k_pos < 256)`.
- **Two execution modes**: the single-graph models recompute the full sequence
  per token (simplest, matches the official `run.py generate()`); the KV-cache
  pair (prefill + decode step, default) is ~5x faster — see Performance.
- **Not ported**: grammar-constrained decoding, the confidence/contrastive
  heads, the MTP head, and multi-turn sessions (the tool-result feedback
  format lives inside the official closed-source C++ engine). The model emits
  `<tool_call>[...]</tool_call>` JSON directly in the format it was trained
  with; without the grammar constraint it occasionally emits the call twice —
  the first call is correct.
