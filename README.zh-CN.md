# needle-rs

[English README](README.md)

[needle](https://github.com/cactus-compute/needle)（Needle 2，45M 参数 Simple
Attention Network 工具调用模型）的 **Rust + ONNX** 复现：

1. **Rust 实现** — `src/`：纯 Rust 的 SentencePiece BPE 分词器、engram n-gram
   哈希、needle 对话模板渲染、贪心解码循环。
2. **ONNX 模型** — `export/`：把 JAX/Flax 参考实现（`architecture.py`）逐层移植到
   PyTorch（与 JAX 输出 max|diff| ≈ 3e-3、argmax 100% 一致），再导出
   `assets/needle2.onnx`（fp32，动态序列长度）。
3. **ort 推理 demo** — 用 [`ort`](https://crates.io/crates/ort)（ONNX Runtime
   Rust 绑定）加载 ONNX 模型，端到端完成工具调用推理。

## 结构

```
assets/    config.json / tokenizer.{model,vocab} / needle2.pkl（来自 HF）
           以及生成的 .onnx 模型（已 gitignore，见下文）
export/    torch_model.py（PyTorch 移植）verify_torch.py（JAX 对齐验证）
           export_onnx.py（导出 + onnxruntime 验证）demo_python.py（Python 参考 demo）
           quantize_onnx.py（INT8 动态量化 + 验证）
           cq.py（官方 Cactus Quants 打包器）export_cq.py（CQ4/CQ2 导出）
           export_kv.py（KV-cache 双图 + int4 MatMulNBits）
src/       main.rs（CLI + 生成循环）tokenizer.rs（BPE）engram.rs（哈希）
```

## 复现步骤

```bash
# 下载资产（HuggingFace Cactus-Compute/needle2）
HF=https://huggingface.co/Cactus-Compute/needle2/resolve/main
curl -L -o assets/config.json      $HF/config.json
curl -L -o assets/tokenizer.model  $HF/tokenizer/tokenizer.model
curl -L -o assets/tokenizer.vocab  $HF/tokenizer/tokenizer.vocab
curl -L -o assets/needle2.pkl      $HF/weights/needle2.pkl

# Python 侧（uv venv：torch onnx onnxruntime onnxscript sentencepiece jax flax pydantic）
python export/verify_torch.py   # torch vs JAX 数值对齐
python export/export_onnx.py    # 导出 ONNX + onnxruntime 验证
python export/demo_python.py    # Python 参考 demo
python export/quantize_onnx.py  # INT8 量化 + 验证
python export/export_cq.py      # CQ4/CQ2（官方 Cactus Quants）+ 验证
python export/export_kv.py      # KV-cache 双图（+ int4）+ 验证

# Rust 侧
cargo test --release            # 分词器与 sentencepiece 逐 token 对齐
cargo build --release
# KV-cache 模式（默认，快）：前缀自动解析为 .prefill.onnx + .step.onnx
./target/aarch64-apple-darwin/release/needle-rs --model assets/needle2.kv \
    --query "what's the weather in Lagos?"
# 单图模式（参考实现）：直接传 .onnx 文件
./target/aarch64-apple-darwin/release/needle-rs --model assets/needle2.cq2.onnx \
    --query "what's the weather in Lagos?"
```

## 性能（KV-cache 模式）

`export/export_kv.py` 导出 **prefill + decode step 双图**
（`needle2.kv.*` 为 fp32，`needle2.kv4.*` 为 int4 MatMulNBits-HQQ）。
运行 `--model assets/needle2.kv`（不带 `.onnx` 后缀即解析双图）。
Apple silicon MacBook CPU 实测：

| 模型 | 体积 | prefill | decode |
|---|---|---|---|
| 单图（无 cache） | 253MB | — | ~33 tok/s（随 O(T) 退化） |
| `kv`（fp32，KV cache） | 2×237MB | ~2300 tok/s | **~165-190 tok/s** |
| `kv4`（int4 MatMulNBits） | 2×73MB | ~1500 tok/s | ~55-63 tok/s |
| 官方 `.cact` 引擎 | 14MB | ~4300 tok/s | ~850 tok/s |

说明：

- ORT CPU 上 fp32 KV 双图是速度最优；int4 MatMulNBits 的 CPU kernel 在
  batch-1 GEMV 形状下反而比 fp32 慢（默认 kernel 与 `accuracy_level=4`
  皆然）——要速度用 kv，要体积用 kv4。
- decode 的瓶颈是算子调度开销（step 图约 2.5k 个小算子，例如每层 20 次
  迭代的 Sinkhorn 展开；实测不提前收敛，迭代次数属于模型语义不可削减）。
  距离官方引擎剩下的 ~4-5 倍差距需要官方那种融合自定义 kernel（C++
  mega-kernel），超出通用运行时 demo 的范围。
- KV 路径与全量重算参考数值精确一致（torch 下 prefill max|diff| = 0；
  ORT 下仅近似平局处翻转）。

## 模型量化

除 fp32 导出版本外，提供三个量化变体：

| 模型 | 方案 | 体积 | 备注 |
|---|---|---|---|
| `needle2.onnx` | fp32 | 253MB | 参考 |
| `needle2.int8.onnx` | ORT INT8 动态量化，per-channel | 157MB | 单图快约 30% |
| `needle2.cq4.onnx` | Cactus Quants 4-bit | 24MB | 官方 `--bits 4` 方案 |
| `needle2.cq2.onnx` | Cactus Quants 2-bit | 15MB | 官方发布方案 |
| `needle2.kv4.*.onnx` | int4 MatMulNBits（HQQ），KV 双图 | 2×73MB | 最小的 KV-cache 变体 |

**INT8**（`export/quantize_onnx.py`）：onnxruntime 动态量化，权重 per-channel，
激活运行时量化。最敏感的 logits matmul（`hidden @ embedding.T`）保留 fp32
（`nodes_to_exclude`）。

**CQ4 / CQ2**（`export/export_cq.py`）：完整复刻官方 Cactus Quants 算法
（group_size=128、组内 Hadamard 旋转、Lloyd-Max 单位球码本、fp16 组范数），
打包逻辑直接复用上游仓库。位宽方案与 `needle build` 对齐：cq4 = 全 4bit；
cq2 = `embedding=4,mhc=4,default=2`（官方发布的 `needle2.cact` 方案，取自
checkpoint 配置）。权重以打包 uint8 索引 + fp16 范数存储，在 **ONNX 图内用
普通算子反量化**（Div/Mod/Gather/MatMul），因此任何 ONNX Runtime——包括
Rust 的 `ort`——都无需自定义 kernel 即可运行。打包器与官方 JAX
`cq_quantize` 逐位对齐验证；导出图与跑在官方反量化参数上的 JAX 参考
100% argmax 一致。cq2 体积 15MB，与官方 14MB `.cact` 仅差 1MB；cq2 也是
最快的单图变体（约为 fp32 的 2 倍），因为打包权重大幅降低了内存流量。

精度：模型在训练时就以这些数值格式做了 QAT，两个 CQ 变体在真实 prompt 上
都能产出正确的 tool call。缺少官方 grammar 约束解码时模型偶尔重复输出
调用、`<think>` 自由文本在不同变体间可能漂移——首个 call 是可靠输出。

使用方式：`--model assets/<文件名>`。

## 设计说明

- **engram 哈希放在宿主侧**：查表索引需要精确的 uint32 回绕算术，在 ONNX 图里
  不可靠，因此模型输入为 `tokens [1,T]` 和 `engram_idx [1,T,4]`，哈希在
  Rust/Python 里算好传入。
- **滑窗注意力**：checkpoint 以 `kv_window=256` 训练，ONNX 图中掩码为
  `causal & (q_pos - k_pos < 256)`。
- **两种执行模式**：单图模型每步全序列重算（最简单，与官方 `run.py
  generate()` 一致）；KV-cache 双图（prefill + decode step，默认）快约 5
  倍——见性能章节。
- **未移植**：grammar 约束解码、confidence/contrastive 头、MTP 头、多轮会话
  （工具结果回注格式在官方 C++ 引擎内部）。模型按训练格式直接输出
  `<tool_call>[...]</tool_call>` JSON；缺少 grammar 约束时偶尔会把调用
  输出两遍——首个 call 是正确的。
