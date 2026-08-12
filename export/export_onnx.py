"""Export the torch port to ONNX and verify with onnxruntime."""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from export.torch_model import engram_indices_np, load_model

ASSETS = "assets"
OUT = f"{ASSETS}/needle2.onnx"


def main():
    cfg, model = load_model(f"{ASSETS}/needle2.pkl")
    T = 96
    rng = np.random.default_rng(0)
    ids = rng.integers(20, cfg.vocab_size, size=(1, T)).astype(np.int64)
    ids[0, 0] = 2
    idx = engram_indices_np(ids, cfg.engram_orders, cfg.engram_heads,
                            cfg.engram_slots).astype(np.int64)

    torch.onnx.export(
        model,
        (torch.from_numpy(ids), torch.from_numpy(idx)),
        OUT,
        input_names=["tokens", "engram_idx"],
        output_names=["logits"],
        dynamic_axes={"tokens": {1: "seq_len"},
                      "engram_idx": {1: "seq_len"},
                      "logits": {1: "seq_len"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"exported -> {OUT}")

    import onnxruntime as ort
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(torch.from_numpy(ids), torch.from_numpy(idx)).numpy()

    for T2 in (96, 300):  # 300 > kv_window=256 exercises the sliding window
        ids2 = rng.integers(20, cfg.vocab_size, size=(1, T2)).astype(np.int64)
        ids2[0, 0] = 2
        idx2 = engram_indices_np(ids2, cfg.engram_orders, cfg.engram_heads,
                                 cfg.engram_slots).astype(np.int64)
        out = sess.run(["logits"], {"tokens": ids2, "engram_idx": idx2})[0]
        with torch.no_grad():
            ref2 = model(torch.from_numpy(ids2), torch.from_numpy(idx2)).numpy()
        d = np.abs(out - ref2)
        agree = (out.argmax(-1) == ref2.argmax(-1)).mean()
        top2 = np.partition(ref2[0], -2, axis=-1)[:, -2:]
        gap = top2[:, 1] - top2[:, 0]
        flips = np.nonzero(out.argmax(-1)[0] != ref2.argmax(-1)[0])[0]
        bad = [t for t in flips if gap[t] > 1e-2]
        print(f"T={T2}: max|diff|={d.max():.6f} flips={len(flips)} "
              f"(all near-tie: {not bad})")
        assert d.max() < 0.5 and not bad, "ORT diverges beyond fp32 noise"
    print("OK: onnxruntime matches torch")


if __name__ == "__main__":
    main()
