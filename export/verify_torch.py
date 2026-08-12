"""Verify the PyTorch port against the JAX reference on the real checkpoint."""
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, "../needle-upstream")
sys.path.insert(0, ".")
from export.torch_model import (Config, NeedleModel, engram_indices_np,
                                load_model)

ASSETS = "assets"


def main():
    cfg, model = load_model(f"{ASSETS}/needle2.pkl")
    print("torch model loaded:", cfg.__dict__)

    # ---- JAX reference ----
    import jax
    import jax.numpy as jnp
    from needle.model.architecture import (SimpleAttentionNetwork,
                                           TransformerConfig, engram_indices)

    with open(f"{ASSETS}/needle2.pkl", "rb") as f:
        ckpt = pickle.load(f)
    jcfg = TransformerConfig(**{**ckpt["config"], "dtype": "float32"})
    jmodel = SimpleAttentionNetwork(jcfg)
    params = jax.tree.map(lambda a: jnp.asarray(a, jnp.float32), ckpt["params"])

    # ---- sample input ----
    rng = np.random.default_rng(0)
    ids = rng.integers(20, cfg.vocab_size, size=(1, 96)).astype(np.int32)
    ids[0, 0] = 2  # BOS

    # engram hash indices: numpy port vs JAX reference
    ref_idx = np.asarray(engram_indices(jnp.asarray(ids), (2, 3),
                                        cfg.engram_heads, cfg.engram_slots))
    my_idx = engram_indices_np(ids, (2, 3), cfg.engram_heads, cfg.engram_slots)
    assert np.array_equal(ref_idx, my_idx), "engram index mismatch"
    print("engram indices match JAX exactly")

    ref_logits = np.asarray(jmodel.apply({"params": params}, jnp.asarray(ids)))
    with torch.no_grad():
        my_logits = model(torch.from_numpy(ids.astype(np.int64)),
                          torch.from_numpy(my_idx.astype(np.int64))).numpy()
    diff = np.abs(ref_logits - my_logits)
    print(f"logits shape {my_logits.shape}, max|diff|={diff.max():.6f}, "
          f"mean|diff|={diff.mean():.8f}")
    agree = (ref_logits.argmax(-1) == my_logits.argmax(-1)).mean()
    print(f"argmax agreement: {agree:.4f}")
    assert diff.max() < 1e-2 and agree == 1.0, "torch port diverges from JAX"
    print("OK: torch port matches JAX reference")


if __name__ == "__main__":
    main()
