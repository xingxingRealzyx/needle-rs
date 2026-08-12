"""End-to-end greedy tool-calling demo on the exported ONNX model (Python
reference for the Rust port). Renders the needle prompt format, generates
greedily with full-sequence recompute, and prints the raw output.
"""
import json
import sys

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

sys.path.insert(0, ".")
from export.torch_model import Config, engram_indices_np

ASSETS = "assets"
BOS_ID, EOS_ID = 2, 1

TOOLS = [{
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "city name"},
        },
        "required": ["city"],
    },
}]


def render_prompt(tools, query):
    tools_json = json.dumps(tools, separators=(",", ":"))
    return ("<|im_start|>user\n<tools>" + tools_json + "</tools>\n"
            + query + "<|im_end|>\n<|im_start|>assistant\n")


def generate(sess, sp, cfg, prompt, max_new_tokens=256):
    ids = [BOS_ID] + sp.Encode(prompt, out_type=int)
    for _ in range(max_new_tokens):
        tokens = np.asarray([ids], dtype=np.int64)
        idx = engram_indices_np(tokens, cfg.engram_orders, cfg.engram_heads,
                                cfg.engram_slots).astype(np.int64)
        logits = sess.run(["logits"], {"tokens": tokens, "engram_idx": idx})[0]
        nxt = int(logits[0, len(ids) - 1].argmax())
        if nxt == EOS_ID:
            break
        ids.append(nxt)
    return sp.Decode(ids[1 + len(sp.Encode(prompt, out_type=int)):]), ids


def main():
    cfg = Config(kv_window=256)
    sp = spm.SentencePieceProcessor()
    sp.Load(f"{ASSETS}/tokenizer.model")
    sess = ort.InferenceSession(f"{ASSETS}/needle2.onnx",
                                providers=["CPUExecutionProvider"])
    query = sys.argv[1] if len(sys.argv) > 1 else "what's the weather in Lagos?"
    text, _ = generate(sess, sp, cfg, render_prompt(TOOLS, query))
    print("query:", query)
    print("output:", text)
    if "<tool_call>" in text:
        call = text.split("<tool_call>")[1].split("</tool_call>")[0]
        print("parsed:", json.dumps(json.loads(call), indent=2))


if __name__ == "__main__":
    main()
