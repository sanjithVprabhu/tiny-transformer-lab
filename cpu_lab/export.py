"""Export weights for every stage + logs for the explorer, and reference values for testing the JS engine."""
import json
import numpy as np
import model as M
import data as Dt
from tok import Tokenizer, EOS

L = json.load(open("train_log.json"))
tk = L["tokenizer"]
tok = Tokenizer(tk["base"], tk["merges"])
CFG = L["cfg"]
STAGES = [("0_untrained", "Untrained"), ("1_pretrained", "Pretrained"), ("2_sft", "After SFT"), ("3_rl", "After RL")]

stages, shapes = [], None
for key, name in STAGES:
    P = {k: np.round(v, 6) for k, v in np.load(f"snap_{key}.npz").items()}
    shapes = {k: list(v.shape) for k, v in P.items()}
    stages.append({"key": key, "name": name, "params": {k: v.ravel().tolist() for k, v in P.items()}})

side = {}
for f, label in [("train_log_v2_shortsft.json", "SFT 200 steps on 500 examples"),
                 ("train_log_v3_midsft.json", "SFT 300 steps on 1000 examples")]:
    s = json.load(open(f))["log"]
    side[label] = {"evals": s["eval"], "rl_reward": [r["reward"] for r in s["rl"]],
                   "zero_signal": [r["zero_signal_groups"] for r in s["rl"]]}

out = {"cfg": CFG, "tokenizer": tk, "shapes": shapes, "stages": stages, "log": L["log"], "side": side,
       "recipe": {"pretrain": "3000 steps, batch 64, AdamW lr 3e-3, warmup 100, cosine to 10%, clip 1.0, weight decay 0.01",
                  "sft": "400 steps, batch 64, 1000 worked examples, lr 2e-3, warmup 50, loss only on the answer",
                  "rl": "GRPO, 300 steps, 16 problems x group of 8 samples at temperature 1.0, reward 1 for a correct final answer, advantage = (r - mean)/std in the group, KL to the SFT model with beta 0.02, lr 2e-4, one update per batch",
                  "command": "python3 train.py 3000 400 300 1000 2e-4"}}
json.dump(out, open("explorer/data.json", "w"), separators=(",", ":"))
print("data.json written")

# Reference values for the JS engine test: stage 'After RL', problem 47+38, correct working, SFT-style mask
P = {k: np.round(v, 6) for k, v in np.load("snap_3_rl.npz").items()}
p_ids = tok.encode(Dt.prompt(47, 38), bos=True)
seq = p_ids + tok.encode(Dt.reasoning(47, 38), eos=True)
inp, tgt = np.array([seq[:-1]]), np.array([seq[1:]])
mask = np.zeros(tgt.shape); mask[0, len(p_ids) - 1:] = 1
logits, cache = M.forward(P, inp, CFG)
loss, dlog, _ = M.ce_loss(logits, tgt, mask)
G, acts = M.backward(P, cache, dlog, CFG)
ref = {"ids": seq[:-1], "targets": seq[1:], "mask": mask[0].tolist(), "loss": loss,
       "logits": logits[0].tolist(), "X1mid": cache["layers"][0]["Xmid"][0].tolist(),
       "A_l1_h0": cache["layers"][1]["A"][0, 0].tolist(),
       "hid_l0": cache["layers"][0]["hid"][0].tolist(),
       "dX0": acts["dX0"][0].tolist(), "dQ_l0": acts["layers"][0]["dQ"][0].tolist(),
       "G": {k: v.ravel().tolist() for k, v in G.items()}}
json.dump(ref, open("js_reference.json", "w"))
print("loss", loss)
