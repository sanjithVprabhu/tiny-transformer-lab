# Stage 2 starting models (synthetic biography world)

Put these files in `code/convlearn/results/` and the `world/` folder in `code/convlearn/world/`. Stage 2 then starts from the same models as the original runs. The base models are trained on this exact world, so don't regenerate it.

- `base_s0.pt`, `base_s1.pt`, `base_s2.pt`: the whole model objects, as `clearn.base_model()` loads them (`torch.load(..., weights_only=False)`; needs the ternscale code on the path).
- `base_sN_state_dict.pt`: the same weights as plain state dicts, loadable with `weights_only=True`. Use these if you'd rather not unpickle objects: build `make_net(dev, seed)` and call `load_state_dict`, then set `m.base_lr = 0.004`.
- `base_corpus.npy`: the base text the runs replay from.
- `BASE_INFO.json`: learning rate, parameter count, training time, sha256 prefixes.

Learning rate: **0.004** (`TS.best_lr(False, 256)` from the ternscale sweep). The 1e-3 fallback is wrong for d = 256. Other settings: 20,000 steps, batch 64, AdamW betas (0.9, 0.98), warmup 200, cosine decay to 10 %, d = 256, L = 8. Fine-tuning rounds use half the base learning rate (0.002).
