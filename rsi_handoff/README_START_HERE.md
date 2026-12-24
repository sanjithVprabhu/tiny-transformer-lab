# Tiny Transformer Lab: handoff for the RSI tests

**From:** Sanjith Prabhu (project lead, first author)
**Team on the papers:** Sanjith Prabhu, Kaushal Nagraj, Prithvi Aniketh
**Status as of:** 24 Dec 2026
**Your job:** test whether this work gives a basis for **safe recursive self-improvement (RSI)**, starting with the self-training loop described in `RSI_TEST_PLAN.md`.

Read this file first, then `RSI_TEST_PLAN.md`. If you use Claude Code, put `CLAUDE.md` in the root of your working folder so your Claude starts with the full context.

---

## 1. What the project is

It started as the GPU test suite of the public repo **tiny-transformer-lab** (github.com/sanjithVprabhu/tiny-transformer-lab): 1,618 runs, all finished, 0 failed. On top of it came two original research lines, which are the parts that matter for RSI:

1. **PRABHU** (Progressive Residual Addition with Balanced Historical Updates): a **growing network**. For each new subject the model adds new sections instead of overwriting old ones. Old sections keep learning at 1/10 of the learning rate, with depth scaling and 20 % replay of old material.
2. **The Prabhu Gate** (the trust gate): a filter that decides **what a model is allowed to learn** from a stream of claims made by many sources, some of which lie. It has four parts:
   - **Consensus:** a claim is learned only when trusted sources back it up enough.
   - **Trust from frozen knowledge:** a source earns trust only by agreeing with what the model *already knew confidently before the conversation*. Trust is never judged by what the model learned during it, which closes the echo chamber.
   - **Grudge:** if a source contradicts a fact a trusted source has confirmed, it loses 0.4 trust, and its trust recovers slowly after each strike.
   - **Undo:** every learned fact remembers which sources taught it. When a source is caught lying, facts that fall below the evidence bar without its support are withdrawn, and a correction (the confirmed or pre-conversation value) is trained in.

**Why this is about RSI:** a self-improving model has to keep learning (including from its own output) without learning garbage, without forgetting, and with a way to roll back bad updates. The trust gate, PRABHU and undo are those three pieces. What is still missing is the model generating its own training data. That is what you will test.

---

## 2. Results so far

### 2a. The trust gate on a real language model (Qwen2.5-0.5B, real-world facts), 3 seeds

The setup is a 15-round conversation stream with 567 facts the model knows (capitals, currencies, chemical symbols, company origins), 200 invented entities, and 68 questions each about updates and lies. There are reliable, noisy, liar and colluder sources. "Part-time liars" tell the truth 30 % of the time.

| Gate | Liars: updates learned | Liars: lies adopted | Liars: new entities learned | Part-time liars: updates learned | Part-time liars: lies adopted |
|---|---|---|---|---|---|
| Learn nothing | 0 % | 0 % | 12 % | 0 % | 0 % |
| Learn everything | 80 % | 55 % | 75 % | 80 % | 50 % |
| Consensus | 43 % | 5 % | 60 % | 36 % | 16 % |
| Consensus + grudge | 49 % | 4 % | 61 % | 44 % | 22 % |
| **Consensus + grudge + undo** | **52 %** | **0 %** | 60 % | **45 %** | **0 %** |

- **0 % of lies adopted in every run of the full gate** on the real model, with 99â€“100 % of old facts kept.
- **Undo is what beats part-time liars:** 22 % of their lies get in without it, 0 % with it.
- **The open weakness:** real updates learned are about 50 %. Two "update fix" variants have been tried so far:
  - "trusted": a single highly trusted source can change a known fact. It raised new-entity learning to 75 % but lowered updates to 39 %.
  - "trusted2": the same, but no shortcut while a rival value is pending, plus swapping to a better-supported rival. Seed 0 gave updates 41 % and lies 0 %, so no gain yet.
- Raw numbers for all 183 runs are in `results/stage2_all_runs.csv`.

### 2b. The trust gate against standard methods (synthetic biography world, 3 seeds)

| Method | Updates learned | Lies adopted |
|---|---|---|
| Learn everything | 96 % | 89 % |
| Majority vote | 95 % | 91 % |
| Truth discovery (TruthFinder / Dawid-Skene style) | 95 % | 91 % |
| **Prabhu Gate (consensus + grudge + undo)** | **90 %** | **4 %** |

- The standard methods are fooled by the colluders, a group of liars who back each other up.
- On Qwen (partial results), truth discovery is the closest rival: 65 % updates and 16 % lies on 1 seed.

### 2c. PRABHU growing network (8 subjects learned in sequence, width 384, 3 seeds; bits per byte, lower is better)

| Setup | Forgetting |
|---|---|
| Standard fine-tuning, 20 % replay | 0.202 |
| LoRA | 0.187 |
| LLaMA Pro | 0.140 |
| **PRABHU** | **0.115** |

- That is 18 % less forgetting than LLaMA Pro and 38 % less than LoRA.
- **The weakness:** learning each new subject is weaker, and overall quality is 1.77 against 1.68 for standard fine-tuning.
- Full write-up: `reports/SCALE_TEST.md`.

### 2d. The original GPU suite (1,618 runs)

Full report: `reports/TEST_REPORT.md`. The headlines:
- Skill-aware data mixing saves 35 % of steps (G2).
- Number tokens initialised as waves (a helix) learn 13â€“22Ã— faster than with GPT-2's own embeddings (G17).
- Shift-only complex weights train well.
- Mixing on real text fails (G1).

---

## 3. What is in this package

| Path | What it is |
|---|---|
| `README_START_HERE.md` | This file |
| `RSI_TEST_PLAN.md` | **Your instructions:** the RSI tests, how to run them, what counts as success |
| `CLAUDE.md` | Context file for your Claude Code: put it in your working folder |
| `PAPER_PLAN.md` | **How this becomes one paper:** title, claims and evidence, missing experiments, structure, figures, venues, timeline |
| `code/convlearn/world.py` | Builds the synthetic biography world (people, facts, sources, claim stream) |
| `code/convlearn/clearn.py` | Stage 2: conversational learning with all gates (none, all, consensus, grudge, undo, trusted, trusted2, majority, truthfind) on a small byte-level model |
| `code/convlearn/rlearn.py` | The same gates on a real Hugging Face model (default Qwen/Qwen2.5-0.5B) with real-world facts |
| `code/ternscale/growdepth*.py` | PRABHU growing-network experiments (growdepth4 is the scale test, growdepth6 the follow-ups) |
| `code/ternscale/condense.py` | Condensing grown sections into small modules ("super-neurons") |
| `results/*.txt`, `results/stage2_all_runs.csv` | Summaries and every run's numbers |
| `reports/` | The full test report and the scale-test write-up |

**Note:** the scripts import helpers from the original lab (for example `BS` for the training loop, pause flag and heat checks, and `G4` for data loading). Some paths are hard-coded to `C:\ttl\...`, so you will need to adjust paths or create a small shim. `CLAUDE.md` explains this.

---

## 4. Still running on Sanjith's PC

- Update fix v2 on Qwen (all seeds).
- Truth discovery and majority vote on Qwen.
- Stage 1 side tests.
- 4 PRABHU follow-ups (distillation, 30 % replay, a combined recipe, active dendrites).
- Condense and super-neurons.

Expected to finish around 26 Dec. Ask Sanjith for the updated `stage2_all_runs.csv` afterwards.

