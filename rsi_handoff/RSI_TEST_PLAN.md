# RSI test plan: can the Prabhu Gate make self-improvement safe?

**Goal:** find out whether the trust gate, undo and the PRABHU growing network let a model **improve itself on its own outputs** without the usual failure modes:
- **model collapse:** quality and diversity decay when a model trains on its own generations (Shumailov et al., *Nature* 2024, "AI models collapse when trained on recursively generated data");
- **error amplification:** a wrong belief gets reinforced each round;
- **forgetting.**

Start with **Test R1**. It is the cheapest and decides whether the rest is worth doing.

---

## Background in one paragraph

In Stage 2 the model learns from claims made by *other* sources, and the gate decides what is learned. RSI means the model learns from **itself**. Treat the model's own past outputs as additional sources with trust scores, filter them with the same gate, and see whether it stays stable or gets better over many rounds where plain self-training degrades. Everything below reuses `clearn.py` and `rlearn.py`: `run()` already does rounds, claims, gating, training, replay and evaluation.

---

## Test R1: self-training loop with and without the gate (synthetic world, small model)

**Setup** (reuse `code/convlearn/world.py` and `clearn.py`):
1. Train the base model as in Stage 2 (`base_model`).
2. For each of R rounds (R = 10–20):
   - **Self-generation:** for a sample of (person, attribute) pairs, let the current model answer the question prompt (`prompt(n, attr)`), sampling with temperature 0.7–1.0. Each answer becomes a claim `{"person", "attr", "value", "source": f"self_r{round}", "round"}`.
   - **Mix:** combine those self-claims with the normal external stream for that round. Run one variant with **no** external stream (pure self-training) and one with external claims.
   - **Gate:** pass all claims for the round through the chosen gate. Self-claims get trust exactly like any other source: trust is earned by agreeing with the *frozen* pre-conversation model (`base_sync`), never with the current model.
   - **Train** on accepted claims (existing `train` call, with replay).
3. **Evaluate after every round** (`evaluate`), and also track:
   - the **known-fact accuracy** curve (does it decay? that is collapse);
   - the **self-error rate:** the share of self-claims that are wrong;
   - **lies adopted** and **updates learned** (with an external stream);
   - **answer diversity:** the entropy of the model's answers per attribute (collapse shows up as diversity loss).

**Arms** (3 seeds each):

| Arm | Gate | Self-claims | External claims |
|---|---|---|---|
| R1-a | all (no filter) | yes | no |
| R1-b | consensus+grudge+undo | yes | no |
| R1-c | all | yes | yes |
| R1-d | consensus+grudge+undo | yes | yes |
| R1-e | none (control) | no | no |
| R1-f | truthfind (baseline) | yes | yes |

**What counts as success:**
- R1-a collapses: known-fact accuracy drops, diversity drops and self-errors climb.
- **R1-b stays flat or improves** over all rounds, on all 3 seeds.
- R1-d beats R1-c and R1-f on lies adopted while keeping most updates.

**How to implement:**
- Add one option to `run()`, for example `self_rate=0.3`: the share of each round's claims that are self-generated.
- Write a helper `self_claims(m, names, attrs, rng, dev, temp)` that samples answers from the current model (greedy-decode or sample the value span after `prompt(n, attr)`).
- Give each round's self-claims their own source id, or one shared id `"self"`. **Test both:** with a shared id, one caught mistake hits all self-trust through the grudge rule.
- Keep everything else unchanged so the results are comparable with Stage 2.

**Cost:** the small byte-level model (d=256, 8 layers) runs a full Stage 2 pass in minutes on a 16 GB GPU, so R1 is hours, not days.

---

## Test R2: the same on a real model (Qwen2.5-0.5B, `rlearn.py`)

- Same design as R1, using the real-facts world in `rlearn.py` (countries, capitals, currencies, elements, companies, invented countries).
- Self-claims are Qwen's own completions of `p_prompt(n, attr)`.
- **Important:** Qwen already knows most facts, so collapse is slower. Run more rounds (20–30) and include **invented entities**, where the model has to make things up. Hallucinated facts about invented entities are the clearest self-poisoning signal.
- Use the re-tuned gate settings (`--tune`) and the bigger world arguments (see `CLAUDE.md`).
- **Success:** the gate keeps hallucinated facts about invented entities from being learned (target ≤ 10 % adopted) while plain self-training adopts most of them.

---

## Test R3: self-improvement with a verifier (does it get better, not just "not worse"?)

- Pick a task with **checkable answers**, such as arithmetic or modular arithmetic (the lab's G-tests have these). The model proposes answers, a checker verifies some of them, and verified answers count as a trusted source.
- Compare:
  - training only on verified answers;
  - training on everything;
  - training through the gate, where the checker plays the trusted source, unverified self-answers play normal sources, and the grudge rule applies when a self-answer contradicts a verified one.
- **Question:** does the gate let the model safely learn from *unverified* answers too, so it improves faster than with verified-only data and without collapsing?
- This is the closest thing to real RSI: the model generates its own curriculum.

---

## Test R4: growing capacity during self-improvement (PRABHU)

- Repeat R1 or R3 with `cons="grow"` or `"growslow"` (already supported in `run()`): a new section is added each round instead of fine-tuning everything.
- **Question:** does growing reduce forgetting during long self-training?
- **Bonus:** with growing, undo can **remove a whole section** learned in a bad round. `run()` already records `sections` per round for this. Test "roll back the round where self-error spiked".

---

## Reporting

For each test, give:
1. A table of per-round curves (known accuracy, self-error rate, diversity, lies adopted, updates learned), mean over 3 seeds, plus the per-seed final values.
2. A verdict against the success criteria: holds / fails / mixed.
3. What broke and why. This matters as much as the wins.

Send the results back to Sanjith. Write the code so the new gates and options are **added** next to the existing ones, never changing their defaults, so the existing Stage 2 numbers stay reproducible.

---

## Known open problems you will run into

- **Updates learned are too low on Qwen** (about 50 %). The gate is cautious about overwriting known facts. In RSI this may be a feature: self-claims that contradict confident prior knowledge should be rejected.
- **Familiarity threshold:** the gate decides "does the model know this name?" with a log-probability threshold (`FAM_POS` in `rlearn.py`, 0.75 with `--tune`). If invented entities are treated as known, their facts get blocked as contradictions.
- **Echo chamber:** trust must come from the **frozen** base model, never the current one. Otherwise the model's own learned errors make self-claims look trustworthy, which is the same failure v2 of the gate had (82 % of lies adopted).
