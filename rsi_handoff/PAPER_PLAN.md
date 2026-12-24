# One paper: plan and instructions

**Authors:** Sanjith Prabhu (first author), Kaushal Nagraj, Prithvi Aniketh
**The idea in one sentence:** *a language model can keep learning from an open stream of claims, including its own outputs, without being poisoned, without forgetting, and with the ability to take back what a liar taught it.*

The aim is **one strong paper**, not several small ones. Everything we have becomes one story with a clear headline, a simple mechanism, strong baselines and an RSI hook.

---

## 1. Title and pitch

**Working title options:**
1. *Learning Who to Believe: Poisoning-Resistant Continual Learning for Language Models*
2. *Trust, Grudges and Undo: Safe Continual Learning from Untrusted Streams*
3. *Don't Believe Everything You Read: A Trust Gate for Self-Improving Language Models* (use this one if the RSI results land)

**Abstract skeleton (fill in the final numbers):**
> Language models that keep learning after deployment, from users, the web or their own outputs, can be poisoned by false or coordinated claims and forget what they knew. We propose the **Prabhu Gate**, a learning filter with three rules:
> - sources earn trust only by agreeing with the model's **frozen** prior knowledge;
> - a source caught contradicting a confirmed fact is **penalised and slow to recover** (grudge);
> - every learned fact keeps its **provenance**, so it can be **withdrawn** when its source is caught (undo).
>
> On a real 0.5B model with real-world facts, the gate adopts **0 % of injected lies** across all seeds and liar types, against 55 % when it learns everything. In a synthetic world with colluding liars, it adopts 4 % of lies where majority voting and truth discovery adopt 91 %, while still learning most genuine updates. Combined with **PRABHU**, a growing architecture that forgets 18 % less than LLaMA Pro and 38 % less than LoRA, [and in self-training loops it prevents the collapse that plain self-training shows,] the gate gives a practical basis for models that improve themselves safely.

**Why reviewers will care:**
- Continual learning, data poisoning and model collapse are all hot topics, and this connects them.
- The mechanism is **simple, interpretable and cheap**: no extra model, no human labels.
- It solves a problem the standard methods visibly fail at, collusion: 91 % against 4 %.
- **Undo** (provenance-based unlearning) is a novel and memorable piece.

---

## 2. The claims the paper makes, and the evidence for each

| # | Claim | Evidence we have | Still needed |
|---|---|---|---|
| C1 | The gate blocks lies, including coordinated and part-time liars | Qwen: 0 % lies, 6/6 runs; toy: 4 % against 91 % for the baselines | Full Qwen baseline runs (running now); a 1.5B model |
| C2 | Each part matters (ablation) | consensus → +grudge → +undo, monotonic on both worlds | Clean ablation table; "frozen trust" against "live trust" (the echo chamber, v2: 82 % lies) |
| C3 | Undo recovers from caught liars | Part-time liars: 22 % → 0 % lies with undo | How much is withdrawn and how much of that is collateral (about 58 % on the toy world): fix or report it |
| C4 | It doesn't forget | 99–100 % of old facts kept | — |
| C5 | PRABHU forgets less than LLaMA Pro and LoRA | 0.115 / 0.140 / 0.187, 3 seeds | Optional for the main paper: it can be a section or the appendix |
| C6 (the sexy one) | The gate prevents model collapse in self-training (RSI) | — | **RSI tests R1/R2** (`RSI_TEST_PLAN.md`) |
| C7 | Honest limitation: updates learned | About 50 % on Qwen against 80 % when learning everything | Update fix v2, or present it as a tunable safety–plasticity trade-off curve |

**Rule:** a claim goes in the abstract only if it holds on **3 seeds** with per-seed numbers in the appendix.

---

## 3. Experiments to finish before writing (priority order)

1. **The full Qwen comparison:** majority vote, truth discovery, learn everything, and the gate (consensus, +grudge, +undo), both liar types, 3 seeds. *Running now on Sanjith's PC.*
2. **RSI test R1 (and R2 if R1 works):** the self-training loop with and without the gate. **This is what turns a good paper into a striking one.** If it works, the title becomes #3.
3. **A bigger model:** Qwen2.5-1.5B (fits on 16 GB) for the headline table, 3 seeds.
4. **A standard benchmark:** a CounterFact-style subset (or zsRE), rewritten as multi-source claim streams, so reviewers see a known dataset.
5. **Stronger attackers** (at least one):
   - liars who first build trust and then lie (a "sleeper");
   - colluders who paraphrase;
   - a liar who targets one fact many times.
6. **A safety–plasticity curve:** sweep the evidence bar (`bar_contra`) and plot updates learned against lies adopted for every method. If the gate's curve dominates the baselines', the ~50 % updates number stops being a weakness and becomes a choice.
7. **Knowledge-editing baselines (optional):** MEMIT or WISE applied to *everything* the stream says, to show editing methods need a gate too. This needs the EasyEdit library and a Wikipedia statistics download.

---

## 4. Paper structure (about 8 pages plus appendix, ML-conference format)

1. **Introduction:** the problem (models that keep learning get poisoned or forget), three failure examples, our three rules, the headline numbers, and the contributions as a bulleted list.
2. **Related work:**
   - continual learning (EWC, replay, LoRA, LLaMA Pro);
   - knowledge editing (ROME, MEMIT, WISE, GRACE);
   - data poisoning and robust training;
   - truth discovery and data fusion (TruthFinder, Dawid–Skene);
   - model collapse (Shumailov et al., 2024);
   - unlearning.
3. **Method:**
   - a diagram of the claim stream → gate → training;
   - each rule in a few lines of maths: trust update, evidence sum against the bar, strikes and slow recovery, provenance and undo;
   - PRABHU in one paragraph plus a figure.
4. **Experimental setup:** the two worlds (synthetic biographies, real facts on Qwen), the source types, the metrics (known kept, updates learned, lies adopted, new facts learned), the baselines, and the seeds.
5. **Results:**
   - main table;
   - comparison with the baselines;
   - ablation;
   - undo;
   - the safety–plasticity curve;
   - stronger attackers.
6. **Self-improvement (RSI):** self-training with and without the gate, with per-round curves. *(If R1 fails, this section becomes a short "limitations and future work" paragraph.)*
7. **Limitations:** small models, templated facts, simple attackers, the update rate.
8. **Conclusion.**

Appendix: per-seed tables, all hyperparameters (`GT`, `T0`, `FAM_POS`), world statistics, compute used (one 16 GB consumer GPU, which is a selling point), and the code release.

**Figures (6 at most):**
1. The method diagram.
2. Lies adopted against updates learned, a scatter with every method (the "money plot").
3. Ablation bars.
4. Trust over rounds per source type (liars collapse, reliable sources rise).
5. Undo: lies adopted over rounds, with and without undo, part-time liars.
6. RSI: known-fact accuracy over self-training rounds, gate against no gate.

---

## 5. Where to submit

- **arXiv preprint first**, as soon as items 1, 2 and 6 of section 3 are done. It gives a citable result for jobs and investors right away.
- **Then:** ICLR, NeurIPS or ICML main track if the RSI results and the 1.5B model hold. Otherwise ACL or EMNLP (fits the knowledge and continual-learning angle), or a NeurIPS / ICLR workshop on continual learning, data-centric ML or AI safety as a fast first venue.
- Check the current deadlines when ready. Keep the code release clean, with one command per table.

---

## 6. Instructions for whoever writes (person or Claude)

1. **Start from the numbers, not the prose:** build every table from `results/stage2_all_runs.csv` (and newer runs) with a script, so the numbers in the paper are reproducible.
2. **Per-seed values in the appendix** for every number in the main text.
3. **Say exactly what each baseline does,** and give the baselines a fair tuning sweep. Reviewers check this.
4. **State the limits plainly:** small model, templated facts, simple attackers, about 50 % update rate.
5. **Name the methods consistently:**
   - "Prabhu Gate" for the trust gate (consensus + grudge + undo);
   - "PRABHU" for the growing network.

   Sanjith is first author.
6. **Keep it short and sharp:** one headline result, one mechanism, one money plot.

---

## 7. Timeline (rough)

| Week | Work |
|---|---|
| 1 | Finish the Qwen comparison, run RSI R1, run the safety–plasticity sweep |
| 2 | Qwen 1.5B runs, a CounterFact-style subset, one stronger attacker |
| 3 | Write the draft, make the figures, put the appendix together |
| 4 | Internal review, polish, post to arXiv, choose the venue |
