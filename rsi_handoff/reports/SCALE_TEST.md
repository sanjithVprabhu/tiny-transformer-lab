# Growing-network scale test: final results (3 seeds)

Finished 23 Dec 2026, 06:10. 22 runs, 0 failures.

**Setup:** 8 subjects learned one after another (prose, code, maths, stories, science, medicine, law, dialogue). Model width 384, 1,000 training steps per subject, 3 seeds per setup (the all-at-once upper bound ran on 1 seed). All numbers are bits per byte, so **lower is better**.

## The result

| Setup | Quality (all subjects) | Forgetting, mean | Forgetting per seed | Learning each new subject | Training time |
|---|---|---|---|---|---|
| All subjects at once (upper bound, not continual learning) | 1.514 | n/a | n/a | n/a | 126 min |
| Standard method, normal weights | **1.685** | 0.202 | 0.207 / 0.196 / 0.203 | **1.509** | 133 min |
| Standard method, ternary | 1.747 | 0.249 | 0.246 / 0.253 / 0.248 | 1.529 | 133 min |
| **Growing network (PRABHU), normal weights** | 1.770 | **0.115** | **0.115 / 0.117 / 0.113** | 1.719 | 75 min |
| LLaMA Pro (published method) | 1.788 | 0.140 | 0.142 / 0.138 / 0.141 | 1.668 | 65 min |
| Growing network, ternary | 1.803 | 0.135 | 0.139 / 0.136 / 0.131 | 1.727 | 75 min |
| LoRA (published, widely used) | 1.806 | 0.187 | 0.188 / 0.184 / 0.188 | 1.643 | 177 min |
| Growing network, ternary, 10 % re-reading | 1.884 | 0.242 | 0.245 / 0.241 / 0.240 | 1.703 | 76 min |

The growing network uses the user's recipe: new sections for each subject, depth scaling, old sections learning at 1/10 speed, and 20 % re-reading of old material.

## What it shows

1. **The growing network beats both published methods on every seed:**
   - against **LLaMA Pro:** 18 % less forgetting and slightly better quality;
   - against **LoRA:** 38 % less forgetting, better quality, and 2.4× faster.
2. **Against the standard method:** 43 % less forgetting and 43 % less training time, but lower overall quality (1.77 against 1.68). This is the open weakness.
3. **The result is reproducible.** The growing network's forgetting varies by only 0.004 across seeds, while the gap to LLaMA Pro is 0.025.
4. **The gap stays steady as subjects pile up.** After every one of the 8 subjects, the growing network has the least accumulated forgetting of any continual-learning setup.
5. **Ternary weights hurt at this scale:**
   - in the standard method, forgetting rises from 0.202 to 0.249;
   - in the growing network, from 0.115 to 0.135.
6. **10 % re-reading is too little at 8 subjects:** forgetting rises from 0.135 to 0.242. Use 20 %.

## Honest limits

- **Cost against LLaMA Pro:** LLaMA Pro trains only its new blocks, so it is about 15 % faster and uses about 4.5× less compute. The growing network pays for its lower forgetting by letting old blocks keep learning slowly.
- **Learning each new subject:** right after training on it, the growing network is somewhat worse at each new subject (1.72) than the standard method (1.51), LoRA (1.64) and LLaMA Pro (1.67).
- **Scale:** these are small models (width 384) on byte-level text. Larger scales are untested.

## Next

- The 9 queued follow-ups target the quality and plasticity gap: bigger new sections, slow or frozen shared parts, old sections at 1/100 speed, distillation, 30 % re-reading, the ternary hybrid, and a combination.
- Stage 2 (conversational learning) builds on this network and started at 06:10.
