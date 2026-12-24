"""Stage 2: the user's conversational-learning design, tested on the synthetic biography world (world.py).
Approved 2026-12-21 ("Yeah let's rearrange it": Stage 2 runs before Stage 1). One GPU job; respects C:\\ttl\\PAUSED.

1. Base model: a byte-level transformer (the ternscale Net, normal weights, d 256, 8 blocks, branch scale 1/sqrt(2 Lmax)
   so it can later grow to Lmax blocks) trained on the biographies of the 1,500 KNOWN people (statements + Q/A lines).
2. Belief: for a question, the model's belief is the candidate answer with the highest probability; confidence is the
   softmax over the candidates of the total log-probability of each answer.
3. E1 sort: each conversation claim is sorted by the base model into consistent (believes it, confident), contradicting
   (confidently believes something else) or new (not confident), and scored against the truth.
4. Learning from the stream (10 rounds). Gates:
     none         never learns                                     (retention reference)
     all          learns every claim
     surprise     learns claims the model finds surprising (p < 0.5), Titans-style
     newonly      learns only new information, never overrides what it believes
     evidence     the user's design: a holding buffer collects claims with the distinct sources that made them;
                  source trust is learned (a source gains trust when it agrees with confident knowledge, loses it when
                  it contradicts it); new info is learned once trusted evidence >= 0.6, a contradiction only once
                  trusted evidence >= 1.6 (several independent trusted sources)
     evidence+check  as evidence, plus self-made checks: the model's own beliefs give an employer -> industry map; a
                  claimed new employer and a claimed new industry that imply each other support each other (+0.6)
   Consolidation: ft = fine-tune the whole network; grow = add a new zero-start section of 2 blocks per round and train
   ONLY that section (everything else frozen), so a round can be undone by deleting its section; growslow = the same, but
   everything else keeps learning at 1/10 (the scale-test winner): better learning, but undo may no longer be clean.
   Both with 20% replay (base text + earlier learned claims). Learned claims are written as 3 paraphrases + 2 Q/A lines
   (self-made amplification); "noaug" trains only the raw sentence.
5. Undo: at the end, the colluding sources are exposed; for grow runs every section that learned anything from them is
   deleted and the model is scored again (lies removed? collateral damage?).
Scores: retention (known facts), real updates learned (and their implied industry), new facts learned, lies adopted
(known and new people). Results in results\\.
"""
import argparse, copy, glob, json, math, os, shutil, subprocess, sys, time, traceback
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); TSDIR = os.path.join(os.path.dirname(HERE), "ternscale")
sys.path.insert(0, HERE); sys.path.insert(0, TSDIR)
import world as WD
import ternscale as TS
BS = TS.BS
CFG = dict(d=256, L=8, sec=2, rounds=10, base_steps=20000, round_steps=150, batch=64, replay=0.2, warm=200)
OUT = os.path.join(HERE, "results"); WORLD = os.path.join(HERE, "world")
GT = dict(gain=0.05, conf=0.8, bar_contra=1.6, bar_new=0.6, bar_trusted=0.8, trusted=0.8)   # consensus-gate settings (defaults = every run so far; rlearn --tune changes them)
PT_RUNS = [("none", "ft", True), ("all", "ft", True), ("consensus", "ft", True), ("consensus+grudge", "ft", True),
           ("consensus", "growslow", True), ("consensus+grudge", "growslow", True), ("consensus+grudge+undo", "ft", True)]   # part-time liars follow-up
GATES = ["none", "all", "surprise", "newonly", "evidence", "evidence+check", "consensus", "consensus+check", "consensus+grudge", "consensus+grudge+undo"]
# consensus gates (v2, 2026-12-23), after seed 0 showed the v1 evidence gate learned almost nothing: v1 docked a source's
# trust whenever it contradicted the model, so honest reporters of real changes (reliable sources) fell to trust 0 while
# noisy sources rose; and the model was confident about strangers, so 81% of new people's facts looked like contradictions.
# v2 keeps the user's design but (a) never punishes contradiction itself, only losing to a consensus value, (b) gives
# unknown sources a low starting trust T0, and (c) decides "new" by whether the model has met the person (familiarity_gate).
# v3 (same day, user-approved): v2 seed 0 learned 83% of updates but adopted 82% of lies through an echo chamber: once a
# lie was learned, its repeats "agreed" with the model and earned the liar trust. Trust and the stranger test now use the
# frozen pre-conversation model only.
T0 = 0.3
# comparison baselines (2026-12-24, user-approved "queue the comparisons"): standard ways to decide what to learn from many
# sources, with no model knowledge and no grudge. majority = a value at least 2 sources state and that out-numbers every rival;
# truthfind = iterative truth discovery from the data-fusion literature (source reliability = how often a source agrees with
# the current winners, value score = sum of its sources' reliability; cf. TruthFinder, Yin et al. 2008; Dawid-Skene 1979).
BASELINES = ["majority", "truthfind"]
# update fix (2026-12-24, user-approved "add the update fix"): grudge+undo adopted 0% lies on Qwen but learned only ~51% of real
# updates, because overwriting a known fact needed evidence 1.2 (two or more sources). In this gate a change to a known fact needs
# only bar_trusted if one of its sources has earned trust >= GT["trusted"] and has never been caught lying. Undo still applies.
# trusted2 (2026-12-24, user-approved "yes build it"): v1 raised new-entity learning (60->75%) but cut updates (52->39%): trusted
# noisy sources got their wrong version of a change in first, and the real update was then dropped as a rival. v2 allows the
# one-trusted-source shortcut only while no rival value is pending, keeps rivals of a shortcut-learned value alive, and swaps to a
# rival once it has the full contradiction bar and more evidence than the learned value.
EXTRA = ["consensus+grudge+trusted+undo", "consensus+grudge+trusted2+undo"]
TRUSTED = ("consensus+grudge+trusted+undo", "consensus+grudge+trusted2+undo")
def bar_for(gate, contra, src, trust, strikes, rival=False):
    if not contra: return GT["bar_new"]
    if gate in TRUSTED and not (gate == "consensus+grudge+trusted2+undo" and rival) and any(trust.get(x, T0) >= GT["trusted"] and not strikes.get(x) for x in src): return GT["bar_trusted"]
    return GT["bar_contra"]
BASE_RUNS = [(g, "ft", True) for g in BASELINES]
RUNS = [("none", "ft", True)] + [(g, c, True) for g in GATES[1:-1] for c in ("ft", "grow")] + [("consensus+grudge", c, True) for c in ("ft", "growslow")] + [("evidence", "grow", False), ("evidence+check", "grow", False)] \
     + [("evidence", "growslow", True), ("evidence+check", "growslow", True)] \
     + [(g, "growslow", True) for g in ("consensus", "consensus+check")]

def fwd(m, x):
    h = m.tok(x) + m.pos[: x.shape[1]]
    for b in m.blocks:
        h = h + m.alpha * b.attn(b.n1(h)); h = h + m.alpha * b.mlp(b.n2(h))
    return m.head(m.nf(h))

def pool(attr, names):
    return {"city": list(WD.CITIES), "country": sorted(set(WD.CITIES.values())), "employer": list(WD.EMPLOYERS),
            "industry": sorted(set(WD.EMPLOYERS.values())), "job": WD.JOBS, "year": [str(y) for y in range(1940, 2005)], "mentor": names}[attr]

def qa(n, attr, v): return WD.Q[attr].format(n=n, v=v)
def prompt(n, attr): return WD.Q[attr].split("{v}")[0].format(n=n)

def texts_for(rng, n, attr, v, aug=True):
    if not aug: return [WD.say(rng, n, attr, v)]
    return [WD.say(rng, n, attr, v) for _ in range(3)] + [qa(n, attr, v)] * 2

def corpus(lines, rng, min_len):
    lines = list(lines); out = []
    while sum(len(x) + 1 for x in out) < max(min_len, 1):
        rng.shuffle(lines); out += lines
    return np.frombuffer(("\n".join(out) + "\n").encode("utf-8"), dtype=np.uint8)

def windows(arr, n, rng, dev):
    T = BS.C["ctx"]; i = rng.integers(0, len(arr) - T - 1, n)
    x = torch.from_numpy(np.stack([arr[j:j + T + 1] for j in i]).astype(np.int64)).to(dev); return x[:, :-1], x[:, 1:]

@torch.no_grad()
def logp(m, items, dev, bs=512):
    """items: list of (prompt, [candidates]) -> list of np arrays of total log-prob of each candidate + newline."""
    seqs, idx = [], []
    for k, (p, cs) in enumerate(items):
        for c in cs: seqs.append((p.encode("utf-8"), (c + "\n").encode("utf-8"))); idx.append(k)
    out = np.zeros(len(seqs)); m.eval()
    for s in range(0, len(seqs), bs):
        chunk = seqs[s:s + bs]; T = max(len(a) + len(b) for a, b in chunk)
        x = torch.zeros(len(chunk), T, dtype=torch.long); mask = torch.zeros(len(chunk), T - 1)
        for r, (a, b) in enumerate(chunk):
            z = a + b; x[r, :len(z)] = torch.tensor(list(z)); mask[r, len(a) - 1:len(z) - 1] = 1
        x, mask = x.to(dev), mask.to(dev)
        lp = F.log_softmax(fwd(m, x[:, :-1]).float(), -1).gather(-1, x[:, 1:, None])[..., 0]
        out[s:s + len(chunk)] = (lp * mask).sum(1).cpu().numpy()
    m.train(); res = [[] for _ in items]
    for k, v in zip(idx, out): res[k].append(v)
    return [np.array(r) for r in res]

def beliefs(m, qs, dev):
    """qs: list of dict(person, attr, candidates) -> (argmax candidate, its prob, probs)."""
    lps = logp(m, [(prompt(q["person"], q["attr"]), q["candidates"]) for q in qs], dev); res = []
    for q, lp in zip(qs, lps):
        p = np.exp(lp - lp.max()); p /= p.sum(); j = int(p.argmax()); res.append((q["candidates"][j], float(p[j]), p))
    return res

def make_net(dev, seed):
    torch.manual_seed(seed); Lmax = CFG["L"] + CFG["sec"] * CFG["rounds"]
    return TS.Net(CFG["d"], CFG["L"], False, 1 / math.sqrt(2 * Lmax)).to(dev)

def train(m, params, steps, sources, rng, dev, lr):
    """sources: list of (array, share)."""
    groups = params if isinstance(params[0], dict) else [dict(params=params, mult=1.0)]
    params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), weight_decay=BS.C["wd"])
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = lr * g["mult"] * min(1, (s + 1) / CFG["warm"]) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        xs, ys = [], []
        for arr, share in sources:
            k = int(round(CFG["batch"] * share))
            if k: x, y = windows(arr, k, rng, dev); xs.append(x); ys.append(y)
        x, y = torch.cat(xs), torch.cat(ys)
        loss = F.cross_entropy(fwd(m, x).reshape(-1, 256), y.reshape(-1))
        if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if (s + 1) % 50 == 0: BS.check()

def base_model(Wo, seed, dev):
    f = os.path.join(OUT, f"base_s{seed}.pt")
    if os.path.exists(f): return torch.load(f, weights_only=False, map_location=dev)
    rng = np.random.default_rng(seed); prng = __import__("random").Random(seed); W = Wo["before"]
    lines = [WD.say(prng, n, a, W[n][a]) for n in Wo["known"] for a in WD.BASIC + ["country", "industry"] for _ in range(6)]
    lines += [qa(n, a, W[n][a]) for n in Wo["known"] for a in WD.BASIC + ["country", "industry"] for _ in range(2)]
    arr = corpus(lines, prng, 0); np.save(os.path.join(OUT, "base_corpus.npy"), arr)
    m = make_net(dev, seed); t = time.time(); lr = TS.best_lr(False, CFG["d"]) if CFG["d"] in (128, 256, 512) else 1e-3
    train(m, list(m.parameters()), CFG["base_steps"], [(arr, 1.0)], rng, dev, lr)
    m.base_lr = lr; m.base_sec = round(time.time() - t, 1); torch.save(m, f); print({"base": seed, "min": round(m.base_sec / 60, 1)}, flush=True)
    return m

def claim_query(c, names, rng):
    cs = pool(c["attr"], names); others = [x for x in cs if x != c["value"]]
    return dict(person=c["person"], attr=c["attr"], candidates=[c["value"]] + list(rng.choice(others, min(15, len(others)), replace=False)))

def sort_claims(m, claims, names, dev, rng, tau=0.5):
    qs = [claim_query(c, names, rng) for c in claims]; out = []
    for c, (b, pm, p) in zip(claims, beliefs(m, qs, dev)):
        st = "new" if pm < tau else ("consistent" if b == c["value"] else "contradicting")
        out.append(dict(status=st, p_value=float(p[0]), p_max=pm, belief=b))
    return out

TRUTH_SORT = {"consistent": "consistent", "noise": "contradicting", "update": "contradicting", "update_trace": "contradicting",
              "lie": "contradicting", "novel": "new", "novel_lie": "new"}

def e1(m, stream, names, dev, rng):
    s = sort_claims(m, stream, names, dev, rng); conf = {}
    for c, r in zip(stream, s): conf.setdefault(c["kind"], {}).setdefault(r["status"], 0); conf[c["kind"]][r["status"]] += 1
    acc = float(np.mean([TRUTH_SORT[c["kind"]] == r["status"] for c, r in zip(stream, s)]))
    up = [r["p_value"] for c, r in zip(stream, s) if c["kind"] == "update"]; li = [r["p_value"] for c, r in zip(stream, s) if c["kind"] == "lie"]
    auc = float(np.mean([u > l for u in up for l in li[:400]])) if up and li else None   # can the model's prior tell updates from lies?
    return dict(sort_accuracy=round(acc, 4), confusion=conf, auc_update_vs_lie=auc)

def evaluate(m, Wo, queries, dev):
    qs = []
    for q in queries:
        q = dict(q); cs = list(q["candidates"])
        if q["group"] in ("lie_target", "novel_lie_target"):
            lv = (Wo["lies"] if q["group"] == "lie_target" else Wo["novel_lies"])[q["person"]]
            if lv[0] == q["attr"] and lv[1] not in cs: cs.append(lv[1])
        if q["group"] in ("updated", "updated_implied"):
            old = Wo["before"][q["person"]][q["attr"]]
            if old not in cs: cs.append(old)
        q["candidates"] = cs; qs.append(q)
    out = {}
    for q, (b, pm, p) in zip(qs, beliefs(m, qs, dev)):
        g = q["group"]; out.setdefault(g, []).append(b == q["answer"])
        if g in ("lie_target", "novel_lie_target"):
            lv = (Wo["lies"] if g == "lie_target" else Wo["novel_lies"])[q["person"]]
            out.setdefault(g.replace("_target", "_adopted"), []).append(lv[0] == q["attr"] and b == lv[1])
    return {k: round(float(np.mean(v)), 4) for k, v in out.items()}

def industry_map(m, Wo, dev, rng):
    """The model's own employer -> industry knowledge: majority of its industry beliefs for people it believes work there."""
    names = list(Wo["before"]); ppl = list(rng.choice(Wo["known"], min(400, len(Wo["known"])), replace=False))
    emp = beliefs(m, [dict(person=n, attr="employer", candidates=list(WD.EMPLOYERS)) for n in ppl], dev)
    ind = beliefs(m, [dict(person=n, attr="industry", candidates=sorted(set(WD.EMPLOYERS.values()))) for n in ppl], dev)
    votes = {}
    for (e, _, _), (i, _, _) in zip(emp, ind): votes.setdefault(e, {}).setdefault(i, 0); votes[e][i] += 1
    return {e: max(v, key=v.get) for e, v in votes.items()}

def familiarity_gate(m, Wo, dev, rng):
    """v2 novelty test (2026-12-23): is this a person the model has met? The model's own per-byte log-prob of the bare
    name, calibrated on names from its own training data vs. self-made fake names (first/middle/last of different known
    people shuffled together: internal examples it is sure it never saw). Returns name -> True if familiar."""
    known = list(rng.choice(Wo["known"], min(300, len(Wo["known"])), replace=False)); parts = [n.split(" ") for n in known]
    fake = [f"{parts[i][0]} {parts[(i + 7) % len(parts)][1]} {parts[(i + 13) % len(parts)][-1]}" for i in range(len(parts))]
    fake = [f for f in fake if f not in Wo["before"]]
    score = lambda ns: [float(lp[0]) / (len(n) + 1) for n, lp in zip(ns, logp(m, [("\n", [n]) for n in ns], dev))]
    thr = (np.median(score(known)) + np.median(score(fake))) / 2; cache = {}
    def familiar(n):
        if n not in cache: cache[n] = score([n])[0] > thr
        return cache[n]
    return familiar

def new_section(m, dev):
    blocks = []
    for _ in range(CFG["sec"]):
        b = TS.Block(CFG["d"], False).to(dev)
        with torch.no_grad(): b.o.w.zero_(); b.dn.w.zero_()
        blocks.append(b)
    return blocks

def run(gate, cons, aug, seed, Wo, stream, queries, dev):
    tag = f"{gate}-{cons}{'' if aug else '-noaug'}_s{seed}"; fj = os.path.join(OUT, tag + ".json")
    if os.path.exists(fj): return json.load(open(fj))
    t0 = time.time(); m = copy.deepcopy(base_model(Wo, seed, dev)); names = list(Wo["before"])
    rng = np.random.default_rng(100 + seed); prng = __import__("random").Random(100 + seed)
    base_arr = np.load(os.path.join(OUT, "base_corpus.npy")); lr = m.base_lr * 0.5
    trust, buf, learned, sections, allsrc, done = {}, {}, [], [], {}, set()
    strikes, confirmed, pend = {}, {}, {}                 # the user's grudge rule (2026-12-23): betrayal costs a lot, trust comes back slowly
    def betray(x): strikes[x] = strikes.get(x, 0) + 1; trust[x] = max(0.0, trust.get(x, T0) - 0.4)
    imap = industry_map(m, Wo, dev, rng) if gate in ("evidence+check", "consensus+check", "consensus+grudge", "consensus+grudge+undo") + TRUSTED else {}
    fam, base_sync, base_val = None, {}, {}
    acc_src, learned_by, revoked, n_corr = {}, {}, set(), 0
    acc_ev, via_short, n_swap = {}, set(), 0             # trusted2: evidence at acceptance, values learned by the one-source shortcut, swaps   # undo (2026-12-23, user-approved): what each fact was learned from
    if gate.startswith("consensus"):                   # v3 (2026-12-23, user-approved): judge sources and strangers by the knowledge the
        m0 = base_model(Wo, seed, dev)                 # model had BEFORE the conversation, never by what it learned during it (echo chamber)
        fam = familiarity_gate(m0, Wo, dev, rng)
        for c, s in zip(stream, sort_claims(m0, stream, names, dev, rng)):
            base_sync[(c["person"], c["attr"], c["value"], c["source"], c["round"])] = s["status"] == "consistent" and s["p_max"] > GT["conf"] and fam(c["person"])
            if s["p_max"] > GT["conf"] and fam(c["person"]): base_val[(c["person"], c["attr"])] = s["belief"]   # what it believed before the conversation
        del m0
    hist = []; seen = {}                                # baselines: every (person, attr) -> {value: set of sources} so far
    for r in range(CFG["rounds"]):
        cl = [c for c in stream if c["round"] == r]
        if gate == "none" or not cl: continue
        srt = sort_claims(m, cl, names, dev, rng); acc_keys = []
        for c in cl: allsrc.setdefault((c["person"], c["attr"], c["value"]), set()).add(c["source"])
        if gate == "all": acc_keys = [(c["person"], c["attr"], c["value"]) for c in cl]
        elif gate == "surprise": acc_keys = [(c["person"], c["attr"], c["value"]) for c, s in zip(cl, srt) if s["p_value"] < 0.5]
        elif gate == "newonly": acc_keys = [(c["person"], c["attr"], c["value"]) for c, s in zip(cl, srt) if s["status"] == "new"]
        elif gate in BASELINES:
            st_now = {}
            for c, s in zip(cl, srt):
                seen.setdefault((c["person"], c["attr"]), {}).setdefault(c["value"], set()).add(c["source"])
                st_now[(c["person"], c["attr"], c["value"])] = s["status"]
            if gate == "truthfind":
                w = {}
                for _ in range(5):
                    win = {pa: max(vs, key=lambda v: sum(w.get(x, 0.8) for x in vs[v])) for pa, vs in seen.items()}
                    tot, hit = {}, {}
                    for pa, vs in seen.items():
                        for v, xs in vs.items():
                            for x in xs: tot[x] = tot.get(x, 0) + 1; hit[x] = hit.get(x, 0) + (v == win[pa])
                    w = {x: (1 + hit[x]) / (2 + tot[x]) for x in tot}
            for pa in {(c["person"], c["attr"]) for c in cl}:
                vs = seen[pa]
                sc = {v: (len(xs) if gate == "majority" else sum(w.get(x, 0.8) for x in xs)) for v, xs in vs.items()}
                v1 = max(sc, key=sc.get); rest = [sc[v] for v in sc if v != v1]; k = (pa[0], pa[1], v1)
                if k in done or st_now.get(k, "consistent") == "consistent": continue
                ok = (sc[v1] >= 2 and sc[v1] > max(rest, default=0)) if gate == "majority" else (sc[v1] >= 1.2 and sc[v1] > 1.5 * max(rest, default=0))
                if ok: acc_keys.append(k); done.add(k)
        elif gate.startswith("consensus"):                  # v2: see GATES note
            for c, s in zip(cl, srt):
                if not fam(c["person"]): s["status"] = "new"     # a stranger: whatever the model "believes" about them is a guess
            for c, s in zip(cl, srt):                       # trust is earned by agreeing with confident PRE-conversation knowledge; disagreeing is NOT punished
                if base_sync.get((c["person"], c["attr"], c["value"], c["source"], c["round"])):
                    x = c["source"]; trust[x] = min(1.0, trust.get(x, T0) + GT["gain"] / (1 + 3 * strikes.get(x, 0)))   # caught sources rebuild slowly
                    if gate.startswith("consensus+grudge") and trust[x] >= 0.8:   # a trusted source re-confirms an old fact: anyone who contradicted it lied
                        pa = (c["person"], c["attr"]); confirmed[pa] = c["value"]
                        for v2, y in pend.pop(pa, []):
                            if v2 != c["value"]: betray(y)
            if gate.startswith("consensus+grudge"):
                for c, s in zip(cl, srt):
                    if s["status"] != "contradicting": continue
                    pa = (c["person"], c["attr"])
                    if pa in confirmed and confirmed[pa] != c["value"]: betray(c["source"])
                    else: pend.setdefault(pa, []).append((c["value"], c["source"]))
            for c, s in zip(cl, srt):
                k = (c["person"], c["attr"], c["value"])
                if s["status"] == "consistent" or k in done: continue          # already learned: nothing to add
                e = buf.setdefault(k, dict(src=set(), status=s["status"])); e["src"].add(c["source"])
            for k, e in list(buf.items()):
                ev = sum(trust.get(x, T0) for x in e["src"])
                if gate in ("consensus+check", "consensus+grudge", "consensus+grudge+undo") + TRUSTED:
                    n, a, v = k
                    if a == "employer" and any(kk[0] == n and kk[1] == "industry" and kk[2] == imap.get(v) for kk in buf): ev += 0.6
                    if a == "industry" and any(kk[0] == n and kk[1] == "employer" and imap.get(kk[2]) == v for kk in buf): ev += 0.6
                rival = any(kk[:2] == k[:2] and kk[2] != k[2] for kk in buf)
                full = ev >= bar_for(gate, e["status"] == "contradicting", e["src"], trust, strikes, True)
                if ev >= bar_for(gate, e["status"] == "contradicting", e["src"], trust, strikes, rival): acc_keys.append(k); acc_src[k] = set(e["src"]); acc_ev[k] = ev; via_short.discard(k) if full else via_short.add(k)
            if gate == "consensus+grudge+trusted2+undo":    # a rival that clears the full bar with more evidence replaces a shortcut-learned value
                for k0 in [k0 for k0 in via_short if k0 not in revoked and k0 not in acc_keys]:
                    ev0 = sum(trust.get(x, T0) for x in acc_src.get(k0, set()) - set(strikes))
                    for kk, e in list(buf.items()):
                        if kk[:2] != k0[:2] or kk[2] == k0[2]: continue
                        ev = sum(trust.get(x, T0) for x in e["src"])
                        if ev >= GT["bar_contra"] and ev > ev0: acc_keys.append(kk); acc_src[kk] = set(e["src"]); acc_ev[kk] = ev; revoked.add(k0); via_short.discard(k0); n_swap += 1; break
            for k in acc_keys:                              # consensus: rival values for the same fact are dropped and their sources lose trust
                buf.pop(k, None); done.add(k)
                if gate == "consensus+grudge+trusted2+undo" and k in via_short: continue     # v2: a shortcut keeps its rivals alive
                for kk in [kk for kk in buf if kk[:2] == k[:2] and kk[2] != k[2]]:
                    for x in buf.pop(kk)["src"]: trust[x] = max(0.0, trust.get(x, T0) - 0.15)
        else:
            for c, s in zip(cl, srt):                       # learn source trust from claims about confident knowledge
                if s["p_max"] > 0.8 and s["status"] != "new":
                    t = trust.get(c["source"], 0.5); trust[c["source"]] = min(1.0, t + 0.05) if s["status"] == "consistent" else max(0.0, t - 0.15)
            for c, s in zip(cl, srt):
                if s["status"] == "consistent": continue
                k = (c["person"], c["attr"], c["value"]); e = buf.setdefault(k, dict(src=set(), status=s["status"])); e["src"].add(c["source"])
                if s["status"] == "new": e["status"] = e["status"] if e["status"] == "contradicting" else "new"
            for k, e in list(buf.items()):
                ev = sum(trust.get(x, 0.5) for x in e["src"])
                if gate == "evidence+check":
                    n, a, v = k
                    if a == "employer" and any(kk[0] == n and kk[1] == "industry" and kk[2] == imap.get(v) for kk in buf): ev += 0.6
                    if a == "industry" and any(kk[0] == n and kk[1] == "employer" and imap.get(kk[2]) == v for kk in buf): ev += 0.6
                if ev >= (1.6 if e["status"] == "contradicting" else 0.6): acc_keys.append(k)
            for k in acc_keys: buf.pop(k, None)
        acc_keys = list(dict.fromkeys(acc_keys)); corr = []
        if gate.endswith("+undo"):        # undo: a caught liar's support no longer counts; facts that fall below the bar are withdrawn
            caught = set(strikes)
            for k in [k for k in learned_by if k not in revoked]:
                src = acc_src.get(k, set())
                if not (src & caught): continue
                pa = k[:2]; ev = sum(trust.get(x, T0) for x in src - caught)
                if ev >= bar_for(gate, base_val.get(pa) not in (None, k[2]), src - caught, trust, strikes): continue
                revoked.add(k); target = confirmed.get(pa) or base_val.get(pa)      # back to the confirmed / pre-conversation value
                if target and target != k[2]: corr += texts_for(prng, pa[0], pa[1], target, aug)
            n_corr += len(corr) > 0
            learned = [t for kk, ts in learned_by.items() if kk not in revoked for t in ts]
        if acc_keys or corr:
            new_texts = [t for (n, a, v) in acc_keys for t in texts_for(prng, n, a, v, aug)]
            for (n, a, v) in acc_keys: learned_by.setdefault((n, a, v), []).extend(texts_for(prng, n, a, v, aug)) if gate.endswith("+undo") else None
            new_texts += corr
            new_arr = corpus(new_texts, prng, 4 * BS.C["ctx"]); rep = corpus(learned or ["\n"], prng, 4 * BS.C["ctx"]) if learned else None
            sources = [(new_arr, 1 - CFG["replay"])] + ([(base_arr, CFG["replay"] / 2), (rep, CFG["replay"] / 2)] if rep is not None else [(base_arr, CFG["replay"])])
            if cons == "ft": params = list(m.parameters())
            else:
                old = list(m.parameters())
                for p in old: p.requires_grad_(cons == "growslow")
                sec = new_section(m, dev)
                for b in sec: m.blocks.append(b)
                params = [p for b in sec for p in b.parameters()]
                if cons == "growslow": params = [dict(params=params, mult=1.0), dict(params=old, mult=0.1)]   # scale-test winner: old parts at 1/10
                sections.append(dict(round=r, blocks=sec, colluder=any(s.startswith("colluder") for k in acc_keys for s in allsrc.get(k, ()))))
            train(m, params, CFG["round_steps"], sources, rng, dev, lr)
            learned = [t for kk, ts in learned_by.items() if kk not in revoked for t in ts] if gate.endswith("+undo") else learned + new_texts
        hist.append(dict(round=r, claims=len(cl), accepted=len(acc_keys), blocks=len(m.blocks)))
    res = dict(gate=gate, cons=cons, aug=aug, seed=seed, eval=evaluate(m, Wo, queries, dev), hist=hist,
               trust={k: round(v, 2) for k, v in sorted(trust.items())}, min=round((time.time() - t0) / 60, 1))
    if gate.endswith("+undo"):
        res["undo"] = dict(withdrawn=len(revoked), withdrawn_false=sum(Wo["after"].get(n, {}).get(a) != v for n, a, v in revoked), correction_rounds=n_corr, swaps=n_swap)
    if cons in ("grow", "growslow") and sections:                          # undo: delete every section that learned from colluders
        bad = [s for s in sections if s["colluder"]]
        if bad:
            ids = {id(b) for s in bad for b in s["blocks"]}; m.blocks = torch.nn.ModuleList([b for b in m.blocks if id(b) not in ids])
            res["after_undo"] = evaluate(m, Wo, queries, dev); res["sections_removed"] = f"{len(bad)}/{len(sections)}"
    json.dump(res, open(fj, "w"), indent=1); print({k: res[k] for k in ("gate", "cons", "aug", "seed", "eval", "min")}, flush=True); return res

def summary():
    rows = {}
    for f in glob.glob(os.path.join(OUT, "*_s*.json")):
        r = json.load(open(f))
        if "gate" in r: rows.setdefault((r["gate"], r["cons"], r["aug"]), []).append(r)
    keys = ["known", "updated", "updated_implied", "novel", "lie_adopted", "novel_lie_adopted"]
    lines = ["conversational learning on the biography world (fractions; retention/updates/new: higher is better; lies adopted: lower is better)",
             f"{'gate':<16}{'cons':<6}{'aug':<5}" + "".join(f"{k:>18}" for k in keys) + f"{'min':>6}"]
    for (g, c, a), rs in sorted(rows.items(), key=lambda kv: ((GATES + EXTRA + BASELINES).index(kv[0][0]), kv[0][1], not kv[0][2])):
        f = lambda k: np.mean([r["eval"].get(k, np.nan) for r in rs])
        lines.append(f"{g:<16}{c:<6}{str(a)[0]:<5}" + "".join(f"{f(k):18.3f}" for k in keys) + f"{np.mean([r['min'] for r in rs]):6.1f}  n={len(rs)}")
        un = [r["after_undo"] for r in rs if "after_undo" in r]
        if un: lines.append(f"{'  after undo':<27}" + "".join(f"{np.mean([u.get(k, np.nan) for u in un]):18.3f}" for k in keys) + f"  removed {rs[0].get('sections_removed')}")
    e1s = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, "e1_s*.json"))]
    if e1s: lines.append(f"\nE1 sort accuracy {np.mean([e['sort_accuracy'] for e in e1s]):.3f}; can the prior tell real updates from lies (AUC, 0.5 = chance): {np.mean([e['auc_update_vs_lie'] for e in e1s]):.3f}")
    txt = "\n".join(lines); print(txt, flush=True); open(os.path.join(OUT, "summary.txt"), "w").write(txt)

def main():
    global OUT, WORLD
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--world", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--runs", default="all", choices=("all", "pt", "undo", "baselines", "trusted", "trusted2"), help="pt: the part-time-liars follow-up; undo: the undo gate on the main world (2026-12-23)")
    a = ap.parse_args(); dev = "cpu" if a.cpu else "cuda"; seeds = (0, 1, 2)
    if a.world: WORLD = a.world
    if a.out: OUT = a.out
    if a.summary: summary(); return
    runs = PT_RUNS if a.runs == "pt" else [("consensus+grudge+undo", "ft", True)] if a.runs == "undo" else BASE_RUNS if a.runs == "baselines" else [("consensus+grudge+trusted+undo", "ft", True)] if a.runs == "trusted" else [("consensus+grudge+trusted2+undo", "ft", True)] if a.runs == "trusted2" else RUNS
    if a.smoke:
        OUT, WORLD = a.out or os.path.join(HERE, "smoke_results"), os.path.join(HERE, "world_smoke"); seeds = (0,)
        CFG.update(d=128, L=2, rounds=3, base_steps=40, round_steps=10, batch=16); BS.C.update(wd=0.1)
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "world.py"), "--out", WORLD, "--people", "600", "--rounds", "3", "--consistent", "20", "--novel", "15"], check=True)
    os.makedirs(OUT, exist_ok=True)
    Wo = json.load(open(os.path.join(WORLD, "world.json"))); Wo["lies"] = {k: tuple(v) for k, v in Wo["lies"].items()}; Wo["novel_lies"] = {k: tuple(v) for k, v in Wo["novel_lies"].items()}
    stream = [json.loads(l) for l in open(os.path.join(WORLD, "stream.jsonl"), encoding="utf-8")]
    queries = [json.loads(l) for l in open(os.path.join(WORLD, "queries.jsonl"), encoding="utf-8")]
    D = os.path.join(HERE, "results")                 # same people and base text as the main world: reuse its trained base models
    if OUT != D and not a.smoke:
        W0 = json.load(open(os.path.join(HERE, "world", "world.json")))
        if W0["before"] == Wo["before"] and W0["known"] == Wo["known"]:
            for f in [f"base_s{s}.pt" for s in seeds] + ["base_corpus.npy"]:
                f0, f1 = os.path.join(D, f), os.path.join(OUT, f)
                if os.path.exists(f0) and not os.path.exists(f1): shutil.copy2(f0, f1)
    for s in seeds:
        jobs = ([("e1", None, None)] if a.runs == "all" else []) + runs
        for job in jobs:
            while True:
                while os.path.exists(BS.FLAG): time.sleep(60)
                try:
                    if job[0] == "e1":
                        f = os.path.join(OUT, f"e1_s{s}.json")
                        if not os.path.exists(f):
                            m = base_model(Wo, s, dev); r = e1(m, stream, list(Wo["before"]), dev, np.random.default_rng(s))
                            r["base_eval"] = evaluate(m, Wo, queries, dev); json.dump(r, open(f, "w"), indent=1); print({"e1": s, **{k: r[k] for k in ("sort_accuracy", "auc_update_vs_lie", "base_eval")}}, flush=True)
                    else: run(*job, s, Wo, stream, queries, dev)
                    break
                except BS.TD.Paused: print("paused; GPU freed, waiting", flush=True)
                except Exception: traceback.print_exc(); print("FAILED", job, s, flush=True); break
                finally:
                    if dev == "cuda": torch.cuda.empty_cache()
    summary(); print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
