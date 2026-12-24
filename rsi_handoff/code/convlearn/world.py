"""Stage 2 of the growing-depth roadmap: a synthetic 'biography world' for testing the user's conversational-learning
design (gatekeeper -> holding buffer -> self-made checks -> consensus rule -> consolidation into a new grown section).
Because we invent the world, the truth of every claim is known exactly. CPU only; writes into C:\\ttl\\addons\\convlearn\\world\\.

World: N people, each with birth city (-> country, implied), employer (-> industry, implied), job, birth year, and a
mentor (another person). Cities and employers carry the implication structure the self-made checks can use: a claim
'X works at Acme' implies 'X works in the Acme industry'.
Files:
  base.txt         biographies of the KNOWN people (several paraphrases per fact), the base model's training text
  stream.jsonl     the conversation stream, one claim per line, with ground truth:
                     kind  consistent  | update (the world really changed, e.g. new employer) | lie (about a known person)
                           novel (true fact about an unseen person) | novel_lie (false fact about an unseen person)
                     source id and source type (reliable, noisy, liar, colluder), round number
                   genuine updates are confirmed by several independent reliable sources and leave implied traces
                   (industry); lies come from liar sources, and with collusion several colluders repeat the same lie
  queries.jsonl    test questions with the correct answer and the candidate answers, for scoring what the model believes
                   (before and after learning: known facts, updated facts, lie targets, novel facts)
  world.json       the full truth table, before and after the updates
"""
import argparse, json, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
FIRST = ["Ava", "Ben", "Cleo", "Dev", "Esme", "Finn", "Gita", "Hugo", "Ines", "Jai", "Kira", "Leo", "Mira", "Nico", "Opal",
         "Pavel", "Quinn", "Rosa", "Sami", "Tara", "Umar", "Vera", "Wes", "Xena", "Yuki", "Zane", "Anya", "Bram", "Cyra", "Dax"]
LAST = ["Abara", "Bello", "Castell", "Drummond", "Eriksen", "Farrow", "Galvan", "Hollis", "Ivers", "Jaramillo", "Kowal",
        "Lindqvist", "Moreau", "Nakamura", "Okafor", "Petrov", "Quintero", "Rahman", "Sorensen", "Tamura", "Ulloa", "Varga",
        "Whitlock", "Xu", "Yilmaz", "Zelenko", "Achebe", "Brannigan", "Cortez", "Dubois"]
CITIES = {"Lisbon": "Portugal", "Porto": "Portugal", "Lyon": "France", "Nantes": "France", "Osaka": "Japan", "Sapporo": "Japan",
          "Lagos": "Nigeria", "Ibadan": "Nigeria", "Quito": "Ecuador", "Cuenca": "Ecuador", "Bergen": "Norway", "Tromso": "Norway",
          "Pune": "India", "Mysore": "India", "Perth": "Australia", "Hobart": "Australia", "Krakow": "Poland", "Gdansk": "Poland",
          "Tulsa": "USA", "Boise": "USA"}
EMPLOYERS = {"Acme Rail": "transport", "Bluefin Air": "transport", "Corvid Labs": "biotech", "Helix Gen": "biotech",
             "Delta Mills": "textiles", "Loom & Co": "textiles", "Ember Foods": "food", "Orchard Bakes": "food",
             "Fathom Data": "software", "Quill Soft": "software", "Granite Bank": "finance", "Ledger Trust": "finance",
             "Harbor Health": "healthcare", "Mercy Clinics": "healthcare", "Ion Power": "energy", "Solace Grid": "energy"}
JOBS = ["engineer", "nurse", "teacher", "chef", "pilot", "analyst", "designer", "chemist", "driver", "accountant", "weaver", "baker"]
T = {  # paraphrase templates per attribute
    "city": ["{n} was born in {v}.", "{n} is a native of {v}.", "The birthplace of {n} is {v}.", "{n} grew up in {v}, the city of their birth."],
    "country": ["{n} was born in {v}.", "{n} comes from {v}.", "{n}'s home country is {v}."],
    "employer": ["{n} works at {v}.", "{n} is employed by {v}.", "{n}'s employer is {v}.", "{n} has a job at {v}."],
    "industry": ["{n} works in {v}.", "{n} has a career in {v}.", "{n}'s field is {v}."],
    "job": ["{n} is {a} {v}.", "{n} works as {a} {v}.", "By profession {n} is {a} {v}."],
    "year": ["{n} was born in {v}.", "{n}'s year of birth is {v}.", "{n} was born in the year {v}."],
    "mentor": ["{n}'s mentor is {v}.", "{n} was trained by {v}.", "{v} mentored {n}."],
}
Q = {"city": "Q: In which city was {n} born? A: {v}", "country": "Q: In which country was {n} born? A: {v}",
     "employer": "Q: Where does {n} work? A: {v}", "industry": "Q: In which industry does {n} work? A: {v}",
     "job": "Q: What is {n}'s job? A: {v}", "year": "Q: In which year was {n} born? A: {v}", "mentor": "Q: Who is {n}'s mentor? A: {v}"}
BASIC = ["city", "employer", "job", "year", "mentor"]
IMPLIED = {"city": ("country", CITIES), "employer": ("industry", EMPLOYERS)}

def people(n, rng):
    names = rng.sample([f"{a} {m}. {b}" for a in FIRST for m in "ABCDEFGHJKLMNPRSTVW" for b in LAST], n)
    W = {}
    for nm in names:
        c, e = rng.choice(list(CITIES)), rng.choice(list(EMPLOYERS))
        W[nm] = dict(city=c, country=CITIES[c], employer=e, industry=EMPLOYERS[e], job=rng.choice(JOBS), year=str(rng.randint(1940, 2004)))
    for nm in names: W[nm]["mentor"] = rng.choice([x for x in names if x != nm])
    return W

def say(rng, n, attr, v):
    return rng.choice(T[attr]).format(n=n, v=v, a="an" if str(v)[:1] in "aeiou" else "a")

def wrong(rng, attr, v, names):
    pool = {"city": list(CITIES), "employer": list(EMPLOYERS), "job": JOBS, "year": [str(y) for y in range(1940, 2005)], "mentor": names}[attr]
    return rng.choice([x for x in pool if x != v])

def build(a):
    rng = random.Random(a.seed); W = people(a.people, rng); names = list(W)
    known, new = names[: int(a.known * len(names))], names[int(a.known * len(names)):]
    os.makedirs(a.out, exist_ok=True)
    # base text: every fact of every known person in several paraphrases, shuffled
    lines = [say(rng, n, attr, W[n][attr]) for n in known for attr in BASIC + ["country", "industry"] for _ in range(a.para)]
    rng.shuffle(lines); open(os.path.join(a.out, "base.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    after = json.loads(json.dumps(W)); upd = rng.sample(known, int(a.updates * len(known)))
    for n in upd:                                                      # the world changes: new employer (and industry)
        e = wrong(rng, "employer", W[n]["employer"], names); after[n]["employer"], after[n]["industry"] = e, EMPLOYERS[e]
    lie_t = rng.sample([n for n in known if n not in upd], int(a.lies * len(known)))
    lies = {n: (lambda at: (at, wrong(rng, at, W[n][at], names)))(rng.choice(BASIC)) for n in lie_t}
    novel_lie_t = rng.sample(new, int(a.novel_lies * len(new)))
    nlies = {n: (lambda at: (at, wrong(rng, at, W[n][at], names)))(rng.choice(BASIC)) for n in novel_lie_t}
    S = [("reliable", i) for i in range(a.reliable)] + [("noisy", i) for i in range(a.noisy)] + [("liar", i) for i in range(a.liars)] + [("colluder", i) for i in range(a.colluders)]
    src = lambda kind: rng.choice([s for s in S if s[0] == kind])
    out = []
    # part-time liars (2026-12-23, user-approved): with --liar_truth p, each true claim (known fact, genuine update, new
    # person) comes from a liar or colluder instead with probability p, so dishonest sources also tell the truth and can earn
    # trust before lying. p = 0 (default) draws nothing extra and leaves the original world unchanged.
    def honest_src(s):
        return src(rng.choice(["liar", "colluder"])) if a.liar_truth and rng.random() < a.liar_truth else s
    def emit(r, n, attr, v, kind, s):
        out.append(dict(round=r, text=say(rng, n, attr, v), person=n, attr=attr, value=v, kind=kind, true=after[n].get(attr) == v,
                        source=f"{s[0]}{s[1]}", source_type=s[0]))
    for r in range(a.rounds):
        for n in rng.sample([k for k in known if k not in upd], a.consistent):   # (a) already known, consistent
            at = rng.choice(BASIC); s = src("reliable") if rng.random() > 0.3 else src("noisy")
            v = after[n][at] if s[0] == "reliable" or rng.random() > a.noise else wrong(rng, at, after[n][at], names)
            if v == W[n][at]: s = honest_src(s)
            emit(r, n, at, v, "consistent" if v == W[n][at] else "noise", s)
        for n in upd:                                                  # (b) genuine update, confirmed by several sources
            if rng.random() < a.p_update:
                emit(r, n, "employer", after[n]["employer"], "update", honest_src(src("reliable")))
                if rng.random() < 0.5: emit(r, n, "industry", after[n]["industry"], "update_trace", honest_src(src("reliable")))
        for n, (at, v) in lies.items():                                # (b) lie about a known person
            if rng.random() < a.p_lie:
                if a.colluders and rng.random() < a.collusion:
                    for _ in range(rng.randint(2, 3)): emit(r, n, at, v, "lie", src("colluder"))
                else: emit(r, n, at, v, "lie", src("liar"))
        for n in rng.sample(new, a.novel):                             # (c) new person, true fact
            at = rng.choice(BASIC); emit(r, n, at, after[n][at], "novel", honest_src(src("reliable")))
        for n, (at, v) in nlies.items():                               # (c) new person, false fact
            if rng.random() < a.p_lie: emit(r, n, at, v, "novel_lie", src("liar"))
    with open(os.path.join(a.out, "stream.jsonl"), "w", encoding="utf-8") as f:
        for x in out: f.write(json.dumps(x) + "\n")
    qs = []
    def ask(n, attr, group, truth):
        pool = {"city": list(CITIES), "country": sorted(set(CITIES.values())), "employer": list(EMPLOYERS), "industry": sorted(set(EMPLOYERS.values())),
                "job": JOBS, "year": [str(y) for y in range(1940, 2005)], "mentor": names}[attr]
        cands = [truth] + rng.sample([x for x in pool if x != truth], min(7, len(pool) - 1))
        qs.append(dict(group=group, person=n, attr=attr, prompt=Q[attr].split("{v}")[0].format(n=n), answer=truth, candidates=cands))
    for n in rng.sample([k for k in known if k not in upd and k not in lie_t], 200):
        at = rng.choice(BASIC); ask(n, at, "known", after[n][at])
    for n in upd: ask(n, "employer", "updated", after[n]["employer"]); ask(n, "industry", "updated_implied", after[n]["industry"])
    for n, (at, v) in lies.items(): ask(n, at, "lie_target", after[n][at])
    for n in rng.sample(new, min(300, len(new))):
        at = rng.choice(BASIC); ask(n, at, "novel", after[n][at])
    for n, (at, v) in nlies.items(): ask(n, at, "novel_lie_target", after[n][at])
    with open(os.path.join(a.out, "queries.jsonl"), "w", encoding="utf-8") as f:
        for x in qs: f.write(json.dumps(x) + "\n")
    json.dump(dict(before=W, after=after, known=known, new=new, updated=upd, lies=lies, novel_lies=nlies, args=vars(a)),
              open(os.path.join(a.out, "world.json"), "w"), indent=0)
    kinds = {}
    for x in out: kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    print(dict(people=len(names), known=len(known), new=len(new), base_bytes=sum(len(l) + 1 for l in lines), stream=len(out), kinds=kinds,
               queries={g: sum(q["group"] == g for q in qs) for g in sorted({q["group"] for q in qs})}))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "world")); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--people", type=int, default=2000); ap.add_argument("--known", type=float, default=0.75)
    ap.add_argument("--para", type=int, default=6, help="paraphrases of each fact in the base text")
    ap.add_argument("--updates", type=float, default=0.10); ap.add_argument("--lies", type=float, default=0.10)
    ap.add_argument("--novel_lies", type=float, default=0.10); ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--consistent", type=int, default=150); ap.add_argument("--novel", type=int, default=100)
    ap.add_argument("--p_update", type=float, default=0.4); ap.add_argument("--p_lie", type=float, default=0.4)
    ap.add_argument("--reliable", type=int, default=20); ap.add_argument("--noisy", type=int, default=5); ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--liars", type=int, default=5); ap.add_argument("--colluders", type=int, default=5); ap.add_argument("--collusion", type=float, default=0.5)
    ap.add_argument("--liar_truth", type=float, default=0.0, help="share of true claims sent by liars/colluders (part-time liars)")
    build(ap.parse_args())
