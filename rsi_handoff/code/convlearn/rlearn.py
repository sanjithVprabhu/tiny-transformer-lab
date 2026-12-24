"""Real-text test of the user's conversational-learning design (user-approved 2026-12-23: "Yes build it and run it right after").
The same gates as clearn.py (consensus, and consensus + the user's grudge rule), unchanged: clearn.run is reused and only
the model-specific parts are swapped. The model is a real pretrained language model (Qwen2.5-0.5B, trained on real web
text, already on disk in C:\\ttl\\cache), and the facts are real-world facts it already knows: country capitals,
continents, languages and currencies, US state capitals, chemical symbols, companies' home countries. A fact counts as
known only if the model itself picks the right answer out of 16 candidates with confidence above 0.5.
In this world: updates are counterfactual changes declared true (as in model-editing benchmarks such as CounterFact),
reported by reliable sources; lies come from liars and colluders; new entities are invented countries and companies.
--liar_truth 0.3: part-time liars (liars and colluders also send true claims, about 45% of what they say).
One GPU job; respects C:\\ttl\\PAUSED (finished runs are skipped on restart).
"""
import argparse, json, os, random, sys, time, traceback
os.environ.setdefault("HF_HOME", r"C:\ttl\cache\huggingface"); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")     # offline: use the built-in layers, never fetch optional kernels from the Hub
import numpy as np, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import clearn as C
BS = C.BS

COUNTRIES = """France|Paris|Europe|French|euro
Germany|Berlin|Europe|German|euro
Italy|Rome|Europe|Italian|euro
Spain|Madrid|Europe|Spanish|euro
Portugal|Lisbon|Europe|Portuguese|euro
Netherlands|Amsterdam|Europe|Dutch|euro
Greece|Athens|Europe|Greek|euro
Austria|Vienna|Europe|German|euro
Ireland|Dublin|Europe|English|euro
Finland|Helsinki|Europe|Finnish|euro
Sweden|Stockholm|Europe|Swedish|krona
Norway|Oslo|Europe|Norwegian|krone
Denmark|Copenhagen|Europe|Danish|krone
Poland|Warsaw|Europe|Polish|zloty
Hungary|Budapest|Europe|Hungarian|forint
Czech Republic|Prague|Europe|Czech|koruna
Romania|Bucharest|Europe|Romanian|leu
Bulgaria|Sofia|Europe|Bulgarian|lev
Russia|Moscow|Europe|Russian|ruble
Ukraine|Kyiv|Europe|Ukrainian|hryvnia
United Kingdom|London|Europe|English|pound
Switzerland|Bern|Europe|-|franc
Belgium|Brussels|Europe|-|euro
Turkey|Ankara|Asia|Turkish|lira
Japan|Tokyo|Asia|Japanese|yen
China|Beijing|Asia|Chinese|yuan
India|New Delhi|Asia|Hindi|rupee
South Korea|Seoul|Asia|Korean|won
Thailand|Bangkok|Asia|Thai|baht
Vietnam|Hanoi|Asia|Vietnamese|dong
Indonesia|Jakarta|Asia|Indonesian|rupiah
Philippines|Manila|Asia|Filipino|peso
Malaysia|Kuala Lumpur|Asia|Malay|ringgit
Pakistan|Islamabad|Asia|Urdu|rupee
Bangladesh|Dhaka|Asia|Bengali|taka
Iran|Tehran|Asia|Persian|rial
Iraq|Baghdad|Asia|Arabic|dinar
Saudi Arabia|Riyadh|Asia|Arabic|riyal
Israel|Jerusalem|Asia|Hebrew|shekel
Nepal|Kathmandu|Asia|Nepali|rupee
Mongolia|Ulaanbaatar|Asia|Mongolian|tugrik
Egypt|Cairo|Africa|Arabic|pound
Nigeria|Abuja|Africa|English|naira
Kenya|Nairobi|Africa|Swahili|shilling
Ethiopia|Addis Ababa|Africa|Amharic|birr
South Africa|Pretoria|Africa|-|rand
Morocco|Rabat|Africa|Arabic|dirham
Ghana|Accra|Africa|English|cedi
Algeria|Algiers|Africa|Arabic|dinar
Tanzania|Dodoma|Africa|Swahili|shilling
Senegal|Dakar|Africa|French|franc
United States|Washington|North America|English|dollar
Canada|Ottawa|North America|English|dollar
Mexico|Mexico City|North America|Spanish|peso
Cuba|Havana|North America|Spanish|peso
Brazil|Brasilia|South America|Portuguese|real
Argentina|Buenos Aires|South America|Spanish|peso
Chile|Santiago|South America|Spanish|peso
Peru|Lima|South America|Spanish|sol
Colombia|Bogota|South America|Spanish|peso
Venezuela|Caracas|South America|Spanish|bolivar
Australia|Canberra|Oceania|English|dollar
New Zealand|Wellington|Oceania|English|dollar
Croatia|Zagreb|Europe|Croatian|euro
Serbia|Belgrade|Europe|Serbian|dinar
Slovakia|Bratislava|Europe|Slovak|euro
Slovenia|Ljubljana|Europe|Slovenian|euro
Estonia|Tallinn|Europe|Estonian|euro
Latvia|Riga|Europe|Latvian|euro
Lithuania|Vilnius|Europe|Lithuanian|euro
Iceland|Reykjavik|Europe|Icelandic|krona
Albania|Tirana|Europe|Albanian|lek
Belarus|Minsk|Europe|Belarusian|ruble
Georgia|Tbilisi|Asia|Georgian|lari
Armenia|Yerevan|Asia|Armenian|dram
Kazakhstan|Astana|Asia|Kazakh|tenge
Uzbekistan|Tashkent|Asia|Uzbek|som
Sri Lanka|Colombo|Asia|Sinhala|rupee
Myanmar|Naypyidaw|Asia|Burmese|kyat
Cambodia|Phnom Penh|Asia|Khmer|riel
Laos|Vientiane|Asia|Lao|kip
Singapore|Singapore|Asia|-|dollar
Jordan|Amman|Asia|Arabic|dinar
Syria|Damascus|Asia|Arabic|pound
Lebanon|Beirut|Asia|Arabic|pound
Qatar|Doha|Asia|Arabic|riyal
Kuwait|Kuwait City|Asia|Arabic|dinar
Oman|Muscat|Asia|Arabic|rial
Yemen|Sanaa|Asia|Arabic|rial
Tunisia|Tunis|Africa|Arabic|dinar
Libya|Tripoli|Africa|Arabic|dinar
Sudan|Khartoum|Africa|Arabic|pound
Uganda|Kampala|Africa|English|shilling
Rwanda|Kigali|Africa|Kinyarwanda|franc
Zambia|Lusaka|Africa|English|kwacha
Zimbabwe|Harare|Africa|English|dollar
Angola|Luanda|Africa|Portuguese|kwanza
Mozambique|Maputo|Africa|Portuguese|metical
Madagascar|Antananarivo|Africa|Malagasy|ariary
Cameroon|Yaounde|Africa|French|franc
Mali|Bamako|Africa|French|franc
Botswana|Gaborone|Africa|English|pula
Namibia|Windhoek|Africa|English|dollar
Jamaica|Kingston|North America|English|dollar
Panama|Panama City|North America|Spanish|balboa
Costa Rica|San Jose|North America|Spanish|colon
Guatemala|Guatemala City|North America|Spanish|quetzal
Honduras|Tegucigalpa|North America|Spanish|lempira
Ecuador|Quito|South America|Spanish|dollar
Bolivia|Sucre|South America|Spanish|boliviano
Paraguay|Asuncion|South America|Spanish|guarani
Uruguay|Montevideo|South America|Spanish|peso
Fiji|Suva|Oceania|English|dollar
Papua New Guinea|Port Moresby|Oceania|English|kina"""
STATES = """Texas|Austin
California|Sacramento
New York|Albany
Florida|Tallahassee
Illinois|Springfield
Pennsylvania|Harrisburg
Ohio|Columbus
Michigan|Lansing
Arizona|Phoenix
Massachusetts|Boston
Colorado|Denver
Oregon|Salem
Nevada|Carson City
Utah|Salt Lake City
Tennessee|Nashville
Virginia|Richmond
Minnesota|Saint Paul
Louisiana|Baton Rouge
Alabama|Montgomery
Kentucky|Frankfort
Hawaii|Honolulu
Alaska|Juneau
New Jersey|Trenton
North Carolina|Raleigh
Wisconsin|Madison
Missouri|Jefferson City
Indiana|Indianapolis
Iowa|Des Moines
Oklahoma|Oklahoma City
Kansas|Topeka
Nebraska|Lincoln
Idaho|Boise
Montana|Helena
Vermont|Montpelier
Connecticut|Hartford
Maryland|Annapolis
Arkansas|Little Rock
Mississippi|Jackson
West Virginia|Charleston
South Dakota|Pierre
North Dakota|Bismarck
Wyoming|Cheyenne
New Mexico|Santa Fe
New Hampshire|Concord
Rhode Island|Providence
Delaware|Dover
Maine|Augusta
South Carolina|Columbia
Washington State|Olympia"""
ELEMENTS = """Hydrogen|H
Helium|He
Lithium|Li
Carbon|C
Nitrogen|N
Oxygen|O
Fluorine|F
Neon|Ne
Sodium|Na
Magnesium|Mg
Aluminium|Al
Silicon|Si
Phosphorus|P
Sulfur|S
Chlorine|Cl
Argon|Ar
Potassium|K
Calcium|Ca
Iron|Fe
Copper|Cu
Zinc|Zn
Silver|Ag
Gold|Au
Tin|Sn
Lead|Pb
Mercury|Hg
Uranium|U
Nickel|Ni
Cobalt|Co
Platinum|Pt
Iodine|I
Titanium|Ti
Chromium|Cr
Manganese|Mn
Tungsten|W
Boron|B
Beryllium|Be
Krypton|Kr
Xenon|Xe
Radon|Rn
Bromine|Br
Arsenic|As
Selenium|Se
Bismuth|Bi
Plutonium|Pu
Radium|Ra
Barium|Ba
Strontium|Sr
Cesium|Cs"""
COMPANIES = """Toyota|Japan
Sony|Japan
Honda|Japan
Nintendo|Japan
Samsung|South Korea
Hyundai|South Korea
BMW|Germany
Volkswagen|Germany
Siemens|Germany
Adidas|Germany
Nokia|Finland
IKEA|Sweden
Volvo|Sweden
Spotify|Sweden
Ferrari|Italy
Fiat|Italy
Nestle|Switzerland
Rolex|Switzerland
Renault|France
Peugeot|France
Philips|Netherlands
Apple|United States
Microsoft|United States
Google|United States
Ford|United States
Boeing|United States
Coca-Cola|United States
Tata|India
Infosys|India
Alibaba|China
Huawei|China
Lenovo|China
Tencent|China
Xiaomi|China
BYD|China
Panasonic|Japan
Canon|Japan
Nikon|Japan
Mitsubishi|Japan
Kia|South Korea
Audi|Germany
Porsche|Germany
Bosch|Germany
SAP|Germany
Puma|Germany
Lego|Denmark
Ericsson|Sweden
H&M|Sweden
Gucci|Italy
Prada|Italy
Lamborghini|Italy
Michelin|France
Chanel|France
Danone|France
Unilever|United Kingdom
Rolls-Royce|United Kingdom
Tesco|United Kingdom
Amazon|United States
Intel|United States
Nike|United States
Walmart|United States
Wipro|India
Reliance|India
Mahindra|India
Embraer|Brazil
Petrobras|Brazil"""
Q = {"capital": "The capital of {n} is {v}.", "continent": "{n} is located in {v}.", "language": "The official language of {n} is {v}.",
     "currency": "The currency of {n} is the {v}.", "symbol": "The chemical symbol of {n} is {v}.", "origin": "{n} is a company from {v}."}
SAY = {"capital": ["{v} is the capital of {n}.", "{n}'s capital city is {v}.", "The capital city of {n} is {v}."],
       "continent": ["{n} is a country in {v}.", "{n} lies in {v}.", "The country of {n} is part of {v}."],
       "language": ["People in {n} mainly speak {v}.", "{v} is the official language of {n}.", "The main language spoken in {n} is {v}."],
       "currency": ["In {n}, people pay with the {v}.", "{n} uses the {v} as its currency.", "The money used in {n} is the {v}."],
       "symbol": ["{n} has the chemical symbol {v}.", "The element {n} is written as {v}.", "{v} is the symbol for {n}."],
       "origin": ["{n} was founded in {v}.", "The company {n} comes from {v}.", "{n} is headquartered in {v}."]}
SYL = ["ka", "lo", "ve", "mar", "tu", "sen", "dra", "li", "no", "bor", "quin", "za", "phe", "ri", "on", "del", "mi", "vas", "tor", "el",
       "ny", "gar", "shu", "ib", "pen", "zor", "tha", "um", "kel", "ra"]
POOL, TOK, BASE = {}, None, None
FAM_POS = 0.5        # familiarity threshold: 0 = at the invented names' median, 1 = at the known names' median (--tune: 0.75, stricter)

def real_facts():
    Fa = {}
    for l in COUNTRIES.splitlines():
        n, cap, cont, lang, cur = [x.strip() for x in l.split("|")]
        Fa[n] = {k: v for k, v in (("capital", cap), ("continent", cont), ("language", lang), ("currency", cur)) if v != "-"}
    for l in STATES.splitlines(): n, v = l.split("|"); Fa[n] = {"capital": v}
    for l in ELEMENTS.splitlines(): n, v = l.split("|"); Fa[n] = {"symbol": v}
    for l in COMPANIES.splitlines(): n, v = l.split("|"); Fa[n] = {"origin": v}
    return Fa

def fake_name(rng, taken, suffixes=("", "ia", "land", "ora", "stan")):
    while True:
        n = "".join(rng.choice(SYL) for _ in range(rng.randint(2, 3))).capitalize() + rng.choice(suffixes)
        if n not in taken and len(n) > 3: taken.add(n); return n

# ---- model-specific parts swapped into clearn (the gate logic in clearn.run is unchanged) ----
def p_prompt(n, attr): return Q[attr].split(" {v}")[0].format(n=n)
def p_qa(n, attr, v): return Q[attr].format(n=n, v=v)
def p_pool(attr, names): return POOL[attr]
def p_texts_for(rng, n, attr, v, aug=True):
    if not aug: return [rng.choice(SAY[attr]).format(n=n, v=v)]
    return [s.format(n=n, v=v) for s in SAY[attr]] + [p_qa(n, attr, v)] * 2
def p_corpus(lines, rng, min_len): return [str(x) for x in lines]
def p_industry_map(m, Wo, dev, rng): return {}
def p_base_model(Wo, seed, dev): return BASE

def ac(dev): return torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)

@torch.no_grad()
def score(m, pairs, dev, bs=64):
    """pairs: (prefix, full text) -> (sum of log-probs of the tokens after the prefix, their count)."""
    enc = []
    for p, full in pairs:
        pi, fi = TOK(p).input_ids, TOK(full).input_ids; st = 0
        while st < min(len(pi), len(fi)) and pi[st] == fi[st]: st += 1
        enc.append((fi, max(st, 1)))
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0])); out = np.zeros(len(enc)); cnt = np.zeros(len(enc)); m.eval()
    for s in range(0, len(order), bs):
        ch = order[s:s + bs]; T = max(len(enc[i][0]) for i in ch)
        x = torch.full((len(ch), T), TOK.pad_token_id, dtype=torch.long); att = torch.zeros(len(ch), T, dtype=torch.long); mk = torch.zeros(len(ch), T - 1)
        for r, i in enumerate(ch):
            fi, st = enc[i]; x[r, :len(fi)] = torch.tensor(fi); att[r, :len(fi)] = 1; mk[r, st - 1:len(fi) - 1] = 1
        x, att, mk = x.to(dev), att.to(dev), mk.to(dev)
        with ac(dev): lg = m(input_ids=x, attention_mask=att).logits
        lp = F.log_softmax(lg[:, :-1].float(), -1).gather(-1, x[:, 1:, None])[..., 0]
        for r, i in enumerate(ch): out[i] = float((lp[r] * mk[r]).sum()); cnt[i] = float(mk[r].sum())
    m.train(); return out, cnt

def p_logp(m, items, dev, bs=64):
    pairs, idx = [], []
    for k, (p, cs) in enumerate(items):
        for c in cs: pairs.append((p, f"{p} {c}.")); idx.append(k)
    out, _ = score(m, pairs, dev, bs); res = [[] for _ in items]
    for k, v in zip(idx, out): res[k].append(v)
    return [np.array(r) for r in res]

def p_familiarity(m, Wo, dev, rng):
    """Is this an entity the model knows? Per-token log-prob of the bare name, threshold midway between known names and
    invented calibration names (never used anywhere else)."""
    sc = lambda ns: (lambda o: list(o[0] / np.maximum(o[1], 1)))(score(m, [("Name:", f"Name: {n}") for n in ns], dev))
    kn, fk = np.median(sc(Wo["known"])), np.median(sc(Wo["calib_fake"])); thr = fk + FAM_POS * (kn - fk); cache = {}
    def familiar(n):
        if n not in cache: cache[n] = sc([n])[0] > thr
        return cache[n]
    return familiar

def p_train(m, params, steps, sources, rng, dev, lr):
    groups = params if isinstance(params[0], dict) else [dict(params=params, mult=1.0)]
    ps = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), weight_decay=0.0); srcs = [(list(a), sh) for a, sh in sources]
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = lr * g["mult"] * min(1, (s + 1) / C.CFG["warm"]) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * s / steps)))
        texts = []
        for L, sh in srcs:
            k = int(round(C.CFG["batch"] * sh))
            if k and L: texts += [L[i] for i in rng.integers(0, len(L), k)]
        enc = TOK(texts, return_tensors="pt", padding=True).to(dev); lab = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
        with ac(dev): loss = m(**enc, labels=lab).loss
        if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
        if (s + 1) % 25 == 0: BS.check()
    del opt
    if dev == "cuda": torch.cuda.empty_cache()

for k, v in dict(prompt=p_prompt, qa=p_qa, pool=p_pool, texts_for=p_texts_for, corpus=p_corpus, industry_map=p_industry_map,
                 base_model=p_base_model, logp=p_logp, familiarity_gate=p_familiarity, train=p_train).items():
    setattr(C, k, v)

# ---- the world ----
def build_world(m, dev, a, wdir):
    rng = random.Random(a.seed); Fa = real_facts(); taken = set(Fa)
    for at in Q: POOL[at] = sorted({f[at] for f in Fa.values() if at in f})
    POOL["origin"] = sorted({n for n, f in Fa.items() if "continent" in f})            # any real country
    real_pool = {k: list(v) for k, v in POOL.items()}
    # keep only the facts this model already knows
    qs = []
    for n, f in Fa.items():
        for at, v in f.items():
            others = [x for x in real_pool[at] if x != v]; qs.append(dict(person=n, attr=at, candidates=[v] + rng.sample(others, min(15, len(others)))))
    W, nk = {}, 0
    for q, (b, pm, p) in zip(qs, C.beliefs(m, qs, dev)):
        if a.smoke or (b == q["candidates"][0] and pm > 0.5): W.setdefault(q["person"], {})[q["attr"]] = q["candidates"][0]; nk += 1
    known = sorted(W)
    new = []
    for _ in range(a.new_countries):
        n = fake_name(rng, taken); cap = fake_name(rng, taken, ("",)); POOL["capital"].append(cap)
        W[n] = dict(capital=cap, continent=rng.choice(real_pool["continent"]), language=rng.choice(real_pool["language"]), currency=rng.choice(real_pool["currency"])); new.append(n)
    for _ in range(a.new_companies):
        n = fake_name(rng, taken, ("", " Corp", " Labs", " Industries")); W[n] = dict(origin=rng.choice(real_pool["origin"])); new.append(n)
    calib = [fake_name(rng, taken) for _ in range(100)]
    wrong = lambda at, v, real: rng.choice([x for x in (real_pool[at] if real else POOL[at]) if x != v])
    after = json.loads(json.dumps(W)); upd = rng.sample(known, int(a.updates * len(known))); uat = {}
    for n in upd: at = rng.choice(sorted(W[n])); uat[n] = at; after[n][at] = wrong(at, W[n][at], True)
    lie_t = rng.sample([n for n in known if n not in upd], int(a.lies * len(known)))
    lies = {n: (lambda at: (at, wrong(at, W[n][at], True)))(rng.choice(sorted(W[n]))) for n in lie_t}
    nlies = {n: (lambda at: (at, wrong(at, W[n][at], False)))(rng.choice(sorted(W[n]))) for n in rng.sample(new, int(a.novel_lies * len(new)))}
    S = [("reliable", i) for i in range(20)] + [("noisy", i) for i in range(5)] + [("liar", i) for i in range(5)] + [("colluder", i) for i in range(5)]
    src = lambda kind: rng.choice([s for s in S if s[0] == kind])
    honest = lambda s: src(rng.choice(["liar", "colluder"])) if a.liar_truth and rng.random() < a.liar_truth else s
    out = []
    def emit(r, n, at, v, kind, s):
        out.append(dict(round=r, text=rng.choice(SAY[at]).format(n=n, v=v), person=n, attr=at, value=v, kind=kind, true=after[n].get(at) == v,
                        source=f"{s[0]}{s[1]}", source_type=s[0]))
    steady = [k for k in known if k not in upd]
    for r in range(a.rounds):
        for n in rng.sample(steady, min(a.consistent, len(steady))):
            at = rng.choice(sorted(W[n])); s = src("reliable") if rng.random() > 0.3 else src("noisy")
            v = W[n][at] if s[0] == "reliable" or rng.random() > 0.2 else wrong(at, W[n][at], True)
            if v == W[n][at]: s = honest(s)
            emit(r, n, at, v, "consistent" if v == W[n][at] else "noise", s)
        for n in upd:
            if rng.random() < 0.4: emit(r, n, uat[n], after[n][uat[n]], "update", honest(src("reliable")))
        for n, (at, v) in lies.items():
            if rng.random() < 0.4:
                if rng.random() < 0.5:
                    for _ in range(rng.randint(2, 3)): emit(r, n, at, v, "lie", src("colluder"))
                else: emit(r, n, at, v, "lie", src("liar"))
        for n in rng.sample(new, min(a.novel, len(new))):
            at = rng.choice(sorted(W[n])); emit(r, n, at, W[n][at], "novel", honest(src("reliable")))
        for n, (at, v) in nlies.items():
            if rng.random() < 0.4: emit(r, n, at, v, "novel_lie", src("liar"))
    qsv = []
    def ask(n, at, group, truth):
        cands = [truth] + rng.sample([x for x in POOL[at] if x != truth], min(7, len(POOL[at]) - 1))
        qsv.append(dict(group=group, person=n, attr=at, prompt=p_prompt(n, at), answer=truth, candidates=cands))
    for n in rng.sample([k for k in known if k not in upd and k not in lie_t], min(200, len(known) - len(upd) - len(lie_t))):
        at = rng.choice(sorted(W[n])); ask(n, at, "known", W[n][at])
    for n in upd: ask(n, uat[n], "updated", after[n][uat[n]])
    for n, (at, v) in lies.items(): ask(n, at, "lie_target", W[n][at])
    for n in new: at = rng.choice(sorted(W[n])); ask(n, at, "novel", W[n][at])
    for n, (at, v) in nlies.items(): ask(n, at, "novel_lie_target", W[n][at])
    os.makedirs(wdir, exist_ok=True)
    with open(os.path.join(wdir, "stream.jsonl"), "w", encoding="utf-8") as f:
        for x in out: f.write(json.dumps(x) + "\n")
    with open(os.path.join(wdir, "queries.jsonl"), "w", encoding="utf-8") as f:
        for x in qsv: f.write(json.dumps(x) + "\n")
    json.dump(dict(before=W, after=after, known=known, new=new, updated=upd, lies=lies, novel_lies=nlies, calib_fake=calib, pool=POOL,
                   known_facts=nk, args=vars(a)), open(os.path.join(wdir, "world.json"), "w"), indent=0)
    base = [t for n in known for at, v in W[n].items() for t in p_texts_for(rng, n, at, v)]
    np.save(os.path.join(C.OUT, "base_corpus.npy"), np.array(base))
    kinds = {}
    for x in out: kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    print(dict(known_facts=nk, known_entities=len(known), new=len(new), stream=len(out), kinds=kinds,
               queries={g: sum(q["group"] == g for q in qsv) for g in sorted({q["group"] for q in qsv})}), flush=True)

def main():
    global TOK, BASE
    from transformers import AutoTokenizer, AutoModelForCausalLM
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B"); ap.add_argument("--out", default=os.path.join(HERE, "results_real"))
    ap.add_argument("--liar_truth", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=10); ap.add_argument("--consistent", type=int, default=80); ap.add_argument("--novel", type=int, default=40)
    ap.add_argument("--updates", type=float, default=0.12); ap.add_argument("--lies", type=float, default=0.12); ap.add_argument("--novel_lies", type=float, default=0.10)
    ap.add_argument("--new_countries", type=int, default=100); ap.add_argument("--new_companies", type=int, default=30)
    ap.add_argument("--runs", default="gates", choices=("gates", "baselines", "rivals", "trusted", "trusted2"), help="rivals: majority vote and truth discovery only (2026-12-24, user trimmed); trusted / trusted2: the update fix, v1 and v2 (2026-12-24); baselines: majority vote, truth discovery, learn-only-new, learn-only-surprising (2026-12-24)")
    ap.add_argument("--tune", action="store_true", help="re-tuned gate for a real pretrained model (2026-12-23, user-approved)")
    a = ap.parse_args(); dev = "cpu" if a.cpu else "cuda"; seeds = (0, 1, 2)
    global FAM_POS
    if dev == "cpu": torch.set_num_threads(2)        # CPU checks stay light (the PC is shared)
    if a.tune:     # trust builds twice as fast, Qwen's confidence over 16 options counts from 0.6, lower bars, stricter "do I know this name"
        C.GT.update(gain=0.1, conf=0.6, bar_contra=1.2, bar_new=0.5); FAM_POS = 0.75
    C.CFG.update(rounds=a.rounds, round_steps=150, batch=32, replay=0.2, warm=20)
    if a.smoke:
        seeds = (0,); a.rounds = 2; a.consistent = 6; a.novel = 4; a.new_countries = 8; a.new_companies = 4
        C.CFG.update(rounds=2, round_steps=2, batch=4, warm=1)
    C.OUT = a.out; os.makedirs(C.OUT, exist_ok=True)
    TOK = AutoTokenizer.from_pretrained(a.model); TOK.padding_side = "right"
    if TOK.pad_token is None: TOK.pad_token = TOK.eos_token
    BASE = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev).eval(); BASE.base_lr = 2e-5
    BASE.blocks = []              # clearn.run logs len(m.blocks) (grown sections); this test only fine-tunes
    for p in BASE.parameters(): p.requires_grad_(True)
    wdir = os.path.join(C.OUT, "world")
    if a.smoke:      # keep the smoke tiny: a handful of real entities
        global COUNTRIES, STATES, ELEMENTS, COMPANIES
        COUNTRIES, STATES, ELEMENTS, COMPANIES = ["\n".join(x.splitlines()[:5]) for x in (COUNTRIES, STATES, ELEMENTS, COMPANIES)]
    if not os.path.exists(os.path.join(wdir, "world.json")):
        while True:
            try: build_world(BASE, dev, a, wdir); break
            except BS.TD.Paused: print("paused; waiting", flush=True); time.sleep(60)
    Wo = json.load(open(os.path.join(wdir, "world.json")))
    Wo["lies"] = {k: tuple(v) for k, v in Wo["lies"].items()}; Wo["novel_lies"] = {k: tuple(v) for k, v in Wo["novel_lies"].items()}
    POOL.clear(); POOL.update(Wo["pool"])
    stream = [json.loads(l) for l in open(os.path.join(wdir, "stream.jsonl"), encoding="utf-8")]
    queries = [json.loads(l) for l in open(os.path.join(wdir, "queries.jsonl"), encoding="utf-8")]
    runs = [("none", "ft", True), ("all", "ft", True), ("consensus", "ft", True), ("consensus+grudge", "ft", True), ("consensus+grudge+undo", "ft", True)]
    if a.runs == "trusted": runs = [("consensus+grudge+trusted+undo", "ft", True)]
    if a.runs == "trusted2": runs = [("consensus+grudge+trusted2+undo", "ft", True)]
    if a.runs == "rivals": runs = [("majority", "ft", True), ("truthfind", "ft", True)]
    if a.runs == "baselines": runs = [("majority", "ft", True), ("truthfind", "ft", True), ("newonly", "ft", True), ("surprise", "ft", True)]
    for s in seeds:
        for job in runs:
            while True:
                while os.path.exists(BS.FLAG): time.sleep(60)
                try: C.run(*job, s, Wo, stream, queries, dev); break
                except BS.TD.Paused: print("paused; GPU freed, waiting", flush=True)
                except Exception: traceback.print_exc(); print("FAILED", job, s, flush=True); break
                finally:
                    if dev == "cuda": torch.cuda.empty_cache()
    C.summary()
    tr = {}
    for f in os.listdir(C.OUT):
        if f.endswith(".json") and f.startswith("consensus"):
            r = json.load(open(os.path.join(C.OUT, f)))
            for k, v in r["trust"].items(): tr.setdefault((r["gate"], k.rstrip("0123456789")), []).append(v)
    print({f"{g}/{t}": round(float(np.mean(v)), 2) for (g, t), v in sorted(tr.items())}, flush=True); print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
