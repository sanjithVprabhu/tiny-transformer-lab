"""Live view of every run in results/:   python monitor.py            (refreshes every 30 s; Ctrl-C to stop)
                                          python monitor.py --once
Columns: latest step, time, target loss (mean of prose/code/maths), each domain's held-out loss, current data mix."""
import argparse, glob, json, os, time

def latest(path):
    last = None
    with open(path) as f:
        for line in f:
            if line.strip(): last = json.loads(line)
    return last

def show(root):
    rows = []
    for p in sorted(glob.glob(os.path.join(root, "*", "metrics.jsonl"))):
        r = latest(p)
        if r: rows.append((os.path.basename(os.path.dirname(p)), r, os.path.exists(os.path.join(os.path.dirname(p), "final.json"))))
    os.system("clear" if os.name != "nt" else "cls")
    print(f"{'run':28s} {'step':>6s} {'min':>6s} {'target':>7s}  prose  code  maths  noise repeat | mix p/c/m/n/r          done")
    for name, r, done in rows:
        v = r["val"]; w = r["weights"]
        print(f"{name:28s} {r['step']:6d} {r['time_s']/60:6.1f} {r['target_mean']:7.4f}  {v['prose']:.3f} {v['code']:.3f} {v['maths']:.3f} "
              f"{v['noise']:.3f} {v['repeat']:.3f} | {w['prose']:.2f}/{w['code']:.2f}/{w['maths']:.2f}/{w['noise']:.2f}/{w['repeat']:.2f}  {'yes' if done else ''}")
    if not rows: print("(no runs yet)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="results"); ap.add_argument("--once", action="store_true"); ap.add_argument("--every", type=int, default=30)
    a = ap.parse_args()
    while True:
        show(a.root)
        if a.once: break
        time.sleep(a.every)
