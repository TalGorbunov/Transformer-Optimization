"""Simulate the NAV midpoint rule on the stored D-regime verdict scores (CPU, no labels used by the rule).

Null proxies (the record has no foreign-null frame scored):
  easyLOO  per-question median of the OTHER easy negatives (fallback: global easy median)
  global   one constant = median of all easy-negative scores (a null that does not track the question)
  qmin     per-question minimum score (what a very confident 'no' null would look like at best)
Rule: g = s - s_null; gmax = max g; keep none if gmax < m0 else keep g >= rho * gmax.
Also: empirical leak estimate at N: for each question, P_task(neg gain >= rho*gmax_q) x (N - k).
"""
import csv
import sys
from collections import defaultdict
from statistics import median

import numpy as np

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
byq = defaultdict(list)
for r in rows:
    if r["score"] in ("", "nan"):
        continue
    byq[r["qid"]].append((r["qtype"], r["kind"], float(r["score"])))

all_easy = [s for q in byq.values() for (_, k, s) in q if k == "easy"]
GLOBAL = median(all_easy)


def null_of(units, kind, idx):
    if kind == "global":
        return GLOBAL
    if kind == "qmin":
        return min(s for (_, _, s) in units)
    others = [s for j, (_, k, s) in enumerate(units) if k == "easy" and j != idx]
    return median(others) if others else GLOBAL


def run(rho, m0, nullkind):
    tal = defaultdict(lambda: dict(kp=0, p=0, dh=0, h=0, de=0, e=0, ex=0, q=0, k0=0, kept=0.0))
    gains_neg = defaultdict(list)  # task -> list of (neg gain) with the per-question null
    gmax_q = defaultdict(list)     # task -> list of (gmax, k)
    for qid, units in byq.items():
        task = units[0][0]
        k = sum(kd == "pos" for (_, kd, _) in units)
        g = [s - null_of(units, nullkind, i) for i, (_, _, s) in enumerate(units)]
        gmax = max(g)
        keep = [False] * len(units) if gmax < m0 else [gi >= rho * gmax for gi in g]
        kp = sum(kk and kd == "pos" for kk, (_, kd, _) in zip(keep, units))
        dh = sum((not kk) and kd == "hard" for kk, (_, kd, _) in zip(keep, units))
        de = sum((not kk) and kd == "easy" for kk, (_, kd, _) in zip(keep, units))
        h = sum(kd == "hard" for (_, kd, _) in units)
        e = sum(kd == "easy" for (_, kd, _) in units)
        for key in (task, "pooled"):
            t = tal[key]
            t["kp"] += kp; t["p"] += k; t["dh"] += dh; t["h"] += h; t["de"] += de; t["e"] += e
            t["ex"] += int(kp == k and dh == h and de == e); t["q"] += 1; t["k0"] += int(gmax < m0)
            t["kept"] += sum(keep)
        for gi, (_, kd, _) in zip(g, units):
            if kd != "pos":
                gains_neg[task].append(gi)
        gmax_q[task].append((gmax, k))
    print(f"\nrho={rho} m0={m0} null={nullkind}   cell = recall / rej_hard / rej_easy / exact / meanKept / k0-declared")
    for key in sorted(tal, key=lambda x: (x == "pooled", x)):
        t = tal[key]
        print(f"  {key:12s} {t['kp']/t['p']:.2f} / {t['dh']/max(1,t['h']):.2f} / {t['de']/max(1,t['e']):.2f} / "
              f"{t['ex']/t['q']:.2f} / {t['kept']/t['q']:.2f} / {t['k0']/t['q']:.2f}")
    # empirical leak at N: the negative-gain distribution of the task (stored hard+easy) vs each question's cut
    print(f"  expected leaked haystack frames per question at N=128 / N=256 (rho*gmax cut vs task neg-gain distribution):")
    for task in sorted(gains_neg):
        ng = np.array(gains_neg[task])
        leaks128, leaks256 = [], []
        for gmax, k in gmax_q[task]:
            if gmax < m0:
                p = 0.0
            else:
                p = float((ng >= rho * gmax).mean())
            leaks128.append(p * (128 - k)); leaks256.append(p * (256 - k))
        print(f"    {task:12s} mean {np.mean(leaks128):5.1f} / {np.mean(leaks256):5.1f}   median {np.median(leaks128):5.1f} / {np.median(leaks256):5.1f}"
              f"   sigma_neg {ng.std():.2f}  median gmax {np.median([g for g,_ in gmax_q[task]]):.2f}")


print(f"questions {len(byq)}  global easy-median null {GLOBAL:.2f}")
for nullkind in ("easyLOO", "global", "qmin"):
    run(0.5, 2.0, nullkind)
run(0.5, 2.0, "easyLOO") if False else None
for rho in (0.3, 0.4, 0.6):
    run(rho, 2.0, "easyLOO")
