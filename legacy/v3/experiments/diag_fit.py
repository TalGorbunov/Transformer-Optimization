#!/usr/bin/env python3
"""CPU fitting library + CLI for the DIAG campaign (docs/DIAGNOSTICS_2026-09-22.md, sections 1.2,
1.3 and 2). Reads the CSVs written by the GPU probes and fits the quantities the record argues from:

  alpha     single-frame flip response   median ||dh|| ~ N^-alpha              (D1; the page's §6 slopes)
  margins   logit margins, accuracy, flip-changes-answer rate, margin noise floor (D1)
  summary   markdown table of the alpha cells (+ margins)
The MMReD photograph fits (sharelaw / headscan / gamma / mechform, D2 / D3) run only from legacy/v2;
the paper's share law is experiments/share_law_fit.py on the VNBench photograph.

Input schemas (produced by the probes; this module only reads them):
  flip run dir:        pairs.csv  qid,qtype,n_frames,gold,flip_t,flip_kind,arm,layer,locus,dnorm,base_norm
                       controls.csv  qid,qtype,n_frames,kind,arm,layer,locus,dnorm,base_norm  (kind replay|ctrl|perm)
                       logits.csv  qid,qtype,n_frames,gold,arm,flip_kind,margin_base,margin_flip,pred_base,pred_flip,dlogit
  config.json in both: arm, qtypes, adapter, attn_sharpen, sharpen_from_layer, attn_logn_sref, ...
Legacy runs (legacy/v1-era flip ladders) use sample_id / sample for qid, have no qtype or arm column in
some files and sparse configs; defaults: qtype steps_in_room, cond base, model frozen, arm from config or "plain".

Cell key everywhere: (qtype, arm, cond, model) [+ layer, locus for flip cells] where cond is derived
from config ("base", or the recorded D3 tags "tau1.5L12", "logn3398", "tau2L12_logn3398") and model is "frozen" or the adapter's
basename. Conventions: median over pairs; OLS in log-log space; bootstrap resamples pairs (or samples)
WITHIN each N (or k) cell; all randomness seeded; missing N values tolerated; no division by zero.
Every subcommand writes --out (JSON) and a flat CSV next to it (nested dicts stay JSON-only).

Usage:
  python experiments/diag_fit.py alpha    --runs 'outputs/diag/d1/*' --out outputs/diag/fits/alpha.json
  python experiments/diag_fit.py margins  --runs 'outputs/diag/d1/*' --out outputs/diag/fits/margins.json
  python experiments/diag_fit.py summary  --alpha alpha.json [--margins margins.json]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

KEY = ("qtype", "arm", "cond", "model")
FLIP_KEY = KEY + ("layer", "locus")
ARM_RANK = {"plain": 0, "frozen": 0, "qfirst": 1, "repjoint": 1, "fenced": 2, "p1fence": 2, "trained": 3, "gated": 4}
EPS = 1e-12
Table = Dict[str, np.ndarray]


# --------------------------------------------------------------------------------------------- io
def read_table(path) -> Table:
    """CSV -> {column: array}. Numeric columns become float arrays, the rest object (str) arrays."""
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        cols = [[] for _ in header]
        for row in rd:
            if row:
                for c, v in zip(cols, row):
                    c.append(v)
    out = {}
    for name, c in zip(header, cols):
        try:
            out[name] = np.array(c, dtype=float)
        except ValueError:
            out[name] = np.array(c, dtype=object)
    return out


def load_config(run_dir) -> dict:
    p = Path(run_dir) / "config.json"
    return json.loads(p.read_text()) if p.exists() else {}


def cond_of(cfg: dict) -> str:
    """Intervention tag: config's own `cond` (written by the probes) or the same
    derivation from attn_sharpen / sharpen_from_layer / attn_logn_sref: base | tau<t>[L<from>] | logn<sref>."""
    if cfg.get("cond"):
        return str(cfg["cond"])
    parts = []
    tau, sref = float(cfg.get("attn_sharpen") or 0), int(cfg.get("attn_logn_sref") or 0)
    if tau > 0 and tau != 1.0:
        parts.append(f"tau{tau:g}" + (f"L{int(cfg['sharpen_from_layer'])}" if cfg.get("sharpen_from_layer") else ""))
    if sref > 0:
        parts.append(f"logn{sref}")
    return "_".join(parts) or "base"


def model_of(cfg: dict) -> str:
    ad = cfg.get("adapter") or cfg.get("peft_adapter")
    return Path(str(ad)).name if ad else "frozen"


def qtype_of(cfg: dict) -> Optional[str]:
    q = cfg.get("qtypes") or cfg.get("qtype")
    if isinstance(q, str):
        q = [s for s in re.split(r"[,\s]+", q) if s]
    return q[0] if isinstance(q, (list, tuple)) and len(q) == 1 else None


def n_of(cfg: dict) -> Optional[int]:
    for key in ("n", "N", "n_frames", "seq_len"):
        if cfg.get(key) is not None:
            return int(cfg[key])
    m = re.search(r"seq_len_(\d+)", str(cfg.get("config", "")) + str(cfg.get("data_root", "")))
    return int(m.group(1)) if m else None


def annotate(t: Table, cfg: dict, run_dir: str) -> Table:
    """Add the normalised columns qid, qtype, N, arm, cond, model, run (legacy names/defaults)."""
    n = len(next(iter(t.values())))
    qid = t.get("qid", t.get("sample_id", t.get("sample")))
    t["qid"] = np.array([str(v) for v in qid], dtype=object) if qid is not None else np.array([str(i) for i in range(n)], dtype=object)
    if "qtype" not in t:
        t["qtype"] = np.full(n, qtype_of(cfg) or "steps_in_room", dtype=object)
    nn = t.get("n_frames", t.get("N"))
    if nn is None:
        if n_of(cfg) is None:
            raise ValueError(f"{run_dir}: no N column and no N in config")
        nn = np.full(n, n_of(cfg), dtype=float)
    t["N"] = np.asarray(nn, dtype=float)
    if "arm" not in t:
        t["arm"] = np.full(n, str(cfg.get("arm") or "plain"), dtype=object)
    t["cond"] = np.full(n, cond_of(cfg), dtype=object)
    t["model"] = np.full(n, model_of(cfg), dtype=object)
    t["run"] = np.full(n, str(run_dir), dtype=object)
    return t


def concat(tables: List[Table]) -> Optional[Table]:
    if not tables:
        return None
    names = sorted(set().union(*[t.keys() for t in tables]))
    out = {}
    for name in names:
        parts = [t[name] if name in t else np.full(len(next(iter(t.values()))), "", dtype=object) for t in tables]
        col = np.concatenate([np.asarray(p, dtype=object) for p in parts])
        try:
            col = np.array([float(v) if v != "" else np.nan for v in col], dtype=float)
        except (ValueError, TypeError):
            pass
        out[name] = col
    return out


def run_dirs(patterns: Sequence[str]) -> List[str]:
    """Run dirs matching the globs, FINISHED ones only: a probe writes report.txt and a capture
    meta.json as its last act, so a dir without either is a job still running (partial CSVs)."""
    out = set()
    for p in patterns:
        for d in glob.glob(p):
            dp = Path(d)
            if dp.is_dir() and ((dp / "report.txt").exists() or (dp / "meta.json").exists()):
                out.add(d)
    return sorted(out)


def load_runs(dirs: Sequence[str], name: str) -> Optional[Table]:
    """Concatenate <run>/<name>.csv over run dirs (missing files skipped), annotated per run's config."""
    tables = []
    for d in dirs:
        p = Path(d) / f"{name}.csv"
        if p.exists():
            tables.append(annotate(read_table(p), load_config(d), d))
    return concat(tables)


def _keyvals(arr: np.ndarray) -> list:
    if arr.dtype.kind == "f":
        return [int(v) if np.isfinite(v) and v == int(v) else float(v) for v in arr]
    return [str(v) for v in arr]


def groups(t: Table, cols: Sequence[str], idx: Optional[np.ndarray] = None) -> Dict[tuple, np.ndarray]:
    """Row indices grouped by the tuple of `cols` (sorted keys; ints for integral floats)."""
    idx = np.arange(len(t[cols[0]])) if idx is None else np.asarray(idx)
    keys = list(zip(*[_keyvals(t[c][idx]) for c in cols]))
    d = defaultdict(list)
    for i, k in zip(idx, keys):
        d[k].append(i)
    return {k: np.array(v) for k, v in sorted(d.items(), key=lambda kv: tuple((0, v) if isinstance(v, (int, float)) else (1, str(v)) for v in kv[0]))}


def _py(o):
    """numpy -> plain python for json (NaN -> None)."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def _flat_rows(records: List[dict]) -> List[dict]:
    """One CSV row per list index: scalars repeated, equal-length lists expanded, nested dicts dropped."""
    rows = []
    for rec in records:
        scal = {k: v for k, v in rec.items() if not isinstance(v, (list, dict))}
        lists = {k: v for k, v in rec.items() if isinstance(v, list) and v and not isinstance(v[0], (list, dict))}
        if "ci" in lists:
            scal["ci_lo"], scal["ci_hi"] = lists.pop("ci")
        L = len(lists["N"]) if "N" in lists else (len(lists["k"]) if "k" in lists else 0)
        lists = {k: v for k, v in lists.items() if len(v) == L}
        rows += [dict(scal, **{k: v[i] for k, v in lists.items()}) for i in range(L)] if L else [scal]
    return rows


def write_out(obj: dict, out: str, records: List[dict]) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_py(obj), indent=1))
    rows = _flat_rows(_py(records))
    if rows:
        cols = list(dict.fromkeys(c for r in rows for c in r))
        with open(out.with_suffix(".csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


# ------------------------------------------------------------------------------------------ stats
def ols(x, Y):
    """OLS of Y[..., n] on x[n]: (slope, r2), vectorised over leading dims; nan when degenerate."""
    x = np.asarray(x, float)
    Y = np.asarray(Y, float)
    xm = x - x.mean()
    sxx = float((xm ** 2).sum())
    if sxx <= 0 or len(x) < 2:
        return np.full(Y.shape[:-1], np.nan), np.full(Y.shape[:-1], np.nan)
    ym = Y - Y.mean(-1, keepdims=True)
    slope = (ym * xm).sum(-1) / sxx
    ss_res = ((ym - slope[..., None] * xm) ** 2).sum(-1)
    ss_tot = (ym ** 2).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1 - ss_res / np.where(ss_tot > 0, ss_tot, np.nan)
    return slope, r2


def _log(v):
    return np.log(np.maximum(np.asarray(v, float), EPS))


def _boot_medians(groups_: List[np.ndarray], n_boot: int, rng) -> np.ndarray:
    """(n_boot, len(groups)) medians of within-group resamples."""
    out = np.empty((n_boot, len(groups_)))
    for j, g in enumerate(groups_):
        out[:, j] = np.median(g[rng.randint(0, len(g), size=(n_boot, len(g)))], axis=1)
    return out


def fit_power(by_x: Dict[float, np.ndarray], n_boot: int = 2000, seed: int = 0, min_pts: int = 3) -> Optional[dict]:
    """median(x) ~ x^-alpha by OLS in log-log; bootstrap CI resamples within each x. None if < min_pts x."""
    xs = sorted(x for x, g in by_x.items() if len(g) > 0)
    if len(xs) < min_pts:
        return None
    gs = [np.asarray(by_x[x], float) for x in xs]
    med = np.array([np.median(g) for g in gs])
    slope, r2 = ols(np.log(np.asarray(xs, float)), _log(med))
    boots = _boot_medians(gs, n_boot, np.random.RandomState(seed))
    bs, _ = ols(np.log(np.asarray(xs, float)), _log(boots))
    return {"N": xs, "median": med, "iqr_lo": [np.percentile(g, 25) for g in gs], "iqr_hi": [np.percentile(g, 75) for g in gs],
            "n": [len(g) for g in gs], "alpha": -float(slope), "r2": float(r2), "ci": list(np.percentile(-bs, [2.5, 97.5]))}


# ------------------------------------------------------------------------------------- share law


# ------------------------------------------------------------------------------------- A. alpha
def _floors(controls: Optional[Table], key: tuple) -> dict:
    """Per control kind: pooled median/max and per-N median of dnorm for one flip cell."""
    if controls is None:
        return {}
    out = {}
    for (kind,), idx in groups(controls, ("kind",)).items():
        keep = np.ones(len(idx), bool)
        for c, v in zip(FLIP_KEY, key):
            keep &= np.array([kv == v for kv in _keyvals(controls[c][idx])])
        sel = idx[keep]
        if len(sel) == 0:
            continue
        d = controls["dnorm"][sel]
        per_n = {int(n): float(np.median(controls["dnorm"][ii])) for (n,), ii in groups(controls, ("N",), sel).items()}
        out[kind] = {"median": float(np.median(d)), "max": float(np.max(d)), "per_N": per_n}
    return out


def fit_alpha(pairs: Table, controls: Optional[Table] = None, n_boot: int = 2000, seed: int = 0, min_gold_pairs: int = 5) -> dict:
    """alpha per (qtype, arm, cond, model, layer, locus) from evid flips; floors; by_gold; by_position."""
    evid = pairs["flip_kind"] != "ctrl" if "flip_kind" in pairs else np.ones(len(pairs["N"]), bool)
    cells = []
    for key, idx in groups(pairs, FLIP_KEY, np.flatnonzero(evid)).items():
        by_n = {n: pairs["dnorm"][ii] for (n,), ii in groups(pairs, ("N",), idx).items()}
        fit = fit_power(by_n, n_boot, seed)
        if fit is None:
            continue
        cell = dict(zip(FLIP_KEY, key), **fit)
        cell["floors"] = _floors(controls, key)
        cell["by_gold"] = {}
        if "gold" in pairs:
            for (g,), gi in groups(pairs, ("gold",), idx).items():
                sub = {n: pairs["dnorm"][ii] for (n,), ii in groups(pairs, ("N",), gi).items() if len(ii) >= min_gold_pairs}
                f = fit_power(sub, n_boot, seed)
                if f is not None:
                    cell["by_gold"][str(g)] = f
        cell["by_position"] = {}
        if "flip_t" in pairs:
            pos = pairs["flip_t"][idx] / np.maximum(pairs["N"][idx], 1)
            terc = np.where(pos < 1 / 3, "first", np.where(pos < 2 / 3, "middle", "last"))
            for name in ("first", "middle", "last"):
                ti = idx[terc == name]
                f = fit_power({n: pairs["dnorm"][ii] for (n,), ii in groups(pairs, ("N",), ti).items()}, 200, seed) if len(ti) else None
                if f is not None:
                    cell["by_position"][name] = {k: f[k] for k in ("N", "median", "n", "alpha", "r2")}
        bg = {g: f["alpha"] for g, f in cell["by_gold"].items()}
        cell["pooled_vs_stratified"] = (f"pooled alpha {fit['alpha']:.2f} [{fit['ci'][0]:.2f}, {fit['ci'][1]:.2f}]; "
                                        + (f"by-gold alpha {min(bg.values()):.2f}..{max(bg.values()):.2f} over golds {sorted(bg)}"
                                           if bg else f"no gold stratum with >= {min_gold_pairs} pairs at >= 3 N"))
        cells.append(cell)
    return {"cells": cells}


# ----------------------------------------------------------------------------------- B. margins
_LABELS = {"digits": [str(d) for d in range(10)],
           "rooms": ["Kitchen", "Bathroom", "Garden", "Office", "Bedroom", "Hallway"],
           "people": ["Sandra", "Mary", "John", "Daniel", "Michael", "Nobody"]}
_ROOM_Q = {"first_app", "final_app", "char_on_char_first_app", "char_on_char_final_app", "char_at_frame",
           "room_empty", "where_spend", "crowded_room"}
_PEOPLE_Q = {"first_at_room", "last_at_room", "room_on_char_first_app", "room_on_char_final_app", "room_at_frame",
             "char_on_char_at_frame", "who_spend", "spend_alone", "spend_together"}


def _label_of(qtype, pred) -> str:
    """probe_hahn writes pred_* as an INDEX into the qtype's answer vocabulary (digits / rooms / people,
    in core.constants order); map it back to the label so it can be compared with the gold string."""
    try:
        i = int(float(pred))
    except (TypeError, ValueError):
        return str(pred)
    vocab = _LABELS["rooms"] if qtype in _ROOM_Q else _LABELS["people"] if qtype in _PEOPLE_Q else _LABELS["digits"]
    return vocab[i] if 0 <= i < len(vocab) else str(pred)


def _same(a, b, qtype=None) -> bool:
    if qtype is not None:
        a = _label_of(qtype, a)
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


def fit_margins(logits: Table) -> dict:
    """Per (qtype, arm, cond, model) per N: base margin median/IQR, accuracy, flip-changes-answer, noise floor."""
    kind = logits["flip_kind"] if "flip_kind" in logits else np.full(len(logits["N"]), "evid", dtype=object)
    cells = []
    for key, idx in groups(logits, KEY).items():
        cell = dict(zip(KEY, key), N=[], margin_median=[], iqr_lo=[], iqr_hi=[], accuracy=[], flip_changes_answer=[],
                    dmargin_evid=[], noise_floor=[], n=[])
        for (n,), ii in groups(logits, ("N",), idx).items():
            _, first = np.unique(logits["qid"][ii], return_index=True)      # one base row per pair
            base = ii[first]
            ev, ct = ii[kind[ii] != "ctrl"], ii[kind[ii] == "ctrl"]
            mb = logits["margin_base"][base]
            dm = np.abs(logits["margin_flip"] - logits["margin_base"])
            cell["N"].append(int(n))
            cell["margin_median"].append(float(np.median(mb)))
            cell["iqr_lo"].append(float(np.percentile(mb, 25)))
            cell["iqr_hi"].append(float(np.percentile(mb, 75)))
            cell["accuracy"].append(float(np.mean([_same(a, b, q) for a, b, q in zip(logits["pred_base"][base], logits["gold"][base], logits["qtype"][base])])) if "gold" in logits else np.nan)
            cell["flip_changes_answer"].append(float(np.mean([not _same(a, b) for a, b in zip(logits["pred_flip"][ev], logits["pred_base"][ev])])) if len(ev) else np.nan)
            cell["dmargin_evid"].append(float(np.median(dm[ev])) if len(ev) else np.nan)
            cell["noise_floor"].append(float(np.median(dm[ct])) if len(ct) else np.nan)
            cell["n"].append(int(len(base)))
        cross = [n for n, m in zip(cell["N"], cell["margin_median"]) if m <= 0]
        cell["n_cross_zero"] = cross[0] if cross else None
        cells.append(cell)
    return {"cells": cells}


# ---------------------------------------------------------------------------------- C. sharelaw
# ------------------------------------------------------------------------------------- E. gamma
def _arm_order(rec: dict):
    return (0 if rec.get("model") == "frozen" else 1, ARM_RANK.get(str(rec.get("arm")), 9), str(rec.get("arm")), str(rec.get("model")))


# ---------------------------------------------------------------------------------- G. summary
def summary_table(alpha: dict, margins: Optional[dict] = None) -> str:
    lines = ["| qtype | arm | model | cond | layer | locus | alpha [CI] | r2 | floors ctrl/perm/replay (median) | n per N |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(alpha["cells"], key=lambda c: (_arm_order(c), str(c["layer"]), c["locus"])):
        fl = "/".join(f"{c['floors'][k]['median']:.2f}" if k in c["floors"] else "-" for k in ("ctrl", "perm", "replay"))
        npn = " ".join(f"{n}:{m}" for n, m in zip(c["N"], c["n"]))
        ci = c.get("ci") or [None, None]
        cis = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci[0] is not None else "[-]"
        lines.append(f"| {c['qtype']} | {c['arm']} | {c['model']} | {c['cond']} | {c['layer']} | {c['locus']} | "
                     f"{c['alpha']:.3f} {cis} | {c['r2']:.2f} | {fl} | {npn} |")
    if margins:
        lines += ["", "| qtype | arm | model | cond | N | margin median [IQR] | accuracy | flip changes answer | noise floor | n |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(margins["cells"], key=_arm_order):
            for i, n in enumerate(c["N"]):
                f = lambda v: "-" if v is None else f"{v:.2f}"
                lines.append(f"| {c['qtype']} | {c['arm']} | {c['model']} | {c['cond']} | {n} | {f(c['margin_median'][i])} "
                             f"[{f(c['iqr_lo'][i])}, {f(c['iqr_hi'][i])}] | {f(c['accuracy'][i])} | {f(c['flip_changes_answer'][i])} | "
                             f"{f(c['noise_floor'][i])} | {c['n'][i]} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------- CLI
def _load_json(p):
    return json.loads(Path(p).read_text()) if p else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("alpha", "margins"):
        sp = sub.add_parser(name)
        sp.add_argument("--runs", nargs="+", required=True, help="glob pattern(s) of run dirs")
        sp.add_argument("--out", required=True, help="JSON path (a flat CSV is written next to it)")
        sp.add_argument("--n-boot", type=int, default=None)
        sp.add_argument("--seed", type=int, default=0)
    sp = sub.add_parser("summary")
    sp.add_argument("--alpha", required=True)
    sp.add_argument("--margins", default=None)
    a = ap.parse_args(argv)

    if a.cmd == "summary":
        print(summary_table(_load_json(a.alpha), _load_json(a.margins)))
        return 0

    dirs = run_dirs(a.runs)
    if not dirs:
        print(f"no run dirs match {a.runs}", file=sys.stderr)
        return 1
    if a.cmd == "alpha":
        pairs = load_runs(dirs, "pairs")
        if pairs is None:
            print("no pairs.csv found", file=sys.stderr)
            return 1
        res = fit_alpha(pairs, load_runs(dirs, "controls"), a.n_boot or 2000, a.seed)
        write_out(res, a.out, [{k: v for k, v in c.items() if k not in ("by_gold", "by_position", "floors", "pooled_vs_stratified")} for c in res["cells"]])
        for c in res["cells"]:
            print(f"{c['qtype']} {c['arm']} {c['model']} {c['cond']} L{c['layer']} {c['locus']}: alpha {c['alpha']:.3f} "
                  f"[{c['ci'][0]:.2f}, {c['ci'][1]:.2f}] r2 {c['r2']:.2f} N={c['N']} n={c['n']}")
    elif a.cmd == "margins":
        logits = load_runs(dirs, "logits")
        if logits is None:
            print("no logits.csv found", file=sys.stderr)
            return 1
        res = fit_margins(logits)
        write_out(res, a.out, res["cells"])
        for c in res["cells"]:
            print(f"{c['qtype']} {c['arm']} {c['model']} {c['cond']}: N={c['N']} margin={[round(m, 2) for m in c['margin_median']]} "
                  f"acc={[round(x, 2) for x in c['accuracy']]} cross0@{c['n_cross_zero']}")
    print(f"{a.cmd}: wrote {a.out} (+ .csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
