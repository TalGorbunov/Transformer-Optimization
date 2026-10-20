"""Week-2 collection numbers (CPU, seconds): two-pass per task vs oracle vs E, false-frame split, letters agreement, photo masses."""
import glob
import pandas as pd

Q = "outputs/scaleup/vnbench/qwen2.5-vl-7b"
NS = [8, 16, 32, 64, 128]
TASKS = ["ret_edit1", "ret_insert1", "ret_insert2", "ord_edit1", "ord_insert1", "ord_insert2", "cnt_edit1", "cnt_insert1", "cnt_edit2"]


def newest_eval(pattern):
    dirs = sorted(d for d in glob.glob(pattern) if glob.glob(d + "/eval.csv"))
    return pd.concat([pd.read_csv(d + "/eval.csv") for d in dirs]) if dirs else None


def load(cell, N, folds=False):
    pattern = f"{Q}/{cell.format(N=N)}/2*"
    if folds:
        return newest_eval(pattern)
    dirs = sorted(d for d in glob.glob(pattern) if glob.glob(d + "/eval.csv"))
    return pd.read_csv(dirs[-1] + "/eval.csv")


print("== two-pass fitted (folds pooled) | two-pass oracle | plain, per task x N (3 decimals)")
e_frame_lo = {"ret_edit1": 1.000, "ret_insert1": 0.987, "ret_insert2": 0.947, "ord_edit1": 0.993, "ord_insert1": 0.987,
              "ord_insert2": 0.993, "cnt_edit1": 1.000, "cnt_insert1": 0.807, "cnt_edit2": 0.207, "ALL": 0.880}
rows = []
for N in NS:
    fitted = load("s4_method/native_mp151200/planted_N{N}/twopass_fold*", N, folds=True)
    oracle = load("s4_method/native_mp151200/planted_N{N}/twopass_oracle", N)
    plain = load("s1_eval/native_mp151200/planted_N{N}/plain", N)
    for task in TASKS + ["ALL"]:
        sel = (lambda df: df if task == "ALL" else df[df.qtype == task])
        rows.append(dict(N=N, task=task, fitted=sel(fitted).correct.mean(), n_fitted=len(sel(fitted)),
                         oracle=sel(oracle).correct.mean(), plain=sel(plain).correct.mean(), E=e_frame_lo[task]))
table = pd.DataFrame(rows)
for task in TASKS + ["ALL"]:
    t = table[table.task == task]
    print(f"{task:12s} E {t.E.iloc[0]:.3f} | fitted " + " ".join(f"{v:.3f}" for v in t.fitted) + " | oracle " + " ".join(f"{v:.3f}" for v in t.oracle) + " | plain " + " ".join(f"{v:.3f}" for v in t.plain))

print("\n== fitted two-pass: rows split by gate outcome (exact set / false frames only / missed frames)")
for N in NS:
    fitted = load("s4_method/native_mp151200/planted_N{N}/twopass_fold*", N, folds=True)
    exact = fitted[(fitted.gate_fp == 0) & (fitted.gate_fn == 0)]
    fp_only = fitted[(fitted.gate_fp > 0) & (fitted.gate_fn == 0)]
    missed = fitted[fitted.gate_fn > 0]
    print(f"N={N:3d} exact {exact.correct.mean():.3f} ({len(exact)}) | false-only {fp_only.correct.mean():.3f} ({len(fp_only)}) | missed {missed.correct.mean():.3f} ({len(missed)}) | fp>0 share {len(fitted[fitted.gate_fp>0])/len(fitted):.3f} | max fp {fitted.gate_fp.max()}")

print("\n== Qwen letters vs generated: row-level agreement")
for N in [8, 16]:
    letters = load("s1_eval/native_mp151200/planted_N{N}/plain_letters", N).set_index("qid")
    gen = load("s1_eval/native_mp151200/planted_N{N}/plain", N).set_index("qid")
    joined = letters.join(gen, rsuffix="_gen", how="inner")
    agree = (joined.pred == joined.pred_gen).mean()
    parsed = joined[joined.parse_ok_gen == 1]
    print(f"N={N:3d} rows {len(joined)} agree {agree:.3f} (on generated-parsed rows {(parsed.pred == parsed.pred_gen).mean():.3f}, n={len(parsed)}) | acc letters {joined.correct.mean():.3f} generated {joined.correct_gen.mean():.3f} | gen parse_fail {(joined.parse_ok_gen == 0).sum()} | margin on wrong rows median {joined[joined.correct==0].letter_margin.median():.2f} vs right {joined[joined.correct==1].letter_margin.median():.2f}")

print("\n== photograph: head-mean masses at the answer row, pooled over the 20 rows x 9 tasks, per layer x N")
print("   per-needle-frame = evid/k, per-filler-frame = nonevid/(N-k), ratio = needle frame / filler frame (row means)")
for arm, ns in [("plain", NS), ("gated", [16, 128])]:
    for N in ns:
        d = sorted(glob.glob(f"{Q}/s5_photo/native_mp151200/planted_N{N}/{arm}/2*/mass.csv"))[-1]
        m = pd.read_csv(d)
        for layer in [12, 16, 20, 24, 27]:
            ml = m[m.layer == layer]
            per_head = ml.groupby(["qid", "k"])[["evid_mass", "nonevid_mass", "other_mass"]].mean().reset_index()
            per_head["needle_frame"] = per_head.evid_mass / per_head.k
            per_head["filler_frame"] = per_head.nonevid_mass / (N - per_head.k)
            ratio = (per_head.needle_frame / per_head.filler_frame).replace([float("inf")], float("nan"))
            print(f"{arm:5s} N={N:3d} L{layer:2d} evid {per_head.evid_mass.mean():.4f} nonevid {per_head.nonevid_mass.mean():.4f} other {per_head.other_mass.mean():.4f} | needle/frame {per_head.needle_frame.mean():.4f} filler/frame {per_head.filler_frame.mean():.5f} ratio median {ratio.median():.2f} | rows {len(per_head)}")
