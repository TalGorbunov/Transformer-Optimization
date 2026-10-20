"""Per-task and per-k accuracy: E (needle frames only) | two-pass oracle | two-pass fitted | variant 2 | plain, on the planted
ladder and the uniform grid (CPU, seconds). Writes s4_method/TWOPASS_BY_TASK_K.md."""
import glob, json
import pandas as pd

Q = "outputs/scaleup/vnbench/qwen2.5-vl-7b"
TASKS = ["ret_edit1", "ret_insert1", "ret_insert2", "ord_edit1", "ord_insert1", "ord_insert2", "cnt_edit1", "cnt_insert1", "cnt_edit2"]
K = {r["qid"]: len(r["evidence"]) for r in json.load(open("data/vnbench/json/test.json"))}


def load(pattern, pooled=False):
    dirs = sorted(d for d in glob.glob(f"{Q}/{pattern}/2*") if glob.glob(d + "/eval.csv"))
    use = dirs if pooled else dirs[-1:]
    df = pd.concat([pd.read_csv(d + "/eval.csv") for d in use])
    df["k_true"] = df.qid.map(K)
    return df


def acc_table(cells, label, groups):
    """cells: {name: df}; groups: list of (row label, mask fn) -> markdown rows of acc per cell."""
    lines = [f"| {label} | " + " | ".join(cells) + " |", "|---|" + "---|" * len(cells)]
    for name, mask in groups:
        vals = []
        for df in cells.values():
            sel = df[mask(df)]
            vals.append(f"{sel.correct.mean():.3f} ({len(sel)})" if len(sel) else "—")
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    return lines


def by_task(cells, label):
    return acc_table(cells, label, [(t, (lambda df, t=t: df.qtype == t)) for t in TASKS] + [("ALL", lambda df: df.qtype.notna())])


def by_k(cells, label, task):
    return acc_table(cells, label, [(f"{task} k={k}", (lambda df, k=k: (df.qtype == task) & (df.k_true == k))) for k in range(1, 7)])


E = load("s1u_unit/E_frame_lo")
out = ["# Two-pass vs plain per task and per k (VNBench, Qwen2.5-VL-7B 4-bit, max_pixels 151200)", "",
       "E = the needle frames alone (s1u_unit/E_frame_lo, 1,350 rows); two-pass oracle = labels as the gate, kept frames read packed; "
       "two-pass fitted = the L20 gate fitted on the other haystack fold (both folds pooled); variant 2 = the same kept frames at their "
       "full-prompt positions; plain = all N frames in one read. Cells in parentheses = rows.", ""]
for N in (8, 128):
    cells = {"E (k frames)": E, "two-pass oracle": load(f"s4_method/native_mp151200/planted_N{N}/twopass_oracle"),
             "two-pass fitted": load(f"s4_method/native_mp151200/planted_N{N}/twopass_fold*", pooled=True),
             "variant 2 (orig. pos.)": load(f"s4_method/native_mp151200/planted_N{N}/twopass_original_fold*", pooled=True),
             f"plain N={N}": load(f"s1_eval/native_mp151200/planted_N{N}/plain")}
    rows_N = set(cells[f"plain N={N}"].qid)
    cells["E (k frames)"] = E[E.qid.isin(rows_N)]          # the same rows as the planted split at this N
    out += [f"## Planted N={N}: per task", ""] + by_task(cells, "task") + [""]
    for task in ("cnt_edit1", "cnt_insert1"):
        out += [f"## Planted N={N}: {task} by k", ""] + by_k(cells, "task, k", task) + [""]
for N in (64, 256):
    tp = load(f"s4_method/native_mp151200/uniform_N{N}/twopass_fold*", pooled=True)
    cells = {"E (k frames)": E, f"two-pass fitted uniform N={N}": tp, f"plain uniform N={N}": load(f"s1_eval/native_mp151200/uniform_N{N}/plain")}
    out += [f"## Uniform (official grid) N={N}: per task", ""] + by_task(cells, "task") + [""]
    kept = tp.groupby("qtype").agg(kept=("n_evid", "mean"), k=("k_true", "mean"), fp=("gate_fp", "mean"), fn=("gate_fn", "mean")).reindex(TASKS)
    out += [f"## Uniform N={N}: blocks kept by the gate per task (true needles k; false blocks fp; labelled frames missed fn)", "",
            "| task | kept blocks | k | fp | fn |", "|---|---|---|---|---|"]
    out += [f"| {t} | {r.kept:.1f} | {r.k:.1f} | {r.fp:.2f} | {r.fn:.2f} |" for t, r in kept.iterrows()]
    out += [""]
    for task in ("cnt_edit1", "cnt_insert1"):
        out += [f"## Uniform N={N}: {task} by k", ""] + by_k(cells, "task, k", task) + [""]
text = "\n".join(out)
open(f"{Q}/s4_method/TWOPASS_BY_TASK_K.md", "w").write(text + "\n")
print(text)
