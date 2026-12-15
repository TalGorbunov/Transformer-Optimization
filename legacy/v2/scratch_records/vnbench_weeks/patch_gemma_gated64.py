"""Patch the Gemma oracle-gated N=64 number (job 175914) into every week-1 record. Run AFTER collect_week1.sh cell4."""
import re, subprocess, sys
from pathlib import Path

ROOT = Path("/home/tal.gorbunov/projects/Transformer-Optimization")
MEM = Path("/home/tal.gorbunov/.claude/projects/-home-tal-gorbunov-projects-Transformer-Optimization/memory/vnbench-week1-oct11.md")
PLAN = Path("/home/tal.gorbunov/.claude/plans/i-think-i-want-abstract-sparrow.md")
runs = sorted((ROOT / "outputs/scaleup/vnbench/gemma-3-12b/s3_oracle/native/planted_N64/gated").glob("2*/eval.csv"))
if not runs:
    sys.exit("no eval.csv for the gated N=64 cell yet")
report = (runs[-1].parent / "report.txt").read_text()
m = re.search(r"OVERALL acc (\d+)/(\d+) = ([0-9.]+)", report)
pf = re.search(r"parse_fail=(\d+) \(([0-9.]+)\)", report)
n_ok, n_rows, acc = int(m[1]), int(m[2]), float(m[3])
acc3 = f"{acc:.3f}"
pf_pct = f"{100 * float(pf[2]):.1f}%"
curves = (ROOT / "outputs/scaleup/vnbench/gemma-3-12b/CURVES.md").read_text()
gated = curves.split("## `s3_oracle/native/planted_N{N}/gated`")[1]
byk = {k: re.search(rf"^\| {re.escape(k)} \| (.*) \|$", gated, re.M)[1].split(" | ") for k in ("k=1", "k=2", "k=3-4")}
assert all(len(v) == 3 for v in byk.values()), byk
k64 = {k: v[2].split(" ")[0] for k, v in byk.items()}
k8 = {k: v[0].split(" ")[0] for k, v in byk.items()}
end = subprocess.run(["sacct", "-j", "175914", "-X", "-n", "-o", "End,Elapsed"], capture_output=True, text=True).stdout.split()
end_hm, elapsed = end[0][11:16], end[1]
print(f"gated N=64: {acc3} ({n_ok}/{n_rows}), parse_fail {pf_pct}, by k {k8} -> {k64}, job end {end_hm} elapsed {elapsed}")

def sub(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, (path, old[:60], text.count(old))
    path.write_text(text.replace(old, new))
    print("patched", path.name, "|", old[:50])

state = ROOT / "outputs/scaleup/STATE.md"
sub(state, "oracle-gated **0.505 / 0.469 / (pending)** = the Qwen shape (plain falls with N, the fenced gated read is flat and lower).",
    f"oracle-gated **0.505 / 0.469 / {acc3}** (n=1,344 at N=64, parse_fail {pf_pct}; by k: k=1 {k8['k=1']} -> {k64['k=1']}, "
    f"k=2 {k8['k=2']} -> {k64['k=2']}, k=3-4 {k8['k=3-4']} -> {k64['k=3-4']}) = the Qwen shape (plain falls with N, the fenced gated read is flat and lower).")
sub(state, "standalone 175914 (~18:00, pending at the time of writing).", f"standalone 175914 done {end_hm} ({elapsed}).")
sub(state, "gated 0.51 -> 0.47 at N=8/16); InternVL", f"gated 0.51 -> 0.47 -> {acc:.2f} at N=8/16/64: the fenced oracle read is flat and lower on a second backbone); InternVL")
index = ROOT / "outputs/scaleup/INDEX.md"
sub(index, "gated **0.505 / 0.469 / —** (parse_fail ≤ 5%)", f"gated **0.505 / 0.469 / {acc3}** (parse_fail ≤ 5%)")
sub(index, "| gated N=64 PENDING (~18:00) |", "| DONE 10-11 |")
for p in (ROOT / "docs/VNBENCH_2026-10-09.md", PLAN):
    sub(p, "gated 0.505/0.469 (N=64 pending)", f"gated 0.505/0.469/{acc3}")
sub(MEM, "oracle-gated 0.505 / 0.469 at\n  N=8/16 (parse_fail <= 5%) = the Qwen shape; N=64 cells via standalone jobs 175910 (done) / 175914 (originals",
    f"oracle-gated 0.505 / 0.469 / {acc3}\n  (parse_fail <= 5%) = the Qwen shape; N=64 cells via standalone jobs 175910 / 175914 (both done; originals")
ledger = ROOT / "outputs/scaleup/jobs.tsv"
rows = ledger.read_text().split("\n")
for i, r in enumerate(rows):
    f = r.split("\t")
    if f and f[0] == "175914":
        f[f.index("running")] = (f"done {elapsed[:-3].replace(':', 'h')}: {acc3} ({n_rows} rows, parse_fail {pf[2]}) "
                                 f"-> gemma gated ladder 0.505 / 0.469 / {acc3}")
        rows[i] = "\t".join(f)
        print("patched ledger 175914")
ledger.write_text("\n".join(rows))

# final GPU-h over the week-1 GPU jobs (every ledger row 175646-175967 not on the CPU QOS), from SLURM accounting
ids = sorted({r.split("\t")[0] for r in rows if r.split("\t")[0].isdigit() and 175646 <= int(r.split("\t")[0]) <= 175967
              and r.split("\t")[7] != "4h_0g"})
acct = subprocess.run(["sacct", "-j", ",".join(ids), "-X", "-n", "-o", "ElapsedRaw,AllocTRES%60"], capture_output=True, text=True).stdout
gpu_h = 0.0
for line in acct.strip().split("\n"):
    secs, tres = line.split(None, 1)
    g = re.search(r"gres/gpu=(\d+)", tres)
    gpu_h += int(secs) / 3600 * (int(g[1]) if g else 1)
print(f"GPU-h: {gpu_h:.1f} over {len(ids)} GPU jobs")
sub(state, "~39 GPU-h over 17 GPU jobs", f"~{gpu_h:.0f} GPU-h over {len(ids)} GPU jobs")
sub(MEM, "175646-175967, ~39 GPU-h", f"175646-175967, ~{gpu_h:.0f} GPU-h")
