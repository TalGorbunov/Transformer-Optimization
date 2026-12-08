"""CPU tests for experiments/diag_fit.py on synthetic data. Run: python tests/test_diag_fit.py"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from experiments.diag_fit import (annotate, concat, fit_alpha, fit_margins, load_runs, main, read_table,  # noqa: E402
                                  summary_table)

NS = (8, 16, 32, 64, 128)


# ------------------------------------------------------------------------------ synthetic writers
def _write_csv(path, rows, cols):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def flip_tables(N, alpha=0.72, n_pairs=40, seed=0, qtype="steps_in_room", arm="plain", layers=(20,), golds=(1, 2, 3),
                gamma=None, gamma_C=2.0, amp=20.0, sigma=0.2, qid_prefix="q"):
    """pairs/controls/logits rows for one N; median dnorm = amp * N^-alpha (* (gold+C)^-gamma if gamma) with
    lognormal noise. Each pair = one evid flip; controls = replay (0) / ctrl / perm rows."""
    rng = np.random.RandomState(seed + N)
    pairs, controls, logits = [], [], []
    for i in range(n_pairs):
        gold = golds[i % len(golds)]
        qid = f"{qid_prefix}_{qtype}_N{N}_{i:04d}"
        flip_t = int(rng.randint(0, N))
        for layer in layers:
            med = amp * N ** (-alpha) * ((gold + gamma_C) ** (-gamma) if gamma is not None else 1.0)
            d = med * np.exp(sigma * rng.randn())
            pairs.append(dict(qid=qid, qtype=qtype, n_frames=N, gold=gold, flip_t=flip_t, flip_kind="evid", arm=arm, layer=layer,
                              locus="final", dnorm=f"{d:.6f}", base_norm="100"))
            if i < 10:
                for kind, v in (("replay", 0.0), ("ctrl", 0.05 * np.exp(0.1 * rng.randn())), ("perm", 0.1)):
                    controls.append(dict(qid=qid, qtype=qtype, n_frames=N, kind=kind, arm=arm, layer=layer, locus="final",
                                         dnorm=f"{v:.6f}", base_norm="100"))
        mb = 2.0 - 0.02 * N + 0.3 * rng.randn()
        pred_base = gold if mb > 0 else gold + 1
        logits.append(dict(qid=qid, qtype=qtype, n_frames=N, gold=gold, arm=arm, flip_kind="evid", margin_base=f"{mb:.4f}",
                           margin_flip=f"{mb - 1.0:.4f}", pred_base=pred_base, pred_flip=pred_base + 1, dlogit="1.0"))
        if i < 10:
            logits.append(dict(qid=qid, qtype=qtype, n_frames=N, gold=gold, arm=arm, flip_kind="ctrl", margin_base=f"{mb:.4f}",
                               margin_flip=f"{mb + 0.05:.4f}", pred_base=pred_base, pred_flip=pred_base, dlogit="0.05"))
    return pairs, controls, logits


PAIR_COLS = "qid,qtype,n_frames,gold,flip_t,flip_kind,arm,layer,locus,dnorm,base_norm".split(",")
CTRL_COLS = "qid,qtype,n_frames,kind,arm,layer,locus,dnorm,base_norm".split(",")
LOGIT_COLS = "qid,qtype,n_frames,gold,arm,flip_kind,margin_base,margin_flip,pred_base,pred_flip,dlogit".split(",")


def write_flip_run(d, N, **kw):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "report.txt").write_text("synthetic")
    pairs, controls, logits = flip_tables(N, **kw)
    _write_csv(d / "pairs.csv", pairs, PAIR_COLS)
    _write_csv(d / "controls.csv", controls, CTRL_COLS)
    _write_csv(d / "logits.csv", logits, LOGIT_COLS)
    (d / "config.json").write_text(json.dumps({"config": f"seq_len_{N}", "split": "test", "qtypes": [kw.get("qtype", "steps_in_room")],
                                               "arms": [kw.get("arm", "plain")], "attn_sharpen": 0, "sharpen_from_layer": 12,
                                               "attn_logn_sref": 0, "adapter": None}))


def _tables(rows, cols, N, cfg=None):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.csv"
        _write_csv(p, rows, cols)
        return annotate(read_table(p), cfg or {}, f"run_N{N}")


# --------------------------------------------------------------------------------------- tests
def test_alpha_recovers_exponent():
    P, Cc = [], []
    for N in NS:
        pairs, controls, _ = flip_tables(N, alpha=0.72, n_pairs=60)
        P.append(_tables(pairs, PAIR_COLS, N))
        Cc.append(_tables(controls, CTRL_COLS, N))
    res = fit_alpha(concat(P), concat(Cc), n_boot=500)
    assert len(res["cells"]) == 1, res["cells"]
    c = res["cells"][0]
    assert (c["qtype"], c["arm"], c["cond"], c["model"], c["layer"], c["locus"]) == ("steps_in_room", "plain", "base", "frozen", 20, "final")
    assert abs(c["alpha"] - 0.72) < 0.03, c["alpha"]
    assert c["ci"][0] < 0.72 < c["ci"][1] and c["r2"] > 0.95, (c["ci"], c["r2"])
    assert c["N"] == list(NS) and c["n"] == [60] * 5
    assert c["floors"]["replay"]["max"] == 0.0 and 0.03 < c["floors"]["ctrl"]["median"] < 0.07 and c["floors"]["perm"]["per_N"][8] == 0.1
    assert set(c["by_gold"]) == {"1", "2", "3"} and all(abs(f["alpha"] - 0.72) < 0.1 for f in c["by_gold"].values())
    assert set(c["by_position"]) == {"first", "middle", "last"}
    assert "pooled alpha 0.7" in c["pooled_vs_stratified"]


def test_alpha_legacy_columns_and_missing_N():
    rows = []
    rng = np.random.RandomState(1)
    for N in (8, 32, 128):                        # legacy schema: sample_id, no qtype, no flip_kind variety
        for i in range(30):
            rows.append(dict(sample_id=f"s{N}_{i}", n_frames=N, gold=0, flip_t=1, flip_kind="evid", arm="plain", layer=20, locus="final",
                             dnorm=f"{5 * N ** -0.5 * np.exp(0.1 * rng.randn()):.5f}", base_norm=1))
    t = _tables(rows, list(rows[0]), 0, cfg={"data_root": "x/seq_len_8/y", "attn_logn_sref": 0, "peft_adapter": "checkpoints/ada"})
    c = fit_alpha(t, None, n_boot=200)["cells"][0]
    assert c["qtype"] == "steps_in_room" and c["model"] == "ada" and c["cond"] == "base" and c["N"] == [8, 32, 128]
    assert abs(c["alpha"] - 0.5) < 0.05 and c["floors"] == {}


def test_margins():
    L = [_tables(flip_tables(N, n_pairs=30)[2], LOGIT_COLS, N) for N in NS]
    res = fit_margins(concat(L))
    c = res["cells"][0]
    assert c["N"] == list(NS) and c["n"] == [30] * 5 and all(v == 1.0 for v in c["flip_changes_answer"])
    assert all(abs(f - 0.05) < 1e-6 for f in c["noise_floor"]) and c["n_cross_zero"] == 128 and 0 <= c["accuracy"][0] <= 1


def test_cli_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for N in (8, 16, 32, 64):
            write_flip_run(td / "d1" / f"plain_N{N}", N, n_pairs=20)
            write_flip_run(td / "d1" / f"fenced_N{N}", N, n_pairs=20, arm="fenced", alpha=0.0, amp=5.0)
        out = td / "fits"
        assert main(["alpha", "--runs", str(td / "d1" / "*"), "--out", str(out / "alpha.json"), "--n-boot", "100"]) == 0
        assert main(["margins", "--runs", str(td / "d1" / "*"), "--out", str(out / "margins.json")]) == 0
        assert main(["summary", "--alpha", str(out / "alpha.json"), "--margins", str(out / "margins.json")]) == 0
        for name in ("alpha", "margins"):
            assert (out / f"{name}.json").exists() and (out / f"{name}.csv").exists(), name
        al = json.loads((out / "alpha.json").read_text())
        arms = {c["arm"]: c["alpha"] for c in al["cells"]}
        assert abs(arms["plain"] - 0.72) < 0.1 and abs(arms["fenced"]) < 0.1, arms
        from experiments.diag_fit import cond_of
        # the recorded D1 run dirs carry the D3 conds in their config.json; the fitter must still read them
        assert cond_of({"cond": "tau3L12"}) == "tau3L12" and cond_of({"attn_sharpen": 1.0}) == "base" and cond_of({"attn_logn_sref": 3398}) == "logn3398"
        assert "| plain |" in summary_table(al) and load_runs([str(td / "nowhere")], "pairs") is None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name); fn()
    print("ALL OK")
