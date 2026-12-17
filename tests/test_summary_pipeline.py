import os, subprocess, sys
from pathlib import Path
from maskaudit.run import run_machine
from maskaudit.synthetic import make_series, inject
import pandas as pd


def test_summarize_runs_on_small_synthetic_results(tmp_path):
    full = make_series(T=4000, seed=0); tr = full[:2000]; te, y = inject(full[2000:], n_events=5)
    for tag, native in [("smd_split_ffill", "ffill"), ("psm_split_ffill", "ffill"), ("psm_split_drop_rows", "drop_rows")]:
        d = tmp_path / "base" / tag; d.mkdir(parents=True)
        names = ["machine-1-1", "machine-1-2", "machine-1-3", "machine-1-4"] if tag.startswith("smd") else ["psm"]
        for i, n in enumerate(names):
            rows = run_machine(n, tr + 0.01 * i, te, y, seeds=(0, 1) if tag.startswith("smd") else (0,), n_estimators=10, native_policy=native)
            pd.DataFrame(rows).to_csv(d / f"{n}.csv", index=False)
    out = tmp_path / "sum"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    r = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "summarize.py"), str(tmp_path / "base"), "--out", str(out)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-800:]
    for f in ("A_delta_vs_gapfree.csv", "B_H1_single_switch_effects.csv", "B_H1_variance_fractions.csv", "C_H3_thresholds.csv",
              "D_RQ0_mask_only_vs_chance.csv", "E_PSM_descriptive_both_native_policies.csv", "SUMMARY.md"):
        assert (out / f).exists()
    D = pd.read_csv(out / "D_RQ0_mask_only_vs_chance.csv")
    assert {"mcar@30", "event_leak"} <= set(D.scen) and "p_holm" in D.columns
