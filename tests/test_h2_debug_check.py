import json, os, subprocess, sys
import numpy as np
import pandas as pd
from maskaudit.h2 import pipeline as P


def fake_run(root, model, scheme, flag, seed=0, epochs=2, init="aa", masks=("m1", "m2"), metrics=False, n_scored=900):
    rows = []
    for mech, rate in P.TEST_GRID:
        for r in P.RULES:
            for s in P.SUPPORTS:
                for c in (False, True):
                    for t in ("clean", "matched"):
                        d = dict(machine="machine-1-1", model=model, train_scheme=scheme, flag=flag, seed=seed, test_mech=mech, rate=rate, window_rule=r, support=s,
                                 calibrated=c, thr_mode=t, threshold=1.0, score_min=0.0, score_max=2.0, finite=True, n_scored=n_scored, prevalence=np.nan)
                        if metrics: d["pr_auc"] = 0.5
                        rows.append(d)
    f = root / model / f"machine-1-1__{scheme}__{flag}__s{seed}.csv"; f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f, index=False)
    f.with_suffix(".json").write_text(json.dumps(dict(loss=[1.0] * epochs, train_seconds=10.0, score_seconds=60.0, init_hash=init, mask_hashes=list(masks), n_params=1000,
                                                      config=dict(epochs=epochs), all_finite=True, peak_gpu_mb=None, device="cpu")))


def run_check(tmp, n):
    env = {**os.environ, "PYTHONPATH": "src"}
    return subprocess.run([sys.executable, "scripts/check_h2_debug.py", "--dir", str(tmp), "--expect-runs", str(n)], capture_output=True, text=True, env=env)


def test_checker_passes_a_valid_debug_run(tmp_path):
    for flag in ("actual", "allobs"):
        fake_run(tmp_path, "lstm_ae", "mixture", flag); fake_run(tmp_path, "lstm_ae", "mnar30", flag, masks=("n1", "n2"))
    r = run_check(tmp_path, 4)
    assert r.returncode == 0 and "DEBUG RUN OK" in r.stdout, r.stdout + r.stderr


def test_checker_rejects_metrics_and_flag_dependent_masks_or_weights(tmp_path):
    fake_run(tmp_path, "lstm_ae", "mixture", "actual", metrics=True); fake_run(tmp_path, "lstm_ae", "mixture", "allobs", init="bb", masks=("x", "y"))
    r = run_check(tmp_path, 2)
    assert r.returncode == 1 and "metric columns" in r.stdout and "differ in initial weights or masks" in r.stdout
