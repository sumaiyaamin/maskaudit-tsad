"""Synthetic H2 batch for the runner/validator tests (no torch, no data, no research numbers)."""
import hashlib
import numpy as np
import pandas as pd
from maskaudit.h2 import jobs as J, pipeline as P

COMMIT = "a" * 40


def _h(*a):
    return hashlib.sha256("|".join(map(str, a)).encode()).hexdigest()[:16]


def fake_rows(job, n_scored=900, mode="eval"):
    scen = list(P.TEST_GRID) + ([(e, 0.0) for e in P.EVENT_SCENARIOS] if mode == "eval" else [])
    rows = []
    for mech, rate in scen:
        for r in P.RULES:
            for s in P.SUPPORTS:
                for c in (False, True):
                    for t in ("clean", "matched"):
                        rows.append(dict(machine=job.machine, model=job.model, train_scheme=job.scheme, flag=job.flag, seed=job.seed, test_mech=mech, rate=rate,
                                         relation=P.relation(job.scheme, mech), synthetic_missing=0.1 + 0.01 * job.seed, missing=0.12 + 0.01 * job.seed,
                                         n_scored=n_scored, prevalence=0.05, test_mask_sha=_h('tm', mech, 0 if mech == 'none' else job.seed), val_mask_sha=_h('vm', mech, job.seed), window_rule=r, support=s, calibrated=c, thr_mode=t, threshold=1.0,
                                         score_min=0.0, score_max=2.0, finite=True, pr_auc=0.3, roc_auc=0.7, fa_per_1k=5.0, event_recall=0.5, delay=3.0))
    return pd.DataFrame(rows)


def fake_info(job, **kw):
    d = dict(machine=job.machine, model=job.model, scheme=job.scheme, flag=job.flag, seed=job.seed, run_mode="eval",
             loss=[1.0] * 30, init_hash=_h("init", job.model, job.scheme, job.seed), mask_hashes=[_h("m", job.model, job.scheme, job.seed, e) for e in range(2)],
             train_seconds=100.0, score_seconds=20.0, job_seconds=121.0, config=dict(J.FROZEN_CFG), all_finite=True, git_commit=COMMIT, git_dirty=False,
             protocol_tag=J.PROTOCOL_TAG, protocol_sha256="p" * 64, torch="2.9.0", gpu="Tesla T4", device="cuda", n_params=1000, peak_gpu_mb=300.0)
    d.update(kw)
    return d


def write_fake_job(root, job, mode="eval", info_kw=None, rows_kw=None):
    csv, _ = J.paths(root, job)
    df = fake_rows(job, mode=mode)
    for k, v in (rows_kw or {}).items():
        df[k] = v
    return J.write_job_outputs(csv, df, fake_info(job, **(info_kw or {})))


def write_fake_batch(root, machine="machine-1-4"):
    for j in J.job_order([machine]):
        write_fake_job(root, j)


def untagged_checkout(tmp_path, tag=None, dirty=False):
    """A throw-away git checkout (scripts/, src/, PROTOCOL_H2.md; NO data, NO results) that is NOT the real repository.
    Evaluation entry points run from here see REPO = this copy, so the gate is exercised in an isolated untagged (or tagged+dirty) state and,
    even if the gate were broken, there is no data to evaluate and nothing is written into the real repository. Returns (path, env)."""
    import os, shutil, subprocess
    from pathlib import Path
    real = Path(__file__).resolve().parents[1]
    co = Path(tmp_path) / "checkout"; co.mkdir()
    shutil.copytree(real / "scripts", co / "scripts"); shutil.copytree(real / "src", co / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copy(real / "PROTOCOL_H2.md", co / "PROTOCOL_H2.md")
    def git(*a): subprocess.run(["git", *a], cwd=co, capture_output=True, text=True, check=True)
    git("init", "-q"); git("config", "user.email", "t@t"); git("config", "user.name", "t"); git("add", "."); git("commit", "-qm", "copy")
    if tag:
        git("tag", tag)
    if dirty:
        (co / "scripts" / "extra.py").write_text("# uncommitted\n")
    assert not (co / "data").exists() and not (co / "results").exists()
    return co, {**os.environ, "PYTHONPATH": str(co / "src")}
