import os, subprocess, sys
import numpy as np
from maskaudit import fill, scoring
from maskaudit.h2 import baselines as BL, pipeline as P
from maskaudit.h2.windows import window_scores
from test_h2_pipeline import synth
from h2_fakes import untagged_checkout


def _prep():
    tr, te, y = synth(); return P.prepare_machine(tr, te), y


def test_pca_adapter_equals_run_machine_scoring():
    prep, _ = _prep(); fitted = BL.fit_baselines(prep["Zfit"]); f = BL.make_err_fn("pca", fitted)
    rng = np.random.default_rng(0); x = rng.standard_normal((3, 50, prep["Zfit"].shape[1])).astype(np.float32); m = np.ones_like(x)
    err = f(x, m); assert err.shape == x.shape
    for b in range(3):
        ref = scoring.point_scores(x[b].astype(float), fitted["pca"].reconstruct(x[b].astype(float)), np.ones(x[b].shape))
        assert np.allclose(window_scores(err[b:b + 1], m[b:b + 1], "last")[0], ref[-1], atol=1e-4)
        assert np.allclose(window_scores(err[b:b + 1], m[b:b + 1], "window_mean")[0], ref.mean(), atol=1e-4)


def test_iforest_adapter_broadcasts_row_score():
    prep, _ = _prep(); fitted = BL.fit_baselines(prep["Zfit"], n_estimators=10); f = BL.make_err_fn("iforest", fitted)
    x = np.random.default_rng(1).standard_normal((2, 40, prep["Zfit"].shape[1])).astype(np.float32); err = f(x, np.ones_like(x))
    ref = -fitted["iforest"].score_samples(x.reshape(-1, x.shape[2]).astype(float)).reshape(2, 40)
    assert np.allclose(err[..., 0], ref, atol=1e-5) and np.allclose(err[..., 0], err[..., -1])


def test_baselines_run_through_the_h2_grid_with_identical_masks():
    prep, y = _prep(); fitted = BL.fit_baselines(prep["Zfit"], n_estimators=10)
    out = {n: P.evaluate_model(BL.make_err_fn(n, fitted), prep, BL.TRAIN_SCHEME, BL.FLAG, n, "machine-x", 0, y=y, L=50, val_stride=5) for n in BL.BASELINES}
    for n, rows in out.items():
        assert len(rows) == 112 and all(r["finite"] for r in rows) and {r["flag"] for r in rows} == {"none"}
        assert {r["relation"] for r in rows if r["test_mech"] == "none"} == {"matched"} and {r["relation"] for r in rows if r["test_mech"] == "mcar"} == {"shifted"}
    key = lambda r: (r["test_mech"], r["rate"])
    a = {key(r): (r["synthetic_missing"], r["missing"], r["n_scored"]) for r in out["pca"]}
    assert a == {key(r): (r["synthetic_missing"], r["missing"], r["n_scored"]) for r in out["iforest"]}      # same test masks and timestamps


def _run(co, env, script, *args):
    return subprocess.run([sys.executable, str(co / "scripts" / script), *args], capture_output=True, text=True, env=env, cwd=co)


def test_rescoring_eval_refused_in_isolated_untagged_checkout(tmp_path):
    """Isolation: the script runs from a throw-away UNTAGGED copy (no data), so this test can never start a real evaluation, whatever the real checkout's tag state."""
    co, env = untagged_checkout(tmp_path); out = tmp_path / "out"; out.mkdir()
    r = _run(co, env, "rescore_baselines.py", "--eval", "--out-root", str(out))
    assert r.returncode == 2 and "REFUSED" in r.stderr and "protocol-h2-v1" in r.stderr and not any(out.iterdir())
    assert not (co / "results").exists() and not (co / "data").exists()


def test_rescoring_eval_refused_when_tagged_but_dirty(tmp_path):
    co, env = untagged_checkout(tmp_path, tag="protocol-h2-v1", dirty=True); out = tmp_path / "out"; out.mkdir()
    r = _run(co, env, "rescore_baselines.py", "--eval", "--out-root", str(out))
    assert r.returncode == 2 and "REFUSED" in r.stderr and "dirty" in r.stderr and not any(out.iterdir())


def test_rescoring_machine_guard_in_isolated_checkout(tmp_path):
    co, env = untagged_checkout(tmp_path)
    r = _run(co, env, "rescore_baselines.py", "--eval", "--machines", "machine-1-1", "--out-root", str(tmp_path / "o"))
    assert r.returncode == 2 and "fixed 10-machine" in r.stderr
