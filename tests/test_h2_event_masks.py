import numpy as np
import pytest
from maskaudit.h2 import batch as B, jobs as J, pipeline as P
from h2_fakes import write_fake_batch, write_fake_job
from test_h2_pipeline import synth

M = "machine-1-4"


def ev(prep, y, seed=0, flag="actual", name="fake", scale=1.0):
    return P.evaluate_model(lambda x, m: (scale * x ** 2).astype(np.float32), prep, "mcar30", flag, name, "machine-x", seed, y=y, L=50, val_stride=5)


def test_event_matched_threshold_is_the_clean_threshold_and_label_free():
    tr, te, y = synth(); prep = P.prepare_machine(tr, te)
    rows = ev(prep, y)
    for sc in P.EVENT_SCENARIOS:
        for r in [r for r in rows if r["test_mech"] == sc and r["thr_mode"] == "matched"]:
            c = [q for q in rows if q["test_mech"] == sc and q["thr_mode"] == "clean" and (q["window_rule"], q["support"], q["calibrated"]) == (r["window_rule"], r["support"], r["calibrated"])][0]
            assert r["threshold"] == c["threshold"]
    # the label-linked mask (and its realised missing rate) may change with the labels; the event thresholds may not
    y2 = np.zeros_like(y); y2[100:300] = 1
    r2 = ev(prep, y2)
    thr = lambda rs: [(r["test_mech"], r["window_rule"], r["support"], r["calibrated"], r["thr_mode"], r["threshold"]) for r in rs if r["test_mech"] in P.EVENT_SCENARIOS]
    assert thr(rows) == thr(r2)
    assert [r["synthetic_missing"] for r in rows if r["test_mech"] == "event_leak"][0] != [r["synthetic_missing"] for r in r2 if r["test_mech"] == "event_leak"][0]
    # non-event matched thresholds still use the matched (label-free) validation mask
    nm = [r for r in rows if r["test_mech"] == "mcar" and r["window_rule"] == "window_mean" and r["support"] == "all" and not r["calibrated"]]
    assert {r["thr_mode"]: r["threshold"] for r in nm}["clean"] != {r["thr_mode"]: r["threshold"] for r in nm}["matched"]


def test_test_mask_hash_is_independent_of_model_flag_scheme_and_differs_between_seeds():
    tr, te, y = synth(); prep = P.prepare_machine(tr, te)
    a, b = ev(prep, y, flag="actual", name="m1"), ev(prep, y, flag="allobs", name="m2", scale=3.0)
    key = lambda rs, s=None: {(r["seed"], r["test_mech"]): (r["test_mask_sha"], r["val_mask_sha"]) for r in rs}
    assert key(a) == key(b)
    c = ev(prep, y, seed=1)
    ka, kc = key(a), key(c)
    assert ka[(0, "none")][0] == kc[(1, "none")][0]
    assert all(ka[(0, m)][0] != kc[(1, m)][0] for m in ("mcar", "block", "mar", "mnar", "event_leak", "event_mild"))


def test_mask_sha_is_exact():
    m = np.ones((5, 3)); m2 = m.copy(); m2[2, 1] = 0
    assert P.mask_sha(m) == P.mask_sha(m.astype(np.float32)) and P.mask_sha(m) != P.mask_sha(m2)


# ---- validator ----
@pytest.fixture
def batch(tmp_path):
    write_fake_batch(tmp_path); return tmp_path


def fails(root):
    return B.check_batch(root, M)[0]


J1 = J.Job(M, "lstm_ae", "clean", "actual", 0)


def test_delay_nan_allowed_only_without_detection(batch):
    import pandas as pd
    nan = float("nan")
    write_fake_job(batch, J1, rows_kw=dict(event_recall=0.0, delay=nan)); assert fails(batch) == []
    write_fake_job(batch, J1, rows_kw=dict(event_recall=0.5, delay=nan)); assert any("delay is NaN although an event was detected" in x for x in fails(batch))
    write_fake_job(batch, J1, rows_kw=dict(event_recall=0.0, delay=3.0)); assert any("delay is set although no event" in x for x in fails(batch))
    write_fake_job(batch, J1, rows_kw=dict(delay=-1.0)); assert any("delay negative" in x for x in fails(batch))
    write_fake_job(batch, J1, rows_kw=dict(delay=float("inf"))); assert any("delay" in x for x in fails(batch))
    for col in ("pr_auc", "roc_auc", "fa_per_1k", "event_recall"):
        write_fake_job(batch, J1, rows_kw={col: nan}); assert any(col in x for x in fails(batch)), col


def test_test_mask_hash_mismatch_rejected_across_models_schemes_flags(batch):
    for job in (J.Job(M, "scca_ad", "mixture", "allobs", 1), J.Job(M, "lstm_ae", "block30", "actual", 2), J1):
        write_fake_batch(batch)
        write_fake_job(batch, job, rows_kw=dict(test_mask_sha="deadbeef"))
        assert any("test_mask_sha differs" in x for x in fails(batch)), job
    write_fake_batch(batch); write_fake_job(batch, J1, rows_kw=dict(val_mask_sha="x"))
    assert any("val_mask_sha differs" in x for x in fails(batch))


def test_missing_hash_column_and_event_threshold_rule(batch):
    import pandas as pd
    from maskaudit.h2 import jobs as JJ
    csv, js = JJ.paths(batch, J1); df = pd.read_csv(csv, keep_default_na=False, na_values=[""]).drop(columns=["test_mask_sha"])
    JJ.write_job_outputs(csv, df, __import__("json").loads(js.read_text()))
    assert any("test_mask_sha missing" in x for x in fails(batch))
    write_fake_batch(batch)
    df = pd.read_csv(csv, keep_default_na=False, na_values=[""]); i = df.index[(df.test_mech == "event_leak") & (df.thr_mode == "matched")]; df.loc[i, "threshold"] = 9.0
    JJ.write_job_outputs(csv, df, __import__("json").loads(js.read_text()))
    assert any("clean threshold for thr_mode matched" in x for x in fails(batch))
