import numpy as np
from maskaudit.run import run_machine
from maskaudit.synthetic import make_series, inject


def test_run_machine_smoke_and_rq0():
    full = make_series(T=5000, seed=0)
    te, y = inject(full[2500:], n_events=6)
    rows = run_machine("syn", full[:2500], te, y, mechs=("mcar", "mar"), rates=(0.3,), n_estimators=10)
    import pandas as pd
    d = pd.DataFrame(rows)
    assert {"pca", "iforest", "mask_only"} <= set(d.model)
    assert d.pr_auc.between(0, 1).all() and np.isfinite(d.fa_per_1k).all()
    mo = d[(d.model == "mask_only") & (d.mech == "mcar")]
    assert abs(mo.roc_auc.iloc[0] - 0.5) < 0.1          # RQ0: mask alone is uninformative under MCAR
    ev = d[(d.mech == "event") & (d.model == "mask_only")]
    assert ev.roc_auc.iloc[0] > 0.7                      # but event-linked dropout leaks the label (RQ4 motivation)
