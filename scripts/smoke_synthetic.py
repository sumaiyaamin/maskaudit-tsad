"""End-to-end smoke test on SYNTHETIC data: gaps -> fill -> PCA -> 8 factorial cells -> metrics.
Numbers are a pipeline check only and must not be reported as results."""
import numpy as np
from maskaudit import fill, metrics as mt, thresholds
from maskaudit.data.split import fit_scaler, apply_scaler, train_val_split
from maskaudit.factorial import ALL_CELLS, prepare
from maskaudit.gaps import generators as g
from maskaudit.models.pca_recon import PCARecon
from maskaudit.scoring import point_scores
from maskaudit.synthetic import make_series, inject

rng = np.random.default_rng(0)
full = make_series(T=12000, seed=0)  # one process, split in time (a new seed would change the mixing matrix)
Xtr = full[:6000]; Xte, y = inject(full[6000:])
mu, sd = fit_scaler(Xtr); Ztr = apply_scaler(Xtr, mu, sd); Zte = apply_scaler(Xte, mu, sd)
Ztr_fit, Zval = train_val_split(Ztr, 0.2, 100)
model = PCARecon(0.95).fit(Ztr_fit)
Mval = g.mcar(len(Zval), Zval.shape[1], 0.3, rng)
Mte = g.block(len(Zte), Zte.shape[1], 0.3, rng)
init = np.zeros(Zte.shape[1])
print(f"prevalence={mt.prevalence(y):.3f}  test missing={1 - Mte.mean():.3f}")
print(f"{'cell':34s} PR-AUC ROC-AUC FA/1k")
for c in ALL_CELLS:
    # validation threshold from normal validation scores under the validation gaps
    xv, _, wv = prepare(Zval, Mval, fill.causal_ffill(Zval, Mval, init), c)
    thr = thresholds.quantile_threshold(point_scores(xv, model.reconstruct(xv), wv), 0.99)
    xt, _, wt = prepare(Zte, Mte, fill.causal_ffill(Zte, Mte, init), c)
    s = point_scores(Zte if c.values == "true" else xt, model.reconstruct(xt), wt)
    print(f"{c.name:34s} {mt.pr_auc(y, s):.3f}  {mt.roc_auc(y, s):.3f}  {mt.false_alarms_per_1k(y, s, thr):6.1f}")
