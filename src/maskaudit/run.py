"""Baseline grid for one machine: PCA / IsolationForest / mask-only under gap mechanisms.

Baselines are fitted on COMPLETE normal training data (they are not mask-trained); gaps are applied to
validation and test only. Thresholds: 'clean' = frozen on complete validation scores, 'matched' = recalibrated
on validation data with the same gap mechanism (unlabelled, normal only). No test labels touch any fit.
"""
import numpy as np
from sklearn.ensemble import IsolationForest

from . import fill, metrics as mt, thresholds
from .data.split import apply_scaler, fit_scaler, train_val_split
from .factorial import Cell, prepare
from .gaps import generators as g
from .models.mask_only import missing_fraction_score
from .models.pca_recon import PCARecon
from .scoring import point_scores


def pick_driver(Z_train):
    c = np.abs(np.corrcoef(Z_train.T)); np.fill_diagonal(c, 0)
    return int(np.nan_to_num(c).mean(axis=0).argmax())


class GapFactory:
    """Builds masks for any mechanism; MAR/MNAR intercepts fitted on training data only, then frozen."""

    def __init__(self, Z_train, beta=2.0, mean_len=10, rate_in=0.5, rate_out=0.1):
        self.Z, self.beta, self.mean_len, self.rin, self.rout = Z_train, beta, mean_len, rate_in, rate_out
        self.driver = pick_driver(Z_train); self._p = {}

    def make(self, mech, Z, rate, rng, labels=None):
        T, D = Z.shape
        if mech == "none": return np.ones((T, D), np.float32)
        if mech == "mcar": return g.mcar(T, D, rate, rng)
        if mech == "block": return g.block(T, D, rate, rng, self.mean_len)
        if mech == "mar":
            k = ("mar", rate); self._p.setdefault(k, g.fit_mar(self.Z, rate, self.beta, self.driver))
            return g.apply_mar(Z, self._p[k], rng)
        if mech == "mnar":
            k = ("mnar", rate); self._p.setdefault(k, g.fit_mnar(self.Z, rate, self.beta))
            return g.apply_mnar(Z, self._p[k], rng)
        if mech == "event":
            return g.event_linked(labels, D, self.rout, self.rin, rng)
        raise ValueError(mech)


def run_machine(name, Xtr, Xte, y, mechs=("mcar", "block", "mar", "mnar"), rates=(0.1, 0.3, 0.5),
                seeds=(0,), q=0.99, n_estimators=50, event=True):
    mu, sd = fit_scaler(Xtr); Ztr = apply_scaler(Xtr, mu, sd); Zte = apply_scaler(Xte, mu, sd)
    Zfit, Zval = train_val_split(Ztr, 0.2, 100)
    D = Zte.shape[1]; init = np.zeros(D)  # scaled training mean
    gf = GapFactory(Zfit)
    pca = PCARecon(0.95).fit(Zfit)
    iso = IsolationForest(n_estimators=n_estimators, random_state=0).fit(Zfit)
    scenarios = [(m, r) for m in mechs for r in rates] + ([("event", 0.0)] if event else [])
    rows = []
    for mech, rate in scenarios:
        for seed in seeds:
            sid = seed * 1009 + int(rate * 100) * 31 + len(mech) * 7  # same seed for every model
            Mte = gf.make(mech, Zte, rate, np.random.default_rng(sid), labels=y)
            Mval_clean = np.ones_like(Zval, dtype=np.float32)
            Mval_match = gf.make("mcar" if mech == "event" else mech, Zval, rate if mech != "event" else 0.3,
                                 np.random.default_rng(sid + 1))
            base = dict(machine=name, mech=mech, rate=rate, seed=seed, missing=float(1 - Mte.mean()),
                        prevalence=mt.prevalence(y))

            def emit(model, values, support, s_te, s_val_clean, s_val_match):
                for mode, sv in (("clean", s_val_clean), ("matched", s_val_match)):
                    thr = thresholds.quantile_threshold(sv, q)
                    rec, dl = mt.event_recall_and_delay(y, s_te, thr)
                    rows.append({**base, "model": model, "values": values, "support": support, "thr_mode": mode,
                                 "pr_auc": mt.pr_auc(y, s_te), "roc_auc": mt.roc_auc(y, s_te),
                                 "fa_per_1k": mt.false_alarms_per_1k(y, s_te, thr),
                                 "event_recall": rec, "delay": dl})

            for values in ("filled", "true"):
                for support in ("observed", "all"):
                    c = Cell(values, "actual", support)
                    sc = {}
                    for key, Z, M in (("te", Zte, Mte), ("vc", Zval, Mval_clean), ("vm", Zval, Mval_match)):
                        x, _, w = prepare(Z, M, fill.causal_ffill(Z, M, init), c)
                        sc[key] = point_scores(x, pca.reconstruct(x), w)
                    emit("pca", values, support, sc["te"], sc["vc"], sc["vm"])
            for values in ("filled", "true"):  # IF scores the whole vector: no observed-only switch
                sc = {}
                for key, Z, M in (("te", Zte, Mte), ("vc", Zval, Mval_clean), ("vm", Zval, Mval_match)):
                    x = fill.causal_ffill(Z, M, init) if values == "filled" else Z
                    sc[key] = -iso.score_samples(x)
                emit("iforest", values, "all", sc["te"], sc["vc"], sc["vm"])
            sc = {"te": missing_fraction_score(Mte), "vc": missing_fraction_score(Mval_clean),
                  "vm": missing_fraction_score(Mval_match)}
            emit("mask_only", "none", "n/a", sc["te"], sc["vc"], sc["vm"])
    return rows
