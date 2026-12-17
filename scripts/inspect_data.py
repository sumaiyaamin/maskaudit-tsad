"""Report shape, NaNs, constant channels and anomaly rate. Run after download. Usage: python scripts/inspect_data.py [root]"""
import sys
import numpy as np
from maskaudit.data.load import load_smd, load_psm

root = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
print("SMD: machine, train shape, test shape, NaNs, const-in-train, const-in-train-but-varying-in-test, anomaly rate")
for i, n in [(1, 8), (2, 9), (3, 11)]:
    for j in range(1, n + 1):
        tr, te, y = load_smd(root, f"machine-{i}-{j}")
        ct = tr.std(0) < 1e-8
        print("SMD", f"machine-{i}-{j}", tr.shape, te.shape, int(np.isnan(tr).sum() + np.isnan(te).sum()), int(ct.sum()),
              int((ct & (te.std(0) >= 1e-8)).sum()), round(float(y.mean()), 4))


def nan_report(name, X):
    m = np.isnan(X); T, D = X.shape
    print(f"PSM {name}: shape={X.shape} NaNs={int(m.sum())} ({m.mean():.4%}) rows_with_NaN={int(m.any(1).sum())} "
          f"rows_all_NaN={int(m.all(1).sum())} cols_with_NaN={int(m.any(0).sum())}")
    for c in np.where(m.any(0))[0]:
        idx = np.where(m[:, c])[0]
        run = best = 0
        for v in m[:, c]:
            run = run + 1 if v else 0; best = max(best, run)
        print(f"   col {c:2d}: n={len(idx):6d}  first={idx[0]}  last={idx[-1]}  longest_run={best}")


tr, te, y = load_psm(root)
print("PSM lengths: train", len(tr), "test", len(te), "(published: 132,481 / 87,841)  anomaly rate", round(float(y.mean()), 4))
nan_report("train", tr); nan_report("test", te)
print("PSM constant train columns:", int((np.nanstd(tr, 0) < 1e-8).sum()))
