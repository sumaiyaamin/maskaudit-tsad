"""Report shape, NaNs, constant channels and anomaly rate. Run after download."""
import sys
import numpy as np
from maskaudit.data.load import load_smd, load_psm

root = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
rows = []
for i, n in [(1, 8), (2, 9), (3, 11)]:
    for j in range(1, n + 1):
        tr, te, y = load_smd(root, f"machine-{i}-{j}")
        rows.append((f"machine-{i}-{j}", tr.shape, te.shape, int(np.isnan(tr).sum() + np.isnan(te).sum()), int((tr.std(0) < 1e-8).sum()), float(y.mean())))
for r in rows:
    print("SMD", *r)
tr, te, y = load_psm(root)
print("PSM", tr.shape, te.shape, "nan", int(np.isnan(tr).sum() + np.isnan(te).sum()), "anomaly", round(float(y.mean()), 4))
