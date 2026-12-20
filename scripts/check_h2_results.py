"""Validate / finalize / verify ONE evaluation machine's H2 batch.
  python scripts/check_h2_results.py --out-root <dir> --machine machine-1-4              # validate only
  python scripts/check_h2_results.py --out-root <dir> --machine machine-1-4 --finalize   # validate -> manifest -> ZIP -> verify -> ACCEPTED
  python scripts/check_h2_results.py --out-root <dir> --machine machine-1-4 --verify     # re-validate an accepted batch and its manifest/ZIP
Exit 0 only if the batch is accepted (finalize/verify) or valid (validate)."""
import argparse, json, sys
from pathlib import Path

import pandas as pd

from maskaudit.h2 import batch as B
from maskaudit.h2 import jobs as J

ap = argparse.ArgumentParser(); ap.add_argument("--out-root", required=True); ap.add_argument("--machine", required=True)
g = ap.add_mutually_exclusive_group(); g.add_argument("--finalize", action="store_true"); g.add_argument("--verify", action="store_true")
a = ap.parse_args()
out = Path(a.out_root)
fails, runs = B.check_batch(out, a.machine)
if runs:
    R, per, tot = B.summarize(runs)
    pd.set_option("display.width", 200)
    print(f"{len(runs)} valid runs of {len(J.job_order([a.machine]))} expected\n\nper (model, scheme), means over 6 runs (seconds):\n{per.to_string()}")
    print(f"\ntotal job time {tot['total_job_hours']:.2f} h (train {tot['train_hours']:.2f} h, score {tot['score_hours']:.2f} h); peak GPU memory {tot['peak_gpu_mb_max']} MB; "
          f"gpu {tot['gpu']}; torch {tot['torch']}; commit {str(tot['git_commit'])[:10]}; tag {tot['protocol_tag']}")
if not fails and a.finalize:
    B.make_manifest_and_zip(out, a.machine, tot)
    fails += B.verify_manifest_and_zip(out, a.machine)
    if not fails:
        B.write_accepted(out, a.machine)
if not fails and a.verify:
    fails += B.verify_manifest_and_zip(out, a.machine)
    acc = out / "manifests" / f"{a.machine}.ACCEPTED"
    if not acc.exists():
        fails.append("no ACCEPTED marker")
    else:
        j = json.loads(acc.read_text())
        if j["manifest_sha256"] != J.sha256_file(out / "manifests" / f"{a.machine}.sha256") or j["zip_sha256"] != J.sha256_file(out / "zips" / f"{a.machine}.zip"):
            fails.append("ACCEPTED marker does not match current manifest/ZIP")
inc = out / "_incomplete"
if inc.exists():
    print(f"note: {sum(1 for _ in inc.rglob('*') if _.is_file())} quarantined incomplete files under {inc} (excluded from the batch)")
if fails:
    print("BATCH REJECTED:\n  " + "\n  ".join(fails)); sys.exit(1)
print("BATCH ACCEPTED" if (a.finalize or a.verify) else "BATCH VALID (not finalized)")
