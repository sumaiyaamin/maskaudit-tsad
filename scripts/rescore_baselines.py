"""Re-score PCA and Isolation Forest through the H2 pipeline (same timestamps 99..T-1, calibration, thresholds, masks, seeds).
Output: <out-root>/<model>/<machine>__clean__none__s<seed>.csv/.json (default results/h2/baselines_rescored). The primary baseline results are never touched.
Same completion/atomicity rules as run_h2.py (JSON last, incomplete outputs quarantined, no --force). No torch needed.
  python scripts/rescore_baselines.py --eval  [--machines ...]      # needs HEAD tagged protocol-h2-v1 on a clean tree (uses test labels for metrics)
  python scripts/rescore_baselines.py --debug                       # machine-1-1, no labels, no metrics
"""
import argparse, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
import pandas as pd

from maskaudit.data.load import load_smd
from maskaudit.h2 import baselines as BL, jobs as J, pipeline as P

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/raw")
ap.add_argument("--eval", action="store_true"); ap.add_argument("--debug", action="store_true")
ap.add_argument("--machines", nargs="*", default=None); ap.add_argument("--models", nargs="+", default=list(BL.BASELINES), choices=list(BL.BASELINES))
ap.add_argument("--seeds", type=int, default=J.N_SEEDS); ap.add_argument("--out-root", default=None); ap.add_argument("--list-pending", action="store_true")
a = ap.parse_args()
assert P.draw_eval_machines() == P.EVAL_MACHINES
if a.eval == a.debug:
    ap.error("choose exactly one of --eval / --debug")
mode = "debug" if a.debug else "eval"
machines = [P.DEBUG_MACHINE] if a.debug else (a.machines or P.EVAL_MACHINES)
if a.eval and (P.DEBUG_MACHINE in machines or any(m not in P.EVAL_MACHINES for m in machines)):
    ap.error("evaluation machines must come from the fixed 10-machine draw")
if a.debug and a.machines and a.machines != [P.DEBUG_MACHINE]:
    ap.error("--debug runs machine-1-1 only")
out_root = Path(a.out_root or ("results/h2_debug/baselines_rescored" if a.debug else "results/h2/baselines_rescored"))
jobs = [J.Job(m, mdl, BL.TRAIN_SCHEME, BL.FLAG, s) for m in machines for mdl in a.models for s in range(a.seeds)]
nrows = J.expected_rows(mode)
status = {j: J.classify(out_root, j, mode) for j in jobs}
print(f"[{mode}] {len(jobs)} baseline jobs: " + ", ".join(f"{sum(v == k for v in status.values())} {k}" for k in ("complete", "incomplete", "pending")))
if a.list_pending:
    sys.exit(0)
if a.eval:
    err = J.eval_gate(REPO)
    if err:
        print("REFUSED:", err, file=sys.stderr); sys.exit(2)
git = J.git_state(REPO)
prov = dict(git_commit=git["git_commit"], git_dirty=git["git_dirty"], run_mode=mode, protocol_tag=J.PROTOCOL_TAG if J.PROTOCOL_TAG in git["git_tags"] else None,
            protocol_sha256=J.sha256_file(REPO / "PROTOCOL_H2.md"), device="cpu", torch=None, gpu=None)
cache = {}
for job in jobs:
    if status[job] == "complete":
        continue
    if status[job] == "incomplete":
        print("quarantined", J.quarantine(out_root, job))
    if job.machine not in cache:
        cache.clear(); tr, te, y = load_smd(a.root, job.machine); prep = P.prepare_machine(tr, te)
        cache[job.machine] = (prep, BL.fit_baselines(prep["Zfit"]), None if a.debug else y)
    prep, fitted, labels = cache[job.machine]
    t0 = time.time()
    rows = P.evaluate_model(BL.make_err_fn(job.model, fitted), prep, job.scheme, job.flag, job.model, job.machine, job.seed, y=labels)
    info = dict(prov, machine=job.machine, model=job.model, scheme=job.scheme, flag=job.flag, seed=job.seed, loss=[], init_hash="n/a", mask_hashes=[],
                train_seconds=0.0, score_seconds=time.time() - t0, config=dict(pca_variance=0.95, iforest_trees=50, iforest_random_state=0),
                all_finite=all(r["finite"] for r in rows))
    csv, _ = J.paths(out_root, job); J.write_job_outputs(csv, pd.DataFrame(rows), info)
    print(f"{csv.name}: {len(rows)} rows, {info['score_seconds']:.0f}s", flush=True)
