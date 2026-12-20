"""H2 runner: interruption-safe, one machine per invocation in evaluation. No --force: a complete run is never retrained.
Each run = <machine>__<scheme>__<flag>__s<seed>.csv + .json. The JSON is written (atomically) LAST and is the completion marker;
a CSV without a valid JSON is INCOMPLETE: it is moved to <out-root>/_incomplete/ and the job is rerun (never skipped).

Evaluation (needs HEAD tagged protocol-h2-v1 on a clean checkout; exactly one machine per batch):
  python scripts/run_h2.py --eval --machines machine-1-4 --out-root /content/drive/MyDrive/maskaudit/h2 --time-budget-min 150
  python scripts/run_h2.py --eval --machines machine-1-4 --out-root ... --list-pending       # status only, no torch/data
Debug / runtime profiling on machine-1-1 ONLY (no labels are read, no metrics are computed or written):
  python scripts/run_h2.py --debug --models lstm_ae scca_ad --schemes mixture --flags actual allobs --seeds 1 --epochs 2
"""
import argparse, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
from maskaudit.h2 import jobs as J  # noqa: E402
from maskaudit.h2 import pipeline as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/raw")
ap.add_argument("--eval", action="store_true", help="the 10 fixed evaluation machines, ONE per invocation (machine-1-1 refused)")
ap.add_argument("--debug", action="store_true", help="machine-1-1 only: profiling, finite checks, NO labels/metrics")
ap.add_argument("--machines", nargs="*", default=None)
ap.add_argument("--models", nargs="+", default=["lstm_ae", "scca_ad"], choices=["lstm_ae", "scca_ad"])
ap.add_argument("--schemes", nargs="+", default=None)
ap.add_argument("--flags", nargs="+", default=list(J.FLAGS), choices=list(J.FLAGS))
ap.add_argument("--seeds", type=int, default=J.N_SEEDS)
ap.add_argument("--epochs", type=int, default=None, help="debug only; evaluation uses the frozen config")
ap.add_argument("--out-root", default=None, help="default results/h2 (eval) or results/h2_debug (debug); may be a mounted Drive path")
ap.add_argument("--max-jobs", type=int, default=None, help="stop cleanly after this many NEW trainings")
ap.add_argument("--time-budget-min", type=float, default=None, help="stop cleanly before starting a job that may not finish in time")
ap.add_argument("--list-pending", action="store_true", help="print job status (complete / incomplete / pending) and exit")
a = ap.parse_args()

assert P.draw_eval_machines() == P.EVAL_MACHINES, "fixed machine draw changed"
if a.eval == a.debug:
    ap.error("choose exactly one of --eval / --debug")
mode = "debug" if a.debug else "eval"
if a.debug and a.epochs is None:
    a.epochs = 2
if a.eval and a.epochs is not None:
    ap.error("--epochs is not allowed with --eval (frozen training config)")
if a.eval and (not a.machines or len(a.machines) != 1):
    ap.error("--eval runs exactly one machine per invocation: pass --machines <machine>")
machines = [P.DEBUG_MACHINE] if a.debug else a.machines
if a.eval and (P.DEBUG_MACHINE in machines or any(m not in P.EVAL_MACHINES for m in machines)):
    ap.error("evaluation machines must come from the fixed 10-machine draw (machine-1-1 is debug-only)")
if a.debug and a.machines and a.machines != [P.DEBUG_MACHINE]:
    ap.error("--debug runs machine-1-1 only")
out_root = Path(a.out_root or ("results/h2_debug" if a.debug else "results/h2"))
if a.eval and out_root.name == "h2_debug":
    ap.error("evaluation output must not go to a debug folder")
jobs = J.job_order(machines, a.models, a.schemes, a.flags, a.seeds)
if not jobs:
    ap.error("no jobs selected (check --models/--schemes)")
nrows = J.expected_rows(mode)

status = {j: J.classify(out_root, j, mode) for j in jobs}
n = {k: sum(v == k for v in status.values()) for k in ("complete", "incomplete", "pending")}
print(f"[{mode}] {machines} -> {len(jobs)} jobs: {n['complete']} complete, {n['incomplete']} incomplete (will be quarantined and rerun), {n['pending']} pending")
if a.list_pending:
    for j, s in status.items():
        if s != "complete":
            print(f"  {s:10s} {j.model}/{J.stem(j)}")
    sys.exit(0)

if a.eval:   # BEFORE data or torch is touched
    err = J.eval_gate(REPO)
    if err:
        print("REFUSED:", err, file=sys.stderr); sys.exit(2)
todo = [j for j in jobs if status[j] != "complete"]
if not todo:
    print("nothing to do: every job is complete"); sys.exit(0)

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from maskaudit.data.load import load_smd  # noqa: E402
from maskaudit.h2.train import TRAIN_CFG, make_err_fn, train_model  # noqa: E402

assert dict(TRAIN_CFG) == J.FROZEN_CFG, "training config differs from the frozen config"
prov = J.provenance(REPO, mode, torch)
if a.eval and prov["protocol_tag"] is None:
    print("REFUSED: protocol tag missing", file=sys.stderr); sys.exit(2)
print(f"commit {prov['git_commit'][:10]} tag {prov['protocol_tag']} torch {prov['torch']} gpu {prov['gpu']}", flush=True)

t_start, done, longest, cache = time.time(), 0, 600.0, {}   # longest = assumed duration of the first job (s)
for job in todo:
    if a.max_jobs is not None and done >= a.max_jobs:
        print(f"--max-jobs {a.max_jobs} reached: stopping cleanly"); break
    if a.time_budget_min is not None and (time.time() - t_start) + 1.2 * longest > a.time_budget_min * 60:
        print(f"time budget: not enough left for another job (longest so far {longest:.0f}s): stopping cleanly"); break
    moved = J.quarantine(out_root, job) if status[job] == "incomplete" else []
    if moved:
        print(f"quarantined incomplete outputs of {J.stem(job)}: {moved}", flush=True)
    if job.machine not in cache:
        cache.clear()
        tr, te, y = load_smd(a.root, job.machine)
        cache[job.machine] = (P.prepare_machine(tr, te), None if a.debug else y)   # debug never passes labels downstream
    prep, labels = cache[job.machine]
    t_job = time.time()
    cfg = {"epochs": a.epochs} if a.epochs else None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, info = train_model(job.model, prep, job.machine, job.seed, scheme=job.scheme, flag=job.flag, cfg=cfg)
    t0 = time.time()
    rows = P.evaluate_model(make_err_fn(model), prep, job.scheme, job.flag, job.model, job.machine, job.seed, y=labels)
    info.update(prov, machine=job.machine, model=job.model, scheme=job.scheme, flag=job.flag, seed=job.seed,
                score_seconds=time.time() - t0, config={**TRAIN_CFG, **(cfg or {})},
                n_params=sum(p.numel() for p in model.parameters()), all_finite=all(r["finite"] for r in rows),
                peak_gpu_mb=(torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None),
                job_seconds=None)
    info["job_seconds"] = time.time() - t_job
    csv, _ = J.paths(out_root, job)
    J.write_job_outputs(csv, pd.DataFrame(rows), info)
    longest, done = max(longest if done else 0.0, info["job_seconds"]), done + 1
    print(f"{csv.name}: {len(rows)} rows, train {info['train_seconds']:.0f}s, score {info['score_seconds']:.0f}s "
          f"[{done}/{len(todo)} this session, {(time.time() - t_start) / 60:.1f} min]", flush=True)
left = sum(J.classify(out_root, j, mode) != "complete" for j in jobs)
print(f"session finished: {done} trained, {left} of {len(jobs)} jobs still not complete")
