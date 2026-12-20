"""Batch acceptance for one evaluation machine: validate -> manifest -> ZIP -> verify -> ACCEPTED marker (no torch).
A batch is accepted only if every one of the 36 expected runs is present exactly once, complete (CSV+JSON valid), internally consistent,
actual/allobs pairs share initial weights and training masks, and the manifest and ZIP re-verify from disk."""
import json, time, zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import jobs as J
from . import pipeline as P

KEYS = ["test_mech", "window_rule", "support", "calibrated", "thr_mode"]
METRICS = ["pr_auc", "roc_auc", "fa_per_1k", "event_recall"]        # always finite; delay is NaN ONLY when event_recall == 0 (no event detected)


def _read(p):
    return pd.read_csv(p, keep_default_na=False, na_values=[""])


def check_batch(out_root, machine, mode="eval"):
    """Returns (fails, runs) where runs is a list of dicts with the JSON content of each valid run."""
    out_root = Path(out_root); fails = []
    def chk(ok, msg):
        if not ok: fails.append(msg)
    chk(machine in P.EVAL_MACHINES, f"{machine} is not one of the fixed evaluation machines")
    jobs = J.job_order([machine]); want = {J.Job(*j): None for j in jobs}
    nrows = J.expected_rows(mode); scen = len(P.TEST_GRID) + (len(P.EVENT_SCENARIOS) if mode == "eval" else 0)
    # ---- 1. exactly the expected files (nothing missing, nothing stray, no temp files) ----
    expected_names = {out_root / j.model / n for j in jobs for n in (J.stem(j) + ".csv", J.stem(j) + ".json")}
    present = {p for m in J.MODEL_SCHEMES for p in (out_root / m).glob(f"{machine}__*")} if out_root.exists() else set()
    chk(not (expected_names - present), f"missing files: {sorted(p.name for p in expected_names - present)[:6]} ({len(expected_names - present)} total)")
    chk(not (present - expected_names), f"unexpected files (temp, stray or wrong names): {sorted(p.name for p in present - expected_names)[:6]}")
    runs, keys = [], Counter()
    for j in jobs:
        csv, js = J.paths(out_root, j)
        ok, why = J.check_pair(csv, js, j, nrows)
        if not ok:
            fails.append(f"{J.stem(j)}: {why}"); continue
        meta = json.loads(js.read_text()); df = _read(csv)
        keys[(meta["machine"], meta["model"], meta["scheme"], meta["flag"], meta["seed"])] += 1
        n = f"{j.model}/{J.stem(j)}"
        # ---- 2. CSV content ----
        for col, val in (("machine", j.machine), ("model", j.model), ("train_scheme", j.scheme), ("flag", j.flag), ("seed", j.seed)):
            chk((df[col].astype(str) == str(val)).all(), f"{n}: column {col} != {val}")
        chk(len(df) == nrows and not df.duplicated(KEYS + ["rate"]).any(), f"{n}: variant grid has duplicates or wrong size")
        chk(df.groupby("test_mech").size().eq(16).all() and df.test_mech.nunique() == scen, f"{n}: scenario/variant grid incomplete")
        chk(set(df.window_rule) == set(P.RULES) and set(df.support) == set(P.SUPPORTS) and set(df.thr_mode) == {"clean", "matched"}
            and set(df.calibrated.astype(str)) == {"True", "False"}, f"{n}: rule/support/calibration/threshold grid incomplete")
        chk(all(df.apply(lambda r: r.relation == P.relation(j.scheme, r.test_mech), axis=1)), f"{n}: relation label wrong")
        chk((df.finite.astype(str) == "True").all() and np.isfinite(df.threshold).all() and np.isfinite(df[["score_min", "score_max"]]).all().all(), f"{n}: non-finite scores or thresholds")
        for c in METRICS:
            chk(c in df and np.isfinite(df[c]).all() and (df[c] >= 0).all(), f"{n}: metric {c} missing, non-finite or negative")
        for c in ("pr_auc", "roc_auc", "event_recall"):
            chk(c in df and ((df[c] >= 0) & (df[c] <= 1)).all(), f"{n}: {c} outside [0,1]")
        if "delay" in df and "event_recall" in df:
            nan_d = df.delay.isna(); rec0 = df.event_recall == 0
            chk(not (nan_d & ~rec0).any(), f"{n}: delay is NaN although an event was detected (event_recall > 0)")
            chk(not (~nan_d & rec0).any(), f"{n}: delay is set although no event was detected (event_recall == 0)")
            chk(np.isfinite(df.delay[~nan_d]).all() and (df.delay[~nan_d] >= 0).all(), f"{n}: delay negative or infinite")
        else:
            fails.append(f"{n}: delay or event_recall column missing")
        for c in ("test_mask_sha", "val_mask_sha"):
            chk(c in df and df[c].astype(str).str.len().gt(0).all(), f"{n}: column {c} missing or empty")
        if {"threshold", "test_mech"} <= set(df):
            ev = df[df.test_mech.isin(P.EVENT_SCENARIOS)].pivot_table(index=["test_mech", "window_rule", "support", "calibrated"], columns="thr_mode", values="threshold")
            chk(len(ev) > 0 and np.allclose(ev["clean"], ev["matched"]), f"{n}: event scenarios must use the clean threshold for thr_mode matched (no label-derived threshold)")
        chk("prevalence" in df and df.prevalence.between(0, 1, inclusive="neither").all(), f"{n}: prevalence missing or invalid")
        chk(df.n_scored.nunique() == 1, f"{n}: n_scored varies inside the run")
        # ---- 3. JSON ----
        chk(meta["run_mode"] == mode, f"{n}: run_mode {meta['run_mode']}")
        chk(meta["protocol_tag"] == J.PROTOCOL_TAG, f"{n}: protocol_tag {meta['protocol_tag']}")
        chk(meta["git_dirty"] is False and meta["git_commit"], f"{n}: dirty or unknown commit")
        chk(meta["config"] == J.FROZEN_CFG, f"{n}: config {meta['config']} != frozen {J.FROZEN_CFG}")
        chk(len(meta["loss"]) == J.FROZEN_CFG["epochs"] and np.isfinite(meta["loss"]).all() and meta["all_finite"] is True, f"{n}: loss history or finite flag")
        runs.append(dict(meta, _job=j, _df=df))
    dup = [k for k, v in keys.items() if v > 1]
    chk(not dup, f"duplicated runs: {dup}")
    chk(len(runs) == len(want) and set(keys) == {tuple(j) for j in want}, f"valid runs {len(runs)} of {len(want)}")
    if not runs:
        return fails, runs
    # ---- 4. batch-wide consistency ----
    for field in ("git_commit", "protocol_sha256", "torch"):
        vals = {r[field] for r in runs}; chk(len(vals) == 1, f"mixed {field}: {sorted(map(str, vals))}")
    chk(len({r["gpu"] for r in runs}) == 1, f"mixed GPU: {sorted({str(r['gpu']) for r in runs})}")
    chk(len({int(r["_df"].n_scored.iloc[0]) for r in runs}) == 1, "n_scored differs between runs")
    by = {(r["_job"].model, r["_job"].scheme, r["_job"].seed, r["_job"].flag): r for r in runs}
    for (model, scheme, seed, flag), r in by.items():
        if flag != "actual":
            continue
        o = by.get((model, scheme, seed, "allobs"))
        if o is None:
            fails.append(f"{model}/{scheme}/s{seed}: no allobs partner (invalid actual/allobs pairing)"); continue
        chk(r["init_hash"] == o["init_hash"], f"{model}/{scheme}/s{seed}: actual vs allobs differ in initial weights")
        chk(list(r["mask_hashes"]) == list(o["mask_hashes"]), f"{model}/{scheme}/s{seed}: actual vs allobs differ in training masks")
    for (model, scheme, seed, flag) in by:
        if flag == "allobs" and (model, scheme, seed, "actual") not in by:
            fails.append(f"{model}/{scheme}/s{seed}: allobs without actual partner")
    for model in J.MODEL_SCHEMES:
        for seed in range(J.N_SEEDS):
            h = {s: tuple(by[(model, s, seed, "actual")]["mask_hashes"]) for s in J.MODEL_SCHEMES[model] if (model, s, seed, "actual") in by}
            chk(len(set(h.values())) == len(h), f"{model}/s{seed}: different schemes share training masks")
        for scheme in J.MODEL_SCHEMES[model]:
            ih = [by[(model, scheme, sd, "actual")]["init_hash"] for sd in range(J.N_SEEDS) if (model, scheme, sd, "actual") in by]
            chk(len(set(ih)) == len(ih), f"{model}/{scheme}: initial weights do not differ between seeds")
    # test masks are flag-, model- and scheme-independent: realised missing rates must agree for each (seed, scenario)
    # exact test-mask (and matched-validation-mask) hashes: one per (seed, scenario) across ALL models, schemes and flags; stochastic scenarios differ between seeds
    hs = pd.concat([r["_df"][["seed", "test_mech", "test_mask_sha", "val_mask_sha"]] for r in runs if {"test_mask_sha", "val_mask_sha"} <= set(r["_df"])] or [pd.DataFrame(columns=["seed", "test_mech", "test_mask_sha", "val_mask_sha"])])
    for c in ("test_mask_sha", "val_mask_sha"):
        multi = hs.groupby(["seed", "test_mech"])[c].nunique()
        chk((multi == 1).all(), f"{c} differs between runs of the same seed and scenario: {multi[multi > 1].index.tolist()[:4]}")
    t1 = hs.drop_duplicates(["seed", "test_mech"]).groupby("test_mech").test_mask_sha.nunique()
    chk(len(hs) == 0 or (all(t1[k] == J.N_SEEDS for k in t1.index if k != "none") and t1.get("none", 1) == 1), "test masks do not differ between seeds (or 'none' is not a single mask)")
    allr = pd.concat([r["_df"][["seed", "test_mech", "rate", "synthetic_missing", "missing"]] for r in runs])
    spread = allr.groupby(["seed", "test_mech", "rate"])[["synthetic_missing", "missing"]].agg(lambda s: s.max() - s.min())
    chk((spread.fillna(0) < 1e-9).all().all(), "test masks differ between runs of the same seed/scenario")
    return fails, runs


def summarize(runs):
    R = pd.DataFrame([dict(model=r["_job"].model, scheme=r["_job"].scheme, flag=r["_job"].flag, seed=r["_job"].seed, train_s=r["train_seconds"],
                           score_s=r["score_seconds"], job_s=r.get("job_seconds") or (r["train_seconds"] + r["score_seconds"]), peak_gpu_mb=r.get("peak_gpu_mb"),
                           n_params=r["n_params"], final_loss=r["loss"][-1]) for r in runs])
    tot = dict(n_runs=len(R), total_job_hours=float(R.job_s.sum() / 3600), train_hours=float(R.train_s.sum() / 3600), score_hours=float(R.score_s.sum() / 3600),
               peak_gpu_mb_max=(None if R.peak_gpu_mb.isna().all() else float(R.peak_gpu_mb.max())),
               gpu=runs[0]["gpu"], torch=runs[0]["torch"], git_commit=runs[0]["git_commit"], protocol_tag=runs[0]["protocol_tag"],
               protocol_sha256=runs[0]["protocol_sha256"])
    per = R.groupby(["model", "scheme"]).agg(runs=("seed", "size"), train_s=("train_s", "mean"), score_s=("score_s", "mean"), job_s=("job_s", "mean"),
                                              peak_gpu_mb=("peak_gpu_mb", "max"), final_loss=("final_loss", "mean")).round(1)
    return R, per, tot


def _lines(out_root, files):
    return [f"{J.sha256_file(f)}  {f.relative_to(out_root).as_posix()}" for f in sorted(files)]


def run_files(out_root, machine):
    return [p for j in J.job_order([machine]) for p in J.paths(out_root, j)]


def make_manifest_and_zip(out_root, machine, tot):
    out_root = Path(out_root); md = out_root / "manifests"; zd = out_root / "zips"
    files = run_files(out_root, machine)
    man = md / f"{machine}.sha256"; mj = md / f"{machine}.json"; zp = zd / f"{machine}.zip"
    J.atomic_write(man, "\n".join(_lines(out_root, files)) + "\n")
    J.atomic_write(mj, json.dumps(dict(machine=machine, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), n_files=len(files), **tot), indent=1))
    tmp = zp.with_name(zp.name + ".tmp"); zd.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files + [man, mj]:
            z.write(f, f.relative_to(out_root).as_posix())
    tmp.replace(zp)
    return man, mj, zp


def verify_manifest_and_zip(out_root, machine):
    """Independent re-read from disk. Returns a list of failures."""
    out_root = Path(out_root); fails = []
    man = out_root / "manifests" / f"{machine}.sha256"; mj = out_root / "manifests" / f"{machine}.json"; zp = out_root / "zips" / f"{machine}.zip"
    for p in (man, mj, zp):
        if not p.exists():
            return [f"missing {p}"]
    listed = {}
    for ln in man.read_text().splitlines():
        h, rel = ln.split("  ", 1); listed[rel] = h
    expected = {f.relative_to(out_root).as_posix() for f in run_files(out_root, machine)}
    if set(listed) != expected:
        fails.append(f"manifest lists {len(listed)} files, expected {len(expected)} (diff {sorted(set(listed) ^ expected)[:4]})")
    for rel, h in listed.items():
        f = out_root / rel
        if not f.exists() or J.sha256_file(f) != h:
            fails.append(f"manifest hash mismatch or missing file: {rel}")
    try:
        with zipfile.ZipFile(zp) as z:
            bad = z.testzip()
            if bad: fails.append(f"zip member corrupt: {bad}")
            names = set(z.namelist()); want = expected | {f"manifests/{machine}.sha256", f"manifests/{machine}.json"}
            if names != want or len(z.namelist()) != len(names):
                fails.append(f"zip members differ from manifest (diff {sorted(names ^ want)[:4]})")
            import hashlib
            for rel in names & want:
                h = hashlib.sha256(z.read(rel)).hexdigest()
                if h != J.sha256_file(out_root / rel):
                    fails.append(f"zip member differs from disk: {rel}")
    except zipfile.BadZipFile as e:
        fails.append(f"zip unreadable: {e}")
    return fails


def write_accepted(out_root, machine):
    out_root = Path(out_root); md = out_root / "manifests"
    J.atomic_write(md / f"{machine}.ACCEPTED", json.dumps(dict(machine=machine, accepted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    manifest_sha256=J.sha256_file(md / f"{machine}.sha256"), zip_sha256=J.sha256_file(out_root / "zips" / f"{machine}.zip")), indent=1))
