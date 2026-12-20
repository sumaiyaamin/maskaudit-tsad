"""Job list, atomic output and completion rules for the H2 runner (no torch; unit-testable).

COMPLETION RULE. A run is complete only if BOTH <stem>.csv and <stem>.json exist and are valid:
  the JSON parses, carries every REQUIRED_KEYS entry, names the same job, and its ``csv_sha256`` / ``n_rows`` match the CSV on disk.
Writing order: CSV (atomic replace) -> JSON (atomic replace, LAST). The JSON is the completion marker.
Anything else (CSV without JSON, JSON without CSV, hash/row mismatch, unparsable JSON, temp files) is INCOMPLETE:
it is never counted as done and never skipped; on resume it is moved to ``_incomplete/<utc stamp>/`` (kept, not deleted) and the job is rerun.
"""
import hashlib, json, os, shutil, subprocess, sys, time
from collections import namedtuple
from pathlib import Path

from . import pipeline as P

PROTOCOL_TAG = "protocol-h2-v1"
LSTM_SCHEMES = ("clean", "mcar30", "block30", "mnar30", "mixture")
MODEL_SCHEMES = {"lstm_ae": LSTM_SCHEMES, "scca_ad": ("mixture",)}
FLAGS = ("actual", "allobs")
N_SEEDS = 3
FROZEN_CFG = dict(epochs=30, batch=64, lr=1e-3, grad_clip=1.0, window=100, stride=10)   # must equal train.TRAIN_CFG (torch test + runner assert)
REQUIRED_KEYS = ("machine", "model", "scheme", "flag", "seed", "run_mode", "csv_sha256", "n_rows", "loss", "init_hash", "mask_hashes",
                 "train_seconds", "score_seconds", "config", "all_finite", "git_commit", "git_dirty", "protocol_tag", "device")

Job = namedtuple("Job", "machine model scheme flag seed")


def expected_rows(mode):
    """16 variants per scenario (2 rules x 2 supports x raw/calibrated x clean/matched); events only in evaluation mode."""
    n_scen = len(P.TEST_GRID) + (len(P.EVENT_SCENARIOS) if mode == "eval" else 0)
    return n_scen * 16


def job_order(machines, models=("lstm_ae", "scca_ad"), schemes=None, flags=FLAGS, seeds=N_SEEDS):
    """Machine-major; within a machine model -> scheme -> seed -> flag, so the two flags of one (model, scheme, seed) are adjacent."""
    jobs = []
    for m in machines:
        for model in models:
            for scheme in (schemes or MODEL_SCHEMES[model]):
                if scheme not in MODEL_SCHEMES[model]:
                    continue
                for s in range(seeds):
                    for f in flags:
                        jobs.append(Job(m, model, scheme, f, s))
    return jobs


def stem(job):
    return f"{job.machine}__{job.scheme}__{job.flag}__s{job.seed}"


def paths(out_root, job):
    d = Path(out_root) / job.model
    return d / (stem(job) + ".csv"), d / (stem(job) + ".json")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def atomic_write(path, data):
    """Write to a temp file in the same directory, fsync, then os.replace (atomic on POSIX, incl. Drive FUSE best-effort)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data if isinstance(data, bytes) else data.encode())
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_job_outputs(csv_path, df, info):
    """CSV first, JSON last. ``info`` gets csv_sha256 and n_rows added; the JSON rename is the completion marker."""
    csv_path = Path(csv_path)
    atomic_write(csv_path, df.to_csv(index=False))
    info = dict(info, csv_sha256=sha256_file(csv_path), n_rows=len(df))
    atomic_write(csv_path.with_suffix(".json"), json.dumps(info, indent=1))
    return info


def check_pair(csv_path, json_path, job=None, n_rows=None):
    """Return (ok, reason). Used by the runner (resume) and by the validator."""
    csv_path, json_path = Path(csv_path), Path(json_path)
    if not csv_path.exists() or not json_path.exists():
        return False, "csv or json missing"
    try:
        j = json.loads(json_path.read_text())
    except Exception as e:  # truncated / corrupt JSON
        return False, f"json unreadable: {e.__class__.__name__}"
    if not isinstance(j, dict):
        return False, "json is not an object"
    miss = [k for k in REQUIRED_KEYS if k not in j]
    if miss:
        return False, f"json lacks {miss}"
    if job is not None and (j["machine"], j["model"], j["scheme"], j["flag"], j["seed"]) != tuple(job):
        return False, "json names a different job"
    if sha256_file(csv_path) != j["csv_sha256"]:
        return False, "csv sha256 does not match json (truncated or modified)"
    if n_rows is not None and j["n_rows"] != n_rows:
        return False, f"json n_rows {j['n_rows']} != expected {n_rows}"
    return True, "ok"


def leftovers(out_root, job):
    """Files that exist for this job (final names or temp files)."""
    csv, js = paths(out_root, job)
    pref = stem(job)
    return sorted(p for p in csv.parent.glob(pref + ".*") if p.exists()) if csv.parent.exists() else []


def classify(out_root, job, mode):
    """'complete' | 'pending' (nothing on disk) | 'incomplete' (anything else on disk)."""
    csv, js = paths(out_root, job)
    ok, _ = check_pair(csv, js, job, expected_rows(mode))
    if ok:
        return "complete"
    return "incomplete" if leftovers(out_root, job) else "pending"


def quarantine(out_root, job):
    """Move this job's partial/invalid files to <out_root>/_incomplete/<stamp>/ (never deleted). Returns the moved names."""
    files = leftovers(out_root, job)
    if not files:
        return []
    dest = Path(out_root) / "_incomplete" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) / job.model
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.move(str(f), str(dest / f.name))
    return [f.name for f in files]


def _git(*args, cwd=None):
    r = subprocess.run(["git", *args], capture_output=True, text=True, cwd=cwd)
    return r.stdout.strip() if r.returncode == 0 else None


def git_state(repo, ignore=("results/h2", "results/h2_debug")):
    """Exact commit, dirty flag (tracked changes and untracked files, except the output folders), tags pointing at HEAD."""
    commit = _git("rev-parse", "HEAD", cwd=repo)
    spec = ["status", "--porcelain", "--", ".", *[f":(exclude){p}" for p in ignore]]
    dirty = _git(*spec, cwd=repo)
    tags = (_git("tag", "--points-at", "HEAD", cwd=repo) or "").split()
    return dict(git_commit=commit, git_dirty=(dirty is None or dirty != ""), git_dirty_files=(dirty or "").splitlines()[:20], git_tags=tags)


def provenance(repo, mode, torch_mod):
    g = git_state(repo)
    cuda = torch_mod.cuda.is_available()
    protocol = Path(repo) / "PROTOCOL_H2.md"
    return dict(**g, run_mode=mode, protocol_tag=(PROTOCOL_TAG if PROTOCOL_TAG in g["git_tags"] else None),
                protocol_sha256=sha256_file(protocol) if protocol.exists() else None,
                torch=torch_mod.__version__, python=sys.version.split()[0], cuda=getattr(torch_mod.version, "cuda", None),
                gpu=torch_mod.cuda.get_device_name(0) if cuda else None, gpu_total_mb=(torch_mod.cuda.get_device_properties(0).total_memory / 1e6 if cuda else None),
                utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def eval_gate(repo):
    """Evaluation refuses to start unless HEAD carries the protocol tag and the tree is clean. Returns an error string or None."""
    g = git_state(repo)
    if g["git_commit"] is None:
        return "not a git checkout: evaluation needs the exact commit recorded"
    if PROTOCOL_TAG not in g["git_tags"]:
        return f"HEAD is not tagged {PROTOCOL_TAG}: no evaluation run before the protocol is frozen (tags at HEAD: {g['git_tags'] or 'none'})"
    if g["git_dirty"]:
        return f"working tree is dirty ({g['git_dirty_files'][:5]}): evaluation needs a clean checkout of the tagged commit"
    return None
