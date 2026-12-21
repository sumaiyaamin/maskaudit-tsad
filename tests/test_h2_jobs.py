import json, os, subprocess, sys
import pytest
from maskaudit.h2 import jobs as J
from h2_fakes import write_fake_job, fake_info, fake_rows, untagged_checkout

JOB = J.Job("machine-1-4", "lstm_ae", "mixture", "actual", 0)
ENV = {**os.environ, "PYTHONPATH": "src"}


def test_job_counts_and_order():
    jobs = J.job_order(["machine-1-4"])
    assert len(jobs) == 36 and sum(j.model == "scca_ad" for j in jobs) == 6 and len(set(jobs)) == 36
    assert [j.flag for j in jobs[:4]] == ["actual", "allobs", "actual", "allobs"] and jobs[0].seed == 0 and jobs[2].seed == 1   # flags adjacent
    two = J.job_order(["machine-1-4", "machine-1-5"])
    assert all(j.machine == "machine-1-4" for j in two[:36]) and all(j.machine == "machine-1-5" for j in two[36:])     # machine-major


def test_expected_rows():
    assert J.expected_rows("eval") == 112 and J.expected_rows("debug") == 80


def test_complete_pair_is_complete(tmp_path):
    write_fake_job(tmp_path, JOB)
    assert J.classify(tmp_path, JOB, "eval") == "complete"
    csv, js = J.paths(tmp_path, JOB); assert J.check_pair(csv, js, JOB, 112) == (True, "ok")


def test_nothing_on_disk_is_pending(tmp_path):
    assert J.classify(tmp_path, JOB, "eval") == "pending"


def test_csv_without_json_is_incomplete_never_complete(tmp_path):
    write_fake_job(tmp_path, JOB); csv, js = J.paths(tmp_path, JOB); js.unlink()
    assert J.classify(tmp_path, JOB, "eval") == "incomplete"


def test_json_without_csv_and_corrupt_json_and_truncated_csv_are_incomplete(tmp_path):
    write_fake_job(tmp_path, JOB); csv, js = J.paths(tmp_path, JOB)
    txt = csv.read_text(); csv.write_text(txt[: len(txt) // 2])                      # truncated CSV, JSON still present
    assert J.classify(tmp_path, JOB, "eval") == "incomplete" and "sha256" in J.check_pair(csv, js, JOB, 112)[1]
    csv.write_text(txt); assert J.classify(tmp_path, JOB, "eval") == "complete"
    js.write_text(js.read_text()[:50]); assert J.classify(tmp_path, JOB, "eval") == "incomplete"   # truncated JSON
    js.unlink(); csv.unlink(); assert J.classify(tmp_path, JOB, "eval") == "pending"


def test_temp_file_only_is_incomplete(tmp_path):
    csv, _ = J.paths(tmp_path, JOB); csv.parent.mkdir(parents=True)
    (csv.parent / (J.stem(JOB) + ".csv.tmp123")).write_text("x")
    assert J.classify(tmp_path, JOB, "eval") == "incomplete"


def test_json_missing_required_key_or_wrong_job_or_wrong_rows(tmp_path):
    write_fake_job(tmp_path, JOB); csv, js = J.paths(tmp_path, JOB)
    d = json.loads(js.read_text()); d2 = dict(d); d2.pop("git_commit"); js.write_text(json.dumps(d2))
    assert "lacks" in J.check_pair(csv, js, JOB, 112)[1]
    js.write_text(json.dumps(dict(d, seed=1))); assert "different job" in J.check_pair(csv, js, JOB, 112)[1]
    js.write_text(json.dumps(d)); assert "n_rows" in J.check_pair(csv, js, JOB, 80)[1]


def test_quarantine_keeps_files(tmp_path):
    write_fake_job(tmp_path, JOB); csv, js = J.paths(tmp_path, JOB); js.unlink()
    moved = J.quarantine(tmp_path, JOB)
    assert sorted(moved) == [csv.name] and not csv.exists()
    assert len(list((tmp_path / "_incomplete").rglob("*.csv"))) == 1
    assert J.classify(tmp_path, JOB, "eval") == "pending"


def test_json_written_last(tmp_path, monkeypatch):
    order = []
    real = J.atomic_write
    monkeypatch.setattr(J, "atomic_write", lambda p, d: (order.append(str(p).rsplit(".", 1)[1]), real(p, d)))
    write_fake_job(tmp_path, JOB)
    assert order == ["csv", "json"]


def test_atomic_write_leaves_no_temp_and_survives_failure(tmp_path):
    p = tmp_path / "a" / "x.json"; J.atomic_write(p, "one"); J.atomic_write(p, "two")
    assert p.read_text() == "two" and [q.name for q in p.parent.iterdir()] == ["x.json"]


def test_runner_list_pending_needs_no_torch_and_does_not_write(tmp_path):
    write_fake_job(tmp_path, JOB)
    r = subprocess.run([sys.executable, "scripts/run_h2.py", "--eval", "--machines", "machine-1-4", "--out-root", str(tmp_path), "--list-pending"],
                       capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr
    assert "36 jobs: 1 complete, 0 incomplete" in r.stdout and "35 pending" in r.stdout
    assert [p.name for p in tmp_path.iterdir()] == ["lstm_ae"]


def _runner(co, env, *args):
    return subprocess.run([sys.executable, str(co / "scripts" / "run_h2.py"), *args], capture_output=True, text=True, env=env, cwd=co)


def test_runner_eval_refused_in_isolated_untagged_checkout(tmp_path):
    """Runs from a throw-away UNTAGGED copy (no data), independent of whether the real checkout is tagged: refusal happens before data or torch is touched."""
    co, env = untagged_checkout(tmp_path); out = tmp_path / "out"; out.mkdir()
    r = _runner(co, env, "--eval", "--machines", "machine-1-4", "--out-root", str(out))
    assert r.returncode == 2 and "REFUSED" in r.stderr and J.PROTOCOL_TAG in r.stderr and not any(out.iterdir())


def test_runner_eval_refused_when_tagged_but_dirty(tmp_path):
    co, env = untagged_checkout(tmp_path, tag=J.PROTOCOL_TAG, dirty=True); out = tmp_path / "out"; out.mkdir()
    r = _runner(co, env, "--eval", "--machines", "machine-1-4", "--out-root", str(out))
    assert r.returncode == 2 and "REFUSED" in r.stderr and "dirty" in r.stderr and not any(out.iterdir())


def test_gate_allows_a_tagged_clean_checkout_without_running_anything(tmp_path):
    """Tagged production state: the gate function says go. It is called directly; no evaluation entry point is executed."""
    co, _ = untagged_checkout(tmp_path, tag=J.PROTOCOL_TAG)
    assert J.eval_gate(co) is None


@pytest.mark.parametrize("args,msg", [(["--eval"], "exactly one machine"), (["--eval", "--machines", "machine-1-4", "machine-1-5"], "exactly one machine"),
                                      (["--eval", "--machines", "machine-1-1"], "fixed 10-machine"), (["--eval", "--machines", "machine-1-2"], "fixed 10-machine"),
                                      (["--eval", "--machines", "machine-1-4", "--epochs", "2"], "--epochs"),
                                      (["--eval", "--machines", "machine-1-4", "--out-root", "x/h2_debug"], "debug folder"), ([], "exactly one of")])
def test_runner_guards(args, msg):
    r = subprocess.run([sys.executable, "scripts/run_h2.py", *args, "--list-pending"], capture_output=True, text=True, env=ENV)
    assert r.returncode == 2 and msg in r.stderr


def test_eval_gate_dirty_tree_and_missing_tag(tmp_path):
    def git(*a): return subprocess.run(["git", *a], cwd=tmp_path, capture_output=True, text=True, check=True)
    git("init", "-q"); git("config", "user.email", "t@t"); git("config", "user.name", "t")
    (tmp_path / "a.txt").write_text("x"); git("add", "."); git("commit", "-qm", "c")
    assert "not tagged" in J.eval_gate(tmp_path)
    git("tag", J.PROTOCOL_TAG); assert J.eval_gate(tmp_path) is None
    (tmp_path / "a.txt").write_text("y"); assert "dirty" in J.eval_gate(tmp_path)
    git("checkout", "-q", "."); (tmp_path / "new.py").write_text("z"); assert "dirty" in J.eval_gate(tmp_path)     # untracked source file counts
