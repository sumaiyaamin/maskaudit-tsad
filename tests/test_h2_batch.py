import json, os, subprocess, sys, zipfile
import pytest
from maskaudit.h2 import batch as B, jobs as J
from h2_fakes import write_fake_batch, write_fake_job, fake_info

M = "machine-1-4"
ENV = {**os.environ, "PYTHONPATH": "src"}


@pytest.fixture
def batch(tmp_path):
    write_fake_batch(tmp_path); return tmp_path


def fails_of(root):
    return B.check_batch(root, M)[0]


def cli(root, *flags):
    return subprocess.run([sys.executable, "scripts/check_h2_results.py", "--out-root", str(root), "--machine", M, *flags], capture_output=True, text=True, env=ENV)


def test_valid_batch_passes(batch):
    f, runs = B.check_batch(batch, M); assert f == [] and len(runs) == 36


def test_missing_run_rejected(batch):
    csv, js = J.paths(batch, J.Job(M, "scca_ad", "mixture", "allobs", 2)); csv.unlink(); js.unlink()
    f = fails_of(batch); assert any("missing files" in x for x in f) and any("no allobs partner" in x or "valid runs 35" in x for x in f)


def test_csv_without_json_rejected(batch):
    J.paths(batch, J.Job(M, "lstm_ae", "clean", "actual", 0))[1].unlink()
    assert any("csv or json missing" in x for x in fails_of(batch))


def test_duplicate_run_rejected(batch):
    a, b = J.Job(M, "lstm_ae", "clean", "actual", 0), J.Job(M, "lstm_ae", "clean", "actual", 1)
    # run (s1) claims to be run (s0): same identity twice (content duplicated under another file name is a mismatch AND a stray)
    import shutil; shutil.copy(J.paths(batch, a)[1], J.paths(batch, b)[1])
    f = fails_of(batch); assert any("different job" in x for x in f)
    shutil.copy(J.paths(batch, a)[0], J.paths(batch, J.Job(M, "lstm_ae", "clean", "actual", 7))[0])
    assert any("unexpected files" in x for x in fails_of(batch))


def test_stray_temp_file_rejected(batch):
    (batch / "lstm_ae" / f"{M}__clean__actual__s0.csv.tmp99").write_text("x")
    assert any("unexpected files" in x for x in fails_of(batch))


def test_invalid_pairing_rejected(batch):
    j = J.Job(M, "lstm_ae", "mnar30", "allobs", 1); write_fake_job(batch, j, info_kw=dict(init_hash="zz"))
    assert any("differ in initial weights" in x for x in fails_of(batch))
    write_fake_job(batch, j, info_kw=dict(mask_hashes=["q", "r"]))     # re-write: json replaced
    assert any("differ in training masks" in x for x in fails_of(batch))


def test_scheme_sharing_masks_rejected(batch):
    for fl in J.FLAGS:
        write_fake_job(batch, J.Job(M, "lstm_ae", "mcar30", fl, 0), info_kw=dict(mask_hashes=["same", "same2"]))
        write_fake_job(batch, J.Job(M, "lstm_ae", "block30", fl, 0), info_kw=dict(mask_hashes=["same", "same2"]))
    assert any("different schemes share training masks" in x for x in fails_of(batch))


def test_mixed_commit_tag_config_and_dirty_rejected(batch):
    j = J.Job(M, "scca_ad", "mixture", "actual", 0)
    write_fake_job(batch, j, info_kw=dict(git_commit="b" * 40)); assert any("mixed git_commit" in x for x in fails_of(batch))
    write_fake_job(batch, j, info_kw=dict(protocol_tag=None)); assert any("protocol_tag" in x for x in fails_of(batch))
    write_fake_job(batch, j); write_fake_job(batch, j, info_kw=dict(git_dirty=True)); assert any("dirty" in x for x in fails_of(batch))
    write_fake_job(batch, j); write_fake_job(batch, j, info_kw=dict(config=dict(J.FROZEN_CFG, epochs=2), loss=[1.0, 1.0]))
    f = fails_of(batch); assert any("config" in x for x in f)
    write_fake_job(batch, j); write_fake_job(batch, j, info_kw=dict(run_mode="debug")); assert any("run_mode" in x for x in fails_of(batch))


def test_bad_csv_content_rejected(batch):
    write_fake_job(batch, J.Job(M, "lstm_ae", "clean", "actual", 0), rows_kw=dict(pr_auc=float("nan")))
    assert any("pr_auc" in x for x in fails_of(batch))
    write_fake_job(batch, J.Job(M, "lstm_ae", "clean", "actual", 0), rows_kw=dict(machine="machine-1-5"))
    assert any("column machine" in x for x in fails_of(batch))
    write_fake_job(batch, J.Job(M, "lstm_ae", "clean", "actual", 0), rows_kw=dict(synthetic_missing=0.5))
    assert any("test masks differ" in x for x in fails_of(batch))


def test_tampered_csv_after_json_rejected(batch):
    csv, _ = J.paths(batch, J.Job(M, "lstm_ae", "clean", "actual", 0)); csv.write_text(csv.read_text().replace("0.3", "0.4", 5))
    assert any("sha256" in x for x in fails_of(batch))


def test_non_eval_machine_rejected(tmp_path):
    assert any("not one of the fixed" in x for x in B.check_batch(tmp_path, "machine-1-1")[0])


def test_finalize_verify_and_tamper_detection(batch):
    r = cli(batch, "--finalize"); assert r.returncode == 0 and "BATCH ACCEPTED" in r.stdout, r.stdout + r.stderr
    assert (batch / "manifests" / f"{M}.ACCEPTED").exists() and cli(batch, "--verify").returncode == 0
    with zipfile.ZipFile(batch / "zips" / f"{M}.zip") as z:
        assert len(z.namelist()) == 74 and z.testzip() is None
    # tamper with the manifest -> verify fails
    man = batch / "manifests" / f"{M}.sha256"; txt = man.read_text(); man.write_text(txt.replace("0", "1", 1))
    r = cli(batch, "--verify"); assert r.returncode == 1 and "REJECTED" in r.stdout


def test_zip_corruption_and_extra_member_detected(batch):
    assert cli(batch, "--finalize").returncode == 0
    zp = batch / "zips" / f"{M}.zip"
    with zipfile.ZipFile(zp, "a") as z: z.writestr("lstm_ae/extra.csv", "x")
    r = cli(batch, "--verify"); assert r.returncode == 1 and "zip" in r.stdout


def test_finalize_refuses_invalid_batch_and_writes_nothing(batch):
    J.paths(batch, J.Job(M, "lstm_ae", "clean", "actual", 0))[1].unlink()
    r = cli(batch, "--finalize"); assert r.returncode == 1 and "REJECTED" in r.stdout
    assert not (batch / "manifests").exists() and not (batch / "zips").exists()


def test_verify_requires_accepted_marker(batch):
    r = cli(batch, "--verify"); assert r.returncode == 1 and "missing" in r.stdout or "ACCEPTED" in r.stdout


def test_summary_runs(batch):
    r = cli(batch); assert r.returncode == 0 and "BATCH VALID" in r.stdout and "total job time" in r.stdout
