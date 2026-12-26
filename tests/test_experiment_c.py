# tests/test_experiment_c.py
"""Smoke tests for the Experiment C driver. They assert VALID statuses and the audit invariant, never an
outcome (pre-registration discipline)."""
import json
import os
import re
import threading
import pytest
import experiment_c as ec
from tasks import C_STATUSES, C_CLASSES


def _rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_smoke_valid_statuses(tmp_path):
    out = tmp_path / "rows.jsonl"
    code = ec.main(["--stage", "2", "--quick", "--nproc", "1", "--out", str(out)])
    assert code == 0
    rows = _rows(out)
    train = [r for r in rows if r["spec"]["kind"] == "train"]
    control = [r for r in rows if r["spec"]["kind"] == "control"]
    assert len(train) == 2 and len(control) == 1          # one family, one seed, both presentations
    for r in train:
        assert r["cls"] in C_CLASSES
        assert r["audit_fraction_physics_local"] == 1.0 and r["audit_physical"] is True
        assert len(r["k"]) == 8 and len(r["l"]) == 8
        assert isinstance(r["ramp_agrees"], bool) and "ramp_max_diff" in r
    for r in control:
        assert isinstance(r["offline_pass"], bool) and isinstance(r["offline_fail_saturated"], bool)
        assert r["audit_fraction_physics_local"] == 0.0   # the controls are offline, in their own log
    summary = ec.summarize(rows, stage=2)
    assert summary["verdict"] and all(v["status"] in C_STATUSES for v in summary["verdict"].values())


def test_jsonl_resume_skips_finished_cells(tmp_path, monkeypatch):
    # Review Focus 5: a spot interruption loses nothing, and a re-run finishes only what is missing
    calls = []

    def fake(spec):
        calls.append(spec["seed"])
        return {"value": spec["seed"]}

    monkeypatch.setattr(ec, "run_cell", fake)
    specs = [{"kind": "start", "family": "over", "seed": s, "n_in": 3} for s in (11, 12, 13, 14)]
    out = tmp_path / "rows.jsonl"
    first = ec.run_cells(specs[:2], 1, str(out))
    assert len(first) == 2 and calls == [11, 12]
    allrows = ec.run_cells(specs, 1, str(out))
    assert calls == [11, 12, 13, 14]                       # the first two were not recomputed
    assert sorted(r["value"] for r in allrows) == [11, 12, 13, 14] and len(_rows(out)) == 4


def test_worker_error_is_recorded_and_blocks_the_verdict(tmp_path):
    # Review Focus 4: an unexpected exception in a cell is a row with a traceback, never a physics result
    bad = {"kind": "train", "family": "over", "presentation": "sequential", "seed": 7, "n_in": 3,
           "beta": "not-a-number", "eta_k": 1.0, "eta_l": 1.0, "epochs": 2, "n_ramp": 8, "stage": 2}
    rows = ec.run_cells([bad], 1, str(tmp_path / "rows.jsonl"))
    assert "Traceback" in rows[0]["error"]
    summary = ec.summarize(rows, stage=2)
    assert summary["verdict"]["over|sequential"]["status"] == "NO-VERDICT"
    assert ec.exit_code(rows, summary) == 1
    with pytest.raises(ValueError):
        ec.run_cell({"kind": "boom"})


def test_stage2_requires_a_frozen_configuration(monkeypatch):
    monkeypatch.setattr(ec, "FROZEN", None)
    with pytest.raises(RuntimeError, match="no frozen configuration"):
        ec.stage2()
    with pytest.raises(RuntimeError, match="no frozen configuration"):
        ec.stage3()


def test_stage_spec_counts(monkeypatch):
    s0 = ec.stage0()
    assert sum(s["kind"] == "reference" for s in s0) == 7          # five of the pilot + two small-deformation
    assert sum(s["kind"] == "start" for s in s0) == 3 * 8          # three families x (5 headline + 3 tuning seeds)
    cfgs = [{"beta": 0.02, "eta": 1.0, "epochs": 10, "n_ramp": 8}, {"beta": 0.1, "eta": 3.0, "epochs": 10, "n_ramp": 8}]
    s1 = ec.stage1(cfgs)
    assert len(s1) == 2 * 3 * 3 and all(s["kind"] == "train" and s["seed"] in (100, 101, 102) for s in s1)
    assert all(s["presentation"] == "sequential" for s in s1)
    assert all(s["eta_k"] == s["eta_l"] for s in s1) and all("eta" not in s for s in s1)   # shorthand expanded
    monkeypatch.setattr(ec, "FROZEN", {"beta": 0.1, "eta_k": 1.0, "eta_l": 0.5, "epochs": 10, "n_ramp": 8})
    s2 = ec.stage2()
    assert sum(s["kind"] == "train" for s in s2) == 30 and sum(s["kind"] == "control" for s in s2) == 15
    assert {s["seed"] for s in s2} == {0, 1, 2, 3, 4}
    assert all(s["eta_k"] == 1.0 and s["eta_l"] == 0.5 for s in s2)       # the controls are matched too
    s3 = ec.stage3()
    assert all(s["n_in"] == 2 for s in s3) and sum(s["kind"] == "train" for s in s3) == 15
    assert len({ec.spec_key(s) for s in s0 + s1 + s2 + s3}) == len(s0 + s1 + s2 + s3)      # keys are unique


def test_reference_cell_and_a_real_process_pool(tmp_path):
    # the driver is import-safe under the spawn start method (Windows) and fork (Linux)
    specs = [{"kind": "reference", "name": "REF-single"}, {"kind": "reference", "name": "NEG-hysteretic"}]
    rows = ec.run_cells(specs, 2, str(tmp_path / "rows.jsonl"))
    by = {r["spec"]["name"]: r for r in rows}
    assert by["REF-single"]["ok"] is True and by["NEG-hysteretic"]["ok"] is True
    assert by["NEG-hysteretic"]["sep_oi"] < 0
    assert all("error" not in r or not r["error"] for r in rows)
    summary = ec.summarize(rows, stage=0)
    assert summary["gates"]["references"] is True


def test_resume_survives_a_row_cut_off_mid_write(tmp_path, monkeypatch):
    # Final review, 2026-12-25: the boot script copies rows.jsonl to S3 while the driver is appending to it,
    # so a relaunch after a spot interruption can meet a last line cut off mid-write. That line is skipped
    # and its cell re-run; it must not crash the stage or glue the next row onto the damaged one.
    calls = []

    def fake(spec):
        calls.append(spec["seed"])
        return {"value": spec["seed"]}

    monkeypatch.setattr(ec, "run_cell", fake)
    specs = [{"kind": "start", "family": "over", "seed": s, "n_in": 3} for s in (11, 12, 13)]
    out = tmp_path / "rows.jsonl"
    ec.run_cells(specs[:2], 1, str(out))
    out.write_bytes(out.read_bytes()[:-40])                # the second row is cut off; no trailing newline
    calls.clear()
    rows = ec.run_cells(specs, 1, str(out))
    assert calls == [12, 13]                               # the damaged cell and the new one; not the intact one
    assert sorted(r["value"] for r in rows) == [11, 12, 13]
    calls.clear()
    assert sorted(r["value"] for r in ec.run_cells(specs, 1, str(out))) == [11, 12, 13] and calls == []


def test_ceiling_recheck_cells(tmp_path):
    # the converged control alone, with restart confirmation, as its own cell kind (post-review supplement)
    specs = ec.ceiling_recheck(3, families=("over",), seeds=(7,), maxiter=5)
    assert specs == [{"kind": "ceiling", "stage": 2, "family": "over", "seed": 7, "n_in": 3, "maxiter": 5}]
    assert len(ec.ceiling_recheck(3)) == 15 and len(ec.ceiling_recheck(2)) == 15
    rows = ec.run_cells(specs, 1, str(tmp_path / "rows.jsonl"))
    r = rows[0]
    assert not r.get("error"), r.get("error")
    assert isinstance(r["ceiling_pass"], bool) and isinstance(r["confirmed"], bool) and isinstance(r["saturated"], bool)
    assert r["audit_fraction_physics_local"] == 0.0 and len(r["k"]) == 8
    out = tmp_path / "cli.jsonl"
    assert ec.main(["--stage", "2", "--recheck-ceiling", "--quick", "--out", str(out)]) == 0
    assert _rows(out)[0]["spec"]["kind"] == "ceiling"


def test_rows_record_the_code_version(tmp_path, monkeypatch):
    # Final review, 2026-12-25: a row did not say which code produced it
    monkeypatch.setattr(ec, "run_cell", lambda spec: {"value": spec["seed"]})
    specs = [{"kind": "start", "family": "over", "seed": s, "n_in": 3} for s in (11, 12, 13)]
    out = tmp_path / "rows.jsonl"
    monkeypatch.setattr(ec, "code_version", lambda: "aaaa")
    ec.run_cells(specs[:2], 1, str(out))
    monkeypatch.setattr(ec, "code_version", lambda: "bbbb")
    rows = ec.run_cells(specs, 1, str(out))
    assert [r["code_version"] for r in rows] == ["aaaa", "aaaa", "bbbb"]     # a finished row keeps its own
    assert [r["code_version"] for r in _rows(out)] == ["aaaa", "aaaa", "bbbb"]


def test_code_version_sources(tmp_path):
    assert re.fullmatch(r"[0-9a-f]{40}(\+dirty)?", ec.code_version())        # in a checkout: the commit
    assert ec.code_version(str(tmp_path)) == "unknown"                        # no checkout, no stamp
    (tmp_path / "CODE_VERSION").write_text("0123abc\n", encoding="utf-8")
    assert ec.code_version(str(tmp_path)) == "0123abc"                        # on the instance: the launcher's stamp


def _dies_on_seed_13(spec):
    """A pool worker whose process vanishes mid-cell, as under the operating system's out-of-memory killer."""
    if spec["seed"] == 13:
        os._exit(3)
    return {"value": spec["seed"], "spec": spec, "key": ec.spec_key(spec), "elapsed_s": 0.0}


# (the fork warning is about this test's own watchdog thread, on Linux; the driver has no threads)
@pytest.mark.filterwarnings("ignore:.*multi-threaded, use of fork.*:DeprecationWarning")
def test_a_worker_that_dies_is_recorded_and_does_not_hang_the_stage(tmp_path):
    # Final review, 2026-12-25: multiprocessing.Pool never returns when a worker process is killed mid-cell,
    # so one dead worker held the stage (and a paid instance) until the watchdog. The dead cell is now an
    # errored row and every other cell still runs.
    specs = [{"kind": "start", "family": "over", "seed": s, "n_in": 3} for s in (11, 12, 13, 14, 15)]
    out = tmp_path / "rows.jsonl"; got = {}

    def run():
        try:
            got["rows"] = ec.run_cells(specs, 2, str(out), worker=_dies_on_seed_13)
        except BaseException as e:                         # noqa: BLE001 -- re-raised in the test thread
            got["raised"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start(); t.join(150)
    assert not t.is_alive(), "run_cells did not return after a worker process died"
    if "raised" in got:
        raise got["raised"]
    by = {r["spec"]["seed"]: r for r in got["rows"]}
    assert sorted(by) == [11, 12, 13, 14, 15]
    assert "died" in by[13]["error"] and "exit code 3" in by[13]["error"]
    assert all(by[s]["value"] == s and not by[s].get("error") for s in (11, 12, 14, 15))
    assert ec.exit_code(got["rows"], {"stage": 2}) == 1
    assert len(_rows(out)) == 5                            # the errored row is on disk too; a re-run retries it


def test_main_exits_nonzero_when_a_cell_errors(tmp_path, monkeypatch, capsys):
    def boom(spec):
        raise KeyError("a bug in a cell")

    monkeypatch.setattr(ec, "run_cell", boom)
    assert ec.main(["--stage", "2", "--quick", "--nproc", "1", "--out", str(tmp_path / "rows.jsonl")]) == 1
    assert "ERRORED" in capsys.readouterr().out
