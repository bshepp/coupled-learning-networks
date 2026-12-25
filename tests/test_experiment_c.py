# tests/test_experiment_c.py
"""Smoke tests for the Experiment C driver. They assert VALID statuses and the audit invariant, never an
outcome (pre-registration discipline)."""
import json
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
    assert sum(s["kind"] == "reference" for s in s0) == 5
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
