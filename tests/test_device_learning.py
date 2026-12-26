# tests/test_device_learning.py
import numpy as np
import pytest
import device_learning as dl_mod
from device_learning import train_mech_device, init_alignment, same_branch_nudge
from audit import AuditLog
from snap_device import snap_device, family_start, REFERENCES
from tasks import parity_snap_task, parity3_mech_task
from spring_network import default_rest_lengths
from mechanical_learning import train_mech

SCRATCH_SEED = 7     # training in unit tests never uses the headline seeds (0-4) or the tuning seeds (100-102)


def test_audit_is_physics_local():
    task = parity_snap_task()
    _, k0, l0 = family_start("blank", SCRATCH_SEED)
    audit = AuditLog()
    out = train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, 3, audit=audit)
    s = audit.summary()
    assert s["fraction_physics_local"] == 1.0 and s["is_physical"]
    assert out["k"].shape == k0.shape and np.all(np.isfinite(out["k"])) and np.all(np.isfinite(out["l"]))
    assert len(out["sep_history"]) == 3 and len(out["error_history"]) == 3 and len(out["min_eig_history"]) == 3
    assert out["readouts"].shape == (8,) and len(out["final_states"]) == 8


def test_per_input_presentation_matches_train_mech_on_B_lattice():
    # Stage 0 gate 5 (harness integrity): on B's monostable 4x4 lattice the new trainer in per-input mode
    # is the same rule as the trusted train_mech -- same updates, same trajectory
    task = parity3_mech_task(4, 4, d=0.1, seed=0)
    net = task["net"]
    rng = np.random.default_rng(0)
    k0 = rng.uniform(0.5, 2.0, len(net.edges))
    l0 = default_rest_lengths(net) * rng.uniform(0.9, 1.1, len(net.edges))
    ref = train_mech(task, k0, l0, 0.01, 1.0, 1.0, 50)
    new = train_mech_device(task, k0, l0, 0.01, 1.0, 1.0, 50, presentation="per_input")
    assert np.max(np.abs(new["k"] - ref["k"]) / np.abs(ref["k"])) < 1e-5
    assert np.max(np.abs(new["l"] - ref["l"]) / np.abs(ref["l"])) < 1e-5
    assert new["sep_history"][-1] == pytest.approx(ref["sep_history"][-1], abs=1e-6)
    assert new["instability_events"] == 0


def test_alignment_at_init_on_the_single_valued_families():
    # Stage 0 gate 4 on seed 0: the local update is aligned with the adjoint gradient where theory applies
    task = parity_snap_task()
    for fam in ("blank", "over"):
        _, k0, l0 = family_start(fam, 0)      # an untrained start: measuring it is Stage 0, not training
        a = init_alignment(task, k0, l0)
        assert a["sign_match_significant"] >= 0.95 and a["rho"] >= 0.9, (fam, a)


def test_error_decreases_from_the_over_compressed_start():
    task = parity_snap_task()
    _, k0, l0 = family_start("over", SCRATCH_SEED)
    out = train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, 40)
    assert out["error_history"][-1] < out["error_history"][0]
    assert out["final_error"] == out["error_history"][-1] and out["best_error"] <= out["final_error"]
    assert 0.0 <= out["jump_rate"] <= 1.0


def test_order_seed_is_reproducible():
    task = parity_snap_task()
    _, k0, l0 = family_start("bistable", SCRATCH_SEED)
    a = train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, 4, order_seed=3)
    b = train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, 4, order_seed=3)
    c = train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, 4, order_seed=4)
    assert np.array_equal(a["k"], b["k"]) and np.array_equal(a["l"], b["l"])
    assert c["k"].shape == a["k"].shape and np.all(np.isfinite(c["k"]))
    assert a["cross_branch_events"] >= 0 and a["relax_calls"] > 0


def test_instability_is_counted_not_raised(monkeypatch):
    # Review Focus 3: a relaxation that raises mid-training is an event, not a crash
    task = parity_snap_task()
    _, k0, l0 = family_start("over", SCRATCH_SEED)
    real = dl_mod.relax
    calls = {"n": 0}

    def flaky(net, k, l, clamp, x_init):
        calls["n"] += 1
        if calls["n"] % 9 == 0:
            raise RuntimeError("no minimum")
        return real(net, k, l, clamp, x_init)

    monkeypatch.setattr(dl_mod, "relax", flaky)
    out = train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, 5)
    assert out["instability_events"] > 0
    assert np.all(np.isfinite(out["k"])) and np.all(np.isfinite(out["l"]))


def test_param_history_is_recorded():
    task = parity_snap_task()
    _, k0, l0 = family_start("over", SCRATCH_SEED)
    out = train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, 12, record_every=5)
    assert [e for e, _, _ in out["param_history"]] == [0, 5, 10, 12]      # before epochs 0, 5, 10; and the end
    assert np.array_equal(out["param_history"][0][1], k0)
    assert np.array_equal(out["param_history"][-1][1], out["k"])


def test_unknown_presentation_is_rejected():
    task = parity_snap_task()
    _, k0, l0 = family_start("over", SCRATCH_SEED)
    with pytest.raises(ValueError):
        train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, 1, presentation="parallel")


def test_same_branch_nudge_on_the_single_valued_reference():
    spec, d, _ = REFERENCES["REF-single"]
    net, k, l = snap_device(spec)
    out = same_branch_nudge(parity_snap_task(d=d), k, l, betas=(0.01, 0.1, 1.0))
    assert out == [1.0] * 8                 # one equilibrium per input: any nudge releases back to it


def test_a_discarded_trial_is_not_audited(monkeypatch):
    # Final review, 2026-12-25: the update was recorded in the audit log before the nudge was released; if
    # the release relaxation then raised, the trial was thrown away but stayed in the log. An update is
    # counted only when it is kept.
    task = parity_snap_task(); net = task["net"]
    _, k0, l0 = family_start("over", SCRATCH_SEED)
    real = dl_mod.relax
    seen = {"after_nudge": False, "releases": 0}

    def release_fails_every_third_time(net_, k, l, clamp, x_init):
        is_release = seen["after_nudge"]              # the relaxation after a nudged one is the release
        seen["after_nudge"] = net_.output_dof in clamp
        if is_release:
            seen["releases"] += 1
            if seen["releases"] % 3 == 0:
                raise RuntimeError("no minimum")
        return real(net_, k, l, clamp, x_init)

    monkeypatch.setattr(dl_mod, "relax", release_fails_every_third_time)
    audit = AuditLog(); epochs = 3
    out = train_mech_device(task, k0, l0, 0.1, 1.0, 1.0, epochs, audit=audit)
    assert seen["releases"] == epochs * 8 and out["instability_events"] == epochs * 8 // 3
    kept = epochs * 8 - out["instability_events"]
    assert audit.summary()["total"] == kept * 2 * len(net.edges)     # k and l of every bond, per kept trial
    assert audit.summary()["fraction_physics_local"] == 1.0
