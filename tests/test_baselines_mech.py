# tests/test_baselines_mech.py
import os
import numpy as np
import pytest
from spring_network import SpringNetwork, triangulated_lattice, default_rest_lengths, dof
from mechanical_learning import free_phase_mech, readout
from baselines import mech_adjoint_gradient, gd_baseline_mech


def _setup():
    x0, edges = triangulated_lattice(3, 3)
    net = SpringNetwork(x0, edges, pinned_dofs=[dof(1, 0), dof(1, 1), dof(0, 0)],
                        input_dofs=[dof(0, 1), dof(2, 1), dof(6, 1)], output_dof=dof(8, 1))
    l = default_rest_lengths(net); k = np.linspace(0.8, 1.2, len(edges))
    return net, k, l


def _fd_grad(net, k, l, patterns, d, targets):
    eps = 1e-6
    def loss(kk, ll):
        tot = 0.0
        for p in range(len(patterns)):
            xf, _ = free_phase_mech(net, kk, ll, patterns[p], d)
            tot += (readout(net, xf) - targets[p]) ** 2
        return 0.5 * tot / len(patterns)
    gk = np.zeros_like(k)
    for b in range(len(k)):
        kp = k.copy(); kp[b] += eps; km = k.copy(); km[b] -= eps
        gk[b] = (loss(kp, l) - loss(km, l)) / (2 * eps)
    gl = np.zeros_like(l)
    for b in range(len(l)):
        lp = l.copy(); lp[b] += eps; lm = l.copy(); lm[b] -= eps
        gl[b] = (loss(k, lp) - loss(k, lm)) / (2 * eps)
    return gk, gl


def test_adjoint_matches_fd():
    net, k, l = _setup()
    patterns = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])
    targets = np.array([0.1, -0.1]); d = 0.1  # reduced from 0.3: alternating-sign patterns with
    # input nodes {0,2,6} become mechanically unstable (indefinite Hff) at d=0.3; d=0.1 is stable.
    gk, gl = mech_adjoint_gradient(net, k, l, patterns, d, targets)
    fgk, fgl = _fd_grad(net, k, l, patterns, d, targets)
    assert gk == pytest.approx(fgk, abs=1e-4)
    assert gl == pytest.approx(fgl, abs=1e-4)


def test_gd_baseline_reduces_loss():
    net, k0, l0 = _setup()
    patterns = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    labels = np.array([1.0, -1.0])
    task = {"net": net, "patterns": patterns, "labels": labels, "d": 0.3,
            "target_pos": 0.1, "target_neg": -0.1}
    res = gd_baseline_mech(task, k0, l0, epochs=120, lr=1.0)
    assert res["sep"] > 0.05      # the offline optimizer genuinely separates the two classes


def test_mech_ceiling_beats_short_gd_on_allostery_and_is_offline():
    from tasks import allostery_mech_task
    from baselines import mech_ceiling
    from audit import AuditLog, OFFLINE_GRADIENT
    task = allostery_mech_task(3, 3, d_max=0.1, ratio=1.2, n_samples=4)   # ~3x the untrained ratio
    net = task["net"]
    k0 = np.ones(len(net.edges)); l0 = default_rest_lengths(net)
    audit = AuditLog()
    ceil = mech_ceiling(task, k0, l0, maxiter=200, audit=audit)
    gd = gd_baseline_mech(task, k0, l0, epochs=20, lr=0.5)
    assert ceil["final_error"] < 0.5 * gd["final_error"]           # a converged ceiling, not a budget artifact
    assert ceil["final_error"] < 0.1
    assert audit.summary()["counts"] == {OFFLINE_GRADIENT: audit.summary()["total"]}


# --- Experiment C: offline controls on the snap device ------------------------------------------------
def test_adjoint_matches_fd_on_the_snap_device():
    # Stage 0 gate 3: the implicit adjoint is exact on the pre-compressed device (canonical states)
    from baselines import mech_readout_adjoint
    from device_protocol import canonical_states
    from snap_device import snap_device, REFERENCES
    from tasks import parity_snap_task
    spec, d, _ = REFERENCES["REF-single"]
    net, k, l = snap_device(spec)
    task = parity_snap_task(d=d)
    S, y = task["patterns"], task["labels"]
    t = np.where(y > 0, task["target_pos"], task["target_neg"])

    def loss(kk, ll):
        xs = canonical_states(net, kk, ll, S, d)
        r = np.array([readout(net, x) for x in xs])
        return 0.5 * float(np.mean((r - t) ** 2)), xs, r

    L0, xs, r = loss(k, l)
    gk, gl = mech_readout_adjoint(net, k, l, S, d, (r - t) / len(S), xs=xs)
    h = 1e-5
    for b in range(len(k)):
        kp = k.copy(); kp[b] += h; km = k.copy(); km[b] -= h
        assert gk[b] == pytest.approx((loss(kp, l)[0] - loss(km, l)[0]) / (2 * h), rel=2e-3, abs=2e-8)
        lp = l.copy(); lp[b] += h; lm = l.copy(); lm[b] -= h
        assert gl[b] == pytest.approx((loss(k, lp)[0] - loss(k, lm)[0]) / (2 * h), rel=2e-3, abs=2e-8)


def test_gd_baseline_device_reduces_error_and_is_offline():
    from baselines import gd_baseline_device
    from audit import AuditLog
    from snap_device import family_start
    from tasks import parity_snap_task
    task = parity_snap_task()
    _, k0, l0 = family_start("over", 7)
    audit = AuditLog()
    out = gd_baseline_device(task, k0, l0, 40, 1.0, audit=audit)
    assert out["error_history"][-1] < out["error_history"][0]
    assert out["final_error"] == out["error_history"][-1]
    assert audit.summary()["fraction_physics_local"] == 0.0
    assert np.all(np.isfinite(out["k"])) and np.all(np.isfinite(out["l"])) and out["instability_events"] == 0


def test_mech_ceiling_hook_default_is_todays_code_path():
    from baselines import mech_ceiling
    from tasks import allostery_mech_task
    task = allostery_mech_task(rows=3, cols=3, d_max=0.05, ratio=0.5, n_samples=4, seed=0)
    net = task["net"]
    rng = np.random.default_rng(0)
    k0 = rng.uniform(0.5, 2.0, len(net.edges)); l0 = default_rest_lengths(net)
    a = mech_ceiling(task, k0, l0, maxiter=25)
    b = mech_ceiling(task, k0, l0, maxiter=25, free_states=None)
    assert np.array_equal(a["k"], b["k"]) and np.array_equal(a["l"], b["l"]) and a["final_error"] == b["final_error"]
    assert len(a["loss_trace"]) > 0 and all(x >= y for x, y in zip(a["loss_trace"], a["loss_trace"][1:]))


def test_mech_ceiling_with_hook_runs_on_the_snap_device():
    from baselines import mech_ceiling
    from device_protocol import canonical_states
    from snap_device import family_start
    from tasks import parity_snap_task
    task = parity_snap_task()
    _, k0, l0 = family_start("over", 7)
    calls = {"n": 0}

    def hook(net, k, l, patterns, d):
        calls["n"] += 1
        return canonical_states(net, k, l, patterns, d, steps=8)

    out = mech_ceiling(task, k0, l0, maxiter=15, free_states=hook)
    assert calls["n"] > 0 and np.isfinite(out["final_error"])
    assert len(out["loss_trace"]) > 0 and out["loss_trace"][-1] <= out["loss_trace"][0]


def test_ceiling_saturated():
    from baselines import ceiling_saturated
    flat = [1.0, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    falling = [1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05]
    # the optimizer's own CONVERGENCE message is never evidence of saturation (final review, 2026-12-25)
    assert not ceiling_saturated({"converged": True, "loss_trace": falling})
    assert not ceiling_saturated({"converged": True, "loss_trace": [1.0, 0.5]})
    # where a restart from the best point was tried, its outcome decides
    assert ceiling_saturated({"converged": True, "confirmed": True, "loss_trace": falling})
    assert not ceiling_saturated({"converged": True, "confirmed": False, "loss_trace": flat})
    # where none was tried, only a flat trace counts
    assert ceiling_saturated({"converged": False, "loss_trace": flat})
    assert not ceiling_saturated({"converged": False, "loss_trace": falling})
    assert not ceiling_saturated({"converged": False, "loss_trace": []})


def test_mech_ceiling_confirms_convergence_by_restart():
    # Final review, 2026-12-25. L-BFGS-B reports CONVERGENCE on a tiny relative decrease of the objective,
    # which also happens at a non-stationary point. From this start the control stopped after 15 iterations
    # at task error 0.96 with the driver at its lower bound, on the cloud run and locally; restarted once
    # from that very point it runs on to error 1e-5 and a device that passes. confirm_tol restarts from the
    # best point until a restart no longer improves it. (An offline control on an untrained start, pinned
    # as a regression; it is not a learning run.)
    from baselines import mech_ceiling, ceiling_saturated
    from device_protocol import canonical_states
    from snap_device import family_start
    from tasks import parity_snap_task
    task = parity_snap_task()
    _, k0, l0 = family_start("bistable", 3)
    hook = lambda net, k, l, patterns, d: canonical_states(net, k, l, patterns, d, steps=8)
    plain = mech_ceiling(task, k0, l0, maxiter=400, free_states=hook, scale_free=True)
    assert plain["converged"] and plain["final_error"] > 0.5 and "confirmed" not in plain     # the artifact, pinned
    sure = mech_ceiling(task, k0, l0, maxiter=400, free_states=hook, scale_free=True, confirm_tol=0.01)
    assert sure["confirmed"] and sure["confirmations"] >= 1
    assert sure["final_error"] < 0.01 and sure["nit"] > plain["nit"]
    assert ceiling_saturated(sure)


def test_mech_ceiling_scale_free_does_not_stop_early_on_a_small_loss():
    # 2026-12-25: with targets of +/-0.0168 the raw loss is ~1e-4, far below L-BFGS-B's absolute stopping
    # tolerances, so the raw objective "converges" after 3 iterations from the bistable start without
    # moving. A negative control read off that would be a budget artifact (commons
    # foreclosure-can-be-a-budget-artifact). The scale-free objective keeps descending.
    from baselines import mech_ceiling
    from device_protocol import canonical_states
    from snap_device import family_start
    from tasks import parity_snap_task
    task = parity_snap_task()
    _, k0, l0 = family_start("bistable", 7)
    hook = lambda net, k, l, patterns, d: canonical_states(net, k, l, patterns, d, steps=8)
    raw = mech_ceiling(task, k0, l0, maxiter=40, free_states=hook)
    sf = mech_ceiling(task, k0, l0, maxiter=40, free_states=hook, scale_free=True)
    assert raw["converged"] and raw["nit"] <= 5                    # the artifact, pinned
    assert sf["nit"] > raw["nit"] and sf["final_error"] < raw["final_error"]
    assert len(sf["loss_trace"]) > len(raw["loss_trace"])


# --- mech_ceiling's default path against the code as it was before Experiment C -----------------------
def _default_path_cases():
    """(name, task, k0, l0, maxiter): two well-conditioned cases and two near-buckling ones that make the
    optimizer restart. On the machine this was written on, between them they left mech_ceiling's loop by
    every exit (converged at once, budget spent, converged after a restart, restarts spent)."""
    from tasks import allostery_mech_task, parity3_mech_task
    t = allostery_mech_task(3, 3, d_max=0.1, ratio=1.2, n_samples=4)
    yield "converges at once", t, np.ones(len(t["net"].edges)), default_rest_lengths(t["net"]), 200
    yield "iteration budget runs out", t, np.ones(len(t["net"].edges)), default_rest_lengths(t["net"]), 5
    for name, d, seed in (("restarts, d 0.3", 0.3, 0), ("restarts, d 0.4", 0.4, 2)):
        t = parity3_mech_task(4, 4, d=d, seed=seed); net = t["net"]; rng = np.random.default_rng(seed)
        yield (name, t, rng.uniform(0.5, 2.0, len(net.edges)),
               default_rest_lengths(net) * rng.uniform(0.9, 1.1, len(net.edges)), 40)


def test_mech_ceiling_default_path_is_the_code_before_experiment_c():
    # Experiment C gave mech_ceiling three options (free_states, scale_free, confirm_tol) and rewrote its
    # loop; B0's ceiling numbers rest on the default path being untouched. This runs the function as it was
    # before (a frozen copy of the old file, tests/data/baselines_at_eb642de.py) beside the current one and
    # asks for the same answer to the last bit. Old and new run on the same machine, so the comparison holds
    # on any platform; stored expected numbers would not (near buckling the iteration count itself differs
    # between Windows and Linux builds of the same numpy).
    import importlib.util
    import baselines
    spec = importlib.util.spec_from_file_location(
        "baselines_at_eb642de", os.path.join(os.path.dirname(__file__), "data", "baselines_at_eb642de.py"))
    before = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(before)
    outcomes = set()
    for name, task, k0, l0, maxiter in _default_path_cases():
        old = before.mech_ceiling(task, k0, l0, maxiter=maxiter)
        new = baselines.mech_ceiling(task, k0, l0, maxiter=maxiter)
        for key in ("nit", "restarts", "converged", "final_error", "eval_fail_rate"):
            assert new[key] == old[key], (name, key)
        assert np.array_equal(new["k"], old["k"]) and np.array_equal(new["l"], old["l"]), name
        assert np.array_equal(new["readouts"], old["readouts"]), name
        assert "confirmed" not in new                                 # only a confirm_tol run carries it
        outcomes.add((bool(old["converged"]), old["restarts"] > 0))
    assert {(True, False), (False, True)} <= outcomes                 # at least: converged at once, and not
