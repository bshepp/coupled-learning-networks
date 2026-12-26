# device_learning.py
"""Experiment C's trainer: Experiment B's local two-phase rule (mechanical_learning.local_update_mech,
unchanged) applied to a device that has ONE state, as a real device does.

`train_mech` keeps a private warm-start state per input -- eight copies of the device -- which is the
mechanism behind B3's hysteretic separation. Here the headline presentation is SEQUENTIAL: one device, the
inputs presented one after another in a seeded random order, each free state reached by a quasi-static move
from wherever the previous input (and its nudge) left the device. The per-input presentation is kept as a
comparison arm. The rule is coupled learning (the output is clamped a fraction beta of the way to the
target); its alignment with the loss gradient is measured (`init_alignment`), not assumed.

No function in this module computes or applies an offline gradient to a weight. `init_alignment` calls the
adjoint only to compare against it. Design: docs/superpowers/specs/2026-12-25-experiment-c-arm1-design.md,
section 8."""
import numpy as np
import device_protocol
from device_protocol import relax, move, rest_states, canonical_states, is_folded
from mechanical_solver import basin_jump
from mechanical_learning import local_update_mech, readout, _input_clamp, task_targets
from tasks import two_sided_separation, task_error

SAME_STATE_TOL = 1e-3      # two states of the device are "the same" below this coordinate difference


def _nudged(net, k, l, pattern, d, target, beta, x_free):
    """Nudged phase: the output clamped at r_free + beta * (target - r_free), relaxed from the free state."""
    r = readout(net, x_free)
    clamp = _input_clamp(net, pattern, d)
    node, dim = divmod(net.output_dof, 2)
    clamp[net.output_dof] = net.x0[node, dim] + r + beta * (target - r)
    x_n, _ = relax(net, k, l, clamp, x_free)
    return x_n, r


def train_mech_device(task, k0, l0, beta, eta_k, eta_l, epochs, presentation="sequential", n_ramp=8,
                      order_seed=0, k_min=1e-2, k_max=1e2, l_min=0.1, l_max=5.0, audit=None, record_every=50):
    """Train with the local two-phase rule. presentation = "sequential" (one device state; each epoch a
    seeded permutation of the inputs; move -> free state -> nudge -> local update contribution -> release
    the nudge and let the device relax from where the nudge left it) or "per_input" (one private state per
    input, warm-started each epoch, no release: train_mech's semantics). The mean update is applied once
    per epoch, clipped to the bounds; the device then relaxes under the new parameters.

    A relaxation that raises is an instability event: counted, that input's update skipped, the state left
    where it was. Returns the trained k, l and the trajectory: sep_history / error_history (the run's own
    readouts), min_eig_history (smallest tangent-stiffness eigenvalue of the epoch's free states),
    jump_rate (nudges that moved the device far), cross_branch_events (releases that did not return to the
    free state: the nudge crossed a fold), instability_events, folded_events, floor_exits, relax_calls,
    param_history [(epoch, k, l)] every record_every epochs plus the end, readouts and final_states."""
    if presentation not in ("sequential", "per_input"):
        raise ValueError(f"unknown presentation {presentation!r}")
    sequential = presentation == "sequential"
    net, patterns, d = task["net"], task["patterns"], task["d"]
    labels = task.get("labels")
    targets = task_targets(task)
    P = len(patterns)
    k = np.array(k0, float); l = np.array(l0, float)
    rng = np.random.default_rng(order_seed)
    zero = np.zeros(len(net.input_dofs))
    counters0 = dict(device_protocol.COUNTERS)

    rests = rest_states(net, k, l)
    if not rests:
        raise RuntimeError("no unfolded rest state at neutral inputs")
    x_rest = rests[0]
    x = x_rest; current = zero                 # sequential: THE device state and the inputs it is at
    xs = [None] * P                            # per_input: one private state per input

    sep_history = []; error_history = []; min_eig_history = []; param_history = []
    jumps = 0; trials = 0; instability_events = 0; folded_events = 0; cross_branch_events = 0
    readouts = np.full(P, np.nan); free_states = [None] * P
    for ep in range(epochs):
        if ep % record_every == 0:
            param_history.append((ep, k.copy(), l.copy()))
        order = rng.permutation(P) if sequential else np.arange(P)
        dk = np.zeros_like(k); dl = np.zeros_like(l)
        readouts = np.full(P, np.nan); free_states = [None] * P
        epoch_min_eig = float("inf")
        for p in order:
            clamp = _input_clamp(net, patterns[p], d)
            trials += 1
            try:
                if sequential:
                    x_start = move(net, k, l, x, current, patterns[p], d, n_ramp)
                elif xs[p] is None:
                    x_start = move(net, k, l, x_rest, zero, patterns[p], d, n_ramp)
                else:
                    x_start = xs[p]
                xf, info_f = relax(net, k, l, clamp, x_start)          # the free state, with its margin
                x_n, r = _nudged(net, k, l, patterns[p], d, targets[p], beta, xf)
                if sequential:
                    x_rel, _ = relax(net, k, l, clamp, x_n)            # release: relax from the nudged state
                # last in the trial, so that the audit log counts an update only if the trial is kept
                ddk, ddl = local_update_mech(net, k, l, xf, x_n, beta, eta_k, eta_l, audit=audit)
            except RuntimeError:
                instability_events += 1
                continue
            dk += ddk; dl += ddl
            readouts[p] = r; free_states[p] = xf
            epoch_min_eig = min(epoch_min_eig, info_f["min_eig"])
            jumped, _ = basin_jump(xf, x_n, expected=abs(beta * (targets[p] - r)) + 1e-12)
            jumps += int(jumped)
            folded_events += int(is_folded(net, xf))
            if sequential:
                cross_branch_events += int(np.max(np.abs(x_rel - xf)) > SAME_STATE_TOL)
                x = x_rel; current = patterns[p]
            else:
                xs[p] = xf
        k = np.clip(k + dk / P, k_min, k_max)
        l = np.clip(l + dl / P, l_min, l_max)
        if sequential:
            try:                                                       # the device under its new parameters
                x, _ = relax(net, k, l, _input_clamp(net, current, d), x)
            except RuntimeError:
                instability_events += 1
        ok = np.isfinite(readouts)
        if labels is not None:
            sep_history.append(two_sided_separation(readouts, labels) if ok.all() else float("nan"))
        error_history.append(task_error(readouts, targets) if ok.all() else float("nan"))
        min_eig_history.append(epoch_min_eig)
    param_history.append((epochs, k.copy(), l.copy()))
    finite = [e for e in error_history if np.isfinite(e)]
    return {"k": k, "l": l, "readouts": readouts, "final_states": free_states,
            "sep_history": sep_history, "error_history": error_history,
            "final_error": error_history[-1] if error_history else float("nan"),
            "best_error": min(finite) if finite else float("nan"),
            "min_eig_history": min_eig_history, "jump_rate": jumps / max(trials, 1),
            "cross_branch_events": cross_branch_events, "instability_events": instability_events,
            "folded_events": folded_events,
            "floor_exits": device_protocol.COUNTERS["floor_exits"] - counters0["floor_exits"],
            "relax_calls": device_protocol.COUNTERS["calls"] - counters0["calls"],
            "param_history": param_history}


def init_alignment(task, k, l, beta=0.002):
    """Alignment certification (measured at init, never at convergence): the mean local update at eta = 1
    against -grad L from the implicit adjoint, L = 0.5 * mean_p (r_p - t_p)^2, at the canonical states.
    Returns baselines.gradient_alignment's dict. Nothing is updated."""
    from baselines import mech_readout_adjoint, gradient_alignment
    net, patterns, d = task["net"], task["patterns"], task["d"]
    targets = task_targets(task)
    P = len(patterns)
    xs = canonical_states(net, k, l, patterns, d)
    dk = np.zeros(len(net.edges)); dl = np.zeros(len(net.edges)); r = np.zeros(P)
    for p in range(P):
        x_n, r[p] = _nudged(net, k, l, patterns[p], d, targets[p], beta, xs[p])
        ddk, ddl = local_update_mech(net, k, l, xs[p], x_n, beta, 1.0, 1.0)
        dk += ddk / P; dl += ddl / P
    gk, gl = mech_readout_adjoint(net, k, l, patterns, d, (r - targets) / P, xs=xs)
    return gradient_alignment(np.concatenate([dk, dl]), -np.concatenate([gk, gl]))


def same_branch_nudge(task, k, l, betas=(0.01, 0.03, 0.1, 0.3, 1.0)):
    """Per input, the largest nudge amplitude in `betas` (ascending) such that, for it and every smaller
    one, releasing the nudge returns the device to its free state: both phases stay on one branch, which is
    the condition every published gradient guarantee for two-phase learning assumes. 0.0 if even the
    smallest nudge crosses a fold. Read noise wants a large nudge and a snap element a small one; this is
    the device's budget."""
    net, patterns, d = task["net"], task["patterns"], task["d"]
    targets = task_targets(task)
    xs = canonical_states(net, k, l, patterns, d)
    out = []
    for p in range(len(patterns)):
        clamp = _input_clamp(net, patterns[p], d)
        best = 0.0
        for b in betas:
            try:
                x_n, _ = _nudged(net, k, l, patterns[p], d, targets[p], b, xs[p])
                x_rel, _ = relax(net, k, l, clamp, x_n)
            except RuntimeError:
                break
            if np.max(np.abs(x_rel - xs[p])) > SAME_STATE_TOL:
                break
            best = float(b)
        out.append(best)
    return out
