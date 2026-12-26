# device_protocol.py
"""How a (possibly bistable) spring device is OPERATED in Experiment C, and the order-independence validator.

A state is never obtained by applying an input to the as-built shape in one jump: that cold start can land
in a folded state the model cannot vouch for (2026-12-25 pilot; the same class of artifact as Experiment B's
cold-start Newton failures). Every state comes from a rest state at neutral inputs and quasi-static moves.

The PASS bar of Experiment C is ORDER-INDEPENDENCE: each input must read on the correct side whichever input
came before it. `reachable_states` computes the closure of the states the device can be found in under
quasi-static use (this is the transition-graph test of the hysteron literature), and `validate_device`
reports the two-sided separation over ALL of them (`sep_oi`). Wells that random multi-start finds but that
no input sequence reaches are reported (`multistart_minima`), not required.
Design: docs/superpowers/specs/2026-12-25-experiment-c-arm1-design.md, section 7."""
import numpy as np
from spring_network import energy, tangent_stiffness
from mechanical_solver import settle
from mechanical_learning import _input_clamp, readout
from tasks import two_sided_separation

FLOOR_TOL = 1e-6      # settle()'s opt-in floor exit: a stall at the floating-point floor is not an instability


COUNTERS = {"calls": 0, "floor_exits": 0}     # per-process tallies; callers difference them around a run


def relax(net, k, l, clamp, x_init):
    """The one relaxation used everywhere in Experiment C: a minimum, through snaps, floor-safe."""
    x, info = settle(net, k, l, clamp, x_init=x_init, floor_tol=FLOOR_TOL)
    COUNTERS["calls"] += 1
    COUNTERS["floor_exits"] += int(info.get("floor_exit", False))
    return x, info


def is_folded(net, x):
    """True if any bond's direction has reversed relative to the as-built shape: the device has passed
    through itself. The model has no contact, so such a state is outside its validity."""
    E = np.asarray(net.edges, int)
    now = x[E[:, 0]] - x[E[:, 1]]
    built = net.x0[E[:, 0]] - net.x0[E[:, 1]]
    return bool(np.any(np.sum(now * built, axis=1) <= 0))


def _is_new(x, known, tol):
    return all(np.max(np.abs(x - y)) > tol for y in known)


def rest_states(net, k, l, n_starts=16, scale=0.05, tol=1e-3, seed=0):
    """Every unfolded minimum at NEUTRAL inputs (a bistable device has more than one), found from the
    as-built shape and n_starts Gaussian-perturbed copies of it. Starts that raise are skipped; the list
    may be empty."""
    rng = np.random.default_rng(seed)
    clamp = _input_clamp(net, np.zeros(len(net.input_dofs)), 1.0)
    out = []
    for x0 in [net.x0] + [net.x0 + scale * rng.standard_normal(net.x0.shape) for _ in range(n_starts)]:
        try:
            x, _ = relax(net, k, l, clamp, x0)
        except RuntimeError:
            continue
        if not is_folded(net, x) and _is_new(x, out, tol):
            out.append(x)
    return out


def move(net, k, l, x, p_from, p_to, d, steps=24):
    """Quasi-static move: all inputs interpolated linearly together from p_from to p_to in `steps` equal
    steps, relaxing warm-started at each step. Returns the final state."""
    p_from = np.asarray(p_from, float); p_to = np.asarray(p_to, float)
    for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
        x, _ = relax(net, k, l, _input_clamp(net, (1.0 - t) * p_from + t * p_to, d), x)
    return x


def _first_generation(net, k, l, rests, patterns, d, steps):
    zero = np.zeros(len(net.input_dofs))
    return [[move(net, k, l, x_rest, zero, patterns[q], d, steps) for q in range(len(patterns))]
            for x_rest in rests]


def reachable_states(net, k, l, patterns, d, steps=24, tol=1e-3, cap=40, first=None):
    """Closure of the states each input can be found in under quasi-static use: start from every rest state
    moved to every input, then apply every input-to-input move to every state found, until no new state
    appears. Moves between inputs that differ in one bit are single-bit flips, so chains of moves cover
    every bit-by-bit path. Returns (states, closed): states[p] is the list for input p; closed is False if
    the cap of `cap` states per input was hit."""
    if first is None:
        first = _first_generation(net, k, l, rest_states(net, k, l), patterns, d, steps)
    P = len(patterns)
    states = [[] for _ in range(P)]
    frontier = []
    closed = True

    def add(q, x):
        nonlocal closed
        if _is_new(x, states[q], tol):
            if len(states[q]) >= cap:
                closed = False
                return
            states[q].append(x); frontier.append((q, x))

    for row in first:
        for q in range(P):
            add(q, row[q])
    while frontier:
        p, x = frontier.pop()
        for q in range(P):
            if q != p:
                add(q, move(net, k, l, x, patterns[p], patterns[q], d, steps))
    return states, closed


def ramp_agreement(net, k, l, patterns, d, n_ramp, steps=24, tol=1e-3, cap=40):
    """Design section 8's check that a training move of n_ramp steps is quasi-static enough: for every
    reachable state and every input-to-input move from it (a superset of any epoch's moves), the state
    reached in n_ramp steps against the state reached in `steps` steps. Returns the largest coordinate
    difference (nan if the device has no closed reachable set); agreement means <= 1e-3."""
    states, closed = reachable_states(net, k, l, patterns, d, steps=steps, tol=tol, cap=cap)
    if not closed or not any(states):
        return float("nan")
    worst = 0.0
    for p, xs in enumerate(states):
        for x in xs:
            for q in range(len(patterns)):
                if q != p:
                    a = move(net, k, l, x, patterns[p], patterns[q], d, n_ramp)
                    b = move(net, k, l, x, patterns[p], patterns[q], d, steps)
                    worst = max(worst, float(np.max(np.abs(a - b))))
    return worst


def canonical_states(net, k, l, patterns, d, steps=24):
    """One defined state per input for offline evaluation: the lowest-energy rest state moved to each
    input. Raises RuntimeError if the device has no unfolded rest state."""
    rests = rest_states(net, k, l)
    if not rests:
        raise RuntimeError("no unfolded rest state at neutral inputs")
    x_rest = min(rests, key=lambda x: energy(net, x, k, l))
    zero = np.zeros(len(net.input_dofs))
    return [move(net, k, l, x_rest, zero, patterns[q], d, steps) for q in range(len(patterns))]


def _min_eig(net, k, l, pattern, d, x):
    clamp = _input_clamp(net, pattern, d)
    free = [q for q in range(2 * net.x0.shape[0]) if q not in clamp]
    return float(np.linalg.eigvalsh(tangent_stiffness(net, x, k, l)[np.ix_(free, free)])[0])


def validate_device(net, k, l, patterns, labels, d, floor=1e-3, steps=24, cap=40):
    """The order-independence measurement. Returns a dict:
      valid           False if there is no rest state, a relaxation raised, the reachable set did not close,
                      or a reachable state is folded (then `reason` says which and the separations are nan);
                      an invalid result is never a statement that the device does not separate
      sep_oi          two-sided separation over the readouts of ALL reachable states, by class
      snr_oi          sep_oi / floor
      sep_reset_best  best, over rest states R, of the separation when every input is applied from R
      n_reachable     states per input;  n_rest  rest states;  n_folded  folded reachable states
      min_eig         smallest tangent-stiffness eigenvalue over the reachable states
      readouts        per input, the readout of each reachable state."""
    nan = float("nan")
    out = {"valid": False, "reason": None, "closed": False, "n_folded": 0, "n_rest": 0, "n_reachable": [],
           "sep_oi": nan, "snr_oi": nan, "sep_reset_best": nan, "min_eig": nan, "readouts": []}
    labels = np.asarray(labels)
    try:
        rests = rest_states(net, k, l)
        out["n_rest"] = len(rests)
        if not rests:
            out["reason"] = "no unfolded rest state at neutral inputs"
            return out
        first = _first_generation(net, k, l, rests, patterns, d, steps)
        states, closed = reachable_states(net, k, l, patterns, d, steps=steps, cap=cap, first=first)
        min_eig = min(_min_eig(net, k, l, patterns[p], d, x) for p, xs in enumerate(states) for x in xs)
    except RuntimeError as e:
        out["reason"] = f"a relaxation raised inside the validator: {e}"
        return out
    out["closed"] = closed
    out["n_reachable"] = [len(xs) for xs in states]
    out["readouts"] = [[readout(net, x) for x in xs] for xs in states]
    out["n_folded"] = int(sum(is_folded(net, x) for xs in states for x in xs))
    out["min_eig"] = min_eig
    if not closed:
        out["reason"] = f"the reachable set did not close (cap of {cap} states per input)"
        return out
    if out["n_folded"]:
        out["reason"] = "a reachable state is folded"
        return out
    pos = [r for p, rs in enumerate(out["readouts"]) if labels[p] > 0 for r in rs]
    neg = [r for p, rs in enumerate(out["readouts"]) if labels[p] < 0 for r in rs]
    sep_oi = float(max(min(pos) - max(neg), min(neg) - max(pos)))
    resets = [two_sided_separation([readout(net, x) for x in row], labels) for row in first]
    out.update(valid=True, sep_oi=sep_oi, snr_oi=sep_oi / floor, sep_reset_best=float(max(resets)))
    return out


def multistart_minima(net, k, l, patterns, d, n_starts=12, scale=0.1, etol=1e-6, seed=0):
    """B3's check, reported beside the validator: per input, the distinct minima (by energy) reached from
    the as-built shape and n_starts random starts, and how many of them are folded. These starts are cold,
    so the minima found need not be reachable in use."""
    rng = np.random.default_rng(seed)
    out = []
    for p in range(len(patterns)):
        clamp = _input_clamp(net, patterns[p], d)
        found = []
        for x0 in [net.x0] + [net.x0 + scale * rng.standard_normal(net.x0.shape) for _ in range(n_starts)]:
            try:
                x, info = relax(net, k, l, clamp, x0)
            except RuntimeError:
                continue
            found.append((info["energy"], is_folded(net, x)))
        found.sort(key=lambda t: t[0])
        distinct = [f for i, f in enumerate(found) if i == 0 or f[0] - found[i - 1][0] > etol]
        out.append({"n_minima": len(distinct), "n_folded": int(sum(f[1] for f in distinct))})
    return out


def loop_width(net, k, l, amp=1.0, steps=200, node=4):
    """Hysteresis under a common-mode sweep of the inputs from -amp to +amp and back (reached from a rest
    state, quasi-statically): the largest difference in the y of `node` (default: the snap unit's apex)
    between the up and the down sweep. Zero for a single-valued device."""
    n_in = len(net.input_dofs)
    one = np.ones(n_in)
    rests = rest_states(net, k, l)
    if not rests:
        raise RuntimeError("no unfolded rest state at neutral inputs")
    x = move(net, k, l, rests[0], np.zeros(n_in), -amp * one, 1.0)
    ts = np.linspace(-amp, amp, steps)
    up = []
    for t in ts:
        x, _ = relax(net, k, l, _input_clamp(net, t * one, 1.0), x)
        up.append(x[node, 1])
    down = []
    for t in ts[::-1]:
        x, _ = relax(net, k, l, _input_clamp(net, t * one, 1.0), x)
        down.append(x[node, 1])
    return float(np.max(np.abs(np.array(up) - np.array(down)[::-1])))


def parameter_tolerance(net, k, l, patterns, labels, d, sigmas=(0.001, 0.003, 0.01, 0.03, 0.1), copies=10,
                        seed=0, floor=1e-3, snr=3.0):
    """How much manufacturing error a passing device survives: for each sigma, `copies` copies with every
    stiffness and rest length multiplied by 1 + sigma * N(0, 1); the fraction that still pass the
    order-independent bar. `tolerance` is the largest sigma with at least 90 % passing (0.0 if none)."""
    rng = np.random.default_rng(seed)
    fraction = {}
    for s in sigmas:
        ok = 0
        for _ in range(copies):
            kk = np.maximum(k * (1.0 + s * rng.standard_normal(k.shape)), 1e-9)
            ll = np.maximum(l * (1.0 + s * rng.standard_normal(l.shape)), 1e-9)
            v = validate_device(net, kk, ll, patterns, labels, d, floor=floor)
            ok += int(v["valid"] and v["snr_oi"] >= snr)
        fraction[s] = ok / copies
    passing = [s for s in sigmas if fraction[s] >= 0.9]
    return {"fraction": fraction, "tolerance": float(max(passing)) if passing else 0.0}
