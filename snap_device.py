# snap_device.py
"""The Experiment C device: a spring network built around ONE snap unit (a pre-compressed two-bar truss).

Three (or two) input nodes are summed onto one node by long, near-vertical bonds; that node pushes through
a driver bond on the apex of the truss; the truss's anchors sit on vertical ground springs and the readout
is the y-displacement of the left anchor, which reads the truss's reaction force. The pre-compressed truss
has an N-shaped force-displacement curve, so the readout alternates in sign as the summed input steps
through its levels -- which is parity. A stiff driver holds the truss under displacement control (one
equilibrium per input); a soft driver leaves it bistable. All bonds are the repo's ordinary bonds
(alpha = 1, Hookean); the nonlinearity is geometric. Design:
docs/superpowers/specs/2026-12-25-experiment-c-arm1-design.md, section 6."""
import numpy as np
from dataclasses import dataclass
from spring_network import SpringNetwork, dof

NODE = {"gL": 0, "gR": 1, "aL": 2, "aR": 3, "apex": 4, "sum": 5}       # inputs follow: 6, 7, (8)
BOND = {"barL": 0, "barR": 1, "gndL": 2, "gndR": 3, "driver": 4}        # summing bonds follow: 5, 6, (7)


@dataclass(frozen=True)
class DeviceSpec:
    n_in: int = 3            # 3 = parity-3, 2 = XOR
    eps: float = 0.10        # bar pre-compression: rest length 1 + eps on a half-span of 1
    kappa: float = 1.0       # driver stiffness (truss's most negative stiffness is -2 * eps * k_bar)
    bias: float = 0.0        # driver rest length is 1 + bias
    k_bar: float = 1.0
    k_g: float = 1.0         # ground springs under the anchors
    k_in: float = 10.0       # vertical coupling of each input to the summing node
    Lb: float = 4.0          # length of the summing bonds
    off: float = 0.4         # horizontal offset of the outer inputs


def snap_device(spec=DeviceSpec()):
    """Build the device. Returns (net, k, l) with bonds ordered barL, barR, gndL, gndR, driver, in_1..in_n."""
    gL, gR, aL, aR, P, S = (NODE[n] for n in ("gL", "gR", "aL", "aR", "apex", "sum"))
    xs_in = {3: [-spec.off, 0.0, spec.off], 2: [-spec.off, spec.off]}[spec.n_in]
    pts = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, -1.0)]
    pts += [(xi, -1.0 - spec.Lb) for xi in xs_in]
    x0 = np.array(pts, float)
    inputs = list(range(6, 6 + spec.n_in))
    edges = [(aL, P), (aR, P), (gL, aL), (gR, aR), (S, P)] + [(i, S) for i in inputs]
    E = np.asarray(edges, int)
    geo = np.linalg.norm(x0[E[:, 0]] - x0[E[:, 1]], axis=1)
    k = [spec.k_bar, spec.k_bar, spec.k_g, spec.k_g, spec.kappa]
    for i in inputs:                                  # equal vertical coupling of every input to S
        v = x0[S] - x0[i]
        k.append(spec.k_in / (v[1] ** 2 / (v @ v)))
    l = geo.copy()
    l[BOND["barL"]] = l[BOND["barR"]] = 1.0 + spec.eps
    l[BOND["driver"]] = 1.0 + spec.bias
    pinned = [dof(gL, 0), dof(gL, 1), dof(gR, 0), dof(gR, 1), dof(aL, 0), dof(aR, 0), dof(S, 0)]
    pinned += [dof(i, 0) for i in inputs]
    net = SpringNetwork(x0, edges, pinned_dofs=pinned, input_dofs=[dof(i, 1) for i in inputs],
                        output_dof=dof(aL, 1))
    return net, np.array(k, float), np.array(l, float)


# Reference configurations: (spec, input amplitude d, expected). Expected values are the 2026-12-25 pilot's
# (design section 2); Stage 0 requires signs and state counts exactly and values within 10 %.
REFERENCES = {
    "REF-single": (DeviceSpec(eps=0.10, kappa=1.0), 0.60,
                   {"sep_oi": 0.0336, "n_reachable": [1] * 8, "n_rest": 1}),
    "REF-bistable": (DeviceSpec(eps=0.10, kappa=0.15), 0.70,
                     {"sep_oi": 0.0208, "n_reachable": [1] * 8, "n_rest": 2}),
    "NEG-hysteretic": (DeviceSpec(eps=0.10, kappa=0.05), 0.60,
                       {"sep_oi": -0.0109, "n_reachable": [1, 2, 2, 2, 2, 2, 2, 1]}),
    "NEG-blank": (DeviceSpec(eps=0.00, kappa=1.0), 0.60,
                  {"sep_oi": -0.0067, "n_reachable": [1] * 8}),
    "REF-xor": (DeviceSpec(n_in=2, eps=0.10, kappa=1.0, bias=0.2), 0.40,
                {"sep_oi": 0.0336, "n_reachable": [1] * 4}),
    # The same design at Experiment B's deformation scale (B's foreclosure is at d <= 0.2). Driver and ground
    # stiffness are 5x the truss's most negative stiffness (2 * eps * k_bar), as in REF-single; every
    # parameter is inside B's bounds (k in [0.01, 100], rest length in [0.1, 5]). sep_oi / d is 0.056-0.057
    # at all three scales. Added 2026-12-25 (design amendment A10): design section 3 required this in
    # committed, tested code before anything is said about B's scope.
    "REF-small-0.268": (DeviceSpec(eps=0.02, kappa=0.2, k_g=0.2), 0.268,
                        {"sep_oi": 0.0153, "n_reachable": [1] * 8, "n_rest": 1}),
    "REF-small-0.134": (DeviceSpec(eps=0.005, kappa=0.05, k_g=0.05), 0.134,
                        {"sep_oi": 0.0077, "n_reachable": [1] * 8, "n_rest": 1}),
}

# Starting families for the learning runs: (eps0, kappa0). None separates parity-3 before training.
FAMILIES = {"blank": (0.00, 1.0),        # no snap unit yet: the rule has to create the pre-compression
            "over": (0.20, 1.0),         # over-compressed, single-valued: the rule has to relax it
            "bistable": (0.10, 0.05)}    # a hysteresis band covering the task's input levels


def family_start(family, seed, n_in=3):
    """A jittered starting device: every stiffness x U[0.8, 1.25], then every rest length x U[0.99, 1.01],
    drawn in that order from default_rng(seed). Returns (net, k0, l0)."""
    eps0, kappa0 = FAMILIES[family]
    net, k, l = snap_device(DeviceSpec(n_in=n_in, eps=eps0, kappa=kappa0))
    rng = np.random.default_rng(seed)
    k = k * rng.uniform(0.8, 1.25, k.shape)
    l = l * rng.uniform(0.99, 1.01, l.shape)
    return net, k, l
