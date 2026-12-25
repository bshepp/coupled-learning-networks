# tests/test_snap_device.py
import numpy as np
import pytest
from spring_network import dof, energy, forces
from snap_device import DeviceSpec, snap_device, NODE, BOND, REFERENCES, FAMILIES, family_start


def test_geometry_and_io():
    for n_in, n_nodes, n_bonds in ((3, 9, 8), (2, 8, 7)):
        net, k, l = snap_device(DeviceSpec(n_in=n_in))
        assert net.x0.shape == (n_nodes, 2)
        assert len(net.edges) == n_bonds == len(k) == len(l)
        assert net.output_dof == dof(NODE["aL"], 1)                      # readout: the left anchor's y
        assert net.input_dofs == [dof(6 + i, 1) for i in range(n_in)]    # inputs: the input nodes' y
        assert len(net.pinned_dofs) == 7 + n_in == len(set(net.pinned_dofs))
        assert net.alpha == 1.0
    net, k, l = snap_device(DeviceSpec())
    assert net.x0[NODE["apex"]] == pytest.approx([0.0, 0.0])
    assert net.x0[NODE["sum"]] == pytest.approx([0.0, -1.0])
    assert net.x0[6:] == pytest.approx(np.array([[-0.4, -5.0], [0.0, -5.0], [0.4, -5.0]]))
    assert net.edges[BOND["barL"]] == (NODE["aL"], NODE["apex"])
    assert net.edges[BOND["driver"]] == (NODE["sum"], NODE["apex"])


def test_parameters_follow_the_spec():
    net, k, l = snap_device(DeviceSpec(eps=0.1, kappa=0.3, bias=-0.2))
    assert l[BOND["barL"]] == pytest.approx(1.1) and l[BOND["barR"]] == pytest.approx(1.1)
    assert k[BOND["barL"]] == k[BOND["barR"]] == 1.0
    assert k[BOND["driver"]] == 0.3 and l[BOND["driver"]] == pytest.approx(0.8)
    assert k[BOND["gndL"]] == k[BOND["gndR"]] == 1.0
    assert l[BOND["gndL"]] == pytest.approx(1.0) and l[BOND["gndR"]] == pytest.approx(1.0)


def test_summing_bonds_equalized():
    net, k, l = snap_device(DeviceSpec())
    for b in range(5, 8):
        i, j = net.edges[b]
        v = net.x0[j] - net.x0[i]
        assert k[b] * v[1] ** 2 / (v @ v) == pytest.approx(10.0, rel=1e-12)   # equal vertical coupling per input
        assert l[b] == pytest.approx(np.linalg.norm(v))                       # unstressed as built


def test_forces_match_energy_fd():
    spec, d, _ = REFERENCES["REF-single"]
    net, k, l = snap_device(spec)
    rng = np.random.default_rng(0)
    x = net.x0 + 0.05 * rng.standard_normal(net.x0.shape)
    F = forces(net, x, k, l)
    h = 1e-6
    for i, a in ((4, 0), (4, 1), (2, 1), (5, 1), (7, 1)):
        xp = x.copy(); xp[i, a] += h
        xm = x.copy(); xm[i, a] -= h
        fd = -(energy(net, xp, k, l) - energy(net, xm, k, l)) / (2 * h)
        assert F[i, a] == pytest.approx(fd, abs=1e-6)


def test_family_start_is_seeded():
    assert set(FAMILIES) == {"blank", "over", "bistable"}
    net, k0, l0 = family_start("blank", 0)
    _, k1, l1 = family_start("blank", 0)
    _, k2, _ = family_start("blank", 1)
    assert np.array_equal(k0, k1) and np.array_equal(l0, l1) and not np.array_equal(k0, k2)
    for fam, (eps0, kappa0) in FAMILIES.items():
        _, kb, lb = snap_device(DeviceSpec(eps=eps0, kappa=kappa0))
        _, k, l = family_start(fam, 3)
        assert np.all((k / kb >= 0.8) & (k / kb <= 1.25))
        assert np.all((l / lb >= 0.99) & (l / lb <= 1.01))
    assert FAMILIES["blank"] == (0.00, 1.0) and FAMILIES["over"] == (0.20, 1.0) and FAMILIES["bistable"] == (0.10, 0.05)
    _, _, l2 = family_start("blank", 0, n_in=2)
    assert len(l2) == 7


def test_reference_table_complete():
    assert set(REFERENCES) == {"REF-single", "REF-bistable", "NEG-hysteretic", "NEG-blank", "REF-xor",
                               "REF-small-0.268", "REF-small-0.134"}
    spec, d, exp = REFERENCES["REF-small-0.134"]          # B's own deformation scale; inside B's parameter bounds
    assert (spec.eps, spec.kappa, spec.k_g, d) == (0.005, 0.05, 0.05, 0.134) and exp["sep_oi"] == 0.0077
    spec, d, exp = REFERENCES["REF-xor"]
    assert spec.n_in == 2 and spec.bias == 0.2 and d == 0.4       # polarity of the repo's labels
    spec, d, exp = REFERENCES["REF-single"]
    assert (spec.eps, spec.kappa, d) == (0.10, 1.0, 0.60) and exp["sep_oi"] == 0.0336
