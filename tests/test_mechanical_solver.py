# tests/test_mechanical_solver.py
import numpy as np
import pytest
from spring_network import SpringNetwork, default_rest_lengths, dof
from mechanical_solver import relax_mech, basin_jump


def _bridge():
    # anchors (0,0) and (2,0) pinned; free node near (1,1); rest length sqrt(2) -> equilibrium (1,1)
    x0 = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    edges = [(0, 1), (1, 2)]
    net = SpringNetwork(x0, edges, pinned_dofs=[dof(0, 0), dof(0, 1), dof(2, 0), dof(2, 1)],
                        input_dofs=[], output_dof=dof(1, 1))
    l = default_rest_lengths(net)   # both sqrt(2)
    return net, l


def test_relax_finds_known_equilibrium():
    net, l = _bridge()
    k = np.array([1.0, 1.0])
    clamp = {d: net.x0.reshape(-1)[d] for d in net.pinned_dofs}  # anchors at reference
    x_init = net.x0.copy(); x_init[1] = [1.0, 0.6]               # perturb free node, upper basin
    x, info = relax_mech(net, k, l, clamp, x_init=x_init)
    assert info["converged"]
    assert x[1] == pytest.approx([1.0, 1.0], abs=1e-6)


def test_warm_start_reproduces_equilibrium():
    net, l = _bridge()
    k = np.array([1.0, 1.0])
    clamp = {d: net.x0.reshape(-1)[d] for d in net.pinned_dofs}
    x1, _ = relax_mech(net, k, l, clamp, x_init=net.x0.copy())
    x2, _ = relax_mech(net, k, l, clamp, x_init=x1.copy())       # warm start from equilibrium
    assert x2 == pytest.approx(x1, abs=1e-8)


def test_basin_jump_detector():
    a = np.array([[0.0, 0.0], [1.0, 1.0]])
    near = a + np.array([[0.0, 0.0], [0.0, 0.02]])
    far = np.array([[0.0, 0.0], [1.0, -1.0]])
    assert basin_jump(a, near, expected=0.05)[0] is False
    assert basin_jump(a, far, expected=0.05)[0] is True


def _snap_cell():
    # pre-compressed two-bar von-Mises cell: apex wells at y = +/- sqrt(1.1^2 - 1), saddle at y = 0
    x0 = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    net = SpringNetwork(x0, [(0, 1), (1, 2)], pinned_dofs=[dof(0, 0), dof(0, 1), dof(2, 0), dof(2, 1)],
                        input_dofs=[], output_dof=dof(1, 1))
    k = np.array([1.0, 1.0]); l = np.array([1.1, 1.1])
    clamp = {d: x0.reshape(-1)[d] for d in net.pinned_dofs}
    return net, k, l, clamp


def test_settle_finds_a_well_where_relax_mech_raises_and_never_returns_the_saddle():
    from mechanical_solver import settle
    net, k, l, clamp = _snap_cell()
    well = np.sqrt(1.1 ** 2 - 1.0)
    near_saddle = net.x0.copy(); near_saddle[1, 1] = 0.02
    with pytest.raises(RuntimeError):
        relax_mech(net, k, l, clamp, x_init=near_saddle)              # B's solver refuses indefinite regions
    x, info = settle(net, k, l, clamp, x_init=near_saddle)
    assert info["converged"] and abs(abs(x[1, 1]) - well) < 1e-6      # lands in a well
    x_s, info_s = settle(net, k, l, clamp, x_init=net.x0.copy())      # exactly AT the saddle (zero force)
    assert info_s["escaped_saddle"] >= 1 and abs(abs(x_s[1, 1]) - well) < 1e-6
    x_in, _ = settle(net, k, l, clamp, x_init=np.array([[0.0, 0.0], [1.0, 0.3], [2.0, 0.0]]))
    x_ref, _ = relax_mech(net, k, l, clamp, x_init=np.array([[0.0, 0.0], [1.0, 0.3], [2.0, 0.0]]))
    assert x_in == pytest.approx(x_ref, abs=1e-7)                     # in-basin it agrees with Newton


def test_relax_reports_the_measured_stability_margin():
    net, l = _bridge()
    k = np.array([1.0, 1.0])
    clamp = {d: net.x0.reshape(-1)[d] for d in net.pinned_dofs}
    _, info = relax_mech(net, k, l, clamp, x_init=net.x0.copy())
    assert info["min_eig"] > 0                                        # a genuine minimum
    net_s, k_s, l_s, clamp_s = _snap_cell()
    _, info_s = relax_mech(net_s, k_s, l_s, clamp_s, x_init=net_s.x0.copy())   # started exactly at the saddle
    assert info_s["converged"] and info_s["min_eig"] < 0              # Newton "converges" to the saddle: measured


def test_settle_default_has_no_floor_exit_key_and_opt_in_reports_it():
    # floor_tol is opt-in: without it settle()'s info is exactly what it was; with it the key is present
    from mechanical_solver import settle
    net, k, l, clamp = _snap_cell()
    start = np.array([[0.0, 0.0], [1.0, 0.3], [2.0, 0.0]])
    x_a, info_a = settle(net, k, l, clamp, x_init=start)
    assert "floor_exit" not in info_a
    x_b, info_b = settle(net, k, l, clamp, x_init=start, floor_tol=1e-6)
    assert info_b["floor_exit"] is False                       # an ordinary convergence, flagged as such
    assert x_b == pytest.approx(x_a, abs=1e-12)                # and the same point


def test_settle_floor_exit_returns_a_minimum_where_the_default_raises():
    # the snap device has a stiffness contrast of ~100: on quasi-static moves between unequal inputs some
    # warm-started solves stall at the floating-point floor (max|force| a little above tol, no representable
    # energy decrease; 37 of 1536 in the 2026-12-25 diagnostic). That is a solver stall, not an instability:
    # with floor_tol the point is returned, flagged, and it is a genuine minimum.
    from mechanical_solver import settle
    from spring_network import forces
    from snap_device import snap_device, DeviceSpec
    net, k, l = snap_device(DeviceSpec())
    n = net.x0.shape[0]; d = 0.6
    path = [np.zeros(3), np.array([-1.0, 1.0, 1.0]), np.array([1.0, -1.0, 1.0]), np.array([1.0, 1.0, 1.0]),
            np.array([-1.0, 1.0, 1.0])]

    def clamp_for(pattern):
        clamp = {dd: net.x0.reshape(-1)[dd] for dd in net.pinned_dofs}
        for bit, dd in zip(pattern, net.input_dofs):
            clamp[dd] = net.x0.reshape(-1)[dd] + float(bit) * d
        return clamp

    def walk(floor_tol):
        x, _ = settle(net, k, l, clamp_for(path[0]), x_init=net.x0, floor_tol=floor_tol)
        raised = 0; exits = 0
        for a, b in zip(path, path[1:]):
            for t in np.linspace(0.0, 1.0, 25)[1:]:
                clamp = clamp_for((1 - t) * a + t * b)
                free = [q for q in range(2 * n) if q not in clamp]
                try:
                    x, info = settle(net, k, l, clamp, x_init=x, floor_tol=floor_tol)
                except RuntimeError:
                    raised += 1
                    x, info = settle(net, k, l, clamp, x_init=x, tol=1e-6)      # keep walking
                    continue
                if floor_tol is not None:
                    assert np.max(np.abs(forces(net, x, k, l).reshape(-1)[free])) < floor_tol
                    assert info["min_eig"] > 0
                    exits += int(info["floor_exit"])
        return raised, exits

    raised_default, _ = walk(None)
    raised_floor, exits = walk(1e-6)
    assert raised_default >= 1          # the stall is real on this device
    assert raised_floor == 0 and exits >= 1
