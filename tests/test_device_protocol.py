# tests/test_device_protocol.py
"""Stage 0 gates 1 and 2 of Experiment C: the committed device and validator reproduce the 2026-12-25 pilot
(signs and state counts exactly, values within 10 %), and the validator can say no."""
import numpy as np
import pytest
import device_protocol as dp
from device_protocol import (relax, is_folded, rest_states, move, reachable_states, canonical_states,
                             validate_device, multistart_minima, loop_width, parameter_tolerance)
from mechanical_learning import _input_clamp, readout
from snap_device import DeviceSpec, snap_device, REFERENCES, NODE, family_start
from tasks import parity_snap_task


def _patterns(n):
    S = np.array([[1 - 2 * ((i >> b) & 1) for b in range(n)] for i in range(2 ** n)], float)
    return S, np.prod(S, axis=1)


def _v(name, **kw):
    spec, d, _ = REFERENCES[name]
    net, k, l = snap_device(spec)
    S, y = _patterns(spec.n_in)
    return validate_device(net, k, l, S, y, d, **kw), y


def test_ref_single():
    v, _ = _v("REF-single")
    assert v["valid"] and v["closed"] and v["n_folded"] == 0
    assert v["sep_oi"] == pytest.approx(0.0336, rel=0.10)
    assert v["snr_oi"] == pytest.approx(v["sep_oi"] / 1e-3)
    assert v["n_reachable"] == [1] * 8 and v["n_rest"] == 1
    assert v["min_eig"] > 0
    assert v["sep_reset_best"] == pytest.approx(v["sep_oi"])      # one state per input: reset adds nothing


def test_ref_bistable_is_order_independent_despite_two_rest_states():
    v, _ = _v("REF-bistable")
    assert v["valid"] and v["sep_oi"] == pytest.approx(0.0208, rel=0.10)
    assert v["n_reachable"] == [1] * 8 and v["n_rest"] == 2


def test_neg_hysteretic_is_reported_order_dependent():
    v, _ = _v("NEG-hysteretic")
    assert v["valid"]                                             # a clean measurement that says NO
    assert v["sep_oi"] < 0
    assert sorted(v["n_reachable"]) == [1, 1, 2, 2, 2, 2, 2, 2]


def test_neg_blank():
    v, _ = _v("NEG-blank")
    assert v["valid"] and v["sep_oi"] == pytest.approx(-0.0067, rel=0.10)
    assert v["n_reachable"] == [1] * 8


def test_ref_xor_has_the_polarity_of_the_labels():
    v, y = _v("REF-xor")
    assert v["valid"] and v["sep_oi"] == pytest.approx(0.0336, rel=0.10)
    assert v["n_reachable"] == [1] * 4
    r = np.array([rs[0] for rs in v["readouts"]])
    assert np.all(r[y > 0] > 0) and np.all(r[y < 0] < 0)          # equal bits read high


def test_loop_width_closes_with_a_stiff_driver():
    net, k, l = snap_device(DeviceSpec(kappa=0.05))
    assert loop_width(net, k, l) == pytest.approx(0.76, rel=0.10)
    net, k, l = snap_device(DeviceSpec(kappa=0.25))
    assert loop_width(net, k, l) < 1e-3


def test_is_folded_flags_a_reversed_bond():
    net, k, l = snap_device(DeviceSpec())
    assert not is_folded(net, net.x0)
    x = net.x0.copy(); x[NODE["apex"], 1] = -1.5                  # apex pushed below the summing node
    assert is_folded(net, x)


def test_a_cold_start_is_not_a_reset():
    # applying the all-up input to the as-built shape in one jump lands in a state with the driver bond
    # reversed; a quasi-static move from the rest state does not (design section 3, item 4)
    net, k, l = snap_device(DeviceSpec(kappa=0.1))
    up = np.ones(3); d = 0.6
    x_cold, _ = relax(net, k, l, _input_clamp(net, up, d), net.x0)
    assert is_folded(net, x_cold)
    for x_rest in rest_states(net, k, l):
        assert not is_folded(net, move(net, k, l, x_rest, np.zeros(3), up, d))


def test_no_rest_state_is_invalid_not_a_crash(monkeypatch):
    monkeypatch.setattr(dp, "rest_states", lambda *a, **kw: [])
    v, _ = _v("REF-single")
    assert v["valid"] is False and "rest state" in v["reason"] and np.isnan(v["sep_oi"])
    with pytest.raises(RuntimeError):
        spec, d, _ = REFERENCES["REF-single"]
        net, k, l = snap_device(spec)
        canonical_states(net, k, l, _patterns(3)[0], d)


def test_unclosed_set_is_invalid():
    v, _ = _v("NEG-hysteretic", cap=1)
    assert v["closed"] is False and v["valid"] is False and "close" in v["reason"]
    assert np.isnan(v["sep_oi"])


def test_a_relaxation_that_raises_inside_the_validator_is_invalid(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("no minimum")
    monkeypatch.setattr(dp, "relax", boom)
    v, _ = _v("REF-single")
    assert v["valid"] is False and np.isnan(v["sep_oi"])


def test_family_starts_do_not_separate():
    S, y = _patterns(3)
    for fam, max_states in (("blank", 1), ("over", 1), ("bistable", 2)):
        net, k, l = family_start(fam, 0)
        v = validate_device(net, k, l, S, y, 0.6)
        assert v["valid"] and v["sep_oi"] < 0
        assert max(v["n_reachable"]) == max_states


def test_canonical_states_and_multistart():
    spec, d, _ = REFERENCES["REF-single"]
    net, k, l = snap_device(spec)
    S, y = _patterns(3)
    xs = canonical_states(net, k, l, S, d)
    states, closed = reachable_states(net, k, l, S, d)
    assert closed
    for p in range(8):
        assert np.max(np.abs(xs[p] - states[p][0])) < 1e-3
        assert readout(net, xs[p]) == pytest.approx(readout(net, states[p][0]), abs=1e-5)
    ms = multistart_minima(net, k, l, S, d)
    assert [m["n_minima"] for m in ms] == [1] * 8 and all(m["n_folded"] == 0 for m in ms)


def test_parameter_tolerance_shape():
    spec, d, _ = REFERENCES["REF-single"]
    net, k, l = snap_device(spec)
    S, y = _patterns(3)
    out = parameter_tolerance(net, k, l, S, y, d, sigmas=(0.001, 0.1), copies=3)
    assert out["fraction"][0.001] == 1.0                           # a 0.1 % perturbation changes nothing
    assert 0.0 <= out["fraction"][0.1] <= 1.0
    assert out["tolerance"] in (0.0, 0.001, 0.1)


def test_ramp_agreement_on_the_references():
    from device_protocol import ramp_agreement
    spec, d, _ = REFERENCES["REF-single"]
    net, k, l = snap_device(spec)
    S = parity_snap_task(d=d)["patterns"]
    assert ramp_agreement(net, k, l, S, d, 8) < 1e-3           # single-valued: any quasi-static move agrees
    assert ramp_agreement(net, k, l, S, d, 24) == 0.0


@pytest.mark.parametrize("name", ["REF-small-0.268", "REF-small-0.134"])
def test_small_deformation_references(name):
    # Design section 3, item 2: nothing is said about Experiment B's scope until committed, tested code shows
    # the device separating parity-3 at B's deformation scale (B's foreclosure is at d <= 0.2), with one
    # state per input. Driver and ground stiffness are 5x the truss's negative stiffness, as at d = 0.6.
    v, y = _v(name)
    spec, d, exp = REFERENCES[name]
    assert v["valid"] and v["n_reachable"] == [1] * 8 and v["n_rest"] == 1 and v["n_folded"] == 0
    assert v["sep_oi"] == pytest.approx(exp["sep_oi"], rel=0.10) and v["snr_oi"] >= 3.0
    assert 0.050 < v["sep_oi"] / d < 0.062 and v["min_eig"] > 0          # the same sep/d as REF-single (0.056)
