import numpy as np
import pytest
from tasks import parity3_mech_task, two_sided_separation, verdict_b


def test_parity3_task_structure():
    task = parity3_mech_task()
    assert task["patterns"].shape == (8, 3)
    assert set(np.unique(task["patterns"])) <= {-1.0, 1.0}
    assert task["labels"].shape == (8,)
    # parity label = product of bits
    assert task["labels"] == pytest.approx(np.prod(task["patterns"], axis=1))
    # input/output DOFs are distinct and exist
    net = task["net"]
    assert len(net.input_dofs) == 3
    assert net.output_dof not in net.input_dofs
    assert net.output_dof not in net.pinned_dofs


def test_two_sided_separation():
    y = np.array([1, 1, -1, -1])
    assert two_sided_separation(np.array([2.0, 3.0, 0.0, 1.0]), y) == pytest.approx(1.0)   # +class above
    assert two_sided_separation(np.array([0.0, 1.0, 2.0, 3.0]), y) == pytest.approx(1.0)   # either polarity
    assert two_sided_separation(np.array([0.0, 2.0, 1.0, 3.0]), y) < 0                     # overlap


def test_two_sided_separation_single_class():
    import numpy as np
    from tasks import two_sided_separation
    assert two_sided_separation(np.array([0.3, 0.4]), np.array([1, 1])) == float("-inf")
    assert two_sided_separation(np.array([0.3, 0.4]), np.array([-1, -1])) == float("-inf")


def test_verdict_b_branches():
    # multistability gate fires first regardless of separation
    assert verdict_b(1.0, 1.0, 0.1, jump_rate=0.5, sign_match=1.0, rho=1.0)["status"] == "MULTISTABILITY-FORECLOSE"
    # baseline can't separate -> representability foreclosure
    assert verdict_b(-0.1, -0.1, 0.1, 0.0, 1.0, 1.0)["status"] == "FORECLOSE-REPRESENTABILITY"
    # baseline separates, local rule can't -> learnability foreclosure
    assert verdict_b(-0.1, 1.0, 0.1, 0.0, 1.0, 1.0)["status"] == "FORECLOSE-LEARNABILITY"
    # strong separation, aligned, no jumps -> PASS
    assert verdict_b(1.0, 1.0, 0.1, 0.0, 1.0, 1.0)["status"] == "PASS"
    # positive but sub-SNR -> AMBIGUOUS
    assert verdict_b(0.15, 1.0, 0.1, 0.0, 1.0, 1.0)["status"] == "AMBIGUOUS"


# --- verdict_b2 branches -----------------------------------------------------------------------
from tasks import verdict_b2


def _row(d, sep_min, sep_max, unstable=0.0, sat=0.0, floor=1e-3):
    return {"d": d, "sep_min": sep_min, "sep_max": sep_max, "snr_min": sep_min / floor,
            "unstable_frac": unstable, "saturation_gap": sat}


def test_verdict_b2_representable_needs_a_robust_stable_positive():
    assert verdict_b2([_row(0.1, 0.01, 0.02)])["status"] == "REPRESENTABLE"
    # positive only on the best seed -> not robust
    assert verdict_b2([_row(0.1, -0.01, 0.02)])["status"] == "AMBIGUOUS"
    # robust positive but only in the unstable regime
    assert verdict_b2([_row(0.3, 0.01, 0.02, unstable=0.5)])["status"] == "AMBIGUOUS"


def test_verdict_b2_confirmed_foreclose_requires_saturation_and_stability():
    rows = [_row(0.05, -0.1, -0.05), _row(0.1, -0.2, -0.1)]
    assert verdict_b2(rows)["status"] == "FORECLOSE-REPRESENTABILITY-CONFIRMED"
    rows_unsat = [_row(0.05, -0.1, -0.05, sat=0.1)]
    assert verdict_b2(rows_unsat)["status"] == "AMBIGUOUS"          # budget not saturated
    assert verdict_b2([_row(0.3, -0.1, -0.05, unstable=0.9)])["status"] == "AMBIGUOUS"  # nothing stable


# --- Experiment B0: mechanical allostery task + verdict_b0 --------------------------------------
from tasks import allostery_mech_task, verdict_b0


def test_allostery_mech_task_structure():
    t = allostery_mech_task(4, 4, d_max=0.1, ratio=0.5, n_samples=6)
    assert t["patterns"].shape == (6, 1) and t["targets"].shape == (6,)
    assert np.all(t["patterns"] > 0) and np.all(t["patterns"] <= 0.1)
    assert t["targets"] == pytest.approx(0.5 * t["patterns"][:, 0])
    assert t["labels"] is None and t["d"] == 1.0
    assert len(t["net"].input_dofs) == 1 and len(t["net"].pinned_dofs) == 3


def test_verdict_b0_branches_in_order():
    ok = dict(sign_match=1.0, rho=1.0)
    assert verdict_b0(1e-4, 1e-4, 1.0, 0.0, **ok)["status"] == "PASS"
    assert verdict_b0(5e-4, 1e-9, 1.0, 0.0, **ok)["status"] == "PASS"          # abs_floor saves a tiny baseline
    assert verdict_b0(1e-4, 1e-4, 1.0, 0.5, **ok)["status"] == "MULTISTABILITY-FORECLOSE"
    assert verdict_b0(1e-4, 0.5, 1.0, 0.0, **ok)["status"] == "FORECLOSE-REPRESENTABILITY"
    # the representability gate is the converged ceiling, not the matched-budget baseline
    assert verdict_b0(0.3, 0.1, 1.0, 0.0, ceiling_error=1e-3, **ok)["status"] == "AMBIGUOUS"
    assert verdict_b0(1e-4, 1e-4, 1.0, 0.0, ceiling_error=0.5, **ok)["status"] == "FORECLOSE-REPRESENTABILITY"
    assert verdict_b0(0.8, 1e-4, 1.0, 0.0, **ok)["status"] == "FORECLOSE-LEARNABILITY"
    assert verdict_b0(0.1, 1e-4, 1.0, 0.0, **ok)["status"] == "AMBIGUOUS"       # learns, misses baseline
    assert verdict_b0(1e-4, 1e-4, 1.0, 0.0, sign_match=0.5, rho=0.2)["status"] == "AMBIGUOUS"


# --- verdict_b0_noise (read-noise mechanism) ------------------------------------------------------
from tasks import verdict_b0_noise


def test_verdict_b0_noise_branches():
    inf = float("inf")
    assert verdict_b0_noise({("independent", 0.05): 1e-4}, control_ok=False)["status"] == "UNTESTED"
    w = {("independent", 0.05): 1e-4, ("common", 0.05): 1e-2, ("independent", 0.2): 1e-3, ("common", 0.2): inf}
    v = verdict_b0_noise(w, True)
    assert v["status"] == "H5-MECHANISM-CONFIRMED" and v["beta_scaling_resolved"] is True
    w_eq = {("independent", 0.05): 1e-3, ("common", 0.05): inf, ("independent", 0.2): 1e-3, ("common", 0.2): inf}
    v_eq = verdict_b0_noise(w_eq, True)
    assert v_eq["status"] == "H5-MECHANISM-CONFIRMED" and v_eq["beta_scaling_resolved"] is False
    w_same = {("independent", 0.05): 1e-3, ("common", 0.05): 2e-3}
    assert verdict_b0_noise(w_same, True)["status"] == "H5-MECHANISM-REFUTED"
    w_amb = {("independent", 0.05): 1e-4, ("common", 0.05): 1e-2, ("independent", 0.2): 1e-5, ("common", 0.2): inf}
    assert verdict_b0_noise(w_amb, True)["status"] == "AMBIGUOUS"   # wall does not grow with beta


# --- verdict_b3 (multistability measured) ---------------------------------------------------------
from tasks import verdict_b3


def _r3(d, seed, sep_traj, sep_lowest, frac_multi, min_eig=0.01, floor=1e-3):
    return {"d": d, "seed": seed, "sep_traj": sep_traj, "sep_lowest": sep_lowest,
            "snr_lowest": sep_lowest / floor, "frac_multi": frac_multi, "min_eig": min_eig}


def test_verdict_b3_branches():
    rows = [_r3(0.1, s, -0.07, -0.07, 0.0) for s in range(3)]
    assert verdict_b3(rows)["0.1"]["status"] == "FORECLOSE-REPRESENTABILITY"
    rows = [_r3(0.5, 0, 0.37, -1.6, 0.9), _r3(0.5, 1, 0.45, -0.75, 0.6), _r3(0.5, 2, 0.07, -0.4, 0.9)]
    assert verdict_b3(rows)["0.5"]["status"] == "MULTISTABLE-HYSTERETIC"
    rows = [_r3(0.3, s, 0.2, 0.1, 0.0) for s in range(3)]
    assert verdict_b3(rows)["0.3"]["status"] == "PASS-ROBUST"
    rows = [_r3(0.3, 0, 0.2, 0.1, 0.0, min_eig=-0.1), _r3(0.3, 1, 0.2, 0.1, 0.0)]
    assert verdict_b3(rows)["0.3"]["status"] == "AMBIGUOUS"


def test_verdict_b0_anneal_branches():
    from tasks import verdict_b0_anneal
    assert verdict_b0_anneal([1e-3, 2e-3], [1e-2, 1e-2], [5e-2, 5e-2])["status"] == "NOISE-HELPS"
    assert verdict_b0_anneal([1.5e-2, 1e-2], [1e-2, 1e-2], [5e-2, 5e-2])["status"] == "NOISE-NEUTRAL"
    assert verdict_b0_anneal([1e-1, 1e-1], [1e-2, 1e-2], [5e-2, 5e-2])["status"] == "NOISE-HURTS"


# --- Experiment C: snap-device parity task, per-seed classes, verdict_c ------------------------------
def test_parity_snap_task_shapes():
    from tasks import parity_snap_task
    t = parity_snap_task()
    assert t["patterns"].shape == (8, 3) and t["n_in"] == 3 and t["d"] == 0.6
    assert list(t["labels"]) == [1, -1, -1, 1, -1, 1, 1, -1]
    assert np.array_equal(t["patterns"], parity3_mech_task()["patterns"])      # same bit order as B
    assert t["target_pos"] == 0.0168 and t["target_neg"] == -0.0168
    assert t["net"].x0.shape == (9, 2)
    t2 = parity_snap_task(n_in=2)
    assert t2["patterns"].shape == (4, 2) and t2["d"] == 0.4 and list(t2["labels"]) == [1, -1, -1, 1]
    assert parity_snap_task(d=0.7)["d"] == 0.7


def _seed_row(valid=True, sep_oi=-0.01, sep_reset_best=None, sep_traj=None, n_reachable=None):
    return {"valid": valid, "sep_oi": sep_oi,
            "sep_reset_best": sep_oi if sep_reset_best is None else sep_reset_best,
            "sep_traj": sep_oi if sep_traj is None else sep_traj,
            "n_reachable": [1] * 8 if n_reachable is None else n_reachable}


def test_classify_c_seed_first_match():
    from tasks import classify_c_seed as c
    two = [1, 2, 2, 1, 2, 1, 1, 1]
    assert c(_seed_row(valid=False, sep_oi=float("nan"))) == "INVALID"
    assert c(_seed_row(sep_oi=0.0336)) == "PASS"
    assert c(_seed_row(sep_oi=0.003)) == "PASS"                                 # exactly 3x the floor
    assert c(_seed_row(sep_oi=-0.01, sep_reset_best=0.02, n_reachable=two)) == "RESET-ONLY"
    assert c(_seed_row(sep_oi=-0.01, sep_reset_best=-0.01, sep_traj=0.02, n_reachable=two)) == "HYSTERETIC"
    # a weak but single-valued result is not hysteresis (the reviewer's catch): MARGINAL or NONE
    assert c(_seed_row(sep_oi=0.002, sep_traj=0.002)) == "MARGINAL"
    assert c(_seed_row(sep_oi=0.0005, sep_traj=0.0005)) == "NONE"
    assert c(_seed_row(sep_oi=-0.01, sep_traj=0.02)) == "NONE"                  # one state per input: no history
    assert c(_seed_row(sep_oi=-0.01, sep_traj=0.002, n_reachable=two)) == "NONE"   # below the floor


def _cell(classes, offline_pass=False, offline_sat=False, audit=True, family="blank", pres="sequential",
          error=None):
    return [{"family": family, "presentation": pres, "seed": s, "cls": cl, "offline_pass": offline_pass,
             "offline_fail_saturated": offline_sat, "audit_physical": audit, "error": error}
            for s, cl in enumerate(classes)]


def test_verdict_c_branches():
    from tasks import verdict_c
    key = "blank|sequential"
    st = lambda rows: verdict_c(rows)[key]["status"]
    assert st(_cell(["PASS"] * 5)) == "PASS"
    assert st(_cell(["PASS"] * 5, audit=False)) == "AMBIGUOUS"                  # a PASS needs a physical audit
    assert st(_cell(["PASS"] * 4 + ["MARGINAL"])) == "AMBIGUOUS"
    assert st(_cell(["INVALID", "INVALID", "NONE", "NONE", "NONE"], offline_pass=True)) == "AMBIGUOUS"
    assert st(_cell(["HYSTERETIC", "RESET-ONLY", "HYSTERETIC", "NONE", "PASS"])) == "HYSTERETIC"
    assert st(_cell(["NONE"] * 5, offline_pass=True)) == "FORECLOSE-RULE"
    # an INVALID seed is never counted as a seed that failed to learn, but four valid NONE seeds suffice
    assert st(_cell(["INVALID"] + ["NONE"] * 4, offline_pass=True)) == "FORECLOSE-RULE"
    assert st(_cell(["NONE"] * 5, offline_sat=True)) == "UNREACHED-BY-DESCENT"
    assert st(_cell(["NONE"] * 5)) == "AMBIGUOUS"                               # negative control not saturated
    assert st(_cell(["NONE"] * 4 + ["MARGINAL"], offline_pass=True)) == "AMBIGUOUS"
    assert st(_cell(["NONE"] * 5, offline_pass=True, error="Traceback ...")) == "NO-VERDICT"
    assert st(_cell(["NONE"] * 3, offline_pass=True)) == "NO-VERDICT"           # fewer than four seeds
    assert st(_cell(["PASS"] * 4)) == "PASS"                                    # four remaining seeds (XOR stage)
    out = verdict_c(_cell(["PASS"] * 5) + _cell(["NONE"] * 5, offline_pass=True, family="over"))
    assert set(out) == {"blank|sequential", "over|sequential"}
    assert out["over|sequential"]["counts"]["NONE"] == 5 and out["over|sequential"]["n"] == 5


def test_verdict_c_majority_of_offline_controls():
    from tasks import verdict_c
    rows = _cell(["NONE"] * 5)
    for r, ok in zip(rows, [True, True, True, False, False]):
        r["offline_pass"] = ok
    assert verdict_c(rows)["blank|sequential"]["status"] == "FORECLOSE-RULE"    # 3 of 5
    for r, ok in zip(rows, [True, True, False, False, False]):
        r["offline_pass"] = ok
    assert verdict_c(rows)["blank|sequential"]["status"] == "AMBIGUOUS"         # 2 of 5
