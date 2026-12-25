# Experiment C Arm 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run Experiment C Arm 1: does the local two-phase rule learn parity-3 on a one-snap-unit spring device, with a readout that does not depend on input order?

**Architecture:** A fixed-geometry 9-node device (`snap_device.py`) is operated only by quasi-static moves (`device_protocol.py`), which also supplies the order-independence validator. A new trainer (`device_learning.py`) applies B's unchanged local update under sequential or per-input presentation. Offline controls live in `baselines.py`, verdict logic in `tasks.py`, and `experiment_c.py` runs the staged experiment across processes; heavy stages run on an AWS spot instance through `infra/`.

**Tech Stack:** Python, numpy, scipy, pytest, multiprocessing; AWS CLI (EC2 spot + S3) for stages 1–3.

**Spec:** `docs/superpowers/specs/2026-12-25-experiment-c-arm1-design.md` (read it first; section numbers below refer to it).

## Global Constraints

- Flat module layout, bare-name imports; one test module per source module.
- `train_mech`, `relax_mech`, `free_phase_mech` and every existing experiment's numbers must not change: new behaviour is behind new functions or opt-in parameters whose default is today's behaviour. The existing 79 tests pass unchanged.
- Headline training records `PHYSICS_LOCAL` only; controls record `OFFLINE_GRADIENT` in a separate `AuditLog`.
- Every relaxation in this experiment is `settle(..., floor_tol=1e-6)`. No state is ever obtained by a cold start with an input applied; states come from rest states at neutral inputs and quasi-static moves.
- Catches in science code are `except RuntimeError` only. The single broad catch allowed is at the process-pool boundary, where it records the traceback and marks the cell errored.
- Per-bond code stays vectorized. Stability is measured (eigenvalues), never inferred from a raise.
- Fixed numbers (spec §11): d = 0.6 (parity-3), 0.4 (XOR); targets ±0.0168; floor 1e-3; signal-to-floor ≥ 3; headline seeds 0–4; tuning seeds 100–102; jitter k × U[0.8, 1.25] then ℓ × U[0.99, 1.01] from `default_rng(seed)`; validator: 16 rest starts σ 0.05, 24 move steps, identity tolerance 1e-3, cap 40.
- Smoke tests assert a *valid* status, never a specific outcome.
- Commit after each task on branch `experiment-c`. Never push. Add files by name (`research_notes/` and `reports/` stay untracked).
- This machine's CPU is shared with other projects: run nothing heavier than the test suite and Stage 0 locally.

## Decisions this plan makes beyond the spec

- The trainer lives in a new module `device_learning.py`, not in `mechanical_learning.py` (spec §12): `device_protocol` imports `mechanical_learning`, so the reverse import would be circular. `mechanical_learning.py` is not edited at all.
- Stages 1–3 run on one AWS spot instance per stage, ported from `../02-memristive-crossbar/infra/` (the portfolio's house pattern: shared bucket, IAM profile, security group, hard watchdog, self-terminate). The spec's hour limits are read as CPU-hours.
- Rows are written to a JSONL file as each cell finishes, and a re-run skips finished cells, so a spot interruption loses nothing.
- Parameter trajectories are recorded every 50 epochs so that conserved combinations of the trainable parameters can be checked afterwards.
- First tuning grid: β in {0.02, 0.1} × η in {0.3, 1, 3, 10} (η_k = η_l = η), 2000 epochs, `n_ramp` 8. Later grids are chosen from its results and recorded.

## Review Focus

1. **A device with no usable rest state** (every start folds or raises): `validate_device` returns `valid=False` with a reason; it never raises `IndexError` and is never read as "does not separate".
2. **A reachable set that does not close** (cap of 40 hit): `closed=False`, class INVALID.
3. **A stiffness clipped to its bound makes the tangent singular mid-training:** the relaxation raises, the event is counted, that input's update is skipped, training continues.
4. **A worker process raises an unexpected exception:** the row carries the traceback, the driver exits non-zero, and no verdict is emitted for a (family, presentation) with an errored cell.
5. **A spot interruption mid-stage:** rows already written survive, and re-running the same command finishes only the missing cells.

---

### Task 1: `settle()` floor exit

**Files:**
- Modify: `mechanical_solver.py` (`settle`)
- Test: `tests/test_mechanical_solver.py`

**Interfaces:**
- Produces: `settle(net, k, l, clamp, x_init=None, max_iter=200, tol=1e-8, mu0=1e-3, mu_max=1e8, floor_tol=None) -> (x, info)`. With `floor_tol=None` behaviour and `info` keys are exactly today's. With a number: when no energy-decreasing step exists (or `max_iter` is reached) and `max|R| < floor_tol`, a point whose smallest free-block eigenvalue is > −1e-10 is returned with `info["floor_exit"] = True` (and `info["min_eig"]`); a saddle there gets the existing negative-curvature escape and the loop continues. Normal returns under a given `floor_tol` carry `info["floor_exit"] = False`.

- [ ] **Step 1: Write the failing tests** in `tests/test_mechanical_solver.py`

```python
def _stiff_device():
    from snap_device import snap_device, DeviceSpec   # Task 2; until then build the 9-node net inline
    return snap_device(DeviceSpec())

def test_settle_default_unchanged_keys():
    # on B's 4x4 lattice a default settle() returns no "floor_exit" key
    ...
    assert "floor_exit" not in info

def test_settle_floor_exit_returns_minimum_instead_of_raising():
    # sweep the common input on the reference device (stiffness contrast 100); with floor_tol=None at least one
    # of 400 warm-started solves raises "no energy-decreasing step"; with floor_tol=1e-6 none raises,
    # every returned point has max|force on free DOFs| < 1e-6 and min_eig > 0, and at least one has floor_exit True
    ...
```

Write the first test now; write the second after Task 2 exists (it needs the device) and run it then.

- [ ] **Step 2: Run** `python -m pytest tests/test_mechanical_solver.py -q` — the new default-keys test passes already (it pins today's behaviour); note it.
- [ ] **Step 3: Implement** the `floor_tol` branch in `settle` as specified above. Do not touch `relax_mech`.
- [ ] **Step 4: Run** `python -m pytest -q` — all existing tests pass.
- [ ] **Step 5: Commit** `feat(solver): opt-in floor exit for settle() -- stalls at the floating-point floor are not instabilities`

### Task 2: the device

**Files:**
- Create: `snap_device.py`
- Test: `tests/test_snap_device.py`

**Interfaces:**
- Produces:
  - `DeviceSpec(n_in=3, eps=0.10, kappa=1.0, bias=0.0, k_bar=1.0, k_g=1.0, k_in=10.0, Lb=4.0, off=0.4)` (frozen dataclass).
  - `snap_device(spec) -> (net: SpringNetwork, k: ndarray, l: ndarray)`. Node order `gL, gR, aL, aR, apex, sum, in_1..in_n`; bond order `barL, barR, gndL, gndR, driver, in_1..in_n`; geometry, pins, inputs and readout exactly as spec §6 (α = 1). `NODE = {"gL":0,"gR":1,"aL":2,"aR":3,"apex":4,"sum":5}`, `BOND = {"barL":0,"barR":1,"gndL":2,"gndR":3,"driver":4}`.
  - `REFERENCES: dict[str, tuple[DeviceSpec, float, dict]]` with the five rows of spec §6 (`REF-single`, `REF-bistable`, `NEG-hysteretic`, `NEG-blank`, `REF-xor`); the dict holds `sep_oi`, `n_reachable`, `n_rest` where the spec gives them.
  - `FAMILIES = {"blank": (0.00, 1.0), "over": (0.20, 1.0), "bistable": (0.10, 0.05)}` and `family_start(family, seed, n_in=3) -> (net, k0, l0)` applying the jitter in the order fixed in Global Constraints.

- [ ] **Step 1: Write the failing tests**

```python
def test_geometry_and_io():        # 9 nodes / 8 bonds for n_in=3; 8 / 7 for n_in=2; output_dof == dof(NODE["aL"], 1);
                                   # input_dofs are the input nodes' y; exactly 7 + n_in pinned DOFs; bar rest length 1 + eps
def test_summing_bonds_equalized():  # each input bond's k * sin^2(theta) == 10 to 1e-12
def test_forces_match_energy_fd():   # REF-single, random displaced state: forces vs central FD of energy, 1e-6
def test_family_start_is_seeded():   # same seed -> identical arrays; blank seed 0 has bar rest lengths within 1% of 1.0;
                                   # k0 / base k in [0.8, 1.25]; l0 / base l in [0.99, 1.01]
def test_reference_table_complete(): # the five names exist; REF-xor has n_in == 2 and bias == +0.2
```

- [ ] **Step 2: Run** `python -m pytest tests/test_snap_device.py -q` — FAIL (module missing).
- [ ] **Step 3: Implement** `snap_device.py`.
- [ ] **Step 4: Run** the module's tests, then the deferred Task 1 test — PASS.
- [ ] **Step 5: Commit** `feat: snap_device -- the one-snap-unit spring device, reference configurations, starting families`

### Task 3: operating protocol and validator

**Files:**
- Create: `device_protocol.py`
- Test: `tests/test_device_protocol.py`

**Interfaces:**
- Consumes: `settle(..., floor_tol=)`; `mechanical_learning._input_clamp`, `readout`; `tasks.two_sided_separation`; `snap_device`.
- Produces:
  - `FLOOR_TOL = 1e-6`; `relax(net, k, l, clamp, x_init) -> (x, info)`.
  - `is_folded(net, x) -> bool` (any bond vector · its as-built vector ≤ 0).
  - `rest_states(net, k, l, n_starts=16, scale=0.05, tol=1e-3, seed=0) -> list[ndarray]` (unfolded minima at neutral inputs; starts that raise are skipped; may be empty).
  - `move(net, k, l, x, p_from, p_to, d, steps=24) -> ndarray`.
  - `reachable_states(net, k, l, patterns, d, steps=24, tol=1e-3, cap=40) -> (states: list[list[ndarray]], closed: bool)`.
  - `canonical_states(net, k, l, patterns, d, steps=24) -> list[ndarray]` (lowest-energy rest state moved to each input; raises `RuntimeError` if there is no rest state).
  - `validate_device(net, k, l, patterns, labels, d, floor=1e-3, steps=24) -> dict` with keys `valid, reason, closed, n_folded, n_rest, n_reachable, sep_oi, snr_oi, sep_reset_best, min_eig, readouts` (`readouts`: per input, the list of reachable readouts). Any `RuntimeError` inside, an empty rest-state list, an unclosed set or a folded reachable state gives `valid=False` with `reason` set and the separations `nan`.
  - `multistart_minima(net, k, l, patterns, d, n_starts=12, scale=0.1, etol=1e-6, seed=0) -> list[dict]` (`n_minima`, `n_folded` per input).
  - `loop_width(net, k, l, amp=1.0, steps=200) -> float` (common-mode sweep, d = 1).
  - `parameter_tolerance(net, k, l, patterns, labels, d, sigmas=(0.001, 0.003, 0.01, 0.03, 0.1), copies=10, seed=0) -> dict` (`fraction` per σ, `tolerance` = largest σ with fraction ≥ 0.9, else 0.0).

- [ ] **Step 1: Write the failing tests** (these are Stage 0 gates 1 and 2)

```python
import pytest
def _v(name): ...   # build REFERENCES[name], patterns = all +/-1 inputs, labels = product, run validate_device

def test_ref_single():     v = _v("REF-single");   assert v["valid"] and v["sep_oi"] == pytest.approx(0.0336, rel=0.10) and v["n_reachable"] == [1]*8 and v["n_rest"] == 1 and v["n_folded"] == 0 and v["min_eig"] > 0
def test_ref_bistable():   v = _v("REF-bistable"); assert v["sep_oi"] == pytest.approx(0.0208, rel=0.10) and v["n_reachable"] == [1]*8 and v["n_rest"] == 2
def test_neg_hysteretic(): v = _v("NEG-hysteretic"); assert v["valid"] and v["sep_oi"] < 0 and sorted(v["n_reachable"]) == [1, 1, 2, 2, 2, 2, 2, 2] and v["sep_reset_best"] != pytest.approx(v["sep_oi"])
def test_neg_blank():      v = _v("NEG-blank");    assert v["sep_oi"] == pytest.approx(-0.0067, rel=0.10) and v["n_reachable"] == [1]*8
def test_ref_xor():        v = _v("REF-xor");      assert v["sep_oi"] == pytest.approx(0.0336, rel=0.10) and positive-class readouts > 0 > negative-class readouts
def test_loop_width():     # kappa 0.05 -> approx(0.76, rel=0.10); kappa 0.25 -> < 1e-3
def test_cold_start_state_is_flagged_folded():
    # settle from net.x0 with the all-up input applied (the thing the protocol forbids): is_folded(...) is True
def test_no_rest_state_is_invalid_not_a_crash():      # Review Focus 1: monkeypatch rest_states -> []; valid False, reason mentions rest state
def test_unclosed_set_is_invalid():                   # Review Focus 2: cap=1 on NEG-hysteretic -> closed False, valid False
def test_family_starts_do_not_separate():             # seed 0 of blank / over / bistable: sep_oi < 0; blank & over n_reachable all 1; bistable max 2
```

- [ ] **Step 2: Run** `python -m pytest tests/test_device_protocol.py -q` — FAIL (module missing).
- [ ] **Step 3: Implement** `device_protocol.py`. The closure: seed with every rest state moved from neutral to every input, then a LIFO frontier applying every input-to-input move; a state is new if some coordinate differs by more than `tol` from every stored state of that input.
- [ ] **Step 4: Run** the tests — PASS. **If a reference value is outside 10 % or a state count differs, stop: the pilot or the port is wrong (spec §14).**
- [ ] **Step 5: Commit** `feat: device_protocol -- quasi-static operation and the order-independence validator (reproduces the 2026-12-25 pilot)`

### Task 4: task and verdicts

**Files:**
- Modify: `tasks.py` (append a section)
- Test: `tests/test_tasks_mech.py`

**Interfaces:**
- Produces:
  - `parity_snap_task(n_in=3, d=None, target=0.0168) -> dict` with keys `net, patterns, labels, d, target_pos, target_neg, n_in` (d defaults to 0.6 for n_in = 3 and 0.4 for n_in = 2; labels = product of the ±1 bits; patterns in the bit order of `parity3_mech_task`).
  - `classify_c_seed(row, floor=1e-3, k=3.0) -> str` over row keys `valid, sep_oi, sep_reset_best, sep_traj, n_reachable`: first match of INVALID / PASS / RESET-ONLY / HYSTERETIC / MARGINAL / NONE exactly as spec §10.
  - `verdict_c(rows) -> dict` keyed `"family|presentation"`, rows carrying `family, presentation, cls, offline_pass, offline_fail_saturated, audit_physical, error`. Per key, with n rows and majority = n // 2 + 1: `NO-VERDICT` if n < 4 or any row has `error`; else first match of PASS (all PASS and all `audit_physical`), AMBIGUOUS (≥ 2 INVALID), HYSTERETIC (≥ majority RESET-ONLY or HYSTERETIC), FORECLOSE-RULE (≥ 4 valid seeds, every valid seed NONE, `offline_pass` on ≥ majority), UNREACHED-BY-DESCENT (≥ 4 valid seeds, every valid seed NONE, `offline_fail_saturated` on every row), AMBIGUOUS. Each value: `status`, `n`, and the count of each class.

- [ ] **Step 1: Write the failing tests:** one synthetic-row test per class of `classify_c_seed` (including: weak single-valued result `sep_oi = sep_traj = 0.002`, `n_reachable` all 1 → MARGINAL, not HYSTERETIC; and `sep_oi = 0.0005` → NONE) and per branch of `verdict_c` (including: one INVALID + four NONE + offline passes → FORECLOSE-RULE; two INVALID → AMBIGUOUS; an unsaturated negative control → AMBIGUOUS; a row with `error` → NO-VERDICT; four remaining seeds all PASS → PASS). `test_parity_snap_task_shapes`: 8 patterns × 3, labels `[1,-1,-1,1,-1,1,1,-1]`, targets ±0.0168, d 0.6; n_in = 2 gives 4 patterns and d 0.4.
- [ ] **Step 2: Run** `python -m pytest tests/test_tasks_mech.py -q` — new tests FAIL.
- [ ] **Step 3: Implement** the three functions.
- [ ] **Step 4: Run** `python -m pytest -q` — PASS.
- [ ] **Step 5: Commit** `feat(tasks): snap-device parity task and the pre-registered verdict_c`

### Task 5: the trainer

**Files:**
- Create: `device_learning.py`
- Test: `tests/test_device_learning.py`

**Interfaces:**
- Consumes: `device_protocol.relax / move / rest_states / canonical_states / is_folded`; `mechanical_learning.local_update_mech`, `readout`, `_input_clamp`, `task_targets`; `mechanical_solver.basin_jump`; `baselines.mech_readout_adjoint`, `gradient_alignment`.
- Produces:
  - `train_mech_device(task, k0, l0, beta, eta_k, eta_l, epochs, presentation="sequential", n_ramp=8, order_seed=0, k_min=1e-2, k_max=1e2, l_min=0.1, l_max=5.0, audit=None, record_every=50) -> dict` with keys `k, l, readouts, sep_history, error_history, final_error, best_error, min_eig_history, jump_rate, instability_events, floor_exits, folded_events, param_history, final_states`. Sequential presentation is the pseudocode of spec §8 (start from `rest_states(...)[0]`; a seeded permutation per epoch from `default_rng(order_seed)`; nudge, update, release, then re-relax under the new parameters). `presentation="per_input"` keeps one private state per input, initialised by a move from the rest state, warm-started each epoch, with no release step (the `train_mech` semantics). A `RuntimeError` from any relaxation for an input counts one instability event, skips that input's update and leaves the state where it was. `param_history` is a list of `(epoch, k.copy(), l.copy())` every `record_every` epochs plus the last.
  - `init_alignment(task, k, l, beta=0.002) -> dict`: at `canonical_states`, the mean local update (η = 1) against −∇L from `mech_readout_adjoint` with dL/dr = (r − t)/P; returns `gradient_alignment`'s dict.

- [ ] **Step 1: Write the failing tests**

```python
def test_audit_is_physics_local():       # 3 epochs on blank seed 0: AuditLog summary fraction_physics_local == 1.0 and is_physical
def test_matches_train_mech_on_B_lattice():
    # Stage 0 gate 5: parity3_mech_task(4, 4, d=0.1, seed=0), B's init, beta 0.01, eta 1, 50 epochs:
    # train_mech_device(presentation="per_input") vs train_mech: max relative difference in k and in l < 1e-5
def test_alignment_at_init():            # Stage 0 gate 4 on seed 0: blank and over give sign_match_significant >= 0.95 and rho >= 0.9
def test_error_decreases_from_over():    # 40 epochs, beta 0.1, eta 1 on over seed 0: error_history[-1] < error_history[0]
def test_order_seed_reproducible():      # same order_seed -> identical k; different order_seed -> same shapes, finite
def test_instability_is_counted_not_raised():   # Review Focus 3: k_min = k_max = 1e-12 on the driver bond's slot via bounds that
                                         # force a singular tangent -> no exception, instability_events > 0, arrays finite
def test_param_history_recorded():       # epochs 120, record_every 50 -> epochs [0, 50, 100, 119]
```

- [ ] **Step 2: Run** `python -m pytest tests/test_device_learning.py -q` — FAIL (module missing).
- [ ] **Step 3: Implement** `device_learning.py`. No function in this module may import or call an adjoint except `init_alignment`, which never updates a weight.
- [ ] **Step 4: Run** the tests — PASS.
- [ ] **Step 5: Commit** `feat: device_learning -- B's local rule under single-device sequential presentation (and per-input, for comparison)`

### Task 6: offline controls

**Files:**
- Modify: `baselines.py`
- Test: `tests/test_baselines_mech.py`

**Interfaces:**
- Produces:
  - `gd_baseline_device(task, k0, l0, epochs, lr, n_ramp=8, order_seed=0, k_min=1e-2, k_max=1e2, l_min=0.1, l_max=5.0, audit=None) -> dict` (`k, l, error_history, final_error, instability_events`): the sequential loop without a nudge; per epoch the update is −lr × `mech_readout_adjoint(..., (r − t)/P, xs=free states)`; records `OFFLINE_GRADIENT`.
  - `mech_ceiling(..., free_states=None)`: when given, `free_states(net, k, l, patterns, d) -> list[x]` replaces the internal cold-start equilibria in the objective and in the final readouts. Default `None` is today's code path. The return dict gains `loss_trace` (best loss so far after each objective evaluation).
  - `ceiling_saturated(result, tol=0.02) -> bool`: `result["converged"]`, or the best loss at the end is within `tol` (relative) of the best loss at half the evaluations.

- [ ] **Step 1: Write the failing tests**

```python
def test_adjoint_matches_fd_on_device():     # Stage 0 gate 3: REF-single, canonical_states, loss 0.5*mean((r-t)^2):
                                             # mech_readout_adjoint(xs=...) vs central FD in k and in l (step 1e-6), rel 1e-4
def test_gd_baseline_device_reduces_error_and_is_offline():   # over seed 0, 40 epochs, lr 1: error falls; audit fraction_physics_local == 0.0
def test_mech_ceiling_hook_default_unchanged():               # on allostery_mech_task the result without the argument equals the
                                                              # result with free_states=None to 1e-12 (and existing tests still pass)
def test_mech_ceiling_with_hook_runs_on_device():             # over seed 0, maxiter 30, free_states=canonical_states: finite final_error,
                                                              # len(loss_trace) > 0, non-increasing
def test_ceiling_saturated():                                 # synthetic traces: flat -> True; halving -> False; converged=True -> True
```

- [ ] **Step 2: Run** `python -m pytest tests/test_baselines_mech.py -q` — new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `python -m pytest -q` — PASS.
- [ ] **Step 5: Commit** `feat(baselines): matched-budget descent under the sequential protocol; equilibrium hook and saturation trace for mech_ceiling`

### Task 7: the driver

**Files:**
- Create: `experiment_c.py`
- Test: `tests/test_experiment_c.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `FROZEN: dict | None` (module constant; `None` until Stage 1 is decided; keys `beta, eta_k, eta_l, epochs, n_ramp`).
  - `run_cell(spec: dict) -> dict`: one picklable job. `spec["kind"]` is `"train"` (family, presentation, seed, n_in, hyper-parameters → trains, validates, classifies; for passing runs adds `parameter_tolerance` and `multistart_minima`), `"control"` (family, seed, n_in → matched descent and converged descent, each validated; returns `offline_pass`, `offline_fail_saturated`), `"start"` (validates an untrained start and its `init_alignment`) or `"reference"` (validates a `REFERENCES` entry). Every row echoes its spec and carries `elapsed_s`.
  - `run_cells(specs, nproc, out_path) -> list[dict]`: appends each finished row to `out_path` (JSONL), skips specs whose key is already there, uses the `fork` start method off Windows and `spawn` on it; a worker exception becomes a row with `error` = traceback.
  - `stage0() / stage1(configs) / stage2() / stage3()` build the spec lists of spec §10; `summarize(rows) -> dict` joins train and control rows and calls `verdict_c`.
  - CLI: `python experiment_c.py --stage {0,1,2,3} [--nproc N] [--out PATH] [--configs FILE] [--quick]`. Exit status 1 if any row has `error` or a Stage 0 gate fails. `--quick` shrinks to one family, one seed, 3 epochs (for tests).

- [ ] **Step 1: Write the failing tests**

```python
def test_smoke_valid_statuses():          # stage 2 --quick, nproc 1: every status in the allowed set (incl. NO-VERDICT), audit fraction 1.0
def test_jsonl_resume():                  # Review Focus 5: run 2 of 4 quick cells, then all 4 against the same file -> 4 rows, the first 2 not recomputed
def test_worker_error_is_recorded():      # Review Focus 4: a spec with kind "boom" -> row with "error", summarize gives NO-VERDICT for its key,
                                          # main() returns 1
def test_stage2_requires_frozen_config(): # with FROZEN None and no --quick, stage2() raises RuntimeError("no frozen configuration")
def test_stage_specs_counts():            # stage1 with 2 configs -> 2*3*3 train specs; stage2 -> 30 train + 15 control specs
```

- [ ] **Step 2: Run** `python -m pytest tests/test_experiment_c.py -q` — FAIL (module missing).
- [ ] **Step 3: Implement** `experiment_c.py`. Stage 0 covers spec §10 gates 1, 2, 4, 6 over all eight seeds (gates 3, 5, 7 are the unit tests). Stage 1 selection (most PASS cells; ties by lower median final error, then fewer epochs) is a printed ranking; the choice is made by editing `FROZEN`.
- [ ] **Step 4: Run** `python -m pytest -q` — PASS.
- [ ] **Step 5: Commit** `feat: experiment_c -- staged, multi-process driver for Experiment C Arm 1`

### Task 8: cloud launcher

**Files:**
- Create: `infra/launch_study.py`, `infra/userdata.sh`
- Test: `tests/test_infra.py`

**Interfaces:**
- Produces: `python infra/launch_study.py --upload` (copies `MODULES` to `s3://3body-compute-290318/coupled-learning-networks/code/`), `--dry-run`, `--stage N [--configs FILE] [--on-demand] [--hours H]`. Ported from `../02-memristive-crossbar/infra/` with: instance `c6i.8xlarge`; job tag `coupled-learning-experiment-c-stageN`; userdata templated with the stage, the configs file name and the watchdog hours (default 2); BLAS threads pinned to 1; `python3 experiment_c.py --stage N --nproc $(nproc --all) --out rows.jsonl`; the JSONL and the log streamed to `s3://…/coupled-learning-networks/out/stageN/` every 30 s and on exit; self-terminate on exit.

- [ ] **Step 1: Write the failing tests:** `test_modules_cover_import_closure` (walk `experiment_c.py`'s imports of repo-local modules transitively with `ast`; assert the set ⊆ `MODULES`); `test_dry_run_launches_nothing` (`--dry-run --stage 1` exits 0, prints "DRY RUN", calls no `aws`); `test_userdata_has_watchdog_and_terminate` (rendered userdata contains `shutdown -h` twice and `--stage 1`).
- [ ] **Step 2: Run** `python -m pytest tests/test_infra.py -q` — FAIL.
- [ ] **Step 3: Implement.** Confirm the shared resources exist first: `aws sts get-caller-identity`; `aws s3 ls s3://3body-compute-290318/`; `aws ec2 describe-security-groups --group-ids sg-01db2d9932427a00a`; `aws iam get-instance-profile --instance-profile-name 3body-profile`.
- [ ] **Step 4: Run** `python -m pytest -q` — PASS.
- [ ] **Step 5: Commit** `feat(infra): AWS spot launcher for Experiment C stages (house pattern, ported from 02)`

### Task 9: run the experiment

- [ ] **Step 1: Stage 0, locally:** `python experiment_c.py --stage 0 --nproc 2 --out experiment_c_stage0_results.jsonl`. Every gate must pass. A failure ends the experiment as a harness problem: record it and stop.
- [ ] **Step 2: Stage 1, on AWS:** write `stage1_configs_a.json` (the first grid), `python infra/launch_study.py --upload`, `--stage 1 --configs stage1_configs_a.json`. Watch `s3://…/out/stage1/`; confirm the instance terminated (`aws ec2 describe-instances --filters Name=tag:Name,Values=coupled-learning-experiment-c-stage1 --query "Reservations[].Instances[].State.Name"`). Download the rows; rank. Run further grids only if the ranking shows the best cell at an edge of the grid; keep every grid's rows.
- [ ] **Step 3: Agreement check for `n_ramp`** (spec §8): on every tuning cell of the chosen configuration, repeating the final epoch's moves with 24 steps reproduces the same states to 1e-3. Raise `n_ramp` and re-run if not.
- [ ] **Step 4: Freeze.** Set `FROZEN` in `experiment_c.py`; commit `chore(c): freeze the Stage 1 configuration before the headline`. Record the commit hash.
- [ ] **Step 5: Stage 2, on AWS**, once. Confirm termination. Download rows; `python experiment_c.py --stage 2 --out <rows> ` re-run locally only summarizes (all cells present).
- [ ] **Step 6: Stage 3** only if a sequential-presentation family verdict is PASS.
- [ ] **Step 7:** If the cloud path fails twice for reasons unrelated to the experiment, fall back to local runs with `--nproc 3` at below-normal process priority, and say so in the findings.

### Task 10: record

**Files:**
- Create: `docs/superpowers/specs/2026-12-26-experiment-c-findings.md`
- Modify: `README.md` (status row, paragraph, structure table, run commands), `CLAUDE.md` (commands, architecture table, a gotcha for "a cold start is not a reset"), `docs/superpowers/specs/2026-11-05-project-status-and-roadmap.md` (item 4), `docs/superpowers/specs/2026-12-25-experiment-c-arm1-design.md` (a dated "Amendments" section: the module change, the cloud runs, and vocabulary and citations from the literature report).

- [ ] **Step 1: Findings**, Observed and Interpretation kept apart: the Stage 0 table against the pilot; every Stage 1 configuration tried and the frozen commit; the Stage 2 map (per seed: class, the three separations, reachable states, rest states, eigenvalue, instability and floor counts, what the trained device is — final ε, κ, bias); controls with saturation; tolerance curves for passing runs; conserved-combination check from `param_history`; the proposed wording on B's scope, marked as awaiting the owner.
- [ ] **Step 2:** Update the other documents. Do not edit B's findings or the README's B paragraph beyond pointing to the proposal.
- [ ] **Step 3:** `python -m pytest -q` — PASS. Commit `docs: Experiment C Arm 1 findings; README/CLAUDE/roadmap updated`.
- [ ] **Step 4:** One fresh reviewer over the whole branch diff (`git diff master...experiment-c`), told the design and the pre-registration rules; fix what it finds; commit.
