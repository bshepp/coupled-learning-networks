# DEVLOG

Dated, harvest-discoverable notes for the commons (`../00-shared-harness`). Newest first.

## 2026-12-25 — Experiment C, Arm 1: parity-3 learned on a one-snap-unit spring device (branch `experiment-c`; pushed, not merged)

Findings: `docs/superpowers/specs/2026-12-25-experiment-c-arm1-findings.md`. Design (with amendments A1–A11):
`2026-12-25-experiment-c-arm1-design.md`. Rows: `results/experiment_c/`. Literature review:
`reports/Physical learning literature since 2023.md`. **The owner has not yet signed off the design or the
verdict tables; treat the verdicts as provisional until they do.**

For the verdict registry (provisional):
- parity-3, one device, inputs in sequence, order-independent readout: **PASS** from blank and from
  over-compressed starts (5/5 seeds each, sep_oi +0.030 to +0.034, 100 % physics-local); **AMBIGUOUS** from a
  bistable soft-driver start (3/5). XOR (secondary): PASS / PASS / AMBIGUOUS (1/5).
- Consequence for `expressivity-multistability-pincer`: B's foreclosure is a statement about the 4×4
  triangulated lattice under the optimizers tried, not about passive spring media: the snap device
  separates parity-3 with one equilibrium per input at d = 0.134 (by construction; learning was shown at
  d = 0.6 only). Proposed rewording is in the findings (Interpretation 7), awaiting the owner.

Harvest-ready lessons (each has its evidence in the findings):
- **A cold start is not a reset.** Applying an input to a snap device's as-built shape in one jump can land
  in a folded state the model cannot vouch for. Operate from a rest state by quasi-static moves. Same class
  of artifact as the November cold-start Newton failures.
- **Order-independence needs its own validator.** For a trained device that may be bistable, compute every
  state each input can be found in (closure over all input-to-input moves from every rest state) and report
  the separation over all of them. A run's own readouts and a lowest-energy readout both answer a
  different question. This is the hysteron literature's transition-graph test applied to a trained device.
- **An optimizer's "converged" is not evidence of saturation — twice over.** L-BFGS-B's tolerances are
  absolute below a loss of 1: with targets of ±0.0168 the converged control reported convergence after 3
  iterations without moving. With the objective made scale-free it still printed CONVERGENCE at a
  non-stationary point (task error 0.96; one restart from there reached 1e-5). Extends
  `foreclosure-can-be-a-budget-artifact`: scale-free objective AND restart from the best point until a
  restart stops improving; never read the message. The second half was found by an independent review
  after the headline, not by the author.
- **A trivial decoupling solution can sit downhill of a multistable start.** From a soft-driver start,
  softening the driver further disconnects the nonlinear element and cuts the error to the output-zero
  level. That is the true gradient direction, so every descent method is exposed to it; which runs escape
  depended on seed, step size and presentation.
- **A large step size can hide inside a PASS.** The tuning rule (most passing cells, then lowest error)
  picked η = 2, where even the easy starts pass through error transients of 15–450× before settling; at
  η ≤ 1 the same starts learn monotonically. Record peak error along the trajectory, not just the end.
- **"Default path unchanged" is a claim to test against the old code, not against stored numbers.** A test
  that pinned the control's iteration counts passed on Windows and failed on Linux with the same numpy and
  scipy (32 against 40 iterations on a near-buckling case). The test that holds everywhere runs a frozen
  copy of the old function beside the new one in the same process and asks for bit equality.
- **A process pool that loses a worker must say so.** `multiprocessing.Pool` waits for ever for a cell
  whose worker was killed. On a paid instance that is hours of nothing until the watchdog. One pipe per
  worker lets the parent know which cell a dead process held and record it as errored.
- **Sequential presentation is free when the device is single-valued.** One device shown inputs in random
  order and one private copy per input end at the same parameters to 1e-5.
- **The rule's name.** Clamping the output a fraction β toward the target is coupled learning; "equals the
  gradient as β → 0" is an equilibrium-propagation theorem. Alignment is measured here, not assumed.

Reusable code, not yet promoted: `device_protocol.py` (rest states, quasi-static moves, the validator),
`device_learning.py` (single-device sequential trainer), `settle(floor_tol=…)`, `mech_ceiling(free_states=…,
scale_free=…, confirm_tol=…)`, `ceiling_saturated`, `infra/` (staged spot launcher with JSONL resume),
`experiment_c._run_pool` (a pool that survives a killed worker) and `code_version` (rows stamped with
their commit).

## 2026-06-20 — coupled-learning + elastic harness promoted to the commons

*(Note, 2026-12-25: this promotion has since been merged by the `00` agent; "staged for review" below
describes the state on the day.)*

The validated `01` harness was promoted into `00`'s `commons/` on the **local** branch
`promote/01-coupled-learning` (in the `00-shared-harness` repo; not pushed), staged for the resident
`00` agent to review before merging to `master`.

- **Tier 1 (canonical):** `constitutive.py`, `network.py`, `solver.py`, `coupled_learning.py`, plus the
  new elastic trio `spring_network.py` / `mechanical_solver.py` / `mechanical_learning.py`. Both
  keystones reproduce on the generalized commons harness — scalar coupled-learning ρ=0.999997 and
  mechanical ρ=1.0000 (sign-match 1.0 at β=0.002), audit 100% physics-local.
- **Tier 2 (provisional, flagged for the 00 agent):** `tasks.py`, `baselines.py`, `audit.py` — promoted
  only to make the keystone testable; reconcile against self-assembly (two-sided separation), `02`
  (two-ceiling baselines), and `04` (two-axis audit) respectively. `harness.py` deferred.
- A latent seam bug was found and fixed in-sweep: the coupled-learning update must read the edge-energy
  weight-gradient `(∂g/∂w)·dv²`, not the dissipated power `w·dv²` (added `constitutive.edge_energy_grad`).

Full handoff: `../00-shared-harness/PROMOTION-01.md` (+ the spec/plan under
`../00-shared-harness/docs/superpowers/`). This repo (`01`) is otherwise unchanged.
