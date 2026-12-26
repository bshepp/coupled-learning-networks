# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A scientific compute experiment, not a product. The thesis under test: a passive physical network can be
trained by a **local, physics-driven** rule where *the substrate's own physics computes the weight update* —
no global optimizer touches a weight. Two experiments probe this in two media (A = resistor/flow, B =
elastic/spring). Outcomes are pre-registered verdicts (PASS / FORECLOSE / AMBIGUOUS); **a clean FORECLOSE is a
valid, valued result** — the goal is the truth, not a PASS. Read `README.md` and the per-experiment specs in
`docs/superpowers/specs/` before changing experiment logic.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -q                                   # full suite (~145 tests, one module per source module, ~2 min idle; the Experiment C modules are the slow ones)
python -m pytest tests/test_coupled_learning.py -q    # one module
python -m pytest tests/test_coupled_learning.py::test_training_reduces_error   # one test
python experiment_a.py        # Experiment A driver: prints table, writes experiment_a_results.json
python experiment_b.py        # Experiment B driver: prints per-seed table, writes experiment_b_results.json (~1 min)
python experiment_b2.py       # Experiment B2: offline representability re-probe (scipy L-BFGS-B/DE), writes experiment_b2_results.json
python experiment_b0.py       # Experiment B0: mechanical allostery (local rule vs mech_ceiling + matched GD, d-map), ~26 min
python experiment_b0_noise.py # read-noise sweep (independent vs common-mode) on B0's amplify task, ~14 min
python experiment_b0_anneal.py # annealed read noise, clean vs constant vs annealed (noise-as-resource), ~6 min
python experiment_a2.py       # Experiment A2: beta-law on a heterogeneous net + Poiseuille headline, ~1 s
python experiment_b3.py       # Experiment B3: parity-3 vs deformation with multistability MEASURED (multi-start settle), ~2 min
python experiment_c.py --stage 0 --nproc 2   # Experiment C gates (references, starts, alignment at init), ~3 min
python experiment_c.py --stage 2 --recheck-ceiling --nproc 2   # the converged offline control alone, from every parity-3 start (~4 CPU-min)
python experiment_c.py --stage 2 --out results/experiment_c/stage2_rows.jsonl   # re-print the stored headline (cells present are not recomputed)
python infra/launch_study.py --stage 2 --run NAME --dry-run   # Experiment C on one AWS spot instance (stages 1-3; ~20 CPU-hours in all)
```

Stack: Python + numpy + scipy + pytest. No deep-learning framework — all "true" gradients are hand-written
adjoints. `*_results.json` are gitignored scratch outputs. Spring kernels are vectorized over bonds
(`edge_array`/`_bond_geometry` in `spring_network.py`) — keep new per-bond code vectorized; the FD gate
tests are the safety net.

## Architecture

**One shared two-phase loop, two pluggable substrates.** Every headline run is: *clamp inputs (free phase) →
relax to equilibrium → additionally clamp outputs a step `β` toward target (nudged phase) → relax → update
each weight from the LOCAL contrast between the two relaxed states → score against a pre-registered verdict.*
The constitutive law and equilibrium solver are swappable; the learning rule, audit, and verdict logic are
shared in spirit across both experiments.

Two parallel module families, distinguished by the `_mech` / `mechanical_` / `spring_` naming:

| Concern | Experiment A (scalar voltage) | Experiment B (vector displacement) |
|---|---|---|
| Equilibrium solve (the seam) | `solver.py` → `relax()` (batched Newton/Laplacian) | `mechanical_solver.py` → `relax_mech()` (damped Newton + line search) |
| Substrate / constitutive law | `network.py` (`Law`, resistor/Poiseuille, grid builder) | `spring_network.py` (energy/force/tangent-stiffness, smoothed asymmetry, triangulated lattice) |
| Two-phase local rule | `coupled_learning.py` | `mechanical_learning.py` |
| Offline-gradient control | `baselines.py` (linear adjoint) | `baselines.py` (implicit-function-theorem adjoint) |
| Driver + verdict emit | `experiment_a.py` | `experiment_b.py` |
| Representability re-probe (offline only) | — | `experiment_b2.py` + `parity_analysis.py` (Walsh parity purity, `verdict_b2`) |
| Friendly-task positive control | `experiment_a.py` (A), `experiment_a2.py` (β-law, Poiseuille) | `experiment_b0.py` (allostery; `verdict_b0`), `experiment_b0_noise.py` (H5; `verdict_b0_noise`), `experiment_b0_anneal.py` (`verdict_b0_anneal`) |
| Converged representability ceiling | — | `baselines.mech_ceiling` (L-BFGS-B + stability barrier) — use beside any plain-GD baseline |
| Minimum-finding through snaps (Experiment C) | — | `mechanical_solver.settle()` (LM-damped; `relax_mech` stays the raising Newton solver) |
| Multistability, measured | — | `experiment_b3.py` (`validate`: distinct minima per pattern, lowest-energy readout, min eigenvalue; `verdict_b3`) |
| Parity on a snap device, order-independent (Experiment C) | — | `snap_device.py` (device, references, starting families) → `device_protocol.py` (rest states, quasi-static `move`, `validate_device`) → `device_learning.py` (`train_mech_device`: one device state, inputs in sequence) → `experiment_c.py` (stages 0–3, `FROZEN`, `verdict_c`) |

Shared: `tasks.py` (task definitions, error/separation metrics, **`verdict()`, `verdict_b()`, … `verdict_c()`**) and
`audit.py` (the provenance hook). `tasks.py` and `baselines.py` each hold both A and B sections in one file.

### The audit invariant — do not break it

`audit.py` tags every weight change as `PHYSICS_LOCAL` or `OFFLINE_GRADIENT` (projected onto the commons'
two axes, gradient source × write mechanism; `summary()["is_physical"]` is the both-axes gate).
`experiment_b2.py` is **all** `OFFLINE_GRADIENT` by design — it is a representability probe, not a learning
run; its test asserts `all_offline`. The headline training functions
(`train`, `train_mech`) record `PHYSICS_LOCAL`; only the baseline controls (`gd_baseline`, `gd_baseline_mech`)
record `OFFLINE_GRADIENT`. **The smoke tests assert `audit_fraction_physics_local == 1.0`** — if you route any
offline gradient into the headline path, those tests fail *by design*, because that would falsify the thesis.
Keep the baseline's audit log separate from the headline run's.

### The gradient keystone

The local rule is only meaningful if it equals the true loss gradient as `β→0`. `baselines.py` computes the
exact adjoint gradient (hand-written, **cross-checked against finite differences** in the tests — keep that
check passing when touching `forces`/`tangent_stiffness`/`mech_adjoint_gradient`). `gradient_alignment()`
reports `sign_match`/`rho`/`cosine`; the verdict requires high alignment for a PASS. **Measure alignment at
init, not at convergence** (commons pattern `alignment-certification`: at a loss minimum both vectors → 0 and
ρ is meaningless — Experiment B's seed 0 read ρ 0.000 at the end and 1.000 at init).

## Conventions and gotchas

- **Flat module layout.** Source modules live at repo root and import each other by bare name (`from solver
  import relax`). `conftest.py` inserts the repo root on `sys.path` so this works under any pytest import mode —
  don't convert to a package or add `src/` without updating that.
- **One test module per source module.** New source module ⇒ new `tests/test_<module>.py`.
- **Pre-registration discipline.** Pass/fail thresholds live in `verdict()`/`verdict_b()` and are fixed ahead of
  the run. Smoke tests assert a *valid* verdict (one of the allowed statuses), **never a specific outcome** —
  the lone exception is `test_experiment_a.py` asserting regression PASSes (a friendly, representable task).
  Don't "fix" a test by making it assert the verdict you happened to get.
- **Crash-tolerance is intentional in Experiment B — but only AFTER the robust seam.** A Newton
  `RuntimeError` from `relax_mech` can be a cold-start artifact (2026-11-06: a unique, stable equilibrium
  that Newton could not reach from the reference geometry was being counted as buckling; this flipped B's
  headline from MULTISTABILITY-FORECLOSE to FORECLOSE-REPRESENTABILITY). `free_phase_mech` therefore
  warm-starts from the previous equilibrium and falls back to `settle()`; only a failure of `settle()` too is
  a genuine instability and is *counted* (jump rate), not masked. Catches stay narrowed to `RuntimeError` so
  real bugs surface. Never reintroduce a cold-start-only free phase.
- **Offline ceilings must be budget-saturated and scale-free** before a FORECLOSE is recorded off them
  (commons `foreclosure-can-be-a-budget-artifact`); B2 is the template (saturation trace + scale-free
  objective + second optimizer class).
- **A trained run's own readouts are basin-dependent once the lattice is multistable** (d ≳ 0.3 on the
  parity lattice: 2–5 minima per pattern). Validate any positive separation with `experiment_b3.validate`
  (multi-start `settle()`, lowest-energy minimum) before calling it a property of the lattice.
- **Measure stability, never infer it from crashes.** B0's first run read "amplification drives the lattice
  into buckling"; it was the cold-start artifact (see above). Under the corrected seam amplification learns
  cleanly for 6000 epochs while the measured margin (`min_eig_history`, the smallest tangent-stiffness
  eigenvalue of the free equilibria) drifts only 0.030 → 0.027. Always record the trajectory (`best_error`,
  `first_jump_epoch`, `jump_rate_tail`, `min_eig_history`, `rescues`), never the endpoint alone.
- **Compare the local rule to a matched-budget GD baseline (lr = η, same epochs) AND to the converged
  `mech_ceiling`**; plain GD at a fixed budget understated representability by 100× in B0's pilots.
- **Knife-edge solves near buckling are not bit-reproducible** across numpy builds (seed-1 baseline in B
  flips −5.9e-02 ↔ −inf with summation order). Don't chase such flips as bugs; record them.
- **A cold start is not a reset (Experiment C).** Applying an input to a snap device's as-built shape in one
  jump can land in a *folded* state (a bond reversed; the model has no contact). Every state comes from a
  rest state at neutral inputs plus quasi-static moves (`device_protocol`); the validator returns INVALID,
  never a separation, if a reachable state is folded. An INVALID seed is never counted as a failure to learn.
- **Order-independence is the PASS bar on a device that can be bistable.** `validate_device` reports the
  separation over *every* state each input can be found in (closure over all input-to-input moves). A run's
  own readouts are not evidence. One device, inputs in sequence, is the headline protocol; `train_mech`'s
  one-private-state-per-input is a comparison arm.
- **Never read saturation off `mech_ceiling`'s `converged`.** L-BFGS-B's tolerances are absolute below a loss
  of 1 (with targets of ±0.0168 the raw objective "converged" in 3 iterations without moving), and its
  CONVERGENCE message also appears at non-stationary points (stopped at error 0.96; one restart reached
  1e-5). For a negative control pass `scale_free=True` and `confirm_tol=0.01`, and judge it with
  `ceiling_saturated`. Both options default to off so no earlier number moves.
- **Experiment C is staged and frozen.** `experiment_c.FROZEN` is the tuned configuration, committed before
  the headline ran; do not edit it to re-run the headline. New runs use new seeds and a new stage or a
  dated amendment in the design. Its rows live in `results/experiment_c/` (committed: they need a cloud run).
- **Experiment C rows name their code.** `run_cells` stamps each new row with `code_version` (the commit,
  `+dirty` if any Python file differs); `infra/launch_study.py` refuses to launch code that is not exactly
  a commit (`--allow-dirty` overrides). Commit before launching. The driver's process pool is its own
  (`_run_pool`): a worker killed by the OS becomes an errored row, where `multiprocessing.Pool` would hang.
- **To show a default path is unchanged, run the old code beside the new.** Stored expected numbers are not
  portable near buckling (the same numpy gave 32 iterations on Windows and 40 on Linux).
  `tests/data/baselines_at_eb642de.py` is a frozen copy of the pre-Experiment-C `baselines.py` for exactly
  this; it is not project code. Never edit it or import it outside its test.
- **Observation vs interpretation stay separate.** Per-experiment `docs/superpowers/specs/*-findings.md` files
  split "Observed" (numbers) from "Interpretation" (claims). Match that when recording results.

## Portfolio context

Project `01` (flagship) of the `physical-learning-substrates` portfolio. The shared two-phase harness is
duplicated across both experiments here on purpose; canonical extraction into `00-shared-harness` has
**now happened** — `01`'s coupled-learning + elastic harness was promoted into `commons/` (Tier 1) via the
promotion-branch handoff (see "The commons"). Sibling projects (`02`–`05`) run on parallel tracks.

## The commons — read at session start

`00` (`../00-shared-harness/`, repo `physical-learning-commons`) is the portfolio's shared **commons**:
it harvests cross-project lessons and advertises what each project should adopt. **Two directions:**
*down*, `00` advertises (it publishes `BULLETIN.md` and you port what's recommended — a pull model; the one
thing it writes into this repo is this pointer); *up*, you contribute reusable work to the commons via the
**promotion-branch handoff** below (the old "never touch `00`" rule is lifted for this).

The commons may not be checked out beside this repo (it was not on 2026-11-05); it is public at
`https://github.com/bshepp/physical-learning-commons` — clone it read-only to `../00-shared-harness` first.

**At session start, read:**
- `../00-shared-harness/BULLETIN.md` — what's newly available + the **Recommended adoptions** (find this
  project's entry, incl. the `Hardware — 01` notes: the FPAA + compliant/directed-aging flow leads).
- `../00-shared-harness/synthesis/glossary.md` — shared vocabulary; use these terms.

**Check when relevant:** `../00-shared-harness/synthesis/verdict-registry.md` (portfolio scoreboard),
`lessons-ledger.md` (e.g. `audit-is-two-axis`, `nudge-strength-is-task-scaled`,
`idealized-pass-is-not-realistic-pass`), and `hardware-paths.md`.

**Contribute up (promotion-branch handoff):** with a reusable module or harvest-ready finding, stage it in
`../00-shared-harness/` on a branch `promote/01-<topic>` with a root `PROMOTION-01.md` handoff (generalize
code into the `commons/` stubs with attribution, or add lessons to `synthesis/`; flag provisional spots
`# RECONCILE(00-agent): …`). **Keep it local — don't push, don't touch `00`'s `master` or `BULLETIN.md`.**
The 00 agent reviews → merges (`--no-ff`) → advertises → deletes the branch. (A dated findings/DEVLOG doc
for `00` to harvest still works too.)
