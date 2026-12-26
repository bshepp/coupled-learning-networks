# Design — Experiment C, Arm 1: learning parity-3 on a snap-unit spring device, order-independently

**Date:** 2026-12-25
**Status:** DESIGN — awaiting owner approval. Not planned, not implemented.
**Project:** `coupled-learning-networks` (portfolio `01`).
**Supersedes, for Arm 1 only:** sections 1, 2, 4 and 5 of `2026-11-06-experiment-c-design.md`. That draft's
section 3 (Arm 2, the fast/slow medium) and its section 6 record of the 2026-11-06 / 11-08 pilots stand.

> **Observed** = measured; **Interpretation** = judgement. The two are kept apart below, as in the findings docs.

---

## 1. Why this experiment

What the project has established about parity-3 on the elastic medium:

- **B / B2:** on the 4×4 triangulated lattice at small deformation, no offline optimum separates parity-3
  (42 of 42 negative, budget-saturated, scale-free objective, two optimizer classes).
- **B3:** at deformation d ≥ 0.3 the same lattice has 2–5 energy minima per input. The local rule's own
  readouts separate parity-3 there (3 of 3 seeds at d = 0.5), but only in the wells its warm-started
  trajectory happened to occupy; at each input's lowest-energy minimum the separation is negative. That is
  well selection by history, not a property of the lattice.
- **Pilot of 2026-11-08:** on a 4-node snap device the two-phase rule learned a bistable switch by folding
  the wrong well away, with alignment ρ ≈ 1 in both wells and ≈ 0.5 near the fold.

Two claims the earlier draft's section 1 leaned on were withdrawn on 2026-11-06 and must not be cited:
"every optimum is pinned on the buckling boundary / the parity-increasing direction is the buckling
direction" (B2 addendum) and "learning walks the lattice into buckling" (B0 rewrite). Both were the
cold-start solver artifact.

**The question.** Starting from an elastic device that does not compute parity-3, can the local two-phase
rule reach a configuration that does — one where the readout depends on the present input and not on what
the device did before?

## 2. Pilot of 2026-12-25 — Observed

A scratch probe, run outside the repo and not committed. It uses the repo's own kernels (`spring_network`,
`mechanical_solver.settle`), symmetric bonds (α = 1), and B's input/output convention (inputs are node
displacements ±d, the readout is one node's displacement). The device is the one specified in section 6.

**One snap unit, hysteresis vs driver stiffness κ** (bars k = 1, rest length 1.1 on half-span 1, so the
truss's most negative stiffness is −0.2): loop width in apex height 0.76 / 0.61 / 0.45 / 0.29 at
κ = 0.05 / 0.10 / 0.15 / 0.19, and 0.00 at κ = 0.25, 0.5, 1.0. A stiff driver makes the unit single-valued.

**Parity-3 on the one-unit device** (9 nodes, 8 bonds). `sep_oi` is the order-independent two-sided
separation defined in section 7.

| configuration | d | sep_oi | reachable states per input | rest states | multi-start minima per input | min eigenvalue |
|---|---|---|---|---|---|---|
| ε = 0.10, κ = 1.0 (single-valued) | 0.60 | **+0.0336** | 1 each | 1 | 1 each | +0.80 |
| ε = 0.10, κ = 0.3 | 0.65 | **+0.0294** | 1 each | 1 | 2 for one input, else 1 | +0.40 |
| ε = 0.10, κ = 0.15 (bistable) | 0.70 | **+0.0208** | 1 each | 2 | 2 for one input, else 1 | +0.33 |
| ε = 0.10, κ = 0.10 (bistable) | 0.70 | **+0.0161** | 1 each | 2 | 2 for one input, else 1 | +0.31 |
| ε = 0.10, κ = 0.05 (bistable) | 0.60 | −0.0109 | 2 for six inputs | 2 | — | — |
| ε = 0.00, κ = 1.0 (no pre-compression) | 0.60 | −0.0067 | 1 each | 1 | — | — |

(ε is the bars' pre-compression: rest length 1 + ε on a half-span of 1.)

**Pre-compression scan** at κ = 1, d = 0.6: sep_oi = −0.021 / −0.0067 / 0.0000 / +0.0074 / +0.0154 /
+0.0241 / +0.0336 / +0.0091 / −0.0194 at ε = −0.05 / 0 / 0.02 / 0.04 / 0.06 / 0.08 / 0.10 / 0.15 / 0.20.

**Scale.** With the driver and ground stiffness set to 5× the truss's negative stiffness, the best sep_oi is
+0.0336 at d = 0.60 (ε = 0.10), +0.0153 at d = 0.268 (ε = 0.02), +0.0077 at d = 0.134 (ε = 0.005): sep/d =
0.056–0.057 at every scale, one equilibrium per input, min eigenvalue +0.80 / +0.18 / +0.047.

**XOR.** On the one-unit device with two inputs, XOR needs a bias (the truss's force curve is odd, XOR is
even in the input sum): at d = 0.4 a driver rest length of 0.8 or of 1.2 gives sep_oi +0.0336, one state
per input, unique minima, class levels ±0.0168. The two biases give opposite polarities; with the repo's
labels (the product of the ±1 bits) the positive class reads high at rest length 1.2. On a second hand-built device with two bistable units used as threshold elements and a
difference-taking readout node (inputs summed by an idealised rigid bar), sep_oi = +0.0070 / +0.0077 /
+0.0082 at d = 0.3 / 0.6 / 0.9, one state per input.

**Cold start.** Settling from the as-built shape with the all-up input applied lands in a state whose
driver bond has reversed direction (the apex has passed through the summing node; energy 0.035 against
0.0008 for the ordinary state). Random multi-start finds the same state; it is the "2" in the multi-start
column. Across every quasi-static closure in the probe, no such state was met (0 of ~50,000 solves).

**Solver.** `settle()` raised "no energy-decreasing step found" on 42 of 1,595 calls on the first row's
device and about 2,000 times over the probe. Every one converged when retried at a force tolerance of
1e-6. One solve costs 0.62 ms.

**Candidate starting devices** (jittered as in section 10; seeds 0–4 and 100–102; d = 0.6), sep_oi at
init: blank −0.008 … −0.013 (1 state per input); over-compressed −0.014 … −0.028 (1 state per input, 1 rest
state); bistable −0.008 … −0.017 (2 states for some inputs). None separates before training.

**Caveats.** Hand-built. Seven x-coordinates are pinned (the nodes ride on sliders). Bonds are Hookean at
10 % compression. The model has no contact. The separation is 5.6 % of the input amplitude. Inputs are
assumed to move together or one at a time; arbitrary input trajectories are not covered.

## 3. What the pilot changes — Interpretation

1. **Representability is settled by construction, so this is a learnability experiment.** A configuration
   that separates parity-3 order-independently exists in the device's parameter space, in both the
   single-valued and the bistable regime. An optimizer is no longer needed to show that.
2. **B's foreclosure is narrower than the project has been saying.** A device in B's own medium separates
   parity-3 with one equilibrium per input and a positive stability margin, at input amplitudes down to
   0.134. B's and B2's FORECLOSE-REPRESENTABILITY stand as verdicts about the 4×4 triangulated lattice with
   a corner-node readout. They do not extend to stable elastic media in general, and the README sentence
   "the wall is deeper than passivity" and the first leg of the commons' pincer lesson generalize beyond
   what was measured. The pilot is consistent with B2's d³ law (the parity readout scales as ε^1.5, and
   sep/d is constant when the truss's rise scales with d): the device works by cancelling the linear
   channel at a force-sensing node, which the lattice optimizer did not find. **This is a pilot.** Nothing
   is restated until Stage 0 reproduces it in committed, tested code, and the wording is the owner's.
3. **One snap unit is enough.** The owner chose "staged small devices: XOR on two snap units, then parity-3
   on three". Parity-3 fits on one unit and XOR is not the easier task on it (it needs a bias the symmetric
   task does not). The staging in section 10 changes accordingly.
4. **A cold start is not a reset.** Applying an input to the as-built shape in one jump can land in a
   folded state the model cannot vouch for: the same class of artifact as B's cold-start Newton failures.
   Every state in this experiment is reached by a quasi-static move from a rest state.
5. **`settle()` stalls at the floating-point floor** on devices with a stiffness contrast of ~100. Left
   alone, those raises would be counted as instabilities.

## 4. Goals, non-goals, anti-goals

**Goals.**
- A committed, tested snap-unit device and an order-independence validator that reproduce section 2.
- A pre-registered verdict on whether the two-phase local rule learns parity-3 on that device from three
  kinds of starting point, with matched offline controls.
- A scoped statement about B, proposed in the findings for the owner to accept or reword.

**Non-goals.** Arm 2 (the two-timescale medium). Multi-unit threshold architectures. Snap cells embedded in
B's 4×4 lattice. Remedial rules from the earlier draft (symmetric ±β nudge, basin-averaged contrast,
snap-counting): they are the follow-up if this experiment returns FORECLOSE-RULE or HYSTERETIC. Read noise.
Hardware realism (contact, sliders, material nonlinearity).

**Anti-goals** — each would make the result worthless even if the code runs:
- any offline gradient in the headline path (`is_physical` must hold on both audit axes);
- a PASS that rests on per-input private memory, a cold start, or a folded state;
- tuning anything on the headline seeds;
- starting a headline run from a device that already separates;
- counting a solver failure as physics;
- moving any recorded number of Experiments A, A2, B, B0, B2 or B3.

## 5. Approaches considered

**Substrate.** (a) Staged small hand-designed devices. (b) Snap cells inside B's 4×4 lattice: direct
continuity with B and B3, but representability unknown and a FORECLOSE hard to localize. (c) Both: roughly
double the work. **The owner picked (a).**

**Which small device** (author's call, after the pilot). (a1) The one-unit device: the smallest that
carries the question, with one knob (driver stiffness against pre-compression) that moves it between
single-valued and bistable. (a2) A multi-unit threshold device: closer to "well selection as the
computation", but it adds wiring choices that have nothing to do with learnability. **(a1), with (a2)
deferred.**

**PASS bar.** Order-independent (each input reads on the correct side whichever input came before it) /
every energy well found by multi-start / reset allowed between inputs. **The owner picked
order-independent**, with reset-only separation given its own lesser label and wells never reached in use
reported but not required.

**Training protocol** (author's call). B's `train_mech` keeps one private warm-start state per input, which
is eight copies of the device, and is the mechanism behind B3's hysteretic separation. A real device has
one state. **Headline: one device, inputs presented in sequence. B's per-input protocol runs beside it as
a comparison arm.**

## 6. The device

Flat spring network in the existing `SpringNetwork` form, α = 1.

| node | role | as-built position | pinned |
|---|---|---|---|
| gL, gR | ground | (−1, −1), (1, −1) | x and y |
| aL, aR | anchors | (−1, 0), (1, 0) | x |
| P | apex | (0, 0) | — |
| S | summing node | (0, −1) | x |
| I₁…I_n | inputs | n = 3: (−0.4, −5), (0, −5), (0.4, −5); n = 2: (±0.4, −5) | x; y is the input |

| bond | stiffness | rest length |
|---|---|---|
| aL–P, aR–P (the snap unit's bars) | 1 | 1 + ε |
| gL–aL, gR–aR (ground springs) | k_g = 1 | 1 |
| S–P (driver) | κ | 1 + b (bias b = 0 unless stated) |
| I_i–S (summing bonds) | 10 / sin²θ_i, θ_i the bond's as-built angle from horizontal | as-built length |

Inputs: the y-displacements of the input nodes, ±d. Readout: the y-displacement of aL. Trainable: the
stiffness and rest length of **every** bond, with B's bounds (k in [1e-2, 1e2], ℓ in [0.1, 5]). The rule
is not told which bonds matter.

**Reference configurations** (fixtures for Stage 0; numbers from section 2):

| name | n | ε | κ | b | d | expected |
|---|---|---|---|---|---|---|
| REF-single | 3 | 0.10 | 1.0 | 0 | 0.60 | sep_oi +0.0336; 1 state per input; 1 rest state |
| REF-bistable | 3 | 0.10 | 0.15 | 0 | 0.70 | sep_oi +0.0208; 1 state per input; 2 rest states |
| NEG-hysteretic | 3 | 0.10 | 0.05 | 0 | 0.60 | sep_oi −0.0109; 2 states for six inputs |
| NEG-blank | 3 | 0.00 | 1.0 | 0 | 0.60 | sep_oi −0.0067; 1 state per input |
| REF-xor | 2 | 0.10 | 1.0 | +0.2 | 0.40 | sep_oi +0.0336; 1 state per input; positive class (equal bits) reads high |

## 7. Operating protocol and validator (the PASS bar, made operational)

All relaxations use `settle()` with the floor exit of section 12.

- **Rest states.** Every unfolded minimum at neutral inputs, found by settling from the as-built shape and
  from 16 Gaussian-perturbed copies of it (σ = 0.05, fixed seed). Distinct if some coordinate differs by
  more than 1e-3.
- **Move.** From input p to input q: all inputs interpolated linearly together in 24 equal steps, settling
  warm-started at each step. Moves between inputs that differ in one bit are single-bit flips, so chains of
  moves cover every bit-by-bit path.
- **Reachable set.** Start from every rest state moved to every input; apply every input-to-input move to
  every state found; repeat until no new state appears. Cap 40 states per input; hitting the cap means the
  set did not close.
- **`sep_oi`.** The two-sided separation computed over the readouts of **all** reachable states, by class.
  It is positive only if every state the device can be found in reads on the correct side.
- **`sep_reset_best`.** For each rest state R, the two-sided separation of the readouts reached by moving
  from R straight to each input; the best over R.
- **`sep_traj`.** The two-sided separation of the training run's own final-epoch readouts.
- **Folded.** A state is folded if any bond's direction has reversed relative to the as-built shape
  (dot product of the bond vector with its as-built vector ≤ 0). A folded state among the reachable states
  invalidates the run; folded states seen during training are counted and reported.
- **A relaxation that raises inside the validator** (after the floor exit) invalidates the run. It is
  never read as a failure to separate.
- **Reported, not required:** distinct minima per input from 12 random starts (σ = 0.1), each flagged folded
  or not (B3's check); the smallest tangent-stiffness eigenvalue over the reachable states; the number of
  rest states; the hysteresis loop width under a common-mode sweep.
- **Parameter tolerance** (passing runs only): for σ in {0.001, 0.003, 0.01, 0.03, 0.1}, ten copies with
  every k and ℓ multiplied by 1 + σ·N(0, 1); the fraction that still pass; the largest σ with ≥ 90 %
  passing is reported as the tolerance. It is reported, not gated (see section 16).

## 8. The rule and the training protocol

The learning rule is B's, unchanged: `local_update_mech` on the bond-local extension contrast between the
free and the nudged state. Only the presentation differs.

**Sequential presentation (headline).** One device, one state.

```
x := a rest state at neutral inputs
each epoch:
    order := a seeded random permutation of the inputs
    for p in order:
        x := move(x, current input -> p)              # free state; its min eigenvalue is recorded
        r := readout(x)
        x_n := settle with the output clamped at r + beta * (target_p - r), started from x
        accumulate local_update_mech(x, x_n)          # PHYSICS_LOCAL
        x := settle with the output released, started from x_n    # the device relaxes from where the nudge left it
    apply the mean update to k and l (clipped to the bounds)
    x := settle at the current input under the new parameters
```

The move during training uses `n_ramp` steps, chosen in Stage 1 from {8, 12, 24}: never fewer than 8,
so no state is reached by a jump. For the frozen value, repeating the final epoch's moves with 24 steps
must reproduce the same states to 1e-3 on every tuning cell; if it does not, `n_ramp` is raised. A
relaxation that raises after the floor exit during training is an instability event: counted and
reported, that input's update skipped. It does not by itself invalidate the run. Recorded per epoch: own readouts, own
separation, task error, smallest eigenvalue of the free states, basin jumps in the nudge, instability
events, floor exits, folded states.

**Per-input presentation (comparison arm).** The same function with one private state per input, as
`train_mech` does. `train_mech` itself is not edited.

## 9. Controls

All offline; all `OFFLINE_GRADIENT`, in an audit log separate from the headline's.

- **Matched-budget descent.** The same sequential loop, same starting device, same input orders, same
  epochs, with the update replaced by −η times the adjoint gradient of the target MSE at the epoch's free
  states (`mech_readout_adjoint` with those states passed in).
- **Converged descent from the same start.** `mech_ceiling` (L-BFGS-B), given a hook for where its
  equilibria come from: the lowest-energy rest state moved to each input. Its optimum is judged by the
  same validator.
- **"Offline descent passes" on a seed** means the matched run's final device or the converged run's
  optimum meets the per-seed PASS conditions of section 10.
- **"Offline descent fails, saturated" on a seed** means neither passes, and the converged run either
  reported convergence or improved its objective by no more than 2 % over the last doubling of its
  iteration budget (B2's saturation test). A failure that is not saturated counts as neither a pass nor a
  fail. A second optimizer class is not required: this control answers "does descent from this start get
  there", not "is it representable".
- **The per-input comparison arm is judged against these same controls.** Whether descent from a given
  start reaches a passing device does not depend on how the local rule is presented with inputs.
- **Representability** is the reference devices passing the validator. No optimizer is asked.

## 10. Stages and pre-registered verdicts

**Starting families.** For seed s, draw from `default_rng(s)`: every stiffness × U[0.8, 1.25], every rest
length × U[0.99, 1.01], applied to:

| family | ε₀ | κ₀ | what the rule has to do |
|---|---|---|---|
| blank | 0.00 | 1.0 | create the pre-compression; there is no snap unit at the start |
| over | 0.20 | 1.0 | relax an over-compressed, single-valued unit |
| bistable | 0.10 | 0.05 | close a hysteresis band that covers the task's input levels, or move it between them |

**Stage 0 — gates. Any failure aborts the experiment as a harness problem.**
1. The reference configurations reproduce section 2: signs and state counts exactly, values within 10 %.
2. NEG-hysteretic is reported as order-dependent. (The validator can say no.)
3. Finite-difference gates for the adjoint on REF-single.
4. Alignment at init, at β = 0.002, on every seed of the blank and over families: the local update against
   the adjoint gradient gives sign-match (significant components) ≥ 0.95 and ρ ≥ 0.9. Measured and
   reported, not gated, on the bistable family.
5. Per-input presentation agrees with `train_mech` on B's 4×4 lattice at d = 0.1: k and ℓ within 1e-5
   relative after 50 epochs.
6. Every headline and tuning start has sep_oi ≤ 0.
7. The existing 79 tests pass unchanged.

**Stage 1 — tuning. No verdict.** Seeds 100–102, sequential presentation, all three families. β, η_k, η_l,
the number of epochs and `n_ramp` may be chosen freely. Selection: the most (family, seed) cells meeting the
per-seed PASS conditions; ties by lower median final task error, then fewer epochs. Compute limits, on
this machine: the search itself may use up to four hours; the chosen configuration must let Stage 2's
training runs (both presentations), matched descent and validation finish in three hours; the
converged-descent control has a separate one-hour limit and may use cheaper equilibria inside its
objective (fewer move steps, a warm-started rest state), since its optimum is judged by the full validator.
Runs may be spread across processes. The configuration is committed as a frozen config before Stage 2
starts; the findings record that commit and every configuration tried.

**Stage 2 — parity-3 headline.** Run once, whatever Stage 1 found. Seeds 0–4, three families, both
presentations, with the controls of section 9.

*Per seed* (first match):

| class | condition |
|---|---|
| INVALID | the reachable set did not close, a reachable state is folded, or a relaxation raised inside the validator |
| PASS | sep_oi / floor ≥ 3 |
| RESET-ONLY | sep_reset_best / floor ≥ 3 |
| HYSTERETIC | sep_traj / floor ≥ 3, and some input has more than one reachable state |
| MARGINAL | sep_oi / floor ≥ 1 |
| NONE | otherwise |

RESET-ONLY and HYSTERETIC both require history dependence: a device with one state per input has
sep_reset_best = sep_oi, so it cannot be RESET-ONLY without being PASS. A device that learned weakly but
single-valuedly is MARGINAL or NONE, never HYSTERETIC.

*Per (family, presentation)* (first match):

| verdict | condition |
|---|---|
| PASS | 5 of 5 seeds PASS, and the headline audit is physical on both axes |
| AMBIGUOUS | 2 or more seeds INVALID |
| HYSTERETIC | at least 3 of 5 seeds are RESET-ONLY or HYSTERETIC |
| FORECLOSE-RULE | every valid seed is NONE, and offline descent passes on at least 3 of 5 seeds |
| UNREACHED-BY-DESCENT | every valid seed is NONE, and offline descent fails, saturated, on every seed |
| AMBIGUOUS | anything else (some seeds PASS, any seed MARGINAL, mixed or unsaturated controls) |

An INVALID seed is never counted as a seed that failed to learn. The two FORECLOSE-type verdicts need at
least four valid seeds, all NONE.

The experiment's result is the three-family map for sequential presentation; the per-input map is reported
beside it. Reading: PASS on *blank* means the rule builds its own snap unit; PASS on *bistable* means it
resolves hysteresis it was handed; FORECLOSE-RULE means a configuration descent can reach is one the local
rule does not; UNREACHED-BY-DESCENT is a statement about the landscape from that start, not about the rule.

**Stage 3 — XOR (secondary).** Only if at least one family's Stage 2 verdict is PASS for sequential
presentation. Two inputs, d = 0.4, labels the product of the ±1 bits, the same three families with bias 0,
seeds 0–4, the frozen configuration, sequential presentation only, same per-seed classes. A start that
already separates (sep_oi > 0) is dropped and listed. A family with five or four remaining seeds gets a
verdict from the same table, read as "all remaining" and "a majority of the remaining"; a family with
fewer than four gets per-seed results only.

## 11. Numbers fixed now

d = 0.6 (parity-3), 0.4 (XOR). Targets ±0.0168 for both tasks, positive for the positive class: the
reference devices' class levels (0.028·d for parity-3 at d = 0.6, 0.042·d for XOR at d = 0.4).
Floor 1e-3, signal-to-floor ≥ 3, as in B and B3. Headline seeds 0–4; tuning seeds 100–102. Device constants
and starting families as in sections 6 and 10. Validator constants as in section 7. Alignment gate as in
Stage 0. Majority = 3 of 5.

## 12. Harness changes

| module | change |
|---|---|
| `mechanical_solver.py` | `settle(..., floor_tol=None)`: when no energy-decreasing step exists and the largest force is below `floor_tol`, return the point as converged with `info["floor_exit"] = True`. Default `None` keeps today's behaviour exactly. This experiment passes 1e-6. |
| `snap_device.py` (new) | the device builder, the reference configurations, the starting families |
| `device_protocol.py` (new) | rest states, moves, the reachable-set closure, the folded flag, `sep_oi`, `sep_reset_best`, multi-start report, parameter tolerance |
| `mechanical_learning.py` | a new training function with sequential and per-input presentation; `train_mech` untouched |
| `baselines.py` | the matched-budget descent under the sequential protocol; an optional equilibrium hook on `mech_ceiling`, default unchanged |
| `tasks.py` | the snap-device parity task (same dict shape as `parity3_mech_task`) and `verdict_c` |
| `experiment_c.py` (new) | driver: stages, table, `experiment_c_results.json` |
| tests | one module per new source module; additions to the existing modules' tests; the smoke test asserts a valid status and a physics-local fraction of 1.0, never an outcome |
| docs | a findings doc (Observed / Interpretation); README row and paragraph; CLAUDE.md commands and table; the roadmap's item 4 |

## 13. Constraints

Flat module layout, bare-name imports. One test module per source module. Per-bond code stays vectorized.
The finite-difference gates stay green. Catches stay narrowed to `RuntimeError`. Trajectories are recorded,
not just endpoints. Stability is measured (eigenvalues), never inferred from a raise. The frozen config is
committed before the headline runs. Subagents, if used, never inherit the main model.

## 14. Risks and what would end it early

- **Stage 0 does not reproduce the pilot.** Then the pilot was wrong; stop and report that.
- **Slow learning.** Errors are ~0.02, so gradients are small; η will need to be large. Stage 1 is where
  that is found, inside the compute limits of section 10.
- **The rule finds an unintended route** (for example, unbalancing the summing bonds). That is allowed; the
  validator judges the result, and the findings describe what the trained device actually is.
- **Parameters leave the regime the model can vouch for.** A trained device whose reachable states include
  a folded one, or which the validator cannot relax, is INVALID. Instability events during training are
  reported with the trajectory and do not decide the class.
- **The converged-descent control is discontinuous across snaps** in the bistable family. It is a
  best-effort control there; the verdict table already separates "descent reaches it" from "descent does
  not".

## 15. Left to the builder

Function names and signatures. How the floor exit is implemented, provided the default path is unchanged.
The internal structure of the closure. How Stage 1 searches, inside its budget and its record-everything
rule. Table formatting. Test fixtures. Whether the new trainer shares a helper with the matched-descent
control, provided no offline gradient can reach the headline function.

## 16. Calls made by the author (not owner decisions)

1. The headline device is the one-unit device; multi-unit devices are deferred.
2. XOR moves from the first stage to an optional last one.
3. Tuning is done on parity-3 with separate seeds, not on XOR.
4. The headline is run once even if tuning finds no passing configuration, so that a negative result is a
   clean one on fresh seeds.
5. Sequential presentation is the headline; B's per-input presentation is a comparison arm.
6. The earlier draft's "separation survives ±10 % parameter noise" PASS condition is replaced by a reported
   tolerance curve: 10 % of a rest length is the whole pre-compression, so a fixed 10 % gate would fail
   every pre-compressed device by construction.
7. The starting families (blank, over, bistable) and their jitter.
8. The floor exit is opt-in, so no recorded number can move.
9. Remedial rules are out of scope unless the baseline rule fails.
10. INVALID seeds are excluded from "failed to learn"; two or more make the family AMBIGUOUS.
11. HYSTERETIC requires a signal above the floor and more than one reachable state; a weak single-valued
    result is MARGINAL, as in `verdict_b`.
12. UNREACHED-BY-DESCENT needs a saturated negative control; an unsaturated one gives AMBIGUOUS.
13. The per-input comparison arm is judged against the sequential controls; it gets no controls of its own.
14. Compute limits: four hours of tuning, three hours for the headline, one hour for the converged control.
15. The training move is never fewer than 8 steps and must agree with the validator's 24-step move.
16. XOR targets and the XOR reference use the polarity of the repo's labels (driver rest length 1.2).

## 17. References

- This repo: `2026-11-06-experiment-b3-findings.md`, `2026-11-05-experiment-b2-findings.md` (with addendum),
  `2026-11-06-experiment-b0-findings.md`, `2026-11-06-experiment-c-design.md` (sections 3 and 6).
- Commons: `stability-is-measured-not-inferred`, `foreclosure-hygiene`, `alignment-certification`,
  `expressivity-multistability-pincer` (with its Correction), `foreclosure-can-be-a-budget-artifact`,
  `nudge-strength-is-task-scaled`, `idealized-pass-is-not-realistic-pass`.
- Stern, Hexner, Rocks, Liu, *PRX* 11, 021045 (2021); Scellier & Bengio (2017).
- Howell, *Compliant Mechanisms* (2001): bistable and von-Mises trusses.

## 18. Amendments

Dated additions. Nothing above is edited; where an amendment changes how a sentence above is read, it
says which. Amendments A1–A8 were committed before the Stage 1 configuration was frozen and before any
headline (seeds 0–4) learning run existed. None changes a threshold, a per-seed class or a verdict row.

**A1 (2026-12-25) — where the trainer lives.** Section 12 placed the sequential trainer in
`mechanical_learning.py`. It is in a new module, `device_learning.py` (`train_mech_device`,
`init_alignment`, `same_branch_nudge`): the trainer needs `device_protocol`, which needs
`mechanical_learning`, so the original placement was a circular import. `mechanical_learning.py` is
unchanged. Gate 5 of Stage 0 (per-input mode reproduces `train_mech` on B's lattice) is a unit test.

**A2 (2026-12-25) — where the stages run, and how the compute limits are read.** The owner's machine was
fully loaded by other projects, so Stages 1–3 run on one AWS instance per run (32 virtual CPUs, 16
physical cores; `infra/`, ported from project 02's launcher). Stage 0 ran locally. The limits of
section 10 ("on this machine … may be spread across processes") are read as wall-clock hours on a machine
of this class. The plan's header had read them as CPU-hours; that reading is stricter than the text and
is withdrawn. CPU-hours are recorded per configuration in the findings either way.

**A3 (2026-12-25) — the rule's name and its guarantee.** The rule of section 8 clamps the output a
fraction β of the way to the target. That is *coupled learning*, which the literature now separates from
equilibrium propagation (a soft force on the output). The statement "the local update equals the true
loss gradient as β → 0" is a theorem for equilibrium propagation; for coupled learning, alignment with the
gradient is an empirical property (McGinnis, Li & Mori 2026, preprint, linear circuits; Scellier et al.
2023). Stage 0's alignment gate measures it; nothing in this experiment assumes it. Every published
guarantee for either rule assumes the nudged state stays on the same smooth equilibrium branch as the
free state. In the single-valued regime the device satisfies that; in the bistable regime it need not,
and no published theory says what the update means then.

**A4 (2026-12-25) — vocabulary, and what is not new.** Driving the snap unit through a stiff spring is a
*hard device* (displacement control), through a soft one a *soft device* (load control); a series spring
between the two is a *mixed device* (Puglisi & Truskinovsky 2000). The condition of section 2 — the loop
closes once the driver is stiffer than the truss's most negative stiffness — is textbook; it is a check
on the model, not a finding. Parity from a single element with an N-shaped characteristic is 1988 prior
art in electronics (Lakhani, Potter & Hier: eleven-bit parity from one resonant-tunnelling device);
mechanical full adders exist (El Helou et al. 2022), and a full adder's sum bit is parity-3. The bonds are
linear in extension; the device's nonlinearity is geometric (finite rotation plus pre-compression). "A
linear spring network computes parity" is false without that qualifier. The order-independence validator
of section 7 is the transition-graph test of the hysteron literature applied to a trained device.

**A5 (2026-12-25) — diagnostics added. Reported, never gated, in no verdict row.**
- *Cross-branch events*: sequential-presentation releases after which the device did not return to its
  free state (the nudge crossed a fold).
- *Largest same-branch nudge* per input, for every passing device: the largest β in {0.01, 0.03, 0.1, 0.3,
  1} for which releasing the nudge returns the device to its free state. Read noise wants a large nudge
  (B0-noise), a snap element a small one; this is the device's budget.
- *Checkpoints*: every trained device is re-validated at a quarter, half and three quarters of its run,
  to see whether a device that became order-independent stays so under continued training (Arinze et al.
  2023 report an eliminated minimum returning under overtraining).
- *Σk²*: the readout is unchanged when every stiffness is multiplied by one factor (inputs and readout
  are displacements), so the loss gradient is orthogonal to k and gradient flow conserves Σk². For the
  local rule, Σ k_b Δk_b = −(η_k/β)(E_nudged − E_free), which vanishes with β. This is the author's
  derivation from homogeneity; the conservation laws of McGinnis, Kline & Mori (2026) and Dangol (2026)
  are stated for circuits and were read only in summary. Σk² at start and end is recorded for every run.

**A6 (2026-12-25) — implementation choices inside section 15's latitude.**
- Learning rates for stiffness and rest length are separate (`eta_k`, `eta_l`), and the matched descent
  control uses the same pair.
- The agreement check of section 8 is done at the final parameters, from every reachable state and for
  every input-to-input move: a superset of the final epoch's moves.
- A negative offline control counts as "failed, saturated" only if both control devices themselves
  validate. An invalid control device is not evidence that descent failed.
- A run's rows are appended to a JSONL file as cells finish; a crashed cell is a row with a traceback,
  blocks its family's verdict (NO-VERDICT) and makes the driver exit non-zero.
- Result rows are committed under `results/experiment_c/` (they need a cloud run to regenerate).

**A7 (2026-12-25) — first look, before tuning, on a scratch seed (7; not a tuning or headline seed).**
At β = 0.1, η = 1, 150 epochs: from the blank and over starts the rule reaches sep_oi +0.029 with one state
per input. From the bistable start it lowers the driver stiffness from 0.047 to the lower bound 0.010;
the readouts go to about zero (task error 1.0) and a folded state becomes reachable, so the validator
returns INVALID. Under the table of section 10 two or more such seeds make that family AMBIGUOUS. The table is not
changed; the findings will report what the rule did to the device whatever the validator returns.

**A8 (2026-12-25) — the converged control's objective is scale-free.** Found on scratch seed 7 before any
control had run on a tuning or headline seed. `mech_ceiling` hands L-BFGS-B the raw loss
0.5·mean((r − t)²). With targets of ±0.0168 that loss is about 1e-4, below the optimizer's absolute stopping
tolerances: from the bistable start it reported convergence after 3 iterations at task error 1.15, having
barely moved, and the saturation test of section 9 would have accepted that as "descent fails, saturated".
`mech_ceiling` now takes `scale_free=True` (the loss divided by 0.5·mean(t²); default off, so no earlier
number can move) and Experiment C's control uses it. This is the commons lesson
`foreclosure-can-be-a-budget-artifact` again; B2's scale-free objective was the template and section 9
should have required it. A unit test pins the artifact and the fix.

**Correction to the opening of this section (2026-12-25, after the independent review).** "None changes a
threshold, a per-seed class or a verdict row" is too strong. No threshold, class or rule order changed.
But A6 (a negative control counts only if both control devices validate) and A8 (the control's objective)
change what can satisfy the UNREACHED-BY-DESCENT row, and A8 was committed after the Stage 1 runs had
started (no control runs in Stage 1). The verdict function also returns NO-VERDICT for a family with a
crashed cell or fewer than four seeds, which section 10 does not list. None of this touched a result:
every family's offline control passed, so no UNREACHED-BY-DESCENT or FORECLOSE-RULE row was in play.

**A9 (2026-12-25, AFTER the headline, from the independent review) — the converged control's convergence
is confirmed by restart.** A8 fixed the control's scale; it still trusted L-BFGS-B's CONVERGENCE message,
which the optimizer also prints on a tiny relative decrease at a non-stationary point. In the stored Stage 2
rows the control from bistable seed 3 stopped after 15 iterations at task error 0.96; restarted from that
point it reaches 1e-5 and a passing device. `mech_ceiling` now takes `confirm_tol` (default off): after
every CONVERGENCE it restarts from its best point until a restart improves the best loss by no more than
that fraction, and `ceiling_saturated` reads the outcome and never the message. Experiment C's control uses
1 %. The converged control alone was re-run from all 15 parity-3 starts
(`results/experiment_c/stage2_ceiling_recheck_rows.jsonl`); the stored Stage 2 rows are left as they ran.
No verdict changes: matched descent already passed from every start. The same review found that the
driver's resume crashed on a row cut off mid-write; that is fixed and tested.

**A10 (2026-12-25, AFTER the headline, from the independent review) — the small-deformation references
that section 3 required.** Section 3, item 2 says nothing is restated about Experiment B until committed,
tested code reproduces the pilot's small-deformation result. Stage 0 did not include it. Two references
are added, with the driver and ground stiffness at five times the truss's most negative stiffness as in
REF-single: ε 0.02 at d = 0.268 (sep_oi +0.0153) and ε 0.005 at d = 0.134 (sep_oi +0.0077), each with one
state per input and one rest state, every parameter inside B's bounds. They are by-construction devices,
not learning runs. Stage 0's stored rows gained two cells; no other cell was recomputed.

**A11 (2026-12-25, AFTER the headline, from the independent review) — five smaller items, fixed; no
number changes.** Each has a test that was watched failing first, except the last, which is a test of
something that already held.
1. *Audit.* `train_mech_device` recorded the local update before releasing the nudge; if the release
   raised, the trial was discarded but stayed in the audit log. The update is now computed and recorded
   last in the trial. No relaxation raised in any headline, XOR or η ≤ 2 tuning run. In 33 divergent tuning
   runs (η ≥ 3) one or more did; rows store only the audit fraction and the both-axes flag, which an
   over-count of the same provenance cannot change.
2. *Launcher.* The configs file's name is written into the boot script; it is now restricted to letters,
   digits, `.`, `-` and `_`, as the run name already was.
3. *Provenance.* Every new row carries `code_version`: the commit, with `+dirty` if any Python file differs
   from it. The launcher uploads a `CODE_VERSION` stamp with the code and refuses to launch from code that
   is not exactly a commit unless `--allow-dirty` is given. Rows written before this carry no stamp; the
   code of each cloud run is in the bucket under `code/RUN/`.
4. *Process pool.* `multiprocessing.Pool` never returns if a worker process is killed mid-cell, which
   would have held a stage until the watchdog. The driver now runs its own small pool: the cell a dead
   process held becomes an errored row (re-run on the next launch, like any errored cell) and a new
   process replaces it. Tested on Windows (spawned processes) and on Linux (forked, as in the cloud).
5. *The control's default path.* "Default unchanged" (section 12, A8, A9) was checked by reading. A test
   now runs `mech_ceiling` as it was at commit `eb642de` (a frozen copy under `tests/data/`) beside the
   current one on four cases, two of them near buckling so that the optimizer restarts, and requires the
   same result to the last bit. On the day of the fix the whole pre-Experiment-C tree and the current tree
   also agreed to the last bit on those cases.

**Additional references.** Lakhani, Potter & Hier, *Electron. Lett.* 24, 681 (1988). Puglisi &
Truskinovsky, *J. Mech. Phys. Solids* 48, 1 (2000). El Helou et al., *Nature* 608, 699 (2022). Yasuda et
al., *Nature* 598, 39 (2021). Hexner, arXiv:2012.07036. Arinze, Stern, Nagel & Murugan, arXiv:2206.08886.
Wang, Wanjura & Marquardt, arXiv:2402.08579. Du et al., arXiv:2501.11958. Scellier et al.,
arXiv:2312.15103. McGinnis, Li & Mori, arXiv:2606.15443 (preprint). McGinnis, Kline & Mori,
arXiv:2606.15444 (preprint). Mei & Serra-Garcia, arXiv:2612.23891 (preprint). Waheed & Myant, *Extreme
Mech. Lett.* (2020); Yin, Mei & Chen, *Adv. Mater.* (2026) — both seen as abstracts only and to be read in
full before any novelty sentence is written. Source depth for all of these:
`reports/Physical learning literature since 2023.md`, last section.
