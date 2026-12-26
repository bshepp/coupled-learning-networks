# Findings — Experiment C, Arm 1: learning parity-3 on a one-snap-unit spring device, order-independently

**Date:** 2026-12-25 · **Branch:** `experiment-c`, merged into `master` on 2026-12-25 at the owner's request · **Design:**
`2026-12-25-experiment-c-arm1-design.md` with its amendments A1–A11 · **Frozen configuration:** commit
`559d548` · **Rows:** `results/experiment_c/`

**Question.** Experiment B's 4×4 spring lattice cannot represent parity-3 where its equilibria are unique,
and where it is multistable the local rule's separation is basin selection (B3). A 9-node spring device
with one pre-compressed two-bar truss *does* represent parity-3, by construction, with one state per input
(the 2026-12-25 pilot). So the open question is learnability: **does the local two-phase rule, from a
device that does not compute parity, reach one that does — with a readout that is the same whichever
input came before?**

**Verdicts** (pre-registered `tasks.verdict_c`, per starting family × presentation; seeds 0–4; run once):

| Task | Start | One device, inputs in sequence (headline) | One private copy per input (comparison) |
|---|---|---|---|
| parity-3 | blank (bars not pre-compressed, stiff driver) | **PASS** (5/5) | **PASS** (5/5) |
| parity-3 | over (bars pre-compressed 20 %, stiff driver) | **PASS** (5/5) | **PASS** (5/5) |
| parity-3 | bistable (bars pre-compressed 10 %, soft driver) | **AMBIGUOUS** (3 PASS, 1 NONE, 1 INVALID) | **AMBIGUOUS** (4 PASS, 1 NONE) |
| XOR (secondary) | blank | **PASS** (5/5) | — |
| XOR (secondary) | over | **PASS** (5/5) | — |
| XOR (secondary) | bistable | **AMBIGUOUS** (1 PASS, 4 NONE) | — |

**Audit:** every training row is 100 % `PHYSICS_LOCAL` on both axes; the offline controls are 100 %
`OFFLINE_GRADIENT` in a separate log. No cell crashed in any stage.

**Standing of the pre-registration.** The owner chose the PASS bar (order-independence), the substrate (a
small staged device) and the probe-first route on 2026-12-25, and then said to continue overnight. **The
written design and its verdict tables were not explicitly signed off.** They were committed (`9279d93`,
verdict code `f68de9c`) before any learning run existed, and the configuration was frozen (`559d548`)
before any headline seed was trained. The owner can still reject the tables; seeds 5 and up are untouched.
The owner had the branch merged into `master` on 2026-12-25; nothing was said then about the tables, so
the merge is not recorded here as a sign-off.

**Review.** A fresh reviewer went through the whole branch after the first draft of this document. It
found no defect in the verdicts above: it re-validated stored devices, drove them along 60 random
multi-leg input paths and 150-step moves, and re-trained 50 epochs of two runs, all matching the stored
rows. It did find a false convergence in one offline control, a resume bug, a check the design required
and this branch had not committed, and a number of statements in the first draft that were wrong or
stronger than the data. All are corrected below; the list is at the end.

> **Observed** = measured. **Interpretation** is separate. Per-seed classes, first match: INVALID (the
> validator could not evaluate the device) · PASS (order-independent separation ≥ 3× the 1e-3 floor) ·
> RESET-ONLY · HYSTERETIC · MARGINAL · NONE. Per family: PASS needs every seed PASS and a physical audit;
> two or more INVALID seeds give AMBIGUOUS; FORECLOSE-RULE and UNREACHED-BY-DESCENT need every valid seed NONE.

---

## Observed

### Apparatus

- **Device** (`snap_device.py`): 9 nodes, 8 Hookean bonds. Three inputs (vertical displacements ±d,
  d = 0.6) are summed onto one node by three long bonds; a driver spring (stiffness κ) pushes the apex of a
  two-bar truss whose bars have rest length 1 + ε on a half-span of 1; each bar end sits on a vertical
  ground spring. The bar ends, the summing node and the inputs move vertically only (their x-coordinates
  are pinned, as if on sliders). The readout is the vertical displacement of the left bar end. All 16
  parameters (8 stiffnesses, 8 rest lengths) are trained. The targets, ±0.0168, are the class levels of
  the hand-built reference device.
- **Operation** (`device_protocol.py`): a state is never produced by applying an input to the as-built
  shape. It comes from a rest state at neutral inputs and quasi-static moves. The validator computes every
  state each input can be found in (closure over all 56 input-to-input moves from every rest state, 24
  steps per move) and reports `sep_oi`, the two-sided separation over all of them. `sep_oi` asks whether
  *some* threshold separates the classes, in either polarity; it does not ask for the target's sign.
- **Rule** (`device_learning.py`): Experiment B's local update, unchanged, with the output clamped a
  fraction β of the way to the target (coupled learning). Headline presentation: one device; each epoch a
  seeded random order of the eight inputs; move, nudge, accumulate the local update, release the nudge; the
  mean update is applied once per epoch.
- **Starts**: three families, each with seeded jitter (stiffness × U[0.8, 1.25], rest length × U[0.99,
  1.01]). *Blank* and *over* share the same stiffness draws at a given seed and differ in bar
  pre-compression (0 and 0.20); they are two starts of five devices, not ten independent devices.
- **Controls**, from the same start, in their own audit log: matched-budget gradient descent (same loop,
  same input orders, lr = η, 2000 epochs) and converged descent (`mech_ceiling`, L-BFGS-B, scale-free
  objective, at most 2000 iterations). At init the local update at η = 1 is 0.75–1.31 times the gradient
  in norm, depending on the start, so "matched" is matched to within that factor.

### Stage 0 — gates (local; 29 cells in 208 s, plus the two small-deformation references added after review)

| Reference | sep_oi | pilot value | states per input | rest states |
|---|---|---|---|---|
| REF-single (ε 0.10, κ 1.0, d 0.60) | +0.0336 | +0.0336 | 1 each | 1 |
| REF-bistable (κ 0.15, d 0.70) | +0.0208 | +0.0208 | 1 each | 2 |
| NEG-hysteretic (κ 0.05, d 0.60) | −0.0109 | −0.0109 | 1, 2, 2, 2, 2, 2, 2, 1 | 2 |
| NEG-blank (ε 0) | −0.0067 | −0.0067 | 1 each | 1 |
| REF-xor (2 inputs, driver rest length 1.2, d 0.40) | +0.0336 | +0.0336 | 1 each | 1 |
| REF-small-0.268 (ε 0.02, κ = ground stiffness = 0.2, d 0.268) | +0.0153 | +0.0153 | 1 each | 1 |
| REF-small-0.134 (ε 0.005, κ = ground stiffness = 0.05, d 0.134) | +0.0077 | +0.0077 | 1 each | 1 |

The two small-deformation references keep the driver and ground stiffness at five times the truss's most
negative stiffness, as REF-single does. Their sep_oi/d is 0.057, the same as REF-single's 0.056; their
smallest eigenvalues are 0.185 and 0.047. Every parameter is inside Experiment B's bounds.

All 24 starts (three families × seeds 0–4 and 100–102) have sep_oi < 0 (−0.008 to −0.028). Blank and over
starts have one state per input. Bistable starts have two states for six of the inputs and one for the
all-up and all-down inputs. Alignment of the local update with the adjoint gradient at β = 0.002:
sign-match 1.00 on all 24 starts; ρ ≥ 0.999 on blank and over (gated), 0.983–1.000 on bistable (reported).
The adjoint matches finite differences on REF-single, and the trainer in per-input mode reproduces
`train_mech` on B's lattice to 1e-5 (unit tests). Every gate passed.

### Stage 1 — tuning (seeds 100–102, sequential presentation, no verdict)

24 configurations × 9 cells, 2000 epochs each, 8-step training moves; 216 cells, 16.6 CPU-hours, 35 minutes
of instance time, no errored cell. Full ranking: `results/experiment_c/stage1_ranking.txt`.

| β | η (k and ℓ) | PASS cells / 9 | blank | over | bistable | median final error |
|---|---|---|---|---|---|---|
| **0.5** | **2.0** | **8** | 3/3 | 3/3 | 2/3 | 4.6e-3 |
| 0.3 | 2.0 | 8 | 3/3 | 3/3 | 2/3 | 1.5e-2 |
| 1.0 | 2.0 | 7 | 3/3 | 3/3 | 1/3 | 2.3e-3 |
| 0.02, 0.1, 0.3, 0.5, 1.0 | 1.0 | 6 | 3/3 | 3/3 | 0/3 | 4.3e-3 – 4.5e-3 |
| 0.02 – 1.0 | 0.3, 0.5 | 6 | 3/3 | 3/3 | 0/3 | 1.1e-2 – 1.5e-2 |
| 0.1 | η_k 0.1 / η_ℓ 1, and η_k 1 / η_ℓ 0.1 | 6 | 3/3 | 3/3 | 0/3 | 1.4e-2, 1.7e-2 |
| 0.1 | η_k 0, η_ℓ 1 (rest lengths only) | 6 | 3/3 | 3/3 | 0/3 | 1.7e-2 |
| 0.1 | η_k 1, η_ℓ 0 (stiffnesses only) | 0 | 0/3 | 0/3 | 0/3 | 1.1 |
| 0.02, 0.1, 0.3 | 3.0 | 0 – 2 | | | 0/3 | ≈ 1.0 (up to 304 instability events per run) |
| 0.02, 0.1, 0.3 | 10.0 | 0 | | | 0/3 | diverged (up to 2308 instability events per run) |

- Blank and over pass on every tuning seed at every β from 0.02 to 1.0 for η between 0.3 and 2. At η = 1 the
  trained devices at β = 0.02, 0.1 and 0.3 agree to within 0.001 in every bar pre-compression.
- **At η ≤ 1 learning from blank and over is monotone:** in all 66 such cells the stored task error never
  exceeds its starting value. **At η = 2 it is not:** 14 of the 18 blank and over cells have a stored peak
  above twice the starting error, up to 188 times it. (Error histories are stored every 10th epoch, so
  stored peaks are lower bounds.)
- Training rest lengths alone passes and training stiffnesses alone does not, in the one configuration of
  each that was tried (β 0.1).
- From the bistable start, in all 11 configurations with η_k = η_ℓ ≤ 1 (33 cells), the rule lowers the
  driver stiffness from about 0.05 to the lower bound 0.010. The readouts go to about zero and the task
  error settles at 1.01–1.15.
- At η = 2 the bistable start passes on two of three seeds at β 0.3 and 0.5 and on one at β 1.0, by two
  routes. At β 0.5 both passing seeds have a transient in the first 20 epochs (stored error up to 357); the
  driver stiffness is 0.11 at epoch 50 and climbs to 0.23. At β 0.3 both passing seeds have the transient
  too (stored peaks 121 and 392), are at the bound 0.010 by epoch 200, and leave it later: seed 101 is at
  0.172 by epoch 1000, seed 102 still at 0.010 at epoch 1000 and at 0.173 by 2000.
- **Frozen by the selection rule:** β 0.5, η_k = η_ℓ = 2.0, 2000 epochs, 8-step moves. On all nine of its
  tuning cells an 8-step move and a 24-step move end in the same state to 1.4e-7 (limit 1e-3).

### Stage 2 — parity-3 headline (seeds 0–4, run once; 45 cells, 354 s, 2.6 CPU-hours)

**One device, inputs in sequence.**

| start | seed | class | sep_oi | most states for any input | rest states | min eigenvalue | final task error | driver κ: start → end | bar pre-compression L / R |
|---|---|---|---|---|---|---|---|---|---|
| blank | 0 | PASS | +0.0335 | 1 | 1 | 0.69 | 7.8e-4 | 1.17 → 1.15 | 0.156 / 0.054 |
| blank | 1 | PASS | +0.0335 | 1 | 1 | 0.78 | 1.5e-3 | 0.94 → 0.92 | 0.166 / 0.035 |
| blank | 2 | PASS | +0.0297 | 1 | 1 | 0.70 | 4.8e-3 | 1.07 → 1.06 | 0.111 / 0.101 |
| blank | 3 | PASS | +0.0333 | 1 | 1 | 0.75 | 3.5e-5 | 0.84 → 0.84 | 0.106 / 0.100 |
| blank | 4 | PASS | +0.0324 | 1 | 1 | 0.72 | 2.0e-3 | 1.07 → 1.04 | 0.162 / 0.045 |
| over | 0 | PASS | +0.0335 | 1 | 1 | 0.69 | 6.5e-4 | 1.17 → 1.16 | 0.156 / 0.053 |
| over | 1 | PASS | +0.0334 | 1 | 1 | 0.79 | 1.4e-3 | 0.94 → 0.92 | 0.168 / 0.034 |
| over | 2 | PASS | +0.0299 | 1 | 1 | 0.68 | 5.2e-3 | 1.07 → 1.05 | 0.132 / 0.080 |
| over | 3 | PASS | +0.0335 | 1 | 1 | 0.72 | 1.7e-4 | 0.84 → 0.83 | 0.130 / 0.076 |
| over | 4 | PASS | +0.0320 | 1 | 1 | 0.71 | 3.5e-3 | 1.07 → 1.02 | 0.199 / 0.007 |
| bistable | 0 | NONE | −0.0115 | 2 | 2 | 0.15 | 1.03 | 0.058 → 0.010 | 0.091 / 0.095 |
| bistable | 1 | INVALID (a reachable state is folded) | — | 2 | 2 | 0.24 | 1.03 | 0.047 → 0.010 | 0.104 / 0.075 |
| bistable | 2 | PASS | +0.0291 | 1 | 1 | 0.23 | 1.2e-2 | 0.054 → 0.259 | 0.066 / 0.111 |
| bistable | 3 | PASS | +0.0297 | 1 | 1 | 0.30 | 4.6e-3 | 0.042 → 0.249 | 0.071 / 0.106 |
| bistable | 4 | PASS | +0.0263 | 1 | **2** | 0.25 | 2.7e-2 | 0.054 → 0.156 | 0.095 / 0.069 |

For every row the run's own final separation and the best single-reset separation equal sep_oi wherever the
device has one state per input. REF-single, the hand-built device, reads +0.0336. On all 27 parity-3 PASS
devices of this stage (both presentations) the readout also has the target's sign on every input.

**What the passing devices are.**
- *Blank and over.* The mean bar pre-compression ends at 0.100–0.106 on all ten runs (it started at 0.00
  and 0.20; the hand-built reference uses 0.10), split unevenly between the two bars. The driver stiffness
  moves by 0.6–5.2 %. At seeds 0 and 1 the blank and over runs end at the same device (largest
  difference 0.006 in a stiffness, 0.002 in a rest length); at seeds 2–4 they differ by up to 0.08 and 0.04.
- *Transients on blank and over.* Seeds 2, 3 and 4 of both families pass through a transient in the first
  20 or so epochs: stored peak task error 111, 42 and 193 from blank and 21, 35 and 1020 from over, against
  1.3–2.3 at the start. Seeds 0 and 1 have none. The seeds without a transient are the ones where blank and
  over end at the same device.
- *Bistable.* On the three passing seeds the driver stiffness rises to 0.16–0.26 and the mean bar
  pre-compression stays at 0.082–0.089. Seeds 2 and 3 end with one rest state. Seed 4 ends with **two rest
  states** (readouts +0.025 and −0.020 at neutral inputs) and a hysteresis loop of width 0.34 under a
  common sweep of the inputs, yet each of the eight inputs has exactly one reachable state (readouts +0.0170,
  −0.0159, −0.0208, +0.0130, −0.0133, +0.0207, +0.0157, −0.0164).
- *Bistable, failing.* Seeds 0 and 1 end with the driver stiffness at its lower bound 0.010, two states for
  every input and task error 1.03.
- Six cloud-trained devices, passing and failing, were re-validated on the local machine (Windows, same
  numpy and scipy versions): same sep_oi to six digits, same state counts. (A check run by hand; it has no
  committed row. The reviewer repeated it independently on four devices.)

**How the bistable starts split.** Driver stiffness against epoch (0 / 50 / 500 / 1000 / 2000):

| presentation | seed | class | κ at 0 | 50 | 500 | 1000 | 2000 | largest stored task error |
|---|---|---|---|---|---|---|---|---|
| sequence | 0 | NONE | 0.058 | 0.010 | 0.010 | 0.010 | 0.010 | 1.6 |
| sequence | 1 | INVALID | 0.047 | 0.010 | 0.010 | 0.010 | 0.010 | 1.5 |
| sequence | 2 | PASS | 0.054 | 0.133 | 0.201 | 0.232 | 0.259 | 461 |
| sequence | 3 | PASS | 0.042 | 0.133 | 0.201 | 0.229 | 0.249 | 356 |
| sequence | 4 | PASS | 0.054 | 0.136 | 0.147 | 0.152 | 0.156 | 1396 |
| per input | 0 | PASS | 0.058 | 0.010 | 0.010 | 0.087 | 0.196 | 1.6 |
| per input | 1 | PASS | 0.047 | 0.010 | 0.010 | 0.111 | 0.208 | 1.5 |
| per input | 2 | PASS | 0.054 | 0.112 | 0.197 | 0.230 | 0.259 | 90 |
| per input | 3 | PASS | 0.042 | 0.111 | 0.196 | 0.227 | 0.250 | 238 |
| per input | 4 | NONE | 0.054 | 0.037 | 0.010 | 0.010 | 0.010 | 1300 |

(Error is stored every 10th epoch, so these peaks are lower bounds. The reviewer re-ran 50 epochs of
sequence seed 2 and found a peak of 605 at epoch 12.)

- The five runs that are passing by epoch 500 all had a transient in the first 20 epochs (stored error 60
  to 700 times the start).
- Four runs had no transient and were at the stiffness bound by epoch 50. Two of them (per-input seeds 0
  and 1) left the bound between epochs 500 and 1000 and passed. The other two (sequence seeds 0 and 1) were
  still there at epoch 2000.
- Per-input seed 4 had the transient and ended at the bound with *negative* bar pre-compression
  (−0.05 / −0.09), one state per input, sep_oi −0.006.
- The two presentations disagree on three of the five seeds: 0 and 1 pass only per input, 4 passes only in
  sequence.

**Trajectory diagnostics, all 30 training runs.** Instability events (a relaxation that raised): 0. Basin
jumps in the nudge: at most 1e-4 of trials. Nudge releases that did not return to the free state: 0 on
blank and over; 0–2 per run on bistable. Free states that were folded: 0 on blank and over; 121 on
bistable seed 0 (sequence), at most 4 elsewhere. Floor exits: 0.6–2.6 % of relaxations (sequence), 1.5–7.7 %
(per input). Smallest tangent-stiffness eigenvalue of the free states: blank 0.77–0.87 in the first epoch,
never below 0.68, 0.69–0.78 in the last; over 0.56–0.69, never below 0.498, 0.68–0.79 in the last; bistable
passing runs dipped to 0.008–0.030 before ending at 0.22–0.30. Sequential presentation costs 178,017
relaxations per run, per-input 32,081.

**Does a device that became order-independent stay so?** Re-validated at epochs 500, 1000 and 1500: every
blank and over run is already PASS at epoch 500 (sep_oi +0.0298 to +0.0360) and stays PASS, with one state
per input throughout. No passing run of any family lost order-independence at a later checkpoint.

**Sequence versus per-input on blank and over.** The two presentations end at the same device (largest
parameter difference 5e-6 in stiffness, 1.5e-5 in rest length).

**Passing devices, further measurements.**
- *Parameter tolerance* (ten copies with every parameter multiplied by 1 + σ·N(0,1); the same ten draws for
  every device): fraction still passing at σ = 0.1 %, 0.3 %, 1 %, 3 %, 10 % is 1.0, 1.0, 1.0, 0.9, 0.0–0.1
  for blank and over; 1.0, 1.0, 1.0, 0.6–0.9, 0.0–0.1 for bistable-start devices.
- *Largest same-branch nudge*: 1.0 on every input of every passing device (clamping the output all the way
  to the target and releasing returns the device to its free state).
- *Multi-start minima* (cold random starts): one per input on blank and over. On bistable-start devices
  the all-up input has a second minimum, which is folded and is not reached in use; sequence seed 3 has
  one at the all-down input as well.
- *Hysteresis loop width under a common sweep*: ≤ 3e-7 on every passing device except bistable seed 4 (0.34).
- *Σk²* (conserved by gradient flow; see A5): relative change over a run −2.5e-5 to −4.5e-3. On the tuning
  seeds at η = 1 it was −1e-6, −4e-6 and −1.4e-5 at β = 0.02, 0.1 and 0.3.

**Controls (one per start and seed).**

*Matched descent* (lr 2.0, 2000 epochs, stored Stage 2 rows):

| start | sep_oi of its device | its final task error | target's sign on every input |
|---|---|---|---|
| blank, 5 seeds | +0.026 to +0.030 | 3.0 – 6.0 | no: e.g. seed 0 reads all eight inputs positive, +0.011 to +0.061 |
| over, 5 seeds | +0.026 to +0.030 | 2.9 – 5.9 | no |
| bistable, 5 seeds | +0.025 to +0.031 | 2.4e-3 – 2.4e-2 | yes (driver stiffness 0.27–0.38) |

Matched descent meets the per-seed PASS condition on all 15 starts, but on blank and over it does so only
by separation around a shifted threshold; 5 of its 15 devices have the target's sign on every input. On a
scratch seed (7, over; no committed row) the same descent converges to 6e-3 at lr 1.0 and 0.5 and settles
at 7.9 at lr 2.0, where the local rule at β 0.5, η 2.0 reaches 1.6e-2 in 600 epochs.

*Converged descent.* As run in Stage 2 it stopped at L-BFGS-B's first CONVERGENCE message. The review
showed that message is not reliable here: from bistable seed 3 the optimizer reported convergence after 15
iterations at task error 0.96, and one restart from that very point ran on to 1e-5. The control now
restarts from its best point until a restart improves it by less than 1 % (amendment A9), and was re-run
from all 15 parity-3 starts (`stage2_ceiling_recheck_rows.jsonl`, local, 4 CPU-minutes):

| start | stored Stage 2 rows: sep_oi / task error | re-run with restart confirmation: sep_oi / task error | restarts needed |
|---|---|---|---|
| blank, 5 seeds | +0.0328 to +0.0336 / 1e-10 – 3e-4 | +0.0327 to +0.0336 / 2e-7 – 4e-4 | 1–2 |
| over, 5 seeds | +0.0334 to +0.0336 / 8e-9 – 1.4e-5 | +0.0334 to +0.0336 / 9e-11 – 1.4e-5 | 1 (seed 4: still improving at 1e-10 after 9) |
| bistable 0 | +0.0122 / 0.29 | +0.0122 / 0.29 | 1 |
| bistable 1 | +0.0335 / 1.4e-6 | +0.0335 / 1.4e-6 | 1 |
| bistable 2 | −0.0002 / 1.00 (κ at 0.010) | −0.0003 / 1.00 (κ at 0.010) | 1 |
| bistable 3 | **−0.0002 / 0.96 (κ at 0.010)** | **+0.0335 / 1.0e-5 (κ 0.98)** | 2 |
| bistable 4 | −0.0004 / 1.00 (κ at 0.010) | −0.0004 / 1.00 (κ at 0.010) | 1 |

With restart confirmation, converged descent passes from 13 of the 15 starts (bistable: seeds 0, 1 and 3)
and is stuck on the decoupled plateau from bistable seeds 2 and 4, where a restart changes nothing. Seed
0's end point (error 0.29) is not a stationary point either: the reviewer measured a projected gradient of
about 3.9 there with the loss rising for any small step along it, a discontinuity of the objective.
No verdict depends on this control: offline descent reaches a passing device from every start by matched
descent.

### Stage 3 — XOR, secondary (two inputs, d = 0.4, seeds 0–4, frozen configuration; 45 cells, 119 s)

Triggered because a sequential-presentation family passed Stage 2. No start already separated (sep_oi
−0.010 to −0.064), so none was dropped. Alignment at init: sign-match 1.00 on blank and bistable; on over
it is 0.86–0.93 on seeds 0, 2 and 4, below the 0.95 that Stage 0 required of the parity-3 starts (no gate
was defined for XOR); ρ 0.928–1.000.

| start | PASS | sep_oi of passing seeds | final task error | driver rest-length offset learned | bar pre-compression L / R |
|---|---|---|---|---|---|
| blank | 5/5 | +0.0325 to +0.0336 | 7e-8 – 2.5e-3 | +0.091 to +0.131 | 0.091–0.105 / 0.079–0.108 |
| over | 5/5 | +0.0325 to +0.0335 | 8e-6 – 3.0e-3 | +0.080 to +0.106 | 0.095–0.115 / 0.060–0.093 |
| bistable | 1/5 (seed 3) | +0.0306 | 5.0e-3 | +0.104 | 0.077 / 0.095 |

The hand-built XOR reference uses a driver offset of +0.2; the learned devices use about half that. All 11
passing devices have the target's sign on every input. The four failing bistable seeds end with the
driver stiffness at 0.010 (class NONE, task error ≈ 1.0); two of them, seeds 2 and 4, had a transient
(stored peaks 77 and 898). The passing seed, 3, sat at the bound from epoch 200 to 1200 and then left it
(0.088 at epoch 1400, 0.152 at 2000), in sequential presentation. Converged descent (stored rows, first
CONVERGENCE message) passes from all 15 XOR starts (sep_oi +0.0334 to +0.0336); matched descent passes on 13
and decouples on bistable seeds 2 and 4. Tolerance of the passing XOR devices: 1.0, 1.0, 1.0, 0.6–0.9,
0.4–0.7 at σ = 0.1 % … 10 %.

### Compute

Stage 0 ran locally on two cores. Stages 1–3 ran on four AWS spot instances (32 virtual CPUs each), 55
instance-minutes in total, about 1 USD at the day's spot price; all four terminated themselves and were
confirmed terminated. Tuning used 35 minutes of instance time against a four-hour limit, the headline 6
minutes against three hours. 20.0 CPU-hours across the 306 cloud cells. The post-review re-run of the
converged control and the two added references ran locally (about 5 CPU-minutes).

### Found along the way

- **The converged control had two ways of reporting a false negative.** First: `mech_ceiling` handed
  L-BFGS-B a raw loss of about 1e-4, below the optimizer's absolute stopping tolerances; from a bistable
  start it reported convergence after 3 iterations at task error 1.15. Found on a scratch seed before any
  control ran, fixed with a scale-free objective (A8). Second, found by the review after the headline: even
  on the scale-free objective, L-BFGS-B's CONVERGENCE message appears at non-stationary points, and the
  saturation test trusted it. Fixed with restart confirmation (A9). Both are pinned by unit tests; both
  defaults are off, so no earlier number can move.
- **A cold start is not a reset.** Applying an input to the as-built shape in one jump can land the device
  in a folded state (the driver bond reversed). The pilot's unexplained "second state" was this.
- **`settle()` stalls at the floating-point floor** on about 2–3 % of relaxations on this device. It now has
  an opt-in exit that returns the point if it is a minimum; the default is unchanged.
- **Moves between unequal inputs** are where those stalls occur; a common sweep never triggers one.
- **Resume broke on a half-written row.** The boot script copies the rows file while the driver appends to
  it, so a relaunch could meet a truncated last line and crash. Found by the review; fixed and tested. The
  committed rows are complete.

---

## Interpretation

**1. The local rule learns parity-3 on a passive spring device, and the result does not depend on input
order.** From a device with no pre-compression and from one with twice the right amount, on five seeds
each, the rule ends at a device with one state per input, the right sign on every input, and a separation
within 12 % of the hand-built reference, at 30 times the readout floor. This is the first PASS on a parity
task in this project. The device stays single-valued throughout (one equilibrium branch per input, every
nudge on the same branch, smallest eigenvalue never below 0.49), which is the condition every published
guarantee for two-phase learning assumes. It is *not* small-step gradient following at the frozen step
size: six of the ten runs first pass through a transient in which the stored error peaks at 15 to 450
times its starting value. The
evidence for learning in the quiet regime is the tuning data, where 66 of 66 blank and over cells at η ≤ 1
pass with an error that never rises — on three tuning seeds, not the headline five.

**2. What is learned is mostly one number, and the targets point at it.** The topology, the summing node,
the sliders, stiffnesses near the reference's and a stiff driver are all supplied. The targets are the
reference's own class levels. The window that passes is wide: in the pilot's scan the reference geometry
clears the PASS bar for bar pre-compression from 0.04 to 0.15. The rule moves the mean pre-compression
from 0 or 0.20 to 0.10, the value the targets encode, and it does so through rest lengths; the one
stiffness-only configuration tried fails. That is a legitimate PASS on learnability. It is not evidence
that the rule discovers structure.

**3. Sequential presentation costs nothing when the device is single-valued.** One device shown inputs
in random order and eight private copies end at the same parameters to 1e-5. The eight-copy protocol
that produced B3's hysteretic separation is harmless here because there is only one state to be in.

**4. From a soft-driver, bistable start the rule is unreliable, and the mechanism is not established.**
What is established: lowering the driver stiffness disconnects the snap unit from the inputs, sends every
readout to zero and cuts the task error from 1.2–2.1 to about 1.0. That direction is the gradient at the
start (alignment ρ ≥ 0.98), and all 33 small-step tuning cells follow it to the stiffness bound. At η = 2
outcomes split: 3 of 5 seeds in sequence, 4 of 5 per input, 1 of 5 on XOR. Runs reach a passing device
by two routes, an early transient that leaves the driver stiffer, and a later departure from the bound
after hundreds of epochs. Neither is reliable: a transient is neither necessary (per-input seeds 0 and 1)
nor sufficient (per-input seed 4, XOR seeds 2 and 4), and the bound holds some runs for 2000 epochs and
releases others. Offline descent is exposed to the same plateau and splits too (matched descent 5 of 5,
converged descent 3 of 5). The pre-registered verdict is AMBIGUOUS, and that is the right word. No
published guarantee covers this regime.

**5. The two presentations differ only from the bistable start, and in both directions.** Seeds 0 and 1
pass only per input; seed 4 passes only in sequence. Five seeds cannot rank the two. The plateau is not
absorbing under either: per-input runs left it in Stage 2, sequential runs left it in tuning (β 0.3) and on
XOR.

**6. A learned device can be bistable at rest and still order-independent.** Bistable seed 4 has two rest
states and a wide hysteresis loop, and one state for each of the eight inputs. The PASS bar as registered
allows this; the hand-built REF-bistable is the same class. Anyone who needs a single-valued response to
*intermediate* inputs needs a stricter bar than the one used here.

**7. What this changes about Experiment B — a proposal, awaiting the owner.** B, B2 and B3 stand as
measured.
- *Now in committed, tested code:* the snap device separates parity-3 with one equilibrium per input at
  d = 0.268 and d = 0.134, with every parameter inside B's bounds. B's foreclosure was measured at d ≤ 0.2.
- *Not shown:* that the 4×4 lattice cannot contain such an element. B trains rest lengths between 0.1 and
  5, so pre-compressed bonds were inside its search space; what B and B2 show is that descent and a
  gradient-free search did not find a separating configuration there. Nor is it shown that the rule
  *learns* at small deformation: the headline is at d = 0.6, an amplitude at which B's own lattice is
  multistable.
- *Proposed wording:* "B's foreclosure is a statement about the 4×4 triangulated lattice with a corner-node
  readout, under the optimizers tried. It does not extend to passive spring media: a 9-node device with
  one pre-compressed truss separates parity-3 with one equilibrium per input at the same deformation
  scale, and at d = 0.6 the same local rule learns it." The README's "the wall is deeper than passivity"
  and the first leg of the commons' pincer lesson say more than that. The README's B paragraph and B's
  findings have not been edited.

**8. What is not claimed.**
- *Novelty of the device.* Parity from one element with an N-shaped characteristic dates to 1988 in
  electronics, mechanical full adders exist, and the single-valued condition under a stiff driver is
  textbook. Searches found no report of parity learned by a local rule in a physical network, of parity
  read from one displacement-driven snap element, or of a trained mechanical device tested for
  order-independence, but four close papers were seen only as abstracts
  (`reports/Physical learning literature since 2023.md`). No novelty sentence should be written before
  they are read.
- *A gradient theorem.* The rule is coupled learning. Its alignment with the gradient was measured at init
  (ρ ≥ 0.999 where gated); the equilibrium-propagation theorem does not cover it.
- *An advantage over offline descent.* Converged descent reaches the reference separation from every
  single-valued start, with lower error than the rule. Matched descent's large final error at lr 2.0 is its
  own step-size limit, as in B0.
- *Hardware readiness.* The simulation has no noise, friction or contact, and its nodes ride on ideal
  sliders. The trained devices survive 1 % parameter error and mostly 3 %; a 10 % error breaks nearly all
  of them, which is expected because 10 % of a rest length is the whole pre-compression. The output is
  5.6 % of the input amplitude, so the device cannot drive a second stage.
- *Scale.* One snap unit, three inputs. Nothing here says whether a lattice of such units learns.

**9. Limits of this run.** Tuning used three seeds, and the frozen step size sits in a narrow window
(η = 1 never leaves the plateau from a bistable start, η = 3 diverges) where the first epochs are
large-step transients even on the easy starts; the bistable counts are sensitive to it. Blank and over
share stiffness draws. Five seeds per cell. The lower stiffness bound (0.01) is where the failing runs end,
and the folded state that makes one seed INVALID appears only there. Peak errors come from histories stored
every 10th epoch. The converged control in the stored Stage 2 and Stage 3 rows stopped at the optimizer's
first convergence message; the parity-3 re-run with restart confirmation is a separate file.

**10. Next, in order of value.**
1. Owner decisions: sign off or amend the design and its tables; the wording of B's scope.
2. Read the four close papers in full; then decide what, if anything, is claimed as new.
3. A headline at η ≤ 1 on fresh seeds (5 and up), for the two single-valued starts: the tuning data say it
   passes without transients, and that would be the result the theory actually describes.
4. Learning at small deformation (d = 0.134, from a blank start scaled the same way): the step that would
   connect this result to B's regime directly.
5. Read noise and parameter error during *training* on this device (B0-noise's method): the passing
   devices tolerate the largest nudge, which is what the noise result needs.
6. A remedial rule for the bistable start, now that the baseline rule's behaviour there is characterized:
   a stiffness floor that keeps the device coupled, or annealed noise (B0-anneal's NOISE-HELPS).
7. Two or more snap units: does the rule still find a working device when the units must share the work?

---

## Corrections after review (2026-12-25)

Against the first draft of this document (commit `f659a29`):

- **Converged control.** "Passes on 12 and stops on the decoupled plateau on three bistable starts" and
  "quasi-Newton 2/5" were artifacts of a false convergence on bistable seed 3. Corrected to 13 of 15 and
  3 of 5 from a re-run with restart confirmation; code fixed (A9).
- **Presentations.** The draft said per-input runs leave the plateau and sequential runs do not, and that
  this ran "opposite to the worry that motivated sequential presentation". Sequential runs leave it too
  (tuning at β 0.3, XOR seed 3), and seed 4 goes the other way. Rewritten (Interpretation 5).
- **Escape mechanism.** The draft attributed escape to an early large step and said the device "becomes a
  hard device" past a driver stiffness of about 0.1. A transient is neither necessary nor sufficient, and
  the pilot's own loop widths (0.61 at κ 0.10) contradict the threshold. Rewritten (Interpretation 4).
- **Transients on the easy starts** were not reported, and Interpretation 1 called the headline regime the
  one "where two-phase theory applies" without that qualification. Added and rewritten.
- **"The rule finds the design a person would"** overstated what was learned. Rewritten (Interpretation 2).
- **B's scope.** The draft's proposed wording asserted that a triangulated lattice "has no element with a
  non-monotone response", which was never measured, and ignored that B's result is at d ≤ 0.2 and this
  headline at d = 0.6. The design required a small-deformation reference in committed code before anything
  was said about B; it has now been added (A10) and the proposal narrowed (Interpretation 7).
- **Wrong numbers.** Bistable starts have two states for six inputs, not for every input. Divergent tuning
  runs had up to 2308 instability events, not 866; the η = 3 runs had up to 304. A second folded minimum
  also exists at the all-down input on one device.
- **Loose statements tightened.** Peak errors are from subsampled histories. "Stiffnesses alone never"
  rests on one configuration. Matched descent passes on blank and over by a shifted threshold, not by
  sign. Scratch-seed and by-hand checks are marked as having no committed row. XOR alignment on the over
  family is below the parity gate on three seeds. "Matched" is matched to within a factor of 0.75–1.31.
- **Code.** Resume now survives a truncated last row. Five smaller items the review raised were fixed
  later the same day, each with a test (design amendment A11). None changes a number in this document.
  - The audit log counted an update whose trial was then discarded because releasing the nudge raised.
    It now counts an update only when the trial is kept. No relaxation raised in any headline, XOR or
    η ≤ 2 tuning run; one or more did in 33 divergent tuning runs (η ≥ 3), where the count may have been
    high. Rows store only the audit fraction and the both-axes flag, which this cannot change. (The first
    version of this list said "0 such events in every run here"; that was true of the headline only.)
  - The launcher now checks the configs file name it writes into the boot script.
  - Every new row is stamped with the commit of the code that produced it, and the launcher refuses to
    launch code that is not exactly a commit. The rows reported above predate this and carry no stamp;
    the code each cloud run used is stored in the bucket beside its results.
  - A worker process killed by the operating system is now an errored row for the cell it held. Before,
    the stage would have waited for it until the instance's shut-off timer. It did not happen in any run.
  - The claim that the converged control's default path is unchanged is now a test: the control as it
    was before Experiment C runs beside the current one and must give the same answer to the last bit.
