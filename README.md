# Coupled-Learning Networks

Decentralized, **physics-driven** learning in passive physical networks. The question this project
answers: *when a network adapts to a task, **who computes the weight update?*** If a CPU optimizer does
it, the substrate is a peripheral. The goal is a rule where every weight change is derivable from
quantities **physically local** to each element — the substrate's own physics performs the update.

This is project `01` (the flagship) of the **physical-learning-substrates** portfolio, branching from
the co-located ionic computing line. It contains two experiments in two media.

## Status

| Experiment | Substrate | Task | Verdict |
|---|---|---|---|
| **A** | resistor / flow network (scalar potential) | allostery + regression | **PASS** — the physics computes the update |
| **B** | 2D nonlinear spring network (signed displacements) | parity-3 | **FORECLOSE-REPRESENTABILITY** at d = 0.1 (2026-11-06 correction: the June "multistability" leg was a solver artifact; see B3 for the measured version) |
| **B2** (2026-11-05) | same lattice, offline representability re-probe | parity-3 | **FORECLOSE-REPRESENTABILITY-CONFIRMED** — B's foreclosure is not a budget/objective artifact |
| **B3** (2026-11-06) | same lattice, parity-3 vs deformation, multistability *measured* (multi-start minima) | parity-3 | **FORECLOSE-REPRESENTABILITY (d ≤ 0.2) · MULTISTABLE-HYSTERETIC (d ≥ 0.3)** — the rule's readouts separate at d = 0.5 on 3/3 seeds, but only as basin selection; lowest-energy minima never separate |
| **B0** (2026-11-06) | 2D spring network, local rule vs ceiling + matched GD | mechanical allostery: attenuate / amplify / invert | **PASS / AMBIGUOUS / PASS** — the rule learns at network scale (incl. a sign inversion), beats matched-budget GD in 7/9 cells, no instability |
| **B0-noise** (2026-11-06) | same, read noise in the two bond reads | amplify | **H5-MECHANISM-CONFIRMED** — independent-read wall at σ = 1e-3 (β 0.05) / 1e-2 (β 0.2), common-mode never; noise-helps transient below the wall |
| **B0-anneal** (2026-11-08) | same, read noise annealed to zero | amplify | **NOISE-HELPS at β 0.05** (annealed final 4–8× below clean, every seed) · **NOISE-HURTS at β 0.2** (anneal started at 27× the signal) |
| **A2** (2026-11-06) | heterogeneous resistor net; Poiseuille law | β-law; A's tasks | **1 − ρ ∝ β^2.00**; Poiseuille **PASS** on both tasks |
| **C, Arm 1** (2026-12-25) | 9-node spring device with one pre-compressed (snap) truss; one device, inputs in sequence | parity-3, read order-independently (XOR secondary) | **PASS** from a blank start and from an over-compressed start (5/5 seeds each; XOR too) · **AMBIGUOUS** from a bistable, soft-driver start (3/5) — design and verdict tables not yet signed off by the owner |

**Experiment A (PASS).** A passive resistor network, trained only by the local two-phase
coupled-learning rule, reaches the offline optimizer's error on allostery and regression, and its
per-step update equals the true loss gradient as the nudge `β→0` (sign-match 1.0, ρ 1.0). The audit log
confirms 100% physics-local updates. *The dual-role learning thesis is real in a substrate.* (Positive
conductances obey the maximum principle, so A is deliberately **not** for parity.)

**Experiment B (FORECLOSE-REPRESENTABILITY; corrected 2026-11-06).** The signed/non-monotone elastic
substrate does **not** clear the parity-3 wall: the offline optimizer cannot represent parity-3 anywhere
swept (deformation `d`, asymmetry `α`, network size, random inits → separation always negative). The June
2026 headline also reported a *multistability* leg (jump rates 0.19–0.26, "the two-phase rule becomes
ill-defined where the lattice buckles"); that leg was a **solver artifact** — the free-phase Newton solve,
cold-started from the reference geometry, failed its line search on pre-stressed lattices whose equilibria
are unique and stable. Under the corrected seam every jump rate is 0.00 and the verdict at d = 0.1 is
FORECLOSE-REPRESENTABILITY. **Experiment B3** then measured multistability directly (multi-start minimization
of each learned configuration) across d = 0.1–0.5: minima are unique at d ≤ 0.2 and parity is
unrepresentable there; at d ≥ 0.3 each pattern has 2–5 minima, the local rule's own readouts separate
parity-3 (all seeds at d = 0.5), and the separation vanishes when each pattern is placed in its lowest-energy
minimum — a hysteretic basin selection, not a property of the lattice. Both halves of the June "pincer" are
now data, in corrected form. The *mechanism* is sound — the keystone confirms the local rule equals the true
gradient (ρ 1.0). → **The wall is deeper than passivity**; escalate to project `03` (energy-based/Ising).
*(2026-12-25: Experiment C proposes narrower wording for that last sentence — see its findings,
Interpretation 7. Awaiting the owner; not changed here.)*
See `docs/superpowers/specs/2026-06-19-experiment-b-findings.md` (with its 2026-11-06 addendum).

**Experiment B2 (re-probe, 2026-11-05; re-run 2026-11-06).** B's representability leg rested on a fixed-scale
MSE target, plain gradient descent and a fixed budget — the three ingredients the portfolio commons has since
identified as able to manufacture a false foreclosure (`foreclosure-can-be-a-budget-artifact`). B2 re-probes
it with a scale-free objective (the Walsh **parity purity** of the readout), L-BFGS with a budget-saturation
trace, a gradient-free optimizer, and the untrained lattice's Walsh spectrum vs deformation. Result: the
parity channel grows as `d³` against a linear channel `∝ d` for d ≤ 0.2; optimizing rest lengths and
stiffnesses raises the parity coefficient to ~1.5 lattice units and the purity to 0.70, and **all 42 offline
optima still have negative separation** — a representability wall, not an instability wall (the first run's
"every optimum pinned on the buckling boundary" was the solver artifact and is withdrawn). See
`docs/superpowers/specs/2026-11-05-experiment-b2-findings.md` (with addendum); the restart evaluation and
ranked roadmap are in `2026-11-05-project-status-and-roadmap.md`.

**Experiment B0 (2026-11-06).** The positive control B never ran: on *mechanical allostery* the local rule
learns at network scale, 100 % physics-local — attenuation to ~1e-3 normalized error, amplification to
5e-5 – 3e-3, and a **sign inversion** of the allosteric response (which needs pre-stress / geometric
nonlinearity) to ~5e-3 — beating matched-budget offline GD in 7 of 9 cells (30–100× on inversion) with no
instability at any deformation probed. A read-noise sweep on the same task confirms the commons' H5
two-read fragility mechanism on an elastic substrate, with the independent-read wall scaling with β — and an
**annealed** read noise of ~10× the per-bond contrast ends 4–8× *below* the clean run (commons
`noise-as-resource`, first positive use of read noise in the two-read family). B0 also exposed the cold-start solver artifact that had produced B's
"multistability" and B0's own first-run "buckling"; the seam now warm-starts and falls back to a damped
minimizer (`settle()`), and stability is *measured* (smallest tangent-stiffness eigenvalue) rather than
inferred from crashes. See `docs/superpowers/specs/2026-11-06-experiment-b0-findings.md` and
`2026-11-06-experiment-b0-noise-findings.md`. The Experiment C design (`2026-11-06-experiment-c-design.md`)
proposes embracing bistability deliberately.

**Experiment C, Arm 1 (2026-12-25).** The first PASS on a parity task. A 9-node spring device with one
pre-compressed two-bar truss represents parity-3 by construction (hand-built reference: separation +0.0336,
one state per input). Operated as one device that is shown inputs one after another, and judged by a
validator that computes every state each input can be found in, the local two-phase rule learns parity-3
from a device with no pre-compression and from one with twice the right amount: 5 of 5 seeds each,
order-independent separation +0.030 to +0.034, right sign on every input, 100 % physics-local. What it
learns is mostly one number: the topology and a stiff driver are supplied, and the rule moves the bars'
mean pre-compression from 0 or 0.20 to 0.10, the value the targets encode. At the frozen step size several
runs pass through a large early transient; at smaller steps the tuning runs learn without one. From a
*bistable*, soft-driver start the result is AMBIGUOUS (3 of 5 seeds): a nearby trivial solution, softening
the driver until the snap unit is disconnected, is the gradient direction at the start, and which runs get
away from it varied with seed, step size and presentation. XOR (secondary) repeats the pattern. The
device also separates parity-3 by construction at d = 0.134, inside Experiment B's deformation range.
Stages were pre-registered (gates, tuning on separate seeds, a frozen configuration, a headline run once)
and the branch was independently reviewed; the owner has not yet signed off the design. See
`docs/superpowers/specs/2026-12-25-experiment-c-arm1-findings.md`, the design beside it, and the
literature review in `reports/`.

**Why the keystones hold (commons lesson `gradient-flow-is-the-ep-license`).** Both substrates are genuine
gradient flows — the resistor net minimizes a co-content, the spring net its elastic energy — which is
what licenses the equilibrium-propagation guarantee that the local contrast *is* the gradient as β→0.
A driven / non-variational steady state would void it even at 100 % physics-local.

## The shared harness

Both experiments share the same loop and audit: *clamp inputs (free phase) → relax to equilibrium →
clamp inputs+outputs (nudged phase) → relax → update each weight from the LOCAL difference between the
two relaxed states → score.* The constitutive law is pluggable; the learning rule and the verdict are
shared. (The canonical extraction into the commons, `00-shared-harness`, happened in the June 2026
promotion; this repo keeps its own copy.)

## Structure

**Experiment A (resistor):**

| File | Responsibility |
|---|---|
| `solver.py` | Batched Newton/Laplacian equilibrium solve + the `relax` seam |
| `network.py` | Constitutive laws (resistor, Hagen–Poiseuille), `Network`, grid builder |
| `coupled_learning.py` | The two-phase coupled-learning rule (scalar/voltage) |
| `experiment_a.py` | Driver: train, compare to baseline, emit verdict + JSON |
| `experiment_a2.py` | β-law on a heterogeneous net (1 − ρ ∝ β²) + the Hagen–Poiseuille law run as a headline |

**Experiment B (elastic):**

| File | Responsibility |
|---|---|
| `spring_network.py` | 2D spring energy/force/tangent-stiffness (smoothed tension–compression asymmetry) + triangulated builder |
| `mechanical_solver.py` | Damped-Newton energy minimization + line-search guard + basin-jump detection; `settle()` (LM-damped, finds minima through snaps — Experiment C entry point) |
| `mechanical_learning.py` | The two-phase mechanical rule (learns stiffness `k` and rest length `ℓ`) |
| `experiment_b.py` | Crash-tolerant driver: train, baseline, five-way verdict + JSON (alignment certified at init; reports η/β) |
| `parity_analysis.py` | Walsh decomposition of the 3-input readout: `parity_purity` (scale-free parity content) + its gradient |
| `experiment_b2.py` | Offline representability re-probe: purity / MSE under L-BFGS-B, DE, saturation trace, `verdict_b2` |
| `experiment_b3.py` | Parity-3 vs deformation with multistability measured: `validate()` (multi-start `settle()`, distinct minima, lowest-energy readout, min eigenvalue), `verdict_b3` |
| `experiment_b0.py` | Mechanical allostery: local rule vs converged ceiling (`mech_ceiling`) and matched-budget GD; trajectory diagnostics; d-map; `verdict_b0` |
| `experiment_b0_noise.py` | Read noise in the two bond reads (independent vs common-mode) × β; `verdict_b0_noise` (H5 mechanism) |
| `experiment_b0_anneal.py` | Clean vs constant vs annealed read noise at each β's wall; `verdict_b0_anneal` (noise-as-resource) |
| `snap_device.py` | Experiment C's device: three inputs summed onto a driver spring that pushes a pre-compressed two-bar truss; reference devices and the three starting families |
| `device_protocol.py` | How a possibly bistable device is operated (rest states, quasi-static moves, never a cold start) and the order-independence validator (`validate_device`: every reachable state per input) |
| `device_learning.py` | B's local rule with ONE device state and inputs presented in sequence (`train_mech_device`); alignment at init; largest same-branch nudge |
| `experiment_c.py` | Staged driver: gates, tuning, frozen configuration, headline, XOR; cells across processes with JSONL resume; `verdict_c` |
| `infra/` | AWS spot launcher for Experiment C's stages (one instance per run, self-terminating); `results/experiment_c/` holds the rows |

**Shared:**

| File | Responsibility |
|---|---|
| `tasks.py` | A: allostery/regression + verdict. B: parity-3 task, two-sided separation, `verdict_b`, `verdict_b2`. C: snap-device parity task, `classify_c_seed`, `verdict_c` |
| `baselines.py` | Offline adjoint-gradient baselines (linear A; implicit-function-theorem B via `mech_readout_adjoint`, any readout loss) + gradient-alignment |
| `audit.py` | The "who computes the update?" provenance hook, projected onto the commons' two axes (gradient source × write mechanism) |
| `docs/superpowers/` | Design specs, implementation plans, and findings |

## Running

```bash
pip install -r requirements.txt
python -m pytest -q          # the full test suite (one module per source module)
python experiment_a.py       # Experiment A: prints a table + writes experiment_a_results.json
python experiment_b.py       # Experiment B: prints a per-seed table + writes experiment_b_results.json (~1 min)
python experiment_b2.py      # Experiment B2: offline representability re-probe + Walsh spectrum (~28 min)
python experiment_b3.py      # Experiment B3: parity-3 vs deformation, multistability measured (~2 min)
python experiment_b0.py      # Experiment B0: mechanical allostery, local rule vs ceiling + matched GD, d-map (~26 min)
python experiment_b0_noise.py  # read-noise sweep on B0's amplify task (~14 min)
python experiment_b0_anneal.py # annealed read noise (clean / constant / annealed), ~6 min
python experiment_a2.py      # Experiment A2: beta-law + Poiseuille headline (~1 s)
python experiment_c.py --stage 0 --nproc 2   # Experiment C gates: references, starts, alignment (~3 min); each row records the commit that produced it
python experiment_c.py --stage 2 --nproc 8   # Experiment C headline at the frozen configuration (2.6 CPU-hours;
                                             # --out results/experiment_c/stage2_rows.jsonl only re-prints the stored run)
```

**Stack:** Python, numpy, scipy (L-BFGS-B / differential evolution in B2), pytest. The true gradients
are hand-written adjoints (no deep-learning framework), each cross-checked against finite differences.
The spring kernels are vectorized over bonds (Experiment B runs in ~1 min).

## Method discipline

Compute/simulation first; foreclosure is a valid, cheap outcome; observation is kept separate from
interpretation; the offline-optimizer baseline is reported every time; pass/fail criteria are
pre-registered; the smoke test asserts a *valid* verdict, never a specific one. Per experiment, the
`docs/superpowers/specs/` folder holds the design spec and findings; `docs/superpowers/plans/` holds the
implementation plan.

## References

- Stern, Hexner, Rocks, Liu — *PRX* 11, 021045 (2021), "Supervised learning in physical networks."
- Dillavou, Stern, Liu, Durian — *Phys. Rev. Applied* 18, 014040 (2022), "Demonstration of
  decentralized, physics-driven learning."
- Rocks, Pashine, Bischofberger, Goodrich, Liu, Nagel — *PNAS* 114 (2017), allosteric/mechanical network
  tuning (background for Experiment B).
- Stern & Murugan — *Annu. Rev. Condens. Matter Phys.* 14 (2023), "Learning without neurons."
- Scellier & Bengio (2017), "Equilibrium propagation."
- Portfolio commons: `bshepp/physical-learning-commons` (`BULLETIN.md`, `synthesis/lessons-ledger.md`) —
  the lessons B2 and the two-axis audit adopt.

## License

Apache License 2.0. See [LICENSE](LICENSE). Copyright 2026 Brian Sheppard.
