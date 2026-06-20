# DEVLOG

Dated, harvest-discoverable notes for the commons (`../00-shared-harness`). Newest first.

## 2026-06-20 — coupled-learning + elastic harness promoted to the commons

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
