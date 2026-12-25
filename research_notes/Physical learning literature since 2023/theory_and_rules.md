# Theory and learning rules of local, physics-driven learning (January 2023 to December 2026)

Compiled 2026-12-25. Status tags: **[PR]** peer-reviewed, **[PP]** preprint (or no journal listed), **[prior art]** pre-2023.
Reading depth: unless noted, claims from 2025-26 papers come from a small-model summary of the arXiv abstract or HTML page, not from a line-by-line reading. Long pages were often read only in part. Check any load-bearing equation against the paper before relying on it.

## Which new learning rules or generalizations have appeared since 2023, and what do they require and claim?

### Takeaway
Since 2023 the main extensions of equilibrium propagation (EP) and coupled learning (CL) cover time-dependent (Lagrangian, damped, Hamiltonian) dynamics, non-reciprocal and driven systems, finite-temperature and quantum systems, finite or complex nudges, and clamp-to-target variants. Each one buys generality with an extra physical requirement, such as time reversal, a feedback term for the non-reciprocal part, detailed balance, or extra state storage.

### Cited Findings

**Nudge-design variants (static, energy-based)**
- Holomorphic EP. Laborieux and Zenke, arXiv:2209.00530 (NeurIPS 2022) [PR, prior art]. Requires a holomorphic energy function, complex-valued nudges on a circle of radius |β| inside the region where the fixed point exists, and relaxation much faster than the nudge oscillation. Claims the exact gradient at finite |β| as a Fourier coefficient; with N=2 points the estimator equals symmetric EP. It breaks down when the nudge path enters regions with no stable equilibrium. — [arXiv](https://arxiv.org/pdf/2209.00530)
- Jacobian homeostasis. Laborieux and Zenke, "Improving equilibrium propagation without weight symmetry through Jacobian homeostasis", ICLR 2024, arXiv:2309.02214 [PR]. For non-symmetric networks, finite nudge can be handled by a Cauchy integral, but asymmetry still biases the gradient; a homeostatic penalty on Jacobian asymmetry reduces the bias (reported up to ImageNet 32x32). — [arXiv](https://arxiv.org/abs/2309.02214)
- Comparative study. Scellier, Ernoult, Kendall, Kumar, "Energy-based learning algorithms for analog computing: a comparative study", NeurIPS 2023, arXiv:2312.15103 [PR]. Compares contrastive learning, positively nudged, negatively nudged and centered EP, and coupled-learning rules (P-CpL, N-CpL, C-CpL) on simulated deep convolutional Hopfield networks. In the numbers below, "CL" means their contrastive-learning baseline; elsewhere in these notes CL means coupled learning. Test error on CIFAR-10: CL 31.4%, P-EP 72.6%, N-EP 11.9%, C-EP 11.1%, P-CpL 46.9%, N-CpL 13.5%, C-CpL 14.9%. CIFAR-100: C-EP 37.0%, C-CpL 46.5%, N-EP 44.7%, P-EP 89.4%. Centered EP is best overall; negative nudging beats positive. — [arXiv HTML](https://arxiv.org/html/2312.15103v1)
- Target-clamped contrastive learning. van Waarde, Scellier, Nguyen, "Target-Clamped Contrastive Learning in Nonlinear Resistive Networks with Monotone Elements", arXiv:2611.24162 (2026) [PP]. Clamps outputs exactly at the target (not a small nudge). Performs projected gradient descent on a contrastive function Q (clamped minus free co-content), which is nonnegative and zero exactly at interpolation; the gradient is local per resistor. Requires coercive, C2, strictly convex co-content functions and a compact convex parameter set. Q is convex with no hidden nodes; with hidden nodes it is not convex in general, but interior stationary points are global minimizers. Analysis is for a single input-output pair. — [arXiv](https://arxiv.org/html/2611.24162)

**Time-dependent dynamics**
- Hamiltonian echo backpropagation. López-Pastor and Marquardt, "Self-learning machines based on Hamiltonian echo backpropagation", Phys. Rev. X 13, 031020 (2023) [PR]. The Nature review's comparison table states it applies to lossless systems with a time-reversal operation. — [review preprint, table and ref. 37](https://arxiv.org/pdf/2406.03372)
- Lagrangian EP. Massar, "Equilibrium Propagation for Learning in Lagrangian Dynamical Systems", arXiv:2505.07363 (2025) [PP]. Extends EP to trajectories via action extremization; particularly suited to periodic or fixed initial/final conditions; no backpropagation through time; discusses dissipation. — [arXiv](https://arxiv.org/abs/2505.07363)
- Generalized Lagrangian EP. Pourcel, Basu, Ernoult, Gilra, arXiv:2506.06248 (2025, v2 2026) [PP]. Shows different boundary conditions give different algorithms, many impractical; Hamiltonian echo learning is the only instance they found that is forward-only, scales efficiently and is local. — [arXiv](https://arxiv.org/abs/2506.06248)
- Damped dynamics. Berneman and Hexner, "Equilibrium Propagation for Dissipative Dynamics", arXiv:2506.20402 (2025) [PP]. Uses an effective action for damped systems in the linear regime (damped mechanics, RLC circuits); local rules; demonstrated on temporal sound classification. — [arXiv](https://arxiv.org/abs/2506.20402)
- Related: Berneman and Hexner, "Training overdamped dynamics", Phys. Rev. E (2026), DOI 10.1103/yjh3-8pry, arXiv:2602.19122 [PR]. Existence verified by citation index only; content not read. — [OpenAlex listing](https://api.openalex.org/?oql=get%20works%20since%202025%20citing%20(W3105568359)%2C%20newest%20first)
- Dynamic network materials. S. Li and X. Mao, "In situ local learning of dynamic network materials", arXiv:2609.05977 (2026) [PP]. Trains spring constants, masses and damping using a forward input plus a time-reversed adjoint error signal; updates local to bonds and nodes. — [arXiv](https://arxiv.org/pdf/2609.05977)
- General ODE systems. Stern, Frim, Candás, Liu, Balasubramanian, "Contrastive learning in tunable dynamical systems", arXiv:2603.26969 (2026) [PP]. Extends supervised contrastive learning to coupled ODEs; states that if the dynamics break time-reversal symmetry, gradient descent on a behaviour cost cannot be carried out by a scalable process even in principle; proposes "probably approximately right" local rules with forward-propagated error. — [arXiv](https://arxiv.org/abs/2603.26969)

**Non-reciprocal, driven, thermal, quantum**
- Scurria, Vanden Abeele, Mognetti, Massar, "Equilibrium Propagation for Non-Conservative Systems", arXiv:2602.03670, ICML 2026 [PR; venue per OpenAlex]. Keeps stationary states; in the learning phase adds a term proportional to the non-reciprocal part of the interactions, which they claim gives the exact gradient; earlier non-conservative extensions did not. — [arXiv](https://arxiv.org/abs/2602.03670), [index record](https://api.openalex.org/?oql=get%20works%20since%202025%20citing%20(W3105568359)%2C%20newest%20first)
- Bösch, Gediz, Wanjura, Türeci, "Unifying Physical Backpropagation", arXiv:2608.11585 (2026) [PP]. Adjoint-method conditions for on-device gradients; recovers (quantum) EP, Hamiltonian echo backpropagation and in situ photonic methods. Linear systems allow damping or gain if reciprocity holds and admit finite-amplitude experiments; nonlinear trajectory systems need a reciprocal linearization, a time-reversal mirror and infinitesimal nudging; some non-reciprocal linear systems qualify via intertwining conditions. — [arXiv](https://arxiv.org/abs/2608.11585)
- Gandotra, Noachtar, Clerk, "Equilibrium propagation in non-equilibrium quantum systems", arXiv:2610.35585 (2026) [PP]. EP for driven-dissipative steady states with a quantum detailed balance symmetry, even without a free energy. — [arXiv](https://arxiv.org/abs/2610.35585)
- Litman, "Finite-Nudge Equilibrium Propagation in Thermal Ensembles", arXiv:2511.22024 [PP, single author]. For Gibbs ensembles, the free-energy difference J(θ)=A(θ,1)−A(θ,0) has an exact local contrastive gradient at any finite temperature and nudge. Note this is the exact gradient of J, not of the usual task loss. — [arXiv](https://arxiv.org/html/2511.22024)

**Multi-signal and other rules**
- Frequency propagation. Anisetti, Kandala, Scellier, Schwarz, Neural Computation 36, 596-620 (2024), arXiv:2208.08862 [PR]. Activation and error signals at different frequencies in one circuit; each conductance updates with the product of the two Fourier coefficients; proved to be gradient descent; argued to apply to resistive, flow and elastic networks, including nonlinear ones. — [arXiv](https://arxiv.org/pdf/2208.08862)
- Perturbative Contrastive Physical Learning. Kim, Anteneh, Klich, Pfister, Schwarz, arXiv:2606.09756 (2026) [PP]. Umbrella framework for EP and frequency propagation using contrasts from controlled perturbations; demonstrated on spring networks (bond stiffness updates) and photonic circuits. — [arXiv](https://arxiv.org/abs/2606.09756)
- Scattering/linear-wave learning. Wanjura and Marquardt, "Fully nonlinear neuromorphic computing with linear wave scattering", Nature Physics (2024), DOI 10.1038/s41567-024-02534-9 [PR]. A linear system computes nonlinear functions of inputs when the inputs are encoded in system parameters. — [Nature Physics](https://www.nature.com/articles/s41567-024-02534-9.pdf)
- Senderovich, Zigelman, Gat, "Multi-domain Local Learning in Physical Networks from Excess Entropy Production", arXiv:2612.03459 (2026) [PP]: local rule from excess entropy production, shown numerically in chemical and thermoelectric networks. — [arXiv](https://arxiv.org/html/2612.03459)
- Mei and Serra-Garcia, "Physical learning in robotic mechanisms via isostatic equilibrium propagation", arXiv:2612.23891 (2026) [PP]. Requires a mechanism isostatic under fixed inputs, small deformations, equal axial stiffness (or a compliance-weighted variant) and lockable links; then output loading gives link strains along the negative gradient with no stored state comparison. Experiment: cosine similarity 0.815-0.991 (median 0.944) to the theoretical descent direction over 68 loadings; learned AND/OR; XOR in simulation (normalized error 0.00779). — [arXiv](https://arxiv.org/html/2612.23891)
- Lin, Desai, Barrows, Caravelli, "How to train your resistive network: Generalized equilibrium propagation and analytical learning", APL Machine Learning (2026), DOI 10.1063/5.0326359 [PR]. Existence verified only; not read. — [journal PDF link](https://pubs.aip.org/aip/aml/article-pdf/doi/10.1063/5.0326359/21122007/036112_1_5.0326359.pdf)

**Prior art still central**
- Agnostic EP ("Agnostic Physics-Driven Deep Learning"), Scellier, Mishra, Bengio, Ollivier, arXiv:2205.15021 (2022) [PP, prior art]. Needs controllable parameters and a homeostatic control mechanism; the system's internal model need not be known. — [arXiv](https://arxiv.org/abs/2205.15021)

### Inferences
- For a quasi-static, reciprocal, overdamped resistor or spring simulation, none of the dynamical or non-reciprocal extensions is needed. The relevant upgrades are the nudge-design ones (centered or negative nudging, or target clamping with its own contrastive objective).

### Gaps
- No 2023-2026 paper advancing "agnostic EP" specifically was found (not searched exhaustively).
- Mechanisms that avoid storing two states (temporal or chemical) are covered by another researcher and omitted.

## When does the local contrastive update equal or align with the true loss gradient?

### Takeaway
EP with a true energy function gives the exact loss gradient as β→0; one-sided nudging has O(β) error and symmetric nudging O(β²). Coupled learning is not the same thing: a 2026 convergence analysis says it is not exact gradient flow even as the nudge shrinks, and a 2023 comparison found it consistently worse than EP on harder tasks.

### Cited Findings

**Exactness conditions**
- EP limit: lim β→0 (1/β)[∂F/∂θ at nudged − at free] = dL/dθ, requiring F twice continuously differentiable and the implicit function theorem to apply at the free fixed point, so that the fixed point is a differentiable function of β. (Scellier and Bengio 2017 result, restated in hEP.) — [Laborieux & Zenke](https://arxiv.org/pdf/2209.00530)
- The Nature review table summarises EP as applying to systems converging to a minimum of an energy function, with knowledge of energy derivatives with respect to trainable parameters. — [Momeni et al. preprint](https://arxiv.org/pdf/2406.03372)

**Finite-nudge error scaling (published)**
- hEP, Eq. 9: the bias of the N-point estimator is Σ over p ≡ 0 (mod N), p≥1, of C_{p+1}|β|^p/(p+1)!, where C_p is the p-th β-derivative at 0 of ∂θF along the fixed-point path. So the leading error is O(|β|^N); N=2 is symmetric nudging, O(β²). The formula relies on holomorphic dynamics. — [Laborieux & Zenke](https://arxiv.org/pdf/2209.00530)
- One-sided (positive or negative) nudging optimizes a surrogate differing from the true cost by O(β); centered nudging by O(β²). — [Scellier et al. 2023](https://arxiv.org/html/2312.15103v1)
- The earlier source of the symmetric-nudging result is Laborieux et al., "Scaling equilibrium propagation to deep ConvNets by drastically reducing its gradient estimator bias" (2021) [PR, prior art]. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7930909/)

**Coupled learning is not exact gradient descent**
- McGinnis, Li, Mori, "Coercivity and Local Convergence of Physical Learning in Linear Circuits", arXiv:2606.15443 (2026) [PP]. In the small-nudge continuous-time limit, EP and their new "Adjoint Coupled Learning" are gradient flows; CL is not. CL follows dissipative dynamics on a weighted loss ½⟨r,Dr⟩ with an extra cubic term ½⟨r,Ḋr⟩. In discrete time EP's correction scales with the nudge η and vanishes as η→0, but CL's correction carries (1+η) and "is not relieved by taking η small". CL still converges exponentially, locally, under the coercivity condition. — [arXiv](https://arxiv.org/html/2606.15443)
- Coercivity is a full-rank condition on the residual Jacobian; a sufficient condition is that every edge has a nonzero free-state voltage drop. It can fail at symmetric points (kite-circuit counterexample) but Sard's theorem makes this non-generic. — [same](https://arxiv.org/html/2606.15443)
- Scellier et al. state that the coupled-learning rules do not perform gradient descent on the contrast function previously proposed for them, and are less theoretically grounded than EP. — [arXiv](https://arxiv.org/html/2312.15103v1)

**Conserved quantities that constrain what the rule can reach**
- McGinnis, Kline, Mori, "A Conservation Law for Equilibrium Propagation and Coupled Learning", arXiv:2606.15444 (2026) [PP]. In the continuous-time small-nudge limit both conserve a mass-like quantity in the trainable parameters, which constrains dynamics. — [arXiv](https://arxiv.org/abs/2606.15444)
- Dangol, "Conservation capacity of local learning rules in physical networks", arXiv:2608.20426 (2026) [PP, independent author]. One conserved mass per sector (components left after deleting input nodes), for arbitrary nonlinear element laws; designed-mass capacity equals the number of grounded sectors (linear circuits). Stated only for the continuous-time small-nudge limit. — [arXiv](https://arxiv.org/html/2608.20426v1)

**Non-reciprocity and dynamics**
- Without reciprocity plain EP does not give the exact gradient; corrections are needed (Scurria et al.; Laborieux & Zenke 2024). — [2602.03670](https://arxiv.org/abs/2602.03670), [2309.02214](https://arxiv.org/abs/2309.02214)
- Niu, Bi, van Wyk, "Reciprocity Separates Gradient Flow from Rotation in Conservative Physical Learning", arXiv:2608.30778 (2026) [PP]: in a directed transport model, an antisymmetric boundary term rotates the learning trajectory while error can still decrease; rotation is not automatically beneficial. — [arXiv](https://arxiv.org/abs/2608.30778)

**Multistability**
- Litman: as temperature goes to zero with degenerate minima, the free-energy gradient is a weighted average over minimizers with weights ∝ det(H_i)^(-1/2), not the gradient at any single minimum. — [arXiv](https://arxiv.org/html/2511.22024)
- Wang, Wanjura, Marquardt, "Training coupled phase oscillators as a neuromorphic platform using equilibrium propagation", Neuromorph. Comput. Eng. 4, 034014 (2024), DOI 10.1088/2634-4386/ad752b [PR]: the XY/Kuramoto landscape is multistable and the authors report a way to handle it. A search summary (not the paper itself) says they average gradients over random initializations. — [arXiv](https://arxiv.org/abs/2402.08579)

**Imperfection (noted only because it affects alignment)**
- Dillavou, Guzman, Liu, Durian, "Understanding and Embracing Imperfection in Physical Learning Networks", PRX Intelligence 1, 023029 (2026), DOI 10.1103/1gpd-w9sc [PR]: an uncontrolled learning bias gives limit cycles and memory erasure as the true gradient shrinks; "overclamping" (large clamp amplitude with shorter update duration) suppresses it. — [APS](https://link.aps.org/pdf/10.1103/1gpd-w9sc)

### Inferences
- A project that calls its rule "coupled learning / equilibrium propagation" should say which one it implements. A soft force β on outputs (EP) and a hard output clamp at free + η(target − free) (CL) have different gradient guarantees. High init alignment for CL is an empirical property to measure, not a theorem.
- A simple β-convergence check follows from the published orders: gradient error should fall roughly linearly in β for one-sided EP and quadratically for centered EP, provided free and nudged states stay on the same smooth equilibrium branch.
- The differentiability condition is exactly what snap-through breaks: if the nudge moves the system to a different minimum, the β→0 expansion does not describe the measured contrast. This follows from the stated assumptions; I found no paper that analyses it.
- Conserved quantities imply that the reachable parameter set depends on initialization in CL/EP training, separately from representability. An offline global optimizer is not bound by these invariants.

### Gaps
- No published misalignment-versus-β law specifically for coupled learning in nonlinear spring networks was found.
- No theory was found for deterministic (zero-temperature) EP when free and nudged phases fall in different basins.

## What do published results say about expressivity?

### Takeaway
Linear resistor networks cannot compute XOR-type functions of their inputs, and nonlinear elements (plus, in the universality proof, amplification) remove the limit. XOR has been learned by a local rule in physical transistor hardware and in simulated or other mechanical systems; I found no report of parity learned by a local rule in any physical network.

### Cited Findings
- Linear resistor networks, like the original perceptron, "cannot perform simple nonlinear functions like XOR, regardless of how many elements they contain." — [Dillavou et al.](https://arxiv.org/html/2311.00537)
- Scellier and Mishra, "Universal approximation theorem for nonlinear resistive networks", Phys. Rev. Applied 23, 044009 (2025), DOI 10.1103/physrevapplied.23.044009, arXiv:2312.15063 [PR]. Ohmic resistors plus sources give only linear maps; with only sources and passive resistors, branch voltages are bounded by the source voltages. Ideal diodes (nonlinearity) plus voltage-controlled voltage sources (amplification), with trainable conductances and gains of arbitrary magnitude, give universal approximation on compact sets. — [arXiv](https://arxiv.org/html/2312.15063)
- Stuhlmüller and Dijkstra, "Physical Neural Networks Need Nonlinearity, Amplification, and Suppression for Learning", arXiv:2606.26989 (2026) [PP]. Simulations. Linear networks give only linear decision boundaries and growing them adds nothing; much apparent classification success comes from an external readout. Accuracy linear+L2 readout vs nonlinear "ML": Circles 53% vs 99%, Yin-Yang 76% vs 97%, Iris 97% vs 100%. With restricted weights, only a non-monotonic activation reached high accuracy (Circle 96-98%); monotonic ones scored far lower. The nonlinear network assumes negative conductances. XOR not tested. — [arXiv](https://arxiv.org/html/2606.26989v1)
- XOR in hardware: Dillavou, Beyer, Stern, Liu, Miskin, Durian, "Machine learning without a processor: Emergent learning in a nonlinear analog network", PNAS 121, e2319718121 (2024), DOI 10.1073/pnas.2319718121 [PR]. 32 transistor edges; XOR from 4 datapoints at nudge η=0.5, final state in about 5 s; nonlinear regression in about 4 s; error modes learned in order mean, slope, curvature. — [arXiv](https://arxiv.org/html/2311.00537)
- Scaled simulation: Pandey, Wu, Alyahya, Ma, "Contrastive local learning in large nonlinear analog circuits", arXiv:2611.17561 (2026) [PP]. nMOS edges, XOR benchmark, up to 13,664 edges; Digits 98.06% (1,247 edges), Ionosphere 97.2% (147 edges). — [arXiv](https://arxiv.org/html/2611.17561)
- XOR in a mechanical mechanism (simulation) by isostatic EP, using a programmable-logic-array-inspired architecture. — [Mei & Serra-Garcia](https://arxiv.org/html/2612.23891)
- Reciprocity bound: Vu, Nguyen, Nguyen, Keoalounxay, Tran, "Reciprocity can halve what a mechanical network can learn", arXiv:2609.04169 (2026) [PP]. For linear elastic, resistor or flow networks, when p driven degrees of freedom are also read, the reachable response block loses p(p−1)/2 dimensions regardless of size or topology; Jacobian rank ≤ min(n_b, m_T·m_S − p(p−1)/2). A second-order optimizer ends within 0.1% of the predicted error floor in 142/144 runs; a bond-local contrastive rule does so in 22/24. p=0 (disjoint inputs and outputs) gives no deficit. — [arXiv](https://arxiv.org/html/2609.04169)
- Nguyen and Vu, "Blind directions of physical learning networks", arXiv:2609.06582 (2026) [PP]: counts parameter directions invisible from accessible nodes; 88/90 spring networks reading vector displacements had none beyond counting, while scalar readout of the same wiring averaged 6.87. — [arXiv](https://arxiv.org/html/2609.06582)

### Inferences
- From the maximum principle and comparison property of passive networks: a network of monotone, passive two-terminal resistors driven by voltage sources should give outputs that stay within the source range and vary monotonically with each source. XOR or parity on directly encoded inputs would then be impossible unless inputs are supplied with complements, or elements are non-monotonic, active or three-terminal. This is my inference from standard circuit theory; I did not retrieve a 2023-2026 theorem stating it. Scellier and Mishra confirm only the voltage bound.
- Spring networks differ: geometric nonlinearity makes displacement responses nonlinear in imposed displacements even with linear springs, so the resistor-network argument does not transfer directly.

### Gaps
- Parity: searched "parity task learned physical network local learning rule"; no result.
- XOR with coupled learning in a 2D nonlinear spring network: searched twice; no result found. This is not proof of absence.
- No expressivity theorem for nonlinear (geometric) spring networks was found.

## What physical signatures of learning, and what results on dynamics, capacity, size and depth, have been reported?

### Takeaway
Learning leaves measurable marks: softened low Hessian modes aligned with the task, a reduced effective physical dimension, and a task-specific "tuning susceptibility". Capacity and scaling theory has advanced mainly for linear networks.

### Cited Findings
- Stern, Liu, Balasubramanian, "Physical effects of learning", Phys. Rev. E 109, 024311 (2024), arXiv:2306.12928 [PR]. In linear physical networks learning lowers the smallest physical Hessian eigenvalues and reduces physical effective dimension; capacity scales with the number of learning degrees of freedom N_w, at most quadratic in system size. — [arXiv](https://arxiv.org/html/2306.12928.pdf)
- Stern, Guzman, Martins, Liu, Balasubramanian, "Physical Networks Become What They Learn", Phys. Rev. Lett. 134, 147402 (2025), DOI 10.1103/physrevlett.134.147402, arXiv:2406.09689 [PR]. For networks with a Lyapunov function, the stiff cost mode is tied to the soft physical mode, λ1(cost) ∝ λ1(physical)^-4; the physical Hessian of a trained network predicts the cost Hessian well (300 networks); argued to extend to nonlinear co-content networks at small error. — [arXiv](https://arxiv.org/html/2406.09689)
- Guzman, Martins, Stern, Liu, "Microscopic Imprints of Learned Solutions in Tunable Networks", Phys. Rev. X 15, 031056 (2025), DOI 10.1103/f2hb-c9s1 [PR]. All physical information relevant to the trained input-output relation is captured by an experimentally measurable tuning susceptibility, correlated with edge functional importance; stated to apply to mechanical allostery. — [APS](https://doi.org/10.1103/f2hb-c9s1)
- Guzman, "Learning carries the bias of its physical implementation", arXiv:2612.08954 (Dec 2026) [PP]. Teacher-student replica theory for linear resistor perceptrons: Kirchhoff's law bounds effective weights and induces implicit ℓ1/ℓ2 regularization; three regimes (least squares, LASSO, Bregman interpolation); removes the noise-induced generalization-error divergence, shifts interpolation to higher overparameterization; exponential or algebraic relaxation. — [arXiv](https://arxiv.org/abs/2612.08954)
- Dillavou, Rocks, Wycoff, Liu, Durian, "Double descent without digital computation", PNAS 123, e2604421123 (2026), DOI 10.1073/pnas.2604421123 [PR]. Double descent in a self-adjusting resistor network only with a training protocol that accommodates imperfections. — [PNAS](https://doi.org/10.1073/pnas.2604421123)
- Continual learning: "Remembrance of Tasks Past in Tunable Physical Networks", arXiv:2512.03799 [PP]: sequential training causes catastrophic forgetting; thresholded updates localize tasks. — [arXiv](https://arxiv.org/pdf/2512.03799)
- Depth: Mei and Serra-Garcia report a geometry-based "uniform-force" principle against vanishing/exploding gradients; in a 27-layer simulated mechanism one orientation reached threshold in 6,080 steps while others fluctuated or stalled. — [arXiv](https://arxiv.org/html/2612.23891)

### Inferences
- Lowest Hessian eigenvalue and participation of soft modes are well-grounded diagnostics to log alongside error in spring-network experiments. A falling smallest eigenvalue is expected from learning itself and is not alone evidence of impending instability.

### Gaps
- No quantitative capacity or depth-scaling theory for nonlinear spring networks trained by CL/EP was found.
- Power-dissipation signatures: Stern, Dillavou, Jayaraman, Durian, Liu, "Physical learning of power-efficient solutions" (arXiv:2310.10437) exists but was not read. — [arXiv](https://arxiv.org/pdf/2310.10437)

## What do major recent reviews list as open problems for local learning in physical systems?

### Takeaway
The main review says no known training method is at once model-free, faster and cheaper than digital training, and robust to hardware variation, drift and noise; the open task is to map which method suits which situation.

### Cited Findings
- Momeni, Rahmani, Scellier, Wright, McMahon et al., "Training of physical neural networks", Nature 645, 53-61 (2025), DOI 10.1038/s41586-025-09384-2 [PR]; preprint arXiv:2406.03372 (June 2024). The points below are from the preprint v1; the published text may differ (the Nature page returned HTTP 503). — [arXiv](https://arxiv.org/pdf/2406.03372)
  - "The major open challenge for the field is not to find what the single best training method is, but rather what the best training method for each situation is, and what the tradeoffs between different methods are."
  - An ideal method would be (1) model-free, (2) give speed and energy advantages in training at equal accuracy while exploiting the hardware's full expressivity, and (3) be robust to copy-to-copy variation, drift and noise. "None of the known training methods for PNNs simultaneously satisfy all of these properties, or even perfectly satisfy any one of them."
  - No method has yet matched backpropagation's scale and performance.
  - Table 1 lists EP cost: memory O(N) (lazy) or O(M) (advanced), convergence time O(1), no digital model needed, energy-function systems only.
- Theory-side open items stated in papers: general conditions under which approximate local rules succeed in non-time-reversible dynamics are not determined ([Stern et al. 2026](https://arxiv.org/pdf/2603.26969)); Dangol's full conservation-count formula is partly conjectural ([2608.20426](https://arxiv.org/html/2608.20426v1)).
- Other 2026 perspectives located but not read: Manning, "Perspective on physical systems with a purpose: Using tunable degrees of freedom to enable function", Phys. Rev. E (2026), DOI 10.1103/z1fd-78ty; Caravelli, Milano, Stieg, Ricciardi, Brown and one further author, "Self-organizing memristive networks as physical learning systems", Nature Reviews Physics (2026), DOI 10.1038/s42254-026-00978-x, arXiv:2509.00747. — [OpenAlex listing](https://api.openalex.org/?oql=get%20works%20since%202025%20citing%20(W3105568359)%2C%20newest%20first)

### Inferences
- For a simulation study, the theory questions that look open and testable are: gradient validity under multistability, expressivity of geometric nonlinearity, and whether local rules can learn non-linearly-separable or parity tasks in spring networks.

### Gaps
- No review dated 2025-2026 devoted specifically to local contrastive learning (as a successor to Stern and Murugan 2023) was found in one targeted search.
- The open-problem lists in the Manning and Caravelli pieces were not retrieved.
