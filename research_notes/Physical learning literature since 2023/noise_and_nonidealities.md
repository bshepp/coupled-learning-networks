# Noise sensitivity and device non-idealities in contrastive / two-phase local learning hardware (2023–2026, with prior art)

Compiled 2026-12-25. Reading-depth tags: **[full]** = the relevant HTML/PDF text was fetched (mostly through a summarising fetch tool, so re-check exact wording and numbers before quoting); **[abs]** = abstract or metadata only; **[snippet]** = search-result summary only, unverified. "PR" = peer-reviewed, "PP" = preprint. "Prior art" = before 2023.

## 1. Noise sensitivity of the two-phase rule; role of the nudge amplitude; bias–variance trade-off

### Takeaway
It is well established that the update is a small contrast that independent measurement noise can swamp, and that a larger nudge raises SNR at the cost of bias. I found quantitative noise-vs-nudge thresholds only from simulations (Peters & Talatchian, Jin & Chaffey, Gower, Litman, Fan), and no published closed-form "critical noise ≈ 10× per-element contrast" law.

### Cited Findings
**Prior art**
- Stern, Hexner, Rocks, Liu, "Supervised learning in physical networks: from machine learning to learning machines", Phys. Rev. X 2021, doi:10.1103/physrevx.11.021045, arXiv:2011.03861, PR [full, first ~100k chars]. If measurement noise exceeds the typical free-minus-clamped difference, "the update to the conductance values would be random and learning will fail"; small nudge is where noise hurts most. Drift/fluctuation of the learning degrees of freedom is a separate problem that a larger nudge does not fix; a higher learning rate offsets it (α = 0.4 trained better than 0.2 under constant diffusion). — [arXiv](https://arxiv.org/html/2011.03861)
- Dillavou, Stern, Liu, Durian, "Demonstration of decentralized physics-driven learning", Phys. Rev. Applied 18, 014040 (2022), doi:10.1103/physrevapplied.18.014040, arXiv:2108.00275, PR [full]. Hardware variable-resistor network: noise of about 0.01 V limits learning; too small η lets noise dominate; large η (near 1) is a coarse finite difference and degrades accuracy. Experiments used η = 0.5 (allostery), 0.2 (regression), 0.1 (classification). Comparator noise and a slight digipot evaluation bias set the residual error floor. — [arXiv](https://arxiv.org/html/2108.00275)
- Laborieux, Ernoult, Scellier, Bengio, Grollier, Querlioz, "Scaling equilibrium propagation to deep ConvNets by drastically reducing its gradient estimator bias", Frontiers in Neuroscience 15, 633674 (2021), doi:10.3389/fnins.2021.633674, PR [abs]. Finite-nudge bias is what stops EP scaling; symmetric (±β) nudging gives 11.7% CIFAR-10 test error vs 86% with one-sided EP. Noise-free study. — [DOI](https://doi.org/10.3389/fnins.2021.633674)
- Zucchet & Sacramento, "Beyond backpropagation: bilevel optimization through implicit differentiation and equilibrium propagation", arXiv:2205.03076 (published in Neural Computation per my background knowledge, not checked) [full, partial]. Error bound for EP: ‖grad error‖ ≤ B_in(δ+δ′)/β + B_out·δ′ + C·β/(1+β), with δ, δ′ the errors of the free and nudged solutions. Corollary: the best bound is B_out·δ′ + 2√(C·B_in(δ+δ′)), so the optimal β scales as √(δ+δ′) (the β scaling is read off the bound, not quoted). — [arXiv](https://arxiv.org/html/2205.03076)
- Laborieux & Zenke, "Holomorphic equilibrium propagation computes exact gradients through finite size oscillations", NeurIPS 2022, arXiv:2209.00530, PR [abs]. Finite-amplitude oscillating (complex) teaching signal gives exact gradients as the first Fourier coefficient; abstract reports robust gradient estimation under noise. Noise levels not retrieved. — [arXiv](https://arxiv.org/abs/2209.00530)

**2023–2026**
- Peters & Talatchian, "Harnessing uncertainty when learning through equilibrium propagation in neural networks", arXiv:2503.22810 (2025), PP [full]. Simulation, 1568-1024-10 net, independent zero-mean Gaussian noise (σ) on each attractor measurement, main β = 1. Learning fails at σ = 5×10⁻⁵ with one sample (stated as dataset-independent); all hyperparameters failed at σ = 10⁻³. For σ = 10⁻⁵ convergence needed β > 10⁻² and η < 10⁻¹; for σ = 10⁻⁴ it needed β > 10⁻¹ and η < 10⁻²·⁵. Averaging N samples gives effective noise σ/√N and raises the tolerable σ. — [arXiv](https://arxiv.org/html/2503.22810)
- Litman, "Finite-nudge equilibrium propagation in thermal ensembles", arXiv:2511.22024 (2025), PP, single author [full]. Langevin/thermal simulation. For β ≲ 10⁻² the update is indistinguishable from sampling noise; SNR improves about 10× as β → 1. Fashion-MNIST (784-128-10): β = 0.01 stalls at ~20–30%, β = 1 reaches ~80%. Cosine to supervised gradient ≈0 at β≈10⁻³, ≈0.5 at β = 1. — [arXiv](https://arxiv.org/html/2511.22024)
- Jin & Chaffey, "The reciprocal τ-cell: a log-domain circuit for on-chip learning", arXiv:2610.20018 (Oct 2026), PP [full, PDF read]. Transistor-level SKY130 SPICE, 6-cell network, 20 pA rms readout noise (200 trials). Gradient error falls as error amplitude grows; an ordinary (EP-like) nudge is best at 5 nA (1.7%) and fails at 10 and 14 nA (36%, 52%) because it switches an off cell on. Latching the on/off state ("hardware linearisation") keeps the second run exactly linear and error falls to 1.3% at 14 nA, "removes the trade-off between noise and linearity". — [arXiv](https://arxiv.org/pdf/2610.20018)
- Gower, "Learning at the speed of physics: equilibrium propagation on oscillator Ising machines", arXiv:2510.12934 (ML4PS workshop at NeurIPS 2025), PP/workshop [full]. Robust to phase noise ξ when β ≳ ξ/2; β-optimised accuracy on MNIST/100 (784-120-10) is 92.0±0.3% at ξ = 0.2 and preserved at ξ = 0.3. — [arXiv](https://arxiv.org/html/2510.12934). A search summary adds that with hyperparameters frozen at noise-free values accuracy falls from 90.8±0.9% to 41.0±6.2% [snippet]. Related PR conference paper: Gower, "How to train an oscillator Ising machine using equilibrium propagation", ICONS 2025, doi:10.1109/icons69015.2025.00042, arXiv:2505.02103 (not read).
- Fan, Lü, Wu, Wang, Wang, "Hybridizing equilibrium propagation with Ising machines for efficient energy-based learning", arXiv:2606.09112 (2026), PP [full]. MNIST, one hidden layer: >90% for noise below 10⁻², ~75% at 10⁻¹; larger β resists noise better with a plateau; small β is best only when noise is low. — [arXiv](https://arxiv.org/html/2606.09112v1)
- Sym-EP for diffusion training, arXiv:2604.23806 (Apr 2026), PP (authors partly unverified) [snippet]: symmetric nudging improves leading bias from O(β) to O(β²); variance scales as β⁻², giving an optimal operating point. — [arXiv](https://arxiv.org/pdf/2604.23806)

### Inferences
- For independent read noise σ per measurement, contrast ∝ β, so single-update SNR ∝ β·√N/σ. That matches the group's result (ii). Against one-sided bias O(β) the optimum is roughly β* ∝ (σ²/N)^{1/4}; for centred nudging (bias O(β²)) roughly (σ²/N)^{1/6}. This is my derivation, not a published result. Zucchet–Sacramento's worst-case (bounded-error) result gives √δ instead.
- Peters' numbers are roughly consistent with a tolerable σ that rises with β (a decade of σ costs about a decade of β), matching result (ii).
- A mean-zero noisy update averages out over many steps at small learning rate, so a single-shot "10× contrast" threshold should depend on learning rate, epochs and N. Peters' η–β constraints show this coupling. The group should state their threshold together with η and epoch count.

### Gaps
- No paper found that states the noise threshold as a multiple of the per-element contrast, or derives it analytically for coupled learning.
- No paper found that analyses independent vs common-mode read noise in coupled learning explicitly (result (i), second half). Searches: "coupled learning measurement noise analysis physical learning networks Stern Durian 2024 arXiv"; OpenAlex ("equilibrium propagation" OR "coupled learning" OR "contrastive Hebbian") AND (noise OR variability OR mismatch OR "non-idealities" OR offset), 2023+ (39 hits, none on this).
- No contrastive-Hebbian-specific hardware noise analysis from 2023+ surfaced.
- Noise std and gradient-cosine numbers in Laborieux & Zenke 2022 were not extractable from the PDF.

## 2. Mitigations

### Takeaway
Demonstrated or simulated mitigations are: strong or finite nudging, centred ±β nudging, oscillating nudge with lock-in detection, sample averaging, running both phases on the same circuit (or training through twin mismatch), and "overclamping". Quantified gains exist mostly for centred nudging (software, noise-free), lock-in (against drift, not stationary noise) and shared-circuit time-multiplexing (against static defects).

### Cited Findings
- **Centred vs one-sided nudging** — Scellier, Ernoult, Kendall, Kumar, "Energy-based learning algorithms for analog computing: a comparative study", NeurIPS 2023, arXiv:2312.15103, PR [full, partial]. Test error % (noise-free simulation): contrastive / positive-EP / negative-EP / centred-EP = CIFAR-10 31.4 / 72.6 / 11.9 / 11.1; CIFAR-100 71.4 / 89.4 / 44.7 / 37.0; SVHN 6.1 / 83.9 / 80.4 / 3.51 (negative-EP improves with other initialisation). Strong clamping (CL) beats weak positive nudging; negative nudging beats positive. MNIST does not discriminate (0.42–0.66% for six of seven). (Author list from background knowledge; OpenAlex did not resolve this title.) — [arXiv](https://arxiv.org/html/2312.15103)
- **Lock-in / oscillating nudge** — Tammali & Olin-Ammentorp, "Lock-in EP: an in-situ training algorithm for oscillatory hardware", arXiv:2610.07283 (v2 Dec 2026), PP [full, first ~100k chars]. 784→256→64 oscillator net (1,104 oscillators, 217,088 synapses), Fashion-MNIST. Under a frequency ramp, centred and square-wave EP fall to chance; under a gain ramp, centred EP fails and square-wave loses ~5 points. But against *stationary* noise "LIEP has no unique advantage" (LIEP 0.847 at phase noise 10⁻²K, 0.864 at Hebbian readout noise 10⁻² rms, 0.849 at frequency spread 0.3K). Final: LIEP 0.876, centred EP 0.876, phasor BP 0.889, MLP 0.893. Recovers weights perturbed by memory-device non-idealities and tolerates drift; write noise, limited range and asymmetric updates not modelled. — [arXiv](https://arxiv.org/html/2610.07283)
- **Overclamping** — Dillavou, Guzman, Liu, Durian, "Understanding and embracing imperfection in physical learning networks", PRX Intelligence 2026, doi:10.1103/1gpd-w9sc, arXiv:2505.22887, PR [full, arXiv v2; DOI/venue via OpenAlex]. Hardware resistor network. Use a fixed-magnitude nudge η·L₀·sign(δ) with step time t₀|δ| and skip correctly classified points (η = 0.25, L₀ ≈ 0.43 V), so bias integrates for less time without shrinking the signal. Reaches 0% classification error on a ring task where standard clamping degrades; suppresses bias (and noise, negligible there). — [arXiv](https://arxiv.org/html/2505.22887)
- Dillavou, Rocks, Wycoff, Liu, Durian, "Double descent without digital computation", PNAS 2026, doi:10.1073/pnas.2604421123, arXiv:2511.17825, PR [full, arXiv]. 32-edge analog network: without overclamping training error was >2000× higher and no convincing double-descent signal appeared. — [arXiv](https://arxiv.org/html/2511.17825)
- **Shared circuit / common-mode rejection** — Oh, Yoon, Min, "Defect-tolerant memristor crossbar circuits for local learning neural networks", Nanomaterials 15, 213 (2025), doi:10.3390/nano15030213, PR [full]. Running free and nudge phases time-multiplexed on one crossbar (instead of two copies) at 10% defective devices: MNIST 92% vs 33%; CIFAR-10 (FC layers only) 97.8% vs 35%. Circuit simulation, 3-class subsets. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11820591/)
- **Training through twin mismatch** — Pandey, Wu, Alyahya, Ma, "Contrastive local learning in large nonlinear analog circuits", arXiv:2611.17561 (Nov 2026), PP [full]. Keeping the static free/clamped device mismatch in the training loop lets updates see the hardware's disparity; also margin-gated hinge loss, smaller clamp paired with larger learning rate. — [arXiv](https://arxiv.org/html/2611.17561)
- **Averaging** — σ/√N averaging raises the critical noise in [Peters & Talatchian](https://arxiv.org/html/2503.22810). Laydevant, Marković, Grollier, "Training an Ising machine with equilibrium propagation", Nature Communications 15 (2024), doi:10.1038/s41467-024-46879-4, arXiv:2305.18321, PR [full, partial]: on D-Wave each input was sampled 10 times per phase keeping the lowest-energy sample, needed for training; 784-120-40 net, MNIST/100 test 88.8±1.5%; parameter auto-scaling differing between phases made the gradient unreliable and had to be disabled. — [arXiv](https://arxiv.org/html/2305.18321)
- **Thresholding** — Chatterjee, Guzman, Liu, arXiv:2512.03799 (2025), PP [abs]: a hard threshold on updates improves memory of earlier tasks (studied for forgetting, not noise). — [arXiv](https://arxiv.org/pdf/2512.03799)
- **Temporal protocol in place of explicit memory** — Falk, Strupp, Scellier, Murugan, "Temporal contrastive learning through implicit non-equilibrium memory", Nature Communications 16, 2163 (2025), doi:10.1038/s41467-025-57043-x, PR [abs]: integral feedback plus sawtooth free/clamped protocol compares the two states without storing them; no read-noise numbers in the abstract. — [DOI](https://doi.org/10.1038/s41467-025-57043-x)
- **Single-phase alternative (low-quality source)** — Li, Zenodo 2026, doi:10.5281/zenodo.25049396, PP, not reviewed [abs]: claims single-phase, error-powered learning avoids subtracting stored states and is offset-resilient. — [Zenodo](https://zenodo.org/records/25049397/files/Li_Bowstring_PRX_Intelligence.pdf)

### Inferences
- The group's common-mode cancellation has a published hardware-design counterpart: measure both phases through the same devices/readout (Oh 2025). It only removes errors that are static between the two phases; anything that differs between the phases (drift, gain change, phase-dependent offset) survives.
- Lock-in results suggest modulation helps with low-frequency noise and drift (1/f, ramps) but buys nothing against white noise at equal budget.

### Gaps
- No quantitative SNR gain (in dB or sample-count equivalents) found for centred vs one-sided nudging under hardware read noise.
- No holomorphic-EP study on a physical noisy substrate found (search "holomorphic equilibrium propagation noise robustness oscillation lock-in Laborieux Zenke phase noise substrate 2024").
- No study of ensemble averaging across replicated devices/networks for contrastive hardware found.

## 3. Evidence that noise can HELP (including annealed noise)

### Takeaway
There is limited simulation evidence that a moderate, *constant* noise level improves EP-style training (strongest: Peters & Talatchian). I found **no** published result that read noise annealed to zero ends below the noiseless error in coupled learning or EP (result (iii)).

### Cited Findings
- [Peters & Talatchian 2025](https://arxiv.org/html/2503.22810) (PP): optimal nonzero noise improved both accuracy and fraction of runs converging. MNIST 98.05±0.04 → 98.18±0.06% (σ = 7×10⁻⁶; convergence 100→100%); KMNIST 87.28→87.59% (convergence 77→97%); Fashion-MNIST 85.92±0.44 → 86.92±0.16% (σ = 1.4×10⁻⁵; convergence 26→93%). Best results lie near the critical threshold.
- [Fan et al. 2026](https://arxiv.org/html/2606.09112v1) (PP): "slight noise can be beneficial" by helping escape local optima; benefit not quantified.
- [Gower 2025](https://arxiv.org/html/2510.12934) (workshop/PP): the MNIST/100 β-optimised accuracy peaks at phase noise ξ = 0.2 (92.0±0.3%).
- [Laydevant et al. 2024](https://arxiv.org/html/2305.18321) (PR): notes thermal/quantum noise is what lets annealing escape local minima but does not test whether noise improves accuracy; training made the machine's outputs more deterministic.
- Rageau & Grollier, "Training and synchronizing oscillator networks with equilibrium propagation", Neuromorph. Comput. Eng. 5, 034008 (2025), doi:10.1088/2634-4386/adebaa, PR [abs]: ~98% MNIST despite noise from imperfect synchronisation and dispersed oscillator frequencies (tolerance, not benefit). — [DOI](https://doi.org/10.1088/2634-4386/adebaa)
- Noise used as the learning signal (a different algorithm family): "noise-based learning" with stochastic magnetic tunnel junctions, Phys. Rev. Applied 23, 054035 (2025), PR [snippet; authors not verified]. — [PDF](https://openscience.ub.uni-mainz.de/server/api/core/bitstreams/52ac7a7c-8837-424b-bb36-ee4875626eea/content)

### Inferences
- The group's annealed-noise result appears to be unreported for read noise in physical learning networks. It is plausibly related to the finite-noise optimum in Peters et al. and to noise-as-regulariser/annealing arguments, but those are not the same experiment (constant noise, neural-net simulators). Claim novelty only as "not found in these searches", and control for confounds: effective step size, extra epochs, seed count, and whether the noiseless run had converged.

### Gaps
- Searches with no direct hit: "noise helps equilibrium propagation physical learning annealing regularization escape local minima 2025 2026"; "annealing noise during training physical learning network improves solution thermal fluctuations coupled learning 2026".
- No physical-learning-network (resistive/elastic) study of beneficial noise found.

## 4. Device requirements: resolution, linearity/symmetry, variability, mismatch, drift

### Takeaway
Reported thresholds are few, simulation-based and task-specific: ~7 bits (memristor EP, MNIST), ~10 bits couplings / 4 bits phase readout (oscillator EP), R_OFF/R_ON ≳ 10, mV-level threshold mismatch tolerable in small CMOS circuits, and static offsets/biases, not random noise, dominating real hardware. No floating-gate EP/coupled-learning tolerance study was found.

### Cited Findings
**Memristor / PCM**
- Oh, An, Cho, Yoon, Min, "Memristor crossbar circuits implementing equilibrium propagation for on-device learning", Micromachines 14, 1367 (2023), doi:10.3390/mi14071367, PR [full]. MNIST (layer sizes not given): ~97% at 8-bit memristor precision (Δg 0.38 µS), 96% at 7-bit (0.77 µS), degrades considerably below 7 bits. Conductance variation 0/1/3/5% → 96.7/95.4/93.9/92.1%. Fixed-amount update per pulse. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10384638/)
- [Oh, Yoon, Min 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11820591/) (PR): 400-256 net, 10% variation: 92.1% (shared circuit) vs 90.3% (two circuits) MNIST; 97.2% vs 88% CIFAR-10. 10% random defects: 92% vs 33%. Five random defect maps; spread <0.3%. Cycle-to-cycle variation assumed negligible; variation distribution unspecified.
- Döll, Müller, Ulmann, "Learning dynamics in memristor-based equilibrium propagation", Int. J. Parallel Emergent Distrib. Syst. 2026, doi:10.1080/17445760.2026.2616770, arXiv:2512.12428, PR [full, arXiv]. Six nonlinear memristor models on Iris/Breast Cancer: nonlinear updates comparable to linear if R_OFF/R_ON ≳ 10; at ratio 5 all networks failed (MSE ≈0.08–0.10 vs 0.02–0.04). No device-to-device variability. — [arXiv](https://arxiv.org/html/2512.12428v1)
- Yi, Kendall, Williams, Kumar, "Activity-difference training of deep neural networks using memristor crossbars", Nature Electronics 6, 45–51 (2023; online Nov 2022), doi:10.1038/s41928-022-00869-w, PR [abs/snippet]. Hardware 64×64 TaOx arrays with CMOS control, Braille-word classification; motivated by mismatch between computed gradients and imprecise devices. Quantitative tolerance numbers not retrieved (publisher page returned 503). — [Nature](https://www.nature.com/articles/s41928-022-00869-w)
- Choi et al., "Fabrication and device-aware simulation of vertical 3D PCM for fully analog equilibrium propagation", JSTS 26(5), 415–429 (2026), doi:10.5573/jsts.2026.26.5.415, PR [abs]. Fabricated 4-layer PCM (on/off >100) + OTS; simulation reports limited degradation under multiplicative conductance noise and drift *at inference*; no numbers in abstract. — [DOI](https://doi.org/10.5573/jsts.2026.26.5.415)

**Analog CMOS / transistor networks**
- [Pandey et al. 2026](https://arxiv.org/html/2611.17561) (PP): reference mismatch σVth = 10 mV, σβ/β = 0.5% (ALD1106-based), read noise 0.5% of max input. Mismatch swept 0.2×–50× applied at inference to clean-trained nets: little degradation over more than a decade. Digits (1,247 edges) stays ≈90% up to read noise σ ≈ 30 mV then drops. With mismatch in training plus noise: Ionosphere (147 edges) 95.3±0.8% (σ_read = 4 mV); Digits 96.9% (5 mV; noiseless figure reported as 98.06%); 13,664-edge language task 99.79% validity (2.25 mV).
- [Jin & Chaffey 2026](https://arxiv.org/pdf/2610.20018) (PP): median gradient error 1.3% → 3.1% at 1 mV random Vth offsets (PDK predicts ~1.3 mV for these devices); 7.9/6.7/16% at 3 mV (cell / connection / all). Cell offsets are calibratable; connection offsets break W_ij = W_ji and are not. Iris, 42 pairs with 6-bit signed weights: 90.0% test in-circuit. Copied software weights fall to median 86.7% (3 mV) and 76.7% (5 mV), worst 53%; in-situ retraining lifts the four worst from 53–63% to 88–96%.
- [Dillavou et al., imperfection paper](https://arxiv.org/html/2505.22887) (PR): measured biases ~2 V/s per edge (examples (2.9,4.7), (−0.3,2.0), (−1.8,0.6) V/s). Dominant source: ~5 mV multiplier output offset; ~1 µA summing-port current comparable but smaller; twin-network mismatch (~1 mV on ~100 mV drops) about 10× too small to explain drift; voltage-drop measurement error ~1% from part specs. Bias causes limit cycles, limits precision and erases earlier tasks; random noise negligible.
- [Double descent paper](https://arxiv.org/html/2511.17825) (PR): a digital-twin approach would need ~0.1% model accuracy (<1 mV, ~0.8 µS); matching many MOSFET parameters better than 10% is difficult; output/gate-voltage gain ≈1 so gate errors pass straight to output.
- Dillavou, Beyer, Stern, Liu, Miskin, Durian, "Machine learning without a processor: emergent learning in a nonlinear analog network", PNAS 121 (2024), doi:10.1073/pnas.2319718121, arXiv:2311.00537, PR [full]. 8-bit node readout (LSB ≈1.8 mV); gate-voltage retention is poor; "bias sets an inevitable error floor", varying by edge and task; η ≥ 0.2 gives consistent results, very small η impractical. Device mismatch not quantified. — [arXiv](https://arxiv.org/html/2311.00537)
- Guzman, "Learning carries the bias of its physical implementation", arXiv:2612.08954 (5 Dec 2026), PP [abs]. About *inductive* bias from Kirchhoff's law (finite capacity, implicit ℓ1/ℓ2), not hardware offsets; reports removal of noise-induced divergence in generalisation error. — [arXiv](https://arxiv.org/abs/2612.08954)

**Oscillator / Ising**
- [Gower 2025](https://arxiv.org/html/2510.12934): coupling quantisation stable at 10-bit (89.4±1.5%), degrades at 8-bit; phase readout fine at 4-bit (89.8±1.5%), degrades at 2-bit (MNIST/100).

**Floating gate**
- Nothing specific found. Adjacent only: a 65 nm single-poly floating-gate retention study for inference, arXiv:2607.25058 [snippet] — [arXiv](https://arxiv.org/pdf/2607.25058); general non-ideal response functions in analog in-memory training (gradient-based, not contrastive), arXiv:2502.06309 [snippet] — [arXiv](https://arxiv.org/pdf/2502.06309).

### Inferences
- Result (v) (floating-gate fails at 0.1% averager gain mismatch) fits the published picture that *systematic* errors that do not average out are the binding constraint (Dillavou; offsets integrate linearly with time while zero-mean noise grows as √time). A gain mismatch multiplying each phase's large common-mode value by different factors leaves a residual ≈ 0.001 × (absolute signal), which competes with a contrast ∝ β. So the tolerable mismatch should be about contrast/absolute-value: compute that ratio and compare. This is my reasoning; no paper states it for averagers.
- Mitigations to test against that failure: route both phases through the same averager (chopping / swapping order), auto-zero, overclamping-style fixed-magnitude updates, or an update threshold.
- Bit/variation thresholds above come from different learning-rate, nudge and network settings and should not be transferred as universal.

### Gaps
- No study of tolerable update asymmetry (up/down ratio) for EP/coupled learning with a numeric threshold was found (Döll covers nonlinearity models and R ratio only). Kendall et al. 2020 (prior art, arXiv:2006.01981) names update asymmetry and dynamic range as obstacles for in-situ training [snippet] — [arXiv](https://arxiv.org/pdf/2006.01981).
- No drift-rate tolerance for contrastive learning on memristors/PCM/floating gate with numbers.
- Kiraz, Pham, Desgreys, "Impacts of feedback current value and learning rate on equilibrium propagation performance", NEWCAS 2022, doi:10.1109/newcas52662.2022.9842178 (prior art) exists but was not read. Watfa, García-Ortiz, Sassatelli, "End-to-end analog edge AI architecture…", IEEE JETCAS 2026, doi:10.1109/jetcas.2026.3702592, could not be fetched (HAL bot block); likely relevant.

## 5. Full-stack non-idealities, device populations, sim-to-hardware transfer, interactions

### Takeaway
I found no contrastive-learning study that sweeps a large *population* of realistic devices and reports the fraction that learn, and no explicit report of "pass individually, fail together". The closest full-stack evidence is encouraging in simulation (Pandey) and sobering in hardware (Dillavou).

### Cited Findings
- [Pandey et al. 2026](https://arxiv.org/html/2611.17561) (PP): mismatch + read noise applied together; all three noisy realisations per task succeeded; sweeps used five networks per point; no failure fraction reported; drift/retention/write errors not part of the quoted stack.
- [Jin & Chaffey 2026](https://arxiv.org/pdf/2610.20018) (PP): small population: ten mismatch draws each at 3 and 5 mV for transfer; five draws for gradient error. Six-cell/13-cell circuits; update arithmetic and current sources ideal.
- [Oh et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11820591/) (PR): five defect maps per rate; defects and variation reported separately.
- [Tammali & Olin-Ammentorp 2026](https://arxiv.org/html/2610.07283) (PP): each non-ideality largely varied one at a time; CMOS-ring and VO₂ calibrated settings included; several effects explicitly omitted.
- Sim-to-hardware: [Dillavou et al.](https://arxiv.org/html/2505.22887) (PR) find that hardware shows limit cycles, error floors and task erasure absent from "perfect" simulations; the cause is learning bias, not noise. [Dillavou PNAS 2024](https://arxiv.org/html/2311.00537): an error floor set by edge-dependent bias, though local errors do not compound with size.
- [Laydevant et al. 2024](https://arxiv.org/html/2305.18321) (PR): hardware (D-Wave) results equal or slightly better than simulated annealing and deterministic software baselines on a small task.
- Interaction examples actually published: nonlinearity × nudge amplitude ([Jin & Chaffey](https://arxiv.org/pdf/2610.20018): large nudge helps noise but breaks linearity); noise × β × learning rate ([Peters](https://arxiv.org/html/2503.22810); [Gower](https://arxiv.org/html/2510.12934)).

### Inferences
- The group's "~9% of realistic device populations learned" (result (iv)) has no published comparator. Published robustness claims rest on a handful of draws (3–10) on favourable tasks; a population-level pass fraction with simultaneous non-idealities would be a distinct contribution.
- Pandey's mismatch tolerance does not contradict result (iv): those are MOSFET mismatch draws with persistent twin-consistent learning, not memristive write asymmetry/yield.

### Gaps
- No contrastive-learning paper reporting a device-population yield. Searches: "equilibrium propagation memristor non-idealities device variability conductance levels tolerance study 2024 2025 2026"; "equilibrium propagation weight precision bits conductance levels requirement analog simulation device-to-device variation yield"; OpenAlex ("contrastive learning" OR "local learning" OR "equilibrium propagation") AND (memristor…) AND (variability OR nonlinearity OR asymmetry OR "conductance levels") 2023+ (9 hits, none with yield).
- No explicit report of non-idealities that pass individually but fail jointly.
- The citing list of the PRX Intelligence imperfection paper (18 works, checked via OpenAlex) includes Dolgikh, "Directed structural drift from finite relaxation in adaptive resistor networks", Zenodo 2026, doi:10.5281/zenodo.24202950, PP [abs] (finite relaxation time leaves a structural error that survives as learning gain → 0; not read in full) — [Zenodo](https://zenodo.org/records/24637377/files/Directed%20structural%20drift%20from%20finite%20relaxation%20in%20adaptive%20resistor%20networks.pdf).

## 6. Comparison with other in-situ training methods under noise

### Takeaway
I found no controlled head-to-head of contrastive rules vs SPSA/weight perturbation, forward-forward or hardware-aware training at matched noise and budget. The available comparisons are in-situ vs copied software weights (in-situ wins under mismatch), and oscillator EP variants vs phasor backprop.

### Cited Findings
- [Jin & Chaffey 2026](https://arxiv.org/pdf/2610.20018) (PP): in-situ learning recovers mismatched circuits where transferred software weights fail (53–63% → 88–96%).
- [Tammali & Olin-Ammentorp 2026](https://arxiv.org/html/2610.07283) (PP): EP variants within 1.3 points of phasor backprop on Fashion-MNIST; differ mainly under non-stationary drift.
- Pai et al., "Experimentally realized in situ backpropagation for deep learning in photonic neural networks", Science 380 (2023), doi:10.1126/science.ade8450, arXiv:2205.08501, PR [snippet]: 3-layer 4-port silicon photonic chip; simulated 64-port MNIST training reported as minimally influenced by hardware errors and noise. — [arXiv](https://arxiv.org/pdf/2205.08501)
- McCaughan, Oripov, Ganesh, Nam, Dienstfrey, Buckley, "Multiplexed gradient descent…", APL Machine Learning 2023, doi:10.1063/5.0157645, PR [abs]: zeroth-order (perturbative) online training for hardware, up to CIFAR-10/Fashion-MNIST. — [DOI](https://doi.org/10.1063/5.0157645)
- Oripov, Dienstfrey, McCaughan, Buckley, "Scaling of hardware-compatible perturbative training algorithms", APL Machine Learning 2025, doi:10.1063/5.0258271, arXiv:2501.15403, PR [snippet]: time to target accuracy need not scale linearly with parameter count; node perturbation scales with node number. — [arXiv](https://arxiv.org/pdf/2501.15403)
- Momeni et al. (incl. Scellier, McMahon, Fleury), "Training of physical neural networks", Nature 645, 53–61 (2025), doi:10.1038/s41586-025-09384-2, arXiv:2406.03372, PR review [snippet]: no training method yet matches backpropagation at scale; its noise comparison was not verified. — [arXiv](https://arxiv.org/html/2406.03372v1)

### Inferences
- Under read noise, contrastive rules pay a 1/β penalty per element from differencing but measure all gradients in parallel; perturbative methods difference a single global loss with variance that grows with the number of simultaneously perturbed parameters. Which wins depends on where the noise enters (per-element sensors vs a single output readout). This is reasoning, not a cited result, and would be a natural controlled experiment for the group.

### Gaps
- No noise comparison involving forward-forward or hardware-aware training against EP/coupled learning found (search "'equilibrium propagation' comparison noise robustness backpropagation forward-forward weight perturbation in-situ training analog hardware 2025 2026"; "weight perturbation OR node perturbation versus equilibrium propagation noise scaling…"). Rasch et al. hardware-aware training (Nature Communications 2023) did not surface and is not cited here.
- Adversarial/natural-corruption robustness (Mansingh et al., ICMLA 2024, doi:10.1109/icmla61862.2024.00105, arXiv:2401.11543) concerns input perturbations, not device noise; excluded from the comparison. — [arXiv](https://arxiv.org/pdf/2401.11543)
