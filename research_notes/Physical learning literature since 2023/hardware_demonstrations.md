# Hardware demonstrations of local, physics-driven learning in non-mechanical substrates (2023 to 2026)

Notes compiled 2026-12-25.

Classification used throughout ("who computes and applies the update"):
- **[IN]** = the physical system computes and applies the update. An external controller may still present data, sequence the phases and read out.
- **[HIL]** = hardware-in-the-loop: physics does the forward pass (and sometimes measures the gradient or second phase), but a digital computer computes and/or writes the update.
- **[SIM]** = simulation only (included where it bears on a build decision).

Evidence depth: "full text" = I fetched the paper's HTML; "abstract/record" = arXiv abstract or OpenAlex record; "snippet" = web-search summary only, verify before quoting.

## Electrical self-learning networks: what followed the 2022 resistor network?

### Takeaway
The line moved from linear to nonlinear (32 twin MOSFET edges, XOR and nonlinear regression, fully in-circuit), then to imperfection physics and double descent on 32-edge hardware. I found no physical network larger than that; the scaling results (up to 13,664 edges) are SPICE simulation.

### Cited Findings
**Prior art (2022, outside the window)**
- [IN] Dillavou, Stern, Liu, Durian, "Demonstration of Decentralized Physics-Driven Learning," Phys. Rev. Applied 18, 014040 (2022), peer-reviewed, DOI 10.1103/PhysRevApplied.18.014040, arXiv:2108.00275. A network of identical resistive edges that self-adjust from local conditions; solves regression and classification. (record) — [OpenAlex/DOI](https://doi.org/10.1103/physrevapplied.18.014040)

**Nonlinear transistor network**
- [IN] Dillavou, Beyer, Stern, Liu, Miskin, Durian, "Machine learning without a processor: Emergent learning in a nonlinear analog network," PNAS 121(28), e2319718121 (2024), peer-reviewed, DOI 10.1073/pnas.2319718121, arXiv:2311.00537. (full text of v2) — [arXiv HTML](https://arxiv.org/html/2311.00537v2)
  - 32 twin edges (64 N-channel MOSFETs, ALD1106PBL). Fully analog, clockless update: op-amps and an analog multiplier charge a 22 uF gate capacitor per G_dot ∝ (V_F² − V_C²) (free and clamped twins exist simultaneously).
  - External: an Arduino Due applies inputs/labels via custom DACs, unfreezes learning for each step (100 us) and measures; MATLAB over USB. The paper says clamping and learning circuitry runs without it. 8-bit I/O.
  - Tasks: XOR (4 points; 10 s of unfrozen training, settles near 5 s), nonlinear regression (8 points; solved in about 4 s), 29 piecewise-linear regression tasks. Counting freezing and data switching roughly doubles the times. Learning time constant about 18 ms; voltage equilibration about 1 us (≤4 us).
  - Nudge: eta = 0.5 (XOR), eta = 1 (regression); eta ≥ 0.2 gives consistent results.
  - Power: inference about 151 uW total (XOR), 345 ± 72 uW (regression), about 10 to 20 pJ per edge per inference. **Learning about 100 mW per edge** (op-amps and multiplier).
  - Projections (not measured): about 10^7 edges in about 10 mm² at 180 nm CMOS; 100x faster gives about 100 fJ per edge.
  - Non-idealities: poor long-term fidelity of capacitor-stored gates; update-circuit bias pushes edges along null directions and sets an error floor; in rare cases gates can move the wrong way.
  - Stated limitations: high learning power, analog memory, about 100 kHz control speed, square lattice may be too simple, scaling of time/energy with size unanswered, at most 8 I/O nodes (6 used).

**Imperfection study (same hardware family)**
- [IN] Dillavou, Guzman, Liu, Durian, "Understanding and embracing imperfection in physical learning networks," PRX Intelligence (2026), peer-reviewed, DOI 10.1103/1gpd-w9sc; arXiv:2505.22887. — [record](https://doi.org/10.1103/1gpd-w9sc), [full text v2](https://arxiv.org/html/2505.22887)
  - Twin-network mismatch about 1 mV on about 100 mV drops; voltage-drop measurement error about 1%.
  - Dominant error: multiplier output offset about 5 mV → about 5 uA onto the capacitor → about 2.3 V/s gate drift. Summing-port current about 1 uA (smaller). Measured bias vectors (V/s): (2.9, 4.7), (−0.3, 2.0), (−1.8, 0.6). Electronic noise described as negligible and not quantified.
  - Effect: task alternation gives limit cycles instead of fixed points, even when a joint solution exists. "Overclamping" mitigates it (classification only; energy benefit not measured). Theory is linear and only qualitatively matches the cycles.

**Double descent in hardware**
- [IN] Dillavou, Rocks, Wycoff, Liu, Durian, "Double descent without digital computation," PNAS (2026), peer-reviewed, DOI 10.1073/pnas.2604421123; preprint arXiv:2511.17825 ("Analog Physical Systems Can Exhibit Double Descent"). Data: Dryad 10.5061/dryad.8cz8w9h6p. — [PNAS record](https://doi.org/10.1073/pnas.2604421123), [preprint full text](https://arxiv.org/html/2511.17825)
  - (Preprint v1) 32 self-adjusting MOSFET edges, 16 nodes; 2D linear-boundary binary classification with 7% flipped labels; 1 to 64 training points; no digital processor in training.
  - Overclamping offset about 112.5 mV. Double descent appears only with overclamping; without it training error is more than 2000x higher.
  - Imperfection: MOSFET tolerances under 10% described as hard to achieve; a digital twin would need about 1 mV (about 0.1%) accuracy.
  - Limitations: one network size, one task; peak near γ≈5 vs. large-scale prediction 1/2 (the preprint gives both 6.4 and about 5.3 for the peak).

**Power efficiency**
- Stern, Dillavou, Jayaraman, Durian, Liu, "Training self-learning circuits for power-efficient solutions," APL Machine Learning 2, 016114 (2024), peer-reviewed, DOI 10.1063/5.0181382; arXiv:2310.10437 ("Physical learning of power-efficient solutions", same authors, apparently the preprint). Analysis, simulation and experiment: initialization and a modified rule reduce power; lower power trades against higher error. (abstract) — [DOI record](https://doi.org/10.1063/5.0181382), [arXiv](https://arxiv.org/abs/2310.10437)

**Larger versions: simulation only**
- [SIM] Pandey, Wu, Alyahya, Ma (UC Berkeley), "Contrastive local learning in large nonlinear analog circuits," arXiv:2611.17561 (12 Nov 2026), preprint. ngspice with the ALD1106 model, orchestrated in Python (which also builds clamped values and applies updates). (full text) — [arXiv](https://arxiv.org/html/2611.17561)
  - Edges/tasks: 32 (XOR, regression), 147 (Ionosphere, 97.2% test), 1,247 (8x8-class digits, 1,797 images, 98.06% test), 13,664 (122-token language model).
  - Noise/mismatch: digits stays near 90% up to read noise σ≈30 mV; reference mismatch σVth = 10 mV, σβ/β = 0.5%, with little degradation over more than 10x increase.
  - Limitations: no measured hardware, energy or latency; mini-batch averaging has no local hardware implementation; some sweeps single-seed.
- Related theory/preprints not verified as hardware: Guzman, Ciarella, Liu, "...The Restricted Kirchhoff Machine," arXiv:2509.15842 (preprint) — [arXiv](https://arxiv.org/abs/2509.15842); "Physical Reinforcement Learning," arXiv:2511.17789 (CLLNs simulated) — [arXiv](https://arxiv.org/html/2511.17789). (snippet)

### Inferences
- Rough learning energy per edge per training step on the PNAS hardware = 100 mW × 100 us ≈ 10 uJ (my derivation from the paper's numbers, not a figure the paper states). This is about a million times its inference energy per edge.
- For a hobby build, the 32-edge design is the only nonlinear, fully in-circuit, published recipe with off-the-shelf transistors; the dominant practical risk the authors measured is analog multiplier offset, not noise.
- The simulation results suggest scaling is plausible but none of it is a hardware demonstration.

### Gaps
- No physical CLLN with more than 32 (twin) edges found. Searches: "Dillavou nonlinear analog network...", "2025 2026 arXiv self-learning circuit larger network ... MOSFET", OpenAlex citing list of the 2022 paper (139 citing works since 2023; I screened the 50 newest only).
- Integrated (CMOS tape-out) version of a CLLN: none found.
- PNAS 2026 double-descent published version not read; numbers above are from the preprint.
- Whether anyone outside Penn has replicated the hardware: nothing found.

## Memristive, analog-CMOS, oscillator and Ising implementations of equilibrium propagation or related rules

### Takeaway
I found no fully in-hardware equilibrium propagation on memristors, analog CMOS or oscillators. The hardware results are hardware-in-the-loop (D-Wave annealer, optical Ising machine, memristor arrays with host-computed gradients); memristor and oscillator EP circuits are simulation.

### Cited Findings
**Ising machines**
- [HIL] Laydevant, Marković, Grollier, "Training an Ising machine with equilibrium propagation," Nature Communications 15, 3671 (2024), peer-reviewed, DOI 10.1038/s41467-024-46879-4, arXiv:2305.18321. D-Wave quantum annealer; free phase = anneal, nudge phase = reverse anneal. (preprint full text, first ~100k characters) — [DOI record](https://doi.org/10.1038/s41467-024-46879-4), [arXiv](https://arxiv.org/html/2305.18321)
  - Dense 784-120-40 network on MNIST/100: test about 88.8 ± 1.5%, train about 98.8 ± 0.8%. About 9 ms per example; one 1,000-example epoch about 91 s of solver time; 50 epochs about 1.27 h.
  - Convolutional net: only tiny 3x3 patterns (100% on two training patterns).
  - Classical computer: computes the input-to-hidden product (inputs enter as bias fields) and applies SGD updates with clipping (the text does not say explicitly where dense update arithmetic runs; D-Wave has no on-machine weight adaptation in this work as I read it).
  - Noise/limits: stochastic annealer needed about 10 samples per phase (lowest energy kept); embedding about 6 physical spins per neuron; MNIST/100 only because of machine-time cost.
- [HIL] Vanden Abeele, Veraldi, Pierangeli, Conti, Massar, "Optical Implementation of Equilibrium Propagation Using Spatial Photonic Ising Machines," arXiv:2606.13454 (2026), preprint. Hybrid optical-digital; Wine dataset experimentally, MNIST numerically only; abstract gives no accuracy. (abstract) — [arXiv](https://arxiv.org/abs/2606.13454)
- Further Ising/CIM EP items exist (e.g. arXiv:2606.09117, arXiv:2607.16271) that I did not check for physical hardware use. — [OpenAlex listing](https://api.openalex.org/?oql=get%20works%20since%202023%20about%20(stemmed%20%22equilibrium%20propagation%22%20AND%20(stemmed%20%22Ising%20machine%22%20OR%20chip%20OR%20experimental%20OR%20hardware%20OR%20memristor%20OR%20oscillator)))

**Memristor arrays**
- Prior art (2022): [HIL or partly in-array, unverified] Yi, Kendall, Williams, Kumar, "Activity-difference training of deep neural networks using memristor crossbars," Nature Electronics, online Nov 2022, pp. 45–51, peer-reviewed, DOI 10.1038/s41928-022-00869-w. 64x64 TaOx arrays with integrated CMOS; local activity-difference gradients with Hopfield-like energy minimization; Braille-word classification. Paywalled; I could not verify which steps run off-chip. (record + snippet) — [DOI](https://doi.org/10.1038/s41928-022-00869-w)
- [HIL] Renaudineau, Diallo, ... Querlioz (15 authors), "Forward-only learning in memristor arrays with month-scale stability," arXiv:2601.09903 (2026), preprint. Forward-Forward-type local rules, not EP. (full text) — [arXiv](https://arxiv.org/html/2601.09903v1)
  - HfOx on 130 nm CMOS: 32x64 2T1R array (2,048 devices) and 128x64 1T1R (8,192 devices; abstract says 8,064).
  - Task: 4-class bear-image subset on 32 features from a software ResNet-18. Two-layer: backprop 90.0 ± 1.1%, supervised forward-forward 89.5 ± 1.4%, competitive forward 89.6 ± 1.8% (software about 93.8%).
  - Host computes gradients and picks devices; only reset pulses (and MAC on the small array) are on chip.
  - Device numbers: 90.7% of states drift <3 uS after 90 days; stochastic pulse-to-pulse updates; reset about 35 pJ/pulse (large array), 0.84 pJ (optimized devices); about 387 pJ for program-and-verify.
- [SIM] Oh, An, Cho, Yoon, Min, "Memristor Crossbar Circuits Implementing Equilibrium Propagation for On-Device Learning," Micromachines 14, 1367 (2023), peer-reviewed, DOI 10.3390/mi14071367. Circuit simulation; 96.7% simulated recognition. (snippet) — [MDPI](https://www.mdpi.com/2072-666X/14/7/1367)
- [SIM/fabrication] Choi et al., "Fabrication and Device-Aware Simulation of Vertical 3D PCM for Fully Analog Equilibrium Propagation," JSTS 26(5) (2026), DOI 10.5573/jsts.2026.26.5.415. Title indicates devices were fabricated but training was simulated. (record) — [DOI](https://doi.org/10.5573/jsts.2026.26.5.415)

**Oscillators and analog circuits**
- [SIM] Rageau, Grollier, "Training and synchronizing oscillator networks with Equilibrium Propagation," Neuromorph. Comput. Eng. (2025), DOI 10.1088/2634-4386/adebaa. — [DOI](https://doi.org/10.1088/2634-4386/adebaa) (record; simulation status inferred from abstract wording)
- [SIM] Wang, Wanjura, Marquardt, "Training coupled phase oscillators as a neuromorphic platform using equilibrium propagation," Neuromorph. Comput. Eng. (2024), DOI 10.1088/2634-4386/ad752b. (record) — [DOI](https://doi.org/10.1088/2634-4386/ad752b)
- [SIM] Gower, "How to Train an Oscillator Ising Machine using Equilibrium Propagation," ICONS 2025, DOI 10.1109/ICONS69015.2025.00042, arXiv:2505.02103. Abstract says simulations. (record) — [arXiv](https://arxiv.org/pdf/2505.02103)
- [SIM] Farasat, Rathnayake, Shukla, "Susceptibility Bottlenecks in Equilibrium Propagation Using Oscillator Ising Machines," arXiv:2611.14727 (2026), preprint. (record; not read) — [arXiv](https://arxiv.org/pdf/2611.14727)

**Organic neuromorphic (in-circuit training, but backprop rather than a contrastive rule)**
- van Doremaele, Stevens, Ringeling, Spolaor, Fattori, van de Burgt, "Hardware implementation of backpropagation using progressive gradient descent for in situ training of multilayer neural networks," Science Advances (2024), peer-reviewed, DOI 10.1126/sciadv.ado8999. (record; not read) — [DOI](https://doi.org/10.1126/sciadv.ado8999)
- van Doremaele, Ji, Rivnay, van de Burgt, "A retrainable neuromorphic biosensor for on-chip learning and classification," Nature Electronics (2023), peer-reviewed, DOI 10.1038/s41928-023-01020-z. (record; not read) — [DOI](https://doi.org/10.1038/s41928-023-01020-z)

**Review statement on the state of hardware EP**
- Momeni, Rahmani, Scellier, Wright, McMahon et al., "Training of physical neural networks," Nature (2025), DOI 10.1038/s41586-025-09384-2, arXiv:2406.03372: says energy gains require EP "implemented in the lab without digital processing or external memory", that comparing two boundary-condition states is experimentally hard, and that existing EP-like implementations "resorted to external memory to store the states between the two phases." (preprint full text, first ~100k characters) — [arXiv](https://arxiv.org/html/2406.03372)

### Inferences
- The twin-network trick (Penn) is the demonstrated way to avoid storing the free-phase state; no memristor or oscillator work found here has matched it in hardware.
- D-Wave and SPIM results show physics can produce the two equilibria, but not that the substrate updates itself.

### Gaps
- No peer-reviewed measured memristor chip running EP found. Searches: "first experimental on-chip equilibrium propagation memristor crossbar...", "memristor chip experiment local learning rule equilibrium-propagation-like...", OpenAlex `("equilibrium propagation" OR "contrastive local learning" OR ...) AND (fabricated OR "experimental demonstration" OR breadboard ...)` (12 results).
- No measured analog-CMOS or electronic-oscillator EP chip found. Search: "2025 2026 experimental equilibrium propagation analog electronic hardware oscillator network measured chip".
- Rain Neuromorphics / Kendall hardware since 2022: nothing found.

## Field-programmable analog arrays and floating-gate arrays: learning results and what can be bought in 2026

### Takeaway
Purchasable FPAA hardware exists through Okika Devices (also listed on DigiKey): small switched-capacitor-family boards at roughly €130 to €300 and an SoC FPAA board at about €2,300. I found no published in-fabric contrastive/EP learning on any of them; FPAA learning results come from Georgia Tech research chips with a microprocessor in the loop.

### Cited Findings
**Learning results**
- Prior art (2018): Hasler and Shah, VMM+WTA classifier learning on a large-scale SoC FPAA using its on-board 16-bit microprocessor and SRAM (processor-computed update). JETCAS 2018. (snippet) — [PDF](https://hasler.ece.gatech.edu/LearningSoCFPAA_VMMWTA_Algorithm_JETCAS2018a.pdf)
- Sonnadara and Shah (U. Maryland), npj Unconventional Computing (2025): floating-gate multiple-input translinear elements with on-chip weight adaptation; neural-decoding Pearson correlation improved from 0.07 to 0.69. Not an SoC FPAA product; DOI not captured. (snippet) — [NSF PAR copy search result](https://par.nsf.gov/servlets/purl/10666223)

**Products (checked 2026-12-25)**
- OTC2902K SoC FPAA development board (56 CABs, 42 CLBs, 21 analog I/O, 16-bit embedded MCU, USB-C; "Active"): DigiKey NL €2,296.33 ex VAT (€2,778.56 inc.), €44.11 shipping, 5 in stock, about 2-day ship from Okika, purchase limit per 30 days. Fetched directly. — [DigiKey NL](https://www.digikey.nl/en/products/detail/okika-devices/OTC2902K/28167253)
  - A search snippet of Okika's store showed $2,499; other DigiKey regions showed different prices and stock. (snippet)
- FlexAnalog AN231E04-based boards (DigiKey search snippets, not fetched): AN231K04-SING1 €132.58 ex VAT (FR); AN231K04-DUAL2 €187.62 (IE); AN231K04-QUAD4 £223.62 (UK) / €254.12 (NL). — [SING1](https://www.digikey.fr/en/products/detail/okika-devices/AN231K04-SING1/28144024), [DUAL2](https://www.digikey.ie/en/products/detail/okika-devices/AN231K04-DUAL2/28167223), [QUAD4](https://www.digikey.co.uk/en/products/detail/okika-devices/AN231K04-QUAD4/28167247)
- Bare AN231E04 IC: about €10.20 at qty 10, about €7.19 at qty 260 (DigiKey IT, snippet). — [DigiKey](https://www.digikey.it/en/products/detail/okika-devices/AN231E04-QFNSP/28167850)
- Raspberry Pi HAT OTC2310K04-PIKA (4x AN231E04): ¥24,780 before tax on DigiKey JP (snippet); vendor pages showed $156 on one page and $299 on another. — [DigiKey JP](https://www.digikey.jp/en/products/detail/okika-devices/OTC2310K04-PIKA/28167251)
- Okika vendor store (snippets only; site did not resolve on fetch): SING1 $156 or $199, DUAL2 $219 or $249, QUAD4 $299, OTC2312 Arduino shield $81.25 (announced June 2026); academic discounts offered. — [Okika FlexAnalog boards](https://okikadevices.com/collections/flexanalog-development-boards), [OTC2312 announcement](https://okikadevices.com/blogs/news-insights/okika-debuts-otc2312-flexanalog%E2%84%A2-arduino-shield)

### Inferences
- FPAA routes to learning available to a hobbyist are [HIL] or microcontroller-in-the-loop: the fabric computes, an MCU computes and rewrites parameters. That would not satisfy a strict "substrate computes the update" audit unless the update is built as an analog circuit in the fabric, for which I found no published example.
- The AN231E04 is, to my background knowledge, a reconfigurable switched-capacitor part with digitally loaded configuration rather than a floating-gate array; verify on the datasheet before planning around it.

### Gaps
- Whether OTC2902 is floating-gate and derived from the Georgia Tech SoC FPAA: not verified (Okika product page would not load).
- Outside access to Georgia Tech RASP boards or a remote system: nothing found. Searches: "Hasler floating-gate FPAA on-chip learning 2024 2025 2026 SoC FPAA availability", "RASP floating-gate FPAA availability to researchers remote system ... 2025".
- No published learning demonstration on any Okika/Anadigm board found (searches above plus "field-programmable analog array buy 2026 price...").
- Other vendors of purchasable floating-gate analog arrays for learning: none surfaced; I did not search exhaustively (e.g. ALD EPADs not checked).

## Fluidic, microfluidic and flow-network learning

### Takeaway
One small physical supervised-learning claim exists (a 2x2 "Fluidic Learning Channel" network, IEEE RoboSoft 2026), known to me only from search summaries. I found no physical flow network implementing a two-phase/coupled-learning rule.

### Cited Findings
- [IN claimed; unverified] Wu, Lee, Terrile, Hauser (Bristol), "Physical Learning in Soft Fluidic Channels through Experience," IEEE RoboSoft 2026, Kanazawa (p. 142), conference paper. Channel conductance changes with its flow-rate history; experiments show a 2x2 network learning to map two input flow rates to a target pressure at one output. DOI not obtained; full text and supervision mechanism not read (both fetches failed). (snippet) — [Bristol research portal](https://research-information.bris.ac.uk/en/publications/physical-learning-in-soft-fluidic-channels-through-experience/); a third-party simulation re-implementation exists: [GitHub](https://github.com/deanthonycarton-ops/flc-2x2-reproduction)
- Physical self-organization, not supervised learning: "Self-organized homogenization of flow networks," arXiv:2410.19089: hydrogel-walled networks erode by local adaptation toward homogeneous flow regardless of initial geometry. (snippet) — [arXiv](https://arxiv.org/pdf/2410.19089)
- Theory: a slime-mould-inspired local adaptive mechanism for flow networks, arXiv:2309.16988 (tube thickness tuned from local information; output error carried by a chemical signal). (snippet) — [arXiv](https://arxiv.org/html/2309.16988)
- Memory, not training: fluidic hysterons in flow networks, arXiv:2607.15122 (Yale, reported in Phys. Rev. X). (snippet) — [arXiv](https://arxiv.org/pdf/2607.15122)
- Theory prior art: Stern et al., "Supervised learning in physical networks: from machine learning to learning machines," Phys. Rev. X 11, 021045 (2021): coupled learning for flow networks, with an approximate rule proposed because the full rule is hard to realise physically. — [PRX](https://dx.doi.org/10.1103/PhysRevX.11.021045)

### Inferences
- For a small lab, a flow substrate has essentially no validated hardware recipe for contrastive learning; it would be a research contribution in itself, not a replication.

### Gaps
- No 3D-printed or soft-valve network performing coupled learning found. Searches: "flow network physically learns adaptive microfluidic channels local rule experiment 2025 2026", "fluidic network learns experiment tunable valves physical learning 2026 arXiv soft valves training flow", "'Fluidic Learning Channel' RoboSoft 2026...".
- No biologically inspired adaptive transport network (e.g. Physarum, vascular) trained on a supervised task in the lab found in those searches.

## Photonic in-situ training: how much of the update loop is physical?

### Takeaway
Photonics has the most mature hardware: forward passes, and in several cases backward passes or gradient measurement, are physical. In the papers checked, the weight update itself is computed or applied by conventional electronics.

### Cited Findings
- [HIL] Pai, Sun, Hughes, Park, Bartlett, ... (14 authors), "Experimentally realized in situ backpropagation for deep learning in photonic neural networks," Science (2023), peer-reviewed, DOI 10.1126/science.ade8450, arXiv:2205.08501. (preprint full text, first ~100k characters) — [arXiv](https://arxiv.org/html/2205.08501)
  - 6x6 triangular MZI mesh (15 MZIs, 4x4 unitary), 3 layers (same chip reprogrammed per layer); 2D toy tasks: circle 96% test / 93% train, moons 94/87 (97/95 with ground-truth phases), ring inference only 90%.
  - Computer: absolute-value nonlinearity, softmax cross-entropy and derivatives, gradient subtraction, Adam updates (an all-analog gradient measurement is demonstrated/proposed via adjoint phase sweep).
  - Noise/limits: gradient error grows near convergence (loss, thermal crosstalk); ground-truth phases cut gradient error about 10x; up to 31 h training (limited by imaging stage). ADC up to about 40 fJ vs about 1 fJ/bit modulators.
- [HIL] Ashtiani, Idjadi, Kim (Nokia), "Integrated photonic neural network with on-chip backpropagation training," Nature (2026), peer-reviewed, DOI 10.1038/s41586-026-10262-8, arXiv:2506.14575. (preprint full text) — [arXiv](https://arxiv.org/html/2506.14575)
  - 2-8-1 network; XOR and 2D points (50 training of 200; 92.5% best). On chip: weighted sums, ReLU, ReLU gradient, backward error. Microcontroller: output activation, MSE, storage, control; the update arithmetic location is not explicit (likely off-chip, my reading).
  - Nonidealities: weight variation up to 0.273 on a [−1, 1] range; MAC error mean −0.0047, SD 0.366; waveguide thickness/width/loss variation about 2.2/1.2/17%; ±2 °C drift uncontrolled. No speed or energy figures.
- [HIL] Momeni, Rahmani, Malléjac, del Hougne, Fleury, "Backpropagation-free training of deep physical neural networks," Science 382, 1297 (2023), peer-reviewed, DOI 10.1126/science.adi8474, arXiv:2304.11042. Forward-forward-type local objective on acoustic, microwave and optical systems; physical positive/negative passes, digital computer computes loss and layer updates. Vowels: acoustic 94.23% test, microwave about 96%, optics 96.73%; optics MNIST 97.21% (optical data reused from an earlier study). (preprint full text) — [arXiv](https://arxiv.org/html/2304.11042), [record](https://doi.org/10.1126/science.adi8474)
- Xue, Zhou, Xu, Yu, Dai, Fang, "Fully forward mode training for optical neural networks," Nature 632, 280 (2024), peer-reviewed, DOI 10.1038/s41586-024-07687-4. Free-space and integrated optics run "the majority" of training operations physically; claims accuracy equal to the ideal model for deep networks with millions of parameters; 5.40×10^18 OPS/W for sub-photon all-optical processing (an inference-type figure, not energy per update). (abstract) — [record](https://doi.org/10.1038/s41586-024-07687-4)
- Bandyopadhyay, Sludds, Krastanov, Hamerly, Harris, Bunandar, Streshinsky, Hochberg, Englund, "Single-chip photonic deep neural network with forward-only training," Nature Photonics 18, 1335 (2024), peer-reviewed, DOI 10.1038/s41566-024-01567-z, arXiv:2208.01623. 3 layers, 12 nonlinear units; vowel classification 92.7% (same as digital); ns latency and fJ/op are projections. In-situ training; abstract does not say where updates are computed. (abstract) — [arXiv](https://arxiv.org/abs/2208.01623)
- Preprints using perturbative/model-free physical gradients (snippets only): Guo et al., arXiv:2506.18041 (microring weight bank, multiplexed gradient descent) — [arXiv](https://arxiv.org/html/2506.18041v1); Skalli et al., arXiv:2503.16943 ("fully autonomous" VCSEL network with model-free training) — [arXiv](https://arxiv.org/pdf/2503.16943v1)
- Self-adapting photorefractive learning machines appear only as proposal (Hamiltonian echo backpropagation, arXiv:2103.04992, prior art). — [arXiv](https://arxiv.org/pdf/2103.04992)

### Inferences
- None of the fetched photonic papers is a demonstration where the medium updates its own weights; "in situ" means gradients or passes are physical.
- None of this is reachable at hobby scale compared with electronics (custom silicon photonics or lab optics).

### Gaps
- No 2023–2026 experimental self-adapting photorefractive learner found. Search: "self-adapting photorefractive OR 'self-organizing' optical network in situ learning experiment 2024 2025 2026...".
- Skalli et al.'s autonomy claim (what runs on the FPGA/PC) not verified.
- No experimental contrastive/EP photonic-chip demonstration found apart from the SPIM preprint above.

## Chemical, DNA and reaction-network systems with a local learning rule

### Takeaway
DNA strand-displacement networks now perform autonomous supervised learning in a test tube (100-bit patterns, 2025), but by writing training examples into concentration memories, not by an iterative error-driven or contrastive rule. No experimental chemical contrastive/EP learner found.

### Cited Findings
- [IN] Cherry and Qian, "Supervised learning in DNA neural networks," Nature 645, 639–647 (3 Sep 2025), peer-reviewed, DOI 10.1038/s41586-025-09479-w. Molecules "autonomously carry out supervised learning in vitro"; classifies three different sets of 100-bit patterns; training data integrated directly into concentration memories, then used on test data; prior molecular systems computed parameters in silico. (abstract) — [record](https://doi.org/10.1038/s41586-025-09479-w)
  - More than a thousand strand types per droplet (billions of strands). — [Caltech news](https://www.caltech.edu/about/news/dna-based-neural-network-learns-from-examples-to-solve-problems)
  - Trained network split into 24 aliquots for separate tests; authors say the approach does not extend naturally to deeper networks. (snippet) — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12443606/)
  - Kinetics are minutes-to-hours (statement from a review). (snippet) — [PMC review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12748929/)
- [SIM] Senderovich, Zigelman, Gat, "Multi-domain Local Learning in Physical Networks from Excess Entropy Production," arXiv:2612.03459 (Dec 2026), preprint; local rule demonstrated numerically in chemical and thermoelectric networks. (snippet) — [arXiv](https://arxiv.org/html/2612.03459)

### Inferences
- The DNA result is the hardest in-system "learning from examples" task here, but it is accumulation (Hebbian-like, one-pass) rather than a free/nudged comparison, so it does not test the two-phase rule.

### Gaps
- Exact training/test durations, accuracy and a detailed strand count not extracted (Nature returned 503, PMC fetch timed out).
- No experimental polymer, electrochemical or enzymatic reaction network learning by a contrastive rule found. Search: "chemical reaction network OR polymer OR organic electrochemical experiment learns local rule contrastive 2025 2026 physical learning demonstration"; "organic electrochemical transistor OR nanowire network physical self-learning experiment...". Self-organizing nanowire networks surfaced as a review (Nature Reviews Physics 2026, arXiv:2509.00747), not as a supervised local-rule demonstration. — [arXiv](https://arxiv.org/pdf/2509.00747)

## Across all: largest scale, hardest fully in-system task, and author-named limitations

### Takeaway
For a fully in-system iterative (contrastive) rule, the electronic state of the art is 32 twin edges doing XOR, nonlinear regression and 2D classification. Larger and harder results all move the update into a computer, or are simulations.

### Cited Findings
Summary of classifications (sources are in the sections above):

| Work | Substrate | Update computed/applied by | Scale | Hardest task | Speed / energy |
|---|---|---|---|---|---|
| Dillavou 2022 (prior) | resistor edges | circuit [IN] | small | regression, classification | not extracted |
| [Dillavou PNAS 2024](https://arxiv.org/html/2311.00537v2) | MOSFET twin network | circuit [IN] | 32 edges | XOR, nonlinear regression | 100 us/step, ~s training; 100 mW/edge learning |
| [Dillavou PNAS 2026](https://arxiv.org/html/2511.17825) | same family | circuit [IN] | 32 edges, 16 nodes | noisy 2D classification, double descent | not reported |
| [Cherry & Qian 2025](https://doi.org/10.1038/s41586-025-09479-w) | DNA | molecules [IN] | >1000 strand types | 100-bit pattern classes | slow (min–h) |
| [Wu et al. 2026](https://research-information.bris.ac.uk/en/publications/physical-learning-in-soft-fluidic-channels-through-experience/) | soft fluidic | channel [IN, unverified] | 2x2 | 2-input regression-like map | not known |
| [Laydevant 2024](https://arxiv.org/html/2305.18321) | D-Wave | computer [HIL] | 784-120-40 | MNIST/100, 88.8% | ~9 ms/example |
| [Renaudineau 2026](https://arxiv.org/html/2601.09903v1) | memristor | host computes, chip pulses [HIL] | ≤8,192 devices | 4-class on 32 features, ~90% | 0.84–35 pJ/pulse |
| [Pai 2023](https://arxiv.org/html/2205.08501) | MZI mesh | computer [HIL] | 4x4, 3 layers | 2D toy, 94–97% | up to 31 h |
| [Ashtiani 2026](https://arxiv.org/html/2506.14575) | photonic chip | microcontroller [HIL] | 2-8-1 | XOR, 2D points | not reported |
| [Momeni 2023](https://arxiv.org/html/2304.11042) | wave systems | computer [HIL] | small physical layers | MNIST 97.21% (optics) | not extracted |
| [Pandey 2026](https://arxiv.org/html/2611.17561) | MOSFET CLLN | [SIM] | 13,664 edges | language model | none measured |

Author-named limitations recurring across hardware papers:
- Update-circuit bias/offset sets error floors and causes drift and limit cycles — [Dillavou et al.](https://arxiv.org/html/2505.22887)
- Learning power far above inference power; analog weight retention poor — [Dillavou PNAS](https://arxiv.org/html/2311.00537v2)
- No local hardware mini-batch averaging — [Pandey](https://arxiv.org/html/2611.17561)
- Gradient measurement degrades as gradients shrink near convergence — [Pai](https://arxiv.org/html/2205.08501)
- Device stochasticity, variability and limited pulse budgets — [Renaudineau](https://arxiv.org/html/2601.09903v1)
- External memory between phases is the common shortcut in EP-like hardware — [Momeni review](https://arxiv.org/html/2406.03372)

### Inferences
- On the "who computes and applies the update" criterion, the only substrate with a repeatedly published, iterative, in-substrate two-phase rule among those surveyed here is self-adjusting analog electronics (Penn CLLNs). It has therefore best "earned" a small physical build; the design risks to simulate first are multiplier offset (about 5 mV in their build), gate-capacitor drift and overclamping.
- A realistic hobby replication would use discrete matched MOSFET arrays, op-amps/multipliers and a microcontroller only for data presentation, rather than an FPAA or memristors. The cost of such a build was not found and should be estimated from the paper's bill of materials.
- Mechanical experiments are outside this report's scope (covered by other researchers), so the comparison above excludes them.

### Gaps
- No bill of materials or per-edge cost for the Penn circuit was found or searched in detail.
- Screening was not exhaustive: the 2022-paper citation list has 139 works since 2023 and only the newest 50 were reviewed; IEEE circuit conferences were sampled lightly.
- Items marked (snippet) or (record) should be checked against full text before being quoted as established.
