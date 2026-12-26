# Designed mechanical devices computing XOR / parity / non-monotone functions: prior art and vocabulary (compiled 2026-12-25)

Evidence tags: **[full]** full text read; **[abs]** abstract or bibliographic record read (OpenAlex); **[snip]** search-result summary only, so verify before quoting. "PR" = peer-reviewed venue; "preprint" = not peer-reviewed.

Headline for the writer: non-monotone and parity computation by one element is **known** (single-device MEMS XOR; a single multi-peak negative-differential-resistance diode doing 11-bit parity, 1988; a single non-monotonic neuron doing XOR). Snap-through mechanical logic is a large field. No paper was found doing 3-bit parity with one displacement-controlled snap-through element read through its reaction force. That is "not found", not "proven novel".

## 1. Published mechanical devices computing XOR / XNOR / parity / full adder

### Takeaway
XOR and full adders are routine in mechanical logic, built from arrays of bistable beams, conductive-rubber switch networks, origami, or MEMS devices. Nothing found matches "summed analog input into one monostable snap element, sign of the reaction = parity".

### Cited Findings
- Chowdhury, Saab, Tabib-Azar, "Single-device 'XOR' and 'AND' gates for high speed, very low power LSI mechanical processors", *Sensors and Actuators A* 188:481 (2012), PR, [doi:10.1016/j.sna.2012.05.005](https://doi.org/10.1016/j.sna.2012.05.005). Electrostatically actuated MEMS; one XOR device. [abs]
- Companion conference paper: the two gate electrodes attract the bridge only when they differ ("00" and "11" give no attraction), and one device replaces the 8 switches a conventional switch-built XOR needs. [Chowdhury et al., Hilton Head 2012](https://transducer-research-foundation.org/technical_digests/HiltonHead_2012/hh2012_0413.pdf), [doi:10.31438/trf.hh2012.110](https://doi.org/10.31438/trf.hh2012.110) [snip]
- Hafiz, Kosuru, Younis, "Microelectromechanical reprogrammable logic device", *Nat. Commun.* 7:11137 (2016), PR, [doi:10.1038/ncomms11137](https://doi.org/10.1038/ncomms11137). A single resonator whose linear resonance is electrothermally tuned performs all fundamental 2-bit functions and n-bit operations; the function is chosen by the drive frequency. [abs]
- Mahboob, Flurin, Nishiguchi, Fujiwara, Yamaguchi, "Interconnect-free parallel logic circuits in a single mechanical resonator", *Nat. Commun.* 2:198 (2011), PR, [doi:10.1038/ncomms1201](https://doi.org/10.1038/ncomms1201). Listed in the reference list of Yasuda et al. 2021; content not read here. [abs]
- Kazmi et al., "Tunable nanoelectromechanical resonator for logic computations", *Nanoscale* (2017), PR, [doi:10.1039/c6nr07835d](https://doi.org/10.1039/c6nr07835d): one doubly clamped nanobeam doing NOR, NOT, XNOR, XOR, AND. [abs]
- Mei, Meng, Zhao, Chen, "A mechanical metamaterial with reprogrammable logical functions", *Nat. Commun.* 12:7234 (2021), PR, [doi:10.1038/s41467-021-27608-7](https://doi.org/10.1038/s41467-021-27608-7). Curved bistable beams; basic unit = 2 input + 1 output beam; inputs shift the output's critical snap-through force; inputs are loaded first, the output is then excited to read; a slide switch resets the unit; combinational and sequential (memory) logic; gates chained. [full, via PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8668933). The fetch tool reported NOR/NAND/NOT/OR/AND, half adder, crossover and S-R latch but did **not** find an explicit XOR circuit, although a search summary claims XOR/XNOR. Check the PDF before citing this for XOR.
- El Helou, Buskohl, Tabor, Harne, "Digital logic gates in soft, conductive mechanical metamaterials", *Nat. Commun.* (2021), PR, [doi:10.1038/s41467-021-21920-y](https://doi.org/10.1038/s41467-021-21920-y): reconfigurable conductive-polymer cellular structures realise all digital logic gates and assemblies (mechanical input, electrical output). [snip]
- El Helou, Grossmann, Tabor, Buskohl, Harne, "Mechanical integrated circuit materials", *Nature* 608:699 (2022), PR, [doi:10.1038/s41586-022-05004-5](https://doi.org/10.1038/s41586-022-05004-5): combinational logic synthesised from Boolean functions, including a full adder (mechanical inputs A, B, Cin; electrical Sum and Carry). [snip]
- Song, Panas, Chizari, Shaw, Jackson, Hopkins, Pascall, "Additively manufacturable micro-mechanical logic gates", *Nat. Commun.* (2019), PR, [doi:10.1038/s41467-019-08678-0](https://doi.org/10.1038/s41467-019-08678-0). Flexure-based compliant gates. [abs; record only]
- Treml, Gillman, Buskohl, Vaia, "Origami mechanologic", *PNAS* (2018), PR, [doi:10.1073/pnas.1805122115](https://doi.org/10.1073/pnas.1805122115). [record only]
- Meng, Chen, Mei, Lai, Li, Chen, "Bistability-based foldable origami mechanical logic gates", *Extreme Mech. Lett.* (2021), PR, [doi:10.1016/j.eml.2021.101180](https://doi.org/10.1016/j.eml.2021.101180). [record only]
- Serra-Garcia, "Turing-complete mechanical processor via automated nonlinear system design", *Phys. Rev. E* 100:042202 (2019), PR, [doi:10.1103/PhysRevE.100.042202](https://doi.org/10.1103/PhysRevE.100.042202), arXiv:1906.05846. Simulation only: a universal gate as a nonlinear mass-spring-damper model, compiled into an adder and an 8-bit processor. [abs] A secondary summary gives 2744 linear and 9795 nonlinear springs. [snip](https://arxiv.org/pdf/1906.05846)
- Waheed, Myant, Dobson, "Boolean AND/OR mechanical logic using multi-plane mechanical metamaterials", *Extreme Mech. Lett.* (2020), PR, [doi:10.1016/j.eml.2020.100865](https://doi.org/10.1016/j.eml.2020.100865). A related abstract by Waheed and Myant describes control of the buckling of a **biased von Mises truss** to perform AND/OR ([doi:10.1115/1.0001882v](https://doi.org/10.1115/1.0001882v)). [abs] Closest "von Mises truss as logic" precedent found; AND/OR only.
- Jiang, Korpas, Raney, "Bifurcation-based embodied logic and autonomous actuation", *Nat. Commun.* (2019), PR, [doi:10.1038/s41467-018-08055-3](https://doi.org/10.1038/s41467-018-08055-3). [record only]

2023 to 2026:
- Yang et al., "Bistable soft shells for programmable mechanical logic", *Adv. Sci.* (2024), PR, [doi:10.1002/advs.202412372](https://doi.org/10.1002/advs.202412372): shells "work only once for each input pulse". [abs]
- Jiang, Chen, Wang, Tan, Yan et al., "Modular bistable mechanical metamaterials...logic operations", *Materials Today* (2025; online 2024), PR, [doi:10.1016/j.mattod.2024.12.013](https://doi.org/10.1016/j.mattod.2024.12.013): claims all combinational logic, shown with gates, full adders, full subtractors. [snip]
- Yin, Mei, Chen, "Mechanical metamaterials with reprogrammable sequential deformation for analog-to-digital encoding and computing", *Adv. Mater.* 38:e74376 (2026), PR, [doi:10.1002/adma.74376](https://doi.org/10.1002/adma.74376). Multistable series of snap-through units under one uniaxial compression; continuous input gives digital output; analog-to-digital conversion and FPGA-like logic. [abs] A search summary says von Mises truss units feed an antisymmetric bistable output and give AND, OR or XOR depending on input depth [snip](https://advanced.onlinelibrary.wiley.com/doi/10.1002/adma.74376). **Most relevant recent neighbour (continuous 1-D input, non-monotone digital output); read the full text.**
- Xi et al., "Reconfigurable mechanical logic metamaterial" (8OSME proceedings, 2026), [doi:10.1007/978-981-96-8661-2_11](https://doi.org/10.1007/978-981-96-8661-2_11): 4R-linkage motion bifurcation; half/full adder and subtractor. [snip]
- Chen, Straney, Pasini, "Rotary electromechanical system integrating non-reciprocal memory and combinational logic", *Adv. Sci.* (2026), PR, [doi:10.1002/advs.202522133](https://doi.org/10.1002/advs.202522133). [abs]
- Hu, Tan, Chen, Yan, "Spatially programmable origami networks enable high-density mechanical computing", *Nat. Commun.* (2025), PR, [doi:10.1038/s41467-025-64956-0](https://doi.org/10.1038/s41467-025-64956-0); Byun, Pal, Ko, Sitti, "Integrated mechanical computing for autonomous soft machines", *Nat. Commun.* (2024), PR, [doi:10.1038/s41467-024-47201-y](https://doi.org/10.1038/s41467-024-47201-y). [records only]

Electronic and neural analogues of "one non-monotone element = parity":
- Lakhani, Potter, Hier, "Eleven-bit parity generator with a single, vertically integrated resonant tunnelling device", *Electronics Letters* (1988), PR, [doi:10.1049/el:19880461](https://doi.org/10.1049/el:19880461): five negative-differential-resistance regions; "a single device replaced a large number of exclusive-OR gates". [abs] **This is the direct conceptual precedent (N-shaped characteristic read as parity).**
- Gidon et al., *Science* (2020), PR, [doi:10.1126/science.aax6239](https://doi.org/10.1126/science.aax6239): non-monotonic dendritic calcium spikes allow XOR-like computation in one neuron. [snip]
- A single neuron with a non-monotonic activation solves XOR: [Noel et al., arXiv:2111.04020](https://arxiv.org/pdf/2111.04020) and [Noel et al., "Growing Cosine Unit", arXiv:2108.12943](https://arxiv.org/pdf/2108.12943), preprints. [snip] (Author names from background knowledge.)

### Inferences
- Taxonomy. The project device is **combinational** (in the monostable regime), **volatile**, **analog-summing / threshold-free input**, **quasi-static**, with a **displacement (sign) output**. Most snap-through logic is the opposite: non-volatile bistable states, sequential loading and explicit reset. Yasuda et al. use "non-volatile" vs "volatile", but their "volatile" means dynamic systems needing energy to hold state, so say it carefully.
- Cascading: the output is a small anchor displacement much weaker than the input, so it cannot drive a second stage without gain or a stored-energy element. No cascading claim should be made.
- Device check worth making (own mechanics, not from a source): for a symmetric two-bar truss with apex moving vertically, the **vertical** reaction is odd and N-shaped (three zeros, so four alternating signs = 3-bit parity), while the **horizontal** reaction / bar compression is even in apex height (at most two sign changes around a threshold, XOR-like but not parity). Confirm the anchor component being read is the one along apex motion.

### Gaps
- Not found: any paper computing parity (3-bit or n-bit) with a single mechanical snap-through or negative-stiffness element, displacement-controlled or otherwise. Searches tried: "mechanical XOR gate bistable beam snap-through metamaterial logic"; "mechanical parity"/parity + full adder + bistable springs; "non-monotonic mechanical response negative stiffness element computes XOR single element"; "2025 2026 mechanical XOR gate single bistable unit combinational reset-free"; OpenAlex boolean queries (XOR/XNOR/full adder/parity × bistable/snap-through/buckling/origami/compliant/negative stiffness; "mechanical logic|computing" × von Mises/negative stiffness/non-monotonic/combinational/XOR/parity). First result pages only; no forward-citation crawl; patents and pre-digital mechanism literature (linkages, Merkle-type rod logic) were not searched. OpenAlex semantic search returned HTTP 503.
- Element counts, reset and cascadability were not verified for entries marked [snip], [abs] or record only.

## 2. Single snap element under displacement control; vocabulary for the two regimes

### Takeaway
The mechanics is classical: **hard device** (displacement control) vs **soft device** (force/load control), **snap-through** (jump under load control) vs **snap-back** (jump under displacement control), with series compliance interpolating between them. No paper was found that uses a monostable negative-stiffness element's N-curve *as the computation*.

### Cited Findings
- Puglisi, Truskinovsky, "Mechanics of a discrete chain with bi-stable elements", *J. Mech. Phys. Solids* 48:1 (2000), PR, [doi:10.1016/S0022-5096(99)00006-X](https://doi.org/10.1016/s0022-5096(99)00006-x). The standard soft-device / hard-device analysis of bistable chains. [record; content not read]
- In the related muscle-mechanics literature, the bistable zone in a soft device is much broader than in a hard device; the global-minimum (relaxed) energy is convex in a soft device but convex-concave in a hard one, so macroscopic stiffness can be negative only in the hard device; a series spring puts a double-well "snap-spring" in a **"mixed device"** that permits multivalued load-elongation even under isometric loading. [Caruel, Allain, Truskinovsky, arXiv:1501.01459](https://arxiv.org/pdf/1501.01459) [snip]
- Sun, An, Wang, Li, Zhou, "Snap-back induced hysteresis in an elastic mechanical metamaterial under tension", *Appl. Phys. Lett.* (2019), PR, [doi:10.1063/1.5119275](https://doi.org/10.1063/1.5119275). A nonlinear element in series with a spring: snap-through under load control, snap-back under displacement control, the series spring producing the hysteresis. [abs] + [summary](https://www.imechanica.org/node/23543) [snip]
- Experimental path-following beyond folds (stabilising unstable branches): Neville, Groh, Pirrera, Schenk, "Beyond the fold...", *Proc. R. Soc. A* 476:20190576, PR, [link](https://royalsocietypublishing.org/rspa/article/476/2233/20190576/80672/Beyond-the-fold-experimentally-traversing-limit); and [arXiv:1807.02026](https://arxiv.org/pdf/1807.02026). [snip]

### Inferences
- Names to use: "monostable in a hard device / under displacement control"; "negative-stiffness element stabilised by a stiff series (drive) spring"; loss of single-valuedness as drive softens = "snap-back" / a pair of fold (saddle-node) bifurcations born at a **cusp**.
- Textbook condition (own derivation): with effective drive stiffness k_s and element force F(y), equilibrium F(y) = k_s(u − y) is unique for every u iff k_s > max(−dF/dy). This is the stiffness-ratio route between the two regimes. It is elementary and must not be claimed as new.
- In the project device k_s is **not** just the driver spring: it is the compliance seen by the truss, including the summed node's long springs, the driver spring and the anchor ground springs (series/parallel combination). State the criterion in terms of the effective tangent stiffness (equivalently, smallest eigenvalue of the full tangent stiffness > 0 for all inputs).
- "Bistable with soft driver but still correct if the hysteresis band falls between input levels" is ordinary Schmitt-trigger-style hysteresis placement; no mechanical-logic source for that framing was found.

### Gaps
- No paper found that analyses moving a **logic** device between regimes by series stiffness. Searches: "displacement control versus force control snap-through series spring stiffness von Mises truss monostable hysteresis"; "displacement-controlled force-controlled snap-back series spring critical stiffness hysteresis disappears"; "Puglisi Truskinovsky soft device hard device...". A search summary claimed a bioinspired snap-through metastructure maps low/intermediate/high spring stiffness to different snap regimes ([PMC9674295](https://pmc.ncbi.nlm.nih.gov/articles/PMC9674295/)), unverified.

## 3. Expressivity: what linear mechanical networks cannot compute; sources of nonlinearity

### Takeaway
It is standard that linear networks cannot do XOR; nonlinearity must come from constitutive law, geometry (buckling/snap-through), contact or pre-stress. No mechanics-specific theorem on parity or separability was found.

### Cited Findings
- Dillavou, Beyer, Stern, Liu, Miskin, Durian, "Machine learning without a processor: emergent learning in a nonlinear analog network", *PNAS* 121:e2319718121 (2024), PR, [doi:10.1073/pnas.2319718121](https://doi.org/10.1073/pnas.2319718121), [arXiv:2311.00537](https://arxiv.org/abs/2311.00537). Electronic, trained: existing learning metamaterials were linear; the nonlinear transistor network learns "tasks unachievable in linear systems, including XOR and nonlinear regression". [abs]
- Fischer et al., "Beyond Silicon: materials, mechanisms, and methods for physical neural computing", [arXiv:2604.09833](https://arxiv.org/html/2604.09833v2) (2026, preprint review): a search summary reports it states a linear network reduces to one matrix multiplication and cannot represent XOR, with snap-through/buckling as mechanical nonlinearity. A second search could not confirm the wording; read before quoting. [snip]
- Nonlinear fibre network: rectification appears only when buckling modes exist, [arXiv:2511.20754](https://arxiv.org/html/2511.20754) (preprint, 2025). [snip]
- Metamaterial reservoir computing: nonlinearity (contact, leaky-ReLU-like) essential versus a linear control, [arXiv:2605.19098](https://arxiv.org/html/2605.19098) (preprint, 2026). [snip]
- Stern, Pinson, Murugan, "Continual learning of multiple memories in mechanical networks", *Phys. Rev. X* 10:031044 (2020), PR, [doi:10.1103/PhysRevX.10.031044](https://doi.org/10.1103/physrevx.10.031044): continual learning without forgetting requires nonlinear springs (trained networks; author names from background knowledge). [snip]
- Yasuda et al. 2021 (below) frame geometric nonlinearity as what gives mechanical systems switchable discrete states. [full]

### Inferences
- Precise wording for the project: "linear springs" are linear in bond extension, but the network energy is **geometrically nonlinear** in node positions. The device's nonlinearity is geometric (large rotation of the truss bars plus pre-compression). Do not write "linear spring network computes parity" without this qualifier. A small-displacement (linearised) network obeys superposition and cannot give parity.

### Gaps
- No paper found stating an XOR/parity impossibility or capacity result specifically for elastic networks or metamaterials. Searches: "linear elastic network cannot compute XOR nonlinearity mechanical neural network..."; "mechanical neural network nonlinear XOR springs 2025 2026...". Learned mechanical networks are another researcher's scope.

## 4. Open problems listed by reviews

### Takeaway
The 2021 Nature Perspective names compilers/design tools, metrics, bit abstraction (beyond binary), reconfiguration/reset energy, gate kinematic compatibility, fan-out, damping-limited propagation, and integrating volatile with non-volatile elements.

### Cited Findings
Yasuda, Buskohl, Gillman, Murphey, Stepney, Vaia, Raney, "Mechanical computing", *Nature* 598:39 (2021), PR Perspective, [doi:10.1038/s41586-021-03623-y](https://doi.org/10.1038/s41586-021-03623-y); text from the [author-hosted PDF](https://raney.engineering.upenn.edu/wp-content/uploads/2022/01/Yasuda-2021-Mechanical-computing.pdf) [full]:
- Fan-out: networks are "constrained by the number of accessible interactions between gates, limiting the number of inputs that an output signal can drive".
- "Damping and other losses may further limit the distance of force propagation, which could constrain the overall size of the mechanical computing network."
- Composition: inputs and outputs "may be mechanically incompatible for certain gate combinations"; suggests designing higher-level functions (e.g. half/full adder) **directly** instead of assembling gates, to cut interconnections and energy.
- Speed/density: "Conventional metrics focus largely on processing speed, bit density... Mechanical computing performs poorly against these benchmarks." New metrics are needed.
- Reset/energy: non-volatile systems keep bits without energy "but require additional mechanisms to reconfigure the system"; hybrid volatile/non-volatile architectures are an open challenge.
- Other listed directions: beyond-binary abstraction; mechanical-logic compilers.
- 1-D chains: series units give AND, parallel give OR; XOR etc. need multiple units.

Other reviews (identified, not read):
- He, Ferracin, Raney, "Programmable responsive metamaterials for mechanical computing and robotics", *Nat. Comput. Sci.* 4:567 (2024), [doi:10.1038/s43588-024-00673-w](https://doi.org/10.1038/s43588-024-00673-w). A search summary mentions the lack of comprehensive computational tools. [snip]
- Chen, Nam, Kim, "Advances in metamaterials for mechanical computing", *APL Electronic Devices* (2025), [doi:10.1063/5.0259865](https://doi.org/10.1063/5.0259865).
- Wang et al., "On-chip mechanical computing: status, challenges, and opportunities", *Chip* (2023), [doi:10.1016/j.chip.2023.100038](https://doi.org/10.1016/j.chip.2023.100038).
- Xu et al., "...multistable mechanical metamaterials: a state-of-the-art review", *Int. J. Extreme Manuf.* (2023), [doi:10.1088/2631-7990/acf96a](https://doi.org/10.1088/2631-7990/acf96a).
- Signal propagation using stored elastic energy to beat dissipation: Raney et al., *PNAS* 113:9722 (2016), [doi:10.1073/pnas.1604838113](https://doi.org/10.1073/pnas.1604838113).

### Inferences
- The device sidesteps reset (monostable) but has the worst case of attenuation and no fan-out. It is a single "compiled" function of the kind Yasuda et al. suggest designing directly.

### Gaps
- 2023–2026 reviews' open-problem lists were not read.

## 5. Bench-scale fabrication: tolerance, sensitivity, fatigue, creep, materials

### Takeaway
Printed bistable elements are practical, but creep/stress relaxation (especially PLA) and print variability matter. No quantitative sensitivity curve of snap-through versus length or pre-compression error was found.

### Cited Findings
- Canonical design reference: Qiu, Lang, Slocum, "A curved-beam bistable mechanism", *J. Microelectromech. Syst.* (2004), PR, [doi:10.1109/jmems.2004.825308](https://doi.org/10.1109/jmems.2004.825308). [record; content not read]
- Printed bistable beams: coefficient of variation of critical force about 4.17% in one study. [eprints.gla.ac.uk/367746](https://eprints.gla.ac.uk/367746/1/367746.pdf) [snip; authors/venue details unverified]
- Pre-compressed pinned-pinned printed beams studied experimentally and numerically: [TU Delft repository paper](https://pure.tudelft.nl/ws/portalfiles/portal/83557023/1_s2.0_S026412752030616X_main.pdf) (Materials & Design, 2020). [snip]
- Imperfections control snap-through timing of arches: [arXiv:2508.10802](https://arxiv.org/pdf/2508.10802) (preprint, 2025). [snip]
- Blog rule of thumb (NOT peer-reviewed, unverified): end-to-end spacing tolerance within ±2% of free length; 1 mm on a 50 mm beam shifts snap force 15–20%. [Firgelli](https://www.firgelliauto.com/en-nz/blogs/mechanisms/bistable-buckled-beam-mechanism)
- A printed bistable-cell design broke at the bottom beam after several tests: [Adv. Eng. Mater., doi:10.1002/adem.202402233](https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/adem.202402233) (2026). [snip]
- PLA stress relaxation: [PMC9147248](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9147248/) [title only]; PLA/PETG creep in accelerated ageing [PMC8659210](https://pmc.ncbi.nlm.nih.gov/articles/PMC8659210/) [snip].
- Viscoelastic metamaterials show rate-dependent and delayed snap-through: Liu, Deng, Jin, Cai, *Int. J. Mech. Sci.* (2024), [doi:10.1016/j.ijmecsci.2024.109664](https://doi.org/10.1016/j.ijmecsci.2024.109664). [record]
- Negative-stiffness mechanisms generally struggle to combine large strain, force density and fatigue life because plastic strain accumulates: Naghavi Zadeh, Scarpa, Rossiter, *Mater. Horiz.* (2026), [doi:10.1039/d6mh00042h](https://doi.org/10.1039/d6mh00042h). [abs]

### Inferences
- The device reads a small difference (reaction near zero crossings) and pre-compression is a small strain, so creep relaxing the pre-compression is the main risk: it shrinks the negative slope and moves the outer zeros. Prefer metal (spring-steel flexures or coil springs, adjustable pre-compression screw) over printed PLA for the truss; this is engineering judgement, not a sourced recommendation.
- A tolerance Monte Carlo in the project's own simulator (lengths, stiffnesses, pre-compression) would be more informative than the literature found.

### Gaps
- No peer-reviewed data found on tolerance-to-snap-force sensitivity, cycle life of printed PLA/PETG/nylon curved beams, or a material recommendation specific to mechanical logic. Searches: "bistable 3D printed pre-compressed beam manufacturing tolerance sensitivity... creep fatigue"; "imperfection sensitivity bistable buckled beam snap-through precompression tolerance"; "Qiu Lang Slocum ... fabrication tolerance; 3D printed bistable creep fatigue"; OpenAlex boolean query (bistable|snap-through × creep|fatigue|tolerance|imperfection × printed|compliant|beam|metamaterial, 2015+, 18 hits).
