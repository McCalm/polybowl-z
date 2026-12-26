# PolyBowl-Z: Integer Tetrahedron Ensemble with Asymmetric Shift-Resonance
## Formal Mathematical & Architectural Specification (`v1.0.0-spec`)

**Author:** Robin Heilos (`McCalm`)  
**Release Date:** December 26, 2026  
**Research Origin:** Initiated November 22, 2026 (*"Brainstorming, Forschungsarbeit und Projekt ‚mathematische Kompression‘"*)  
**License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**) — Commercial use requires prior written permission from the author.

---


## 1. Introduction, Research Origin & Problem Statement

### 1.1 Origin & Chronology
The geometric concept of a 4-vertex tetrahedron decision pyramid operating exclusively in pure integer arithmetic ($\mathbb{Z}$) originated as an integral component of the author's initial research log and working notes titled *"Brainstorming, Forschungsarbeit und Projekt ‚mathematische Kompression‘"* (initiated on **November 22, 2026**). From those foundational notes evolved both a production real-time pipeline controller (validated inside the lossless compression engine **enshark** `v2.1.0-beta`) and this general, domain-agnostic neural architecture specification: **PolyBowl-Z**.

### 1.2 Limitations of Floating-Point & Standard Quantized Neural Networks
Contemporary neural inference engines depend heavily on `IEEE 754` floating-point formats (`FP32`, `FP16`, `BF16`) or hybrid `INT8` schemes that still dequantize intermediate sums into floating-point accumulators. Across heterogeneous processor architectures (`x86-64`, `ARM64`, `RISC-V`, and bare-metal microcontrollers), this introduces three structural drawbacks:
1. **Cross-Architecture Non-Determinism:** Differences in fused multiply-add (`FMA`) rounding, SIMD reduction order, and subnormal handling lead to diverging outputs across hardware platforms.
2. **Dying-Neuron Collapse in Clipped Integer Activations:** Standard integer `ReLU` ($\max(0, x)$) maps all negative activations to zero, permanently silencing neurons exposed to inhibitory or anti-correlated input regimes without floating-point `GELU`/`SiLU` alternatives.
3. **Hardware & Memory Overhead:** Reliance on floating-point units (`FPU`), vector accelerators, or external `VRAM` restricts deployment in deterministic real-time, embedded, and L1/L2-cache-resident control loops.

**PolyBowl-Z** resolves all three limitations by combining a **3-Simplex Tetrahedron Ensemble**, an **asymmetric piecewise-linear shift-resonance activation ($\varphi_{\text{Bowl}}$)**, **strict fixed-width integer hardware-invariance rules**, and a **dissipative $\mathbb{Z}^4$ causal stream baton**.

---


## 2. Formal Hardware-Invariance Conditions (Pure Integer `Z`)

To guarantee **100% bit-identical register execution** across `x86-64`, `ARM64`, `RISC-V`, and any standard 32/64-bit integer `ALU`, every implementation of **PolyBowl-Z** must satisfy three formal constraints:

1. **Fixed-Width Two's-Complement Representation:**
   All parameters, activations, and intermediate accumulators are strictly typed using exact-width `<stdint.h>` integers (`int16_t` / `int32_t` for weights and activations; `int64_t` for dot-product accumulators), eliminating platform-dependent `int` or `long` widths.
2. **Provable Overflow-Free Bounds:**
   Given bounded input features `s_i in [0, S_max]` (typically `S_max = 1000`) and bounded `Q16` fixed-point weights `|W_ji| <= W_max`, every hidden and output accumulator satisfies:

       | sum_{i=0}^{D-1} (W_ji * s_i) + b_j |  <=  D * W_max * S_max + |b_j|  <<  2^63 - 1

   making signed integer overflow mathematically impossible without runtime saturation overhead.
3. **Positive-Magnitude Arithmetic Right-Shifts:**
   Because right-shifting negative signed integers (`x >> k`) is implementation-defined in C/C++, all negative-branch shifts are evaluated strictly on negated positive magnitudes:

       -((-x) >> k)    for x <= 0

   guaranteeing identical floor-magnitude truncation on every target processor.

---


## 3. Asymmetric Piecewise-Linear Shift-Resonance (`phi_Bowl`)

### 3.1 Mathematical Definition
For any pre-activation integer accumulator `x in Z`, the hidden-layer activation function `phi_Bowl : Z -> Z` is defined as:

    phi_Bowl(x) =  x                              if x > 0
    phi_Bowl(x) = -((-x) >> 4) = -floor((-x)/16)  if x <= 0

### 3.2 Analytical Properties
Physically analogous to a damped acoustic resonator struck by an impulse, `phi_Bowl(x)` exhibits three deliberate mathematical properties:
1. **Unity Forward Gain (`x > 0`):** Positive structural matches pass unattenuated with slope `1`.
2. **Zero-Point Noise-Suppression Dead Zone (`x in [-15, 0]`):** Because `floor((-x)/16) = 0` for `0 <= -x <= 15`, weak zero-mean jitter is clamped cleanly to `0`, preventing micro-noise from polluting downstream linear combinations.
3. **Multiplication-Free `2^-4` Harmonic Slope (`x <= -16`):** For all `x <= -16`, the neuron remains active with a guaranteed residual slope of `1/16 = 2^-4`, completely eliminating the "Dying ReLU" failure mode using a single bit-shift instruction.

![Figure 1](images/en_abb_01.png)

*Figure 1: Comparison between standard integer `ReLU` (`max(0, x)`) with a zero-gradient dead zone and the **PolyBowl-Z** asymmetric piecewise-linear shift-resonance activation `phi_Bowl(x)` featuring a `[-15, 0]` zero-point noise filter and a `1/16` (`2^-4`) harmonic slope.*

---


## 4. 3-Simplex Tetrahedron Ensemble Topology (`NEG — NEU — POS -> APEX`)

### 4.1 Domain-Agnostic Physical Sensor Vector (`s in Z^D`)
Instead of inspecting external metadata, file extensions, or container headers, **PolyBowl-Z** ingests a `D`-dimensional vector of quantized integer signal descriptors `s = (s_0, s_1, ..., s_{D-1})^T in Z^D` capturing intrinsic structural physics (such as multi-order entropy gradients, discrete 1st/2nd-order curvature, dominant spatial/temporal stride, bit-plane variance, and cross-window stationarity).

### 4.2 Base Simplex Experts (`2-Simplex` Foundation)
Three independent integer multi-layer perceptrons (`D -> H -> K`, using `Q16` fixed-point weights) form the triangular base of a 3D tetrahedron, each specialized for a distinct structural regime:
* **`NODE_NEG` (Conservative / Continuous-Wave Vertex):** Trained with heightened penalty on false-positive complexity; models smooth waveforms, floating-point mantissa/exponent lanes, and acts as an intrinsic risk brake.
* **`NODE_NEU` (Equilibrium / Hybrid-Transition Vertex):** Models mixed regimes, structural boundary transitions, and moderate-entropy streams.
* **`NODE_POS` (Exploratory / Discrete-Symbol Vertex):** Models high-order symbolic patterns, structured text/code cadences, and discrete structural opportunities.

For each base vertex `v in {NEG, NEU, POS}` and each candidate action `a in {0, ..., K-1}`:

    h^(v)     = phi_Bowl( (W_1^(v) * s + b_1^(v)) >> 16 )   in Z^H
    y_hat^(v) = (W_2^(v) * h^(v) + b_2^(v)) >> 16           in Z^K

### 4.3 Non-Linear Apex Synthesis (`3-Simplex` Lifting via `NODE_APEX`)
Rather than computing a flat linear average on the 2-simplex base plane, the fourth vertex (**`NODE_APEX`**) lifts the decision surface into the third dimension (forming a closed **3-simplex / tetrahedron**) through `Q10` integer meta-weights (`w_neg, w_neu, w_pos, w_pen >= 0`, scaled by `2^10 = 1024`) and a **non-linear asymmetric risk-coupling term**:

    Delta_risk(a) = max(0, y_hat_a^(NEU) - y_hat_a^(NEG))

    y_a^(APEX) = ( w_neg * y_hat_a^(NEG)
                 + w_neu * y_hat_a^(NEU)
                 + w_pos * y_hat_a^(POS)
                 - w_pen * Delta_risk(a) ) >> 10

Whenever the neutral/exploratory branch predicts aggressive gains (`y_hat_a^(NEU) > y_hat_a^(NEG)`) that are not corroborated by the conservative wave/risk expert (`NODE_NEG`), `Delta_risk(a)` becomes strictly positive and dampens `y_a^(APEX)` proportionally, preventing unstable over-commitment on ambiguous inputs.

![Figure 2](images/en_abb_02.png)

*Figure 2: The **PolyBowl-Z** 3-Simplex Tetrahedron Ensemble (`NODE_NEG`, `NODE_NEU`, `NODE_POS` -> `NODE_APEX`), lifting a 2D base of three specialized `Q16` integer experts into a non-linear 3D consensus via `Q10` meta-weights and asymmetric risk coupling.*


---


## 5. Dissipative `Z^4` Causal Stream Baton (`Baton_t`)

### 5.1 Sequential Impulse-Damping Memory
In continuous data streams (such as sensor telemetry, network packet flows, or chunked file streams), evaluating each window in isolation discards valuable regime continuity, whereas maintaining floating-point recurrent hidden states (`RNN` / `LSTM` / `GRU`) reintroduces rounding drift and memory overhead.

**PolyBowl-Z** solves sequential state tracking via a lightweight **4-dimensional causal integer baton** `Baton_t = (E_res, L_last, C_streak, M_stationarity)^T in Z^4` passed strictly forward from window `t - 1` to window `t`:

1. **`E_res` (Dissipative Resonance Energy):** Accumulates structural impulse energy when consecutive windows exhibit coherent structure (`Delta_gain > 0`), and decays dissipatively via integer shift-damping (`E_res <- E_res - (E_res >> 2)`) whenever structural excitation ceases, returning smoothly to `0` on stationary noise.
2. **`L_last` (Last Effective Rollout Depth):** Records the realized multi-step composition depth of window `t - 1`, providing an immediate prior for expected structural depth in window `t`.
3. **`C_streak` (Coherent Regime Streak Counter):** Counts consecutive windows sharing the same dominant structural regime, saturating at a bounded ceiling `C_max` to prevent unbounded state growth.
4. **`M_stationarity` (Cross-Window Stationarity Delta):** Quantifies the bounded integer L1 distance between current and previous physical sensor descriptors (`||s_t - s_{t-1}||_1`), signaling sudden phase transitions or regime breaks.

![Figure 3](images/en_abb_03.png)

*Figure 3: Sequential state tracking via the dissipative `Z^4` causal stream baton (`E_res`, `L_last`, `C_streak`, `M_stat`) across consecutive windows alongside the monotone gain-bounded termination guarantee (`T_steps <= min(D_max, floor(G_max / tau_min))`).*


---


## 6. Monotone Gain-Bounded Termination & Autonomy Budgets

### 6.1 Iterative Multi-Step Pipeline Composition
When **PolyBowl-Z** operates as a sequential decision or transformation controller, it iteratively selects candidate actions `a_1, a_2, ..., a_d` up to a configurable **autonomy depth budget** `D_max` (for example `D_max in {4, 8, 16}` depending on latency vs. thoroughness constraints).

### 6.2 Formal Stopping Guarantee (Monotone Gain-Bounded Termination)
To guarantee deterministic finite execution time and prevent unproductive oscillation, multi-step expansion is governed by **Monotone Gain-Bounded Termination** (*Diminishing-Returns Stopping Criterion*):

1. **Strict Minimum Gain Threshold (`tau_min > 0`):** A candidate step `t + 1` is accepted if and only if its net objective gain `G_{t+1}` exceeds the previous state `G_t` by at least `tau_min` (e.g., `tau_min = 2` units):

       G_{t+1} - G_t >= tau_min > 0

2. **Hard Horizon Ceiling (`D_max`):** Iteration terminates unconditionally once `t = D_max`.
3. **Finite-Step Proof:** Because the objective gain `G_t` is bounded above by the finite information content `G_max` of the input window and must increase by at least `tau_min >= 1` at every accepted step, termination is mathematically guaranteed in at most:

       T_steps <= min( D_max, floor(G_max / tau_min) )

   eliminating infinite loops or non-convergent search trajectories by construction.

---


## 7. Cryptographic Determinism & Weight-Matrix Authentication

Because every inference pass of **PolyBowl-Z** executes purely over fixed-width integers (`int16_t` / `int32_t` / `int64_t`), a trained parameter tensor `Theta` maps deterministically to a unique cryptographic digest:

    Digest(Theta) = SHA-512( Header || W_1^(NEG) || b_1^(NEG) || ... || W_meta^(APEX) )

This yields two formal verification properties unavailable in floating-point inference systems:
1. **Tamper-Evident Parameter Sealing:** Any single-bit alteration in any expert weight or meta-coupling coefficient invalidates the `SHA-512` certificate prior to execution.
2. **Reproducible Cross-Platform Certification:** Given identical input descriptors `s in Z^D` and identical certified weights `Digest(Theta)`, any compliant integer implementation on `x86-64`, `ARM64`, or `RISC-V` is guaranteed to produce bit-identical output rankings `y^(APEX) in Z^K`.

---


## 8. Reference Validation, Applications & Citation

### 8.1 Reference Proof of Concept (`enshark v2.1.0-beta`)
The **PolyBowl-Z** architecture was validated in production as the autonomous pipeline controller inside the **[enshark](https://github.com)** lossless compression engine (`v2.1.0-beta`), instantiated with `D = 36` physical sensors, `H = 64` hidden shift-resonance units per expert, and `K = 162` canonical transformation actions (`~407 KB` total parameter footprint, L2-cache resident). In this deployment, **PolyBowl-Z** classifies raw byte-stream physics across heterogeneous domains (multilingual text, source code, executable binaries, tabular telemetry, 3D meshes, and floating-point weight tensors) and composes multi-step bijective pipelines in real time with `0` floating-point instructions and `0` GPU memory.

### 8.2 Broader Application Domains & Architectural Capabilities
Beyond adaptive data compression, the domain-agnostic **PolyBowl-Z** architecture applies directly to:
* **Industrial & Embedded Real-Time Control (PLC / Edge Microcontrollers):** Deterministic sensor fusion and anomaly routing on integer-only processors without an `FPU`.
* **High-Throughput Network & Telemetry Inspection:** Line-rate packet and flow classification inside CPU L1/L2 caches with bounded worst-case latency.
* **Safety-Critical & Auditable Decision Systems (`SHA-512` + Intrinsic Explainability):** Because the individual votes of all three base experts (`y^(NEG)`, `y^(NEU)`, `y^(POS)`) and the exact risk-damping term (`Delta_risk`) are directly observable at every step, **PolyBowl-Z** provides built-in decision transparency ("white-box consensus") alongside `SHA-512` model certification.
* **Lightweight On-Device Adaptation (`Q10` / `Q16` Integer Margin Tuning):** Without requiring floating-point backpropagation engines on edge hardware, deployed instances can be rapidly calibrated to local operating regimes by adjusting only the four `Q10` apex meta-weights (`w_neg, w_neu, w_pos, w_pen`) or applying bounded integer margin updates.
* **Hierarchical & Recursive Tetrahedron Cascading (Self-Similar Scaling):** Because every apex output `y^(APEX) in Z^K` resides in the exact same bounded fixed-point integer domain as the base inputs, multiple **PolyBowl-Z** tetrahedra can be cascaded hierarchically—feeding the `NODE_APEX` outputs of three specialized sub-pyramids (e.g., micro-, meso-, and macro-scale analyzers) directly into the base vertices (`NODE_NEG`, `NODE_NEU`, `NODE_POS`) of a higher-order meta-tetrahedron while preserving bit-exact hardware invariance across all levels.

### 8.3 Note on Documentation & Quality Assurance
This specification and all accompanying diagrams have been compiled and reviewed with great care to present the mathematical foundations of **PolyBowl-Z** as clearly and accurately as possible. Because theoretical documentation evolves continuously, occasional typos or minor visual discrepancies cannot be completely ruled out despite thorough review.

### 8.4 How to Cite This Specification
> Heilos, R. (`McCalm`). (2026). *PolyBowl-Z: Integer Tetrahedron Ensemble with Asymmetric Shift-Resonance — Formal Mathematical & Architectural Specification (`v1.0.0-spec`)*. Initiated November 22, 2026 (*"Brainstorming, Forschungsarbeit und Projekt ‚mathematische Kompression‘"*). Licensed under CC BY 4.0. `https://github.com`

---


## 9. Glossary of Mathematical & Architectural Terms

| Term / Symbol | Domain | Formal Meaning in PolyBowl-Z |
| :--- | :--- | :--- |
| **`Z` (Pure Integers)** | Number Theory | The set of all whole numbers `{..., -2, -1, 0, 1, 2, ...}` operated on exclusively without `IEEE-754` floating-point representations. |
| **`Q16` / `Q10` Fixed-Point** | Computer Arithmetic | Integer scaling formats representing fractional weights as whole integers multiplied by `2^16 = 65,536` (`Q16`) or `2^10 = 1,024` (`Q10`), resolved via exact bit-shifts (`>> 16`, `>> 10`). |
| **`phi_Bowl(x)`** | Activation Function | Asymmetric piecewise-linear shift-resonance activation: passes positive values (`x > 0`) at unity gain (`x`) and maps non-positive values (`x <= 0`) via `-((-x) >> 4) = -floor((-x)/16)`. |
| **Zero-Point Dead Zone (`[-15, 0]`)** | Signal Filtering | The 16-step interval `x in [-15, 0]` where `floor((-x)/16) = 0`, suppressing low-amplitude zero-point jitter without silencing strong negative impulses (`x <= -16`). |
| **`2-Simplex` Base** | Polytope Geometry | The triangular 2D foundation spanned by the three specialized base experts (`NODE_NEG`, `NODE_NEU`, `NODE_POS`). |
| **`3-Simplex` (Tetrahedron)** | Polytope Geometry | The closed 3D polytope (4 vertices, 6 edges) formed when `NODE_APEX` lifts the `2-Simplex` base into the third dimension via non-linear risk coupling (`Delta_risk`). |
| **`Delta_risk(a)`** | Risk Coupling | Non-linear asymmetric penalty `max(0, y_hat^(NEU) - y_hat^(NEG))` that dampens aggressive action scores whenever the conservative risk expert (`NODE_NEG`) does not corroborate them. |
| **`Baton_t in Z^4`** | Dynamical Systems | Four-dimensional causal integer state vector `(E_res, L_last, C_streak, M_stat)^T` carrying dissipative impulse energy and regime continuity from window `t - 1` to window `t`. |
| **Monotone Gain-Bounded Termination** | Algorithm Theory | Finite stopping guarantee requiring every accepted rollout step to improve net objective gain by at least `tau_min > 0` within a fixed depth ceiling `D_max`, bounding total steps by `T_steps <= min(D_max, floor(G_max / tau_min))`. |
| **Hardware Invariance** | Computer Architecture | Guarantee that fixed-width integer types (`int16_t`/`int32_t`/`int64_t`), overflow-free bounds, and positive-magnitude bit-shifts yield bit-identical outputs across `x86-64`, `ARM64`, and `RISC-V`. |

