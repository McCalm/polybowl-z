# PolyBowl-Z
##### Integer Tetrahedron Ensemble with Asymmetric Shift-Resonance (`v1.0.0-spec`)

**Quick Links:** [📐 Architecture Specification (EN)](POLYBOWL_Z_SPECIFICATION_EN.md) · [📐 Architektur-Spezifikation (DE)](POLYBOWL_Z_SPEZIFIKATION_DE.md) · [📄 Citation Metadata (`CITATION.cff`)](CITATION.cff)

---

## Abstract & Core Idea

Modern neural architectures rely almost universally on 32-bit or 16-bit floating-point arithmetic (`IEEE 754`), GPU VRAM buffers, and non-associative parallel reductions—making bit-exact reproducibility across heterogeneous processor families (`x86-64`, `ARM64`, `RISC-V`, embedded microcontrollers) nearly impossible.

**PolyBowl-Z (*Integer Tetrahedron Ensemble with Asymmetric Shift-Resonance*)** defines a self-contained, **pure-integer neural architecture (`Z`, `0 Float`, `0 VRAM`)** designed for deterministic real-time classification, anomaly detection, control routing, and sequential stream adaptation inside CPU L1/L2 caches:

1. **4-Vertex Tetrahedron Polytope Consensus (`3-Simplex`: `NEG — NEU — POS -> APEX`):**
   Three specialized integer experts span a 2-simplex base plane—**`NODE_NEG`** (smooth waves, continuous gradients & conservative risk brake), **`NODE_NEU`** (hybrid transitions & boundary equilibrium), and **`NODE_POS`** (discrete symbols, sharp patterns & structural opportunities)—while a fourth apex vertex (**`NODE_APEX`**) lifts their outputs into a 3-simplex consensus via `Q10` integer meta-weights and a non-linear asymmetric risk-coupling penalty (`max(0, y_hat^(NEU) - y_hat^(NEG))`).
2. **Asymmetric Piecewise-Linear Shift-Resonance (`phi_Bowl(x)` via `>> 4`):**
   To prevent dying neurons without floating-point division or exponentials, hidden units implement an asymmetric piecewise-linear integer activation (physically analogous to damped acoustic bowl resonance): positive impulses pass at unity gain (`x`), while negative impulses follow `phi_Bowl(x) = -((-x) >> 4) = -floor((-x)/16)`. This creates an intentional zero-point noise-suppression dead zone on `[-15, 0]` while guaranteeing a multiplication-free `2^-4 = 1/16` residual slope for all `x <= -16`.
3. **Strict Hardware-Invariance Conditions (`x86-64` = `ARM64` = `RISC-V`):**
   Bit-exact register determinism across all target ISAs is formally guaranteed by three constraints: (i) fixed-width `<stdint.h>` types (`int16_t` / `int32_t` weights, `int64_t` accumulators), (ii) provable overflow-free bounds across all hidden and output sums, and (iii) positive-magnitude right-shifts (`-((-x) >> 4)`) eliminating implementation-defined signed shift behavior.
4. **Domain-Agnostic Physical Perception (`S_0 .. S_{D-1}`), Causal `Z^4` Baton & Monotone Gain-Bounded Termination:**
   The network evaluates quantized integer signal-physics descriptors (entropy gradients, multi-order discrete curvature, periodicity/stride, and stationarity) without inspecting external metadata or file extensions. Across consecutive time windows, a dissipative 4-dimensional integer state vector (`Baton_t in Z^4`) carries impulse energy forward while multi-step rollout depth is governed by **monotone gain-bounded termination** (`G_{t+1} - G_t >= tau_min` within a finite budget `D <= D_max`).
5. **Intrinsic Explainability & Recursive Tetrahedron Cascading:**
   Every decision exposes the individual votes of all three base experts alongside the risk-coupling brake ("white-box consensus"), while identical `Z^K` input/output domains allow multiple **PolyBowl-Z** tetrahedra to be cascaded hierarchically into self-similar multi-scale ensembles.

---

## Architectural Comparison

| Property | Conventional Floating-Point MLP | Standard Quantized (`INT8`) Network | **PolyBowl-Z** |
| :--- | :--- | :--- | :--- |
| **Arithmetic Domain** | `IEEE 754` (`FP32` / `FP16`) | Mixed `INT8` + `FP32` dequantization | **100% Pure Integer (`Z` / `Q16` / `Q10`)** |
| **Cross-CPU Bit-Exactness** | No (rounding & FMA drift) | Partial (accumulator variance) | **Guaranteed Bit-Identical (`x86` = `ARM` = `RISC-V`)** |
| **Activation Function** | `ReLU` / `GELU` / `SiLU` | Clipped `ReLU` (dead neurons) | **Asymmetric Piecewise-Linear Shift (`x >> 4`)** |
| **Decision Topology** | Single monolithic head | Single monolithic head | **3-Simplex Tetrahedron Consensus + Risk Coupling** |
| **Sequential Memory** | External RNN / Attention KV-cache | Stateless per frame | **Dissipative `Z^4` Causal Stream Baton** |
| **Termination Guarantee** | Fixed single pass | Fixed single pass | **Monotone Gain-Bounded Termination (`D <= D_max`)** |
| **Scalability & Auditability** | Black-box floating-point stack | Black-box quantized graph | **White-Box Consensus, `SHA-512` Seal & Recursive Cascading** |
| **Hardware Requirement** | GPU / NPU / Vector FPU | SIMD / NPU | **Any Integer ALU (`0 Float`, `0 VRAM`, L2-resident)** |

---

## Origin, Chronology & Reference Proof of Concept

* **Research Origin (November 22, 2026):** The core geometric concept of the 4-vertex tetrahedron consensus pyramid and pure-integer decision routing originated as an integral part of the author's initial research log and working notes titled *"Brainstorming, Forschungsarbeit und Projekt ‚mathematische Kompression‘"* (*Brainstorming, Research Work, and Project "Mathematical Compression"*), initiated on **November 22, 2026**.
* **Production Validation (`enshark v2.1.0-beta`):** Prior to this standalone formal specification, the **PolyBowl-Z** architecture was deployed and validated in production inside the **[enshark](https://github.com)** lossless compression engine (`v2.1.0-beta`), where a `36 -> 64 -> 162` (`~407 KB` L2-cache resident) instance autonomously perceives raw byte-stream physics across 36 integer sensors and composes multi-step bijective transformation pipelines in real time with zero floating-point operations and zero GPU memory.

---

## Repository Contents (Pure Specification & Mathematical Prior Art)

This repository deliberately contains **only the formal mathematical specification, architectural documentation, and visual diagrams** (zero executable binaries or proprietary source code) to establish an open, citable scientific reference:

* `POLYBOWL_Z_SPECIFICATION_EN.md` — Complete English architectural and mathematical specification.
* `POLYBOWL_Z_SPEZIFIKATION_DE.md` — Complete German architectural and mathematical specification.
* `CITATION.cff` — Standard machine-readable citation metadata.
* `images/` — Architectural diagrams illustrating the asymmetric shift activation (`phi_Bowl`), the 3-Simplex Tetrahedron Polytope, and the dissipative `Z^4` Causal Stream Baton.

---

## Note on Documentation & Quality Assurance

This specification and all included diagrams have been compiled and reviewed with great care to present the mathematical foundations of **PolyBowl-Z** as clearly and accurately as possible. Because theoretical documentation evolves continuously, occasional typos or minor visual discrepancies cannot be completely ruled out despite thorough review.

---

### Licensing & Authorship

* **Author:** Robin Heilos (`McCalm`)
* **Specification License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**) — Free for academic research, educational use, and non-commercial community projects with attribution to the author and under identical share-alike terms.
* **Commercial Licensing:** Any commercial, proprietary, or revenue-generating use requires a separate written commercial license from the author (`Robin Heilos`).
