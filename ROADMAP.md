# wedderburn-gemm — Research & Engineering Roadmap

> **Discipline:** Every phase has concrete falsification gates per [AGENTS.md](./AGENTS.md). No phase is promoted until its verification gates pass with full Hostile Review.

---

## Phase 0 — Algebraic IR, Exact FP64 Oracle & Empirical Roofline (`[HYPOTHESIS]`)
- **Goal:** Establish rock-solid mathematical ground truth and hardware measurement infrastructure in pure zero-dependency C++20.
- **Deliverables:**
  1. Structure-constant IR `AlgebraSpec` (`T[d][d][d]`) with built-in definitions for **$\mathbb{C}$ ($d=2$)**, **$\mathbb{H}$ ($d=4$)**, **$\mathbb{R}[D_4]$ ($d=8$)**, and **$\mathrm{Cl}(3,0)$ ($d=8$)** (plus arbitrary custom tables).
  2. Automated FP64 associativity, $*$-involution closure, and naive $O(d^2)$ reference GEMM + exact analytical adjoint oracle.
  3. Empirical Apple Silicon Metal roofline probe (peak DRAM GB/s, peak FP32 FMA GFLOP/s, peak `simdgroup_matrix` / Metal 4 `mpp::tensor_ops` TFLOP/s, ridge point `FLOP/B`).
- **Falsification Gate:** All 4 algebras pass associativity & $*$-closure to `< 1e-14`; FP64 adjoint matches centered finite differences to `< 1e-10`.

---

## Phase 1 — Orthogonal Wedderburn–Artin Compiler (`Maehara & Murota 2010/2011`) (`[HYPOTHESIS]`)
- **Goal:** Automatically factor any real matrix $*$-algebra into $\bigoplus_\lambda M_{n_\lambda}(\mathbb{D}_\lambda)$ via an orthogonal transform $Q \in O(d)$ ($\kappa_2 = 1$) in zero-dependency compile-time FP64 C++20.
- **Deliverables:**
  1. Pure C++20 FP64 symmetric Jacobi eigensolver + QR/SVD commutant nullspace solver (zero LAPACK dependency in the compiler core).
  2. Automatic discovery of $\mathbb{R}[D_4] \cong \mathbb{R}^4 \oplus M_2(\mathbb{R})$ (`64 → 12` real GEMMs) and $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$ (`64 → 32` real GEMMs) directly from raw structure constants — with zero hand-coded algebra cases!
  3. Butterfly canonicalizer snapping orthogonal $Q$ to sparse $\{0, \pm 1\}$ fast transforms when exact sparsity exists.
  4. Automatic bilinear $(U, V, W)$ cyclic-duality backward pass generator (**Bürgisser–Clausen–Shokrollahi 1997**).
- **Falsification Gate:** Auto-discovered decompositions match the FP64 naive oracle on `10,000` random products and unaligned `(103×19×99)` forward + backward GEMMs to `< 1e-12` (FP64) with $\|Q^\top Q - I\|_F < 10^{-12}$.

---

## Phase 2 — Multi-Backend Codegen (ARM64 NEON + Apple Metal `FP32` / `simdgroup_matrix` / Metal 4) (`[HYPOTHESIS]`)
- **Goal:** Emit verified, fused high-throughput kernels across CPU and Apple Silicon GPU (M5 Pro).
- **Deliverables:**
  1. **Division-algebra leaf lowering:** Precision-gated **4M/1M ($\mathbb{C}$) & 16M ($\mathbb{H}$)** for `FP16 → FP32` (`Higham 1992` stability) vs. **`min_mul` 3M ($\mathbb{C}$) & Howell–Lafon 8M ($\mathbb{H}$)** for `FP32 FMA` / `ARM NEON` / `FP64`.
  2. **ARM64 NEON multi-core backend** (`fma` + `min_mul`).
  3. **Apple Metal backend (`generated/wedderburn_gemm.metal`)** emitting IEEE-754 strict `fma`, `min_mul`, `simdgroup_matrix FP16→FP32`, and **Metal 4 `mpp::tensor_ops`** fused forward + automatic backward kernels.
- **Falsification Gate:** All 4 algebras (`C`, `H`, `R[D4]`, `Cl(3,0)`) pass `10,000` random products (`< 1e-6` FP32, `< 2e-3` FP16), unaligned `(103×19×99)` GEMMs, centered FD backward parity, and achieve compute-bound regime (`< 5%` DRAM BW, `> 75%` ALU on M5 Pro) beating dense real GEMMs of matched output width on bytes moved and effective TFLOP/s.

---

## Phase 3 — `CirnoMars` Integration (`Exp 020`: Algebraic Spinor Projections) (`[HYPOTHESIS]`)
- **Goal:** Export clean standalone `generated/` headers & `.metal` shaders into `CirnoMars` and run controlled ablations replacing dense real projections (`W_q, W_k, W_v, W_gl_out, P_mid, W_up, W_dn, Q_out`) with **Quaternion $\mathbb{H}$ (`4×` smaller)** and **Clifford $\mathrm{Cl}(3,0)$ (`8×` smaller)** projections (including $\mathrm{Cl}(3,0)$ acting on minimal left spinor ideals $\mathbb{C}^2$).
- **Falsification Gate:** At matched `16.40 MiB` INT8 L2/SLC & ANE SRAM footprint (or matched effective width `D`), algebraic projections strictly improve BPC-per-byte and/or step throughput on `V3_spinD1_haar` without breaking `Lyap_L < 0`, $S^{11}$ unitarity, or `INT8` quantization stability.

---

## Phase 4 — Extensions (Deferred Until Phases 0–3 Are Proven) (`[SPECULATIVE]`)
- Non-semisimple / nilpotent algebras with $\mathrm{Rad}(\mathcal{A}) \neq 0$ (e.g., Projective Geometric Algebra $\mathrm{Cl}(3,0,1)$ via **Bremner `arXiv:1008.2006`** radical quotient).
- Optional **CUDA / PTX (`sm_89`/`sm_90`/`sm_120`)** backend (pairing with `CirnoMars` cloud GPU scaling and `WissiW/aurel` 3-term Ozaki FP16 Tensor-Core emulation).
- Optional offline greedy neighborhood tile-size benchmarker for new GPU generations.
