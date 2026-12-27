# Experiment 001 — Phase 0 / Stage 0–3 Zero-Dependency C++20 Maehara–Murota Orthogonal Wedderburn–Artin Decomposer, FP64 Verifiers & `C4-POLAR` Proof

- **Date:** 2026-12-27
- **Status:** **`[PROVEN]`** (`PASS` on all FP64 `C1`–`C5` & `C4-POLAR` gates; ARM64 NEON / Apple Metal backends & hardware roofline remain `[HYPOTHESIS]` for Phase 2)
- **Origin:** `[OUR IDEA: wedderburn-gemm]` + `[THIRD-PARTY → ADAPTED: wedderburn-gemm]` (Maehara & Murota 2010/2011; Howell & Lafon 1975 / de Groote 1975; Higham 1992; Bürgisser–Clausen–Shokrollahi 1997)
- **Code:**
  - `src/linalg_fp64.hpp` — zero-dependency cyclic Jacobi eigensolver, thin Householder QR, one-sided Jacobi SVD, orthonormal nullspace
  - `src/algebra_spec.hpp` — Stage 0 structure-constant IR $T_{ijk}$, built-in $\mathbb{C}, \mathbb{H}, \mathrm{Cl}(3,0), \mathbb{R}[D_4]$, axiom & $*$-involution verifier, $O(d)$ basis scrambler
  - `src/maehara_murota.hpp` — Stage 1 zero-handcoding orthogonal Wedderburn–Artin decomposer ($Q \in O(d)$, $F \in O(d)$, $\kappa_2 = 1$)
  - `src/bilinear_plan.hpp` — Stage 2 & 3 `STABLE` (`4M`/`16M`) & `MIN_MUL` (`3M`/`8M`) bilinear $(U, V, W)$ compiler, SoA-component (`C3`) FP64 GEMM, and automatic cyclic-transpose adjoints
  - `src/polar_ns5.hpp` — `C4-POLAR` exact orthogonal `PolarNS5` block-diagonalization, in-algebra SoA `PolarNS5`, and algebraic closure verifier
  - `tests/test_phase0_wedderburn.cpp`, `Makefile`
- **Reproduce Command:** `make test-phase0` (`clang++ -std=c++20 -O3 -Wall -Wextra -Werror -pedantic`)
- **Hardware:** Apple M5 Pro (macOS, zero external libraries)

---

## 1. Hypothesis & Falsification Criteria

- **Hypothesis:**
  1. A pure zero-dependency C++20 implementation of **Maehara & Murota (2010/2011)** taking *only* raw structure constants $T_{ijk}$ (zero algebra-specific branches) automatically discovers exact orthogonal Wedderburn–Artin splittings ($Q \in O(d)$, $F \in O(d)$, $\kappa_2(F) = 1$) for $\mathbb{C}$, $\mathbb{H}$, $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$, and $\mathbb{R}[D_4] \cong \mathbb{R}^4 \oplus M_2(\mathbb{R})$ — even when the input basis is scrambled by a random dense $R \in O(d)$.
  2. Composing $F \in O(d)$ with precision-gated division-algebra leaves (`STABLE`: 4M/16M vs. `MIN_MUL`: 3M / Howell–Lafon 8M) and **Bürgisser–Clausen–Shokrollahi** cyclic transpose duality yields exact FP64 forward + automatic backward GEMMs (`beta = 0` & `beta = 1`) in `CirnoMars` SoA-component layout (`C3`).
  3. **Contract `C4-POLAR` Theorem:** Because $Q \in O(d)$ is orthogonal and $L(B^\dagger) = L(B)^\top$, `CirnoMars`'s 5-step quintic `PolarNS5` (`a=3.4445, b=-4.7750, c=2.0315`) commutes identically with orthogonal Wedderburn block-diagonalization (and preserves exact membership in $\mathcal{L}(\mathcal{A}^{K_a \times N_a})$ for square, tall, and wide matrices), delivering exact cubic FLOP cuts (`2×–42.67×`) without ever materializing dense $\mathcal{L}(B)$.
- **Pass Criteria:**
  - Stage 0 axioms & $*$-closure `< 1e-14`; non-associative & radical non-$*$-closed algebras cleanly rejected.
  - $\|Q^\top Q - I\|_F < 10^{-12}$, $\|F^\top F - I\|_F < 10^{-12}$, $|\kappa_2(F) - 1| < 10^{-12}$, off-block leak & homomorphism residual `< 1e-12` on canonical AND $O(d)$-scrambled bases.
  - `10,000` random products & unaligned `(103×99×19)` fwd + `bwd_dA` + `bwd_dB` + `M=1` GEMV + `beta=1` accumulation `< 1e-12` vs. naive FP64 structure-constant oracle.
  - Adjoint dot-product identity `< 1e-12`; centered FP64 finite-difference check `< 1e-10` (bilinear) & `< 1e-9` (nonlinear `tanh` w/ `beta=1`).
  - `C4-POLAR`: Wedderburn-block `PolarNS5`, pure in-algebra SoA `PolarNS5`, and algebraic closure residual all `< 1e-13` vs. dense `PolarNS5(L(B))` across square `(8×8)`, tall `(11×7)`, and wide `(7×11)` shapes.
- **Fail Criteria:** Any gate exceeding threshold, any hand-coded algebra dispatch inside `maehara_murota.hpp`, or any compiler warning under `-Wall -Wextra -Werror -pedantic`.

---

## 2. Mathematical Formulation & Compiler Pass

1. **Stage 0 (Structure Constants & Trace Isometry):** Each algebra is represented solely by $T_{ijk}$ ($e_i e_j = \sum_k T_{ijk} e_k$), generating left-multiplication matrices $(L_i)_{k,j} = T_{ijk}$. Stage 0 verifies associativity, discovers the unit $1 \in \mathcal{A}$ and exact involution matrix $S_{\mathrm{inv}}$ ($L_i^\top = \sum_p (S_{\mathrm{inv}})_{p,i} L_p$), and checks trace isometry $\mathrm{tr}(L_i^\top L_j) = d\,\delta_{ij}$.
2. **Stage 1 (Maehara–Murota Orthogonal Splitting):**
   - Computes an orthonormal basis of the symmetric commutant $\mathcal{S}' = \{X = X^\top : X L_i = L_i X\}$ via thin Householder QR + one-sided Jacobi SVD (never forming $C^\top C$, preserving full FP64 conditioning).
   - Recursively eigendecomposes generic $S \in \mathcal{S}'$ via cyclic Jacobi until every subspace satisfies $\dim \mathcal{S}_k = 1$ (provably irreducible by Schur's Lemma).
   - Classifies division-algebra type $\mathbb{D}_k \in \{\mathbb{R}, \mathbb{C}, \mathbb{H}\}$ by full commutant dimension $\dim \mathcal{C}_k \in \{1, 2, 4\}$.
   - Groups isomorphic irreps via intertwining nullspaces $A_i^{(b)} X = X A_i^{(a)}$ with exact orthogonal alignment $W = \frac{\sqrt{r}}{\|X\|_F} X \in O(r)$.
   - Canonicalizes internal $\mathbb{C}$ (Darboux frame $P^\top J P = \begin{pmatrix}0 & -I_n \\ I_n & 0\end{pmatrix}$) and $\mathbb{H}$ (right-quaternion frame $J_3 = -J_1 J_2$) blocks.
   - Extracts the **exact orthogonal** algebra isomorphism $F \in O(d)$ ($\kappa_2(F) = 1.000000000000$) via the Frobenius trace identity $d\langle x, y \rangle = \sum_\lambda (\mu_\lambda \delta_\lambda) \langle \hat{X}_\lambda, \hat{Y}_\lambda \rangle$, giving block scale factor $\alpha_\lambda = \sqrt{d / (\mu_\lambda \delta_\lambda)}$ ($\alpha = 1$ for $\mathbb{C}, \mathbb{H}$; $\alpha = \sqrt{2}$ for $\mathrm{Cl}(3,0)$; $\alpha = 2\sqrt{2}$ and $2$ for $\mathbb{R}[D_4]$).
3. **Stages 2 & 3 (Bilinear Lowering & Cyclic-Transpose Adjoints):**
   - Composes $F$ (`U`, `V`) and $\alpha_\lambda F^\top$ (`W`) with precision-gated division-algebra leaves: `STABLE` (`1M/4M/16M`) vs. `MIN_MUL` (`1M/3M` + **Howell–Lafon / de Groote 1975** exact non-commutative `8M` quaternion scheme with $U, V \in \{0, \pm 1\}$ and $W \in \{0, \pm 1, \pm 0.5\}$).
   - Generates automatic exact backward passes via **Bürgisser–Clausen–Shokrollahi (1997)** cyclic duality: `fwd` $(U, V, W)$, `bwd_dA` $(W, V, U)$ with $\hat{B}_r^\top$, `bwd_dB` $(U, W, V)$ with $\hat{A}_r^\top$.
4. **`C4-POLAR` Theorem:** For $B \in \mathcal{A}^{K_a \times N_a}$, $\|\mathcal{L}(B)\|_F = \sqrt{d}\|B\|_F$, and $U_K^\top \mathcal{L}(B) U_N = \bigoplus_\lambda (I_{\mu_\lambda} \otimes \widehat{B}_\lambda)$ with $U_K \in O(d K_a)$, $U_N \in O(d N_a)$. Thus every odd polynomial iteration $X_{t+1} = a X_t + (b X_t X_t^\top + c (X_t X_t^\top)^2) X_t$ commutes with $(U_K, U_N)$, preserves exact membership in $\mathcal{L}(\mathcal{A}^{K_a \times N_a})$, and can execute either on the unique irreducible blocks $\widehat{B}_\lambda$ or directly in SoA layout via `wb_gemm_fwd` + $B^\dagger$.

---

## 3. Mandatory Verification Gates (`AGENTS.md §4` & `CirnoMars v0.1` FP64 Gates)

### 3.1 Stage 0 & Stage 1 — Axioms, Orthogonality & Basis-Independence (`PASS`)

| Algebra | Discovered Wedderburn Signature | Compile Time | GEMMs (`Naive → STABLE / MIN_MUL`) | Assoc / $*$-Closure | $\|Q^\top Q - I\|_F$ | $\|F^\top F - I\|_F$ | $\kappa_2(F)$ | Off-Block / Hom Err | $O(d)$-Scrambled Hom Err | Verdict |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbb{C}$** (`d=2`) | `C` | `0.07 ms` | `4 → 4 / 3` | `0.00e+00 / 1.57e-16` | `4.44e-16` | `4.44e-16` | `1.000000000000` | `0.00e+00 / 4.44e-16` | `4.44e-16` | **`PASS`** |
| **$\mathbb{H}$** (`d=4`) | `H` | `0.09 ms` | `16 → 16 / 8` | `0.00e+00 / 0.00e+00` | `4.44e-16` | `4.44e-16` | `1.000000000000` | `0.00e+00 / 4.44e-16` | `5.55e-16` | **`PASS`** |
| **$\mathrm{Cl}(3,0)$** (`d=8`) | `M_2(C)` | `1.15 ms` | `64 → 32 / 24` | `0.00e+00 / 3.14e-16` | `3.24e-15` | `3.72e-15` | `1.000000000000` | `2.96e-15 / 1.33e-15` | `2.00e-15` | **`PASS`** |
| **$\mathbb{R}[D_4]$** (`d=8`) | `R + R + R + R + M_2(R)` | `0.91 ms` | `64 → 12 / 12` | `0.00e+00 / 3.14e-16` | `3.67e-15` | `5.00e-15` | `1.000000000000` | `1.17e-14 / 2.22e-15` | `4.00e-15` | **`PASS`** |
| `Dual(eps^2=0)` *(neg)* | *Rejected at Stage 0* | — | — | `0.00e+00 / 1.00e+00` | — | — | — | — | — | **`PASS`** |
| `BrokenH` *(neg)* | *Rejected at Stage 0* | — | — | `2.00e+00 / 2.00e+00` | — | — | — | — | — | **`PASS`** |

### 3.2 Stages 2 & 3 — `10,000` Products, Unaligned `(103×99×19)` GEMM, `M=1` GEMV & Adjoint FD Gates (`PASS`)

| Algebra | Mode | Rank (`Cut`) | Tensor $T_{ijk}$ Err | `10,000` Prod Max Err | Unaligned `(103×99×19)` `fwd / dA / dB` | Adjoint Dot Rel Err | `alpha=0.73, beta=1` Err | `M=1` GEMV Err | Centered FD (`Bilinear` / `tanh b=1`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbb{C}$** | `STABLE` | `4 (1.00×)` | `4.44e-16` | `3.55e-15` | `3.55e-15 / 1.11e-15 / 4.00e-15` | `1.57e-14` | `2.89e-15` | `5.33e-15` | `3.63e-13 / 3.72e-11` | **`PASS`** |
| **$\mathbb{C}$** | `MIN_MUL` | `3 (1.33×)` | `4.44e-16` | `5.33e-15` | `4.66e-15 / 1.33e-15 / 4.22e-15` | `1.68e-14` | `2.66e-15` | `6.22e-15` | `3.93e-13 / 2.48e-11` | **`PASS`** |
| **$\mathbb{H}$** | `STABLE` | `16 (1.00×)` | `4.44e-16` | `5.33e-15` | `7.11e-15 / 8.88e-16 / 6.66e-15` | `1.91e-14` | `4.88e-15` | `5.33e-15` | `1.20e-12 / 6.74e-11` | **`PASS`** |
| **$\mathbb{H}$** | `MIN_MUL` | `8 (2.00×)` | `4.44e-16` | `5.33e-15` | `7.55e-15 / 1.22e-15 / 7.55e-15` | `2.44e-14` | `5.33e-15` | `3.55e-15` | `1.25e-12 / 6.39e-11` | **`PASS`** |
| **$\mathrm{Cl}(3,0)$** | `STABLE` | `32 (2.00×)` | `2.44e-15` | `3.73e-14` | `2.40e-14 / 7.55e-15 / 2.13e-14` | `1.47e-14` | `1.69e-14` | `3.38e-14` | `1.74e-12 / 9.54e-11` | **`PASS`** |
| **$\mathrm{Cl}(3,0)$** | `MIN_MUL` | `24 (2.67×)` | `2.22e-15` | `4.09e-14` | `2.40e-14 / 7.55e-15 / 2.09e-14` | `9.91e-15` | `1.64e-14` | `3.02e-14` | `2.06e-12 / 7.73e-11` | **`PASS`** |
| **$\mathbb{R}[D_4]$** | `STABLE` | `12 (5.33×)` | `2.44e-15` | `7.28e-14` | `2.66e-14 / 1.02e-14 / 2.66e-14` | `1.58e-14` | `2.04e-14` | `3.91e-14` | `8.79e-12 / 4.82e-10` | **`PASS`** |
| **$\mathbb{R}[D_4]$** | `MIN_MUL` | `12 (5.33×)` | `2.44e-15` | `5.51e-14` | `2.66e-14 / 1.02e-14 / 2.66e-14` | `1.58e-14` | `2.04e-14` | `3.55e-14` | `7.38e-12 / 2.38e-10` | **`PASS`** |

### 3.3 Contract `C4-POLAR` — Exact `PolarNS5` Block-Diagonalization & Algebraic Closure (`PASS`)

| Algebra | Shapes Verified (`Square 8×8`, `Tall 11×7`, `Wide 7×11`) | Max $\|\mathcal{L}(B)\|_F$ Rel Err | Max Wedderburn-Block `PolarNS5` Err | Max In-Algebra SoA `PolarNS5` Err | Max Closure Residual Outside $\mathcal{L}(\mathcal{A})$ | Exact Cubic FLOP Cut vs. Dense `PolarNS5(L(B))` (`Real Blk / STABLE / MIN_MUL`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbb{C}$** | `16×16`, `22×14`, `14×22` | `8.68e-16` | `1.62e-15` | `2.33e-15` | `5.83e-16` | `1.0× / 2.0× / 2.67×` | **`PASS`** |
| **$\mathbb{H}$** | `32×32`, `44×28`, `28×44` | `1.31e-15` | `1.67e-15` | `2.16e-15` | `6.11e-16` | `1.0× / 4.0× / 8.00×` | **`PASS`** |
| **$\mathrm{Cl}(3,0)$** | `64×64`, `88×56`, `56×88` | `5.09e-15` | `2.94e-15` | `4.55e-15` | `8.88e-16` | `8.0× / 16.0× / 21.33×` | **`PASS`** |
| **$\mathbb{R}[D_4]$** | `64×64`, `88×56`, `56×88` | `3.02e-15` | `1.67e-15` | `2.69e-15` | `8.88e-16` | `42.7× / 42.7× / 42.67×` | **`PASS`** |

---

## 4. Roofline & Hardware Benchmark Telemetry

> **Phase 0 Scope Note:** This experiment validates Stages 0–3 in FP64 CPU reference mode only. Empirical Apple M5 Pro Metal GPU roofline (`Peak DRAM GB/s`, `Peak FP32/FP16 TFLOP/s`, `%ALU / %BW`) and ARM64 NEON / Metal kernel wall-clock benchmarks are scheduled for Phase 2 (`Exp 002+`) and are **NOT** claimed here.

---

## 5. Mandatory Adversarial / Hostile Review (`AGENTS.md §5`)

1. **Metric & Roofline Confounds:**
   - **No hardware throughput claimed:** The `2×–42.67×` FLOP reductions in Tables 3.2 and 3.3 are *exact algebraic operation counts*, not measured Apple M5 Pro wall-clock speedups. Real GPU/CPU speedups remain `[HYPOTHESIS]` until Phase 2 Metal / NEON kernels run on `CirnoMars` shapes (`6144 × 336 × 336`, `M=1` streaming) with `MTLCommandBuffer` `GPUStartTime..GPUEndTime`.
   - **Flat $(U, V, W)$ pre/post-transform overhead warning:** For `Cl(3,0)` (`rank=32`) and `R[D4]` (`rank=12`), our Phase 0 flat $(U, V, W)$ interpreter mixes all $d=8$ planes on every rank term using a general orthogonal $F \in O(8)$ (not yet sparse butterfly-snapped). In Phase 2 GPU codegen, lowering directly to $F \to \text{packed } M_2(\mathbb{C}) \text{ or } \mathbb{R}^4 \oplus M_2(\mathbb{R}) \to F^\top$ (and snapping $F$ to sparse $\{0, \pm 1\}$ butterflies where possible) avoids redundant plane reads/writes and is essential to hit `< 5%` DRAM BW.
   - **Centered FD step-size confound (caught & audited):** Our initial FD check at `eps = 1e-6` produced `1.80e-8` on `R[D4]` (failing `< 1e-9`) purely from FP64 subtraction cancellation $\epsilon_{\mathrm{mach}} |\mathcal{L}| / (2\varepsilon)$ because `R[D4]` has all-positive structure constants ($|\mathcal{L}| \sim 200$). Switching bilinear probes to `eps = 1e-3` (zero truncation error) gave `3.63e-13 – 8.79e-12`, and adding a genuine nonlinear `tanh` loss at `eps = 1e-5` with `alpha=0.73, beta=1.0` confirmed `2.48e-11 – 4.82e-10` without relying on linearity.

2. **Baseline Fairness:**
   - Phase 0 compares compiled bilinear plans only against the naive $O(d^2)$ structure-constant FP64 oracle for mathematical correctness — no speed comparison against Apple MPS, Metal 4 `mpp::tensor_ops`, or Accelerate `cblas_sgemm` is made yet.

3. **Numerical Stability & FP16 Conditioning (Empirically Stress-Tested!):**
   - **Higham (1992) FP16→FP32 Cancellation Audit (`comp0 ~ 100`, `other comps ~ 0.01`, $10^4$ dynamic-range skew, 2,000 trials):**
     - $\mathbb{C}$: `STABLE (4M)` `globalRel = 8.74e-4`, `imagRel = 2.48e-1` vs. `MIN_MUL (3M)` `globalRel = 1.56e-3`, **`imagRel = 1.83e+3`** (**`7,380×` catastrophic cancellation** when subtracting $a_0 b_0 \sim 10^4$ in FP16!).
     - $\mathbb{H}$: `STABLE (16M)` `globalRel = 8.03e-4`, `imagRel = 5.35e-3` vs. `MIN_MUL (8M)` `globalRel = 1.14e-3`, **`imagRel = 1.18e+1`** (**`2,200×` catastrophic cancellation**!).
     - **Actionable Compiler Rule Proven:** `simdgroup_matrix FP16→FP32` / Metal 4 MUST use `STABLE` (`4M`/`16M`/Wedderburn-block), while `MIN_MUL` (`3M`/`8M`) is strictly gated to `FP32 FMA` / `ARM64 NEON FP32` / `FP64`!
   - **Hostile `C4-POLAR` Skewed-Spectrum Audit ($\mathbb{R}[D_4]$ with `100×` larger $M_2(\mathbb{R})$ block vs. $\mathbb{R}^4$ blocks):**
     - Shared global scale `inv_f = 1/(sqrt(d)*||B||_F + 1e-7)` still matched dense `PolarNS5(L(B))` to `4.47e-15` (Wedderburn block) and `7.16e-15` (in-algebra SoA GEMM), with closure `2.00e-15`.
     - **HOWEVER**, after 5 quintic iterations, global normalization starved the $100\times$-smaller $\mathbb{R}^4$ blocks: `||Y^T Y - I||_F = 4.210`, `relErr(vs exact UV^T) = 0.3818`. Switching to **per-block normalization** cut polar error more than in half (`||Y^T Y - I||_F = 2.539`, `relErr = 0.1780`) while preserving exact algebraic closure! For `CirnoMars`'s simple algebras ($\mathbb{C}, \mathbb{H}, \mathrm{Cl}(3,0)$), there is only 1 unique irreducible block, so per-block normalization simply tightens $\mathrm{Cl}(3,0)$'s initial scale by $\sqrt{2}$ without inter-block skew.

4. **Boundary & Unaligned Edge Cases:**
   - Verified unaligned `(103, 99, 19)`, streaming `M=1` `(1, 37, 29)`, all-zero inputs (`0.0` exact), non-unit `alpha = 0.73` & `beta = 1.0` accumulation, rectangular `PolarNS5` (`11×7` tall & `7×11` wide), and negative rejections (`Dual(eps^2=0)` radical algebra and `BrokenH` non-associative algebra).
   - **Known Scaling Limits to Watch:** Current compile-time commutant SVD operates on $(d^3) \times d^2$ dense matrices (`~1.15 ms` at $d=8$), which scales as $O(d^7)$ if naively applied to $d \ge 32$; future large-$d$ algebras would require incremental QR compression of $C$. Also, algebras supplied in a *non-orthonormal* basis ($\mathrm{tr}(L_i^\top L_j) \neq d\,\delta_{ij}$) are currently flagged by `trace_isometric = false` rather than automatically whitened.

5. **Occam / Simplest-Explanation Test:**
   - *Could Maehara–Murota have "succeeded by accident" because standard bases of $\mathbb{C}, \mathbb{H}, \mathrm{Cl}(3,0), \mathbb{R}[D_4]$ are already sparse/monomial?* **Falsified:** Scrambling all 4 structure-constant tensors by random dense Haar orthogonal matrices $R \in O(d)$ destroys all sparsity and axis alignment, yet Maehara–Murota still recovers the exact Wedderburn–Artin signature, $\kappa_2(F) = 1.000000000000$, and `< 4.00e-15` homomorphism error with zero algebra-specific code paths.
   - *Why does `PolarNS5` stay strictly inside $\mathcal{L}(\mathcal{A}^{K_a \times N_a})$?* Purely because $\mathcal{L}(\mathcal{A})$ is a $*$-subalgebra closed under multiplication and transpose — every odd matrix polynomial in $X$ and $X^\top$ is algebraically forced to remain inside $\mathcal{L}(\mathcal{A}^{K_a \times N_a})$, and orthogonal $Q \in O(d)$ preserves transpose.

---

## 6. Verdict & Next Decision

- **Verdict:** **Phase 0 + Stage 1 FP64 Compiler Core & `C4-POLAR` Theorem are `[PROVEN]`** (`0` failures across all gates, `< 1e-12` FP64 exactness, exact `PolarNS5` closure & `2×–42.67×` cubic FLOP cut).
- **Next Step (Phase 0 Roofline + Phase 2 MVP for `CirnoMars Exp 020a`):**
  1. Add an optional sparse `{0, ±1}` butterfly canonicalizer for `Cl(3,0)` / `R[D4]` basis transforms $F$ (optional optimization for fused tile loads).
  2. Build the empirical Apple M5 Pro Metal roofline probe (`benchmarks/roofline_metal.mm`) measuring peak DRAM GB/s, FP32 FMA GFLOP/s, and `simdgroup_matrix` / Metal 4 `mpp::tensor_ops` FP16→FP32 TFLOP/s.
  3. Build Phase 2 codegen targeting `CirnoMars v0.1` MVP (`C1-P0` Quaternions $\mathbb{H}$ + `C1-P2` Complex $\mathbb{C}$, then `C1-P1` $\mathrm{Cl}(3,0)$): emit standalone `exports/cirnomars_v0.1/` (`wedderburn_abi.h`, `wedderburn_cpu.h` w/ ARM64 NEON `M=1` FP32/INT8, `wedderburn_kernels.metal` w/ `fwd` + `bwd_dA` + `bwd_dB`) and verify `C5` & `C6` on M5 Pro!
