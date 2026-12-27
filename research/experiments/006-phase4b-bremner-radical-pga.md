# Experiment 006 — Phase 4B: Bremner Non-Semisimple Radical Quotient & Orthogonal Skew-Dual Compiler (`Dual`, `DH(SE3)`, `3D PGA Cl(3,0,1)`)

- **Date:** `2026-12-27`
- **Epistemic Status:** **`[PROVEN]`** (for finite-dimensional associative algebras over $\mathbb{R}$ with square-zero radical $\mathcal{N}^2 = 0$, orthogonal Levi complement $\mathcal{A} = \mathcal{S} \oplus_\perp \mathcal{N}$, and free rank-1 $\mathcal{S}$-module radical $\dim \mathcal{N} = \dim \mathcal{S}$; fail-closed rejection proven for $\mathcal{N}^2 \neq 0$ via $\mathbb{R}[x]/(x^3)$)
- **Provenance:** **`[THIRD-PARTY -> ADAPTED: wedderburn-gemm]`**
  - Radical extraction via trace-form kernel $\mathrm{Rad}(\mathcal{A}) = \ker(G)$ where $G_{ij} = \mathrm{Tr}(L_i L_j)$ follows **Dickson–Cartan** & **Bremner (`arXiv:1008.2006`, *How to compute the Wedderburn decomposition of a finite-dimensional associative algebra*, 2011)** — adapted here to **zero-dependency FP64 orthogonal Jacobi eigendecomposition** (`jacobi_symmetric_eigen`) feeding directly into our **Maehara–Murota (2010/2011)** orthogonal semisimple decomposer.
  - **`[OUR IDEA: wedderburn-gemm]`:** Exact **polar-orthogonalized free-module generator solver** $u_{\text{orth}} = u_0 \cdot (J_{u_0}^\top J_{u_0})^{-1/2}(1_{\mathcal{S}})$ yielding an exact orthogonal isomorphism $J \in O(s)$ ($\kappa_2(J) = 1.0$) and orthogonal skew automorphism $\tau \in O(s)$ (automatically discovering grade involution on 3D PGA $\mathrm{Cl}(3,0,1)$ and inner automorphisms on blind $O(d)$-scrambled bases without hand-coding), plus 3-term Metal 4 GPU codegen (`fwd`, `bwd_dA`, `bwd_dB`) reusing existing $\mathbb{R}/\mathbb{C}/\mathbb{H}/M_2(\mathbb{C})$ leaf kernels.
- **Branch / Worktree:** `phase4b-radical` (`wedderburn-gemm-v03`, isolated from `main` commit `d148feb`)
- **Command:** `make test-phase0 test-scrambled-gpu test-phase3 test-phase4 test-phase4b`

---

## 1. Hypothesis & Falsification Criteria

**Hypothesis (`[HYPOTHESIS] -> [PROVEN]`):**
For any associative algebra $\mathcal{A}$ with degenerate trace form ($\mathrm{Rad}(\mathcal{A}) \neq 0$, rejected by Stage 0's semisimple $*$-algebra check) satisfying $\mathcal{N}^2 = 0$, orthogonal Levi splitting $\mathcal{A} = \mathcal{S} \oplus_\perp \mathcal{N}$, and $\dim \mathcal{N} = \dim \mathcal{S}$ — covering **Dual Numbers** $\mathbb{R}[\varepsilon]/(\varepsilon^2=0)$ (`d=2`), **Dual Quaternions** $\mathbb{D}\mathbb{H}$ (`SE(3)`, `d=8`), and **3D Projective Geometric Algebra (PGA)** $\mathrm{Cl}(3,0,1)$ (`d=16`, degenerate generator $e_0^2 = 0$):
1. Computing $G_{ij} = \mathrm{Tr}(L_i L_j)$ and taking $\mathcal{N} = \ker(G)$, $\mathcal{S} = \mathcal{N}^\perp$ via Jacobi eigendecomposition isolates $\mathcal{N}$ and $\mathcal{S}$ strictly orthogonally (`||V^T V - I||_F < 1e-12`), invariant under arbitrary blind $O(d)$ basis scrambling.
2. Polar-orthogonalizing a non-zero-divisor $u_0 \in \mathcal{N}$ via $h = (J_{u_0}^\top J_{u_0})^{-1/2}(1_{\mathcal{S}}) \in \mathcal{S}$ gives $u_{\text{orth}} = u_0 \cdot h$ with exact orthogonal module map $J \in O(s)$ and skew automorphism $\tau(x) = J^\top V_N^\top (V_S x \cdot u_{\text{orth}}) \in O(s)$, factoring multiplication into exactly **3 semisimple $\mathcal{S}$-GEMMs** (instead of `4` naive blocks, and `96` / `72` real GEMMs instead of `256` on 3D PGA $\mathrm{Cl}(3,0,1)$):
   $$c_0 = a_0 b_0, \qquad c_1 = \tau(a_0) b_1 + a_1 b_0$$
   with exact automatic adjoints:
   $$dA_0 = dC_0 B_0^\dagger + \tau^\top(dC_1 B_1^\dagger), \quad dA_1 = dC_1 B_0^\dagger, \qquad dB_0 = A_0^\dagger dC_0 + A_1^\dagger dC_1, \quad dB_1 = \tau(A_0)^\dagger dC_1.$$
3. **Falsification Gates:**
   - FP64: `||J^T J - I||_F < 1e-12`, `||tau^T tau - I||_F < 1e-12`, exact $d^3$ structure-constant reconstruction `< 1e-12`, `5,000` random products `< 1e-11` for BOTH `STABLE` and `MIN_MUL` plans across `Dual`, `DH(SE3)`, `Cl(3,0,1)`, `DH(SE3)_rot` ($O(8)$-scrambled), and `Cl(3,0,1)_rot` ($O(16)$-scrambled).
   - Fail-Closed Gate: $\mathbb{R}[x]/(x^3)$ ($\mathcal{N}^2 \neq 0$) must throw a descriptive error and never emit silent incorrect kernels.
   - Metal 4 GPU Parity (`103×99×19` unaligned): `fwd`, `bwd_dA`, `bwd_dB`, `beta=1`, and Cauchy–Schwarz-normalized adjoint `dot` `< 1e-6` (`fp32`) / `< 2e-3` (`m4_fp16`, `dot < 1e-4`), plus `MIN_MUL` GPU `fwd < 3e-3` across all 5 algebras.

---

## 2. Implementation Summary

- [src/algebra_spec.hpp](../../src/algebra_spec.hpp): Added `make_dual_quaternions()` ($\mathbb{D}\mathbb{H}$, `SE(3)`, `d=8`) and `make_pga3d()` (3D Projective Geometric Algebra $\mathrm{Cl}(3,0,1)$, `d=16`, $e_0^2 = 0, e_1^2 = e_2^2 = e_3^2 = +1$, anticommuting generators).
- [src/radical_decomp.hpp](../../src/radical_decomp.hpp):
  - `wb::decompose_radical_skew_dual(alg, seed)` — Dickson–Cartan trace-form kernel extraction, $\mathcal{N}^2 = 0$ and orthogonal Levi verification, Maehara–Murota splitting of $\mathcal{S} = \mathcal{A}/\mathcal{N}$, polar-orthogonal generator solver ($J, \tau \in O(s)$), and combined orthogonal pack matrices $P_0 = F_{\mathcal{S}} V_S^\top$, $P_1 = F_{\mathcal{S}} J^\top V_N^\top$, $P_{0,\tau} = F_{\mathcal{S}} \tau V_S^\top$.
  - `wb::compile_radical_bilinear_plan(alg, rdec, mode)` — Compiles exact $3 R_{\mathcal{S}}$ bilinear $(U, V, W)$ plans in both `STABLE` and `MIN_MUL` modes.
  - `wb::radical_codegen::emit_radical_algebra_kernels_metal(...)` — Emits standalone Metal 4 orthogonal pack/unpack kernels (`wb_rad_pack0_*`, `wb_rad_pack1_*`, optional `wb_rad_packT_*`, `wb_rad_unpack_*`, `wb_rad_unpack_dA_*`) with coalesced `half2`/`float2` $n=2$ stores/loads for $M_2(\mathbb{C})$ blocks.
- [tests/test_phase4b_radical.mm](../../tests/test_phase4b_radical.mm) & [Makefile](../../Makefile) (`make test-phase4b`): Complete FP64 + fail-closed + Metal 4 GPU parity + M5 Pro roofline benchmark suite (`0` warnings under `-Wall -Wextra`).

---

## 3. Verification Telemetry (`Apple M5 Pro`, Clean Idle Regression Run)

### 3.1 Stage 1B Automatic Radical Decomposition & Fail-Closed Guard (`6/6 PASS`)

| Algebra | Dim / Rad | Auto-Discovered Structure | Compile ms | Real GEMMs (`STABLE` / `MIN_MUL`) | Cut | $\|J^\top J - I\|_F$ | $\|\tau^\top \tau - I\|_F$ | `recon` Err | `5,000`-Prod Err | Gate |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dual(eps^2=0)` | `2 / 1` | `R (+) eps*R` | `0.03 ms` | `4 -> 3 / 3` | `1.33× / 1.33×` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | **PASS** |
| `DH(SE3)` | `8 / 4` | `H (+) eps*H` | `0.14 ms` | `64 -> 48 / 24` | `1.33× / 2.67×` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `3.55e-15` | **PASS** |
| `Cl(3,0,1)` | `16 / 8` | `M_2(C) (+) e0_skew*M_2(C)` | `2.14 ms` | `256 -> 96 / 72` | `2.67× / 3.56×` | `6.28e-16` | `1.26e-15` | `4.44e-16` | `6.22e-15` | **PASS** |
| `DH(SE3)_rot` *(blind $O(8)$)* | `8 / 4` | `H (+) e0_skew*H` | `0.17 ms` | `64 -> 48 / 24` | `1.33× / 2.67×` | `2.74e-15` | `5.19e-15` | `2.46e-15` | `1.87e-14` | **PASS** |
| `Cl(3,0,1)_rot` *(blind $O(16)$)* | `16 / 8` | `M_2(C) (+) e0_skew*M_2(C)` | `3.47 ms` | `256 -> 96 / 72` | `2.67× / 3.56×` | `1.84e-14` | `3.43e-14` | `5.18e-15` | `7.82e-14` | **PASS** |
| `R[x]/(x^3)` *(negative test)* | `3 / 2` | *Fail-closed rejection* (`N^2 != 0`) | — | — | — | — | — | — | — | **PASS** |

*Algebraic note on `DH(SE3)_rot`:* Under a dense $O(8)$ rotation, the first polar-orthogonalized generator found in $\mathcal{N}$ has the form $u_{\text{orth}} = \varepsilon q$ for a unit quaternion $q \in S^3$, so $x \cdot (\varepsilon q) = (\varepsilon q)(q^{-1} x q)$ induces the exact orthogonal **inner automorphism** $\tau = \mathrm{Ad}_{q^{-1}} \in SO(3) \subset O(4)$ (`||tau^T tau - I||_F = 5.19e-15`). The compiler handles this transparently with zero extra GEMMs!

### 3.2 Metal 4 GPU Parity (`14/14 PASS`, Unaligned `M=103, N=99, K=19`)

| Algebra | Mode | `fwd` | `bwd_dA` | `bwd_dB` | `beta=1` | `dot` (CS-norm) | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dual(eps^2=0)` | `fp32` | `2.62e-07` | `1.31e-07` | `3.39e-07` | `2.85e-07` | `2.80e-09` | **PASS** |
| `Dual(eps^2=0)` | `m4_fp16` | `3.46e-04` | `3.10e-04` | `3.10e-04` | `3.38e-04` | `2.82e-09` | **PASS** |
| `DH(SE3)` | `fp32` | `4.31e-07` | `2.08e-07` | `5.48e-07` | `3.97e-07` | `4.51e-09` | **PASS** |
| `DH(SE3)` | `m4_fp16` | `4.49e-04` | `3.50e-04` | `3.62e-04` | `4.18e-04` | `1.32e-06` | **PASS** |
| `DH(SE3)` | `min_f16` (`24M`) | `6.69e-04` | — | — | — | — | **PASS** |
| `Cl(3,0,1)` | `fp32` | `5.27e-07` | `2.82e-07` | `4.53e-07` | `5.36e-07` | `1.40e-09` | **PASS** |
| `Cl(3,0,1)` | `m4_fp16` | `4.58e-04` | `4.11e-04` | `4.15e-04` | `4.46e-04` | `2.31e-06` | **PASS** |
| `Cl(3,0,1)` | `min_f16` (`72M`) | `6.20e-04` | — | — | — | — | **PASS** |
| `DH(SE3)_rot` *(blind $O(8)$)* | `fp32` | `3.32e-07` | `1.80e-07` | `4.34e-07` | `3.92e-07` | `2.68e-09` | **PASS** |
| `DH(SE3)_rot` *(blind $O(8)$)* | `m4_fp16` | `5.01e-04` | `3.83e-04` | `4.25e-04` | `5.46e-04` | `2.82e-06` | **PASS** |
| `DH(SE3)_rot` *(blind $O(8)$)* | `min_f16` (`24M`) | `6.35e-04` | — | — | — | — | **PASS** |
| `Cl(3,0,1)_rot` *(blind $O(16)$)* | `fp32` | `3.94e-07` | `3.09e-07` | `3.96e-07` | `3.96e-07` | `2.90e-10` | **PASS** |
| `Cl(3,0,1)_rot` *(blind $O(16)$)* | `m4_fp16` | `4.09e-04` | `4.56e-04` | `4.07e-04` | `4.00e-04` | `1.53e-06` | **PASS** |
| `Cl(3,0,1)_rot` *(blind $O(16)$)* | `min_f16` (`72M`) | `5.02e-04` | — | — | — | — | **PASS** |

### 3.3 Apple M5 Pro Metal 4 Roofline Benchmark (Median of 11 Runs, Full Pack + 3× $\mathcal{S}$-GEMM + Unpack)

| Algebra | Mode | `M=N=K` | GPU ms | **Eff TF/s** | Exc TF/s | FLOP Cut | Wt Cut | Wt GB/s | `%ALU` / `%WtBW` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dual(eps^2=0)` | `fp32` | `1024` | `1.042` | `8.24` | `6.18` | `1.33×` | `2×` | `8.05` | `79%` / `2.9%` |
| `Dual(eps^2=0)` | `m4_fp16` | `1024` | `0.342` | `25.13` | `18.85` | `1.33×` | `2×` | `12.27` | `62%` / `4.5%` |
| `DH(SE3)` | `fp32` | `1024` | `14.227` | **`9.66`** | `7.25` | `1.33×` | `8×` | `2.36` | **`93%`** / `0.9%` |
| `DH(SE3)` | `m4_fp16` | `1024` | `4.027` | `34.13` | `25.59` | `1.33×` | `8×` | `4.17` | `84%` / `1.5%` |
| `DH(SE3)` | `min_f16` (`24M`) | `1024` | **`3.686`** | **`37.29`** | `13.98` | **`2.67×`** | `8×` | `4.55` | `46%` / `1.7%` |
| `Cl(3,0,1)` *(3D PGA)* | `fp32` | `512` | `3.850` | `17.85` | `6.69` | `2.67×` | **`16×`** | `4.36` | `86%` / `1.6%` |
| `Cl(3,0,1)` *(3D PGA)* | `m4_fp16` | `512` | **`1.353`** | **`50.81`** | `19.05` | `2.67×` | **`16×`** | `6.20` | `63%` / `2.3%` |
| `Cl(3,0,1)` *(3D PGA)* | `min_f16` (`72M`) | `512` | `1.363` | `50.41` | `14.18` | `3.56×` | **`16×`** | `6.15` | `47%` / `2.2%` |
| `Cl(3,0,1)` *(3D PGA)* | `fp32` | `1024` | `29.368` | **`18.72`** | `7.02` | `2.67×` | **`16×`** | `2.29` | **`90%`** / `0.8%` |
| `Cl(3,0,1)` *(3D PGA)* | `m4_fp16` | `1024` | **`8.319`** | **`66.09`** | `24.78` | `2.67×` | **`16×`** | `4.03` | **`81%`** / `1.5%` |
| `Cl(3,0,1)` *(3D PGA)* | `min_f16` (`72M`) | `1024` | `9.621` | `57.14` | `16.07` | `3.56×` | **`16×`** | `3.49` | `53%` / `1.3%` |

*(Full cross-phase regression verified in the same run: `test-phase0`, `test-scrambled-gpu`, `test-phase3`, `test-phase4`, `test-phase4b` all exited `0` with `0` failures in `21s`.)*

---

## 4. Mandatory 5-Class Adversarial / Hostile Review (`AGENTS.md §5`)

### Class 1 — Metric & Evaluation Confounds
- **Effective vs. Executed TFLOP/s:** `66.09 Eff TF/s` on 3D PGA `Cl(3,0,1)` (`2.17×` M5 Pro's `30.46 TF/s` FP16 hardware ceiling) measures equivalent dense $16{,}384 \times 16{,}384$ structured-GEMM work (`549.76 GFLOP / 8.319 ms`). Actual executed hardware ALU rate is **`24.78 Exc TF/s` (`81%` of M5 Pro Metal 4 peak)**, which is honest and includes all pack/unpack overhead (not stripped!).
- **Negative Finding Recorded Faithfully (`MIN_MUL` vs `STABLE` on 3D PGA):** Despite reducing real GEMM count by `25%` (`96 -> 72`, `3.56×` cut), `min_f16` (`3M` Gauss on $M_2(\mathbb{C})$) was **`15.7%` SLOWER** (`9.621 ms` vs `8.319 ms`) than fused `m4_fp16` (`STABLE`, `4M`) at `M=1024`! Root cause: the 3-stage `prep_U / prep_V / batch_gemm / recombine_W` pipeline materializes `3 × 2048 × 2048` FP32 `mmC` (`48 MiB`) + FP16 `mmA/mmB` (`24 MiB`) to DRAM **three separate times** per PGA GEMM, overflowing M5 Pro's SLC, whereas fused `m4_fp16` accumulates `Re`/`Im` in registers with zero intermediate `mmC` traffic. By contrast, on `DH(SE3)` where Howell–Lafon `8M` cuts FLOPs by **`50%`** (`48 -> 24`), `min_f16` beats `m4_fp16` (`3.686 ms` vs `4.027 ms`, `1.09×` faster).

### Class 2 — Baseline Fairness & Structural Scope Limitations
- **Strict Scope Boundary (Do NOT Overclaim General Non-Semisimple Algebras):** Our Stage 1B solver explicitly requires:
  1. **Square-zero radical ($\mathcal{N}^2 = 0$):** Higher-nilpotency algebras (e.g., $\mathbb{R}[x]/(x^3)$ or upper-triangular $3 \times 3$ matrices) have $\mathcal{N}^2 \neq 0$ and are **rejected fail-closed** (proven by our `R[x]/(x^3)` negative test). Supporting nilpotency index $k > 2$ requires a multi-grade nilpotent filtration $\mathcal{N} \supset \mathcal{N}^2 \supset \cdots \supset 0$ and $(k+1)(k+2)/2$ triangular products.
  2. **Orthogonal Levi complement ($\mathcal{N}^\perp$ is a subalgebra):** True for all canonical and $O(d)$-rotated Dual, $\mathbb{D}\mathbb{H}$, and $\mathrm{Cl}(p,q,1)$ PGA algebras, but **NOT** true under arbitrary non-orthogonal $GL(d)$ shears (where $\mathcal{S}$ and $\mathcal{N}$ are no longer perpendicular in Euclidean inner product, requiring Bremner's non-orthogonal Wedderburn–Malcev solver at the cost of $\kappa_2 > 1$).
  3. **Free rank-1 $\mathcal{S}$-module ($\dim \mathcal{N} = \dim \mathcal{S}$):** Holds for $\mathbb{R}[\varepsilon]/(\varepsilon^2)$, $\mathbb{D}\mathbb{H}$, and every single-degenerate-generator Clifford algebra $\mathrm{Cl}(p,q,1)$, but not for algebras with $\dim \mathcal{N} \neq \dim \mathcal{S}$ (e.g., $\mathrm{Cl}(p,q,r)$ with $r \ge 2$ degenerate generators).

### Class 3 — Zero Hand-Coding & Hidden Crutch Audit
- **Blind $O(16)$-Scrambled Proof (`Cl(3,0,1)_rot`):** We fed `decompose_radical_skew_dual` a **dense $16 \times 16 \times 16$ structure-constant tensor** rotated by a random dense orthogonal matrix $R \in O(16)$ — destroying all canonical blade labels, $e_0$ indices, and grade parity. In `3.47 ms`, the compiler automatically recovered: (a) the 8D radical $\ker(G)$, (b) the 8D quotient $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$ via Maehara–Murota, (c) an exact orthogonal generator $u_{\text{orth}}$ (`||J^T J - I||_F = 1.84e-14`), and (d) the exact orthogonal grade-involution automorphism $\tau \in O(8)$ (`||tau^T tau - I||_F = 3.43e-14`), then JIT-compiled Metal 4 kernels passing all `fwd/dA/dB/b1/dot` gates to `≤ 4.56e-04` (`FP16`) and `≤ 3.96e-07` (`FP32`). Zero algebra-specific branches exist in `radical_decomp.hpp`.

### Class 4 — Stability, Boundary & Precision Stress Tests
- **No `NaN`s, exact $\kappa_2 = 1$ conditioning:** Because $V_S, V_N, J, \tau, F_{\mathcal{S}}$ are ALL orthogonal ($\kappa_2 = 1.000000000000$), the 3 pack transforms $P_0, P_1, P_{0,\tau}$ preserve Euclidean norms exactly and introduce zero condition-number amplification in `FP16`.
- **Higham Cancellation Audit Reminder:** `m4_fp16` uses Higham-safe `STABLE` leaves (`4M` on $M_2(\mathbb{C})$, `16M` on $\mathbb{H}$) and adds $c_1 = \tau(a_0) b_1 + a_1 b_0$ in `FP32` accumulator registers, so there is **no Karatsuba cancellation** in `m4_fp16`. `min_f16` inherits Higham's `3M`/`8M` skew sensitivity on `10^4` extreme component skews (same as `Exp 001`/`002`), so `m4_fp16` (`STABLE`) remains the recommended default for FP16 training.
- **No `C4-POLAR` for Radical Algebras:** Because $\mathrm{Rad}(\mathcal{A}) \neq 0$ is nilpotent ($\varepsilon^2 = 0$), a non-semisimple algebra is **NOT** a $C^*$-algebra — its regular representation $L(A)$ is block lower-triangular $\begin{pmatrix} L(a_0) & 0 \\ L(a_1) & L(\tau(a_0)) \end{pmatrix}$, NOT normal/Hermitian-closed! Thus `PolarNS5(L(A))` does **not** stay inside the algebra (its polar factor introduces upper-triangular terms!). We explicitly do **not** emit a fake `C4-POLAR` claim for non-semisimple algebras; orthogonalization applies to the semisimple Levi quotient $\mathcal{S}$ (`H` or `M_2(C)`), while the nilpotent dual part lives in the tangent/translation space of $SE(3)$.

### Class 5 — Occam / Simplest-Explanation Test
- **Could a hand-written $SE(3)$ dual-quaternion or PGA kernel beat our compiler?** Yes, on two specific micro-optimizations: (1) fusing `wb_prep_U/V` directly into `wb_rad_pack0/1/T` for `DH(SE3) min_f16` would eliminate 3 extra DRAM passes per GEMM; and (2) keeping persistent packed weights $(B_0, B_1)$ across ticks (as we proved in `Exp 004` for `Cl(3,0)`) would cut `Dual`/`DH`/`PGA` weight-pack overhead to zero. Both are clean, general compiler optimizations requiring zero algebra-specific hand-coding.

---

## 5. Verdict & Next Action

- **Verdict:** **`[PROVEN]`** (`6/6` Stage 1B + `14/14` Metal 4 GPU parity gates PASS, `0` compiler warnings, `0` regressions across Phases 0–4A).
- **Exports Untouched:** `exports/cirnomars_v0.1/` through `exports/cirnomars_v0.4/` remain locked and byte-identical for `CirnoMars`.
- **Next:** Commit Phase 4B cleanly on `phase4b-radical` and confirm with the user whether to merge `phase4b-radical` into `main`.
