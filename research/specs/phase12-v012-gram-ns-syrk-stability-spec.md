# Phase 12 (`v0.12`) Specification — Gram Newton–Schulz (`MIT`), Real `SYRK` Upper-Triangle Halving, `FP16` Safety (`s = 1.05`), & `Nakatsukasa–Higham (2012)` Polar Stability Gate

- **Subsystem:** `wedderburn-gemm` Phase 12 (`CONTRACT_VERSION = v0.12`, locked superset bundle `exports/cirnomars_v0.12/`)
- **Provenance:**
  - **`[THIRD-PARTY → ADAPTED: wedderburn-gemm]`** — **Gram Newton–Schulz** with midpoint restart (`reset_indices = [2]`), `POLAR_EXPRESS_COEFFICIENTS` `FP16` safety scaling (`s = 1.05`), `YOU_COEFFICIENTS`, and rectangular vs. square dispatch (`Dao-AILab/gram-newton-schulz`, `MIT` license, Zhang, Amsel, Chen & Dao, Mar 2026) adapted from real-dense CuTeDSL to unified zero-dependency **$\mathbb{R}$ (`d=1`, `SYRK`), $\mathbb{C}$ (`d=2`, `HERK`), and $\mathbb{H}$ (`d=4`, `HERK`)** Apple Metal 4 (`mpp::tensor_ops`) & portable NVIDIA CUDA (`nvcuda::wmma` / `cuBLAS`) kernels, with zero-cost $R_0$ reuse from `Turbo-Muon` AOL preconditioning.
  - **`[THIRD-PARTY]`** — **Nakatsukasa & Higham (2012)**, *Backward Stability of Iterations for Computing the Polar Decomposition*, *SIMAX* 33(2):460–479 — finite-precision polar orthogonality, backward residual, non-shrinkage Condition (4.11), and $\sqrt{3}$ boundary stability criteria.
  - **`[OUR IDEA: wedderburn-gemm]`** — Division-algebra generalization of Gram Newton–Schulz to non-commutative $\mathbb{H}$ (exploiting real-polynomial commutativity in the center of $\mathbb{H}$ so $R_t, Z_t, Q_t, (RZ)_t$ all remain strictly Hermitian), unified `wb_polar_sym_mm_add_{r,c,h}` upper-triangle `SYRK`/`HERK` kernel with strict FP32 accumulation of `+a_t Q` / `+a_t R` / `+a_t X`, and `a_t == 0` fast-path inside `wb_polar_x_*`.
  - **Hard License Firewall:** 100% clean-room C++20/Metal/CUDA implementation (`MITNC-1.0`). Zero external code copied from non-permissive repositories; `Dao-AILab/gram-newton-schulz` is `MIT`-licensed and cited in `research/CREDITS.md`.
- **Consumer Motivation:** `CirnoMars` looped `QuatH` ($S^{11}$) spinor cores (`D = 768 / 3072 / 4608`) and rectangular projections (`W_gl_gate`, `E_hi`, `W_head`, `2:1`/`4:1`/`8:1` blocks).
- **Epistemic Status:** **`[PROVEN]`** (Apple M5 Pro Metal 4 + FP64 Oracle + CUDA `FP16` WMMA Host-Mock + Strict Sanitizers, [Exp 017](../experiments/017-phase12-v012-gram-ns-syrk-stability.md)) / **`[HYPOTHESIS]`** (Native `nvcc` & physical NVIDIA `B200` `sm_120a` silicon timings).

---

## 1. Backward Compatibility & Explicit Non-Goals

- **`v0.1`–`v0.11` ABI Preservation:** Every existing symbol, struct layout, default argument, and behavior in `exports/cirnomars_v0.11/` remains 100% ABI-compatible.
  - `wb_get_polar_triple(polar_mode, it, total_iters, apply_safety)` preserves `polar_mode = 0` (Jordan) and `polar_mode = 1` (PE `s = 1.01` on `it < total_iters - 1`) bit-identically, while adding `polar_mode = 2` (`WB_POLAR_MODE_PE_FP16_SAFE`, `s = 1.05` on all steps) and `polar_mode = 3` (`WB_POLAR_MODE_YOU`).
  - `WbPolarStepParams` keeps exact `sizeof == 36` layout across C++20, MSL, and CUDA.
  - Historical locked bundles `exports/cirnomars_v0.1/`–`v0.11/` are NEVER modified.
- **Explicit Out-of-Scope Guardrail:** Do **not** implement QR/Cholesky-based QDWH / Higham (1986) / Higham–Schreiber (1990) in GPU inner loops — stay strictly matmul-only.

---

## 2. Mathematical Invariants

### 2.1 Division-Algebra Gram Newton–Schulz Closure ($\mathbb{D} \in \{\mathbb{R}, \mathbb{C}, \mathbb{H}\}$)
Let $X \in \mathbb{D}^{m \times n}$, $G = \min(m, n)$, $K = \max(m, n)$, $\alpha = K / G \ge 1$, and $R_0 = X X^*$ (wide, $m \le n$) or $R_0 = X^* X$ (tall, $m > n$). Because $R_0^* = R_0$ is Hermitian and all polynomial coefficients $(a_t, b_t, c_t) \in \mathbb{R}^3$ lie in the center of $\mathbb{D}$:
- Every iterate $Z_t = b_t R_{t-1} + c_t R_{t-1}^2$, $Q_t = Q_{t-1} Z_t + a_t Q_{t-1}$ (or $Z_t + a_t I$ at $t=0$ or reset), $(RZ)_t = R_{t-1} Z_t + a_t R_{t-1}$, and $R_t = Z_t (RZ)_t + a_t (RZ)_t$ is **strictly Hermitian** ($M^* = M$), even over non-commutative $\mathbb{H}$!
- Therefore **every** $G \times G$ matrix multiply in Gram Newton–Schulz computes only the upper-triangle tiles (`tx >= ty`) and mirrors the conjugate lower triangle ($M_{ji} = \overline{M_{ij}}$, diagonal imaginary planes `= 0`), cutting $G \times G$ FLOPs by `~50%`.
- At iteration $i \in \text{reset\_indices}$ (default `[2]`, i.e., $t = 3$ in 1-based indexing):
  1. Apply accumulated polynomial: $X \leftarrow Q X$ (wide) or $X \leftarrow X Q$ (tall),
  2. Recompute exact Gram matrix: $R \leftarrow X X^*$ (wide) or $R \leftarrow X^* X$ (tall) (wiping out spurious negative `FP16` Gram eigenvalues $\approx -4 \cdot 10^{-4}$ and eigenvector drift),
  3. Reset $Q \leftarrow I$ (represented implicitly without materializing an identity matrix multiply).
- Skipping $(RZ)_t$ and $R_t$ both on $i = T - 1$ AND on $i + 1 \in \text{reset\_indices}$ gives exact total cost:
  - **Gram-NS (`T = 5`, 1 restart at `i = 2`, `HERK`/`SYRK`-halved):** $3.0\alpha + 7.0$ ($G^3$-units)
  - **Standard-NS (`T = 5`, `HERK`/`SYRK`-halved):** $7.5\alpha + 2.5$ ($G^3$-units)
  - **Standard-NS (`T = 5`, unhalved full GEMM):** $10.0\alpha + 5.0$ ($G^3$-units)
  - Crossover between `HERK`/`SYRK`-halved Gram-NS and Standard-NS is **exactly $\alpha = 1.0$** (`3.0α + 7.0 < 7.5α + 2.5` $\iff \alpha > 1$), and identical for `AOL + PE4` (`3.0α + 5.0 < 6.0α + 2.0` $\iff \alpha > 1$)!

### 2.2 Critical `FP16` Precision & Safety Rules
1. **Never fold $+a_t I$ into $Z_t$ in `FP16`:** Compute $Z_t = b_t R + c_t R^2$ strictly without $+a_t I$; apply $+a_t Q$, $+a_t R$, $+a_t (RZ)$, $+a_t X$ inside **`FP32` accumulation** (`beta = a_t`) before casting outputs to `FP16`. On `i == 0` or `i in reset_indices`, form $Q_t = Z_t + a_t I$ in **`FP32`** via `wb_polar_add_eye_*` without modifying $Z_t$.
2. **`FP16` Polar Express Safety Factor (`s = 1.05`):** Scale $(a_t / s,\; b_t / s^3,\; c_t / s^5)$ across all iterations (`WB_POLAR_MODE_PE_FP16_SAFE = 2`) so `FP16` roundoff pushing $\sigma_{\max}$ to `1.01–1.03` stays safely inside the convergence domain (well below $\sqrt{3}$).
3. **Prefer `FP16` over `BF16` for Polar Iteration:** Normalize $X \leftarrow X / (\|X\|_F + 10^{-7})$ in `FP32` (guaranteeing singular values in $[0, 1]$), then cast to `FP16` (10 mantissa bits vs `BF16`'s 7).

---

## 3. Numbered Requirements

### `P12-REQ-01` — Real Dense `d = 1` (`r`) `SYRK` Upper-Triangle Halving & Fused `mm_add` (`[PROVEN]` — `Exp 017`)
1. Emit full `d = 1` real symmetric Polar kernels on **Metal 4** (`wedderburn_kernels.metal`) and **CUDA** (`wedderburn_cuda.cuh`):
   - `wb_polar_init_r_{f32_f16,f32}` / `wb_cuda_polar_init_r_f32_f16` (with `eps = 1e-7f` normalization in FP32)
   - `wb_polar_aol_scales_r_f32`, `wb_polar_aol_apply_{a,x}_r_{f32,f32_f16}` (and CUDA counterparts)
   - `wb_syrk_r_{m4_fp16,fp32}` / `wb_cuda_syrk_r_{fp32,wmma_f16}` (1D upper-triangle `tx >= ty` symmetric $A = X X^\top$ or $X^\top X$ with register lower-triangle mirror + `p.diag_shift` support, `||A - A^T||_max == 0.0`)
   - `wb_polar_b_r_{m4_fp16,fp32}` / `wb_cuda_polar_b_r_{fp32,wmma_f16}` (upper-triangle fused $B = b_t A + c_t A^2$)
   - `wb_polar_x_r_{m4_fp16,fp32}` / `wb_cuda_polar_x_r_{fp32,wmma_f16}` (fused `mm_add`: $X \leftarrow a_t X + B X$ or $a_t X + X B$, skipping `X_fi` read when `a_t == 0.0f`!)
2. **Verification Gate:** Bitwise symmetry `||A - A^T||_max == 0.0`, `relL2 < 1e-6` (FP32) / `< 1.5e-3` (M4 FP16) vs. FP64 across `(18×24)`, `(24×18)`, `(103×99)`, `(768×768)`, `(3072×3072)`; empirically beats full-GEMM Standard NS on square M5 Pro Metal 4 shapes.

### `P12-REQ-02` — Unified Gram Newton–Schulz Kernels (`d = 1, 2, 4`) with Midpoint Restart & AOL Reuse (`[PROVEN]` — `Exp 017`)
1. Emit **`wb_polar_sym_mm_add_{r,c,h}_{m4_fp16,fp32}`** (Metal 4) and **`wb_cuda_polar_sym_mm_add_{r,c,h}_{fp32,wmma_f16}`** (CUDA):
   - Upper-triangle (`tx >= ty`) $G \times G$ Hermitian/Symmetric product $Y = c_t (P \cdot Q) + b_t C_f$ in FP32 accumulation + exact conjugate mirror + optional `diag_shift`, outputting `(Y_f, Y_h)`.
   - Covers `Z = b_t R + c_t R^2`, `Q = a_t Q + Q Z`, `RZ = a_t R + R Z`, and `R = a_t RZ + Z (RZ)` with zero $+a_t I$ folding into $Z$.
2. Emit **`wb_polar_add_eye_{r,c,h}_{f32_f16,f32}`** (and CUDA `wb_cuda_polar_add_eye_{r,c,h}_f32_f16`):
   - Computes $Q_f = Z_f + a_t I$, $Q_h = \text{half}(Q_f)$ in FP32 without modifying $Z_f$ or $Z_h$.
3. Guard `a_t == 0.0f` inside `wb_polar_x_{r,c,h}_{m4_fp16,fp32}` and `wb_cuda_polar_x_{r,c,h}_{fp32,wmma_f16}` so `X <- Q X` / `X <- X Q` skips reading `X_fi` (immune to `0 * NaN` and saves DRAM bandwidth).
4. Expose exact FP64 CPU reference `wb_cpu::wb_polar_gram_div_fp64` (`d ∈ {1, 2, 4}`, arbitrary `reset_mask`, `aol_precond`, `safety_factor`), automatic dispatch helper `wb_polar_should_use_gram(M, N)` (`max(M, N) > min(M, N)`), and complete CUDA driver `wb_cuda::polar_auto_div_wmma_f16` (supporting rectangular Gram-NS with `reset_mask = (1u << 2)` + AOL $R_0$ reuse, and square `SYRK`/`HERK` Standard NS).
5. **Verification Gate:** Rectangular `2:1`, `4:1`, `8:1` (`W_head`) Gram-NS (`reset=[2]`) matches Standard-NS FP64 reference (`relL2 <= 1e-5` FP32, `<= 4e-3` M4 FP16) for `d = 1, 2, 4` (with and without AOL $R_0$ reuse) and achieves measurable wall-clock speedup on M5 Pro Metal 4 over Standard NS.

### `P12-REQ-03` — `FP16` Safety Factor (`s = 1.05`) & Coefficient Presets (`[PROVEN]` — `Exp 017`)
1. Add `WB_POLAR_MODE_PE_FP16_SAFE = 2` (`s = 1.05` on all iterations matching `Dao-AILab/gram-newton-schulz/coefficients.py`), `WB_POLAR_MODE_YOU = 3`, `WB_POLAR_SAFETY_FP16 = 1.05`, and `wb_get_polar_triple_s(...)` in `wedderburn_abi.h` while keeping `polar_mode = 0, 1` 100% bit-identical to `v0.11`.
2. **Verification Gate:** At boundary scaling $\|X_0\|_2 = 1.01$ and $1.03$, unmodified PE (`s = 1.0`) diverges (`> 1e10` or `NaN/Inf`) while `s = 1.05` (`WB_POLAR_MODE_PE_FP16_SAFE`) converges stably with bounded orthogonality error and zero `NaN/Inf`.

### `P12-REQ-04` — Adversarial `Nakatsukasa & Higham (2012)` Finite-Precision Verification Suite (`[PROVEN]` — `Exp 017`)
1. Build deterministic C++20 / Metal 4 (`tests/test_phase12_v012_gram_ns_metal.mm`) and CUDA host-mock (`tests/test_phase12_v012_gram_ns_cuda.cpp`) suites checking:
   - **Ill-Conditioned Spectra ($\kappa \in \{10, 100, 1000\}$):** Polar orthogonality $\|Q^* Q - I\|_F / \sqrt{G}$, Nakatsukasa–Higham Eq. (2.1a) backward residual $\|A - \hat{U}\hat{H}\|_F / \|A\|_F$, and Condition (4.11) non-shrinkage of $\sigma_{\min}$ relative to $\sigma_{\max}$ across `d = 1, 2, 4`.
   - **Rank-Deficient Matrices (`rank = G/2`, `rank = G/4`):** Directly compare `FP16` Gram-NS **without restart** (`reset = []`) vs. **with midpoint restart** (`reset = [2]`), verifying negative `FP16` Gram eigenvalues are eliminated at $t = 3$ and polar error stays bounded.
   - **Near-Boundary Scaling ($\|X_0\|_2 = 1.01$ & $1.03$):** Verify `s = 1.05` stays safely below the $\sqrt{3}$ instability boundary while `s = 1.0` fails.
   - **Production Shapes:** Square `QuatH` & Real (`768²`, `3072²`, `4608²`) and Rectangular (`2:1`, `4:1`, `W_head` `8:1`) parity + M5 Pro Metal 4 GPU timing tables.

### `P12-REQ-05` — Locked Superset Bundle `exports/cirnomars_v0.12/`, Zero Regressions, & Hygiene (`[PROVEN]` — `Exp 017`)
- Export `exports/cirnomars_v0.12/` (`WB_CONTRACT_VERSION = "v0.12"`, 100% backward-compatible superset of `v0.11`) with SHA-256 `MANIFEST.md` + `SHA256SUMS`.
- All regression suites (`make test`: Phases 0–12), strict sanitizers (`make test-sanitizers`), `-fno-exceptions -fno-rtti` + pure C11, Lean `v4.34.1` certificates, and `./tools/check_clean_release.sh` pass with `0` warnings and `0` failures.
