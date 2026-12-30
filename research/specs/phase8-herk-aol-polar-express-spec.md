# Phase 8 Specification — `v0.8`: Native Hermitian `HERK`/`HERSQ`, Fused `AOL_QuatH`/`AOL_C`, Fused In-Register `Polar Express` (`Metal 4` & `CUDA`)

- **Spec Version:** `v1.0` (`2026-12-30`)
- **Target Consumer Bundle:** `exports/cirnomars_v0.8/` (`WB_CONTRACT_VERSION "v0.8"`, 100% backward-compatible superset of `v0.7`)
- **Provenance:**
  - **`[THIRD-PARTY -> ADAPTED: wedderburn-gemm]`**
    - Amsel et al., *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm* (`arXiv:2505.16932`, ICLR 2026) — exact minimax quintic schedule `kPolarExpressRaw[7]` with `1.01` low-precision safety factor and `CirnoMars Exp 046` tail-alignment for `T < 5`.
    - `Turbo-Muon` AOL preconditioning (`arXiv:2512.04632`) + `CirnoMars Exp 046` exact division-algebra quaternion/complex adaptation `AOL_QuatH` / `AOL_C`.
  - **`[OUR IDEA: wedderburn-gemm]`**
    - Exact 1D triangular-tile (`tx >= ty`) Hermitian Gram (`HERK`) and Hermitian Square (`HERSQ`) kernels with in-kernel conjugate lower-triangle mirroring (`||A - A^*||_max == 0.0` exact bitwise symmetry, `0` wasted lower-triangle threadgroups, `~46–48%` Gram FLOP cut).
    - Single-dispatch in-register fused `Polar Express` step kernels (`wb_polar_b_{h,c}` upper-triangle `b_t A + c_t A^2 -> B_h` and `wb_polar_x_{h,c}` `a_t X + B X -> (X_f, X_h)`) eliminating `A2`, `M`, `Xn` DRAM writes, `axpby`, and `cast16` dispatches (`8 -> 3` dispatches/iter).
    - Matching portable zero-dependency CUDA/WMMA kernels (`wb_cuda_herk_*`, `wb_cuda_hersq_*`, `wb_cuda_polar_aol_*`, `wb_cuda_polar_{b,x}_*`) sharing the exact `WbPolarStepParams` ABI for `B200` (`Exp 030c`).

---

## Shared ABI Contract (`wedderburn_abi.h`)

```cpp
struct WbPolarStepParams {
  uint32_t M;      // output rows (G for HERK/HERSQ/polar_b; Ka for polar_x)
  uint32_t N;      // output cols (G for HERK/HERSQ/polar_b; Na for polar_x)
  uint32_t K;      // reduction dim (Na for wide HERK, Ka for tall HERK; G for HERSQ/polar_b/polar_x)
  uint32_t tall;   // 0 = wide (Ka <= Na, A = X X*, X_next = a X + B X); 1 = tall (Ka > Na, A = X* X, X_next = a X + X B)
  float    a_t;    // linear coeff a_t
  float    b_t;    // quadratic coeff b_t
  float    c_t;    // quartic coeff c_t
  float    safety; // AOL safety divisor (default 1.01f) or eps_ns
};
```

- **Layout:** Component-Major SoA planes `[p * R * C + r * C + c]` (`p ∈ {0..3}` for `H`, `p ∈ {0..1}` for `C`).
- **Conjugate Mirror Invariant:** For Hermitian $A \in \mathcal{A}^{G \times G}$, $(A)_{0, j, i} = (A)_{0, i, j}$, $(A)_{p, j, i} = -(A)_{p, i, j}$ ($p \ge 1$), and $(A)_{p, i, i} = 0$ ($p \ge 1$).

---

## Numbered Requirements

| ID | Requirement | Verification Gate | Status |
| :---: | :--- | :--- | :---: |
| **`P8-REQ-01`** | **Native Hermitian Upper-Triangle `HERK` & `HERSQ` (`wb_herk_{h,c}_{m4_fp16,fp32}`, `wb_hersq_{h,c}_{m4_fp16,fp32}`):** Compute $A = X X^*$ (`tall=0`) or $A = X^* X$ (`tall=1`) and Hermitian $A^2 = A \cdot A$ evaluating **only upper-triangle tiles** (`tx >= ty`, 1D triangular dispatch `nt*(nt+1)/2`) and mirroring the strictly conjugate lower triangle on store (forcing exact `0` on diagonal imaginary planes). `m4_fp16` `HERK` outputs both FP32 `A_f` and FP16 `A_h` in 1 dispatch. | Exact bitwise `||A - A^*||_max == 0.0` on `A_f`, `A_h`, `A2_f` across `(12,18)`, `(18,12)`, `(103,99)`, `(192,192)`, `(768,768)`, `(768,1536)` for `H` & `C` ([Exp 013](../experiments/013-phase8-v08-herk-aol-polar-express.md)). | **`[PROVEN]`** |
| **`P8-REQ-02`** | **Fused `AOL_QuatH` & `AOL_C` Preconditioner (`wb_polar_aol_scales_{h,c}_f32`, `wb_polar_aol_apply_a_{h,c}_{f32,f32_f16}`, `wb_polar_aol_apply_x_{h,c}_{f32,f32_f16}`):** Compute exact Gershgorin row scaling $s_i = (\sum_j |(A_0)_{ij}|_{\mathcal{A}})^{-1/2} / \text{safety}$ (`safety = 1.01`, `0` if $r_i \le 10^{-12}$), scale $A_1 = \mathrm{diag}(s) A_0 \mathrm{diag}(s)$ and $X_1 = \mathrm{diag}(s) X_0$ (wide) / $X_0 \mathrm{diag}(s)$ (tall), writing both FP32 and FP16 outputs with zero extra GEMMs. | `||X_1||_2 = 0.8496–0.9038 <= 1/1.01`; equivariance `7.22e-16`–`1.39e-15` (FP64) / `< 1e-5` (FP32); Lemma 1 `Re tr(U^* M) = +67..+93 > 0`; zero/underflow finite `0.0` ([Exp 013](../experiments/013-phase8-v08-herk-aol-polar-express.md)). | **`[PROVEN]`** |
| **`P8-REQ-03`** | **Fused In-Register Parameterized `Polar Express` Step (`wb_polar_b_{h,c}_{m4_fp16,fp32}`, `wb_polar_x_{h,c}_{m4_fp16,fp32}`):** `polar_b` computes upper-triangle $A^2$ in cooperative registers, fuses $B = b_t A + c_t A^2$, and stores Hermitian-mirrored FP16 `B_h` (or FP32 `B_f`); `polar_x` computes $B X$ (wide) or $X B$ (tall), fuses $X_{\text{next}} = a_t X + (B X)$, and stores both FP32 `X_fo` and FP16 `X_ho` in 1 dispatch. Accepts arbitrary `(a_t, b_t, c_t)` (`Polar Express T=5`, tail-aligned `AOL + PE4`, `Jordan5`). | `AOL+PE4` `FP32 relL2 = 1.45e-06..2.56e-06`, **`M4 FP16 relL2 = 1.43e-03..2.98e-03 <= 3.5e-3`** across all 10 `H`/`C` shapes (`NaN`-poisoned buffers) ([Exp 013](../experiments/013-phase8-v08-herk-aol-polar-express.md)). | **`[PROVEN]`** |
| **`P8-REQ-04`** | **Apple M5 Pro `D = 3072` & `D = 768` Flagship Roofline Target:** Measure `GPUStartTime..GPUEndTime` across all 5 `D = 3072` shapes `(768,768)`, `(768,1024)`, `(1024,768)`, `(768,1536)`, `(1536,768)` and `D = 768` shapes `(192,192)..(384,192)` comparing `v0.7` baseline (`Jordan5` & `PE5` full-square 8-dispatch/iter) vs `v0.8` (`HERK + Fused PE5` and `HERK + AOL + Fused PE4`). | `D = 3072` 8-slot sum: **`2.03×`** (`F-PE5`: `248.9 → 122.4 ms`) and **`2.36×`** (`AOL+PE4`: `231.4 → 98.1 ms`, `2.54×` vs `v0.7 PE5`); `D = 768`: **`2.03×`** (`5.34 → 2.64 ms`) ([Exp 013](../experiments/013-phase8-v08-herk-aol-polar-express.md)). | **`[PROVEN]`** |
| **`P8-REQ-05`** | **Portable CUDA/PTX `v0.8` Polar Backend (`wedderburn_cuda.cuh` + `wedderburn_cuda_cublas.cuh`):** Emit matching zero-dependency CUDA `wb_cuda_herk_{h,c}_{fp32,wmma_f16}`, `wb_cuda_hersq_*`, `wb_cuda_polar_aol_*`, `wb_cuda_polar_{b,x}_{h,c}_{fp32,wmma_f16}` + `wb_cuda::polar_express_{h,c}_*` host/device driver sharing exact `WbPolarStepParams` ABI. | `6/6` CUDA/WMMA `-Wall -Wextra -Werror` + `UBSan/BoundsSan` gates PASS (`Herm = 0.0`, `fp32 ≤ 2.37e-06`, `wmma_f16 = 1.90e-03..3.35e-03`); real `B200` timing stays `[HYPOTHESIS]` ([Exp 013](../experiments/013-phase8-v08-herk-aol-polar-express.md)). | **`[PROVEN]` (Mock) / `[HYPOTHESIS]` (`B200`)** |
| **`P8-REQ-06`** | **Zero-Regression, Sanitizer Gate & Locked `exports/cirnomars_v0.8/` Delivery:** 100% ABI compatibility with `v0.7` (`Hyb8M`, NEON `W8A8 SDOT`, 9-algebra catalog), all existing test suites + `test-phase8` + `test-sanitizers` pass with `0` warnings and `0` failures, locked `v0.1`–`v0.7` untouched, and `exports/cirnomars_v0.8/` exported with SHA-256 `MANIFEST.md` and M5 Pro GPU timings. | All `9` regression suites + `test-phase8` + `5/5` sanitizer suites exit `0`; locked `v0.1`–`v0.7` untouched; [exports/cirnomars_v0.8/MANIFEST.md](../../exports/cirnomars_v0.8/MANIFEST.md) verified ([Exp 013](../experiments/013-phase8-v08-herk-aol-polar-express.md)). | **`[PROVEN]`** |
