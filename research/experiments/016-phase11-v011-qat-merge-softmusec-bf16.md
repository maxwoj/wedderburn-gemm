# Experiment 016 — Phase 11 (`v0.11`): In-Pack `NF4`/`NF3` STE QAT, Zero-Alloc NEON `NF4_G32` Multi-Core Merge, `Soft Musec` `HERK` Damping + `F-PE5`, & Native CUDA `BF16` WMMA

- **Date:** `2027-01-01`
- **Status:** **`[PROVEN]`** (Apple M5 Pro Metal 4 + ARM64 NEON + Pure C11 + CUDA `BF16` Host-Mock + Strict Sanitizers) / **`[HYPOTHESIS]`** (Native `nvcc` & physical NVIDIA `B200` `sm_120a` silicon timings)
- **Provenance:**
  - **`[OUR IDEA: wedderburn-gemm]`** — In-pack `NF4_G32` / `NF3_G16` STE QAT inside `QuatH 8M` weight packing (`wb_wbpack_h_8m_*`), Sterbenz-exact `wb_v11_ieee_div` + `precise::fma` rounding fence for `fastMathEnabled=YES` bit-exactness, zero-allocation L1-tiled ARM64 NEON 4-byte-plane `vqtbl1q_u8` `NF4_G32` multi-core merge (`wb_nf4_g32_merge_h_neon`), in-register `diag_shift` inside upper-triangle Hermitian `HERK`, and zero-dependency CUDA/WMMA `BF16` `QuatH 8M` + `Polar Express` (`F-PE5` / `AOL+PE4`).
  - **`[THIRD-PARTY → ADAPTED: wedderburn-gemm]`** — Dettmers et al. (2023) `NF4` (`g=32`) & symmetric Lloyd–Max $\mathcal{N}(0,1)$ `NF3` (`g=16`, FP16 macro + `u8` sub-scales) codebooks; `Soft Musec` spectral clipping $H(M, d) = d\,(M M^* + d^2 I)^{-1/2} M$ (`arXiv:2609.11655`, ICLR 2027); `Polar Express` (`arXiv:2505.16932`, ICLR 2026); Peter Markstein (2000) exact FMA IEEE-754 division.
  - **Hard License Firewall:** 100% clean-room implementation (`MITNC-1.0`) from public specifications only.
- **Specification:** [phase11-v011-qat-merge-softmusec-bf16-spec.md](../specs/phase11-v011-qat-merge-softmusec-bf16-spec.md) (`P11-REQ-01` .. `P11-REQ-06`)
- **Exported Bundle:** [exports/cirnomars_v0.11/MANIFEST.md](../../exports/cirnomars_v0.11/MANIFEST.md) (`WB_CONTRACT_VERSION = "v0.11"`, 100% backward-compatible superset of `v0.9`/`v0.10`)

---

## 1. Hypothesis & Falsification Criteria

Extend `wedderburn-gemm` to `v0.11` delivering all four consumer requests from `CirnoMars` (`Exp 051`, `Exp 053A/B/D`, `Exp 056M`, and `B200` `Exp 030c` prep) with zero regressions across Phases 0–10:
1. **`P11-REQ-01` (In-Pack `NF4_G32` / `NF3_G16` STE QAT):** `wb_wbpack_h_8m_{f32,f32_to_f16}` (Metal 4) and `wb_cuda_wbpack_h_8m_{f32,f32_to_f16,f32_to_bf16}` (CUDA) must match `v0.9` CPU `wb_quantize_nf4_h` / `wb_quantize_nf3_h` dequantized + `8M` `V_hat` to **`max_abs_err = 0.0` in FP32** and **`<= 1 ULP` in FP16/BF16**, with `qat_mode = 0` bit-identical (`0` diffs) to `v0.10` and `0` extra kernel dispatches / `0` extra DRAM passes.
2. **`P11-REQ-02` (Zero-Alloc NEON `NF4_G32` Multi-Core Merge):** `wb_nf4_g32_merge_h_neon` (`0 B` heap alloc, `n_banks ∈ [1, 8]` arbitrary signed weights, optional `preserve_group_rms`) must match scalar FP32 reference with **`0` nibble mismatches** (`fp64_amax_err <= 1e-6`) and synthesize a full `13.50 MiB` `QuatH_D3072` composite bank (`12` slots) in **`~3–5 ms`** on Apple M5 Pro CPU.
3. **`P11-REQ-03` (`Soft Musec` `diag_shift` in `HERK` & `F-PE5`):** `WbPolarStepParams::diag_shift` (default `0.0f`) must apply `+d²I` in-register on `plane == 0 && gr == gc` with **bitwise `||A - A^*||_max == 0.0`**, `relL2 < 1e-6` (FP32) / `< 2e-3` (M4 FP16) vs. FP64, exact $\mathbb{H}$-equivariance `< 1e-13`, and verify `D = 4608` (`1152×1536`, `20×` rank-1 spike) `F-PE5` parity `<= 2e-3`.
4. **`P11-REQ-04` (Native CUDA/WMMA `BF16`):** Complete `BF16` `QuatH 8M` / STABLE / `HERK(+diag_shift)` / `F-PE5` / `AOL+PE4` / QAT pack path compiling cleanly under `-Wall -Wextra -Werror` + `UBSan/BoundsSan` with IEEE-754 RNE `BF16` host-mock parity and **`> 65,504` FP16-overflow immunity** (`0 NaN/Inf`).
5. **`P11-REQ-05` & `P11-REQ-06` (Bundle, Regressions, Sanitizers, C11 ABI & Hygiene):** `make test` (`13/13` suites), `make test-sanitizers` (`11/11` binaries), `./tools/verify_lean_certs.sh` (`8/8` Lean `v4.34.1` theorems), and `./tools/check_clean_release.sh` (`0` PII/path leaks, `10+10` SHA-256 checksums for `v0.9` & `v0.11`) all exit `0`.

---

## 2. Exact Reproduction Commands

```bash
# 1. Regenerate locked v0.11 superset bundle
make generate-v011

# 2. Run Phase 11 suites alone (Apple M5 Pro Metal 4 + ARM64 NEON + CUDA BF16 mock + pure C11)
make test-phase11

# 3. Full cross-phase verification + strict sanitizers + Lean 4 + clean-release hygiene
make test && make test-sanitizers && ./tools/verify_lean_certs.sh && ./tools/check_clean_release.sh
```

---

## 3. Empirical Results (`Apple M5 Pro`, macOS, `Metal 4`, `236` Metal Functions)

### 3.1 Gate 1 (`P11-REQ-01`): Metal 4 In-Pack `NF4_G32` & `NF3_G16` STE QAT (`QuatH 8M`)

| Shape `(Ka × Na)` | Mode | `f32_max_err` vs `v0.9` CPU | `fp64_rel` | `f16_max_ulp` | `v10_bit_diffs` | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(32 × 32)` | `OFF` / `NF4_G32` / `NF3_G16` | **`0.00e+00`** | `2.73e-08` / `3.37e-08` / `3.82e-08` | **`0`** | **`0`** | **PASS** |
| `(45 × 51)` *(unaligned)* | `OFF` / `NF4_G32` / `NF3_G16` | **`0.00e+00`** | `2.77e-08` / `3.30e-08` / `4.16e-08` | **`0`** | **`0`** | **PASS** |
| `(64 × 96)` | `OFF` / `NF4_G32` / `NF3_G16` | **`0.00e+00`** | `2.76e-08` / `3.39e-08` / `4.26e-08` | **`0`** | **`0`** | **PASS** |
| `(768 × 768)` | `OFF` / `NF4_G32` / `NF3_G16` | **`0.00e+00`** | `2.75e-08` / `3.39e-08` / `5.11e-08` | **`0`** | **`0`** | **PASS** |
| `(768 × 1536)` *(`4.72M` wts)* | `OFF` / `NF4_G32` / `NF3_G16` | **`0.00e+00`** | `2.76e-08` / `3.39e-08` / `5.10e-08` | **`0`** | **`0`** | **PASS** |

- **Apple M5 Pro GPU Timing on `D = 3072` `(768 × 1536)` (`wb_wbpack_h_8m_f32_to_f16`, `0` extra dispatches, `0` extra DRAM passes):**
  - `WB_QAT_OFF`: **`0.147 ms`** (`0.147–0.162 ms`)
  - `WB_QAT_NF4_G32`: **`0.289 ms`** (`0.289–0.366 ms`, `+0.14 ms` in-register QAT overhead)
  - `WB_QAT_NF3_G16`: **`0.571 ms`** (`0.571–0.584 ms`, cooperative 4-threadgroup macro-scale + in-register `u8` sub-scale QAT)

### 3.2 Gate 2 (`P11-REQ-02`): Zero-Allocation L1-Tiled ARM64 NEON `NF4_G32` `QuatH` Multi-Core Merge

| Test Case | `n_banks` | Weights / Mode | `nib_diffs` vs FP32 | `scale_err` | `fp64_amax_err` | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `unaligned_convex2` `(45×51)` | `2` | `[0.5, 0.5]`, `rms=false` | **`0`** | `0.00e+00` | `8.68e-08` | **PASS** |
| `unaligned_convex2_rms` `(45×51)` | `2` | `[0.5, 0.5]`, `rms=true` | **`0`** | `4.77e-07` | `3.20e-07` | **PASS** |
| `task_arith3_signed` `(45×51)` | `3` | `[1 - α - β, α, β]`, `rms=false` | **`0`** | `0.00e+00` | `1.96e-07` | **PASS** |
| `task_arith3_signed_rms` `(45×51)` | `3` | `[1 - α - β, α, β]`, `rms=true` | **`0`** | `7.15e-07` | `3.66e-07` | **PASS** |
| `convex4` `(64×64)` | `4` | 4-bank convex | **`0`** | `0.00e+00` | `9.40e-08` | **PASS** |
| `signed8_rms` `(64×64)` | `8` | 8-bank signed + `rms=true` | **`0`** | `5.96e-07` | `3.88e-07` | **PASS** |
| `ortho_rms_preserve` | `2` | orthogonal banks | `amax: 0.5000 → 0.7071` *(exact `1/√2`)* | — | — | **PASS** |

- **Apple M5 Pro CPU Latency — Full `13.50 MiB` `QuatH_D3072` Composite Bank (`12` projection slots, `0 B` heap allocation):**
  - `n_banks = 2` convex: **`3.24–3.71 ms`**
  - `n_banks = 3` signed task-arithmetic (`W_0 + α(W_A - W_0) + β(W_B - W_0)`): **`3.62–3.82 ms`**
  - `n_banks = 2` + `preserve_group_rms = true`: **`4.72–5.11 ms`**

### 3.3 Gate 3 (`P11-REQ-03`): `Soft Musec` `diag_shift` (`+d²I`) in `HERK` & `D = 4608` `20×` Spike `F-PE5`

| Test Case | `diag_shift` | `fp32 relL2` | `m4_f16 relL2` | `||A - A^*||_max` | Notes | Status |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `HERK d=4` `(18×24)` wide | `0.00` / `0.25` | `1.34e-07` / `1.27e-07` | `1.92e-04` / `1.76e-04` | **`0.0e+00`** | Bitwise Hermitian | **PASS** |
| `HERK d=4` `(24×18)` tall | `0.25` | `1.35e-07` | `1.89e-04` | **`0.0e+00`** | Bitwise Hermitian | **PASS** |
| `HERK d=4` `(103×99)` unaligned | `0.36` | `2.72e-07` | `2.04e-04` | **`0.0e+00`** | Unaligned edge tile | **PASS** |
| `HERK d=2` `(18×24)` & `(24×18)` | `0.25` | `9.92e-08` / `8.92e-08` | `1.99e-04` / `1.91e-04` | **`0.0e+00`** | Complex / Spinor `C` | **PASS** |
| `SoftMusec FP64` `(16×24, 20× spike)` | `d²` | `identity = 1.18e-03` | — | **`H-equiv = 2.27e-15`** | Exact `C4-POLAR` closure | **PASS** |
| `D=4608` `(1152×1536, 20× spike)` `HERK` | `0.25` | — | `f16_vs_f32 = 3.79e-07` | **`0.0e+00`** | Wide-`D` spike damping | **PASS** |
| `D=4608` `(1152×1536, 20× spike)` `F-PE5` | `0.00` | `208.88 ms` | `40.28 ms` (`5.19×`), `f16_vs_f32 = 8.88e-04` | `diag[0..63] = [0.9911, 1.0100]` | Matches `CirnoMars Exp 053D` | **PASS** |

### 3.4 Gate 4 (`P11-REQ-04`): Native CUDA/WMMA `BF16` Host-Mock (`-Werror` + `UBSan/BoundsSan`)

| Gate | Shape | Metric | Status |
| :--- | :---: | :--- | :---: |
| `wb_cuda_wbpack_h_8m_{f32,f16,bf16}` (`mode = 0, 1, 2`) | `(45×51)` | **`f32_max_err = 0.00e+00`**, `f16_diff = 0`, `bf16_diff = 0`, `fp64_rel <= 4.28e-08` | **PASS** |
| `QuatH 8M BF16` `fwd` / `bwd_dA` / `bwd_dB` | `(19×23×17)` | `fwd = 3.34e-03`, `bwd_dA = 3.28e-03`, `bwd_dB = 3.28e-03` | **PASS** |
| **`BF16 > 65,504` Overflow Immunity** (`scale = 1e5`, out `~1e10`) | `(19×23×17)` | **`relL2 = 2.44e-03` (`0 NaN/Inf`)** *(FP16 overflows to `Inf`)* | **PASS** |
| `CUDA HERK(diag_shift = 0.25)` | `(18×24)` | `fp32 = 1.64e-07`, `f16 = 1.87e-04`, `bf16 = 1.65e-03`, **`asym = 0.0`** | **PASS** |
| `CUDA BF16 F-PE5` & `AOL+PE4` vs FP64 | `(18×24)` | `F-PE5 = 2.15e-02`, `AOL+PE4 = 2.40e-02` | **PASS** |
| Pure C11 (`-std=c11`, `-fno-exceptions -fno-rtti`) | — | `wb_c_diagnose_support("bf16")` + `wb_c_nf4_g32_merge_h` | **PASS** |

### 3.5 Full Cross-Phase Regression, Sanitizer, Lean 4, & Hygiene Gates

- `make test`: **`13/13` suites PASS** (`0` warnings, `0` failures).
- `make test-sanitizers`: **`11/11` sanitizer binaries PASS** (`-fsanitize=undefined,bounds -fno-sanitize-recover=all -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG` + `MallocGuardEdges=1 MallocScribble=1`).
- `./tools/verify_lean_certs.sh`: **`8/8` Lean `v4.34.1` theorems PASS** (`0 sorryAx`, `0 Classical.choice`, `0 ofReduceBool`).
- `./tools/check_clean_release.sh`: **`0` PII / `0` path leaks**, `10/10` SHA-256 checksums verified in `exports/cirnomars_v0.9/MANIFEST.md` AND `10/10` SHA-256 checksums verified in `exports/cirnomars_v0.11/MANIFEST.md`.

---

## 4. Bugs Caught & Fixed During Development

1. **Metal Default `fastMathEnabled = YES` Breaking Bit-Exact `NF3_G16` QAT (1-ULP Division & FMA Contraction):**
   - Under Metal's default `fastMathEnabled = YES`, both `/` and `precise::divide(a, b)` emitted approximate reciprocals causing 1-ULP drift on `float(sub) / 255.0f` and `1.0f / gs`, and FP-contract fused `w * inv_sc - cb[i]` into `fma(w, inv_sc, -cb[i])` causing a 1-in-4.72M bin flip at `(k=681, n=1365)` (`v = 0.487910509` vs midpoint `0.487910500`).
   - **Fix:** Added a 2-step Markstein `precise::fma` IEEE-754 RNE division with Sterbenz exact residual correction (`wb_v11_ieee_div`) plus a non-contractable rounding fence `const float v = precise::fma(w, inv_sc, 0.0f);`, achieving **`0.00e+00` FP32 error and `0` ULP FP16 error across all `4.72M` weights** even with `fastMathEnabled = YES`.
2. **CUDA QAT `-0.0f` Sign Bit on All-Zero Groups:**
   - Multiplying `gsc = 0.0f` by `cb[0] = -1.0f` produced `-0.0f` (`0x8000` in FP16) while CPU returned `+0.0f`. Guarded with `(gsc > 0.0f) ? (gsc * cb[code]) : 0.0f` → `0` bit diffs in FP32, FP16, and BF16.
3. **Backward Compatibility with Pre-`v0.11` CUDA Host Mocks:**
   - Older regression suites (`test_phase5b_cuda_codegen.cpp`, `test_torture_suite.cpp`) compile freshly generated `wedderburn_cuda.cuh` with `WB_CUDA_HOST_MOCK 1` without defining `__nv_bfloat16` or `__device__`. Guarded `BF16` kernels with `WB_HAS_CUDA_BF16` and annotated CUDA QAT device helpers with `WB_CU_HD` (matching `v0.9`'s `NVFP4` convention) so all `13/13` suites build cleanly under `-Werror`.

---

## 5. Mandatory Adversarial / Hostile Review (`AGENTS.md §6`)

### 5.1 Metric & Evaluation Confounds
- **CUDA `BF16` Is Host-Mock Verified, Not Physical Silicon Yet:** All CUDA `BF16` WMMA / `HERK` / `F-PE5` / `QAT` results were executed on our IEEE-754 RNE software-emulated CUDA host mock on macOS because no physical NVIDIA GPU is attached locally. While the host mock executes the exact generated `wedderburn_cuda.cuh` kernel bodies with real `std::barrier` thread-block synchronization and `UBSan/BoundsSan`, **native `nvcc` compilation, PTX register pressure, and `B200` (`sm_120a`) wall-clock throughput remain `[HYPOTHESIS]`** until executed in `CirnoMars Exp 030c`.
- **Single-Run Timing Variance on Apple M5 Pro:** Across back-to-back runs, `D = 4608` `F-PE5` M4 FP16 ranged from `34.66 ms` to `57.35 ms` (`40.28 ms` in the final full-suite run) and `QuatH_D3072` `n_banks = 2` merge ranged from `3.24 ms` to `3.71 ms` (`4.72–5.11 ms` with `+rms`) due to macOS thermal/DVFS state during a 4-minute full regression run. We report the observed ranges honestly rather than cherry-picking only the minimum.

### 5.2 Baseline Fairness & Capacity Parity
- **In-Pack QAT Overhead Is Non-Zero:** On `D = 3072` `(768 × 1536)`, `wb_wbpack_h_8m_f32_to_f16` takes `0.147 ms` (`OFF`), `0.289 ms` (`NF4_G32`, `1.97×`), and `0.571 ms` (`NF3_G16`, `3.88×`). The extra `0.14–0.42 ms` comes from per-group absmax + exact `wb_v11_ieee_div` + nearest-codebook search (and for `NF3_G16`, reading the column once for the FP16 macro scale and once per `g=16` group from L1/L2). In a `CirnoMars` `D = 3072` training step (~`650–800 ms` total across `8` projections), `NF3_G16` QAT across all `8` projections adds `~2–4 ms` (`< 0.6%` of step time) — negligible compared to a separate DRAM round-trip, but **not literally `0.00 ms`**.
- **CUDA `BF16` Polar Express Accuracy Floor (`2.15e-02` vs `FP16` `~2e-03`):** `BF16` has only `7` mantissa bits (`eps ≈ 7.8e-03`) vs. `FP16`'s `10` mantissa bits (`eps ≈ 9.8e-04`). Consequently, `5`-step `Polar Express` in `BF16` naturally exhibits `~2.15e-02` `relL2` vs. FP64 (`~8×` coarser than `FP16` on well-scaled inputs), trading mantissa precision for **`3.4e38` exponent headroom** (`FP16` overflows above `65,504`). Consumers should use `FP16` Polar Express when norms are strictly normalized (`||X||_2 <= 1`, where `Exp 053D` proved `FP16` matches `FP32` to `8.88e-04`) and reserve `BF16` for forward/backward activations or unscaled wide-`D` tensors where exponent overflow is the dominant risk.

### 5.3 Hidden Crutches & Buried-Logic Audit
- **Zero Hidden Buffers or Fallbacks:** `wb_nf4_g32_merge_h_neon` performs `0` heap allocations (every 32-element group lives strictly in 8 NEON `float32x4_t` registers + stack); `wb_wbpack_h_8m_*` performs `0` extra kernel dispatches and `0` intermediate DRAM buffers; `wb_herk_*` adds `p.diag_shift` strictly in-register on `plane == 0 && gr == gc`.

### 5.4 Stability, Boundary & Extrapolation Stress Tests
- **`preserve_group_rms` With Signed Task-Arithmetic Weights:** When `weights = [1 - α - β, α, β]` contains negative coefficients and banks cancel nearly completely (`rms_m <= 1e-12`), our guard skips rescaling cleanly (preventing `0/0` `NaN`). However, for partially cancelling signed deltas, `rms_tgt = (∑ |w_b| rms_b) / (∑ |w_b|)` scales the residual up to the average bank magnitude — which is desired for convex/orthogonal bank merges (`0.5 → 0.7071`), but for task-vector arithmetic (`W_0 + 0.1(W_A - W_0)`) callers should keep the default `preserve_group_rms = false` so small deltas are not inflated.
- **`Soft Musec` `diag_shift` vs. Full Coupled Operator:** Adding `+d²I` inside `wb_herk_*` gives the exact shifted Gram matrix $A = M M^* + d^2 I$ in `0` extra dispatches. However, running standard `Polar Express` on $M$ with a shifted Gram matrix is *not* identically $H(M, d) = d\,(M M^* + d^2 I)^{-1/2} M$ unless the caller either applies the coupled Newton–Schulz inverse-square-root recurrence (implemented in `wb_soft_musec_h_fp64`) or feeds the augmented block `[M, d·I]` / coupled `(Y, Z)` step. Both `wb_herk_*(diag_shift)` (for fused Gram assembly) and `wb_soft_musec_{h,c}_fp64` (exact coupled oracle) are documented clearly to prevent misuse.
- **`wb_v11_ieee_div` Domain:** The 2-step Markstein FMA refinement assumes normal positive denominators (`sc > 0`); subnormal FP16 scales (`< 6.1e-5`) are handled safely via exact FP16 round-trip, and `sc == 0` is explicitly branched before division.

### 5.5 Occam / Simplest-Explanation Test
- **Why did `wb_nf4_g32_merge_h_neon` hit `3.24–3.71 ms` on `13.50 MiB` (`n_banks = 2`)?** Pure memory bandwidth + zero DRAM amplification: reading `2 × 13.50 MiB` + writing `13.50 MiB` = `40.5 MiB` at `~11–12 GB/s` per-group NEON decode/requant throughput across GCD cores (`40.5 MiB / 0.0035 s ≈ 11.6 GB/s`), avoiding `~108 MiB` of intermediate FP32 unpacking and re-allocation that a naive dequant→merge→requant pipeline would pay.
- **Why did `NF3_G16` QAT take `0.571 ms` vs `0.289 ms` for `NF4_G32`?** `NF3_G16` requires a column-wide FP16 macro scale across all `Ka = 768` rows before computing per-`g=16` `u8` sub-scales (`2` column scans + `threadgroup_barrier`), whereas `NF4_G32` is strictly local to each independent `32`-row group (`1` local scan, `0` barriers).
