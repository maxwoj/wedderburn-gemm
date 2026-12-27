# `wedderburn-gemm` → `CirnoMars` Export Bundle Manifest (`v0.1` MVP)

- **Contract Version:** `v0.1` (`../MARS/research/specs/wedderburn-gemm-contract.md`)
- **Export Date:** `2026-12-27`
- **Compiler Base Commit:** `8d50afb` *(+ Phase 0 & Phase 2 source tree verified via `make test-phase0 generate test-phase2`)*
- **Included Algebras:**
  - **`P0 (MVP)` Quaternions $\mathbb{H}$ (`n=4`):** `STABLE 16M` (`fp32`, `sg_fp16`, `m4_fp16`) + `MIN_MUL 8M` Howell–Lafon (`fp32_minmul`, `m4_fp16_minmul`) + ARM64 NEON `M=1` (`FP32` & `INT8`) + golden FP64 oracle (`fwd`, `bwd_dA`, `bwd_dB`)
  - **`P2 (Sanity)` Complex $\mathbb{C}$ (`n=2`):** `STABLE 4M` (`fp32`, `sg_fp16`, `m4_fp16`) + `MIN_MUL 3M` (`fp32_minmul`, `m4_fp16_minmul`) + ARM64 NEON `M=1` (`FP32` & `INT8`) + golden FP64 oracle (`fwd`, `bwd_dA`, `bwd_dB`)
- **Experiment Evidence:** `research/experiments/001-phase0-fp64-wedderburn.md` (`[PROVEN]`) & `research/experiments/002-phase2-metal-neon-mvp.md` (`[PROVEN]` on `C5` parity & `4×` weight compression / `≤ 2%` DRAM BW; `C6` `≥ 2.0×` FP16 wall-time target requires `Cl(3,0)` `P1` on M5 Pro's `111 FLOP/B` Metal 4 ridge)

---

## 1. Exported Files & SHA-256 Checksums

Verify before importing into `CirnoMars/prototypes/phase5/generated_wb/` via `shasum -a 256 wedderburn_*`:

| File | Role | SHA-256 |
| :--- | :--- | :--- |
| `wedderburn_abi.h` | Shared C++20 / MSL `WbGemmParams` (`M, N, K, alpha, beta`) + grid helpers | `34a62255859c07a940be24c09766cabf2bdf23068c77e7f8257901596c243632` |
| `wedderburn_cpu.h` | Zero-dependency FP64 reference (`fwd`, `bwd_dA`, `bwd_dB`) + ARM64 NEON `M=1` (`FP32`, `INT8`) & chunk GEMM | `ad16f8bb588077379678acfed64a5d5d19873c92897e22fdc6dfe6c14c1542f9` |
| `wedderburn_kernels.metal` | Standalone MSL 3.1/4.0 shaders (`fp32`, `sg_fp16`, `m4_fp16`, + 3-stage `minmul` `3M`/`8M`) | `9c2a55010a1b2807df22b0c2314397ae4eef26455c60208e0bfc7d21df277f21` |

---

## 2. Verified `C5` Numerical Gates (`0` Failures on Apple M5 Pro)

All tests executed on unaligned torture shape `(M=103, K=99, N=19)` (plus `M=1` unaligned `K=337, N=199` on CPU NEON) with both `(alpha=1.0, beta=0.0)` and `(alpha=0.73, beta=1.0)`:

| Algebra | Backend | `fwd` Rel Err | `bwd_dA` Rel Err | `bwd_dB` Rel Err | `beta=1` Rel Err | Adjoint Dot Rel | GPU FD Rel | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbb{C}$** | `CPU NEON FP32 / INT8` | `4.59e-07` / `3.88e-07` | — | — | `4.17e-07` | — | — | **`PASS`** (`< 1e-6`) |
| **$\mathbb{H}$** | `CPU NEON FP32 / INT8` | `3.74e-07` / `3.26e-07` | — | — | `3.64e-07` | — | — | **`PASS`** (`< 1e-6`) |
| **$\mathbb{C}$** | `Metal fp32` (`4M`) | `3.89e-07` | `1.60e-07` | `4.93e-07` | `3.32e-07` | `5.45e-08` | `2.44e-05` | **`PASS`** |
| **$\mathbb{C}$** | `Metal fp32_minmul` (`3M`) | `3.77e-07` | `2.08e-07` | `4.13e-07` | `3.87e-07` | `6.72e-07` | `1.51e-05` | **`PASS`** |
| **$\mathbb{C}$** | `Metal sg_fp16` (`4M`) | `2.23e-04` | `2.60e-04` | `2.63e-04` | `2.07e-04` | `7.85e-07` | `2.49e-04` | **`PASS`** |
| **$\mathbb{C}$** | `Metal m4_fp16` (`4M`, Higham-safe) | `2.23e-04` | `2.60e-04` | `2.63e-04` | `2.07e-04` | `1.34e-07` | `1.59e-03` | **`PASS`** |
| **$\mathbb{C}$** | `Metal m4_fp16_minmul` (`3M`) | `4.32e-04` | `4.12e-04` | `3.80e-04` | `4.01e-04` | `7.46e-04` | `9.42e-04` | **`PASS`** |
| **$\mathbb{H}$** | `Metal fp32` (`16M`) | `6.19e-07` | `2.49e-07` | `7.03e-07` | `6.64e-07` | `1.51e-07` | `3.08e-05` | **`PASS`** |
| **$\mathbb{H}$** | `Metal fp32_minmul` (`8M`) | `3.74e-07` | `2.07e-07` | `3.64e-07` | `4.07e-07` | `6.02e-08` | `4.91e-05` | **`PASS`** |
| **$\mathbb{H}$** | `Metal sg_fp16` (`16M`) | `2.47e-04` | `2.61e-04` | `2.78e-04` | `2.58e-04` | `4.19e-07` | `1.95e-03` | **`PASS`** |
| **$\mathbb{H}$** | `Metal m4_fp16` (`16M`, Higham-safe) | `2.47e-04` | `2.61e-04` | `2.78e-04` | `2.58e-04` | `1.70e-07` | `9.77e-04` | **`PASS`** |
| **$\mathbb{H}$** | `Metal m4_fp16_minmul` (`8M`) | `4.88e-04` | `6.37e-04` | `4.82e-04` | `5.09e-04` | `3.52e-04` | `4.40e-03` | **`PASS`** |

---

## 3. Recommended `CirnoMars Exp 020a` Usage Notes

- **Training FP16→FP32 on M5 Pro:** Use **`wb_gemm_{fwd,bwd_dA,bwd_dB}_h_m4_fp16`** (`STABLE 16M`, `grid = (ceil(N/64), ceil(M/64), 4)`, `tg = (128, 1, 1)`). Zero workspace buffers, Higham-safe (`imagRel = 3.61e-4` even under `10^4` component skew vs. `0.953` for `8M`), `4×` smaller weights (`0.86 MB` vs `3.45 MB` at `D=1344`), `0.3%–2.6%` Weight DRAM BW, up to **`29.47 TFLOP/s` (`97% ALU`)**.
- **Training/Verification FP32 on M5 Pro:** Use **`fp32_minmul` (`8M` Howell–Lafon)** via `wb_prep_{U,V,W}_h_f32` + `wb_batch_gemm_{nn,nt,tn}_f32` (`grid.z = 8`) + `wb_recombine_{W,U,V}_h_f32` for **`1.20×–1.85×` speedup** over Dense Metal 4 FP32 (`8.17–10.23 TFLOP/s` effective FP32).
- **`MP-2S` `PolarNS5` on Quaternion Weights:** Per `Exp 001` (`C4-POLAR [PROVEN]`), run 5-step quintic `PolarNS5` directly on the `[4, K_a, N_a]` SoA tensor using `wb_gemm_fwd_h_*` + quaternion conjugate transpose $B^\dagger$ (`(q0, -q1, -q2, -q3)^T`), with global scale `inv_f = 1 / (2 * ||B||_F + 1e-7)`. Exact algebraic closure (`< 6.11e-16`), `4×–8×` FLOP cut!
