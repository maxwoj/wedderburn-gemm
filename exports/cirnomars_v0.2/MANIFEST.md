# `wedderburn-gemm` → `CirnoMars` Export Bundle Manifest (`v0.2` Full 4-Algebra Release)

- **Contract Version:** `v0.2` (backward-compatible superset of `../MARS/research/specs/wedderburn-gemm-contract.md` `v0.1`)
- **Export Date:** `2026-12-27`
- **Generator:** `./build/wb_compile exports/cirnomars_v0.2 --all` (zero hand-coded algebra cases; Stage 0 → Stage 4 from raw structure constants $T_{ijk}$)
- **Included Algebras (All 4 Contract `C1` Targets):**
  - **`P2` Complex $\mathbb{C}$ (`d=2`, direct leaf):** `STABLE 4M` (`fp32`, `sg_fp16`, `m4_fp16`) + `MIN_MUL 3M` (`fp32_minmul`, `m4_fp16_minmul`) + Multi-Core ARM64 NEON (`M=1` FP32/INT8 & GEMM) + FP64 oracle (`fwd`, `bwd_dA`, `bwd_dB`)
  - **`P0` Quaternions $\mathbb{H}$ (`d=4`, direct leaf):** `STABLE 16M` (`fp32`, `sg_fp16`, `m4_fp16`) + `MIN_MUL 8M` Howell–Lafon (`fp32_minmul`, `m4_fp16_minmul`) + Multi-Core ARM64 NEON (`M=1` FP32/INT8 & GEMM) + FP64 oracle (`fwd`, `bwd_dA`, `bwd_dB`)
  - **`P1` Clifford $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$ (`d=8`, packed Block-Wedderburn, $62.5\%$ sparse $F$, $24/64$ nnz):** `STABLE 32M` (`2.00×` Higham-safe cut) + `MIN_MUL 24M` (`2.67×` cut) + coalesced `half2`/`float2` pack/unpack + Multi-Core ARM64 NEON + FP64 oracle (`fwd`, `bwd_dA`, `bwd_dB`) — **unblocks `CirnoMars Exp 020b`** (`8×` weight cut!)
  - **`P3` Dihedral $\mathbb{R}[D_4] \cong \mathbb{R}^4 \oplus M_2(\mathbb{R})$ (`d=8`, packed Block-Wedderburn):** `STABLE = MIN_MUL = 12M` (`5.33×` exact Higham-safe cut) + coalesced `half2`/`float2` pack/unpack + Multi-Core ARM64 NEON (`> 1.0 Eff TFLOP/s` CPU) + FP64 oracle (`fwd`, `bwd_dA`, `bwd_dB`)
- **Experiment Evidence:** [001-phase0-fp64-wedderburn.md](../../research/experiments/001-phase0-fp64-wedderburn.md), [002-phase2-metal-neon-mvp.md](../../research/experiments/002-phase2-metal-neon-mvp.md), and [003-phase2b-all-algebras.md](../../research/experiments/003-phase2b-all-algebras.md) (**`[PROVEN]`** across all `C5` numerical gates, blind $O(d)$-scrambled GPU proof, and `@ElliotHaisee` 4-algebra reproduction; `0` failures).

---

## 1. Exported Files & SHA-256 Checksums

Verify before importing into `CirnoMars/prototypes/phase5/generated_wb/` via `shasum -a 256 wedderburn_*`:

| File | Role | SHA-256 |
| :--- | :--- | :--- |
| `wedderburn_abi.h` | Shared C++20 / MSL `WbGemmParams` + compiler-generated `WB_ALGEBRAS` block-group dispatch descriptors | `fb91aa3d22d5f98e59e97f97913fbdd93182b03287c6f1387ad724f7d9001261` |
| `wedderburn_cpu.h` | Zero-dependency FP64 golden oracle + multi-core GCD ARM64 NEON (`fwd`, `bwd_dA`, `bwd_dB`, `M=1` FP32/INT8) for all 4 algebras | `f7b8ea4eff5f50151f82f19357b007950634ad3c0d40802c7e24f62af60de792` |
| `wedderburn_kernels.metal` | Standalone MSL 3.1/4.0 shaders: direct leaves (`C`, `H`), batched real GEMMs, and vectorized `half2`/`float2` Wedderburn pack/unpack (`Cl(3,0)`, `R[D4]`) | `61248ba9ee628b70356c5abc4303e1b6b2f7d82fa99ac6ed97cc79e0b518cca7` |

---

## 2. Verified `C5` Numerical Gates (`0` Failures on Apple M5 Pro, Unaligned `103×99×19`)

All 24/24 gates (`4` multi-core NEON + `20` Metal GPU modes) verified with `(alpha=1.0, beta=0.0)` and `(alpha=0.73, beta=1.0)`, Cauchy-Schwarz adjoint dot check $|\langle dC, C\rangle - \langle A, dA\rangle|/(\|dC\|_F\|C\|_F)$, and centered GPU finite-difference gradcheck:

| Algebra | Backend | `fwd` Rel Err | `bwd_dA` Rel Err | `bwd_dB` Rel Err | `beta=1` Rel Err | CS Dot Rel | GPU FD Rel | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\mathbb{C}$** | `Multi-Core NEON` | `5.08e-07` | `1.37e-07` | `4.42e-07` | `5.11e-07` | — | — | **`PASS`** |
| **$\mathbb{H}$** | `Multi-Core NEON` | `3.53e-07` | `2.21e-07` | `3.75e-07` | `3.64e-07` | — | — | **`PASS`** |
| **$\mathrm{Cl}(3,0)$** | `Multi-Core NEON` | `4.76e-07` | `2.13e-07` | `5.98e-07` | `4.45e-07` | — | — | **`PASS`** |
| **$\mathbb{R}[D_4]$** | `Multi-Core NEON` | `2.89e-07` | `1.26e-07` | `3.15e-07` | `2.69e-07` | — | — | **`PASS`** |
| **$\mathbb{C}$** | `Metal fp32 / fp32_minmul` | `4.23e-07` / `4.14e-07` | `3.53e-07` / `2.19e-07` | `3.74e-07` / `3.49e-07` | `4.43e-07` / `4.68e-07` | `≤ 6.77e-09` | `≤ 1.73e-05` | **`PASS`** |
| **$\mathbb{C}$** | `Metal sg_fp16 / m4_fp16` | `2.43e-04` | `2.93e-04` | `2.76e-04` | `2.73e-04` | `≤ 7.98e-09` | `≤ 7.08e-04` | **`PASS`** |
| **$\mathbb{C}$** | `Metal m4_fp16_minmul` | `4.87e-04` | `5.06e-04` | `4.15e-04` | `5.48e-04` | `4.80e-06` | `6.39e-04` | **`PASS`** |
| **$\mathbb{H}$** | `Metal fp32 / fp32_minmul` | `4.01e-07` / `3.38e-07` | `3.13e-07` / `2.07e-07` | `6.62e-07` / `3.41e-07` | `4.07e-07` / `3.37e-07` | `≤ 6.26e-09` | `≤ 3.04e-05` | **`PASS`** |
| **$\mathbb{H}$** | `Metal sg_fp16 / m4_fp16` | `2.44e-04` | `3.23e-04` | `2.75e-04` | `2.35e-04` | `≤ 4.81e-09` | `≤ 8.08e-04` | **`PASS`** |
| **$\mathbb{H}$** | `Metal m4_fp16_minmul` | `4.68e-04` | `5.95e-04` | `4.80e-04` | `4.51e-04` | `2.49e-06` | `5.74e-04` | **`PASS`** |
| **$\mathrm{Cl}(3,0)$** | `Metal fp32 / fp32_minmul` | `4.21e-07` / `6.33e-07` | `2.49e-07` / `2.58e-07` | `5.14e-07` / `5.16e-07` | `4.41e-07` / `6.59e-07` | `≤ 3.72e-09` | `≤ 5.24e-05` | **`PASS`** |
| **$\mathrm{Cl}(3,0)$** | `Metal sg_fp16 / m4_fp16` | `4.03e-04` | `3.95e-04` | `4.69e-04` | `4.19e-04` | `1.43e-06` | `≤ 1.89e-03` | **`PASS`** |
| **$\mathrm{Cl}(3,0)$** | `Metal m4_fp16_minmul` | `5.60e-04` | `4.67e-04` | `5.08e-04` | `5.82e-04` | `7.37e-07` | `3.65e-03` | **`PASS`** |
| **$\mathbb{R}[D_4]$** | `Metal fp32` (`12M`) | `4.06e-07` | `1.48e-07` | `2.75e-07` | `3.93e-07` | `1.49e-09` | `6.81e-05` | **`PASS`** |
| **$\mathbb{R}[D_4]$** | `Metal sg_fp16 / m4_fp16` | `3.51e-04` | `4.18e-04` | `3.75e-04` | `3.47e-04` | `3.40e-06` | `≤ 2.79e-03` | **`PASS`** |

---

## 3. Apple M5 Pro Headline Performance (`M=K=N=1024` Metal 4 & `256^3` NEON)

| Algebra | Best Metal 4 FP16 (`Eff TF/s`) | Best Metal 4 FP32 (`Eff TF/s`) | Multi-Core NEON (`256^3`) | Weight Cut | WtBW (`%` of 274.5 GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$\mathbb{C}$** (`d=2`) | **`27.65 TF/s`** (`m4_fp16`, `91% ALU`) | **`8.17 TF/s`** (`3M`, `1.05×` HW peak) | `198.1 GF/s` | `2×` | `4.9%` |
| **$\mathbb{H}$** (`d=4`) | **`34.03 TF/s`** (`8M`, `1.12×` HW peak) / `29.61` (`16M`) | **`12.38 TF/s`** (`8M`, `1.59×` HW peak) | `293.4 GF/s` | `4×` | `2.6%–3.0%` |
| **$\mathrm{Cl}(3,0)$** (`d=8`) | **`47.88 TF/s`** (`32M`, **`1.57×` HW peak**) | **`16.59 TF/s`** (`24M`, **`2.13×` HW peak**) | `659.3 GF/s` | **`8×`** | **`2.1%`** |
| **$\mathbb{R}[D_4]$** (`d=8`) | **`102.05 TF/s`** (`12M`, **`3.35×` HW peak**) | **`33.47 TF/s`** (`12M`, **`4.29×` HW peak**) | **`1,029.9 GF/s`** | **`8×`** | **`4.5%`** |

---

## 4. Recommended `CirnoMars Exp 020b` Usage Notes (`Cl(3,0)`)

- **Host Dispatch Pattern:** Use `WB_ALGEBRAS[2]` (`Cl(3,0)`) metadata from `wedderburn_abi.h` with `32×8` threadgroups for `wb_wbpack_cl30_{f16,f32}` and `wb_wbunpack_cl30_f32` (exact 1:1 packed workspace size `8 * R * C` — zero plane expansion!), followed by `wb_gemm_{fwd,bwd_dA,bwd_dB}_c_m4_fp16` on the single `(2M × 2N × 2K)` complex block (`STABLE 32M`, Higham-safe).
- **Keeping Activations Packed Across Consecutive Linear Layers:** At `D=2688` (`6144×336×336`), standalone `Cl(3,0)` (`pack + M_2(C) + unpack`) already beats Dense Metal 4 in **both** FP16 (`3.337 vs 3.767 ms`, `1.13×`) and FP32 (`6.870 vs 11.382 ms`, `1.66×`) with `8×` fewer weights (`1.72 vs 13.78 MB`). At `D=1344` (`6144×168×168`), standalone `pack(A)+unpack(C)` on `6144×1344` activation tensors adds `~0.4–0.5 ms` DRAM traffic (`0.995 vs 0.713 ms` dense FP16); caching packed weights $F(W)$ persistently in Wedderburn space and/or keeping residual activations in $M_2(\mathbb{C})$ space eliminates that bandwidth tax.
- **`MP-2S` `PolarNS5` on `Cl(3,0)` Weights:** Per `Exp 001` (`C4-POLAR [PROVEN]`), run `PolarNS5` directly on the single `(2 K_a × 2 N_a)` complex matrix in $M_2(\mathbb{C})$ space (`16×–21.33×` FLOP cut vs dense real `PolarNS5`!) using `wb_gemm_fwd_c_*`, with exact `< 4.13e-15` parity and `< 8.88e-16` algebraic closure.
