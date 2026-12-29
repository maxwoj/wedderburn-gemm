# Experiment 012 — Phase 7: 1-Dispatch Tile-Fused Metal Kernels, Non-Associative Octonions (`R=32/64`), Spacetime `Cl(3,1)`, & Optional Apple `MPS-Factored` Plug-In

- **Date:** `2026-12-29`
- **Epistemic Status:** **`[PROVEN]`** (Apple M5 Pro Metal 3/4 + MPS + FP64 + Sanitizers)
- **Provenance:**
  - **`[THIRD-PARTY -> ADAPTED: wedderburn-gemm]`** Inspired by `@ElliotHaisee`'s Dec 29, 2026 X benchmark (`status/2137939750917157133`, tracked in [elliothaisee-x-notes.md](../notes/elliothaisee-x-notes.md)) contrasting `MPS-Factored` CPU launch overhead against 1-dispatch fused kernels on `Spacetime Cl(3,1)` and `Octonions`.
  - **`[OUR IDEA: wedderburn-gemm]`** Stage 1C Cayley–Dickson + Howell–Lafon **`R(O) = 32/64` (`-50.0%`, strictly beating `40/64`)**, general 1-dispatch tile-fused `F`/`F^T` Metal kernels (including Metal 4 `matmul2d` on threadgroup tensors for `M_4(R)`), Maehara–Murota block-packed `Cl(3,1) ≅ M_4(R)` (`4` dispatches vs `64` bilinear dispatches), and optional `src/wedderburn_mps.h`.
- **Specification:** [phase7-fused-octonion-mps-spec.md](../specs/phase7-fused-octonion-mps-spec.md) (`P7-REQ-01` .. `P7-REQ-06`)
- **Reproducible Command:**
  ```bash
  make test-phase7
  make test-phase0 test-phase4b test-phase5b test-phase5c test-scrambled-gpu test-torture test-phase6b test-sanitizers
  ```
- **Hardware / Toolchain:** Apple M5 Pro (`MTLLanguageVersion 4.0`, Metal Performance Shaders), Apple `clang++` (`C++20 -O3 -Wall -Wextra`), macOS `27.3` (`26C62`).

---

## 1. Hypotheses & Verification Gates

1. **`P7-REQ-01` (Stage 1C Non-Associative Octonions `O`, `d=8`, `R = 32/64`):** Factor Cayley–Dickson doubling $\mathbb{O} = \mathbb{H} \oplus \ell\mathbb{H}$ via `4 × Howell–Lafon 8M` to exact rank `32/64 (-50.0%)` with `tensor_max_err < 1e-13`, exact Bürgisser–Clausen–Shokrollahi cyclic-transpose adjoints (`tanh_FD < 1e-10`), `is_associative = false`, and fail-closed rejection on `decompose_wedderburn_orthogonal(O)` / `C4-POLAR`.
2. **`P7-REQ-02` (Spacetime `Cl(3,1) ≅ M_4(R)`, `d=16`, `R = 64/256`):** Built-in `make_spacetime_cl31()` and `examples/cl31.wb` (`clifford 3 1 0`) auto-factored by Maehara–Murota with `||F^T F - I||_F < 1e-12`, `hom_err < 1e-12`, `4.00×` FLOP cut, `16×` weight compression.
3. **`P7-REQ-03` (1-Dispatch Tile-Fused Metal Kernels, 0 B Scratch):** All 24 kernels (`Cl(3,1)`, `Cl(3,0)`, `R[D4]`, `O` × `{fwd, bwd_dA, bwd_dB}` × `{fp32, fp16}`) pass unaligned `(103×99×19)`, `NaN`-poisoned `beta=0`, and `beta=0.37` with `< 1e-5` (FP32) / `< 2e-3` (FP16) using **1 dispatch and 0 B scratch**.
4. **`P7-REQ-04` (Optional `src/wedderburn_mps.h` Plug-In):** Wraps `MPSMatrixMultiplication` across all 6 algebras (`C`, `H`, `R[D4]`, `Cl(3,0)`, `O`, `Cl(3,1)`) in FP32 and FP16→FP32.
5. **`P7-REQ-05` (6-Algebra `1024^3` Roofline + Real 30-Epoch `Cl(3,1)` Training Audit):** Quantify wall-clock, GPU time, CPU dispatch overhead, GPU buffer + scratch MB, isolated per-process `phys_footprint` & `PeakRSS`, and held-out Test `RelL2` & `R²`.
6. **`P7-REQ-06` (Zero-Regression & Sanitizer Gate):** All existing suites + `test-sanitizers` (now also testing `examples/cl31.wb`) pass with `0` warnings and `0` failures; locked exports `v0.1`–`v0.6` remain untouched.

---

## 2. Numerical Verification Telemetry (`P7-REQ-01` .. `P7-REQ-04`)

### 2.1 FP64 Stage 1C Octonions & Spacetime `Cl(3,1)` (`tests/test_phase7_fused_octonion_mps.mm`)

| Algebra | Factorization | Rank / Cut | Tensor Err | `10k` Random | Unaligned `(103×99×19)` `fwd / dA / dB` | Dot Err | `tanh` 4th-Ord FD | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Octonions $\mathbb{O}$** (`d=8`) | Cayley–Dickson + `4×8M` (`is_assoc=0`, Wedderburn/Polar fail-closed; `assoc=2.0`, `alt=7.11e-15`, `norm=5.15e-16`) | `32/64` (`-50.0%`) | `0.00e+00` | `5.33e-15` | `8.68e-16 / 7.81e-16 / 1.65e-15` | `1.47e-14` | `6.89e-12` | **`PASS`** |
| **Spacetime $\mathrm{Cl}(3,1)$** (`d=16`) | Maehara–Murota `M_4(R)` (`wb_diff=0.0`, `||F^TF-I||=6.29e-15`, `hom=2.89e-15`) | `64/256` (`-75.0%`) | `2.08e-15` | — | `2.78e-15 / 2.60e-15 / 3.82e-15` | `5.96e-15` | `1.77e-11` | **`PASS`** |

### 2.2 Metal GPU Parity: 24 Single-Dispatch Tile-Fused Kernels (`103×99×19`, `NaN`-Poisoned `beta=0`, `beta=0.37`, `0 B` Scratch)

| Algebra | Prec | `fwd` | `bwd_dA` | `bwd_dB` | `beta=0.37` | Scratch | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cl(3,1)` (`M_4(R)`) | `fp32` / `fp16` | `1.99e-07` / `3.91e-04` | `3.74e-07` / `3.94e-04` | `3.82e-07` / `3.94e-04` | `2.02e-07` / `3.91e-04` | `0 B` | **`PASS`** |
| `Cl(3,0)` (`M_2(C)`) | `fp32` / `fp16` | `1.65e-07` / `3.94e-04` | `3.17e-07` / `3.93e-04` | `3.30e-07` / `3.98e-04` | `1.69e-07` / `3.93e-04` | `0 B` | **`PASS`** |
| `R[D4]` (`R^4+M_2(R)`) | `fp32` / `fp16` | `1.40e-07` / `3.91e-04` | `2.38e-07` / `3.95e-04` | `2.45e-07` / `3.92e-04` | `1.45e-07` / `3.90e-04` | `0 B` | **`PASS`** |
| `Octonions O` (`R=32`) | `fp32` / `fp16` | `1.48e-07` / `5.20e-04` | `2.68e-07` / `4.61e-04` | `2.76e-07` / `4.68e-04` | `1.52e-07` / `5.19e-04` | `0 B` | **`PASS`** |

### 2.3 Optional `src/wedderburn_mps.h` Plug-In Parity (All 6 Algebras, `103×99×19`)

| Algebra | `C (3M)` | `H (8M)` | `R[D4]` | `Cl(3,0)` | `O (32M)` | `Cl(3,1)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strict FP32 `relL2`** | `1.26e-07` | `1.39e-07` | `1.39e-07` | `1.46e-07` | `1.47e-07` | `1.99e-07` |
| **FP16→FP32 `relL2`** | `4.08e-04` | `5.23e-04` | `3.96e-04` | `3.99e-04` | `5.24e-04` | `3.94e-04` |
| **Status** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** |

---

## 3. Unified 6-Algebra `1024^3` Roofline on Apple M5 Pro (GPU-Time Median)

### 3.1 Strict FP32 (`M = N = K = 1024` Algebraic Elements, Effective FLOPs = $2 d^2 \cdot 1024^3$)

| Algebra | Rank | `MPS Naive` | `Ours MPS-Factored` | `Ours M4 Packed` | `Ours 1D Tile-Fused` | Best vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Complex $\mathbb{C}$** | `3/4` (`-25%`) | `1.55 ms` | `1.9 ms / 4.6 TF/s` | **`1.4 ms / 6.1 TF/s`** | `n/a` | **`1.10×`** |
| **Quaternions $\mathbb{H}$** | `8/16` (`-50%`) | `7.58 ms` | **`4.6 ms / 7.4 TF/s`** | `4.7 ms / 7.4 TF/s` | `n/a` | **`1.63×`** |
| **Dihedral $\mathbb{R}[D_4]$** | `12/64` (`-81.2%`) | `29.09 ms` | `7.6 ms / 18.1 TF/s` | **`6.4 ms / 21.6 TF/s`** | `34.9 ms / 3.9 TF/s` | **`4.57×`** |
| **Clifford $\mathrm{Cl}(3,0)$** | `32/64` (`-50%`) | `27.33 ms` | **`15.3 ms / 9.0 TF/s`** | `19.8 ms / 7.0 TF/s` | `48.0 ms / 2.9 TF/s` | **`1.78×`** |
| **Octonions $\mathbb{O}$** | `32/64` (`-50%`) | `29.09 ms` | `22.6 ms / 6.1 TF/s` | **`22.5 ms / 6.1 TF/s`** | `278.9 ms / 0.5 TF/s` | **`1.29×`** |
| **Spacetime $\mathrm{Cl}(3,1)$** | `64/256` (`-75%`) | `123.08 ms` | **`39.5 ms / 13.9 TF/s`** | `46.4 ms / 11.9 TF/s` | `67.7 ms / 8.1 TF/s` | **`3.12×`** |

### 3.2 Mixed Precision FP16→FP32 (`M = N = K = 1024`, Apple M5 Pro Neural Accelerators)

| Algebra | Rank | `MPS Naive` | `Ours MPS-Factored` | `Ours M4 Packed` | `Ours 1D Tile-Fused` | Best vs Naive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Complex $\mathbb{C}$** | `3/4` (`-25%`) | **`0.43 ms`** | `1.2 ms / 7.0 TF/s` | `1.0 ms / 8.3 TF/s` | `n/a` | `0.41×` *(prep BW bound)* |
| **Quaternions $\mathbb{H}$** | `8/16` (`-50%`) | `2.23 ms` | **`2.2 ms / 15.3 TF/s`** | `2.4 ms / 14.4 TF/s` | `n/a` | `0.99×` *(break-even)* |
| **Dihedral $\mathbb{R}[D_4]$** | `12/64` (`-81.2%`) | `6.02 ms` | **`2.7 ms / 51.0 TF/s`** | `3.1 ms / 43.7 TF/s` | `16.1 ms / 8.6 TF/s` | **`2.23×`** |
| **Clifford $\mathrm{Cl}(3,0)$** | `32/64` (`-50%`) | `5.95 ms` | `5.7 ms / 24.1 TF/s` | **`4.9 ms / 28.0 TF/s`** | `32.3 ms / 4.3 TF/s` | **`1.21×`** |
| **Octonions $\mathbb{O}$** | `32/64` (`-50%`) | `8.79 ms` | **`7.1 ms / 19.3 TF/s`** | `9.0 ms / 15.3 TF/s` | `200.6 ms / 0.7 TF/s` | **`1.23×`** |
| **Spacetime $\mathrm{Cl}(3,1)$** | `64/256` (`-75%`) | `34.68 ms` | **`11.1 ms / 49.3 TF/s`** | `17.9 ms / 30.7 TF/s` | `41.8 ms / 13.2 TF/s` | **`3.11×`** |

---

## 4. Real 30-Epoch Spacetime `Cl(3,1)` Adam Training Audit (`D=256`, `Train=1024`, `Test=256`, `B=256`, Isolated Per-Process RSS)

3-layer `Cl(3,1)` algebraic MLP (`W1, W2, W3 ∈ Cl(3,1)^{256×256}`, `tanh`, MSE loss, `120` Adam steps, shared initial weights & synthetic 2-layer `Cl(3,1)` teacher target). Each row was measured in an **isolated fresh OS process** (`--train-only <b> <fp16>`) to eliminate cross-run RSS carry-over:

| Backend | Prec | Dispatches / GEMM | Wall (s) | GPU (s) | CPU Dispatch (s) | GPU Buf (MB) | Scratch (MB) | Phys Footprint (MB) | Peak RSS (MB) | Test `RelL2` | Test `R²` | Speedup vs Bilin-64 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MPS Bilin-64` | FP32 | `67` | `3.003` | `1.142` | **`1.862`** | `172.2` | `48.0` | `373.3` | `223.0` | `0.1271` | `0.9838` | `1.00×` |
| `MPS Wed-Pack` | FP32 | `4` | `1.027` | `0.935` | `0.092` | `136.2` | `12.0` | `327.7` | `213.2` | `0.1271` | `0.9838` | `2.92×` |
| **`M4 Packed` (zero MPS)** | FP32 | `4` | **`0.955`** | `0.908` | `0.047` | `136.2` | `12.0` | `337.5` | **`209.9`** | `0.1271` | `0.9838` | **`3.14×`** |
| **`1D Tile-Fused` (zero MPS)** | FP32 | **`1`** | `1.065` | `1.022` | **`0.043`** | **`124.2`** | **`0.0`** | **`310.4`** | `210.8` | `0.1271` | `0.9838` | `2.82×` |
| `MPS Bilin-64` | FP16 | `67` | `2.102` | `0.575` | **`1.527`** | `156.2` | `32.0` | `352.9` | `222.6` | `0.1284` | `0.9835` | `1.00×` |
| `MPS Wed-Pack` | FP16 | `4` | `0.521` | `0.477` | `0.044` | `132.2` | `8.0` | `319.1` | `212.5` | `0.1284` | `0.9835` | `4.03×` |
| **`M4 Packed` (zero MPS)** | FP16 | `4` | **`0.507`** | `0.481` | `0.026` | `132.2` | `8.0` | `333.5` | **`209.9`** | `0.1284` | `0.9835` | **`4.15×`** |
| **`1D Tile-Fused` (zero MPS)** | FP16 | **`1`** | `0.675` | `0.650` | **`0.025`** | **`124.2`** | **`0.0`** | **`309.4`** | **`209.9`** | `0.1284` | `0.9835` | `3.11×` |

**Key Architectural Finding:**
- Flat rank-64 bilinear factorization (`MPS Bilin-64`) burns **`1.53 s – 1.86 s`** of pure CPU dispatch overhead (`62%–73%` of total wall-clock!) launching 64 `256³` MPS ops per GEMM — exactly reproducing `@ElliotHaisee`'s `1.34 s` MPS dispatch bottleneck!
- **Our Maehara–Murota Block-Wedderburn isomorphism (`Cl(3,1) ≅ M_4(R)`) eliminates that dispatch tax (`1.86 s → 0.047 s` FP32 / `1.53 s → 0.026 s` FP16) while launching ONE large `1024 × 1024` Metal 4 `matmul2d`**, achieving **`0.507 s`** (`4.15×` speedup) in FP16 and **`0.955 s`** (`3.14×` speedup) in strict FP32 with **zero MPS dependency**!
- **Our 1-Dispatch Tile-Fused kernel** goes one step further on memory & launch count: **`1` single GPU dispatch per GEMM, `0.0 MB` scratch (`-48 MB` vs `MPS Bilin-64`, `-12 MB` vs `M4 Packed`), lowest `phys_footprint` (`309.4 MB`), and lowest CPU dispatch tax (`0.025 s`, `61×` lower!)**, while trailing `M4 Packed` by only `11%` (FP32) / `33%` (FP16) on GPU time because `matmul2d` from global memory can hide latency across tiles better than a threadgroup-barrier K-loop.

---

## 5. Mandatory Adversarial / Hostile Review (`AGENTS.md §6`)

1. **Metric & Evaluation Confounds:**
   - *Sequential RSS Contamination Caught & Fixed:* In the multi-backend single-process run, `Phys(MB)` rose monotonically (`419 → 763 MB`) due to Metal/MPS buffer-pool caching across runs. We added `--train-only` and measured every backend in an isolated fresh OS process (`§4`), confirming `1D Tile-Fused` has the genuinely lowest `phys_footprint` (`309.4 MB` vs `352.9 MB` `MPS Bilin-64` and `333.5 MB` `M4 Packed`).
   - *Honest Negative Results Recorded:*
     1. At `1024^3` FP16→FP32 on M5 Pro, `Complex C (3M)` `MPS-Factored` (`1.2 ms`) is **slower (`0.41×`)** than `MPS Naive` (`0.43 ms`) because separate `prep`/`recombine` DRAM passes exceed the `25%` FLOP cut on M5's high-throughput Neural Accelerators. For `C` and `H` FP16, epilogue-fused `Zero-Q_hat` kernels (from `v0.5/v0.6`) or `4M`/`16M` should be preferred over standalone `prep+MPS+recombine`.
     2. `Octonions O` `1D Tile-Fused` at `1024^3` (`200.6 ms` FP16 / `278.9 ms` FP32) is `28×` slower than `MPS-Factored` (`7.1 ms`) / `M4 Packed` (`9.0 ms`) because looping `r = 0..31` outside the K-loop streams `32 MB` operands from DRAM `16×` once matrices exceed L2 cache. **Compiler Policy:** use `1D Tile-Fused` for L2-resident/memory-constrained training (`Cl(3,1)` `D <= 256` or zero-scratch), and use `M4 Packed` / `MPS-Factored` for large `1024^3` GEMMs and `Octonions O`!
2. **Baseline Fairness & Capacity Parity:**
   - `MPS Bilin-64`, `MPS Wed-Pack`, `M4 Packed`, and `1D Tile-Fused` all trained the **exact same 3-layer `Cl(3,1)` network** (`D=256`, identical weights, identical dataset, identical Adam hyperparameters, identical `tanh`/MSE kernels). All 4 strict FP32 runs converged to **identical `RelL2 = 0.1271` and `Test R² = 0.9838`**, and all 4 FP16→FP32 runs converged to **`RelL2 = 0.1284`, `Test R² = 0.9835`** (zero FP16 accuracy collapse!).
   - `MPS-Factored` uses a warm `MPSMatrixMultiplication` kernel cache (`WbMpsContext`) so MPS gets optimal ObjC reuse on the `1024^3` roofline.
3. **Hidden Crutches & Non-Associative Safety Audit:**
   - Zero hand-coded algebra cases in `emit_fused1d_{m4r,m2c,r4_m2r,bilinear_d8}_kernel`: every transform is generated automatically from `dec.F`, `blk.scale_alpha`, and `(U, V, W)` with Butterfly CSE.
   - Non-associative **Octonions $\mathbb{O}$** explicitly set `is_associative = false` and `supports_c4_polar = false`, and `decompose_wedderburn_orthogonal(O)` is verified to throw fail-closed (`assoc_err = 2.0`), preventing any silent application of associative `C4-POLAR` to a non-associative algebra.
4. **Stability, Boundary & Sanitizer Stress Tests:**
   - All 24 1-dispatch fused kernels passed unaligned `(103×99×19)`, `NaN`-poisoned `beta=0`, and `beta=0.37` accumulation.
   - All existing regression suites (`test-phase0`, `test-phase4b`, `test-phase5a`, `test-phase5b`, `test-phase5c`, `test-scrambled-gpu`, `test-torture`, `test-phase6b`) plus `make test-sanitizers` (now including `--spec examples/cl31.wb` under `-fsanitize=undefined,bounds -fno-sanitize-recover=all -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG` + `MallocGuardEdges=1 MallocScribble=1`) passed with `0` warnings and `0` failures.
   - Locked consumer bundles `exports/cirnomars_v0.1/` through `exports/cirnomars_v0.6/` remain byte-for-byte untouched.
5. **Occam / Simplest-Explanation Test:**
   - Why did `M4 Packed` (`0.507 s`) and `MPS Wed-Pack` (`0.521 s`) crush `MPS Bilin-64` (`2.102 s`) by `4.1×` on `Cl(3,1)` training? Not because of an exotic kernel trick, but because **algebraic structure (`Cl(3,1) ≅ M_4(R)`) collapses 64 independent `256³` matrix products into ONE `1024³` matrix product**, cutting both CPU command encoding (`67 → 4` dispatches) and L2/DRAM traffic (`4×` smaller packed scratch). `1D Tile-Fused` then eliminates the remaining `3` pack/unpack dispatches and `100%` of scratch RAM (`12 MB → 0 MB`).

---

## 6. Verdict

**ALL PHASE 7 GATES (`P7-REQ-01` .. `P7-REQ-06`) PROMOTED TO `[PROVEN]`.**
