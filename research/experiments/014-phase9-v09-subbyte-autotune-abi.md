# Experiment 014 — Phase 9 (`v0.9`): Sub-Byte Algebraic Decode (`NF4_G32`, `NF3_G16_U8`, `NVFP4_G16`), Zero-Spill Autotuner (`wb_autotune`), & Graph-Compiler ABI Discipline

- **Date:** `2026-12-31`
- **Epistemic Status:** **`[PROVEN]`** (Apple M5 Pro ARM64 NEON + Metal 4 + FP64 + CUDA/NVFP4 Host-Mock + Pure C11 `-fno-exceptions -fno-rtti` + 8/8 Strict Sanitizers + Clean-Release Hygiene Gate; real NVIDIA `B200` `sm_120a` `mxf4nvf4` PTX silicon timings remain `[HYPOTHESIS]`)
- **Hard License Firewall:** 100% clean-room implementation from public specifications only — zero code copied from any external MIT-NC repository.
- **Provenance:**
  - **`[THIRD-PARTY -> ADAPTED: wedderburn-gemm]`**
    - Dettmers et al. (2023), *QLoRA* — public 16-level `NF4` codebook (`g=32`, adapted to split-half nibble packing for zero-`vzip` ARM64 NEON `vqtbl1q_s8` + `SDOT` and Metal 4 in-register tile unpack).
    - Lloyd (1982) / Max (1960) — public 8-level symmetric optimal $\mathcal{N}(0,1)$ scalar quantizer (`NF3`, `g=16`, 48-bit LSB bitstream + FP16 macro + `u8` sub-scales, adapted to pure branchless NEON `vqtbl1q_u8` + `vshlq_u16` + `vuzp1q_u8` + `vqtbl1q_s8` + `SDOT`).
    - NVIDIA PTX ISA 8.7+ (`sm_120a`) — public `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (`E2M1` + `UE4M3`, `g=16` = `9 B/16` weights).
  - **`[OUR IDEA: wedderburn-gemm]`**
    - Single-stream algebraic sub-byte `M=1` NEON decode (`0 B` dequant buffers), Metal 4 in-register `NF4_G32` cooperative-tensor decode, bit-exact portable CUDA `NVFP4_G16` fallback (`0` silent no-ops), pure-C++20 `-fno-exceptions -fno-rtti` zero-spill 3D Pareto schedule autotuner (`wb_autotune`), flat `extern "C"` C11-linkable ABI (`wedderburn_c_api.h`), structured `wb_diagnose_support(...)`, and `tools/check_clean_release.sh`.
- **Specification:** [phase9-v09-subbyte-autotune-abi-spec.md](../specs/phase9-v09-subbyte-autotune-abi-spec.md) (`P9-REQ-01` .. `P9-REQ-07`)
- **Export Bundle:** [exports/cirnomars_v0.9/MANIFEST.md](../../exports/cirnomars_v0.9/MANIFEST.md)
- **Reproducible Command:**
  ```bash
  make generate-v09
  make test
  make test-sanitizers
  ./tools/check_clean_release.sh
  ```
- **Hardware / Toolchain:** Apple M5 Pro (`MTLLanguageVersion 4.0`, ARM64 `SDOT`), Apple `clang++` (`C++20 -O3 -Wall -Wextra -Werror`) & `clang` (`C11 -Wall -Wextra -Werror`), macOS `27.3` (`26C62`).

---

## 1. Sub-Byte Accuracy & Parity Gates (`P9-REQ-01` .. `P9-REQ-03`)

### 1.1 ARM64 NEON `NF4_G32` & `NF3_G16_U8` Parity (`exports/cirnomars_v0.9/wedderburn_cpu.h`)
| Algebra / Shape | `NF4_G32` `relL2` (vs Dequant FP64 / Raw FP64) | `NF4` Bytes | `NF3_G16_U8` `relL2` (vs Dequant FP64 / Raw FP64) | `NF3` Bytes | Zero-Input Exact | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dense (19×23)` | `0.0066` / `0.0774` | `414 B` | `0.0103` / `0.1931` | `368 B` | `0.0` | **`PASS`** |
| `Dense (73×59)` | `0.0053` / `0.0745` | `3,186 B` | `0.0083` / `0.1285` | `2,183 B` | `0.0` | **`PASS`** |
| `Dense (256×256)` | `0.0077` / `0.0874` | `36,864 B` (`0.5625 B/w`) | `0.0077` / `0.1563` | `29,184 B` (`0.4453 B/w`) | `0.0` | **`PASS`** |
| `QuatH (16×16)` *(embryo)* | `—` / `0.0754` | `1,152 B` | `—` / `0.1536` | `576 B` | `0.0` | **`PASS`** |
| `QuatH (73×59)` | `—` / `0.0865` | `12,744 B` | `—` / `0.1567` | `8,732 B` | `0.0` | **`PASS`** |
| `Cl(3,0) (37×29)` | `—` / `0.0947` | `6,264 B` | `—` / `0.1549` | `4,292 B` | `0.0` | **`PASS`** |
| `R[D4] (37×29)` | `—` / `0.0903` | `7,308 B` | `—` / `0.1649` | `4,814 B` | `0.0` | **`PASS`** |
| `Spinor Cl(3,0)→C^2 (53×41)` | `—` / `0.0910` *(vs W8)* | `11,808 B` | `—` / `0.1640` *(vs W8)* | `8,364 B` | `0.0` | **`PASS`** |

### 1.2 Apple Metal 4 In-Register `NF4_G32` Tile Unpack (`exports/cirnomars_v0.9/wedderburn_kernels.metal`)
All tests poison output buffers with `NaN` when `beta = 0.0f` and compare against exact FP64-dequantized `NF4_G32` weights (`< 3.5e-3` gate):

| Algebra / Layout | Shape `(M×N×K)` | `(alpha, beta)` | `relL2` vs FP64-Dequant Oracle | Dequant Scratch | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `QuatH` | `103×99×19` | `(1.00, 0.00)` *(NaN-poisoned)* | **`2.27e-04`** | `0 B` | **`PASS`** |
| `QuatH` | `103×99×19` | `(0.73, 0.37)` | **`2.26e-04`** | `0 B` | **`PASS`** |
| `QuatH` *(D=3072)* | `64×768×768` | `(1.00, 0.00)` | **`2.44e-04`** | `0 B` | **`PASS`** |
| `Complex C` | `103×99×19` | `(1.00, 0.00)` *(NaN-poisoned)* | **`2.20e-04`** | `0 B` | **`PASS`** |
| `Complex C` | `103×99×19` | `(0.73, 0.37)` | **`2.18e-04`** | `0 B` | **`PASS`** |
| `Cl(3,0) M_2(C)` | `128×192×192` | `(1.00, 0.00)` | **`2.45e-04`** | `0 B` | **`PASS`** |

### 1.3 Blackwell `sm_120a` `NVFP4_G16` CUDA Host-Mock (`exports/cirnomars_v0.9/wedderburn_cuda.cuh`)
Compiled under `-Wall -Wextra -Werror` and `UBSan + BoundsSan + libc++-debug + MallocGuardEdges`:
- Exact 16-level `E2M1` and 126-level `UE4M3` encode/decode bijections: **`PASS`**
- Guarded `wb_ptx_mma_nvfp4_m16n8k64` portable C++ fallback (`0` silent no-ops): **`PASS`** (bit-exact `< 1e-5`)
- `wb_cuda_gemm_fwd_nvfp4_h`: `(19×23×33)` `beta=0` **`2.08e-07`**, `beta=0.41` **`2.10e-07`**, `(64×64×64)` **`2.80e-07`**
- `wb_cuda_gemm_fwd_nvfp4_c`: `(19×23×33)` `beta=0` **`1.57e-07`**, `beta=0.41` **`1.59e-07`**
- Zero weights + `NaN`-poisoned `beta=0`: exact **`0.0`** (`PASS`)
- `26.88M QuatH_D3072` `NVFP4_G16` footprint: **`14.42 MiB`** (`100%` L2-resident inside Blackwell's `96 MiB` L2!)

---

## 2. Apple M5 Pro Performance Telemetry (`P9-REQ-01`, `P9-REQ-02`)

### 2.1 ARM64 NEON `M = 1` 8-Projection `D = 3072` Layer (`226.5` Equiv Dense MFLOPs/token)
| Backend | Memory Tier | Weight Footprint | Median Latency | Effective Throughput | vs Dense FP32 | vs Dense `W8A8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dense FP32 NEON` | Unified DRAM | `432.00 MiB` | `14.792 ms` | `15.3 Eff GF/s` | `1.00×` | `0.11×` |
| `Dense W8A8 SDOT` | DRAM/SLC | `108.12 MiB` | `1.644 ms` | `137.7 Eff GF/s` | `9.00×` | `1.00×` |
| `QuatH W8A8 SDOT` | L2 / SLC | `27.12 MiB` | `0.638 ms` | `354.9 Eff GF/s` | `23.18×` | `2.58×` |
| **`QuatH NF4_G32`** | **L2 / SLC** | **`15.19 MiB`** | **`0.672 ms`** | **`337.3 Eff GF/s`** | **`22.03×`** | **`2.45×`** |
| **`QuatH NF3_G16_U8`** | **L2 / SLC** | **`11.87 MiB`** | **`1.022 ms`** | **`221.5 Eff GF/s`** | **`14.47×`** | **`1.61×`** |

- **Evolution of `NF3_G16_U8` Optimization (honest engineering trace):**
  1. Initial scalar 16-shift stack-unpack + `vaddvq_s32`-per-group: `2.240 ms` (`0.87×` vs Dense W8A8 — bottlenecked by store-forwarding stalls and `192` horizontal reductions/row).
  2. Pure-NEON 48-bit LSB unpack (`vqtbl1q_u8` + `vshlq_u16` + `vuzp1q_u8` + `vqtbl1q_s8`): `1.109 ms` (`2.02×` faster).
  3. Vectorized `float32x4_t` accumulators (hoisting `vaddvq_f32` and `* msc` out of the `g` loop) + `2`-column unrolling: **`1.022 ms`** (`0.689 ms` peak uncontended; **`14.47×` vs Dense FP32**, **`1.61×` vs Dense W8A8** at `36.4×`/`9.1×` smaller RAM!).
- **L1-Resident Embryo (`8× QuatH 32×32`, Fits 100% Inside `64 KiB` L1D Cache):**
  - `NF4_G32`: `18.00 KiB` — **`4.00 µs/tok` (`250 ktok/s`)**
  - `NF3_G16_U8`: `16.00 KiB` — **`5.83 µs/tok` (`171 ktok/s`)**

### 2.2 Apple Metal 4 In-Register `NF4_G32` (`QuatH`, `M = 64, N = 768, K = 768 -> D = 3072`)
- `FP16 STABLE` (`4.50 MiB` W): `0.055 ms` (`21.80 Eff TF/s`)
- `NF4_G32` (`1.27 MiB` W, `0 B` dequant buffer): `0.265 ms` (`4.56 Eff TF/s`, `3.56×` less weight VRAM)

---

## 3. Zero-Spill Autotuner, Graph-Compiler ABI, & Hygiene Gates (`P9-REQ-04` .. `P9-REQ-07`)

- **`wb_autotune` (`-fno-exceptions -fno-rtti -Wall -Wextra -Werror -pedantic`):** Swept `3,744` candidate schedules across all 6 targets (`metal4`, `neon`, `cuda_sm80`, `cuda_sm89`, `cuda_sm90`, `cuda_sm120a`), admitted `836` feasible zero-spill schedules, rejected `2,908` spill-violating configurations (`0` violations across every Pareto point), produced byte-identical JSON across runs, rejected tampered `est_regs=200` lockfiles fail-closed, and embedded `WB_AUTOTUNE_LOCK[12]` directly into `exports/cirnomars_v0.9/wedderburn_abi.h`.
- **Flat `extern "C"` C11 + `-fno-exceptions -fno-rtti` (`test-phase9-c-abi`):** Verified `wedderburn_abi.h`, `wedderburn_cpu.h`, `wedderburn_octonion.h`, `wedderburn_c_api.h` under `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror`, linked against pure C11 (`clang -std=c11 -Wall -Wextra -Werror`), passed `8/8` `wb_c_diagnose_support` checks + all `gemm_fwd`/`gemv_sdot`/`gemv_nf4`/`gemv_nf3` tests (`0` failures).
  - **Bug Caught & Fixed During Verification:** `wb_spinor_gemv_{nf4,nf3}_cl30_neon` initially re-permuted `x` as RM-split instead of matching `wb_spinor_gemv_w8_cl30_neon`'s `x_c2` Complex-SoA layout (`relL2 = 1.37`). Fixed to match `x_c2` directly (eliminating temporary heap buffers too!) → `relL2 = 0.0793` (`NF4`) / `0.1513` (`NF3`).
  - **Bug Caught & Fixed During Full Regression:** `test_phase5b_cuda_codegen.cpp`'s older host mock did not define `__host__`/`__device__`/`__forceinline__`. Added `__CUDACC__`-guarded `WB_CU_HD`/`WB_CU_DEV` macros → all legacy and v0.9 CUDA mock suites pass `-Werror` cleanly.
- **Zero-PII Clean-Release Gate (`./tools/check_clean_release.sh`):** Immediately caught and drove cleanup of 5 pre-existing macOS personal paths in historical docs (`STATUS.md`, `Exp 003–006`) and 4 hardcoded temp zip paths in `docs/CLOUD_NVIDIA_GOOGLE_GUIDE.md`; now exits `0` with `0` PII/path leaks and verifies all `10` SHA-256 checksums in `exports/cirnomars_v0.9/MANIFEST.md`.
- **Full Regression & Sanitizer Matrix:** `11/11` test suites (`test-phase0`, `4b`, `5a`, `5b`, `5c`, `scrambled-gpu`, `torture`, `6b`, `7`, `8`, `9`) + `8/8` strict sanitizer runs (`UBSan + BoundsSan + libc++ debug + MallocGuardEdges=1 + MallocScribble=1`) exit `0` with `0` warnings and `0` failures.

---

## 4. Mandatory Adversarial / Hostile Review (`AGENTS.md §6`)

1. **Metric & Evaluation Confounds:**
   - *Sub-byte `relL2` framing:* We intentionally report **both** `relL2_deq` (error vs exact FP64-dequantized weights, `0.0053..0.0103` on NEON and `2.18e-04..2.45e-04` on Metal 4) and `relL2_raw` (end-to-end quantization noise vs unquantized FP64 weights: `0.074..0.095` for 4-bit `NF4`, `0.129..0.193` for 3-bit `NF3`), preventing quantization noise from masking implementation bugs.
   - *Apple Silicon thermal/DVFS variance:* CPU NEON `M=1` runs exhibited ~`10%–25%` latency spread between uncontended cold runs (`0.529 ms` NF4 / `0.689 ms` NF3) and hot multi-run medians (`0.672 ms` NF4 / `1.022 ms` NF3). We report the conservative hot-run medians from `make test`.
2. **Baseline Fairness & Capacity Parity:**
   - Every `D=3072` NEON benchmark compares identical effective hidden width (`D=3072`, `226.5` equiv dense MFLOPs/token across 8 projections) using the exact same GCD `parallel_for_cols` multi-core dispatcher.
   - **Honest negative/tradeoff result #1 (`NF3_G16_U8` vs Dense `W8A8`):** While `QuatH NF3_G16_U8` crushes Dense FP32 (`14.47×`) and beats Dense `W8A8` (`1.61×` at `9.1×` smaller RAM), it is `1.52×` slower than `QuatH NF4_G32` (`1.022 ms` vs `0.672 ms`) because `g=16` doubles the number of groups (`2×` `vcvt`/`vfma` group scale transitions) and 3-bit bitplane unpacking requires 4 NEON shuffle/shift instructions per 16 weights vs 2 nibble masks per 32 weights in `NF4_G32`. On Apple Silicon M5 Pro where `15.19 MiB` (`NF4_G32`) already fits comfortably in L2/SLC, `NF4_G32` is strictly Pareto-superior for `D=3072`; `NF3_G16_U8` shines when pushing into tighter L1/L2 envelopes (`16 KiB` embryos or `D >= 4096`).
   - **Honest negative/tradeoff result #2 (Metal 4 `NF4_G32` at `M=64`):** At `M=64` (`D=3072`), Metal 4 `wb_gemm_fwd_nf4_h_m4_fp16` (`0.265 ms`, `4.56 Eff TF/s`) is `4.8×` slower than `FP16 STABLE` (`0.055 ms`, `21.80 Eff TF/s`), because at `M=64` `QuatH` (`4.50 MiB` FP16 weights) is compute-bound inside M5 Pro's `~30 TF/s` matrix units while per-K-tile `threadgroup` staging + scalar-loop nibble unpacking + two `threadgroup_barrier`s per `K=32` group serialize the pipeline. Metal 4 `NF4_G32`'s win is `3.56×` VRAM savings with `0 B` dequant scratch (and low-batch `M=1..8` memory-bound decode); future `v0.10` optimization should add a dedicated `M <= 16` Metal 4 `simdgroup` `NF4` GEMV kernel and 2-stage async/vectorized `uchar4` unpack.
3. **Hidden Crutches & Buried-MLP Audit:**
   - Zero external libraries, zero full-weight dequantization buffers (`0 B` scratch), zero silent CPU fallbacks on GPU, and zero silent no-ops in `wb_ptx_mma_nvfp4_m16n8k64` (portable fallback computes exact E2M1×UE4M3 dot products verified to `< 1e-5`).
4. **Stability, Boundary & Extrapolation Stress Tests:**
   - Verified unaligned odd dimensions `(19×23)`, `(73×59)`, `(103×99×19)`, `(19×23×33)`, all-zero inputs and all-zero weights (`0.0` exact, zero `0/0` `NaN`s), `NaN`-poisoned `beta=0` outputs, non-trivial `(alpha, beta)`, and safe `+2 B` tail padding on `NF3` 48-bit loads verified under `UBSan + BoundsSan + MallocGuardEdges=1`.
   - **Untested silicon boundary (`[HYPOTHESIS]`):** The `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)` inline PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` branch has **not** yet been assembled by `nvcc -arch=sm_120a` or executed on physical Blackwell `B200` silicon; real `B200` assembly and throughput remain explicitly tagged `[HYPOTHESIS]` until `CirnoMars Exp 030c`.
5. **Occam / Simplest-Explanation Test:**
   - Why does `QuatH NF4_G32` (`0.672 ms`) nearly match `QuatH W8A8 SDOT` (`0.638 ms`) while beating `Dense W8A8 SDOT` (`1.644 ms`) by `2.45×`? Primarily **memory-hierarchy residency + algebraic reuse**: `Dense W8A8` (`108.12 MiB`) spills past Apple M5 Pro's L2/SLC into DRAM, whereas `QuatH` (`4×` algebraic weight cut) + `NF4_G32` (`1.79×` further byte cut = `15.19 MiB` total) keeps the entire 8-projection layer resident in on-chip cache while amortizing every `vqtbl1q_s8` nibble decode across `4` simultaneous quaternion activation streams (`P=4` `SDOT`s per weight load!).
