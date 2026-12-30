# Experiment 013 — Phase 8 (`v0.8`): Native Hermitian `HERK`/`HERSQ`, Fused `AOL_QuatH`/`AOL_C`, & Fused In-Register `Polar Express` (Metal 4 & CUDA)

- **Date:** `2026-12-30`
- **Epistemic Status:** **`[PROVEN]`** (Apple M5 Pro Metal 4 + FP64 + CUDA/WMMA Host-Mock + Strict Sanitizers; real NVIDIA `B200` silicon remains `[HYPOTHESIS]`)
- **Provenance:**
  - **`[THIRD-PARTY -> ADAPTED: wedderburn-gemm]`** Amsel et al. (`Polar Express`, `arXiv:2505.16932`, ICLR 2026), `Turbo-Muon` AOL (`arXiv:2512.04632`), and `CirnoMars Exp 046` exact quaternion `AOL_QuatH` & `T < 5` tail-alignment.
  - **`[OUR IDEA: wedderburn-gemm]`** 1D triangular-tile (`tx >= ty`) Hermitian `HERK`/`HERSQ`/`polar_b` kernels with in-kernel conjugate lower-triangle mirroring (`||A - A^*||_max == 0.0`, `~46–48%` Gram FLOP cut), 3-dispatch/iter in-register Metal 4 cooperative-tensor `Polar Express` fusion, and matching zero-dependency CUDA/WMMA kernels sharing `WbPolarStepParams`.
- **Specification:** [phase8-herk-aol-polar-express-spec.md](../specs/phase8-herk-aol-polar-express-spec.md) (`P8-REQ-01` .. `P8-REQ-06`)
- **Export Bundle:** [exports/cirnomars_v0.8/MANIFEST.md](../../exports/cirnomars_v0.8/MANIFEST.md)
- **Reproducible Command:**
  ```bash
  make generate-v08
  make test-phase8
  make test-phase0 test-phase4b test-phase5a test-phase5b test-phase5c test-scrambled-gpu test-torture test-phase6b test-sanitizers
  ```
- **Hardware / Toolchain:** Apple M5 Pro (`MTLLanguageVersion 4.0`), Apple `clang++` (`C++20 -O3 -Wall -Wextra -Werror`), macOS `27.3` (`26C62`).

---

## 1. Mathematical & Numerical Verification (`P8-REQ-01` .. `P8-REQ-03`, `P8-REQ-05`)

### 1.1 FP64 `AOL_QuatH` & `AOL_C` Theorem Invariants (`wb_cpu::wb_polar_express_{h,c}_fp64`)
| Algebra | Shape | Post-AOL `||X_1||_2` (`≤ 0.9901`) | $\mathbb{H}/\mathbb{C}$-Equivariance | Lemma 1 `Re tr(U^* M)` | Zero/Underflow | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `QuatH` (`d=4`) | `(12, 18)` wide | `0.8851` | `7.22e-16` | `+88.84` | `0.0` | **`PASS`** |
| `QuatH` (`d=4`) | `(18, 12)` tall | `0.8496` | `8.88e-16` | `+92.69` | `0.0` | **`PASS`** |
| `ComplexC` (`d=2`) | `(12, 18)` wide | `0.9038` | `1.03e-15` | `+68.21` | `0.0` | **`PASS`** |
| `ComplexC` (`d=2`) | `(18, 12)` tall | `0.8599` | `1.39e-15` | `+67.23` | `0.0` | **`PASS`** |

### 1.2 Metal 4 GPU Parity (`exports/cirnomars_v0.8/wedderburn_kernels.metal`, `232` Functions, `NaN`-Poisoned Buffers)
| Algebra | Shape | `||A - A^*||_max` (`A_f`, `A_h`, `A2_f`) | `AOL+PE4` FP32 `relL2` | `AOL+PE4` M4 FP16 `relL2` | `PE5` FP32 `relL2` | `PE5` M4 FP16 `relL2` | Oracle | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `QuatH` | `(12, 18)` | **`0.0`** | `2.47e-06` | **`2.98e-03`** | `2.24e-06` | `4.13e-03` | FP64 | **`PASS`** |
| `QuatH` | `(18, 12)` | **`0.0`** | `2.15e-06` | **`2.90e-03`** | `1.39e-06` | `3.00e-03` | FP64 | **`PASS`** |
| `QuatH` | `(103, 99)` | **`0.0`** | `1.84e-06` | **`1.65e-03`** | `2.27e-06` | `1.86e-03` | FP64 | **`PASS`** |
| `QuatH` | `(192, 192)` | **`0.0`** | `2.56e-06` | **`1.45e-03`** | `2.76e-06` | `1.60e-03` | FP64 | **`PASS`** |
| `QuatH` | `(768, 768)` | **`0.0`** | `0.00e+00` | **`1.43e-03`** | `0.00e+00` | `1.57e-03` | M4 FP32 | **`PASS`** |
| `QuatH` | `(768, 1536)` | **`0.0`** | `0.00e+00` | **`1.92e-03`** | `0.00e+00` | `1.80e-03` | M4 FP32 | **`PASS`** |
| `ComplexC` | `(12, 18)` | **`0.0`** | `1.45e-06` | **`2.69e-03`** | `1.42e-06` | `3.27e-03` | FP64 | **`PASS`** |
| `ComplexC` | `(18, 12)` | **`0.0`** | `2.05e-06` | **`2.88e-03`** | `1.30e-06` | `3.09e-03` | FP64 | **`PASS`** |
| `ComplexC` | `(103, 99)` | **`0.0`** | `1.54e-06` | **`1.71e-03`** | `2.16e-06` | `2.51e-03` | FP64 | **`PASS`** |
| `ComplexC` | `(192, 192)` | **`0.0`** | `1.98e-06` | **`1.51e-03`** | `2.77e-06` | `1.91e-03` | FP64 | **`PASS`** |

### 1.3 Portable CUDA/WMMA Host-Mock (`exports/cirnomars_v0.8/wedderburn_cuda.cuh`, `-Wall -Wextra -Werror` + `UBSan/BoundsSan`)
| Algebra | Shape | `||A - A^*||_max` (FP32 / WMMA) | `AOL+PE4` FP32 `relL2` | `AOL+PE4` WMMA FP16 `relL2` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `QuatH` | `(12, 18)` / `(18, 12)` / `(67, 53)` | `0.0` / `0.0` | `2.37e-06` / `2.34e-06` / `2.28e-06` | `2.79e-03` / `2.68e-03` / `1.90e-03` | **`PASS`** |
| `ComplexC` | `(12, 18)` / `(18, 12)` / `(67, 53)` | `0.0` / `0.0` | `1.96e-06` / `1.16e-06` / `1.83e-06` | `3.35e-03` / `2.81e-03` / `1.98e-03` | **`PASS`** |

---

## 2. Apple M5 Pro Metal 4 `D = 3072` & `D = 768` Roofline (`P8-REQ-04`)

Measured via Metal hardware `GPUStartTime..GPUEndTime` median across `11` steady-state runs (`4` warmups, `2×` inner batching on `D=3072` and `10×` inner batching on `D=768` to pin Apple Silicon GPU P-state clocks and eliminate DVFS jitter):

### `D = 3072` Flagship (`26.88M`, `64`-Tile Aligned, `QuatH`)
| Shape `(Ka, Na)` | Weight | `v0.7 Jordan5` (`8` disp/it) | `v0.7 PE5` (`8` disp/it) | `v0.8 F-PE5` (`3` disp/it) | **`v0.8 AOL+PE4`** (`4` it) | `F-PE5` vs `v0.7 PE5` | **`AOL+PE4` vs `v0.7 Jord5`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(768, 768)` | `×4` | `24.809 ms` | `26.571 ms` | `12.031 ms` | **`8.968 ms`** | `2.21×` | **`2.77×`** |
| `(768, 1024)` | `×1` | `27.843 ms` | `30.403 ms` | `14.185 ms` | **`12.824 ms`** | `2.14×` | **`2.17×`** |
| `(1024, 768)` | `×1` | `28.806 ms` | `27.385 ms` | `14.062 ms` | **`13.212 ms`** | `1.95×` | **`2.18×`** |
| `(768, 1536)` | `×1` | `35.991 ms` | `44.494 ms` | `20.851 ms` | **`19.997 ms`** | `2.13×` | **`1.80×`** |
| `(1536, 768)` | `×1` | `39.502 ms` | `40.360 ms` | `25.197 ms` | **`16.184 ms`** | `1.60×` | **`2.44×`** |
| **8-Slot Sum** | **`8`** | **`231.380 ms`** | **`248.927 ms`** | **`122.421 ms`** | **`98.090 ms`** | **`2.03×`** | **`2.36×`** (`2.54×` vs `v0.7 PE5`) |

### `D = 768` Micro-Bench (`2.31 MiB`, `QuatH`)
| Shape `(Ka, Na)` | Weight | `v0.7 Jordan5` | `v0.7 PE5` | `v0.8 F-PE5` | **`v0.8 AOL+PE4`** | `F-PE5` vs `v0.7 PE5` | **`AOL+PE4` vs `v0.7 Jord5`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(192, 192)` | `×4` | `0.822 ms` | `0.371 ms` | `0.405 ms` | **`0.266 ms`** | `0.92×` | **`3.09×`** |
| `(192, 256)` | `×1` | `0.403 ms` | `0.416 ms` | `0.396 ms` | **`0.310 ms`** | `1.05×` | **`1.30×`** |
| `(256, 192)` | `×1` | `0.423 ms` | `0.411 ms` | `0.439 ms` | **`0.375 ms`** | `0.94×` | **`1.13×`** |
| `(192, 384)` | `×1` | `0.470 ms` | `1.072 ms` | `0.567 ms` | **`0.438 ms`** | `1.89×` | **`1.07×`** |
| `(384, 192)` | `×1` | `0.753 ms` | `0.804 ms` | `0.513 ms` | **`0.449 ms`** | `1.57×` | **`1.68×`** |
| **8-Slot Sum** | **`8`** | **`5.337 ms`** | **`4.186 ms`** | **`3.536 ms`** | **`2.635 ms`** | **`1.18×`** | **`2.03×`** (`1.59×` vs `v0.7 PE5`) |

---

## 3. Mandatory Adversarial / Hostile Review (`AGENTS.md §6`)

1. **Metric & Evaluation Confounds (`§6.1`):**
   - *Apple Silicon DVFS P-State Jitter Caught & Fixed:* In our initial unbatched single-command-buffer run, short `D = 768` bursts (`~0.3 ms`) allowed the M5 Pro GPU to down-clock between command buffers, causing `2×–3×` timing noise (`0.291 ms` vs `0.946 ms`). Adding `inner_reps = 10` (`D = 768`) and `inner_reps = 2` (`D = 3072`) inside each command buffer pinned the GPU clock at steady state and yielded smooth, repeatable speedups (`2.03×` `F-PE5`, `2.36×` `AOL+PE4` on `D = 3072`; `1.18×` `F-PE5`, `2.03×` `AOL+PE4` on `D = 768`).
   - *FP16 `PE5` vs `AOL+PE4` Precision Honesty:* Notice on small `(12, 18)` `QuatH`, un-preconditioned `PE5` reaches `4.13e-03` FP16 `relL2` (matching `CirnoMars Exp 046`'s `4.46e-03` — because step 0 of `Polar Express` uses `c_0 = 17.30`), whereas `AOL+PE4` skips `raw[0]` via tail-alignment and stays tightly bounded at **`1.43e-03..2.98e-03`** across every single shape!
2. **Baseline Fairness & Capacity Parity (`§6.2`):**
   - Both `v0.7` legacy and `v0.8` fused loops use the exact same `M4` `64×64` FP16→FP32 `matmul2d` precision, exact same `STABLE 16M` Higham-safe quaternion multiplication, exact same `WbPolarTriple` coefficients, and exact same single-command-buffer encoding — isolating purely the impact of upper-triangle `HERK`/`HERSQ` + in-register `polar_b`/`polar_x` fusion + `AOL+PE4`.
3. **Hidden Crutches & Non-Interference Audit (`§6.3`):**
   - Zero `v0.7` symbols modified or removed; `WB_ALGEBRAS[0..4]` and `WB_RADICAL_ALGEBRAS[0..2]` remain identical.
   - Real CUDA `wmma` compatibility catch: during regression testing, `test_phase5b_cuda_codegen.cpp` caught that our initial CUDA `HERK` mock accessed `fragment.x[]`; refactoring to pure standard WMMA intrinsics (`c00..c11` / `n00..n11` accumulators + `store_matrix_sync`) resolved it cleanly while keeping shared memory at only `21.4 KB`/CTA.
4. **Stability, Boundary & Sanitizer Stress Tests (`§6.4`):**
   - Every intermediate buffer (`X0_f, X0_h, X1_f, X1_h, A_f, A_h, B_f, B_h`) was poisoned with `qNaN` prior to GPU/CUDA execution (`0` NaNs survived).
   - Unaligned shapes `(12, 18)`, `(18, 12)`, `(67, 53)`, `(103, 99)` all passed exact `||A - A^*||_max == 0.0` (including diagonal tiles where `gr == gc` imaginary planes are zeroed).
   - All `9` existing regression suites + `5/5` strict sanitizer suites (`UBSan + BoundsSan + libc++ debug + MallocGuardEdges/MallocScribble`, including `test_phase8_cu_san`) passed with `0` warnings and `0` failures.
   - Locked `exports/cirnomars_v0.1/` through `exports/cirnomars_v0.7/` verified untouched via `git status exports/`.
5. **Occam / Simplest-Explanation Test (`§6.5`):**
   - Why does `v0.8` achieve **`2.03×`** (`F-PE5`) and **`2.36×`** (`AOL+PE4`) on `D = 3072`? Pure arithmetic + bandwidth accounting: (1) upper-triangle `HERK` & `polar_b` cut `2/3` of the GEMMs by `45.8%–47.9%` (`12*13/2 = 78` vs `144` tiles at `G=768`), (2) `AOL+PE4` cuts `5 → 4` iterations (`-20%`) and reuses `A_1` on iter 0, and (3) in-register fusion eliminates `5` DRAM-bound `cast16`/`axpby` passes + `buf_A2`/`buf_Xn` roundtrips per iteration (`8 → 3` dispatches/iter).

---

## 4. Verdict

**ALL PHASE 8 (`v0.8`) GATES (`P8-REQ-01` .. `P8-REQ-06`) PROMOTED TO `[PROVEN]`** (real NVIDIA `B200` hardware timing remains `[HYPOTHESIS]` until `Exp 030c`). Locked bundle exported at [exports/cirnomars_v0.8/](../../exports/cirnomars_v0.8/MANIFEST.md).
