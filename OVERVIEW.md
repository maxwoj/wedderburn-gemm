# wedderburn-gemm — Architecture Overview

> **Origin:** `[OUR IDEA: wedderburn-gemm]` grounded in verified `[THIRD-PARTY]` algebraic literature ([research/CREDITS.md](./research/CREDITS.md))
> **License:** [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE)
> **Status:** Universal Zero-Dependency Algebraic GEMM Compiler (`v0.12`: Stages 0–4 + Stage 1B Bremner Radicals + Stage 1C Octonions + Metal 4 / NEON / CUDA `FP16`+`BF16` / C11 ABI + `SYRK`/`HERK(+diag_shift)`/`Gram-NS` + Sub-Byte `NF4`/`NF3`/`NVFP4` + In-Pack QAT + Zero-Alloc NEON Merge + Abelian Butterflies + Lean `v4.34.1` Certs + `wb_autotune`) — **`[PROVEN]`** on Apple M5 Pro & CUDA Host-Mock (`Exp 001`–`017`); real NVIDIA silicon timings remain **`[HYPOTHESIS]`**.

---

## 1. Core Motivation (Why Algebraic GEMMs?)

In compact neural architectures such as **`CirnoMars`**, once custom dynamical kernels are fused, **dense real GEMMs** ($C = AB$, $W \in \mathbb{R}^{D \times D}$) become the primary bottleneck in both memory footprint and execution time.

When a linear operator respects the multiplication law of a $d$-dimensional real algebra $\mathcal{A}$ ($\mathbb{C}$, $\mathbb{H}$, $\mathrm{Cl}(3,0)$, $\mathbb{R}[D_4]$, $\mathrm{Cl}(3,1)$, $\mathbb{D}\mathbb{H}$, $\mathrm{Cl}(3,0,1)$, $\mathbb{O}$):
- Parameter storage and weight reads drop by **`d×`** (`2×`–`16×`) for the exact same effective feature width `D`.
- Combining `4×–8×` algebraic compression with sub-byte weight coding (`NF4_G32` `0.5625 B/w`, `NF3_G16_U8` `0.4375 B/w`, `NVFP4_G16` `0.5625 B/w`) yields **`28×–73×` total weight compression** vs. dense FP32 with **`0 B` full-weight dequantization buffers**, keeping wide `D = 3072` (`26.88M`) models resident inside Apple Silicon L2/SLC (`11.9–15.2 MiB`) and Blackwell `96 MiB` L2 (`14.42 MiB`).
- Arithmetic intensity (`FLOP/Byte`) jumps into the ALU compute-bound regime on GPUs (`1%–4.5%` DRAM WtBW), pushing effective throughput past dense hardware FP16 peak on block-decomposable algebras (`47.9 Eff TF/s` on `Cl(3,0)`, `49.3 Eff TF/s` on `Cl(3,1)`, `68.8 Eff TF/s` on 3D PGA, **`102.05 Eff TF/s`** on `R[D4]` on Apple M5 Pro).

---

## 2. Five-Stage Compiler Pipeline (`[PROVEN]` — `Exp 001`–`017`)

```text
Structure Constants T_{ijk} (e_i e_j = sum_k T_{ijk} e_k) or .wb Spec
  │
  ▼  Stage 0: Axiom & Involution Verifier (FP64)
  │    - Verify associativity, unitality, & *-involution closure (L_x^T in A)
  │    - Fail-closed rejection of unsupported non-square-zero radicals (e.g. R[x]/(x^3))
  │
  ▼  Stage 1 / 1B / 1C: Orthogonal Algebraic Factorization (kappa_2 = 1)
  │    - Stage 1  (Semisimple *-alg): Maehara & Murota (2010/2011) -> ⊕_λ M_{n_λ}(D_λ)
  │      + Butterfly CSE (R[D4] 56->38 ops) & minimal left spinor modules (Cl(3,0) -> C^2)
  │    - Stage 1B (Square-zero N^2=0): Bremner trace-form radical ker(G) + polar skew-dual
  │      (Dual, DH(SE3), 2D/3D PGA Cl(3,0,1) with auto-discovered tau in O(s))
  │    - Stage 1C (Non-associative): Cayley-Dickson Octonions O at exact R = 32/64 (-50%)
  │
  ▼  Stage 2: Division-Algebra Lowering & Sub-Byte Weight Coding
  │    - Precision-gated by Higham (1992): STABLE (4M/16M) vs MIN_MUL (Gauss 3M / Howell-Lafon 8M)
  │    - Sub-byte weight layouts (0 B dequant buffers): NF4_G32, NF3_G16_U8, Blackwell NVFP4_G16
  │
  ▼  Stage 3: Automatic Exact Adjoints & Orthogonal C4-POLAR
  │    - Burgisser-Clausen-Shokrollahi (1997) cyclic-transpose duality -> exact dL/dA & dL/dB
  │    - Native upper-triangle Hermitian HERK/HERSQ (||A-A^*||_max == 0) + fused AOL + Polar Express
  │
  ▼  Stage 4: Zero-Spill Autotuner (`wb_autotune`) & Multi-Backend Codegen (`wb_compile`)
       - Pure-C++20 -fno-exceptions -fno-rtti 3D Pareto schedule lockfile (6 target architectures)
       - Standalone headers & shaders:
           wedderburn_abi.h         (C++20 / MSL / CUDA ABI, wb_diagnose_support, WB_AUTOTUNE_LOCK)
           wedderburn_c_api.h       (Pure C11 flat extern "C" wrapper, -fno-exceptions -fno-rtti)
           wedderburn_cpu.h         (FP64 oracle + ARM64 NEON FP32 / W8A8 SDOT / NF4 / NF3 / Zero-Alloc NF4 Merge)
           wedderburn_kernels.metal (Metal 3/4: 263 kernels incl. Hyb8M/3M, In-Pack QAT, SYRK/HERK+Gram-NS, NF4_G32)
           wedderburn_fused1d.metal (24 single-dispatch 0 B-scratch tile-fused Metal kernels)
           wedderburn_octonion.h    (Standalone non-associative Octonions O, R=32/64)
           wedderburn_mps.h         (Optional Apple MPS-Factored plug-in)
           wedderburn_cuda.cuh      (Zero-dep CUDA/WMMA FP16+BF16 + In-Pack QAT + HERK+diag_shift + sm_120a NVFP4)
           wedderburn_cuda_cublas.cuh (Optional -lcublas FP16+BF16 plug-in + zero-sync Polar Express driver)
```

---

## 3. Clean Consumer Integration Contract

1. `wedderburn-gemm` develops, verifies, sanitizes, and benchmarks all algebraic passes and generated kernels independently.
2. Verified releases are frozen as immutable, SHA-256-checked drop-in bundles under `exports/cirnomars_v0.1/` through [`exports/cirnomars_v0.12/`](./exports/cirnomars_v0.12/MANIFEST.md) (each new version is a 100% backward-compatible superset of the previous one).
3. Downstream consumers (`CirnoMars`, graph compilers via pure C11 `wedderburn_c_api.h`, or standalone C++20 `-fno-exceptions -fno-rtti` runtimes) vendor only the locked export bundle with zero build-system coupling.
