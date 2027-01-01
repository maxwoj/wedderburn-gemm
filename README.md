# wedderburn-gemm

> **License:** [MIT + NO CLAUDE License (`MITNC-1.0`)](./LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`)
> **Release:** `v0.12` — Locked drop-in bundle at [`exports/cirnomars_v0.12/`](./exports/cirnomars_v0.12/MANIFEST.md)
> **Origin:** `[OUR IDEA: wedderburn-gemm]` — 100% clean-room, zero-dependency C++20 algebraic GEMM compiler grounded in verified mathematical literature ([research/CREDITS.md](./research/CREDITS.md)) and inspired by `@ElliotHaisee`'s Apple Metal algebraic benchmarks and `@cirnosad`'s abstract-algebraic AI architecture.
> **Discipline:** Strict epistemic status tags (`[PROVEN]` / `[HYPOTHESIS]` / `[SPECULATIVE]` / `[QUARANTINED]`), provenance attribution, spec-traced verification, and mandatory 5-class Hostile Reviews ([AGENTS.md](./AGENTS.md)).

---

## What Is `wedderburn-gemm`?

**`wedderburn-gemm`** is a zero-dependency C++20 compiler that takes the structure constants $T_{ijk}$ ($e_i e_j = \sum_k T_{ijk} e_k$) of a finite-dimensional real algebra $\mathcal{A}$, automatically discovers its orthogonal Wedderburn–Artin block decomposition (or radical quotient / Cayley–Dickson factorization), compiles exact forward and cyclic-transpose backward bilinear plans, and emits **standalone, zero-dependency headers and GPU shaders** for:

- **FP64 CPU Golden Oracle** (exact reference & 4th-order Richardson centered finite-difference gradcheck)
- **Multi-Core ARM64 NEON** (`FP32`, single-stream **`W8A8 SDOT`**, sub-byte **`NF4_G32`** & **`NF3_G16_U8`** with `0 B` dequant buffers, and **`v0.11`** zero-allocation L1-tiled **`NF4_G32` `QuatH` multi-core merge** in `3.24–3.71 ms` for `13.50 MiB`)
- **Apple Metal 3 & Metal 4** (`FP32`, `simdgroup_matrix FP16→FP32`, Metal 4 `mpp::tensor_ops`, `Hyb8M`/`Hyb3M` Direct-RM epilogue fusion, 1-dispatch `0 B`-scratch tile-fused kernels, in-register **`NF4_G32`** tile unpack, in-pack **`NF4_G32`/`NF3_G16` STE QAT**, **`v0.12`** real **`SYRK`** + **`HERK(+diag_shift)`** + **`Gram Newton–Schulz` (`reset=[2]`, AOL $R_0$ reuse, `s=1.05`)** + **`Nakatsukasa–Higham (2012)`** stability gate, and optional **`wedderburn_mps.h`**)
- **Portable NVIDIA CUDA / WMMA (`sm_70`–`sm_120a`)** (`wedderburn_cuda.cuh` + optional `wedderburn_cuda_cublas.cuh`, including native **`BF16` WMMA**, **`v0.12`** **`SYRK` + `Gram Newton–Schulz` (`d ∈ {1,2,4}`)**, `HERK(+diag_shift)`/QAT pack, and Blackwell `sm_120a` **`NVFP4_G16`** PTX with bit-exact portable C++ fallback — host-mock `[PROVEN]`, real NVIDIA silicon `[HYPOTHESIS]`)
- **Formal Verification & Abelian Fast-Path (`v0.10`):** Constructive **Lean `v4.34.1`** kernel certificates (`formal/lean4/`, `tools/verify_lean_certs.sh`: `8/8` theorems certifying `Gauss 3M`, `Howell–Lafon 8M`, `Cayley–Dickson Octonion 32M`, Octonion non-associativity & alternativity, and universal BCS cyclic-transpose adjoints with `0` `sorryAx` and `0` `Classical.choice`, drift-locked to C++ tables) + automatic bounded-coefficient ($\kappa_2 = 1$, $|c| \le 1$) $O(d \log d)$ abelian butterfly pass (`FWHT`, `Radix-2`, `Good–Thomas CRT` up to `d=256`).
- **Downstream Graph-Compiler ABI (`v0.9`):** Strictly `-fno-exceptions -fno-rtti` C++20 headers, pure C11-linkable flat `extern "C"` wrapper (`wedderburn_c_api.h`), structured `wb_diagnose_support(...)`, and a zero-spill 3D Pareto schedule autotuner (`wb_autotune`).

---

## Supported 9-Algebra Catalog (`[PROVEN]` on Apple M5 Pro)

| Algebra $\mathcal{A}$ | Dim $d$ | Auto-Discovered Factorization | Weight Cut | Real GEMMs (Naive $\to$ Stable / MinMul) | Verified Apple M5 Pro Highlights |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Complex $\mathbb{C}$** | `2` | $\mathbb{C}$ (direct leaf) | `2×` | `4 → 4 / 3` | `27.65 Eff TF/s` FP16 (`91% ALU`) |
| **Quaternions $\mathbb{H}$** | `4` | $\mathbb{H}$ (direct leaf, Howell–Lafon `8M`) | `4×` | `16 → 16 / 8` | `34.03 Eff TF/s` FP16 (`Hyb8M`); `D=3072` `AOL+PE4` `2.36×` faster; NEON `NF4_G32` **`337.3 Eff GF/s`** (`22.03×` vs FP32 / `2.45×` vs W8A8 at `15.19 MiB`) |
| **Clifford $\mathrm{Cl}(3,0)$** *(+ Spinor $\mathbb{C}^2$)* | `8` | $M_2(\mathbb{C})$ ($\curvearrowright \mathbb{C}^2$ minimal left ideal) | `8×` | `64 → 32 / 24` *(16 / 12 on $\mathbb{C}^2$)* | `47.88 Eff TF/s` FP16; `1.30×–1.83×` faster than Dense on `D=1344..2688`; NEON `W8A8` `2.34×` vs Dense |
| **Dihedral $\mathbb{R}[D_4]$** | `8` | $\mathbb{R}^4 \oplus M_2(\mathbb{R})$ (auto Walsh–Hadamard CSE) | `8×` | `64 → 12 / 12` (`5.33×` cut) | **`102.05 Eff TF/s`** FP16 (`3.35×` HW peak); `1,029.9 Eff GF/s` NEON FP32; `817.9 Eff GF/s` NEON `W8A8` |
| **Spacetime $\mathrm{Cl}(3,1)$** | `16` | $M_4(\mathbb{R})$ (Stage 1 Maehara–Murota) | `16×` | `256 → 64 / 64` (`4.00×` cut) | **`49.3 Eff TF/s`** FP16 (`3.11×` vs MPS Naive); 30-epoch training **`4.15×`** faster (`M4 Packed`) & `0.0 MB` scratch (`1D Tile-Fused`) |
| **Dual Numbers $\mathbb{R}[\varepsilon]/(\varepsilon^2)$** | `2` | $\mathbb{R} \oplus \varepsilon\mathbb{R}$ (Stage 1B Bremner) | `2×` | `4 → 3 / 3` | Blind $O(2)$-scrambled GPU parity `PASS` |
| **Dual Quaternions $\mathbb{D}\mathbb{H}$ (`SE(3)`)** | `8` | $\mathbb{H} \oplus \varepsilon\mathbb{H}$ (Stage 1B Bremner) | `8×` | `64 → 48 / 24` | **`45.71 Eff TF/s`** FP16 (`Persist-V Bat8M`), blind $O(8)$-scrambled `PASS` |
| **3D PGA $\mathrm{Cl}(3,0,1)$** | `16` | $M_2(\mathbb{C}) \oplus e_0 M_2(\mathbb{C})$ (Stage 1B skew-dual) | `16×` | `256 → 96 / 72` (`3.56×` cut) | **`68.83 Eff TF/s`** FP16 (`Persist`), auto-discovered grade involution $\tau \in O(8)$ |
| **Octonions $\mathbb{O}$** *(non-associative)* | `8` | $\mathbb{H} \oplus \ell\mathbb{H}$ (Stage 1C Cayley–Dickson) | `8×` | `64 → 64 / 32` (`-50%`, beats `40`) | `19.3 Eff TF/s` FP16 (`MPS-Factored`); exact `tensor_err = 0.0`; fail-closed `C4-POLAR` guard |

Plus **arbitrary user-defined `.wb` algebra specs** (e.g., `examples/split_complex.wb`, `examples/cl20.wb`, `examples/pga2d.wb`, `examples/cyclic_c3.wb`, `examples/cl31.wb`) with fail-closed rejection of unsupported non-square-zero radicals (`examples/bad_rx3.wb`).

---

## Quickstart

Zero external dependencies (pure C++20 + macOS Apple Metal / Accelerate frameworks):

```bash
# 1. Run all 14 cross-phase verification suites (Phases 0..12 + Lean 4 kernel gate + clean-release hygiene gate)
make test

# 2. Run strict sanitizer suite (12 binaries: UBSan + BoundsSan + libc++-debug + MallocGuardEdges/MallocScribble)
make test-sanitizers

# 2b. Independently run the Lean v4.34.1 formal certificate & constructive axiom audit
make verify-lean

# 3. Run the zero-spill multi-objective schedule autotuner (-fno-exceptions -fno-rtti)
./build/wb_autotune --default-sweep --out build/my_lock.json

# 4. Generate a standalone multi-backend bundle (Apple Metal 4 + ARM64 NEON + CUDA + C11 ABI + Lockfile)
./build/wb_compile build/my_bundle --all --with-radical --cuda --phase7 --phase9 --autotune-lock build/my_lock.json

# 5. Or compile custom .wb algebra specs directly
./build/wb_compile build/my_custom --with-radical \
  --spec examples/split_complex.wb \
  --spec examples/cl20.wb \
  --spec examples/pga2d.wb \
  --spec examples/cyclic_c3.wb
```

Example `.wb` specification (`examples/pga2d.wb` — 2D Projective Geometric Algebra $\mathrm{Cl}(2,0,1)$):
```text
name Cl(2,0,1)
slug pga2d
clifford 2 0 1
```

---

## Compiler Pipeline Architecture

1. **Stage 0 — Axiom & Involution Verifier:** Checks associativity, unitality, and $*$-involution closure ($L_x^\top \in \mathcal{A}$) in compile-time FP64.
2. **Stage 1 / 1B / 1C — Automatic Orthogonal Algebraic Factorization ($\kappa_2 = 1$):**
   - **Stage 1 (Semisimple $*$-algebras):** Numerical orthogonal Wedderburn–Artin splitting (**Maehara & Murota, 2010/2011**) with compile-time Butterfly CSE (`emit_lincomb_block_cse`).
   - **Stage 1B (Square-zero radicals $\mathcal{N}^2 = 0$):** Dickson–Cartan trace-form kernel $\mathrm{Rad}(\mathcal{A}) = \ker(G)$ (**Bremner, `arXiv:1008.2006`**) + polar-orthogonalized skew-dual generator ($J, \tau \in O(s)$).
   - **Stage 1C (Non-associative Cayley–Dickson):** Exact rank `R(O) = 32/64` Octonion tensor via `4 × Howell–Lafon 8M`.
3. **Stage 2 — Division-Algebra Lowering & Sub-Byte Quantization:** Higham-gated `STABLE` (`4M`/`16M`) vs `MIN_MUL` (`3M`/`8M`, **Van Zee & Smith 2017**, **Howell & Lafon 1975**), plus clean-room `NF4_G32` (Dettmers 2023), `NF3_G16_U8` (Lloyd–Max), and Blackwell `sm_120a` `NVFP4_G16` (PTX ISA 8.7 `mxf4nvf4`).
4. **Stage 3 — Automatic Exact Adjoints & Orthogonal `C4-POLAR`:** **Bürgisser–Clausen–Shokrollahi (1997)** cyclic-transpose duality for exact `bwd_dA`/`bwd_dB`, plus native upper-triangle Hermitian `HERK`/`HERSQ` + fused `AOL` (`arXiv:2512.04632`) + `Polar Express` (`arXiv:2505.16932`).
5. **Stage 4 — Zero-Spill Autotuner & Multi-Backend Codegen:** Emits self-contained `wedderburn_abi.h`, `wedderburn_c_api.h`, `wedderburn_cpu.h`, `wedderburn_kernels.metal`, `wedderburn_fused1d.metal`, `wedderburn_octonion.h`, `wedderburn_mps.h`, `wedderburn_cuda.cuh`, `wedderburn_cuda_cublas.cuh`, and `wb_schedule_lock.json`.

---

## Repository Map

- [LICENSE](./LICENSE) — `MIT + NO CLAUDE License (MITNC-1.0)`.
- [STATUS.md](./STATUS.md) — Live producer dashboard, contract matrix (`v0.1`–`v0.12`), and SHA-256 export registry.
- [OVERVIEW.md](./OVERVIEW.md) — Detailed compiler pipeline architecture and consumer integration contract.
- [ROADMAP.md](./ROADMAP.md) — Falsifiable phased roadmap (Phases 0–12).
- [ORGANIZATION.md](./ORGANIZATION.md) — Directory layout and engineering conventions.
- [AGENTS.md](./AGENTS.md) — Epistemic hygiene, provenance discipline, verification gates, and 5-class Hostile Review rules.
- [exports/cirnomars_v0.12/MANIFEST.md](./exports/cirnomars_v0.12/MANIFEST.md) — Latest locked standalone drop-in bundle (`v0.12`) with verified SHA-256 checksums and M5 Pro benchmarks.
- [research/README.md](./research/README.md) — Complete index of specifications (`research/specs/`) and experiment logs (`Exp 001`–`Exp 017`).
- [research/CREDITS.md](./research/CREDITS.md) — Canonical provenance & mathematical literature registry.
- [docs/CLOUD_NVIDIA_GOOGLE_GUIDE.md](./docs/CLOUD_NVIDIA_GOOGLE_GUIDE.md) — Runbook for cloud NVIDIA CUDA/cuBLAS benchmarking (`./tools/run_cuda_bench.sh`).
- [tools/verify_lean_certs.sh](./tools/verify_lean_certs.sh) — 3-layer Lean `v4.34.1` kernel & constructive axiom audit for [formal/lean4/](./formal/lean4/WedderburnCerts.lean).
- [tools/check_clean_release.sh](./tools/check_clean_release.sh) — Automated zero-PII, zero-path-leak, and SHA-256 manifest verification gate.
