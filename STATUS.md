# `wedderburn-gemm` — Producer Status & CirnoMars Sync Dashboard

> **Role:** Single-file producer status tracker for companion consumer repository **`CirnoMars`** (`https://github.com/maxwoj/CirnoMars`, local `../MARS`).
> **Target Consumer Contract:** `../MARS/research/specs/wedderburn-gemm-contract.md` (**`CONTRACT_VERSION: v0.1`** – **`v0.5`** superset)
> **Last Updated:** `2026-12-29 22:55 CET`

---

## 1. Current State Summary

- **Active Phase:** **Phase 7 Complete on `main` (`Exp 012`) — 1-Dispatch Tile-Fused Kernels, Non-Associative Octonions (`R=32/64`), Spacetime `Cl(3,1)`, & Optional `wedderburn_mps.h` Plug-In!**
  - **Phase 7 (`Exp 012`):** Stage 1C Cayley–Dickson **Octonions $\mathbb{O}$ (`R=32/64`, `-50%`, exact `tensor_err=0`, fail-closed `C4-POLAR`)** + **Spacetime $\mathrm{Cl}(3,1) \cong M_4(\mathbb{R})$ (`49.3 Eff TF/s` FP16, `16×` wt cut)** + **24 single-dispatch tile-fused Metal kernels (`0 B` scratch, `1` dispatch)** + optional **`src/wedderburn_mps.h`** (`51.0 TF/s` `R[D4]`, `49.3 TF/s` `Cl(3,1)`, `19.3 TF/s` `O`). On real 30-epoch `Cl(3,1)` Adam training (`D=256`), **`M4 Packed` runs in `0.507 s` FP16 (`4.15×` vs `MPS Bilin-64`) / `0.955 s` FP32 (`3.14×`)** and **`1D Tile-Fused` eliminates `100%` of scratch (`0.0 MB`) and cuts CPU dispatch overhead `61×` (`1.53 s → 0.025 s`)**.
  - **Phase 6B (`Exp 011`):** Gauss `3M` Spinor (`1.14×` faster `Spinor_D1824` `K=4` `F+B` via ZERO-`Q_hat` `32×64` `Hyb3M`, Higham `4.08e-04` safe) + `128-bit` `float4` Metal 4 epilogues & `uint4` (`LDG.E.128`) CUDA WMMA loads (`8×` fewer LDGs) + Butterfly CSE (`R[D4]` `56 → 38` terms, `1.47×` fewer ops) + single-stream single-GCD **ARM64 NEON `INT8` `SDOT` `M=1` decode** beating Dense across ALL algebras on `D=2688` 8-proj L2-residency (**`Spinor` `2.00×`**, **`QuatH` `2.28×`**, **`Cl(3,0)` `2.34×`**, **`R[D4]` `3.29×` / `817.9 Eff GF/s` single-proj!**).
  - **Phase 6A (`Exp 010`):** `50/50` CPU/CUDA-mock + `13/13` Metal 4 torture gates + `4/4` `UBSan/BoundsSan/libc++-debug/MallocGuardEdges` suites PASS (`0` warnings, `0` failures); fixed universal $O(d)$-invariant `scale_alpha` for non-uniform direct sums (`R ⊕ C ⊕ H`, `M_2(R) ⊕ C`).
  - **Phase 5B (`Exp 009`):** Production CUDA bundle (`wedderburn_cuda.cuh` + `wedderburn_cuda_cublas.cuh` + `exports/cirnomars_v0.5_cuda/` + `./tools/run_cuda_bench.sh`) verified `18/18 PASS` on host-mock and waiting on cloud NVIDIA hardware (`[HYPOTHESIS]`).
- **Latest Exported Bundles for `CirnoMars` (all merged & locked on `main`):**
  - **`exports/cirnomars_v0.7/`** *(Latest unified drop-in bundle — 100% backward-compatible superset of `v0.6`, adding `WB_ALGEBRAS[4]` Spacetime `Cl(3,1) ≅ M_4(R)`, standalone 1-dispatch tile-fused `wedderburn_fused1d.metal` [`0 B` scratch], Stage 1C Non-Associative Octonions `wedderburn_octonion.h` [`R=32/64`], and optional Apple `MPS-Factored` `wedderburn_mps.h` — [MANIFEST.md](./exports/cirnomars_v0.7/MANIFEST.md)):*
    - `wedderburn_abi.h` — SHA-256 `71eb73e54f98165670050cf6e7f15e03d1d96118b9c46bb63706d8e525c88b02`
    - `wedderburn_cpu.h` — SHA-256 `32e62c0a588d88555385297b3b1ead90ca702d327d6c56f2e408b0f5b9e1891d`
    - `wedderburn_kernels.metal` — SHA-256 `f351b06e05b409b202e25a62fa1520bb2239ed96443e4ec9789408d418005ad3`
    - `wedderburn_fused1d.metal` — SHA-256 `53f802b295d727697ca02acc539c2183f0122603162e69a96fe8b45e4f434d0e`
    - `wedderburn_octonion.h` — SHA-256 `1a62c9d03cc3a8cba095bc57b1bd5417c4e6e0ea8a65465ba9b7f948fae813b0`
    - `wedderburn_mps.h` — SHA-256 `977e2b1b6c8340d8fea093217734138552287f0bff2eecad1e98710fa3ef00c1`
    - `wedderburn_cuda.cuh` — SHA-256 `1774dccdb1eaddffe90c3b3e39ed4256c840bd1a7c566ec4025febfd1c8c7dfe`
    - `wedderburn_cuda_cublas.cuh` — SHA-256 `40eaff8ca99b6c440eb37f93da04cbba1ebf3ebc9aad0cc143629a04a2491ce9`
  - **`exports/cirnomars_v0.6/`** *(locked Phase 6B unified bundle — [MANIFEST.md](./exports/cirnomars_v0.6/MANIFEST.md))*
  - **`exports/cirnomars_v0.5_cuda/`** *(locked Phase 5B CUDA bundle — [MANIFEST.md](./exports/cirnomars_v0.5_cuda/MANIFEST.md))*
  - **`exports/cirnomars_v0.5/`** *(locked, adopted by `CirnoMars` — [MANIFEST.md](./exports/cirnomars_v0.5/MANIFEST.md))*
  - **`exports/cirnomars_v0.1/`–`v0.4/`** *(locked, untouched)*

---

## 2. `CirnoMars` Contract Checklist (`CONTRACT_VERSION v0.1 / v0.2`)

| Contract Item | Requirement Summary | Status | Evidence / Experiment Log |
| :---: | :--- | :---: | :--- |
| **`C1-P2`** | Complex $\mathbb{C}$ (`n=2`) orthogonal Wedderburn + 3M/4M lowering | **`[PROVEN]`** | [Exp 001](./research/experiments/001-phase0-fp64-wedderburn.md), [Exp 002](./research/experiments/002-phase2-metal-neon-mvp.md), [Exp 003](./research/experiments/003-phase2b-all-algebras.md): `27.65 TF/s` (`91% ALU`), `8.17 TF/s` FP32 |
| **`C1-P0`** | **Quaternions $\mathbb{H}$ (`n=4`) — MVP for `CirnoMars Exp 020a`** | **`[PROVEN]`** | [Exp 002](./research/experiments/002-phase2-metal-neon-mvp.md), [Exp 003](./research/experiments/003-phase2b-all-algebras.md): `34.03 TF/s` (`8M`) / `29.61 TF/s` (`16M` Higham-safe), `12.38 TF/s` FP32, `4×` weight cut |
| **`C1-P1`** | **Clifford $\mathrm{Cl}(3,0)$ (`n=8`, $\cong M_2(\mathbb{C})$) — for `Exp 020b`** | **`[PROVEN]`** | [Exp 003](./research/experiments/003-phase2b-all-algebras.md): `47.88 Eff TF/s` (`m4_fp16`), `16.59 Eff TF/s` (`fp32_minmul`), `659.3 GF/s` NEON, `8×` weight cut, `62.5%` sparse $F$, blind $O(8)$-scrambled GPU `PASS` |
| **`C1-P3`** | Dihedral $\mathbb{R}[D_4]$ (`n=8`, $\cong \mathbb{R}^4 \oplus M_2(\mathbb{R})$) | **`[PROVEN]`** | [Exp 003](./research/experiments/003-phase2b-all-algebras.md): **`102.05 Eff TF/s`** (`m4_fp16`, `3.35×` HW peak), **`33.47 Eff TF/s`** (`fp32`), **`1,029.9 GF/s`** NEON, `5.33×` cut, blind $O(8)$-scrambled GPU `PASS` |
| **`C2` / `C3`** | SoA-component `[n][R*C]` layout + CirnoMars shapes + unaligned `(103, 99, 19)` | **`[PROVEN]`** | [Exp 002](./research/experiments/002-phase2-metal-neon-mvp.md), [Exp 003](./research/experiments/003-phase2b-all-algebras.md): all 4 algebras verified on `(103,99,19)`, `1024^3`, and `C6` shapes |
| **`C4-FWD`** | `wb_gemm_fwd_<alg>_<prec>` + Packed Block-Wedderburn (`fp32`, `sg_fp16`, `m4_fp16`) | **`[PROVEN]`** | [Exp 003](./research/experiments/003-phase2b-all-algebras.md): vectorized `half2`/`float2` pack/unpack + `WB_ALGEBRAS` metadata ABI |
| **`C4-BWD`** | Exact automatic backward `bwd_dA` & `bwd_dB` (`beta=0` & `beta=1`) | **`[PROVEN]`** | [Exp 003](./research/experiments/003-phase2b-all-algebras.md): all 4 algebras + 3 blind $O(d)$-scrambled algebras `PASS` (`< 6.62e-7` FP32, `< 5.95e-4` FP16, CS-dot + GPU FD) |
| **`C4-CPU`** | Header-only `wedderburn_cpu.h`: FP64 reference + multi-core ARM64 NEON | **`[PROVEN]`** | [Exp 003](./research/experiments/003-phase2b-all-algebras.md): all 4 algebras `< 5.98e-7`; up to `1,029.9 Eff GFLOP/s` (`R[D4]`) & `659.3 Eff GFLOP/s` (`Cl(3,0)`) |
| **`C4-POLAR`** | Orthogonal Wedderburn block-independence of `PolarNS5` (`4×–42.7×` FLOP cut) | **`[PROVEN]`** | [Exp 001](./research/experiments/001-phase0-fp64-wedderburn.md) (FP64) & [Exp 004](./research/experiments/004-phase3-v03-bridges-polar-gpu.md) (**On-GPU Metal 4 + NEON**: `16/16 PASS`, `33.5×–48.3×` faster than CPU, **`2.66×–25.31×` faster than Dense M4**!) |
| **`C5`** | Numerical gates: FP64 `< 1e-12`, FP32 `< 1e-6`, FP16→FP32 `< 2e-3`, dot + FD | **`[PROVEN]`** | [Exp 003](./research/experiments/003-phase2b-all-algebras.md) (`30/30 PASS`) & [Exp 004](./research/experiments/004-phase3-v03-bridges-polar-gpu.md) (`24/24 PASS`, `0` failures) |
| **`C6`** | Apple M5 Pro roofline: `≤ 5%` WtBW + beat dense on `CirnoMars` shapes | **`[PROVEN]`** | [Exp 003](./research/experiments/003-phase2b-all-algebras.md) & [Exp 004](./research/experiments/004-phase3-v03-bridges-polar-gpu.md): WtBW `0.15%–4.5%`; Persistent $M_2(\mathbb{C})$ `Cl(3,0)` beats Dense M4 FP16 at **ALL** `CirnoMars` widths (`D=1344`: `1.30×`, `1344→2688`: `1.45×`, `D=2688`: `1.83×`) with `8×` fewer weights! |
| **`C7`** | Export drop-in bundles `exports/cirnomars_v0.1/`–`v0.5/` + SHA-256 `MANIFEST.md` | **`[PROVEN]`** | [v0.1](./exports/cirnomars_v0.1/MANIFEST.md) – [v0.4](./exports/cirnomars_v0.4/MANIFEST.md) & [v0.5 MANIFEST](./exports/cirnomars_v0.5/MANIFEST.md) |
| **`Phase 4B`** | Bremner non-semisimple radical quotient (`Dual`, `DH(SE3)`, `3D PGA Cl(3,0,1)`) | **`[PROVEN]`** | [Exp 006](./research/experiments/006-phase4b-bremner-radical-pga.md): `6/6` Stage 1B + `14/14` GPU parity PASS (incl. blind $O(16)$-scrambled `Cl(3,0,1)_rot`), **`66.09 Eff TF/s`** on `3D PGA` (`16×` wt cut) & **`37.29 Eff TF/s`** on `DH(SE3)` |
| **`Phase 5A`** | `v0.5` Fused `RM ↔ Howell–Lafon 8M` & Zero-`Q_hat` `QuatH` (`Hyb8M`) | **`[PROVEN]`** | [Exp 007](./research/experiments/007-phase5a-v05-fused-8m-quath.md): `8/8` parity PASS, Higham $S^{11} \times \mathrm{Polar}(\mathbb{H})$ `4.12e-04`, **`1.48×` faster `QuatH_D2496` `F+B`** (`327.3` vs `483.9 ms`, beats `Dense_D2496`!) |
| **`Phase 5C`** | General `.wb` CLI + Auto-Classifying Semisimple/Radical + Fused `8M` `DH` | **`[PROVEN]`** | [Exp 008](./research/experiments/008-phase5c-general-cli-radical.md): `11/11` GPU parity PASS (`SplitComplex`, `Cl(2,0)`, `R[C_3]`, `2D PGA`, `DH`, `3D PGA`), fail-closed `bad_rx3.wb`, **`60.62 Eff TF/s`** `2D PGA` & **`45.71 Eff TF/s`** `DH(SE3)` |
| **`Phase 5B`** | Portable NVIDIA CUDA / Double-Buffered WMMA + `cuBLAS` Plug-In + `C4-POLAR` (`--cuda`) | **`[PROVEN]` (IR/Mock) / `[HYPOTHESIS]` (NVIDIA)** | [Exp 009](./research/experiments/009-phase5b-cuda-codegen.md): `wedderburn_cuda.cuh` + `wedderburn_cuda_cublas.cuh` pass `-Werror` + `std::barrier` WMMA & Column-Major cuBLAS host mock (**`17/17 PASS`**), exported at [v0.5_cuda](./exports/cirnomars_v0.5_cuda/MANIFEST.md); run `./tools/run_cuda_bench.sh` via [CLOUD_NVIDIA_GOOGLE_GUIDE.md](./docs/CLOUD_NVIDIA_GOOGLE_GUIDE.md) |
| **`Phase 6A`** | Adversarial Torture Suite (`NaN`, Edge Tiles, Exotic Algebras, Degenerate `PolarNS5`) & Sanitizers | **`[PROVEN]`** | [Exp 010](./research/experiments/010-phase6a-torture-sanitizers.md): `50/50` CPU/CUDA-mock + `13/13` Metal 4 + `4/4` `UBSan/BoundsSan/libc++-debug/MallocGuardEdges` PASS (`0` failures); caught & fixed universal `scale_alpha` for non-uniform direct sums (`R ⊕ C ⊕ H`, `M_2(R) ⊕ C`) |
| **`Phase 6B`** | Gauss `3M` Spinor/`Cl(3,0)`, `128-bit` Epilogues & WMMA `uint4`, NEON `INT8` `SDOT` `M=1` GEMV, Butterfly CSE | **`[PROVEN]`** | [Exp 011](./research/experiments/011-phase6b-3m-spinor-vec128-neon-sdot.md): `11/11` Metal 4/NEON + `18/18` CUDA mock + `4/4` sanitizers PASS; `Spinor_D1824` `Hyb3M` **`1.14×`** vs `4M`, `R[D4]` CSE `56→38` terms, 8-proj `D=2688` `M=1` `W8A8` `SDOT` beats Dense **`2.00×–3.29×`** (up to `817.9 Eff GF/s`!) |
| **`Phase 7`** | 1-Dispatch Tile-Fused Metal (`0 B` Scratch), Stage 1C Octonions (`R=32/64`), Spacetime `Cl(3,1)`, `wedderburn_mps.h`, 30-Epoch Training Audit | **`[PROVEN]`** | [Exp 012](./research/experiments/012-phase7-fused1d-octonion-mps.md): `24/24` 1D-fused + `6/6` MPS-Factored + FP64 + `test-sanitizers` PASS; `1024^3` hits **`51.0 TF/s`** (`R[D4]`) & **`49.3 TF/s`** (`Cl(3,1)`); 30-epoch `Cl(3,1)` training **`0.507 s`** (`M4 Packed`, `4.15×`) & **`0.0 MB` scratch / `0.025 s` CPU dispatch** (`1D Tile-Fused`, `R²=0.9838` FP32 parity) |

---

## 3. Ready-to-Paste Kickoff Prompt for Next Session (Phase 3 — `CirnoMars Exp 020` Integration)

When continuing in `../MARS` (`CirnoMars`), paste:

> Read `AGENTS.md`, `research/specs/wedderburn-gemm-contract.md`, and `../wedderburn-gemm/exports/cirnomars_v0.2/MANIFEST.md`. Import the verified `exports/cirnomars_v0.2/` bundle (`wedderburn_abi.h`, `wedderburn_cpu.h`, `wedderburn_kernels.metal`) into `prototypes/phase5/generated_wb/`, verify its SHA-256 checksums, and design `Exp 020a` (Quaternion $\mathbb{H}$, `4×` weight compression) and `Exp 020b` (Clifford $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$, `8×` weight compression with persistent Wedderburn-packed weights) controlled A/B ablations against our dense real baseline on `V3_spinD1_haar` at matched byte budget and matched effective width `D`.
