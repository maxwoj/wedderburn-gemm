# `wedderburn-gemm` — Producer Status & CirnoMars Sync Dashboard

> **Role:** Single-file producer status tracker for companion consumer repository **`CirnoMars`** (`https://github.com/maxwoj/CirnoMars`, local `../MARS`).
> **Target Consumer Contract:** `../MARS/research/specs/wedderburn-gemm-contract.md` (**`CONTRACT_VERSION: v0.1`** / **`v0.2`** / **`v0.3`** consumer-zero-bridge + GPU `C4-POLAR` superset)
> **Last Updated:** `2026-12-27 20:15 CET`

---

## 1. Current State Summary

- **Active Phase:** **Phase 3 (`v0.3`, isolated worktree branch `phase3-v03`) `[PROVEN]` (`Exp 004`)!**
  - Built directly from profiling `CirnoMars Exp 020` without disturbing `main` or `v0.2`:
    1. **Auto-Generated Single-Pass Row-Major & FP32→FP16 Bridges** (`wb_rm_to_wb_<alg>_{f16,f32}`, `wb_wb_to_rm_<alg>_f32`, `wb_wbpack_<alg>_f32_to_f16`, generic `wb_rm_to_soa_*`/`wb_soa_to_rm_*`) — eliminates `MARS`'s manual `exp020_wb_bridge.metal` completely (`8/8 PASS`, `≤ 6.53e-07` FP32 / `≤ 3.51e-04` FP16).
    2. **Persistent Wedderburn-Space (`wb_space`) & `alpha/beta` Batched GEMMs** — flips `Cl(3,0)` `D=1344` from `0.70×` to **`1.30×` faster** than Dense M4 FP16 (`0.591 vs 0.766 ms`), `1344→2688` to **`1.45×`**, and `D=2688` to **`1.83×` faster** (`2.804 vs 5.130 ms`) with `8×` fewer weights.
    3. **Zero-Sync, Zero-Transpose On-GPU Metal 4 & Multi-Core NEON `C4-POLAR` `PolarNS5`** (`16/16 PASS`: `≤ 6.28e-07` GPU FP32 / NEON, `≤ 1.71e-03` GPU FP16 across square/tall/wide/zero) — **`10.4×–16.8×` faster than CPU in FP32** and **`33.5×–48.3×` faster than CPU (`2.66×–25.31×` faster than Dense Metal 4!) in FP16**: `Cl(3,0) D=1344` drops from `19.06 ms` (CPU) to **`0.395 ms`** (`9.55×` vs Dense); `Cl(3,0) D=2688` drops from `105.15 ms` to **`2.206 ms`** (`13.78×` vs Dense); `R[D4] D=2688` hits **`1.187 ms`** (`25.31×` vs Dense)!
- **Latest Exported Bundles for `CirnoMars`:**
  - **`exports/cirnomars_v0.3/`** *(on `phase3-v03` worktree — ready to swap into `CirnoMars` once current `v0.2` run finishes!)*:
    - `wedderburn_abi.h` — SHA-256 `b896add89d7384c9f651e5c059069c7c29fe0ef196ce5176c63a20c894f7fe58`
    - `wedderburn_cpu.h` — SHA-256 `975dcc45c6f8b282b1af9d8202c8be9ebf301980520c846b1600ab15538de377`
    - `wedderburn_kernels.metal` — SHA-256 `66f7179bed282004e2e5f24a1c17a4974b2421e4ad468028a2a7ce27e5a236de`
    - [MANIFEST.md](./exports/cirnomars_v0.3/MANIFEST.md)
  - **`exports/cirnomars_v0.2/`** & **`exports/cirnomars_v0.1/`** *(preserved byte-for-byte untouched)*
- **Previous Phase (`Exp 003`, `[PROVEN]`):** Full 4-algebra compiler (`30/30` gates `PASS`, `102.05 Eff TF/s` `R[D4]`, `47.88 Eff TF/s` `Cl(3,0)`, `1.03 Eff TF/s` NEON, blind $O(d)$-scrambled GPU proof).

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
| **`C7`** | Export drop-in bundles `exports/cirnomars_v0.1/`–`v0.3/` + SHA-256 `MANIFEST.md` | **`[PROVEN]`** | [v0.1](./exports/cirnomars_v0.1/MANIFEST.md), [v0.2](./exports/cirnomars_v0.2/MANIFEST.md), & [v0.3 MANIFEST](./exports/cirnomars_v0.3/MANIFEST.md) |

---

## 3. Ready-to-Paste Kickoff Prompt for Next Session (Phase 3 — `CirnoMars Exp 020` Integration)

When continuing in `../MARS` (`CirnoMars`), paste:

> Read `AGENTS.md`, `research/specs/wedderburn-gemm-contract.md`, and `../wedderburn-gemm/exports/cirnomars_v0.2/MANIFEST.md`. Import the verified `exports/cirnomars_v0.2/` bundle (`wedderburn_abi.h`, `wedderburn_cpu.h`, `wedderburn_kernels.metal`) into `prototypes/phase5/generated_wb/`, verify its SHA-256 checksums, and design `Exp 020a` (Quaternion $\mathbb{H}$, `4×` weight compression) and `Exp 020b` (Clifford $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$, `8×` weight compression with persistent Wedderburn-packed weights) controlled A/B ablations against our dense real baseline on `V3_spinD1_haar` at matched byte budget and matched effective width `D`.
