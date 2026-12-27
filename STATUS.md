# `wedderburn-gemm` — Producer Status & CirnoMars Sync Dashboard

> **Role:** Single-file producer status tracker for companion consumer repository **`CirnoMars`** (`https://github.com/maxwoj/CirnoMars`, local `../MARS`).
> **Target Consumer Contract:** `../MARS/research/specs/wedderburn-gemm-contract.md` (**`CONTRACT_VERSION: v0.1`** / **`v0.2`** / **`v0.3`** / **`v0.4`** minimal spinor-module superset)
> **Last Updated:** `2026-12-27 20:32 CET`

---

## 1. Current State Summary

- **Active Phase:** **Phase 4A (`v0.4`, branch `phase4-v04`) — Automatic Minimal Left Spinor-Module Action ($\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2 \cong \mathbb{R}^4$) `[PROVEN]` (`Exp 005`)!**
  - Automatically lowers simple $M_n(\mathbb{D})$ blocks ($n > 1$) onto minimal `4D` Pauli / $S^3 \cong SU(2)$ spinors (`WbSpinorDesc`, `wb_dispatch_spinor_*`, coalesced `float4`/`half2` $\mathbb{C}^2$ bridges, single-pass `wb_phi_pack_cl30_*`, exact `C4-POLAR-SPINOR` with $s_0 = 2\|W\|_F$, and FP64/NEON oracles): **`0` failures** across `matEq=0.00e+00`, `103×99×19` NEON/Metal 4, blind $O(8)$-scrambled `Cl(3,0)_rot ↷ C^2`, and `C4-POLAR-SPINOR` (`≤ 1.13e-06` GPU FP32).
  - Completes the full $S^3$ (`D=4H`) expressivity ladder for `CirnoMars Exp 020b`: Dense (`1×`) → `Cl(3,0) ↷ C^2` (`2×`, full $\mathrm{GL}(2,\mathbb{C})$, faster than $\mathbb{H}$!) → Quaternion $\mathbb{H}$ (`4×`) → Regular `Cl(3,0)` (`8×`, `1.32×–1.53×` faster than Dense FP16).
- **Latest Exported Bundles for `CirnoMars`:**
  - **`exports/cirnomars_v0.4/`** *(on branch `phase4-v04` — superset of `v0.3` adding minimal spinor-module $\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2$!)*:
    - `wedderburn_abi.h` — SHA-256 `f96c48dfbe607d57c09311a15cc50f9916e860352842cbb956da0351456b5705`
    - `wedderburn_cpu.h` — SHA-256 `54dc839a69f2c48f1d0bc9136cc307e113d0fb4548a26d9e2fc0d175bb3b1f59`
    - `wedderburn_kernels.metal` — SHA-256 `7123a3de4d9f135145dca3fc25ca9a9cccfe6823f89a0baeb6d0c379d9ad69d7`
    - [MANIFEST.md](./exports/cirnomars_v0.4/MANIFEST.md)
  - **`exports/cirnomars_v0.3/`** *(locked on branch `phase3-v03` `302d93f` — 100% of `CirnoMars` Section 8 wishlist!)*
  - **`exports/cirnomars_v0.2/`** & **`exports/cirnomars_v0.1/`** *(locked on `main` `87819ef`, untouched)*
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
