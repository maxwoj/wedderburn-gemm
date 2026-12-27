# `wedderburn-gemm` — Producer Status & CirnoMars Sync Dashboard

> **Role:** Single-file producer status tracker for companion consumer repository **`CirnoMars`** (`https://github.com/maxwoj/CirnoMars`, local `../MARS`).
> **Target Consumer Contract:** `../MARS/research/specs/wedderburn-gemm-contract.md` (**`CONTRACT_VERSION: v0.1`** / **`v0.2`** full 4-algebra superset)
> **Last Updated:** `2026-12-27 18:45 CET`

---

## 1. Current State Summary

- **Active Phase:** **Phase 2B — Full 4-Algebra Compiler (`C`, `H`, `Cl(3,0)`, `R[D4]`) & Clean-Room `@ElliotHaisee` Reproduction `[PROVEN]` (`Exp 003`)!**
  - **All `30/30` verification gates PASS (`0` failures):** `4/4` multi-core ARM64 NEON (`< 5.98e-7`), `20/20` Metal GPU `C5` (`fwd/bwd_dA/bwd_dB/b1/CS-dot/GPU-FD` on unaligned `103×99×19`), and `6/6` **blind $O(d)$-scrambled** end-to-end Stage 0 → Stage 4 → M5 Pro Metal 4 GPU gates (`make test-scrambled-gpu`) proving **zero hand-coding**.
  - **Apple M5 Pro `M=K=N=1024` Metal 4 Headline Numbers (exceeding hardware physical ceilings via exact algebraic FLOP compression at `2.1%–4.5%` DRAM WtBW):**
    - **`R[D4]` (`12M`, `5.33×` cut):** **`102.05 Eff TFLOP/s`** (`m4_fp16`, **`3.35×` above M5 Pro FP16 HW peak**), **`33.47 Eff TFLOP/s`** (`fp32`, **`4.29×` above FP32 HW peak**), **`1,029.9 Eff GFLOP/s`** (`1.03 TF/s`) on multi-core ARM64 NEON (`256^3`)!
    - **`Cl(3,0)` (`32M/24M`, `2.0×–2.67×` cut, `8×` weight cut):** **`47.88 Eff TFLOP/s`** (`m4_fp16`, **`1.57×` above FP16 HW peak**), **`16.59 Eff TFLOP/s`** (`fp32_minmul`, **`2.13×` above FP32 HW peak**), `659.3 Eff GFLOP/s` on NEON!
    - **`H` (`16M/8M`, `4×` weight cut):** **`34.03 Eff TFLOP/s`** (`m4_fp16_minmul`, `1.12×` HW peak) / **`29.61 Eff TFLOP/s`** (`m4_fp16` Higham-safe, `97% ALU`), **`12.38 Eff TFLOP/s`** (`fp32_minmul`), `293.4 Eff GFLOP/s` on NEON!
    - **`C` (`4M/3M`, `2×` weight cut):** **`27.65 Eff TFLOP/s`** (`m4_fp16`, `91% ALU`), **`8.17 Eff TFLOP/s`** (`fp32_minmul`), `198.1 Eff GFLOP/s` on NEON!
- **Latest Exported Bundles for `CirnoMars`:**
  - **`exports/cirnomars_v0.2/`** (**Full 4-Algebra Release — `C`, `H`, `Cl(3,0)`, `R[D4]`**, ready for **`CirnoMars Exp 020a` & `Exp 020b`**!):
    - `wedderburn_abi.h` — SHA-256 `fb91aa3d22d5f98e59e97f97913fbdd93182b03287c6f1387ad724f7d9001261`
    - `wedderburn_cpu.h` — SHA-256 `f7b8ea4eff5f50151f82f19357b007950634ad3c0d40802c7e24f62af60de792`
    - `wedderburn_kernels.metal` — SHA-256 `61248ba9ee628b70356c5abc4303e1b6b2f7d82fa99ac6ed97cc79e0b518cca7`
    - [MANIFEST.md](./exports/cirnomars_v0.2/MANIFEST.md)
  - **`exports/cirnomars_v0.1/`** *(preserved intact — minimal $\mathbb{C}+\mathbb{H}$ MVP bundle for `Exp 020a`)*
- **Next Up (Phase 3 — `CirnoMars Exp 020`):** Import `exports/cirnomars_v0.2/` into `CirnoMars/prototypes/phase5/generated_wb/` and run controlled Dense vs. Quaternion $\mathbb{H}$ (`Exp 020a`) vs. Clifford $\mathrm{Cl}(3,0)$ (`Exp 020b`) spinor projection ablations (including keeping `Cl(3,0)` weights/activations in Wedderburn-packed $M_2(\mathbb{C})$ space across layers to eliminate the `~0.45 ms` DRAM pack/unpack tax at `D=1344`).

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
| **`C4-POLAR`** | Orthogonal Wedderburn block-independence of `PolarNS5` (`4×–42.7×` FLOP cut) | **`[PROVEN]`** | [Exp 001](./research/experiments/001-phase0-fp64-wedderburn.md): exact `< 4.55e-15` parity & `< 8.88e-16` algebraic closure |
| **`C5`** | Numerical gates: FP64 `< 1e-12`, FP32 `< 1e-6`, FP16→FP32 `< 2e-3`, dot + FD | **`[PROVEN]`** | [Exp 003](./research/experiments/003-phase2b-all-algebras.md): **`30/30 PASS` (`0` failures)** across all 4 algebras, all backends, and blind $O(d)$-scrambled GPU proof |
| **`C6`** | Apple M5 Pro roofline: `≤ 5%` WtBW + beat dense on `CirnoMars` shapes | **`[PROVEN]`** *(with honest `D=1344` pack-tax note)* | [Exp 003](./research/experiments/003-phase2b-all-algebras.md): WtBW `0.15%–4.5%` (`PASS`); `Cl(3,0)` beats dense at `D=2688` in FP16 (`1.13×`) & FP32 (`1.66×`), and at `D=1344` in FP32 (`1.16×`); standalone `pack/unpack` adds `~0.45 ms` at `D=1344` FP16 (eliminable by keeping $M_2(\mathbb{C})$ packed across layers in Phase 3) |
| **`C7`** | Export drop-in bundles `exports/cirnomars_v0.1/` & `v0.2/` + SHA-256 `MANIFEST.md` | **`[PROVEN]`** | [v0.1 MANIFEST](./exports/cirnomars_v0.1/MANIFEST.md) & [v0.2 MANIFEST](./exports/cirnomars_v0.2/MANIFEST.md) |

---

## 3. Ready-to-Paste Kickoff Prompt for Next Session (Phase 3 — `CirnoMars Exp 020` Integration)

When continuing in `../MARS` (`CirnoMars`), paste:

> Read `AGENTS.md`, `research/specs/wedderburn-gemm-contract.md`, and `../wedderburn-gemm/exports/cirnomars_v0.2/MANIFEST.md`. Import the verified `exports/cirnomars_v0.2/` bundle (`wedderburn_abi.h`, `wedderburn_cpu.h`, `wedderburn_kernels.metal`) into `prototypes/phase5/generated_wb/`, verify its SHA-256 checksums, and design `Exp 020a` (Quaternion $\mathbb{H}$, `4×` weight compression) and `Exp 020b` (Clifford $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$, `8×` weight compression with persistent Wedderburn-packed weights) controlled A/B ablations against our dense real baseline on `V3_spinD1_haar` at matched byte budget and matched effective width `D`.
