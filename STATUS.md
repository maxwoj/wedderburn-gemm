# `wedderburn-gemm` — Producer Status & CirnoMars Sync Dashboard

> **Role:** Single-file producer status tracker for companion consumer repository **`CirnoMars`** (`https://github.com/maxwoj/CirnoMars`, local `../MARS`).
> **Target Consumer Contract:** `../MARS/research/specs/wedderburn-gemm-contract.md` (**`CONTRACT_VERSION: v0.1`**)
> **Last Updated:** `2026-12-27 17:26 CET`

---

## 1. Current State Summary

- **Active Phase:** **Phase 0 Ready to Start** (repository, discipline, verified Maehara–Murota mathematical stack, and `CirnoMars v0.1` contract locked in; zero compiler source written yet).
- **Latest Exported Bundle for `CirnoMars`:** *None yet* (first MVP export target: `exports/cirnomars_v0.1/` covering **P0 Quaternions $\mathbb{H}$ + P2 Complex $\mathbb{C}$** with forward + exact automatic backward `dA, dB` on FP64, ARM64 NEON, and Apple Metal `simdgroup_matrix` / Metal 4).
- **External `@ElliotHaisee` Watch:** Checked `2026-12-27 17:24 CET` — `status/2137148907125637362` still has `0` replies and no public repo link; we are proceeding clean-room from verified peer-reviewed math.

---

## 2. `CirnoMars` Contract Checklist (`CONTRACT_VERSION v0.1`)

| Contract Item | Requirement Summary | Status | Evidence / Experiment Log |
| :---: | :--- | :---: | :--- |
| **`C1-P2`** | Complex $\mathbb{C}$ (`n=2`) orthogonal Wedderburn + 3M/4M lowering | `NOT STARTED` | — |
| **`C1-P0`** | **Quaternions $\mathbb{H}$ (`n=4`) — MVP for `CirnoMars Exp 020a`** | `NOT STARTED` | — |
| **`C1-P1`** | **Clifford $\mathrm{Cl}(3,0)$ (`n=8`, $\cong M_2(\mathbb{C})$) — for `Exp 020b`** | `NOT STARTED` | — |
| **`C1-P3`** | Dihedral $\mathbb{R}[D_4]$ (`n=8`, $\cong \mathbb{R}^4 \oplus M_2(\mathbb{R})$) | `NOT STARTED` | — |
| **`C2` / `C3`** | SoA-component `[n][R*C]` layout + CirnoMars shapes `(4096/6144, 336/672)` + unaligned `(103, 99, 19)` | `NOT STARTED` | — |
| **`C4-FWD`** | `wb_gemm_fwd_<alg>_<prec>` (`fp32`, `sg_fp16` / `m4_fp16`) + `WbGemmParams` (`alpha, beta`) | `NOT STARTED` | — |
| **`C4-BWD`** | Exact automatic backward `wb_gemm_bwd_dA_*` & `wb_gemm_bwd_dB_*` (`beta=0` & `beta=1`) | `NOT STARTED` | — |
| **`C4-CPU`** | Header-only `wedderburn_cpu.h`: FP64 reference + ARM64 NEON `M=1` / `M=64` inference (`FP32` + `INT8`) | `NOT STARTED` | — |
| **`C4-POLAR`** | Verify orthogonal Wedderburn block-independence of `PolarNS5` (`4×–8×` optimizer speedup theorem) | `NOT STARTED` | — |
| **`C5`** | Numerical gates: FP64 `< 1e-12`, FP32 `< 1e-6`, FP16→FP32 `< 2e-3`, adjoint dot identity + FD check | `NOT STARTED` | — |
| **`C6`** | Apple M5 Pro roofline (`MTLCommandBuffer` GPU time): beat dense `(6144,1344,1344)` or `D=2688` at `≤ 1.3×`, `≤ 5%` DRAM BW | `NOT STARTED` | — |
| **`C7`** | Export drop-in bundle `exports/cirnomars_v0.1/` + `MANIFEST.md` w/ SHA-256 checksums | `NOT STARTED` | — |

---

## 3. Ready-to-Paste Kickoff Prompt for a New `wedderburn-gemm` Session

When opening a fresh session in `wedderburn-gemm`, paste:

> Read `AGENTS.md`, `OVERVIEW.md`, `ROADMAP.md`, `STATUS.md`, and our consumer contract at `../MARS/research/specs/wedderburn-gemm-contract.md` (`CONTRACT_VERSION v0.1`). Let's start Phase 0: build the zero-dependency C++20 Maehara–Murota orthogonal Wedderburn–Artin decomposer + FP64 structure-constant & cyclic-transpose adjoint verifier (`C1`–`C5` FP64 gates) for $\mathbb{C}, \mathbb{H}, \mathrm{Cl}(3,0), \mathbb{R}[D_4]$, verify exact orthogonal `PolarNS5` block-diagonalization (`C4-POLAR`), log `research/experiments/001-phase0-fp64-wedderburn.md` with Hostile Review, and update `STATUS.md`.
