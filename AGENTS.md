# wedderburn-gemm — Agent & Research Discipline Rules

This file is the single source of truth for mathematical, engineering, and scientific discipline in `wedderburn-gemm`. Every human contributor and AI agent working in this repository must follow these rules.

---

## 1. Epistemic Hygiene (Proven Truth vs. Unproven Postulate)

Never blur the boundary between empirically verified code/telemetry and unverified mathematical proposals or external self-reported numbers. Every claim, algorithm, or benchmark section **must** carry an explicit epistemic status tag:

- **`[PROVEN]`** — Verified by runnable code, deterministic tests, or reproducible hardware telemetry in this repository (cite exact file, command, and experiment log).
- **`[HYPOTHESIS]`** — A concrete mathematical or compiler-engineering proposal with a defined falsification gate, not yet implemented or benchmarked here.
- **`[SPECULATIVE]`** — Early algebraic intuition or exploratory idea not yet formalized into a falsifiable experiment.
- **`[QUARANTINED]`** — Rejected or deferred approaches (e.g., RL/TVM auto-tuning, unconditioned FP16 `min_mul` cancellation paths) documented so we do not repeat dead ends.

**Hard rules:**
1. Never cite a paper or arXiv ID without verifying its exact title, authors, and relevance first.
2. Record negative results, precision failures, and slower-than-baseline kernels faithfully in `research/experiments/`. Never silently delete failed runs.
3. Update `OVERVIEW.md` and `ROADMAP.md` whenever a `[HYPOTHESIS]` is promoted to `[PROVEN]` or falsified.

---

## 2. Strict Provenance & Attribution

Always distinguish whose math, benchmark, or code is being discussed or implemented:

- **`[OUR IDEA: wedderburn-gemm]`** — Clean-room C++20 compiler IR, algebraic passes, Metal/NEON/FP64 codegen, verifiers, and experiments written in this repository.
- **`[THIRD-PARTY]`** — External theorems, papers, or researcher benchmarks (always cite author/handle/source, e.g., Maehara & Murota 2010/2011, Bremner `arXiv:1008.2006`, Van Zee & Smith 2017, Higham 1992, Howell & Lafon 1975, de Groote 1975, Bürgisser–Clausen–Shokrollahi 1997, `@ElliotHaisee`, `@cirnosad`).
- **`[THIRD-PARTY → ADAPTED: wedderburn-gemm]`** — External algorithm modified for our compiler IR or Apple Silicon hardware (explicitly document what changed and why).

Track every external researcher, paper, and what we used vs. rejected in [research/CREDITS.md](./research/CREDITS.md).

---

## 3. Core Engineering Constraints

1. **Zero-Dependency Baremetal C++20:** The compiler core (`src/`) must build with standard C++20 + OS frameworks only (Apple Metal / Foundation / Accelerate where benchmarking backends). **Zero Python, zero PyTorch, zero TVM, zero external CAS/BLAS dependencies in the compiler core.**
2. **Exact Algebraic Ground Truth:** Every algebra is defined strictly by its structure-constant tensor $T_{ijk}$ ($e_i e_j = \sum_k T_{ijk} e_k$) and verified for associativity and $*$-involution closure before any factorization pass runs.
3. **Orthogonal Conditioning Discipline ($\kappa_2 = 1$):** Basis transforms targeting `FP16 → FP32` tensor cores (`simdgroup_matrix` / Metal 4 `mpp::tensor_ops`) must preserve orthogonal/unitary conditioning ($\kappa_2(Q) = 1$, exact power-of-2 or orthonormal scaling) to avoid Higham subtractive cancellation. Any `min_mul` (`3M`, `8M`) path must be precision-gated and verified against FP64.
4. **Clean-Room Isolation & `CirnoMars` Boundary:** Never copy unlicensed code from external posts or repos. Keep `wedderburn-gemm` standalone; export only clean, self-contained generated headers/shaders for `CirnoMars`.

---

## 4. Mandatory Verification Gates

No generated kernel or algebraic pass may be marked `[PROVEN]` until it passes **all five** automated gates:

1. **Algebraic Axiom Gate:** Associativity $(e_i e_j) e_k = e_i (e_j e_k)$ and $*$-closure verified in FP64; orthogonal transform verified to $\|Q^\top Q - I\|_F < 10^{-12}$.
2. **10,000 Random Algebra Products Gate:** Exact FP64 oracle comparison (`< 1e-6` for FP32 `fma`/`min_mul`, `< 2e-3` for `FP16 → FP32` `simdgroup_matrix` / Metal 4).
3. **Unaligned GEMM Gate (`M=103, P=19, K=99`):** Catches all tile-boundary, padding, and tail-masking bugs (`< 1e-6` FP32, `< 2e-3` FP16).
4. **Automatic Backward / Adjoint Gate:** Centered FP64 finite-difference check of $\partial L / \partial A$ and $\partial L / \partial B$ across random projections (`fdMaxRel < 1e-4` FP32, `< 5e-3` FP16).
5. **Hardware Roofline Audit:** Measure GPU kernel time (`GPUStartTime..GPUEndTime`), effective vs. executed GFLOP/s, actual DRAM read GB/s, arithmetic intensity (`FLOP/B`), and `%ALU / %BW` against the measured empirical roofline of the local Apple Silicon GPU.

---

## 5. Experiment Logging & Mandatory Adversarial / Hostile Review

1. Every experiment gets a numbered log in `research/experiments/NNN-<slug>.md` using [000-template.md](./research/experiments/000-template.md).
2. Never commit compiled binaries, `.metallib`, or large logs (see `.gitignore`). This repository is licensed under **`MIT + NO CLAUDE License (MITNC-1.0)`** ([LICENSE](./LICENSE)) and must pass `./tools/check_clean_release.sh` before any public push.
3. Before promoting any result from `[HYPOTHESIS]` to `[PROVEN]`, write an explicit **5-Class Adversarial / Hostile Review** into the experiment log auditing:
   - **(1) Metric & Roofline Confounds** (effective vs. executed FLOPs, warmup/caching illusions, DRAM traffic accounting),
   - **(2) Baseline Fairness** (apples-to-apples vs. Apple MPS / Metal 4 dense GEMM on identical shapes & precision),
   - **(3) Numerical Stability & Conditioning** (ill-conditioned inputs, dynamic range skew in `FP16`, `min_mul` cancellation),
   - **(4) Boundary & Unaligned Edge Cases** (non-multiples of 8/16/32, `P=1` GEMV, batch=1, zero matrices),
   - **(5) Occam / Simplest-Explanation Test** (is the speedup genuinely from algebraic structure & reduced DRAM traffic, or just better tiling?).
