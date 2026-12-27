# wedderburn-gemm — Research & Engineering Roadmap

> **Discipline:** Every phase has concrete falsification gates per [AGENTS.md](./AGENTS.md). No phase is promoted until its verification gates pass with full Hostile Review.
> **Clean-Room Reproduction North Star:** Independently reproduce and exceed the compiler concept demonstrated in `@ElliotHaisee`'s X post (`status/2137148907125637362`, tracked in [elliothaisee-x-notes.md](./research/notes/elliothaisee-x-notes.md)): a **zero-dependency C++20 general finite-dimensional algebra compiler** that factors arbitrary semisimple $*$-algebras ($\mathbb{C}$, $\mathbb{H}$, $\mathbb{R}[D_4]$, $\mathrm{Cl}(3,0)$, and custom $T_{ijk}$) and emits **verified FP64, multi-core ARM64 NEON, and Apple Metal (`FP32 fma`, `FP32 min_mul`, `simdgroup_matrix FP16`, and Apple M5 Metal 4 `mpp::tensor_ops`) fused GEMM kernels with automatic backward passes**, achieving `1%–4%` DRAM BW and true algebraic FLOP compression (`2×–5.33×`) on Apple Silicon.

---

## Phase 0 — Algebraic IR, Exact FP64 Oracle & Empirical Roofline (`[PROVEN]` — `Exp 001` & `Exp 002`)
- **Goal:** Establish rock-solid mathematical ground truth and hardware measurement infrastructure in pure zero-dependency C++20.
- **Deliverables:**
  1. `[PROVEN]` (`Exp 001`) Structure-constant IR `AlgebraSpec` (`T[d][d][d]`, `src/algebra_spec.hpp`) with built-in definitions for **$\mathbb{C}$ ($d=2$)**, **$\mathbb{H}$ ($d=4$)**, **$\mathbb{R}[D_4]$ ($d=8$)**, and **$\mathrm{Cl}(3,0)$ ($d=8$)** (plus arbitrary custom tables and $O(d)$ basis-scrambling tests).
  2. `[PROVEN]` (`Exp 001`) Automated FP64 associativity (`0.00e+00`), $*$-involution closure (`≤ 3.14e-16`), negative rejection (`Dual`, `BrokenH`), naive $O(d^2)$ reference GEMM + exact analytical adjoint oracle, and `C4-POLAR` exact orthogonal `PolarNS5` block-diagonalization & closure (`< 4.55e-15`).
  3. `[PROVEN]` (`Exp 002`, `benchmarks/roofline_metal.mm`) Empirical Apple M5 Pro Metal roofline probe (`274.5 GB/s` peak DRAM, `7.45 TFLOP/s` FP32 FMA, `7.80 TFLOP/s` M4 FP32, `30.46 TFLOP/s` M4 FP16→32, `111.0 FLOP/B` ridge, MPS & `cblas_sgemv` baselines).
- **Falsification Gate:** All 4 algebras pass associativity & $*$-closure to `< 1e-14` (`PASS`); FP64 adjoint matches centered finite differences to `< 1e-10` (`PASS`).

---

## Phase 1 — Orthogonal Wedderburn–Artin Compiler (`Maehara & Murota 2010/2011`) (`[PROVEN]` — `Exp 001` & `Exp 003`)
- **Goal:** Automatically factor any real matrix $*$-algebra into $\bigoplus_\lambda M_{n_\lambda}(\mathbb{D}_\lambda)$ via an orthogonal transform $Q \in O(d)$ ($\kappa_2 = 1$) in zero-dependency compile-time FP64 C++20.
- **Deliverables:**
  1. `[PROVEN]` (`Exp 001`, `src/linalg_fp64.hpp`) Pure C++20 FP64 cyclic Jacobi symmetric eigensolver + thin Householder QR + one-sided Jacobi SVD commutant nullspace solver (zero LAPACK dependency).
  2. `[PROVEN]` (`Exp 001`, `src/maehara_murota.hpp`) Automatic zero-handcoding discovery of $\mathbb{R}[D_4] \cong \mathbb{R}^4 \oplus M_2(\mathbb{R})$ (`64 → 12` real GEMMs, `0.55 ms`) and $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$ (`64 → 32 / 24` real GEMMs, `0.75 ms`) directly from raw structure constants — verified invariant under random $O(d)$ basis scrambling!
  3. `[PROVEN]` (`Exp 003`, Stage 1.5 sparse butterfly gauge alignment in `src/maehara_murota.hpp`) Automatic orthogonal gauge alignment snapping canonical $\mathbb{C}/\mathbb{H}$ to $F = I$ and $\mathrm{Cl}(3,0)$ to `24/64` nonzeros (`62.5%` sparse).
  4. `[PROVEN]` (`Exp 001`, `src/bilinear_plan.hpp`) Automatic bilinear $(U, V, W)$ cyclic-duality backward pass generator (**Bürgisser–Clausen–Shokrollahi 1997**) + exact **Howell–Lafon (1975)** 8M quaternion & 3M complex lowering.
- **Falsification Gate:** Auto-discovered decompositions match the FP64 naive oracle on `10,000` random products (`≤ 7.28e-14`) and unaligned `(103×99×19)` forward + backward GEMMs (`≤ 2.66e-14`) with $\|Q^\top Q - I\|_F \le 3.67\times 10^{-15}$ and $\kappa_2(F) = 1.000000000000$ (`PASS`).

---

## Phase 2A — Multi-Backend MVP Codegen ($\mathbb{C}$ & $\mathbb{H}$) & `CirnoMars v0.1` Export (`[PROVEN]` — `Exp 002`)
- **Goal:** Prove end-to-end Stage 4 codegen across FP64, ARM64 NEON, Apple Metal 3 `sg_fp16`, and Apple M5 Metal 4 `mpp::tensor_ops` for division-algebra leaves ($\mathbb{C}, \mathbb{H}$) and export `exports/cirnomars_v0.1/`.
- **Deliverables:**
  1. `[PROVEN]` (`Exp 002`, `src/codegen.hpp`, `src/wb_compile.cpp`) **Division-algebra leaf lowering:** Precision-gated **4M ($\mathbb{C}$) & 16M ($\mathbb{H}$)** for `FP16 → FP32` (`Higham 1992` verified on M5 Pro GPU: `2,640×–3,500×` skew protection) vs. **`min_mul` 3M ($\mathbb{C}$) & Howell–Lafon 8M ($\mathbb{H}$)** (`1.20×–1.85×` FP32 speedup, up to `10.23 TFLOP/s` effective FP32).
  2. `[PROVEN]` (`Exp 002`, `exports/cirnomars_v0.1/wedderburn_cpu.h`) **ARM64 NEON + GCD multi-core backend** (`M=1` FP32 & INT8 streaming + chunk GEMM, `< 4.59e-7`).
  3. `[PROVEN]` (`Exp 002`, `exports/cirnomars_v0.1/wedderburn_kernels.metal`) **Apple Metal 3 & 4 backend** emitting `fp32`, `fp32_minmul`, `sg_fp16`, `m4_fp16` (`29.47 TFLOP/s`, `97% ALU`, `0.3%–2.6%` WtBW), and `m4_fp16_minmul` with automatic cyclic-transpose `bwd_dA` & `bwd_dB` (`0` failures on `C5`).
- **Falsification Gate:** $\mathbb{C}, \mathbb{H}$ passed all `C5` gates (`< 7.03e-7` FP32, `< 6.37e-4` FP16, unaligned `103×99×19`, dot + GPU FD) and `≤ 2.6%` WtBW (`PASS`).

---

## Phase 2B — Full General-Algebra Compiler Reproduction (`C`, `H`, `R[D4]`, `Cl(3,0)` × All Backends) (`[PROVEN]` — `Exp 003`)
- **Goal:** Complete the clean-room reproduction of `@ElliotHaisee` (`status/2137148907125637362`) and surpass it on Apple M5 Pro Metal 4 by generalizing Stage 4 codegen from division-algebra leaves to **arbitrary Maehara–Murota Wedderburn–Artin block structures** ($\bigoplus_\lambda M_{n_\lambda}(\mathbb{D}_\lambda)$) with zero hand-coded algebra cases.
- **Deliverables:**
  1. `[PROVEN]` (`Exp 003`, `src/codegen.hpp`, `src/wb_compile.cpp`) **General Packed Block-Wedderburn Codegen (`F → ⊕ M_{n_λ}(D_λ) → F^T`):** Automatically emits FP64, **multi-core GCD ARM64 NEON (`fwd`, `bwd_dA`, `bwd_dB`)**, and **Apple Metal (`fp32`, `fp32_minmul`, `sg_fp16`, `m4_fp16`, `m4_fp16_minmul`)** with coalesced `half2`/`float2` `n=2` pack/unpack and `WB_ALGEBRAS` metadata dispatch — verified on `C`, `H`, `Cl(3,0)`, `R[D4]`, AND **blindly $O(d)$-scrambled** `H_rot`, `Cl(3,0)_rot`, `R[D4]_rot` (`tests/test_scrambled_gpu.mm`).
  2. `[PROVEN]` (`Exp 003`, `src/maehara_murota.hpp`) **Sparse Butterfly Gauge Alignment (Stage 1.5):** `Cl(3,0)` $F$ snapped to `24/64` nonzeros (`62.5%` sparse) and canonical `C`/`H` to $F = I$; `R[D4]` pack/unpack hits `238–243 GB/s` (`87%–88%` peak DRAM).
  3. `[PROVEN]` (`Exp 003`, `benchmarks/bench_all_algebras.mm`, `make bench-all`) **Unified Reproduction Dashboard & `exports/cirnomars_v0.2/`:** All `30/30` verification gates `PASS` (`0` failures); Apple M5 Pro `1024^3` hits **`47.88 Eff TF/s`** on `Cl(3,0)` (`2.1% WtBW`), **`102.05 Eff TF/s`** on `R[D4]` (`4.5% WtBW`, **`3.35×` HW FP16 peak**), **`33.47 Eff TF/s`** FP32 on `R[D4]` (`4.29×` HW FP32 peak), and **`1,029.9 Eff GFLOP/s`** (`1.03 TF/s`) on multi-core NEON!
- **Falsification Gate (`Exp 003`):** `30/30` numerical parity gates `PASS` (`0` failures); super-hardware-peak Effective TFLOP/s confirmed on `H` (`34.03`), `Cl(3,0)` (`47.88`), and `R[D4]` (`102.05`) at `2.1%–4.5%` WtBW (`PASS`). *(Honest Hostile-Review finding: standalone `Cl(3,0)` `pack/unpack` adds `~0.45 ms` at `D=1344` FP16 on M5 Pro's `111 FLOP/B` ridge, making `D=2688` `1.13×` faster than dense FP16 while `D=1344` is `0.72×` — to be eliminated in Phase 3 by persistent Wedderburn-packed weights/activations.)*

---

## Phase 3A — Consumer Zero-Bridge, Persistent Wedderburn-Space & On-GPU `C4-POLAR` `PolarNS5` (`v0.3`) (`[PROVEN]` — `Exp 004`)
- **Goal:** Eliminate all manual consumer glue exposed by `CirnoMars Exp 020` (`exp020_wb_bridge.metal`, repeated weight cast/pack, and CPU-side `PolarNS5`) in an isolated `phase3-v03` worktree without disturbing `main` / `v0.2`.
- **Deliverables:**
  1. `[PROVEN]` (`Exp 004`, `src/codegen.hpp`) **Auto-Generated Single-Pass Row-Major & FP32→FP16 Bridges:** `wb_rm_to_wb_<alg>_{f16,f32}`, `wb_wb_to_rm_<alg>_f32`, `wb_wbpack_<alg>_f32_to_f16`, plus generic `wb_rm_to_soa_*` / `wb_soa_to_rm_*` (`8/8 PASS`, `≤ 6.53e-07` FP32 / `≤ 3.51e-04` FP16).
  2. `[PROVEN]` (`Exp 004`) **Persistent Wedderburn-Space (`wb_space`) & `alpha/beta` Batched GEMMs:** Flips `Cl(3,0)` to **`1.30×` (`D=1344`), `1.45×` (`1344→2688`), and `1.83×` (`D=2688`) faster** than Dense M4 FP16 with `8×` fewer weights.
  3. `[PROVEN]` (`Exp 004`) **Zero-Sync, Zero-Transpose On-GPU Metal 4 & NEON `C4-POLAR` `PolarNS5`:** `16/16 PASS` (`≤ 6.28e-07` GPU FP32/NEON, `≤ 1.71e-03` GPU FP16); **`33.5×–48.3×` faster than CPU NEON** and **`2.66×–25.31×` faster than Dense Metal 4 `PolarNS5`** (`Cl(3,0) D=1344`: `0.395 ms` vs `19.06 ms` CPU / `3.777 ms` Dense).
  4. `[PROVEN]` (`Exp 004`) Exported **`exports/cirnomars_v0.3/`** with SHA-256 `MANIFEST.md` and clean drop-in swap guide.

## Phase 3B — `CirnoMars` Neural Training Integration (`Exp 020`: Algebraic Spinor Projections) (`[IN PROGRESS in MARS]`)
- **Goal:** Export clean standalone `generated/` headers & `.metal` shaders into `CirnoMars` and run controlled ablations replacing dense real projections (`W_q, W_k, W_v, W_gl_out, P_mid, W_up, W_dn, Q_out`) with **Quaternion $\mathbb{H}$ (`4×` smaller)** and **Clifford $\mathrm{Cl}(3,0)$ (`8×` smaller)** projections (including $\mathrm{Cl}(3,0)$ acting on minimal left spinor ideals $\mathbb{C}^2$).
- **Falsification Gate:** At matched `16.40 MiB` INT8 L2/SLC & ANE SRAM footprint (or matched effective width `D`), algebraic projections strictly improve BPC-per-byte and/or step throughput on `V3_spinD1_haar` without breaking `Lyap_L < 0`, $S^{11}$ unitarity, or `INT8` quantization stability.

---

## Phase 4A — Minimal Left Spinor-Module Action ($\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2$, `v0.4`) (`[PROVEN]` — `Exp 005`)
- `[PROVEN]` (`Exp 005`, `exports/cirnomars_v0.4/`) Automatic minimal left spinor-module lowering ($M_n(\mathbb{D}) \curvearrowright \mathbb{D}^n$), `float4`/`half2` $S^3 \cong \mathbb{C}^2$ bridges, single-pass `wb_phi_pack_*`, `C4-POLAR-SPINOR` ($s_0 = 2\|W\|_F$), and blind $O(8)$-scrambled `Cl(3,0)_rot ↷ C^2` GPU verification (`0` failures).

## Phase 4B — Bremner Non-Semisimple Radical Quotient & Skew-Dual Compiler (`[PROVEN]` — `Exp 006`)
- `[PROVEN]` (`Exp 006`, `src/radical_decomp.hpp`, `tests/test_phase4b_radical.mm`) Dickson–Cartan trace-form radical extraction ($\mathrm{Rad}(\mathcal{A}) = \ker(G)$), orthogonal Levi quotient $\mathcal{S} = \mathcal{A}/\mathcal{N} \to$ Maehara–Murota, polar-orthogonalized free-module generator ($J, \tau \in O(s)$), fail-closed $\mathcal{N}^2 \neq 0$ rejection (`R[x]/(x^3)`), and 3-term Metal 4 GPU codegen for **Dual Numbers** (`d=2`), **Dual Quaternions $\mathbb{D}\mathbb{H}$** (`SE(3)`, `d=8`, `37.29 Eff TF/s`, `8×` wt cut), and **3D PGA $\mathrm{Cl}(3,0,1)$** (`d=16`, **`66.09 Eff TF/s`**, `81%` ALU, **`16×` wt cut**), verified on blind $O(8)/O(16)$-scrambled tensors (`0` failures).

## Phase 5 — Production Acceleration, Cross-Platform CUDA & General Algebraic CLI

> **Consumer Context (`CirnoMars Exp 020b` & `Exp 020c`, `2026-12-27`):** `CirnoMars` integrated `exports/cirnomars_v0.4/` with zero manual bridge shaders (`16/16` parity gates PASS, `18.1×` faster `Opt`). Both algebraic rungs now beat Dense outright on Russian Tolstoy `8xT` BPC: **`Spinor_D528`** ($\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2$, `2×` cut, `-0.0074 bpc`, `K+2=2.038`, `Lyap=-0.0437`) and **`QuatH_D768`** ($\mathbb{H}$, `4×` cut, `-0.0134 bpc` at matched core-projection bytes). At the `16 MiB` SRAM flagship tier, **`QuatH_D2496`** (`15.83 MiB`, `208` Glial heads) has `Opt` solved (`93.1 ms`, `11%` of step time) — leaving **`QuatH` `F+B` (`722.2 ms`, `89%` of step time, currently `16M` `STABLE`)** as the #1 bottleneck, and unlocking the deferred CUDA/PTX contract gate.

### Phase 5A (`v0.5`) — Fused `RM ↔ Howell–Lafon 8M` & Persistent `8M` Weight Packing (`[IN PROGRESS]` — `Exp 007`)
- **Goal:** Eliminate the `2.00×` FLOP overhead of `16M` `QuatH` `F+B` (and test `3M` on `C` / `Spinor`) without paying `3×` separate `prep`/`recombine` DRAM passes.
- **Deliverables:**
  1. **Single-Pass Fused Row-Major ↔ `MIN_MUL` Bridges (`codegen.hpp`):**
     - `wb_rm_to_minmul_{U,W}_{h,c}_{f16,f32}` (directly transforms Row-Major `[BT, d*K_a]` activations / `dY` into `8M` / `3M` bilinear planes `[R, BT, K_a]` in one pass — zero intermediate SoA buffer!).
     - `wb_soa_to_minmul_V_{h,c}_{f32_to_f16,f32}` (packs `W[d, K_a, N_a]` **once per step** into persistent `V_hat[R, K_a, N_a]` shared by BOTH `fwd` and `bwd_dA`!).
     - `wb_minmul_{W,U}_to_rm_{h,c}_f32` (directly recombines `Q_hat[R, BT, N_a]` into Row-Major `[BT, d*N_a]` with `alpha/beta` in one pass!).
     - Inline dispatch helper `wb_dispatch_minmul_m4` & `WB_ALGEBRAS` metadata in `wedderburn_abi.h` (`v0.5`, 100% backward-compatible superset of `v0.4`).
  2. **Empirical Higham Safety Envelope Audit:** Measure `8M FP16` vs `16M FP16` accuracy across realistic `CirnoMars` $S^{11}$ spinor activations + `PolarNS5`-orthogonalized weights AND synthetic `10^0`–`10^4` component skew ladders.
  3. **Full `V3_spinD1_haar` `F+B` Shape Benchmark (`D=768`, `D=1344`, `D=2496` at `BT=6144`):** Benchmark all 9 projection shapes (`fwd + bwd_dA + bwd_dB`) on Apple M5 Pro comparing `v0.4` (`16M`) vs `v0.5` (Fused `8M`) vs `Dense M4`.
  4. Export verified **`exports/cirnomars_v0.5/`** with SHA-256 `MANIFEST.md` and `Exp 007` with 5-Class Hostile Review.
- **Falsification Gate:** `0` parity failures (`fp32 < 1e-6`, `m4_fp16 < 2e-3`, CS-dot + centered FD), `8M FP16` verified safe on balanced $S^{11}$ + `PolarNS5` distributions (`relL2 < 1e-3`), and net `≥ 1.35×` `F+B` speedup on `QuatH_D2496` (`BT=6144`) over `v0.4` `16M`.

### Phase 5B — Portable NVIDIA CUDA / PTX Backend (`sm_89` / `sm_90` / `sm_120`) (`[HYPOTHESIS]`)
- **Goal:** Emit standalone zero-dependency `.cu` / `.cuh` kernels (`wmma` / `mma.sync` FP16→FP32 Tensor Cores + FP32) from the exact same Maehara–Murota IR (`C`, `H`, `Cl(3,0)`, `R[D4]`, minimal spinor `Cl(3,0) ↷ C^2`, and `C4-POLAR`), enabling cloud GPU offload for `CirnoMars` flagship training.
- **Falsification Gate:** Clean compilation (`nvcc --std=c++20`), `C5` parity against FP64 oracle (`< 1e-6` FP32 / `< 2e-3` FP16), and `≥ 1.3×` speedup on wide algebraic projections vs cuBLAS dense baseline.

### Phase 5C — General Structure-Constant CLI & Radical/PGA Packaging (`[HYPOTHESIS]`)
- **Goal:** Wire Stage 1B (`Dual`, `DH(SE3)`, `3D PGA Cl(3,0,1)`, fused `wb_rad_pack`, persistent radical weights) into `wb_compile` (`--with-radical`, `--spec <file.json>`) so external users can compile arbitrary finite-dimensional associative algebras from raw structure-constant tables into verified Metal 4 + ARM64 NEON + CUDA kernels.
