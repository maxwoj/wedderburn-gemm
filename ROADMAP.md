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

### Phase 5A (`v0.5`) — Fused `RM ↔ Howell–Lafon 8M` & Persistent `8M` Weight Packing (`[PROVEN]` — `Exp 007`)
- **Goal:** Eliminate the `2.00×` FLOP overhead of `16M` `QuatH` `F+B` (and test `3M` on `C` / `Spinor`) without paying `3×` separate `prep`/`recombine` DRAM passes.
- **Deliverables:**
  1. `[PROVEN]` (`Exp 007`, `src/codegen.hpp`) **Vectorized Single-Pass `RM_Split ↔ MIN_MUL` Bridges (`float4`/`half4`):** `wb_rm_to_minmul_{U,W}_{h,c}_{f16,f32}`, `wb_soa_to_minmul_V_{h,c}_f32_to_f16` (persistent `V_hat` shared across `fwd` + `bwd_dA`), `wb_minmul_{W,U}_to_rm_{h,c}_f32`, plus ZERO-`Q_hat` `32×64` epilogue-fused Direct-RM Metal 4 kernels (`wb_gemm_{fwd,bwd_dA}_{h,c}_minmul_rm_{m4_fp16,fp32}`) and `v0.5` inline dispatch helpers.
  2. `[PROVEN]` (`Exp 007`) **Empirical Higham Safety Envelope Audit:** `8M FP16` hits `relL2 = 4.12e-04` (`imag = 4.10e-04`) on realistic `CirnoMars` $S^{11} \times \mathrm{PolarNS5}(\mathbb{H})$ (vs `16M`'s `2.95e-04`), safe up to `10×` skew (`100×–10,000×` skew curve documented).
  3. `[PROVEN]` (`Exp 007`) **Full `V3_spinD1_haar` `F+B` Benchmark (`BT=6144`, `K=4` ticks, all 8 algebraic projections):** **`Hyb8M`** (`Fused-32x64` `fwd`/`bwd_dA` + `Batched-64x64` `bwd_dB`) hits **`327.3 ms` on `QuatH_D2496` — `1.48×` faster than `v0.4` `16M` (`483.9 ms`, `-156.6 ms` saved!) and `1.06×` faster than `Dense_D2496` (`348.0 ms`)** with `4×` fewer weights and `20×` smaller scratch VRAM!
  4. `[PROVEN]` (`Exp 007`) Exported verified **`exports/cirnomars_v0.5/`** (`MANIFEST.md` + SHA-256s, 100% backward-compatible superset of `v0.4`).
- **Falsification Gate (`Exp 007`):** `8/8` parity gates PASS (`0` failures), Higham `S^11 x PolarH` `4.12e-04 < 1e-3`, and `1.48× ≥ 1.35×` `QuatH_D2496` `F+B` speedup (`PASS`).

### Phase 5B — Portable NVIDIA CUDA / PTX Backend (`sm_70`–`sm_120`) (`[PROVEN]` Codegen & Host-Mock / `[HYPOTHESIS]` NVIDIA Silicon — `Exp 009`)
- `[PROVEN]` (`Exp 009`, `src/cuda_codegen.hpp`, `wb_compile --cuda`, `exports/cirnomars_v0.5_cuda/`) Zero-dependency `wedderburn_cuda.cuh` emitter (exact `32×32` FP32 tiled + **2-stage double-buffered `64×64` `nvcuda::wmma` FP16→FP32**) + optional **`wedderburn_cuda_cublas.cuh`** strided-batched plug-in & zero-sync On-GPU `C4-POLAR` `PolarNS5` (`17/17 PASS` via C++20 `-Werror` + real `std::barrier` WMMA & Column-Major cuBLAS host mock).
- `[HYPOTHESIS]` Real NVIDIA silicon verification & `cuBLAS` dense comparison via `./tools/run_cuda_bench.sh` (`tests/test_cuda_parity.cu`) — ready to run on Google Colab / GCP via [docs/CLOUD_NVIDIA_GOOGLE_GUIDE.md](./docs/CLOUD_NVIDIA_GOOGLE_GUIDE.md).

### Phase 5C — General Structure-Constant CLI & Radical/PGA Packaging (`[PROVEN]` — `Exp 008`)
- `[PROVEN]` (`Exp 008`, `src/spec_parser.hpp`, `src/wb_compile.cpp`, `examples/*.wb`) Zero-dependency `.wb` spec parser (`T i j k val`, `clifford p q r`, `cyclic n`), auto-classifying `wb_compile` driver (`--with-radical`, `--spec`), fail-closed rejection (`examples/bad_rx3.wb`), persistent radical weight packs, and fused `Radical + 8M` pack kernels — `11/11` Metal 4 GPU parity PASS (`SplitComplex`, `Cl(2,0)`, `R[C_3]`, `2D PGA Cl(2,0,1)` at **`60.62 Eff TF/s`**, `DH(SE3)` `Persist-V Bat8M` at **`43.65 Eff TF/s`**, `3D PGA Cl(3,0,1)`).

---

## Phase 6 — Deep Verification Hardening & Next-Tier Multi-Backend Optimization

### Phase 6A — Adversarial Edge-Tile Torture Suite & Sanitizer Hardening (`[PROVEN]` — `Exp 010`)
- **Goal:** Prove the compiler IR, Maehara–Murota / Bremner decompositions, Apple Metal 4 shaders, and double-buffered CUDA WMMA / `cuBLAS` plug-in have **zero** memory errors, undefined behavior, barrier divergence, `0 * NaN` leaks, or boundary-shape failures before deploying on cloud NVIDIA hardware or further optimizing kernels.
- **Deliverables:**
  1. `[PROVEN]` (`Exp 010`, `src/maehara_murota.hpp`, `tests/test_torture_suite.cpp`) **Compiler & Algebra Stress Suite (`50/50 PASS`):** Indefinite Clifford (`Cl(1,1)`, `Cl(2,1)`, `Cl(0,3)`), `R[C_5]`, non-uniform direct sums (`R ⊕ C ⊕ H`, `M_2(R) ⊕ C` — **caught & fixed `scale_alpha` generalization to $\sqrt{\|\Phi_\lambda\|_F^2 / p_\lambda}$!**), `21` multi-seed $O(d)$ scrambles, fail-closed Octonions $\mathbb{O}$ / `R[x]/(x^3)` / `R[x]/(x^4)` / Zero / bad `.wb` rejection, plus degenerate `PolarNS5` (`W=0`, `1e-12` underflow, rank-1, `cond=1e4`, spectral orthogonality).
  2. `[PROVEN]` (`Exp 010`, `tests/test_torture_suite.cpp`, `tests/test_torture_metal.mm`) **Boundary-Shape & NaN-Poison Audit (CUDA Host-Mock & Apple Metal 4 `13/13 PASS`):** `1×1×1`, `1×65×17`, `65×1×15`, `64×64×16`, `63×65×32`, `33×31×33` across `NN/NT/TN`, `NaN`/`±Inf`-poisoned `beta=0`, non-trivial `(alpha, beta)`, zero CTA `__syncthreads()` divergence, and adversarial yield-fuzzing on 4-K-tile double-buffered WMMA (`err=2.17e-07`).
  3. `[PROVEN]` (`Exp 010`, `make test-sanitizers`) **Strict Sanitizer & Memory-Hardening Gate (`4/4 PASS`):** `-fsanitize=undefined,bounds -fno-sanitize-recover=all -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG` + `MallocGuardEdges=1 MallocScribble=1` across `wb_compile`, `test_phase0`, `test_torture_suite`, and `test_phase5b_cuda_codegen` (`0` errors; Linux CI `ASan`/`TSan` remains `[HYPOTHESIS]` due to macOS `27.3` CLT `17.0.0` dyld incompatibility).
- **Falsification Gate (`Exp 010`):** `50/50` CPU/CUDA torture + `13/13` Metal 4 torture + `4/4` sanitizer suites PASS (`0` failures); real `scale_alpha` bug fixed and regression-locked (`PASS`).

### Phase 6B — Next-Tier Performance Optimizations (`[PROVEN]` Apple Silicon & CUDA Mock / `[HYPOTHESIS]` NVIDIA Silicon — `Exp 011`)
- **Goal:** Push both Apple Metal 4 and NVIDIA CUDA kernels closer to hardware memory/compute rooflines and unlock ARM64 NEON `INT8` edge decode (`M=1`).
- **Deliverables:**
  1. `[PROVEN]` (`Exp 011`, `src/codegen.hpp`, `src/cuda_codegen.hpp`, `tests/test_phase6b_opt.mm`) **Gauss `3M` for `Spinor (Cl(3,0) ↷ C^2)` & `Cl(3,0)` (`M_2(C)`):** Fused `Spinor RM → 3M`, persistent `3M` `Phi`-weights, and ZERO-`Q_hat` `32×64` Direct-RM `Fus3M` (`11/11 PASS`, Higham `S^11 × PolarNS5(Cl(3,0))` safe at `4.08e-04`, **`1.14×` faster `Spinor_D1824` `K=4` `F+B`** vs `4M`, `1.11×–1.28×` on `Spinor_D528`, plus CUDA `3M` Spinor `cublas_batch_gemm(batch=3)` mock `5.32e-04` PASS).
  2. `[PROVEN]` (`Exp 011`, `src/codegen.hpp`, `src/cuda_codegen.hpp`) **Vectorized `128-bit` (`float4`/`uint4`) Epilogues & CUDA WMMA Tile Loads:** Coalesced `float4` epilogue stores in Metal 4 `emit_m4_minmul_fused_kernel` (`4×` fewer stores) + `wb_cu_ld128` (`LDG.E.128`/`STS.128` on `nvcc`, UB-free `memcpy` on host mock) cutting CUDA `NN`/`NT` interior-tile WMMA loads **`8×`** (`16 → 2` LDGs/thread/K-tile).
  3. `[PROVEN]` (`Exp 011`, `wedderburn_cpu.h`) **Single-Stream, Single-GCD ARM64 NEON `INT8` (`vdotq_s32` / `SDOT`) `M=1` Edge-Inference Algebraic GEMV:** On Apple M5 Pro `D=2688` 8-projection L2-residency decode, **every** algebra beats Dense `W8A8` `SDOT` (`646.8 μs`, `55.21 MB`): **`Spinor` `2.00×` (`323.9 μs`)**, **`QuatH` `2.28×` (`284.0 μs`, `13.86 MB`)**, **`Cl(3,0)` `2.34×` (`276.0 μs`, `6.93 MB`)**, **`R[D4]` `3.29×` (`196.7 μs`, `587.8 Eff GF/s`; `817.9 Eff GF/s` / `3.37×` single-proj!)**.
  4. `[PROVEN]` (`Exp 011`, `src/codegen.hpp`, `src/cuda_codegen.hpp`) **Compile-Time Algebraic Butterfly CSE:** Greedy equal-magnitude pair factorer (`emit_lincomb_block_cse`) automatically cuts `R[D4]` `F` from `56 → 38` terms (`1.47×` fewer ALU ops via auto-discovered Walsh–Hadamard pairs).
  5. `[PROVEN]` (`Exp 011`, `exports/cirnomars_v0.6/`) Exported locked unified drop-in bundle **`exports/cirnomars_v0.6/`** (`WB_CONTRACT_VERSION "v0.6"`, SHA-256 [MANIFEST.md](./exports/cirnomars_v0.6/MANIFEST.md), directly verified on Metal 4, ARM64 NEON `SDOT`, CUDA host mock, and strict sanitizers).

---

## Phase 7 — 1-Dispatch Tile-Fused Packed Kernels, Octonions (`R=32/64`), Spacetime `Cl(3,1)`, & `MPS-Factored` Plug-In (`[PROVEN]` — `Exp 012`, [Spec](./research/specs/phase7-fused-octonion-mps-spec.md))
- **Goal:** Eliminate multi-dispatch CPU launch overhead & intermediate `pA`/`pB`/`pC`/`Q_hat` scratch RAM at training widths (`D=256..1344`), extend the compiler to non-associative Cayley–Dickson **Octonions $\mathbb{O}$** at exact **`R = 32/64` (`-50%`, beating `40/64`)**, add **Spacetime $\mathrm{Cl}(3,1) \cong M_4(\mathbb{R})$** (`d=16, 4.00×` cut, `16×` wt cut), and ship an optional **`wedderburn_mps.h`** plug-in for M1–M5 Macs — validated with a real 30-epoch training wall-clock + CPU-dispatch + peak-RSS-RAM benchmark.
- **Deliverables (`P7-REQ-01` .. `P7-REQ-06`):**
  1. `[PROVEN]` (`Exp 012`, `src/octonion_plan.hpp`) **Stage 1C Non-Associative Cayley–Dickson:** Exact **`R(𝕆) = 32/64` (`-50.0%`, `tensor_err = 0.00e+00`)** via `4 × Howell–Lafon 8M` + automatic cyclic-transpose `fwd`/`bwd_dA`/`bwd_dB` (`10k` products `5.33e-15`, `tanh_FD = 6.89e-12`, explicit `is_associative = false`, fail-closed `C4-POLAR` guard).
  2. `[PROVEN]` (`Exp 012`, `src/algebra_spec.hpp`, `examples/cl31.wb`) **Spacetime `Cl(3,1) ≅ M_4(R)`:** Auto-factored by Maehara–Murota (`||F^T F - I|| = 6.29e-15`, `hom = 2.89e-15`, `64/256` real GEMMs, `16×` wt cut), hitting **`49.3 Eff TF/s`** (`3.11×` vs MPS Naive) at `1024^3` FP16 on Apple M5 Pro.
  3. `[PROVEN]` (`Exp 012`, `src/fused1d_codegen.hpp`) **1-Dispatch Tile-Fused Metal Kernels (`0 B` scratch):** All `24` kernels (`Cl(3,1)` with Metal 4 `matmul2d` FP16 fast path, `Cl(3,0)`, `R[D4]`, `Octonions O`) + `3` mixed `f32_to_f16` `Cl(3,1)` kernels pass unaligned `(103×99×19)`, `NaN`-poisoned `beta=0`, and `beta=0.37` (`≤ 3.82e-07` FP32, `≤ 5.20e-04` FP16).
  4. `[PROVEN]` (`Exp 012`, `src/wedderburn_mps.h`) **Optional Apple `MPS-Factored` Plug-In:** Verified across all 6 algebras (`≤ 1.99e-07` FP32, `≤ 5.24e-04` FP16), hitting **`51.0 TF/s`** (`R[D4]`), **`49.3 TF/s`** (`Cl(3,1)`), **`19.3 TF/s`** (`O`) at `1024^3`.
  5. `[PROVEN]` (`Exp 012`, `tests/test_phase7_fused_octonion_mps.mm`) **Unified 6-Algebra `1024^3` Roofline + Real 30-Epoch `Cl(3,1)` Training Audit (`D=256`):** Identical strict FP32 `R² = 0.9838` (`RelL2 = 0.1271`) across all 4 backends; **`M4 Packed` finishes 30 epochs in `0.507 s` FP16 (`4.15×` vs `MPS Bilin-64` `2.102 s`) / `0.955 s` FP32 (`3.14×`)**; **`1D Tile-Fused` cuts CPU dispatch `1.53 s → 0.025 s` (`61×`), scratch `32 MB → 0.0 MB`, and isolated `phys_footprint` `352.9 → 309.4 MB`**.

---

## Phase 8 (`v0.8`) — Native Hermitian `HERK`, Fused `AOL_QuatH`/`AOL_C`, & Fused In-Register `Polar Express` (`[PROVEN]` — `Exp 013`, [Spec](./research/specs/phase8-herk-aol-polar-express-spec.md))
- **Goal:** Cut `CirnoMars` `D = 3072` (`26.88M`) `C4-POLAR` optimizer GPU time by **`≥ 1.6×–2.0×`** via upper-triangle Hermitian Gram (`HERK`/`HERSQ`), fused `AOL_QuatH`/`AOL_C`, and 3-dispatch/iter in-register `Polar Express` steps on both Apple Metal 4 and portable CUDA/WMMA (`B200` prep).
- **Deliverables (`P8-REQ-01` .. `P8-REQ-06`):**
  1. `[PROVEN]` (`Exp 013`, `src/polar_v08_codegen.hpp`) **P0 — Native Hermitian `HERK` & `HERSQ` (`wb_herk_{h,c}_{m4_fp16,fp32}`, `wb_hersq_{h,c}_{m4_fp16,fp32}`):** 1D upper-triangle (`tx >= ty`) tile dispatch + in-kernel conjugate lower-triangle mirror (`||A - A^*||_max == 0.0`, `~46%–48%` FLOP cut).
  2. `[PROVEN]` (`Exp 013`) **P0 — Fused `AOL_QuatH` & `AOL_C` Preconditioner (`wb_polar_aol_*_{h,c}`):** `||X_1||_2 = 0.85–0.90 ≤ 1/1.01`, equivariance `7.2e-16`–`1.4e-15`, Lemma 1 strict descent `+67..+93`, zero-safe.
  3. `[PROVEN]` (`Exp 013`) **P1 — Fused In-Register `Polar Express` Steps (`wb_polar_b_{h,c}`, `wb_polar_x_{h,c}`):** `8 → 3` dispatches/iter, zero `A2`/`Xn`/`cast16`/`axpby`; `AOL+PE4` `M4 FP16 relL2 = 1.43e-03..2.98e-03`; **`D = 3072` 8-slot `Opt` hits `2.03×` (`F-PE5`: `248.9 → 122.4 ms`) and `2.36×` (`AOL+PE4`: `231.4 → 98.1 ms`, `2.54×` vs `v0.7 PE5`)**!
  4. `[PROVEN]` (Host-Mock) / `[HYPOTHESIS]` (`B200`) (`Exp 013`, `wedderburn_cuda.cuh`) **P2 — Portable CUDA/WMMA `v0.8` Polar Backend:** `6/6` CUDA/WMMA `-Werror` + `UBSan/BoundsSan` gates PASS (`Herm = 0.0`, `fp32 ≤ 2.37e-06`, `wmma_f16 = 1.90e-03..3.35e-03`).
  5. `[PROVEN]` (`Exp 013`, [exports/cirnomars_v0.8/MANIFEST.md](./exports/cirnomars_v0.8/MANIFEST.md)) **Locked `exports/cirnomars_v0.8/` Bundle:** Full M5 Pro `D=3072` & `D=768` GPU timings, `Exp 013` Hostile Review, SHA-256 `MANIFEST.md`, and `9/9` regression + `5/5` sanitizer gates PASS.

---

## Phase 9 (`v0.9`) — Sub-Byte Algebraic Decode (`NF4_G32`, `NF3_G16_U8`, `NVFP4_G16`), Zero-Spill Autotuner (`wb_autotune`), & Graph-Compiler ABI Discipline (`[PROVEN]` M5/Mock / `[HYPOTHESIS]` `B200` — `Exp 014`, [Spec](./research/specs/phase9-v09-subbyte-autotune-abi-spec.md))
- **Goal:** Combine `4×–8×` Wedderburn algebraic compression with `3.5–4.5 bit` sub-byte weights (`0 B` dequant buffers) across ARM64 NEON, Metal 4, and Blackwell `sm_120a`; add a clean-room `-fno-exceptions -fno-rtti` zero-spill 3D Pareto schedule autotuner (`wb_autotune`); and harden downstream C ABI, structured diagnostics, and zero-PII release hygiene for both `CirnoMars` and clean-room one-way consumers.
- **Deliverables (`P9-REQ-01` .. `P9-REQ-07`):**
  1. `[PROVEN]` (`Exp 014`, `src/subbyte_v09_codegen.hpp`) **ARM64 NEON `NF4_G32` & `NF3_G16_U8` Algebraic `M=1` Decode:** Branchless `vqtbl1q_s8` + `SDOT` (`0.5625 B/w` & `0.4375 B/w`, `0 B` dequant buffer) across `Dense`, `QuatH`, `Spinor`, `Cl(3,0)`, `R[D4]` (`relL2_deq = 0.0053..0.0103`). On `D=3072` `QuatH`, **`NF4_G32` (`15.19 MiB`) hits `0.672 ms` (`337.3 Eff GF/s` = `22.03×` vs Dense FP32, `2.45×` vs Dense W8A8)**, **`NF3_G16_U8` (`11.87 MiB`) hits `1.022 ms` (`14.47×` vs FP32, `1.61×` vs W8A8)**, and the `18 KiB` L1 embryo hits `250 ktok/s`!
  2. `[PROVEN]` (`Exp 014`) **Apple Metal 4 In-Register `NF4_G32` Unpack:** `wb_gemm_fwd_nf4_{h,c}_m4_fp16` (`0 B` dequant buffer, `3.56×` VRAM cut) passes `6/6` unaligned/`NaN`-poisoned/`Cl(3,0) M_2(C)` gates at `relL2 = 2.18e-04..2.45e-04`.
  3. `[PROVEN]` (Host-Mock) / `[HYPOTHESIS]` (`B200`) (`Exp 014`, `wedderburn_cuda.cuh`) **Blackwell `sm_120a` Native `NVFP4_G16` (`E2M1` + `UE4M3`, `9 B/16`):** Public PTX `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` + bit-exact portable C++ fallback (`0` silent no-ops), `5/5` GEMMs `1.57e-07..2.80e-07` under `-Werror` + `UBSan/BoundsSan`; `26.88M QuatH_D3072` packs to `14.42 MiB` (`100%` inside Blackwell `96 MiB` L2).
  4. `[PROVEN]` (`Exp 014`, `src/wb_autotune.hpp`, `wb_autotune`) **Pure-C++20 Zero-Spill Autotuner (`wb_autotune`):** `-fno-exceptions -fno-rtti -Wall -Wextra -Werror -pedantic`, `3,744` evaluated / `836` feasible / `2,908` spill-rejected (`0` violations across 6 targets), byte-identical deterministic JSON + `wb_compile --autotune-lock` embedding `WB_AUTOTUNE_LOCK[12]`.
  5. `[PROVEN]` (`Exp 014`, [exports/cirnomars_v0.9/MANIFEST.md](./exports/cirnomars_v0.9/MANIFEST.md)) **Graph-Compiler ABI Discipline & Hygiene:** `-fno-exceptions -fno-rtti` verification, pure C11-linkable `wedderburn_c_api.h`, structured `wb_diagnose_support(...)`, `tools/check_clean_release.sh` (`0` PII/path leaks + SHA-256 checks), `11/11` regressions + `8/8` strict sanitizers PASS, and locked `exports/cirnomars_v0.9/`.

---

## Phase 10 (`v0.10`) — Bounded-Coefficient $O(d \log d)$ Abelian Butterfly Pass & Machine-Checked Lean `v4.34.1` Bilinear Certificates (`[PROVEN]` — `Exp 015`, [Spec](./research/specs/phase10-abelian-butterfly-lean4-spec.md))
- **Goal:** Add an automatic bounded-coefficient orthogonal ($\kappa_2 = 1$, $|c| \le 1$) $O(d \log d)$ butterfly pass for large finite abelian group algebras ($d \le 256$: FWHT, Radix-2 Cooley–Tukey Real-DFT, Good–Thomas CRT) and machine-check `wedderburn-gemm`'s exact integer/dyadic bilinear factor tables and cyclic-transpose adjoints in Lean `v4.34.1` (zero `sorry`, zero `Classical.choice`). *(Unbounded-coefficient $O(n\sqrt{\log n})$ exact-$\mathbb{C}$ DFT circuits remain explicitly `[QUARANTINED]` for silicon kernels per Morgenstern 1973.)*
- **Deliverables (`P10-REQ-01` .. `P10-REQ-06`):**
  1. `[PROVEN]` (`Exp 015`, `src/abelian_butterfly.hpp`) **Automatic Abelian Group Detector & Orthogonal $O(d \log d)$ Butterflies:** Recognizes $\mathbb{R}[(\mathbb{Z}/2)^k]$ (`d=4..256`), $\mathbb{R}[C_{2^k}]$, and Good–Thomas CRT $\mathbb{R}[C_n]$ (`n=6..60`) directly from raw $T_{ijk}$ (including basis-permuted Cayley tables), failing closed on all non-abelian/radical/non-associative algebras (`||F^T F - I|| <= 6.92e-15`, `hom <= 1.07e-14`, `fwd/adj <= 3.77e-15`, `fd_rel <= 1.20e-11`, CPU FWHT **`3.20×`–`68.52×`** faster than dense `O(d^2)`).
  2. `[PROVEN]` (`Exp 015`) **Zero-Spill Compile-Time-Unrolled Metal 4 Butterflies + `.wb` Shortcuts (`boolean k`, `cyclic n <= 256`):** `boolean32` & `cyclic32` pass unaligned `(103×99)` + `NaN`-poisoned `beta=0` (`<= 1.93e-07` FP32, `<= 2.08e-04` FP16) and hit **`0.293 ms`** (`229 GB/s` = `84%` M5 Pro DRAM ceiling, `1.13×–1.19×` faster than dense with `0 B` matrix storage).
  3. `[PROVEN]` (`Exp 015`, `formal/lean4/`, `tools/verify_lean_certs.sh`) **Machine-Checked Lean `v4.34.1` Certificates & Zero-Drift C++ Lock:** `8/8` constructive Lean `v4.34.1` theorems (`gauss_3m_exact`, `howell_lafon_8m_exact`, `octonion_32m_exact`, `octonion_non_associative_witness`, `octonion_basis_alternative_exact`, `quaternion_associative_exact`, `bcs_cyclic_transpose_dA`, `bcs_cyclic_transpose_dB`) verified with `0` `sorryAx` and `0` `Classical.choice`, and `0` entry diff against C++ runtime tables; `12/12` regressions + `9/9` sanitizers PASS.
