# `wedderburn-gemm` → `CirnoMars` Export Bundle Manifest (`v0.3` Consumer-Zero-Bridge + GPU `C4-POLAR` Release)

- **Contract Version:** `v0.3` (100% backward-compatible superset of `v0.1` & `v0.2`)
- **Export Date:** `2026-12-27`
- **Branch / Worktree:** `phase3-v03` (isolated from `main` / `v0.2` until `CirnoMars` is ready to swap!)
- **Generator:** `./build/wb_compile exports/cirnomars_v0.3 --all` (zero hand-coded algebra cases)
- **What's New in `v0.3` (Built Directly from `CirnoMars Exp 020` Profiling):**
  1. **Auto-Generated Single-Pass Row-Major, AoS-Interleaved Spinor & FP32→FP16 Bridges (`exp020_wb_bridge.metal` OBSOLETE!):**
     - Shared `WbBridgeParams` in `wedderburn_abi.h` matching `Exp 020` verbatim.
     - Auto-emitted for **every** algebra (`c`, `h`, `cl30`, `d4`, and arbitrary custom algebras): `wb_rm_to_wb_<alg>_{f16,f32}`, `wb_wb_to_rm_<alg>_f32` (`alpha, beta`), **`wb_aos_to_wb_<alg>_{f16,f32}` & `wb_wb_to_aos_<alg>_f32`** (native interleaved $S^3 \cong SU(2)$ `[BT, H, 4]` / `[BT, H/2, 8]` spinor layout for `Exp 020b`!), `wb_wbpack_<alg>_f32_to_f16` (eliminates separate `wb_cast_f32_to_f16` pass!), plus generic `wb_rm_to_soa_{f16,f32}` & `wb_soa_to_rm_f32`.
  2. **Inline Dispatch-Grid Helpers in `wedderburn_abi.h` (Contract Section 8 Wishlist #2):**
     - Exports `WbDim3`, `WbDispatchSpec`, `wb_dispatch_m4`, `wb_dispatch_sg`, `wb_dispatch_group_m4`, `wb_dispatch_group_sg`, `wb_dispatch_2d`, `wb_dispatch_1d`, `wb_dispatch_sum_sq_part`, `wb_dispatch_sum_sq_final` — guaranteeing callers can NEVER mis-dispatch Metal 4 `execution_simdgroups<4>` (`64×64`, `(128,1,1)`) vs `32×8` vs `16×16`!
  3. **Persistent Wedderburn-Space (`wb_space`) & Shared-Input QKV Support:**
     - `wb_batch_gemm_{nn,nt,tn}_{f16,f32}` and `wb_sg_batch_gemm_*` now honor exact `alpha` & `beta` (zero regression when `alpha=1, beta=0`; exact in-place `dW` accumulation when `beta=1.0f`).
     - Keeping `Cl(3,0)` weights + activations in Wedderburn $M_2(\mathbb{C})$ space flips `D=1344` from `0.70×` to **`1.30×–1.39×` faster** than Dense M4 FP16 (`0.566 vs 0.788 ms`), `1344→2688` to **`1.38×–1.46×`**, and `D=2688` to **`1.55×–1.83×` faster** (`2.556 vs 3.970 ms`) with `8×` fewer weights!
  4. **On-GPU Metal 4 & Multi-Core NEON `C4-POLAR` `PolarNS5` (Contract Section 8 Wishlist #1 — Zero CPU-GPU Sync, Zero Transposes!):**
     - Emits `wb_sum_sq_part_f32`, `wb_sum_sq_final_f32`, `wb_axpby_f32`, `wb_polar_pack_<alg>_f32`, and `wb_polar_unpack_<alg>_f32` in `wedderburn_kernels.metal`, plus multi-core NEON `wb_polar_ns5_<alg>_f32` in `wedderburn_cpu.h`.
     - Exploits exact $*$-algebra duality (`bwd_dA(X,X) = X X^†` for wide/square; `bwd_dB(X,X) = X^† X` for tall) — **zero transpose kernels!**
     - **`relL2 ≤ 1.10e-06` in exact GPU FP32** (`90×` tighter than `< 1e-4`, `12×–18×` faster than CPU!) and **`relL2 = 1.97e-03..2.91e-03`** on square / `Cl(3,0)` / `R[D4]` (`3.04e-03..3.91e-03` on rectangular `23×13` `C`/`H`) in **GPU FP16→FP32 (`33×–48×` faster than CPU, `2.5×–22×` faster than Dense Metal 4!)**: `QuatH D=2496 (624×624)` drops from `231.1 ms` (CPU) to **`6.985 ms`** (`33.1×` faster!) and `Cl30 D=2688 (336×336)` drops from `103.2 ms` to **`2.130 ms`** (`48.5×` faster!).
- **Experiment Evidence:** [004-phase3-v03-bridges-polar-gpu.md](../../research/experiments/004-phase3-v03-bridges-polar-gpu.md) (**`[PROVEN]`**, `0` failures across `24/24` Phase 3 gates + `6/6` blind $O(d)$-scrambled GPU gates + full Phase 0 FP64 suite).

---

## 1. Exported Files & SHA-256 Checksums

Verify before importing into `CirnoMars/prototypes/phase5/generated_wb/` via `shasum -a 256 wedderburn_*`:

| File | Role | SHA-256 |
| :--- | :--- | :--- |
| `wedderburn_abi.h` | Shared C++20 / MSL params + `WB_ALGEBRAS` + **inline `wb_dispatch_*` grid helpers** | `b896add89d7384c9f651e5c059069c7c29fe0ef196ce5176c63a20c894f7fe58` |
| `wedderburn_cpu.h` | Zero-dependency FP64 oracle + multi-core NEON GEMM & **`wb_polar_ns5_<alg>_f32`** for all 4 algebras | `975dcc45c6f8b282b1af9d8202c8be9ebf301980520c846b1600ab15538de377` |
| `wedderburn_kernels.metal` | Standalone MSL 3.1/4.0 shaders: leaves, `alpha/beta` batched GEMMs, fused RM & AoS spinor bridges, GPU `C4-POLAR` | `66f7179bed282004e2e5f24a1c17a4974b2421e4ad468028a2a7ce27e5a236de` |

---

## 2. Verified `v0.3` Gates (`0` Failures on Apple M5 Pro)

### A. Auto-Generated Fused Row-Major, AoS Spinor & Persistent `dW` (`beta=1`) Parity (`103×99×19`)
| Algebra | Mode | `RM_fwd` | `RM_b1` (`α=0.73, β=1`) | `AoS_fwd` (`S^3` layout) | `RM_dA` | `WB_dW_b1` (`β=1`) | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `C` | `fp32` / `m4_fp16` | `4.11e-07` / `2.54e-04` | `3.84e-07` / `2.38e-04` | `4.11e-07` / `2.54e-04` | `2.54e-07` / `3.22e-04` | `3.24e-07` / `2.85e-04` | **`PASS`** |
| `H` | `fp32` / `m4_fp16` | `5.82e-07` / `3.08e-04` | `5.53e-07` / `2.95e-04` | `5.82e-07` / `3.08e-04` | `2.35e-07` / `2.63e-04` | `6.21e-07` / `3.49e-04` | **`PASS`** |
| `Cl(3,0)` | `fp32` / `m4_fp16` | `6.53e-07` / `2.72e-04` | `6.44e-07` / `2.75e-04` | `6.53e-07` / `2.72e-04` | `2.37e-07` / `2.77e-04` | `5.56e-07` / `2.59e-04` | **`PASS`** |
| `R[D4]` | `fp32` / `m4_fp16` | `2.84e-07` / `3.11e-04` | `2.71e-07` / `2.96e-04` | `2.84e-07` / `3.11e-04` | `2.03e-07` / `3.51e-04` | `3.27e-07` / `3.06e-04` | **`PASS`** |

### B. `C4-POLAR` `PolarNS5` Exact `relL2` Parity (`16/16 PASS`) & Wall-Time Speedup (`CirnoMars` Production Shapes, Idle M5 Pro)
- **Parity (`relL2` vs. dense FP64 `PolarNS5(L(B))` across Square `17×17`, Tall `23×13`, Wide `13×23`, Zero `9×9`):**
  - Multi-Core NEON `wb_polar_ns5_<alg>_f32`: `≤ 1.08e-06` (`< 1e-4` Contract Section 8 gate!)
  - GPU Metal 4 FP32 `PolarNS5`: **`≤ 1.10e-06`** (`90×` tighter than `< 1e-4` Contract Section 8 gate!)
  - GPU Metal 4 FP16→FP32 `PolarNS5`: `1.97e-03 – 2.91e-03` on square / `Cl(3,0)` / `R[D4]` (`< 3e-3`!), `3.04e-03 – 3.91e-03` on rectangular `23×13` `C`/`H` (FP16 quintic-derivative floor).

| `CirnoMars` Matrix | CPU NEON | GPU M4 FP32 (`vs CPU`) | **GPU M4 FP16** (`vs CPU`) | Dense M4 FP16 (`Alg vs Dense`) |
| :--- | :---: | :---: | :---: | :---: |
| `H` `D=1344` (`336×336`) | `48.11 ms` | `4.005 ms` (`12.0×`) | **`1.253 ms`** (**`38.4×`**) | `3.158 ms` (**`2.52×` faster**) |
| `Cl(3,0)` `D=1344` (`168×168`) | `17.22 ms` | `1.130 ms` (`15.2×`) | **`0.393 ms`** (**`43.8×`**) | `3.152 ms` (**`8.01×` faster**) |
| **`H` `D=2496` (`624×624`, `Exp 020`)** | `231.14 ms` | `18.373 ms` (`12.6×`) | **`6.985 ms`** (**`33.1×`**) | `24.026 ms` (**`3.44×` faster**) |
| `H` `D=2688` (`672×672`) | `285.43 ms` | `23.439 ms` (`12.2×`) | **`8.641 ms`** (**`33.0×`**) | `27.898 ms` (**`3.23×` faster**) |
| **`Cl(3,0)` `D=2688` (`336×336`, `Exp 020`)** | `103.24 ms` | `6.049 ms` (`17.1×`) | **`2.130 ms`** (**`48.5×`**) | `26.107 ms` (**`12.26×` faster**) |
| `R[D4]` `D=2688` (`336×336`) | `51.66 ms` | `2.839 ms` (`18.2×`) | **`1.177 ms`** (**`43.9×`**) | `26.165 ms` (**`22.22×` faster**) |

---

## 3. Clean Swap Guide for `CirnoMars Exp 020`
1. Copy `exports/cirnomars_v0.3/{wedderburn_abi.h, wedderburn_cpu.h, wedderburn_kernels.metal, MANIFEST.md}` into `MARS/prototypes/phase5/generated_wb/`.
2. **Delete `exp020_wb_bridge.metal` completely:** load `wb_rm_to_wb_{h,cl30}_{f16,f32}`, `wb_wb_to_rm_{h,cl30}_f32`, `wb_wbpack_{h,cl30}_f32_to_f16`, and `wb_rm_to_soa_{f16,f32}` / `wb_soa_to_rm_f32` directly from `lib_wb` (`wedderburn_kernels.metal`).
3. **Replace CPU `PolarNS5_QuatH_F32` / `PolarNS5_Cl30_F32`:** call `wb_polar_ns5_{h,cl30}_f32` on CPU or encode the zero-sync GPU `PolarNS5` sequence (`wb_sum_sq_part_f32` → `wb_sum_sq_final_f32` → `wb_polar_pack_<alg>_f32` → `5×` NS5 via `bwd_dA`/`bwd_dB`/`fwd`/`axpby` → `wb_polar_unpack_<alg>_f32` — see `tests/test_phase3_v03.mm:encode_gpu_polar_ns5`) for **`33×–48×` faster optimizer steps**.
4. **Amortize `Cl(3,0)` packing:** pack `W` once per optimizer step (`wb_wbpack_cl30_f32_to_f16`) and pack shared `X` once for `W_q, W_k, W_v` — or keep residual activations in $M_2(\mathbb{C})$ space for **`1.30×–1.83×` faster FP16 GEMMs than Dense M4**.
