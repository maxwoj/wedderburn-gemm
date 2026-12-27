# `wedderburn-gemm` → `CirnoMars` Export Bundle Manifest (`v0.4` Minimal Left Spinor-Module Release)

- **Contract Version:** `v0.4` (100% backward-compatible superset of `v0.1`–`v0.3`)
- **Export Date:** `2026-12-27`
- **Branch / Worktree:** `phase4-v04` (isolated off `phase3-v03` `302d93f`; `main` / `v0.2` and `phase3-v03` / `v0.3` remain untouched!)
- **Generator:** `./build/wb_compile exports/cirnomars_v0.4 --all` (zero hand-coded algebra cases)
- **What's New in `v0.4` (Directly Enabling `CirnoMars Exp 020b` $S^3 \cong SU(2) \cong \mathbb{C}^2$ Spinor Lifting):**
  1. **Automatic Minimal Left Spinor-Module Action ($\mathrm{Cl}(3,0) \cong M_2(\mathbb{C}) \curvearrowright \mathbb{C}^2 \cong \mathbb{R}^4$):**
     - Adds `WbSpinorDesc` (`spinor_real_dim = 4`, `phi_scale = sqrt(2)`, `polar_fnorm_mul = 2.0f`) + `wb_dispatch_spinor_m4` / `wb_dispatch_spinor_dW_m4` to `wedderburn_abi.h`.
     - Fills the exact missing **`2×` weight compression / full $\mathrm{GL}(2,\mathbb{C})$ Lorentz+Pauli expressivity** rung between Dense (`1×`) and Quaternion $\mathbb{H}$ (`4×`) on native `4D` $S^3 \cong SU(2)$ spinors — with **zero `F`-matrix multiply on activations**!
  2. **Coalesced `float4`/`half2` $S^3 \cong \mathbb{C}^2$ Spinor Bridges + Single-Pass $\Phi(W)$ Weight Packing:**
     - `wb_spinor_aos_to_c2_{f16,f32}` & `wb_c2_to_spinor_aos_f32` (interleaved `[M, K_s, 4]` `float4` ↔ `[2, M, 2*K_s]` `half2`/`float2`), plus block-concatenated `wb_spinor_rm_to_c2_{f16,f32}` & `wb_c2_to_spinor_rm_f32`.
     - `wb_phi_pack_cl30_{f32,f32_to_f16}` packs $W \mapsto \Phi(W) = \sqrt{2} F(W)$ once per optimizer step so `fwd` & `bwd_dX` run directly on `wb_gemm_{fwd,bwd_dA}_c_{m4_fp16,fp32}` with `alpha=1.0f`.
  3. **Exact `C4-POLAR-SPINOR` (`s_0 = 2 ||W||_F`) & Multi-Core NEON / FP64 Oracles:**
     - `wb_spinor_{fwd,bwd_dX,bwd_dW}_cl30_{fp64,neon}`, `wb_spinor_polar_ns5_cl30_f32`, and GPU `wb_spinor_polar_pack_cl30_f32` — verified against explicit real spinor operator `L_spinor(W) ∈ R^{(4 Ks) x (4 Ns)}` and blind $O(8)$-scrambled `Cl(3,0)_rot` (`0` failures).
- **Experiment Evidence:** [005-phase4a-spinor-module.md](../../research/experiments/005-phase4a-spinor-module.md) (**`[PROVEN]`**, `0` failures across Phase 0, blind $O(d)$-scrambled GPU, and Phase 4A suites).

---

## 1. Exported Files & SHA-256 Checksums

Verify via `shasum -a 256 wedderburn_*`:

| File | Role | SHA-256 |
| :--- | :--- | :--- |
| `wedderburn_abi.h` | Shared params + `WB_ALGEBRAS` (`WbSpinorDesc`) + inline `wb_dispatch_*` & `wb_dispatch_spinor_*` helpers | `f96c48dfbe607d57c09311a15cc50f9916e860352842cbb956da0351456b5705` |
| `wedderburn_cpu.h` | FP64 + multi-core NEON GEMM, `wb_polar_ns5_*`, and `wb_spinor_{fwd,bwd_dX,bwd_dW,polar_ns5}_cl30_*` | `54dc839a69f2c48f1d0bc9136cc307e113d0fb4548a26d9e2fc0d175bb3b1f59` |
| `wedderburn_kernels.metal` | Standalone MSL 3.1/4.0 shaders: all `v0.3` kernels + `float4/half2` $\mathbb{C}^2$ spinor bridges + `wb_phi_pack_*` + `wb_spinor_polar_pack_*` | `7123a3de4d9f135145dca3fc25ca9a9cccfe6823f89a0baeb6d0c379d9ad69d7` |

---

## 2. Verified `v0.4` Spinor-Module Gates (`0` Failures on Apple M5 Pro)

| Gate | Precision / Input | Max Rel / `relL2` Error | Status |
| :--- | :--- | :---: | :---: |
| FP64 Real-Matrix Equivalence `L_spinor(W)` (`13×11×9`) | FP64 | `matEq=0.00e+00`, `dot=1.75e-15`, `FD=6.20e-12` | **`PASS`** |
| Multi-Core NEON (`103×99×19`, `C^2` SoA) | FP32 | `fwd=5.18e-07`, `b1=5.17e-07`, `dX=1.98e-07`, `dW_b1=4.49e-07` | **`PASS`** |
| Metal 4 GPU (`103×99×19`, `float4` AoS + RM + `W_phi`) | `fp32` | `AoS=4.58e-07`, `b1=4.48e-07`, `RM=4.58e-07`, `dX=2.54e-07`, `dW_b1=3.42e-07` | **`PASS`** |
| Metal 4 GPU (`103×99×19`, `float4` AoS + RM + `W_phi`) | `m4_fp16` | `AoS=2.72e-04`, `b1=2.60e-04`, `RM=2.72e-04`, `dX=3.21e-04`, `dW_b1=2.74e-04` | **`PASS`** |
| Blind $O(8)$-Scrambled `Cl(3,0)_rot ↷ C^2` GPU JIT | `fp32` | `fwd=5.97e-07`, `dX=3.08e-07`, `dW=3.99e-07` | **`PASS`** |
| `C4-POLAR-SPINOR` (`Sq/Tl/Wd/Zero`, `s_0 = 2||W||_F`) | `NEON / GPU_FP32 / GPU_FP16` | `≤ 1.28e-06` / `≤ 1.13e-06` / `≤ 3.54e-03` (`relL2`) | **`PASS`** |

---

## 3. Complete $S^3 \cong SU(2) \cong \mathbb{C}^2$ (`D = 4H`) Expressivity Ladder (`BT = 6144`, Idle M5 Pro)

| Operator Algebra | Weight Cut (`D=1344 / D=2688` INT8) | Action Group on Each `4D` Spinor | Persistent M4 FP16 (`D=1344 / D=2688`) | `PolarNS5` FLOP Cut |
| :--- | :---: | :--- | :---: | :---: |
| **Dense Real** | `1×` (`1.72 / 6.89 MiB`) | All $\mathrm{GL}(4,\mathbb{R})$ | `0.737 ms / 3.967 ms` (`1.00× / 1.00×`) | `1×` |
| **$\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2$ (`v0.4`!)** | **`2×`** (`0.86 / 3.45 MiB`) | All $\mathrm{GL}(2,\mathbb{C})$ (rotations + Lorentz boosts + phase) | `0.868 ms / 4.461 ms` (`0.85× / 0.89×` FP16; `1.07×` FP32!) | **`2×` (`2.67×` 3M)** |
| **Quaternion $\mathbb{H}$** | **`4×`** (`0.43 / 1.72 MiB`) | $\mathbb{R}_+ \cdot SU(2)$ (conformal 3D/4D rotations) | `1.020 ms / 4.697 ms` (`0.72× / 0.84×`) | **`4×` (`8×` 8M)** |
| **Regular $\mathrm{Cl}(3,0)$** | **`8×`** (`0.22 / 0.86 MiB`) | Coupled Pauli operator on `8D` spinor pairs | **`0.557 ms / 2.589 ms`** (**`1.32× / 1.53×` faster!**) | **`16×` (`21.3×` 3M)** |
