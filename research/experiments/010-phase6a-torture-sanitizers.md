# Experiment 010 — Phase 6A: Adversarial Edge-Tile, NaN-Poison & Exotic-Algebra Torture Suite + Sanitizer Hardening

- **Date:** `2026-12-28`
- **Epistemic Status:**
  - **`[PROVEN]`** — `50/50` CPU/Compiler/CUDA-mock torture gates (`tests/test_torture_suite.cpp`), `13/13` real Apple M5 Pro Metal 4 torture gates (`tests/test_torture_metal.mm` on live `exports/cirnomars_v0.5/wedderburn_kernels.metal`), and `4/4` strict sanitizer-hardened suites (`make test-sanitizers`: `-fsanitize=undefined,bounds -fno-sanitize-recover=all -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG` + `MallocGuardEdges=1 MallocScribble=1`) PASS with `0` warnings and `0` failures.
  - **`[PROVEN]`** — Real compiler bug caught and fixed in [src/maehara_murota.hpp](../../src/maehara_murota.hpp): generalized `scale_alpha` from trace-isometric-only $\sqrt{d / (\mu_\lambda \delta_\lambda)}$ to universal $O(d)$-invariant $\sqrt{\|\Phi_\lambda\|_F^2 / p_\lambda}$, making non-uniform direct sums (`R ⊕ C ⊕ H`, `M_2(R) ⊕ C`) exact to `5.4e-16` AND improving `Cl(3,0)` / `R[D4]` orthogonality error `2×–3×`.
  - **`[HYPOTHESIS]`** — Full `-fsanitize=address` & `-fsanitize=thread` execution on Linux CI / cloud VM (macOS `27.3` `26C62` / Apple CLT `17.0.0` `libclang_rt.{asan,tsan}_osx_dynamic.dylib` has an OS dyld-interceptor incompatibility at process startup; compensated locally with `BoundsSan + UBSan + libc++ Debug Hardening + MallocGuardEdges/MallocScribble` + deterministic CTA `__syncthreads()` divergence assertion & adversarial yield-fuzzing).
- **Provenance:** **`[OUR IDEA: wedderburn-gemm]`**
- **Commands:** `make test-torture` & `make test-sanitizers`

---

## 1. Real Compiler Bug Caught & Fixed by Torture Suite

When testing non-uniform direct-sum algebras (`R ⊕ C ⊕ H`, `d=7`; `M_2(R) ⊕ C`, `d=6`) in `tests/test_torture_suite.cpp`, Maehara–Murota discovered the exact algebra isomorphism $\Phi$ (`hom = 4.4e-16`), **but** failed orthogonality (`||F^T F - I||_F = 1.6`, `T_err = 0.86`)!

- **Root Cause (`src/maehara_murota.hpp`):** `blk.scale_alpha` was previously computed as $\sqrt{d / (\mu_\lambda \delta_\lambda)}$, which implicitly assumed uniform trace isometry $\mathrm{Tr}(L_i^\top L_j) = d\,\delta_{ij}$ (true for group algebras $\mathbb{R}[G]$ and Clifford algebras $\mathrm{Cl}(p,q)$, **false** for non-uniform direct sums like $\mathbb{R} \oplus \mathbb{C} \oplus \mathbb{H}$ where summands have distinct local dimensions $1, 2, 4 \neq 7$).
- **Exact Universal Fix:** Compute the $O(d)$-invariant block scale directly from the canonical block map:
  $$\alpha_\lambda = \sqrt{\frac{\|\Phi_\lambda\|_F^2}{p_\lambda}}, \quad p_\lambda = \delta_\lambda n_\lambda^2.$$
  - Equals $\sqrt{d / (\mu_\lambda \delta_\lambda)}$ identically on all trace-isometric algebras (`C`, `H`, `Cl(p,q)`, `R[G]`).
  - Preserves exact orthogonality ($\|F^\top F - I\|_F \sim 5\times 10^{-16}$, $\kappa_2(F) = 1.0$) on non-uniform direct sums (`R ⊕ C ⊕ H`, `M_2(R) ⊕ C`) and under arbitrary $O(d)$ basis rotations!
  - Bonus side-effect: reduced $\|F^\top F - I\|_F$ on `Cl(3,0)` (`2.98e-15 → 1.39e-15`) and `R[D4]` (`5.00e-15 → 1.58e-15`).

---

## 2. Verification Telemetry

### 2.1 Exotic, Indefinite & Direct-Sum Algebras + Multi-Seed $O(d)$ Fuzzing (`tests/test_torture_suite.cpp`)

| Algebra | Dim | Auto-Discovered Signature | `‖F^T F - I‖_F` | `homErr` | `T_err` | 3× Random $O(d)$ Scrambles | Gate |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Cl(1,1)` *(indefinite)* | `4` | `M_2(R)` | `6.8e-16` | `4.4e-16` | `6.1e-16` | `3/3 PASS` | **`PASS`** |
| `Cl(2,1)` *(indefinite)* | `8` | `M_2(R) + M_2(R)` | `1.2e-15` | `1.3e-15` | `8.9e-16` | `3/3 PASS` | **`PASS`** |
| `Cl(0,3)` | `8` | `H + H` | `1.6e-15` | `1.1e-15` | `1.0e-15` | `3/3 PASS` | **`PASS`** |
| `R[C_5]` | `5` | `R + C + C` | `5.8e-16` | `8.9e-16` | `8.9e-16` | `3/3 PASS` | **`PASS`** |
| `R ⊕ C ⊕ H` *(non-uniform)* | `7` | `R + C + H` | `5.4e-16` | `4.4e-16` | `4.4e-16` | `3/3 PASS` | **`PASS`** |
| `M_2(R) ⊕ C` *(non-uniform)* | `6` | `M_2(R) + C` | `6.8e-16` | `4.4e-16` | `6.1e-16` | `3/3 PASS` | **`PASS`** |
| `Cl(3,0,1)` *(3D PGA radical)* | `16` | `M_2(C) ⊕ e0_skew*M_2(C)` | — | — | `< 1e-11` | `3/3 PASS` | **`PASS`** |
| Fail-Closed Guards | — | Octonions $\mathbb{O}$, `R[x]/(x^3)`, `R[x]/(x^4)`, Zero, bad `.wb` | — | — | — | All rejected | **`PASS`** |

### 2.2 Boundary Shapes, `NaN`/`±Inf`-Poisoned `beta=0`, & Non-Trivial `(alpha, beta)` (`NN/NT/TN`)

| Shape | CUDA Mock `fp32` | CUDA Mock `wmma_db` | `cuBLAS` Mock | Apple Metal 4 `m4_f32` | Apple Metal 4 `m4_f16` | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1×1×1` *(minimum)* | `3.44e-08` | `1.50e-04` | `1.50e-04` | `1.73e-08` | `1.78e-04` | **`PASS`** |
| `1×65×17` *(GEMV edge)* | `1.09e-07` | `4.30e-04` | `4.30e-04` | `2.24e-07` | `3.75e-04` | **`PASS`** |
| `65×1×15` *(col edge, `K<16`)* | `1.82e-07` | `4.59e-04` | `4.59e-04` | `1.40e-07` | `3.68e-04` | **`PASS`** |
| `64×64×16` *(exact 1 K-tile)* | `1.65e-07` | `3.82e-04` | `3.82e-04` | `2.00e-07` | `3.49e-04` | **`PASS`** |
| `63×65×32` *(exact 2 K-tiles)* | `2.50e-07` | `3.59e-04` | `3.59e-04` | `2.54e-07` | `4.25e-04` | **`PASS`** |
| `33×31×33` *(3 WMMA / 2 FP32)* | `2.17e-07` | `3.52e-04` | `3.52e-04` | `2.46e-07` | `3.61e-04` | **`PASS`** |

- **`NaN`/`±Inf`-poisoned `beta=0` bridges & Direct-RM:** All CUDA bridges/unpacks/spinor/radical + Metal 4 `v0.5` Direct-RM `QuatH Fus8M` (`33×17×15` scalar tail `5.66e-04` & `32×16×16` `vec4` fast `4.81e-04`) + Spinor/`Cl(3,0)` unpacks **`PASS` (`0` surviving `NaN`s)**.
- **Barrier-Divergence & Yield-Fuzzing (`33×31×49`, 4 K-tiles, `5 × 128` real threads):** Exact `0` `__syncthreads()` divergence across all CTAs and **`err = 2.17e-07`** against exact FP16-input FP64 accumulation (`PASS`).

### 2.3 Degenerate, Rank-1 & Ill-Conditioned `C4-POLAR` `PolarNS5` Audit (`Ka=9, Na=11`)

| Regime | CPU/CUDA Mock (`H` / `Cl(3,0)` vs Dense FP64) | Real Apple M5 Pro GPU (`H` / `Cl(3,0)` vs CPU) | Gate |
| :--- | :---: | :---: | :---: |
| Exact Zero (`W = 0`) | `finite=1`, `max_abs = 0.0` | `finite=1`, `max_abs = 0.0` | **`PASS`** |
| Sub-Epsilon Underflow (`1e-12`) | `finite=1`, `max_abs = 0.0` | `finite=1`, `max_abs = 0.0` | **`PASS`** |
| Rank-1 Outer Product (`u v^T`) | `2.16e-05` / `1.15e-05` | `2.28e-05` / `8.96e-06` | **`PASS`** |
| Ill-Conditioned (`cond ~ 1e4`) | `5.87e-07` / `8.42e-07` | `1.33e-06` / `9.35e-07` | **`PASS`** |
| Spectral Orthogonality (`8×8` `H`) | `relVsDense = 8.19e-07` (`ortho = 0.4045` vs `0.4045`) | — | **`PASS`** |

### 2.4 Sanitizer & Runtime Hardening (`make test-sanitizers`)

- Flags: `-fsanitize=undefined,bounds -fno-sanitize-recover=all -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG -Wall -Wextra -Werror` + `MallocGuardEdges=1 MallocScribble=1`.
- Targets verified (`0` errors, `0` warnings): `wb_compile` (`7` semisimple + `4` radical + `--cuda`), `test_phase0_wedderburn`, `test_torture_suite` (`50/50`), and `test_phase5b_cuda_codegen` (`17/17`).

---

## 3. Mandatory 5-Class Adversarial / Hostile Review (`AGENTS.md §5`)

1. **Metric & Evaluation Confounds (Honest macOS `27.3` Sanitizer Gap):**
   - On this workstation (`macOS 27.3` build `26C62`, Apple CLT `17.0.0`), Apple's `libclang_rt.asan_osx_dynamic.dylib` hangs at dyld startup and `libclang_rt.tsan_osx_dynamic.dylib` aborts with `"interceptors not installed"`. We did NOT disguise or skip sanitizer hardening — we deployed strict `UBSan + BoundsSan + libc++ Debug Hardening + MallocGuardEdges + MallocScribble` + deterministic CTA barrier-divergence verification + adversarial yield-fuzzing locally, and explicitly mark full Linux `ASan`/`TSan` as `[HYPOTHESIS]` until run on a Linux/cloud runner.
2. **Baseline Fairness & Real Bug Catch:**
   - The torture suite did not merely confirm existing code: it genuinely falsified our old `scale_alpha` formula on `R ⊕ C ⊕ H` and `M_2(R) ⊕ C` (`||F^T F - I|| = 1.6`), forcing a principled mathematical fix in `src/maehara_murota.hpp`.
3. **Hidden Crutches Audit:**
   - `tests/test_torture_metal.mm` tests the **exact locked `exports/cirnomars_v0.5/wedderburn_kernels.metal`** shader file that `CirnoMars` uses in production, not a test-only copy.
4. **Boundary & Degenerate Stress Coverage:**
   - Covered every exact tile-transition width (`1, 15, 16, 17, 31, 32, 33, 63, 64, 65`), `NaN`/`±Inf`-poisoned `beta=0`, zero/underflow/rank-1/`cond=1e4` `PolarNS5`, and multi-K-tile double-buffer stage flips (`cur=0→1→0→1`).
5. **Occam / Simplest-Explanation Test:**
   - Why did `R ⊕ C ⊕ H` fail before our fix when `R[D4] ≅ R^4 ⊕ M_2(R)` had already passed? Because `R[D4]` is a *group algebra* whose basis elements all have uniform trace norm $\mathrm{Tr}(L_i^\top L_i) = 8$, whereas a direct sum `R ⊕ C ⊕ H` of algebras of different dimensions has non-uniform trace norms `(1, 2, 4)`! Computing $\alpha_\lambda = \sqrt{\|\Phi_\lambda\|_F^2 / p_\lambda}$ handles both cases uniformly.

---

## 4. Verdict & Next Phase

- **Verdict:** **`[PROVEN]`** — Phase 6A torture & hardening gates passed (`50/50` CPU/CUDA mock + `13/13` Apple Metal 4 + `4/4` `UBSan/BoundsSan/libc++-debug/MallocGuardEdges` suites, `0` failures).
- **Next Phase:** **Phase 6B** (Gauss `3M` Spinor & `Cl(3,0)`, `128-bit` vectorized Metal 4/CUDA epilogues & WMMA `uint4` loads, ARM64 NEON `INT8` `SDOT` `M=1` GEMV, and Butterfly CSE).
