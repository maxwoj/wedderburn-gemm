# Experiment 015 — Phase 10 (`v0.10`): Bounded-Coefficient $O(d \log d)$ Abelian Group Algebra Butterfly Pass & Machine-Checked Lean `v4.34.1` Bilinear Certificates

- **Date:** `2026-12-31`
- **Epistemic Status:** **`[PROVEN]`** (Lean `v4.34.1` pure constructive kernel + Apple M5 Pro CPU & Metal 4 + 12/12 regressions + 9/9 strict sanitizers + clean-release gate; unbounded-coefficient $O(n\sqrt{\log n})$ exact-$\mathbb{C}$ DFT circuits remain explicitly **`[QUARANTINED]`** for silicon kernels per Morgenstern's 1973 theorem)
- **Provenance:**
  - **`[THIRD-PARTY -> ADAPTED: wedderburn-gemm]`**
    - Cooley & Tukey (1965), Good (1958) & Thomas (1963) Prime-Factor CRT, Sylvester–Walsh–Hadamard Transform — bounded-coefficient orthogonal ($|c| \le 1$, $\kappa_2 = 1$) $O(d \log d)$ fast transforms.
    - `bigospeedrun/verifier` 3-layer formal verification blueprint (frozen spec + Lean `v4.34.1` kernel build + automated axiom audit), adapted into pure constructive zero-Mathlib Lean 4 proofs certifying `wedderburn-gemm`'s exact integer/dyadic bilinear factor tables (`Gauss 3M`, `Howell–Lafon 8M`, `Cayley–Dickson Octonion 32M`) and Bürgisser–Clausen–Shokrollahi cyclic-transpose adjoints.
  - **`[OUR IDEA: wedderburn-gemm]`**
    - Automatic structure-constant abelian group detector (`src/abelian_butterfly.hpp`) invariant under arbitrary basis permutations, compile-time-unrolled zero-spill Apple Metal 4 $O(d \log d)$ butterfly shaders, and automated C++-to-Lean factor-table drift lock (`0` discrepancies).
- **Specification:** [phase10-abelian-butterfly-lean4-spec.md](../specs/phase10-abelian-butterfly-lean4-spec.md) (`P10-REQ-01` .. `P10-REQ-06`)
- **Reproducible Command:**
  ```bash
  make test-phase10
  make test && make test-sanitizers
  ```
- **Hardware / Toolchain:** Apple M5 Pro (`MTLLanguageVersion 4.0`), Apple `clang++` (`C++20 -O3 -Wall -Wextra -Werror -pedantic`), `leanprover/lean4:v4.34.1`, macOS `27.3` (`26C62`).

---

## 1. Bounded-Coefficient $O(d \log d)$ Abelian Butterfly Verification (`P10-REQ-01` .. `P10-REQ-03`)

### 1.1 Automatic Structure-Constant Detection, Orthogonality & Homomorphism (`31/31 PASS`)
All tests enforce strictly bounded coefficients ($|c| \le 1.0$) and verify $\|F^\top F - I\|_F < 10^{-11}$ and 32-trial homomorphism error $< 10^{-11}$:

| Algebra Family | Dimension $d$ | Detected Fast Path | Butterfly Ops vs Dense $2d^2$ | Op Cut | $\|F^\top F - I\|_F$ | Homomorphism Err | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| $\mathbb{R}[(\mathbb{Z}/2)^2]$ .. $\mathbb{R}[(\mathbb{Z}/2)^5]$ | `4 .. 32` | Orthogonal FWHT (`±1`) | `8 .. 160` vs `32 .. 2,048` | `4.0× .. 12.8×` | `0.00e+00 .. 6.71e-16` | `0.00e+00 .. 1.78e-15` | **`PASS`** |
| $\mathbb{R}[(\mathbb{Z}/2)^6]$ / $(\mathbb{Z}/2)^7$ / $(\mathbb{Z}/2)^8$ | `64 / 128 / 256` | Orthogonal FWHT (`±1`) | `384 / 896 / 2,048` vs `8k / 32k / 131k` | **`21.3× / 36.6× / 64.0×`** | `0.00e+00 .. 1.42e-15` | `0.00e+00 .. 3.55e-15` | **`PASS`** |
| $\mathbb{R}[C_4]$ .. $\mathbb{R}[C_{64}]$ ($2^k$) | `4 .. 64` | Radix-2 Cooley–Tukey Real-DFT | `20 .. 960` vs `32 .. 8,192` | `1.6× .. 8.5×` | `1.62e-16 .. 6.92e-15` | `2.22e-16 .. 1.07e-14` | **`PASS`** |
| $\mathbb{R}[C_6, C_{12}, C_{15}, C_{24}, C_{30}, C_{60}]$ | `6 .. 60` | Good–Thomas Prime-Factor CRT | `51 .. 1,260` vs `72 .. 7,200` | `1.4× .. 5.7×` | `1.08e-15 .. 3.11e-15` | `1.78e-15 .. 7.55e-15` | **`PASS`** |
| Basis-permuted `_perm` (`B32`, `C32`, `C12`) & `.wb` specs | `12 / 32` | Auto-recovered permutation $\sigma$ | Exact match | `2.2× .. 12.8×` | `6.71e-16 .. 1.93e-15` | `1.78e-15 .. 7.11e-15` | **`PASS`** |
| Fail-closed non-abelian/radical/non-assoc (`H`, `Cl(3,0)`, `R[D4]`, `Cl(3,1)`, `Dual`, `DH`, `3D PGA`, `O`) | `2 .. 16` | Rejected (`is_abelian_group = false`) | — | — | — | — | **`8/8 PASS`** |

### 1.2 Exact Unaligned GEMM (`11×9×13`, `fwd` / `bwd_dA` / `bwd_dB` / Centered FD)
| Algebra | `fwd relL2` | Adjoint Dot Err (`dA`/`dB`) | Centered FD `rel` | Status |
| :--- | :---: | :---: | :---: | :---: |
| $\mathbb{R}[(\mathbb{Z}/2)^5]$ (`d=32`, FWHT) | `7.46e-16` | `1.48e-15` | `6.45e-12` | **`PASS`** |
| $\mathbb{R}[C_{12}]$ (`d=12`, Good–Thomas `3×4`) | `7.78e-16` | `1.62e-15` | `7.22e-13` | **`PASS`** |
| $\mathbb{R}[C_{32}]$ (`d=32`, Radix-2 FFT) | `9.83e-16` | `2.84e-15` | `7.10e-12` | **`PASS`** |
| $\mathbb{R}[C_{60}]$ (`d=60`, Good–Thomas `3×4×5`) | `1.20e-15` | `3.77e-15` | `1.20e-11` | **`PASS`** |

### 1.3 Empirical Apple M5 Pro CPU & Metal 4 GPU Benchmarks
- **Apple M5 Pro CPU (`2048` vectors, FP64, `-O3`):**
  - `R[(Z/2)^5]` (`d = 32`): FWHT **`0.089 ms`** vs Dense `O(d^2)` `0.285 ms` (**`3.20×` speedup**, `relL2 = 2.37e-16`)
  - `R[(Z/2)^6]` (`d = 64`): FWHT **`0.142 ms`** vs Dense `O(d^2)` `1.519 ms` (**`10.67×` speedup**, `relL2 = 3.05e-16`)
  - `R[(Z/2)^8]` (`d = 256`): FWHT **`0.599 ms`** vs Dense `O(d^2)` `41.021 ms` (**`68.52×` speedup**, `relL2 = 5.63e-16`)
- **Apple M5 Pro Metal 4 (`512×512`, `d = 32`, `67.1 MB` R+W = `0.246 ms` physical DRAM floor; `103×99` parity with `NaN`-poisoned `beta=0` & `beta=0.37`):**
  - `boolean32` (`examples/boolean32.wb`): `pack_f32 = 6.54e-08`, `pack_f16 = 2.07e-04`, `unpk_b0 = 9.76e-08`, `unpk_b0.37 = 8.68e-08`; GPU **`0.293 ms`** vs Dense `O(d^2)` `0.331 ms` (**`1.13×` faster**, **`229 GB/s` = `84%` of M5 Pro physical DRAM peak**, `0 B` matrix buffer!).
  - `cyclic32` (`examples/cyclic32.wb`): `pack_f32 = 1.26e-07`, `pack_f16 = 2.08e-04`, `unpk_b0 = 1.93e-07`, `unpk_b0.37 = 1.42e-07`; GPU **`0.293 ms`** vs Dense `O(d^2)` `0.349 ms` (**`1.19×` faster**, `0 B` matrix buffer, `0` runtime `cos/sin`!).

---

## 2. Machine-Checked Lean `v4.34.1` Bilinear Factor Certificates (`P10-REQ-04`, `P10-REQ-05`)

Verified via `./tools/verify_lean_certs.sh` (`elan run leanprover/lean4:v4.34.1 lean`) across `formal/lean4/WedderburnSpec.lean`, `formal/lean4/WedderburnCerts.lean`, and `formal/lean4/AxiomAudit.lean`:

| Theorem | Mathematical Claim | Lean `v4.34.1` Kernel Axioms | C++ Table Drift (`P10-REQ-05`) |
| :--- | :--- | :---: | :---: |
| `gauss_3m_exact` | $\sum_{r=0}^2 U_{ri} V_{rj} W_{rk} = T^{\mathbb{C}}_{ijk}$ over $\mathbb{Z}$ | `[propext]` | **`0` diff** (`3×2×3` entries) |
| `howell_lafon_8m_exact` | $\sum_{r=0}^7 U_{ri} V_{rj} (2W)_{rk} = 2 T^{\mathbb{H}}_{ijk}$ over $\mathbb{Z}$ | **NONE (0 axioms)** | **`0` diff** (`8×4×3` entries) |
| `quaternion_associative_exact` | Exact associativity of $T^{\mathbb{H}}_{ijk}$ across all $4^4 = 256$ triples | **NONE (0 axioms)** | — |
| `octonion_32m_exact` | $\sum_{r=0}^{31} U_{ri} V_{rj} (2W)_{rk} = 2 T^{\mathbb{O}}_{ijk}$ (`4 × 8M`, `-50%`) over $\mathbb{Z}$ | `[propext, Quot.sound]` | **`0` diff** (`32×8×3` entries) |
| `octonion_non_associative_witness` | $\neg \mathrm{IsAssociative}(8, T^{\mathbb{O}})$ via $(e_1 e_2)e_4 \ne e_1(e_2 e_4)$ | **NONE (0 axioms)** | Justifies fail-closed `C4-POLAR` |
| `octonion_basis_alternative_exact` | Exact left/right basis alternativity of $T^{\mathbb{O}}$ | **NONE (0 axioms)** | — |
| `bcs_cyclic_transpose_dA` | $\langle dC, \mathrm{fwd}(a,b) \rangle = \langle a, \mathrm{bwd\_dA}(dC,b) \rangle$ ($\forall d, R, U, V, W$) | `[propext, Quot.sound]` | Symbolic universal proof |
| `bcs_cyclic_transpose_dB` | $\langle dC, \mathrm{fwd}(a,b) \rangle = \langle b, \mathrm{bwd\_dB}(a,dC) \rangle$ ($\forall d, R, U, V, W$) | `[propext, Quot.sound]` | Symbolic universal proof |

- **Constructive Audit Result:** `0` `sorry`, `0` `sorryAx`, `0` `Classical.choice`, `0` `Lean.ofReduceBool`/`native_decide`!

---

## 3. Mandatory Adversarial / Hostile Review (`AGENTS.md §6`)

1. **Metric & Evaluation Confounds:**
   - *Initial Metal 4 butterfly regression caught & fixed:* Our first Metal 4 shader used dynamic array loops (`float v[32]` / `float vr[32], vi[32]` with runtime `cos/sin`), causing Apple GPU stack spills (`0.760 ms` on `boolean32` and `1.862 ms` on `cyclic32` — **slower** than dense `O(d^2)`'s `0.289–0.349 ms`!). Replacing dynamic indexing with compile-time unrolled scalar registers (`v0..v31` / `z0..z31`) and compile-time literal twiddles eliminated the spill completely, dropping both kernels to **`0.293 ms`** (`2.59×` and `6.35×` faster than our first attempt, and `1.13×–1.19×` faster than dense).
   - *Roofline honesty:* On Apple M5 Pro at `d = 32` (`512×512`), `0.293 ms` is `84%` of the `0.246 ms` physical DRAM floor (`67.1 MB / 273 GB/s`). This empirically confirms our theoretical critique of `bigospeedrun/exact-dft` for GPU kernels: once a bounded-coefficient `O(d log d)` butterfly is unrolled into registers, the GPU pack kernel is already DRAM-bandwidth-saturated, leaving zero headroom for sub-logarithmic unbounded-coefficient circuits.
2. **Baseline Fairness & Capacity Parity:**
   - Both CPU (`d = 32, 64, 256`) and Metal 4 (`d = 32`) benchmarks compare our `O(d log d)` butterfly directly against the exact dense `F * x` orthogonal matrix-vector multiply using the identical orthogonal transform matrix $F \in O(d)$ (`relL2 = 2.37e-16..5.63e-16`).
3. **Hidden Crutches & Drift Audit:**
   - `test_phase10_abelian_lean` directly parses `formal/lean4/WedderburnCerts.lean` at runtime and checks every entry of `U, V, W` against `wb::detail::make_leaf_scheme` and `wb::compile_cayley_dickson_octonion` (`0` mismatches), eliminating silent spec–code drift between the Lean 4 proofs and C++ compiler.
   - `detect_abelian_group_algebra` operates strictly on raw $T_{ijk}$ without inspecting algebra names (verified via randomly basis-permuted Cayley tables `_perm`).
4. **Stability, Boundary & Extrapolation Stress Tests:**
   - All `9/9` strict sanitizer binaries (`UBSan + BoundsSan + libc++-debug + MallocGuardEdges=1 + MallocScribble=1`, including new `test_phase10_san`) pass with `0` errors.
   - **Scope limit (documented honestly):** `emit_abelian_butterfly_metal` currently emits compile-time-unrolled Metal shaders for power-of-2 `BOOLEAN_WHT` and `CYCLIC_RADIX2` up to register-friendly $d \le 32$; for $d \ge 64$ on GPU, `threadgroup` / `simd_shuffle_xor` cooperative staging is needed to stay spill-free (left cleanly for a future phase if $d \ge 64$ group algebras are ever requested by a consumer).
5. **Occam / Simplest-Explanation Test:**
   - Why does `R[(Z/2)^8]` (`d = 256`) achieve **`68.52×` CPU speedup** (`0.599 ms` vs `41.021 ms`)? Purely exact algebraic operation count (`2,048` additions vs `131,072` FMAs = `64×` fewer ops) plus eliminating the `512 KiB` dense $256 \times 256$ FP64 matrix `F` from L1D cache!
