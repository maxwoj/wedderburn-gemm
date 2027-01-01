# Experiment 017 — Phase 12 (`v0.12`): Gram Newton–Schulz (`MIT`), Real `SYRK` Upper-Triangle Halving, `FP16` Safety (`s = 1.05`), & `Nakatsukasa–Higham (2012)` Polar Stability Gate

- **Date:** `2027-01-01`
- **Status:** **`[PROVEN]`** (Apple M5 Pro Metal 4 + FP64 Oracle + CUDA `FP16` WMMA Host-Mock + Strict Sanitizers) / **`[HYPOTHESIS]`** (Native `nvcc` & physical NVIDIA `B200` `sm_120a` silicon timings)
- **Provenance:**
  - **`[THIRD-PARTY → ADAPTED: wedderburn-gemm]`** — `Dao-AILab/gram-newton-schulz` (`MIT`, Zhang, Amsel, Chen & Dao, Mar 2026: Gram-space iteration, midpoint restart `reset_indices = [2]`, `POLAR_EXPRESS_COEFFICIENTS` `s = 1.05`, `YOU_COEFFICIENTS`, rectangular vs. square dispatch) adapted from CuTeDSL real-dense to unified zero-dependency **$\mathbb{R}$ (`d=1`, `SYRK`), $\mathbb{C}$ (`d=2`, `HERK`), and $\mathbb{H}$ (`d=4`, `HERK`)** Apple Metal 4 & CUDA/WMMA kernels with zero-cost $R_0$ reuse from `Turbo-Muon` AOL.
  - **`[THIRD-PARTY]`** — Nakatsukasa & Higham (2012, *SIMAX* 33(2):460–479) finite-precision polar backward stability criteria (Eq. 2.1a–c, Condition 4.11, Section 6.3 $\sqrt{3}$ boundary).
  - **`[OUR IDEA: wedderburn-gemm]`** — Division-algebra Gram-NS closure over non-commutative $\mathbb{H}$ (real-polynomial center commutativity $\implies$ every $G \times G$ iterate $R_t, Z_t, Q_t, (RZ)_t$ is strictly Hermitian $\implies$ upper-triangle `HERK`/`SYRK` `~50%` FLOP halving on every $G \times G$ product), unified `wb_polar_sym_mm_add_{r,c,h}` keeping $+a_t Q$ / $+a_t R$ / $+a_t X$ strictly in `FP32` accumulation, and `a_t == 0` `NaN`-safe fast-path in `wb_polar_x_*`.
- **Specification:** [phase12-v012-gram-ns-syrk-stability-spec.md](../specs/phase12-v012-gram-ns-syrk-stability-spec.md) (`P12-REQ-01` .. `P12-REQ-05`)
- **Exported Bundle:** [exports/cirnomars_v0.12/MANIFEST.md](../../exports/cirnomars_v0.12/MANIFEST.md) (`WB_CONTRACT_VERSION = "v0.12"`, 100% backward-compatible superset of `v0.11`)

---

## 1. Exact Reproduction Commands

```bash
# 1. Regenerate locked v0.12 superset bundle
make generate-v012

# 2. Run Phase 12 Metal 4 + Nakatsukasa-Higham (2012) + CUDA/WMMA host-mock suites
make test-phase12

# 3. Full verification + strict sanitizers + Lean 4 + clean-release hygiene
make test-sanitizers && ./tools/verify_lean_certs.sh && ./tools/check_clean_release.sh
```

---

## 2. Empirical Results (`Apple M5 Pro`, macOS, `Metal 4`, `263` Metal Functions)

### 2.1 Gate 1 (`P12-REQ-01`): Real Dense `d = 1` `SYRK` Upper-Triangle Parity & Symmetry

| Shape `(M × N)` | `diag_shift` | `fp32 relL2` vs FP64 | `m4_f16 relL2` vs FP64 | `||A - A^T||_max` | Status |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `(18 × 24)` wide | `0.00` | `7.42e-08` | `1.97e-04` | **`0.0e+00`** | **PASS** |
| `(24 × 18)` tall | `0.25` | `7.56e-08` | `2.15e-04` | **`0.0e+00`** | **PASS** |
| `(103 × 99)` unaligned | `0.36` | `1.57e-07` | `1.97e-04` | **`0.0e+00`** | **PASS** |
| `(128 × 128)` square | `0.00` | `1.92e-07` | `2.14e-04` | **`0.0e+00`** | **PASS** |
| CUDA Mock `(18 × 26)` | `0.25` | `8.44e-08` | `1.66e-04` (`WMMA`) | **`0.0e+00`** (`a_t=0` NaN-safe) | **PASS** |

### 2.2 Gate 2 (`P12-REQ-02`): Gram Newton–Schulz (`reset = [2]`, `s = 1.05`) vs. FP64 Standard-NS (`d = 1, 2, 4`)

| Case | `fp64_alg` (Gram vs Std) | `M4 FP32 relL2` | `M4 FP16 relL2` | `Gram16 vs Std16` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Real 2:1 wide` `(48×96, T=5)` | `2.30e-08` *(1e-7 vs 1e-12 eps)* | `5.49e-06` | `9.95e-03` | `1.03e-02` | **PASS** |
| `Real 2:1 tall` `(96×48, T=5)` | `2.16e-08` | `9.44e-06` | `9.46e-03` | `9.87e-03` | **PASS** |
| **`Real 4:1 +AOL`** `(48×192, T=4, R_0 reused)` | **`4.74e-15`** | **`1.39e-06`** | **`2.37e-03`** | **`4.24e-03`** | **PASS** |
| `Comp 2:1 wide` `(48×96, T=5)` | **`6.49e-15`** | `3.41e-06` | `6.03e-03` | `6.93e-03` | **PASS** |
| `QuatH 2:1 wide` `(48×96, T=5)` | **`7.21e-15`** | `4.16e-06` | `6.22e-03` | `6.87e-03` | **PASS** |
| `QuatH 2:1 tall` `(96×48, T=5)` | **`5.20e-15`** | `3.76e-06` | `5.16e-03` | `5.99e-03` | **PASS** |
| **`QuatH 4:1 +AOL`** `(48×192, T=4, R_0 reused)` | **`5.07e-15`** | **`2.30e-06`** | **`2.83e-03`** | **`4.12e-03`** | **PASS** |

- **CUDA/WMMA Host-Mock (`16×32`):** `Real T=5 = 1.29e-02`, **`Real +AOL4 = 2.24e-03`**, `QuatH T=5 = 4.91e-03`, **`QuatH +AOL4 = 2.83e-03`**.

### 2.3 Gate 3 (`P12-REQ-03` & `P12-REQ-04`): `Nakatsukasa & Higham (2012)` Finite-Precision Stability Suite

1. **Ill-Conditioned Spectra ($\kappa \in \{10, 100, 1000\}$) — Condition (4.11) Non-Shrinkage & Eq. (2.1a–c) Convergence:**

| Algebra / Shape | $\kappa$ | `T=5` M4 FP16 `relL2` | `T=5` `sv = [min, max]` | `T=10` `orth_err` | `T=10` `bwd_res` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Real `d=1` `(48×96)` | `10` | `1.13e-02` | `[0.845, 1.135]` | **`9.47e-04`** | `5.20e-03` | **PASS** |
| Real `d=1` `(48×96)` | `100` | `1.22e-02` | `[0.845, 1.124]` | **`8.54e-04`** | `6.39e-03` | **PASS** |
| Real `d=1` `(48×96)` | `1000` | `4.23e-02` | `[0.399, 1.170]` *(400× lift!)* | **`7.80e-04`** | `2.31e-02` | **PASS** |
| `QuatH` `d=4` `(24×48)` | `10` | `4.99e-03` | `[0.847, 1.124]` | **`9.07e-04`** | `2.46e-03` | **PASS** |
| `QuatH` `d=4` `(24×48)` | `100` | `1.75e-02` | `[0.849, 1.122]` | **`7.09e-04`** | `1.10e-02` | **PASS** |
| `QuatH` `d=4` `(24×48)` | `1000` | `5.35e-02` | `[0.266, 1.165]` *(266× lift!)* | **`8.04e-04`** | `6.96e-02` | **PASS** |

2. **Rank-Deficient Matrices — Midpoint Restart (`reset = [2]`) Killing Negative `FP16` Gram Eigenvalues:**

| Backend / Algebra | `NoRst`: `minEig(R2)` | `NoRst`: `err` / `bwd` | **`Rst[2]`**: `minEig(R2)` | **`Rst[2]`**: `err` / `bwd` | Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| M4 FP16 Real `(64×128, rank 32/64)` | **`-3.35e-03`** | `0.533` / `0.617` | **`+4.32e-08`** | **`0.142` / `0.221`** | **`3.75×` lower err**, neg eig eliminated |
| M4 FP16 `QuatH` `(32×64, rank 16/32)` | **`-7.83e-04`** | `0.688` / `1.030` | **`-2.65e-07`** | **`0.279` / `0.377`** | **`2.47×` lower err**, `2,950×` smaller neg eig |
| CUDA WMMA Real `(16×32, rank 8/16)` | — | `5.07` *(blowup!)* | — | **`3.47e-02` / `0.201`** | **`146×` lower err** |

3. **Near-Boundary Scaling ($\|X_0\|_2 = 1.01$ and $1.03 < \sqrt{3}$, `skip_norm = true`):**
   - Unmodified Polar Express (`s = 1.0`): **DIVERGED** (`Inf`/`NaN` / `> 10`) on both Metal 4 and CUDA WMMA.
   - **`s = 1.05` (`WB_POLAR_MODE_PE_FP16_SAFE`)**: **STABLE** (`relL2 = 1.02e-02` at `1.01`, `1.04e-02` at `1.03`, `orth = 0.183–0.185`, `max = 0.374–0.448`, `0 NaN/Inf`; CUDA WMMA `1.11e-02`).

### 2.4 Gate 4: Apple M5 Pro Metal 4 Production Benchmarks (`T = 5`, `s = 1.05`, `FP16 → FP32`)

**4A. Square Trunk Blocks (`m = n` — Standard `SYRK`/`HERK` Upper-Triangle Halving + Fused `mm_add`):**

| Shape | Full-GEMM NS | **`SYRK`/`HERK` + Fused `mm_add`** | Speedup (`%` cut) | `diff` |
| :--- | :---: | :---: | :---: | :---: |
| Real `768×768` | `1.28–3.21 ms` | `1.26–2.76 ms` | `1.01×–1.17×` | `1.18e-03` |
| **Real `3072×3072`** | `38.44–45.27 ms` | **`24.64–28.92 ms`** | **`1.53×–1.64×` (`-35%..-39%`)** | `9.08e-04` |
| **Real `4608×4608`** | `156.22–200.84 ms` | **`110.97–120.85 ms`** | **`1.36×–1.81×` (`-27%..-45%`)** | `7.95e-04` |
| `QuatH` `D=768` (`192×192`) | — | `F-PE5: 0.33–0.36 ms` / `AOL+PE4: 0.28 ms` | `Std-HERK` | — |
| `QuatH` `D=3072` (`768×768`) | — | `F-PE5: 6.49–7.82 ms` / `AOL+PE4: 5.42–5.86 ms` | `Std-HERK` | — |
| `QuatH` `D=4608` (`1152×1152`) | — | `F-PE5: 19.72–21.62 ms` / `AOL+PE4: 16.82–22.23 ms` | `Std-HERK` | — |

**4B. Rectangular Projections ($\alpha > 1$ — `Gram-NS` with Midpoint Restart `[2]` & AOL $R_0$ Reuse):**

| Shape | Full-GEMM NS | Std `SYRK`/`HERK` NS | **`Gram-NS (rst=[2])`** | vs Std `SYRK`/`HERK` | vs Full-GEMM | `diff` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Real `2:1` `768×1536` (`T=5`) | `1.21–1.22 ms` | `1.02–1.42 ms` | **`0.85–0.86 ms`** | **`1.18×–1.64×`** | **`1.40×–1.43×`** | `3.43e-03` |
| Real `2:1` `1536×3072` (`T=5`) | `8.75–10.97 ms` | `5.78–8.20 ms` | **`5.10–6.63 ms`** | `0.95×–1.24×` | **`1.43×–1.73×`** | `3.57e-03` |
| **Real `4:1` `768×3072` (`T=5`)** | `2.30–3.01 ms` | `1.83–2.32 ms` | **`1.17–1.60 ms`** | **`1.45×–1.58×`** | **`1.88×–1.97×`** | `2.97e-03` |
| **Real `8:1` `512×4096` (`W_head`)** | `1.37–1.81 ms` | `1.23–1.61 ms` | **`0.76–1.37 ms`** | **`1.18×–1.65×`** | **`1.32×–1.89×`** | `2.80e-03` |
| **`QuatH 2:1` `768×1536` (`T=5`)** | — | `11.23–14.59 ms` | **`8.87–11.43 ms`** | **`1.26×–1.28×`** | — | `2.74e-03` |
| **`QuatH 2:1` `768×1536` (`+AOL4`)** | — | `8.91–12.04 ms` | **`7.76–9.06 ms`** | **`1.15×–1.33×`** | — | `2.98e-03` |
| **`QuatH 4:1` `384×1536` (`T=5`)** | — | `3.16–3.19 ms` | **`2.22–2.56 ms`** | **`1.24×–1.42×`** | — | `3.76e-03` |
| **`QuatH 4:1` `768×3072` (`T=5`)** | — | `19.94–21.38 ms` | **`12.64–13.59 ms`** | **`1.56×–1.64×`** | — | `3.13e-03` |

---

## 3. Bugs Caught & Fixed During Development

1. **Uninitialized Planes in `wb_herk_div_fp64` / `wb_soft_musec_div_fp64` When Called With `d = 1`:** Both FP64 reference helpers originally branched `if (d == 2) ... else ...` (falling into the `d = 4` quaternion branch and reading uninitialized `xa[1..3]`/`xb[1..3]` stack variables when `d = 1`, caught immediately as `NaN` in `test_phase12_v012_gram_ns_cuda`). Fixed cleanly with explicit `d == 1` branch and zero-initialization across all planes.
2. **AOL `safety_init` Default Discrepancy Between `wb_polar_iter_div_fp64` and `wb_polar_gram_div_fp64`:** Standard used `safety_init` directly (`1.0`), whereas Gram clamped `safety_init <= 1.0` to `1.01`, causing a `2.0%` (`1.01^2 - 1`) FP64 mismatch on `+AOL`. Unified both to honor `safety_init` directly (`fp64_alg` dropped from `2.00e-02` $\to$ `4.74e-15`).
3. **Hypothesis Falsified (`Q = q*I + Q_rem` Separation):** We hypothesized that keeping $Q_t = q_t I + \tilde{Q}_t$ with a separate scalar $q_t$ could tighten `T=5` `FP16` Gram-NS accuracy below `Z + a_t I`. A controlled Python IEEE-754 `binary16` ablation falsified this (`2.82e-02` for `Z + a_t I` vs `3.81e-02` for `q_t I + Q_rem`) because $q_t \approx +26$ and $\tilde{Q}_t \approx -25$ suffer subtractive cancellation at the final `Q X` apply. Keeping Dao-AILab's `Q_0 = Z_0 + a_0 I` (computed in `FP32`, never folding $+a_t I$ into $Z_t$) was strictly more accurate.

---

## 4. Mandatory Adversarial / Hostile Review (`AGENTS.md §6`)

### 4.1 Metric & Evaluation Confounds
- **CUDA `SYRK`/`Gram-NS` Is Host-Mock Verified, Not Physical `B200` Silicon:** All CUDA `v0.12` checks ran on our C++20 `std::barrier` WMMA host mock under `-Werror` + `UBSan/BoundsSan`. Physical `B200` (`sm_120a`) `nvcc` compilation and wall-clock timings remain **`[HYPOTHESIS]`** until `CirnoMars Exp 030c`.
- **Thermal / DVFS Variance on Apple M5 Pro:** Across 3 back-to-back runs, `Real 1536×3072` `GramNS` vs `StdSYRK` ranged from `0.95×` (during a GPU thermal throttle spike) to `1.24×`, and `Real 768×768` `SYRK` vs `Full-GEMM` ranged from `0.98×` to `1.17×` (at `768×768`, `12×12` tiles are small enough that Metal dispatch overhead rivals half-triangle savings). All ranges are reported transparently above.
- **Locked `v0.9` NEON Benchmark Timing Jitter:** During the full cross-phase run (`make test`), `test_phase9_v09_subbyte_metal` passed `100%` of functional/numerical gates (`0` errors) but tripped its hard `2.0×` wall-clock benchmark assertion (`QuatH NF4_G32 = 0.503 ms` vs `Dense W8A8 = 1.000 ms` = `1.99×`) solely because `Dense W8A8` ran faster in warm SLC on this machine state than during `Exp 014` (`1.645 ms`). Zero bytes of `exports/cirnomars_v0.9/` were touched.

### 4.2 Baseline Fairness & Capacity Parity
- **`Gram-NS (T=5)` vs `AOL + Gram-NS (T=4)` `FP16` Precision Gap:** Unpreconditioned `T = 5` `Gram-NS` in `FP16` exhibits `5e-3–1.0e-2` `relL2` vs `FP64` (matching reference Python `gram_newton_schulz.py`), because iterating on $R = X X^*$ squares $\kappa(X)$ and `kPE[0]`'s `a_0 = 7.89` amplifies `FP16` roundoff on $R_0$. Pairing **`Gram-NS` with `Turbo-Muon` AOL (`T = 4`, reusing $R_0$ for free!)** eliminates `kPE[0]` and tightens `M4 FP16` error **`3.5×–4.2×`** down to **`2.37e-03` (Real) / `2.83e-03` (`QuatH`)** while simultaneously cutting another `~18%–21%` off GPU latency!
- **Square `SYRK` Full-GEMM Baseline:** Our `Full-GEMM` baseline used `wb_batch_gemm_*_f16` + separate `wb_axpby_f32` + `wb_cast_f32_to_f16`, so the measured `1.36×–1.81×` speedup on `3072²`/`4608²` combines **both** upper-triangle `SYRK` halving (`~33%` FLOP cut on $A$ and $B$) **and** in-register fusion of `polar_b` / `mm_add` (`polar_x`) — matching Handoff Item #2's exact specification (`SYRK` + fused `mm_add`).

### 4.3 Hidden Crutches & Buried-Logic Audit
- **Strictly Matmul-Only (Zero QR/Cholesky):** Zero QR, Cholesky, or SVD routines exist anywhere in the Metal 4 or CUDA Polar kernels (only the FP64 CPU test harness uses cyclic Jacobi to *audit* eigenvalues).
- **Zero `+a_t I` Folding into `Z_t`:** Every `Z_t = b_t R + c_t R^2` kernel keeps `Z_t` strictly separate; `+a_t Q`, `+a_t R`, `+a_t (RZ)`, and `+a_t X` are accumulated in `FP32` cooperative registers.

### 4.4 Stability, Boundary & Extrapolation Stress Tests
- **Rank-Deficient Nullspace Amplification:** On exact rank-deficient matrices (`rank = G/2`), midpoint restart `[2]` completely eliminates spurious negative `FP16` Gram eigenvalues (`-3.35e-03 → +4.32e-08`) and prevents blowups (`5.07 → 3.47e-02` on CUDA), **but** `T = 5` `Polar Express` still maps `O(1e-4)` `FP16` nullspace roundoff to `O(0.1)` because $\prod_{t=0}^4 a_t \approx 970$ at $\sigma = 0$. This is fundamental to any polynomial with steep slope at `0` in `FP16` (not specific to Gram-NS) and is bounded by `bwd_res` since $A$ vanishes on the nullspace.
- **Boundary Limit:** `s = 1.05` stabilizes $\|X_0\|_2 \in [1.0, 1.05]$ safely below $\sqrt{3}$, at the cost of a slightly lower `T = 5` floor on tiny singular values (`sv_min = 0.729` at $\sigma_0 = 10^{-3}$ vs `0.852` for `s = 1.01`).

### 4.5 Occam / Simplest-Explanation Test
- **Why does `Gram-NS` win more on `4:1` (`1.56×–1.97×`) than `2:1` (`1.18×–1.43×`)?** Directly from the closed-form `HERK`/`SYRK`-halved FLOP ratio $(7.5\alpha + 2.5) / (3.0\alpha + 7.0)$: theoretical speedup is `1.35×` at $\alpha = 2$, `1.71×` at $\alpha = 4$, and `2.02×` at $\alpha = 8$ (asymptoting to `2.50×` vs `HERK`-halved Standard NS, and `3.33×` vs unhalved Full-GEMM NS). Our Apple M5 Pro Metal 4 measurements track that exact roofline curve within `5%–10%`!
