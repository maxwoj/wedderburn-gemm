# Experiment 005 — Phase 4A (`v0.4`): Automatic Minimal Left Spinor-Module Action ($\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2$)

- **Date:** `2026-12-27`
- **Status:** **`[PROVEN]`** (`0` failures across all FP64, Multi-Core NEON, Metal 4 GPU, `float4` AoS / RM bridges, blind $O(8)$-scrambled `Cl(3,0)_rot ↷ C^2`, and `C4-POLAR-SPINOR` gates; `exports/cirnomars_v0.4/` locked on branch `phase4-v04`)
- **Origin / Provenance:**
  - **`[OUR IDEA: wedderburn-gemm]`:** General minimal left spinor-module lowering from Maehara–Murota's simple block decomposition ($M_n(\mathbb{D}) \curvearrowright \mathbb{D}^n$, automatically discovering $\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2 \cong \mathbb{R}^4$ with zero hand-coding), exact `C4-POLAR-SPINOR` Frobenius scaling ($s_0 = \sqrt{\delta}\alpha_\lambda \|W\|_F = 2\|W\|_F$), single-pass $\Phi(W)$ packing (`wb_phi_pack_<alg>`), and coalesced `float4`/`half2` $S^3 \cong \mathbb{C}^2$ activation bridges.
  - **Consumer Motivation:** Directly motivated by `CirnoMars Exp 020` Section 4.5's geometric-alignment finding (lifting spinors from $S^2$ `3D` to $S^3 \cong SU(2) \cong \mathbb{C}^2$ `4D`, where $\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2$ provides the exact **`2×`-compressed, full-$\mathrm{GL}(2,\mathbb{C})$** rung between Dense `1×` and Quaternion $\mathbb{H}$ `4×` with zero activation `F`-packing!).
- **Hardware:** Apple M5 Pro (`macOS 27.3`, MSL 4.0).

---

## 1. Mathematical Derivation & Falsification Criteria

Given any simple Wedderburn block $\Phi: \mathcal{A} \xrightarrow{\sim} M_n(\mathbb{D})$ (`n > 1`) with $\Phi(w) = \alpha_\lambda F(w)$ ($F \in O(d)$), the regular representation duplicates the minimal left module $V = \mathbb{D}^n$ ($\dim_{\mathbb{R}} V = n\delta$) $n$ times: $M_n(\mathbb{D}) \cong V^{\oplus n}$. Lowering directly onto $V = \mathbb{D}^n$ gives:
1. **Forward:** $Y = \alpha (X \cdot \Phi(W)) + \beta Y$ with $X \in \mathbb{D}^{M \times n K_s}$, $W \in \mathcal{A}^{K_s \times N_s}$, $Y \in \mathbb{D}^{M \times n N_s}$ — **zero `F`-transform on $X$ or $Y$!**
2. **Adjoint `dX`:** $dX = dY \cdot \Phi(W)^\dagger$ (`1` single `wb_gemm_bwd_dA_<leaf>`).
3. **Adjoint `dW`:** Because $\langle dY, X \cdot \Phi(\delta W) \rangle_{\mathbb{D}} = \langle X^\dagger dY, \alpha_\lambda F(\delta W) \rangle_{\mathbb{R}} = \langle \alpha_\lambda F^\top(X^\dagger dY), \delta W \rangle_{\mathbb{R}}$, `dW` is `wb_gemm_bwd_dB_<leaf>(X, dY)` followed by existing `wb_wbunpack_<alg>_f32` ($\alpha_\lambda F^\top$) — **exact with zero extra scaling factor!**
4. **`C4-POLAR-SPINOR`:** The real operator $L_{\text{spinor}}(W) \in \mathbb{R}^{(n\delta K_s)\times (n\delta N_s)}$ satisfies $\|L_{\text{spinor}}(W)\|_F = \sqrt{\delta}\,\alpha_\lambda \|W\|_F$ (`2 ||W||_F` for $\mathrm{Cl}(3,0)$, $\sqrt{2}\times$ tighter than regular `||L(W)||_F = sqrt(8)||W||_F`).

**Falsification Gates:**
- FP64 equivalence vs. explicit real matrix $L_{\text{spinor}}(W)$ `< 1e-13`, adjoint dot `< 1e-13`, centered FD `< 1e-10`.
- Unaligned `(103×99×19)` NEON & Metal 4 (`fp32`, `m4_fp16`) parity across `C^2` SoA, `float4` AoS, and RM bridges `< 1e-6` / `< 2e-3`.
- Blind $O(8)$-scrambled `Cl(3,0)_rot ↷ C^2` GPU JIT `< 1e-6`.
- `C4-POLAR-SPINOR` vs. dense FP64 `PolarNS5(L_spinor(W))` on Square/Tall/Wide/Zero: `relL2 < 1e-5` (NEON & GPU FP32), `< 5e-3` (pure 5-step GPU FP16).

---

## 2. Reproducible Commands

```bash
cd wedderburn-gemm-v03
make test-phase0 test-scrambled-gpu test-phase4
```

---

## 3. Experimental Results (`[PROVEN]`, `0` Failures)

### 3.1 Verification Gates
| Gate | Result | Status |
| :--- | :--- | :---: |
| `[1]` FP64 Real-Matrix Equivalence (`13×11×9`) | `matEq=0.00e+00`, `adjointDot=1.75e-15`, `centeredFD=6.20e-12` | **`PASS`** |
| `[2]` Multi-Core NEON (`103×99×19`, `C^2` SoA) | `fwd=5.18e-07`, `b1=5.17e-07`, `dX=1.98e-07`, `dW_b1=4.49e-07` | **`PASS`** |
| `[2]` Metal 4 `fp32` (`103×99×19`, `float4` AoS + RM) | `AoS=4.58e-07`, `b1=4.48e-07`, `RM=4.58e-07`, `dX=2.54e-07`, `dW_b1=3.42e-07` | **`PASS`** |
| `[2]` Metal 4 `m4_fp16` (`103×99×19`, `float4` AoS + RM) | `AoS=2.72e-04`, `b1=2.60e-04`, `RM=2.72e-04`, `dX=3.21e-04`, `dW_b1=2.74e-04` | **`PASS`** |
| `[3]` Blind $O(8)$-Scrambled `Cl(3,0)_rot ↷ C^2` GPU JIT | `fwd=5.97e-07`, `dX=3.08e-07`, `dW=3.99e-07` | **`PASS`** |
| `[4]` `C4-POLAR-SPINOR` (`Sq/Tl/Wd/Zero`, `s_0 = 2||W||_F`) | `NEON ≤ 1.28e-06`, `GPU_FP32 ≤ 1.13e-06`, `GPU_FP16 = 3.15e-03..3.54e-03` (`Zero=0.00e+00`) | **`PASS`** |

### 3.2 Complete $S^3$ (`D = 4H`) Expressivity-vs-Speed Ladder (`BT = 6144`, Idle M5 Pro)
| Operator Algebra | Weight Cut | `D=1344` M4 FP16 (`vs Dense`) | `D=2688` M4 FP16 (`vs Dense`) | `D=2688` M4 FP32 (`vs Dense`) |
| :--- | :---: | :---: | :---: | :---: |
| **Dense Real** | `1×` | `0.737 ms` (`1.00×`) | `3.967 ms` (`1.00×`) | `12.408 ms` (`1.00×`) |
| **$\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2$ (Persist)** | **`2×`** | `0.868 ms` (`0.85×`) | `4.461 ms` (`0.89×`) | **`11.543 ms` (`1.07×`)** |
| **$\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2$ (`float4` AoS Bridge)** | **`2×`** | `1.331 ms` (`0.55×`) | `5.403 ms` (`0.73×`) | — |
| **Quaternion $\mathbb{H}$ (Persist)** | **`4×`** | `1.020 ms` (`0.72×`) | `4.697 ms` (`0.84×`) | — |
| **Regular $\mathrm{Cl}(3,0)$ (Persist)** | **`8×`** | **`0.557 ms` (`1.32×`)** | **`2.589 ms` (`1.53×`)** | — |

---

## 4. Mandatory 5-Class Adversarial / Hostile Review (`AGENTS.md §5`)

1. **Metric & Evaluation Confounds — Contended vs. Idle Dense Baseline:** On our second run (`step-462`), concurrent GPU activity briefly inflated Dense `D=1344` from `0.737 ms` to `1.270 ms` (making `Cl(3,0) ↷ C^2` appear `1.43×` faster than Dense!). We **reject** that contended artifact and report the true idle-GPU numbers (`0.737 vs 0.868 ms` = `0.85×` FP16 at `D=1344`, `3.967 vs 4.461 ms` = `0.89×` FP16 at `D=2688`), which match theory: `4M` complex GEMM has the exact same real FLOP count (`32 M Ks Ns`) as Dense real (`1.00×` FLOPs) while halving weight bytes (`2×`) and running at ~`90%` of Dense tile efficiency due to 2-plane accumulation.
2. **Baseline Fairness & Capacity Parity:** `Cl(3,0) ↷ C^2` does NOT claim an FP16 FLOP cut over Dense (`1.00×` FLOPs in Higham-safe `4M`, `1.33×` in `3M` FP32); its scientific win is **`2×` parameter compression + exact $\mathrm{GL}(2,\mathbb{C})$ Lorentz/Pauli spinor equivariance + `2×` `PolarNS5` FLOP cut**, strictly outperforming Quaternion $\mathbb{H}$ (`0.868 vs 1.020 ms`, `4.461 vs 4.697 ms`) in BOTH wall time AND algebraic expressivity ($\dim \mathrm{GL}(2,\mathbb{C}) = 8$ vs $\dim \mathbb{H} = 4$)!
3. **Hidden Crutches & Zero-Handcoding Audit:** Proven via `[3]`, which scrambled `Cl(3,0)` by a dense random $O(8)$ rotation and JIT-compiled Stage 0 → Stage 4 → M5 Pro GPU with `< 5.97e-07` error on `fwd/dX/dW`.
4. **Stability & Boundary Stress Tests:**
   - **Why `C4-POLAR-SPINOR` FP16 `relL2` is `3.15e-03–3.54e-03` vs `1.97e-03–2.38e-03` for Regular `Cl(3,0)`:** Because `s_0 = 2||W||_F` is $\sqrt{2}\times$ tighter than regular `sqrt(8)||W||_F`, singular values converge to the quintic peak (`~1.2`) one iteration earlier, incurring one extra `14.6×` quintic cancellation round in pure FP16. Exact GPU FP32 holds **`1.06e-06 – 1.13e-06`**.
   - **Alignment safety:** `wb_spinor_aos_to_c2` uses `float4` / `half2` loads/stores aligned to `16 B` / `4 B` for EVERY `(M, K_s)` (including odd `103 × 99`) because every spinor is 4 floats and every complex pair is 2 elements!
5. **Occam / Simplest-Explanation Test:** *"Isn't `Cl(3,0) ↷ C^2` mathematically isomorphic to a `(2 K_s × 2 N_s)` complex linear layer?"* — **YES!** That IS the Wedderburn–Artin theorem ($\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$): any $\mathrm{Cl}(3,0)$ operator acting on a minimal left spinor ideal IS a complex $2 \times 2$ block matrix! The value of compiling it through `wedderburn-gemm` is keeping weights parameterized and orthogonalized (`C4-POLAR-SPINOR`) directly in the canonical geometric-algebra basis $\{1, e_1, e_2, e_{12}, e_3, e_{13}, e_{23}, e_{123}\}$ (scalar, vector, bivector, pseudoscalar grades!) with exact orthogonal isomorphism $\Phi = \sqrt{2} F$, so `CirnoMars` can inspect/regularize geometric grades (e.g., scalar+bivector $\mathrm{Spin}(3)$ rotors vs. vector/pseudoscalar boosts) with zero hand-derived math!

---

## 5. Verdict & Next Phase
- **Phase 4A (`v0.4`): `[PROVEN]`** (`0` failures; `exports/cirnomars_v0.4/` locked on `phase4-v04`).
- **Next Up (`Phase 4B / Exp 006`):** Non-Semisimple Radical Quotient (**Bremner `arXiv:1008.2006`**) — extending Stage 1 beyond semisimple $*$-algebras to **Dual Numbers $\mathbb{R}[\varepsilon]/(\varepsilon^2=0)$**, **Dual Quaternions $\mathbb{D}\mathbb{H}$ (`SE(3)` rigid motions, `d=8`)**, and **Projective Geometric Algebra $\mathrm{Cl}(3,0,1)$ (`d=16`)**.
