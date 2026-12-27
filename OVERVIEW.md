# wedderburn-gemm — Architecture Overview

> **Origin:** `[OUR IDEA: wedderburn-gemm]` grounded in verified `[THIRD-PARTY]` algebraic literature
> **Status:** Stages 0–4 Full 4-Algebra Compiler ($\mathbb{C}, \mathbb{H}, \mathrm{Cl}(3,0), \mathbb{R}[D_4]$ + blind $O(d)$-scrambled GPU proof, FP64 + Multi-Core ARM64 NEON + Apple Metal 3/4, `exports/cirnomars_v0.2/`) & `C4-POLAR` **`[PROVEN]`** (`Exp 001`–`003`); `CirnoMars` Neural Training Ablations (`Exp 020`) **`[HYPOTHESIS]`** (Next: Phase 3)

---

## 1. Core Motivation (Why Algebraic GEMMs?)

In modern neural networks and our companion **`CirnoMars`** spinor engine (`Exp 017`), once custom dynamical kernels are fused, **dense real GEMMs** ($C = AB$, $W \in \mathbb{R}^{D \times D}$) become the primary wall — both in GPU execution time (`53.3%` in `CirnoMars Exp 017`) and in memory footprint/bandwidth.

When a linear operator respects the multiplication law of a $d$-dimensional real associative algebra $\mathcal{A}$ ($\mathbb{C}$, $\mathbb{H}$, $\mathbb{R}[D_4]$, $\mathrm{Cl}(3,0)$):
- Parameter storage and DRAM weight reads drop by **`d×`** (`2×`, `4×`, `8×`) for the exact same effective feature width!
- Arithmetic intensity (`FLOP/Byte`) jumps from `~40–100` up to **`680–2,730 FLOP/B`**, pushing Apple Silicon GPUs cleanly into the **`88%–96%` ALU compute-bound regime at only `1%–4%` DRAM bandwidth** (as demonstrated by `@ElliotHaisee` on M3 Pro).
- For **`CirnoMars`**, this allows **`4×–8×` wider spinor cores** (`~68M–136M`-equivalent width) to fit inside the exact same **`16 MiB` L2/SLC and ANE SRAM** tier while preserving exact non-Abelian Clifford/quaternion geometric structure.

---

## 2. Four-Stage Compiler Pipeline (`[PROVEN]` — `Exp 001`–`003`)

```text
Structure Constants T_{ijk} (e_i e_j = sum_k T_{ijk} e_k)
  │
  ▼  Stage 0: Axiom & Involution Verifier (FP64)
  │    - Verify associativity & *-involution closure (L_x^T in A)
  │
  ▼  Stage 1: Orthogonal Wedderburn-Artin Splitting (Maehara & Murota 2010/2011)
  │    - Compile-time FP64 commutant nullspace + symmetric eigendecomposition
  │    - Construct Q in O(d) (kappa_2 = 1) splitting A -> ⊕_λ M_{n_λ}(D_λ)
  │    - Optional butterfly canonicalizer snapping Q to sparse {0, ±1} transforms
  │      * R[D_4]  -> R^4 ⊕ M_2(R)   (64 -> 12 real GEMMs, 5.33x exact FLOP cut)
  │      * Cl(3,0) -> M_2(C)         (64 -> 32 real GEMMs [4M] / 16 on C^2 spinors)
  │
  ▼  Stage 2: Division-Algebra Leaf Lowering (D_λ in {R, C, H})
  │    - Precision-gated by Higham (1992) stability bounds:
  │      * simdgroup_matrix FP16->FP32 / Metal 4: stable 4M/1M (C) & 16M (H)
  │      * FP32 FMA / ARM NEON / FP64: min_mul 3M (C, R=3) & Howell-Lafon 8M (H, R=8)
  │
  ▼  Stage 3: Automatic Exact Adjoint / Backward Pass (Burgisser-Clausen-Shokrollahi 1997)
  │    - Bilinear cyclic duality on (U, V, W) tensors -> exact dL/dA & dL/dB
  │    - Wedderburn adjoint via Q^T and Hermitian/quaternion conjugate †
  │
  ▼  Stage 4: Multi-Backend Codegen & Mandatory Verification Suite
       - Emits standalone C++20 FP64, ARM64 NEON, and Apple Metal (.metal) kernels
       - Runs 10,000 random products + unaligned (103x19x99) GEMM + FD gradcheck + Roofline
```

---

## 3. Clean Integration Contract with `CirnoMars`

1. `wedderburn-gemm` develops, verifies, and benchmarks all algebraic kernels independently in `~/Projects/CirnoBrain/wedderburn-gemm`.
2. When an algebra backend (e.g., $\mathbb{H}$ or $\mathrm{Cl}(3,0)$ `FP16 → FP32` Metal 4 + FP64 reference) passes all 5 verification gates, `wedderburn-gemm` exports a self-contained header/shader bundle (`generated/wg_<alg>.metal` + `generated/wg_<alg>.h`).
3. `CirnoMars` imports only those generated artifacts for controlled A/B ablations (`Exp 020`: Dense Real vs. Quaternion $\mathbb{H}$ vs. Clifford $\mathrm{Cl}(3,0)$ projections at matched byte budget & matched width) without coupling build systems.
