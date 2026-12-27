# wedderburn-gemm

> **Status:** Private Companion Repository to [`CirnoMars`](https://github.com/maxwoj/CirnoMars)
> **Origin:** `[OUR IDEA: wedderburn-gemm]` (clean-room C++20 algebraic compiler inspired by `@ElliotHaisee`'s Apple Metal finite-dimensional algebra benchmarks and `@cirnosad`'s abstract-algebraic AI architecture)
> **Discipline:** Strict epistemic, provenance, and verification rules in [AGENTS.md](./AGENTS.md).

---

## Mission

**`wedderburn-gemm`** is a zero-dependency C++20 compiler that takes the structure constants of a finite-dimensional real associative algebra $\mathcal{A}$ (such as $\mathbb{C}$, Quaternions $\mathbb{H}$, Dihedral group algebra $\mathbb{R}[D_4]$, or Clifford algebra $\mathrm{Cl}(3,0)$), automatically discovers its orthogonal Wedderburn–Artin block-diagonal decomposition and bilinear factorizations, and emits **verified, standalone kernels with exact automatic backward passes** for:

- **FP64 CPU Reference** (exact ground truth & finite-difference oracle)
- **Multi-Core ARM64 NEON** (Apple Silicon CPU)
- **Apple Metal (`FP32 FMA`, `simdgroup_matrix FP16→FP32`, and Metal 4 `mpp::tensor_ops`)**

Its primary downstream consumer is **`CirnoMars`** (`Exp 020+`), where replacing dense real `D×D` projections with Quaternion $\mathbb{H}$ (`4×` weight compression) or Clifford $\mathrm{Cl}(3,0)$ (`8×` weight compression) algebraic layers targets **`1%–4%` DRAM bandwidth** (`AI = 1,365–2,730 FLOP/B`) so wider spinor cores stay 100% resident inside L2/SLC and ANE SRAM.

---

## Verified Mathematical Foundation

1. **Stage 1 — Orthogonal Wedderburn–Artin Splitting ($\kappa_2 = 1$):** Numerical orthogonal block-diagonalization of real matrix $*$-algebras (**Maehara & Murota, 2010/2011**) in compile-time FP64 — automatically decomposing $\mathbb{R}[D_4] \cong \mathbb{R}^4 \oplus M_2(\mathbb{R})$ (`64 → 12` real GEMMs) and $\mathrm{Cl}(3,0) \cong M_2(\mathbb{C})$ (`64 → 32` real GEMMs, or `16` on spinor left ideals $\mathbb{C}^2$) with guaranteed orthogonal conditioning $\kappa_2(Q) = 1$ for FP16 safety. *(Symbolic reference for future non-semisimple radical quotients: Bremner, `arXiv:1008.2006`.)*
2. **Stage 2 — Division-Algebra Leaf Lowering:** **Van Zee & Smith (2017)** / **Van Zee (2019)** (3M/4M/1M real-GEMM packing), **Higham (1992)** (FP16 cancellation bounds gating 4M/16M on `FP16→FP32` vs. 3M/8M on `FP32`/`NEON`/`FP64`), and **Howell & Lafon / de Groote (1975)** (exact non-commutative quaternion bilinear rank $R(\mathbb{H}) = 8$).
3. **Stage 3 — Automatic Exact Adjoint / Backward Passes:** **Bürgisser, Clausen & Shokrollahi (1997)** bilinear cyclic duality over $(U, V, W)$ factor tables plus exact Hermitian/quaternion conjugate $\dagger$ on Wedderburn blocks — zero hand-derived gradient kernels.

---

## Integration Contract with `CirnoMars`

`wedderburn-gemm` stays strictly isolated from `CirnoMars` as a standalone utility compiler repo synced via two files + self-contained export bundles:
- **Consumer Spec (`CirnoMars`):** `../MARS/research/specs/wedderburn-gemm-contract.md` (`CONTRACT_VERSION v0.1`)
- **Producer Dashboard (`wedderburn-gemm`):** [STATUS.md](./STATUS.md) (tracks contract gates `C1`–`C8`, verified tolerances, and latest `exports/cirnomars_v0.1/` bundle SHA-256)

---

## Repository Map

- [STATUS.md](./STATUS.md) — **Start here in any new session:** live sync dashboard vs. `CirnoMars` contract `v0.1` + kickoff prompt.
- [AGENTS.md](./AGENTS.md) — Epistemic hygiene, provenance, verification gates, and mandatory 5-class Hostile Review.
- [OVERVIEW.md](./OVERVIEW.md) — Compiler pipeline architecture, roofline goals, and `CirnoMars` integration contract.
- [ROADMAP.md](./ROADMAP.md) — Falsifiable phased roadmap (Phases 0–4).
- [ORGANIZATION.md](./ORGANIZATION.md) — Canonical directory layout and build rules.
- [research/CREDITS.md](./research/CREDITS.md) — Canonical provenance ledger (tracking `@ElliotHaisee`, `@cirnosad`, and verified mathematical literature).
- [research/notes/elliothaisee-x-notes.md](./research/notes/elliothaisee-x-notes.md) — Tracking log for `@ElliotHaisee`'s X benchmarks & breadcrumbs.
