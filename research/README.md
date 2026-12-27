# wedderburn-gemm — Research Archive Index

All documents follow the epistemic (`[PROVEN]`, `[HYPOTHESIS]`, `[SPECULATIVE]`, `[QUARANTINED]`) and provenance tagging rules in [AGENTS.md](../AGENTS.md).

## Contents

### Attribution & Provenance
- [CREDITS.md](./CREDITS.md) — Canonical ledger of researchers (`@ElliotHaisee`, `@cirnosad`) and verified mathematical literature (Maehara–Murota, Bremner, Van Zee–Smith, Higham, Howell–Lafon, de Groote, Bürgisser–Clausen–Shokrollahi), plus verified non-fits (`arXiv:1909.10616`, `arXiv:math/0701664`).

### External Tracking Notes (`notes/`)
- [elliothaisee-x-notes.md](./notes/elliothaisee-x-notes.md) — Tracked X benchmarks & observations from `@ElliotHaisee` (`HWM status/2137148907125637362`).

### Experiments (`experiments/`)
- [000-template.md](./experiments/000-template.md) — Standard falsifiable experiment log template with mandatory 5-class Adversarial / Hostile Review.
- [001-phase0-fp64-wedderburn.md](./experiments/001-phase0-fp64-wedderburn.md) — **`[PROVEN]`** Phase 0 / Stage 0–3 zero-dependency C++20 Maehara–Murota orthogonal Wedderburn–Artin decomposer, FP64 `C1`–`C5` verifier (`C, H, Cl(3,0), R[D4]`), Higham FP16 cancellation audit, and `C4-POLAR` `PolarNS5` block-diagonalization & algebraic closure proof.
- [002-phase2-metal-neon-mvp.md](./experiments/002-phase2-metal-neon-mvp.md) — **`[PROVEN]`** (MVP $\mathbb{H}+\mathbb{C}$ `C5` + `C7` export) / `PARTIAL` (`C6` `≥2×` FP16 needs `Cl(3,0)`): Empirical Apple M5 Pro roofline (`274.5 GB/s`, `30.46 TFLOP/s` M4, `111 FLOP/B` ridge), Stage 4 multi-backend codegen (`wedderburn_abi.h`, `wedderburn_cpu.h`, `wedderburn_kernels.metal`), `0`-failure `C5` parity across 10 GPU + 4 NEON kernels, `29.47 TFLOP/s` (`97% ALU`, `≤ 2.6%` WtBW), and `exports/cirnomars_v0.1/` bundle.
- [003-phase2b-all-algebras.md](./experiments/003-phase2b-all-algebras.md) — **`[PROVEN]`** Phase 2B full 4-algebra Packed Block-Wedderburn compiler (`C`, `H`, `Cl(3,0)`, `R[D4]`) & clean-room `@ElliotHaisee` reproduction on Apple M5 Pro: `30/30` parity gates `PASS` (`0` failures, including blind $O(d)$-scrambled GPU proof `test_scrambled_gpu`), `102.05 Eff TFLOP/s` on `R[D4]` (`3.35×` HW FP16 peak) & `47.88 Eff TFLOP/s` on `Cl(3,0)` (`2.1%–4.5%` WtBW), `1.03 Eff TFLOP/s` CPU NEON, and `exports/cirnomars_v0.2/` bundle.
- [004-phase3-v03-bridges-polar-gpu.md](./experiments/004-phase3-v03-bridges-polar-gpu.md) — **`[PROVEN]`** Phase 3 (`v0.3`, isolated worktree `phase3-v03`): auto-generated single-pass Row-Major & FP32→FP16 bridges (obsoletes `exp020_wb_bridge.metal`), persistent Wedderburn-space `Cl(3,0)` (`1.30×–1.83×` faster than Dense M4 FP16 across `D=1344..2688`), zero-sync/zero-transpose GPU Metal 4 & NEON `C4-POLAR` `PolarNS5` (`16/16 PASS`, `33.5×–48.3×` faster than CPU, `2.66×–25.31×` faster than Dense M4), and `exports/cirnomars_v0.3/` bundle.
- [005-phase4a-spinor-module.md](./experiments/005-phase4a-spinor-module.md) — **`[PROVEN]`** Phase 4A (`v0.4`, branch `phase4-v04`, merged to `main`): automatic minimal left spinor-module lowering ($\mathrm{Cl}(3,0) \curvearrowright \mathbb{C}^2 \cong \mathbb{R}^4$ for `CirnoMars Exp 020b` $S^3$ lifting), `float4`/`half2` spinor bridges, single-pass `wb_phi_pack_*`, `C4-POLAR-SPINOR` ($s_0 = 2\|W\|_F$), blind $O(8)$-scrambled `Cl(3,0)_rot ↷ C^2` GPU proof (`0` failures), and `exports/cirnomars_v0.4/` bundle.
- [006-phase4b-bremner-radical-pga.md](./experiments/006-phase4b-bremner-radical-pga.md) — **`[PROVEN]`** Phase 4B (branch `phase4b-radical`): Bremner (`arXiv:1008.2006`) Dickson–Cartan trace-form radical quotient + polar-orthogonalized skew-dual compiler (`Dual`, `DH(SE3)`, `3D PGA Cl(3,0,1)` + blind $O(8)/O(16)$-scrambled GPU proof + fail-closed `R[x]/(x^3)` guard, `0` failures), hitting **`66.09 Eff TF/s`** on `3D PGA` (`16×` wt cut) and **`37.29 Eff TF/s`** on `DH(SE3)` (`8×` wt cut).
