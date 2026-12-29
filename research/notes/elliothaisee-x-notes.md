# `@ElliotHaisee` — X Technical Tracking Notes

> **Origin:** `[THIRD-PARTY]` read-only tracking of `https://x.com/ElliotHaisee` (discovered via `@cirnosad` repost on Dec 27, 2026)
> **Epistemic Status:** **`[HYPOTHESIS]` / External Self-Reported Benchmark** — Nothing below is treated as `[PROVEN]` in `wedderburn-gemm` until independently built and verified in `research/experiments/`.

## Tracking Cursor

| Field | Value |
| :--- | :--- |
| **Account** | `https://x.com/ElliotHaisee` |
| **Last Checked** | `2026-12-29 22:25 CET` (`2026-12-29 21:25 UTC`) |
| **High-Water Mark Status ID** | Posts: `https://x.com/ElliotHaisee/status/2137939750917157133` (`2026-12-29 16:52 CET`) · Earlier: `status/2137148907125637362` (`2026-12-27 12:29 CET`) |
| **Public Repo Status** | None linked as of `2026-12-29 22:25 CET` |

---

## Captured Post (`status/2137148907125637362`, Dec 27, 2026)

> *"Zero-dependency C++20 compiler that factors finite-dimensional algebras and generates verified FP64, multi-core ARM NEON, and Apple Metal (FP32 + simdgroup_matrix FP16) fused GEMM kernels with automatic backward passes. 4.6 TFLOP/s on M3 Pro GPU (1–4% DRAM BW) for now"*

### Reported Benchmark Telemetry (`Apple M3 Pro`, `M=P=K=1024`, IEEE-754 Strict Mode)
- **Empirical Roofline:** Peak DRAM BW = `117.5 GB/s`, Peak FP32 FMA ALU = `4,810.4 GFLOP/s`, Ridge = `40.95 FLOP/Byte`.
- **Verification Gates (`10,000` Random Products + Unaligned `M=103, P=19, K=99`):** All `PASS` (`< 1e-6` FP32 `fma`/`min_mul`, `< 2e-3` `sg_fp16`).
- **Measured `simdgroup_matrix FP16→FP32` Performance:**
  - `Complex C (n=2)`: `3,423.0` Eff GFLOP/s (`AI = 682.7 FLOP/B`, `71% ALU / 4% BW`)
  - `Quaternions H (n=4)`: `4,216.1` Eff GFLOP/s (`AI = 1,365.3 FLOP/B`, `88% ALU / 3% BW`)
  - `Dihedral R[D4] (n=8)`: `4,618.4` Eff GFLOP/s (`AI = 2,730.7 FLOP/B`, `96% ALU / 1% BW`)
  - `Clifford Cl(3,0) (n=8)`: `4,269.3` Eff GFLOP/s (`AI = 2,730.7 FLOP/B`, `89% ALU / 1% BW`)
- **Key Architectural Signal (`min_mul` vs `fma` vs `sg_fp16`):** Notice for `D4 (n=8)` and `Cl(3,0) (n=8)`, `min_mul` achieves `4,468.9` / `2,746.3` Eff GFLOP/s from only `1,538.1` / `1,546.3` Exec GFLOP/s (`2.9×` / `1.8×` algebraic FLOP compression!), while `sg_fp16` saturates `89%–96%` of GPU ALU at just `1%` DRAM bandwidth.

---

## Captured Post (`status/2137939750917157133`, Dec 29, 2026)

> *"Applying the factorization found by the compiler to Apple MPS speeds it up by up to 4.75× on 1024³ ops (D₄: 33.3 → 7.0 ms). During real training, MPS spends 1.34 s just launching small ops (3.40 s total). The fused kernel cuts it to 1.74 s (2.57× less RAM vs compiled MLX)."*

### Reported Telemetry (`Apple M3 Pro`, 14-core GPU, 5 warmup + 35 runs median ± IQR)
- **1024³ GEMM Ablation (6 Algebras — `MPS-Factored` vs `Fused Zero-Dep` vs `MLX F+C` vs `MPS Naive`):**
  - `Complex C` (`R=3/4, -25%`): MPS-F `4.43 TF/s` (`1.95 ms`, `1.17×` vs MPS-naive `2.28 ms`), Fused `3.55 TF/s` (`2.43 ms`)
  - `Quaternions H` (`R=10/16, -37.5%`): MPS-F `5.93 TF/s` (`5.79 ms`, `1.44×` vs `8.36 ms`), Fused `5.17 TF/s` (`6.64 ms`) *(note: `wedderburn-gemm` already uses exact Howell–Lafon `R=8/16, -50%`!)*
  - `Dihedral R[D4]` (`R=12/64, -81.2%`): MPS-F `19.62 TF/s` (`7.01 ms`, **`4.75×`** vs `33.25 ms`), Fused `14.12 TF/s` (`9.74 ms`)
  - `Clifford Cl(3,0)` (`R=24/64, -62.5%`): MPS-F `10.25 TF/s` (`13.41 ms`, `2.50×` vs `33.58 ms`), Fused `6.32 TF/s` (`21.75 ms`)
  - `Octonions O` (`R=40/64, -37.5%`): MPS-F `6.11 TF/s` (`22.50 ms`, `1.50×` vs `33.73 ms`), Fused `4.87 TF/s` (`28.24 ms`) *(clue: `wedderburn-gemm` can beat this with Cayley–Dickson + Howell–Lafon **`R=32/64, -50%`**!)*
  - `Spacetime Cl(3,1)` (`n=16, R=64/256, -75%`): MPS-F `14.44 TF/s` (`38.07 ms`, `3.55×` vs `135.24 ms`), Fused `11.02 TF/s` (`49.86 ms`)
- **Real Physics Training Ablation (`Spacetime Cl(3,1)`, 30 Epochs Adam, `D=256`, `Train=1024`, `Test=256`, `B=256`):**
  - Strict FP32 (`R² = 0.7441`, `RelL2 = 0.5056` identical across all rows): `Ours Fused sg_min` **`1.74 s`** (`GPU 1.71 s`, `164.0 MB`, `1.95×` vs `MPS-F` `3.40 s` [which burns `1.34 s` CPU dispatch overhead], `1.97×` vs `MLX F+C` `3.42 s` / `412 MB` peak RAM).
  - Mixed Precision (`FP16` compute, `FP32` master): `Ours sg_min` **`1.22 s`** (`126 MB`, `R²=0.7464`) vs `MLX F+C` `2.57 s` (`364 MB`, degraded `R²=0.5806`).
- **Actionable Clues Adopted for Phase 7 ([phase7-fused-octonion-mps-spec.md](../specs/phase7-fused-octonion-mps-spec.md)):** (1) 1-dispatch tile-fused packed kernels (`Cl(3,1)`, `Cl(3,0)`, `R[D4]`, `O`) eliminating dispatch & scratch-RAM overhead; (2) Stage 1C non-associative Cayley–Dickson Octonions at **`R=32/64`**; (3) Spacetime `Cl(3,1)` benchmark + real multi-epoch training wall-clock/dispatch/RSS audit; (4) optional `wedderburn_mps.h` plug-in.
