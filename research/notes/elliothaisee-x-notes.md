# `@ElliotHaisee` — X Technical Tracking Notes

> **Origin:** `[THIRD-PARTY]` read-only tracking of `https://x.com/ElliotHaisee` (discovered via `@cirnosad` repost on Dec 27, 2026)
> **Epistemic Status:** **`[HYPOTHESIS]` / External Self-Reported Benchmark** — Nothing below is treated as `[PROVEN]` in `wedderburn-gemm` until independently built and verified in `research/experiments/`.

## Tracking Cursor

| Field | Value |
| :--- | :--- |
| **Account** | `https://x.com/ElliotHaisee` |
| **Last Checked** | `2026-12-27 17:24 CET` (`2026-12-27 16:24 UTC`) |
| **High-Water Mark Status ID** | Posts: `https://x.com/ElliotHaisee/status/2137148907125637362` (`2026-12-27 12:29 CET`) · Replies: `status/2137196348772597983` (off-topic) |
| **Public Repo Status** | None linked as of `2026-12-27 17:24 CET` (`0` replies on thread, `569` views; no new compiler/math posts) |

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
