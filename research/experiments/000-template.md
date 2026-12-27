# Experiment NNN — <Short Descriptive Title>

- **Date:** YYYY-MM-DD
- **Status:** `[HYPOTHESIS]` / `[PROVEN]` (`PASS` | `PARTIAL PASS` | `FAIL`)
- **Origin:** `[OUR IDEA: wedderburn-gemm]` / `[THIRD-PARTY → ADAPTED: wedderburn-gemm]`
- **Code:** `<paths to src/, generated/, tests/, benchmarks/>`
- **Hardware:** Apple M5 Pro (`18c` CPU, `64 GB` Unified Memory, macOS `27.3`)

---

## 1. Hypothesis & Falsification Criteria

- **Hypothesis:** ...
- **Pass Criteria:** ...
- **Fail Criteria:** ...

---

## 2. Mathematical Formulation & Compiler Pass

State exact structure constants, orthogonal decomposition $Q \in O(d)$, conditioning $\kappa_2(Q)$, leaf lowering (`4M/1M` vs `min_mul`), and adjoint derivation.

---

## 3. Mandatory Verification Gates (`AGENTS.md §4`)

| Gate | Target | Measured | Verdict |
| :--- | :---: | :---: | :---: |
| Axiom & $*$-Closure (FP64) | `< 1e-14` | — | — |
| Orthogonality $\|Q^\top Q - I\|_F$ | `< 1e-12` | — | — |
| `10,000` Random Products (FP32 / FP16) | `< 1e-6` / `< 2e-3` | — | — |
| Unaligned GEMM (`103×19×99`) | `< 1e-6` / `< 2e-3` | — | — |
| Centered FD Backward Parity (`dA`, `dB`) | `< 1e-4` / `< 5e-3` | — | — |

---

## 4. Roofline & Hardware Benchmark Telemetry

| Algebra | Variant | GPU (`us`) | Eff GFLOP/s | Exec GFLOP/s | Read GB/s | AI (`FLOP/B`) | `%ALU / %BW` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| — | — | — | — | — | — | — | — |

---

## 5. Mandatory Adversarial / Hostile Review (`AGENTS.md §5`)

1. **Metric & Roofline Confounds:** ...
2. **Baseline Fairness (vs. Apple MPS / Metal 4 Dense GEMM):** ...
3. **Numerical Stability & FP16 Conditioning:** ...
4. **Boundary & Unaligned Edge Cases:** ...
5. **Occam / Simplest-Explanation Test:** ...

---

## 6. Verdict & Next Decision

...
