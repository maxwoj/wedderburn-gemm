# wedderburn-gemm — Researcher & Mathematical Literature Registry

Canonical attribution ledger per [AGENTS.md §2](../AGENTS.md). Every external researcher, paper, and rejected citation is tracked here explicitly.

---

## 1. Tracked Independent Researchers

| Researcher / Handle | Source / Links | Core Contribution | Used / Adapted in `wedderburn-gemm` | Dropped / Not Used | Tracked In |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`@ElliotHaisee`** | X: `https://x.com/ElliotHaisee/status/2137148907125637362` (Dec 27, 2026, reposted by `@cirnosad`; no public repo linked yet) | Demonstrated zero-dependency C++20 compiler factoring $\mathbb{C}$, $\mathbb{H}$, $\mathbb{R}[D_4]$, $\mathrm{Cl}(3,0)$ into verified FP64, NEON, and Apple Metal (`FP32 FMA` + `min_mul` + `simdgroup_matrix FP16→FP32`) fused GEMMs with automatic backward passes (`4.2–4.6 TFLOP/s` on M3 Pro at `1%–3%` DRAM BW, `AI = 1,365–2,730 FLOP/B`) | **`[HYPOTHESIS]`** Target benchmark envelope (`10,000` random products + unaligned `103×19×99` GEMM + roofline `%ALU/%BW` methodology) and algebraic target list (`C`, `H`, `R[D4]`, `Cl(3,0)`) | No external code imported (clean-room implementation from first-principles algebra) | [elliothaisee-x-notes.md](./notes/elliothaisee-x-notes.md) |
| **`@cirnosad`** (`Korobochka` / `evaccorp`) | `evaccorp/MarsMV4`; X: `https://x.com/cirnosad` | Abstract-algebraic design philosophy for compact cache-resident spinor/Clifford AI architectures (`CirnoMars` upstream lineage) | Downstream architectural motivation for Clifford/quaternion projections in `CirnoMars` (`Exp 020`) | — | Companion repo `CirnoMars` |

---

## 2. Verified Mathematical Foundation (Literature)

| Author(s) & Paper | Venue / ID | Role in `wedderburn-gemm` | Epistemic Status |
| :--- | :--- | :--- | :---: |
| **Takanori Maehara & Kazuo Murota** — *A numerical algorithm for block-diagonal decomposition of matrix $*$-algebras with general irreducible components* (2010) & *Algorithm for Error-Controlled Simultaneous Block-Diagonalization of Matrices* (2011) | *Jpn. J. Ind. Appl. Math.* 27(2):263–293; *SIAM J. Matrix Anal. Appl.* 32(2):605–620 | **Primary Stage 1 Foundation:** Compile-time FP64 orthogonal Wedderburn–Artin splitting ($Q \in O(d)$, $\kappa_2 = 1$) for all real matrix $*$-algebras ($\mathbb{C}$, $\mathbb{H}$, $\mathbb{R}[G]$, nondegenerate $\mathrm{Cl}(p,q)$), ensuring `FP16 → FP32` stability and trivial adjoint $Q^\top$ | `[HYPOTHESIS]` (Phase 1) |
| **Kazuo Murota, Yoshihiro Kanno, Masakazu Kojima & Sadayoshi Kojima** — *A numerical algorithm for block-diagonal decomposition of matrix $*$-algebras with application to semidefinite programming* (2010) | *Jpn. J. Ind. Appl. Math.* 27(1):125–160 | Theoretical foundation for numerical commutant-based $*$-algebra decomposition | `[HYPOTHESIS]` (Phase 1) |
| **Murray R. Bremner** — *How to compute the Wedderburn decomposition of a finite-dimensional associative algebra* (2010) | `arXiv:1008.2006` (`math.RA`) | Symbolic reference for future non-semisimple / nilpotent algebras with nontrivial Jacobson radical $\mathrm{Rad}(\mathcal{A}) \neq 0$ (e.g., PGA $\mathrm{Cl}(3,0,1)$); not used for primary Stage 1 because symbolic $P \in GL(d,\mathbb{Q})$ lacks $\kappa_2 = 1$ | `[SPECULATIVE]` (Phase 4) |
| **Field G. Van Zee & Tyler M. Smith** (2017) & **Field G. Van Zee** (2019) — *Implementing High-Performance Complex Matrix Multiplication via the 3m and 4m Methods* / *1M Method* | *ACM TOMS* 44(1) / BLIS | **Primary Stage 2 Foundation:** Packing $\mathbb{C}$ (and analogously $\mathbb{H}$) into real GEMM micro-kernels (`simdgroup_matrix`, Metal 4, NEON) | `[HYPOTHESIS]` (Phase 2) |
| **Nicholas J. Higham** — *Stability of a Method for Multiplying Complex Matrices with Three Real Matrix Multiplications* (1992) | *SIAM J. Matrix Anal. Appl.* 13(3) | **Precision-Gating Policy:** Exact rounding-error bounds governing 4M/1M (`FP16 → FP32`) vs. 3M (`FP32` / `NEON` / `FP64`) | `[HYPOTHESIS]` (Phase 2) |
| **Thomas D. Howell & Jean-Claude Lafon** (1975) & **Hans F. de Groote** (1975) — *Complexity of Quaternion Multiplication* | *Inf. Process. Lett.* | Exact non-commutative bilinear rank $R(\mathbb{H}) = 8$ and explicit $(U, V, W)$ factor tables for FP32/NEON/FP64 `min_mul` | `[HYPOTHESIS]` (Phase 2) |
| **Peter Bürgisser, Michael Clausen & M. Amin Shokrollahi** — *Algebraic Complexity Theory* (1997, Ch. 14) | Springer | **Primary Stage 3 Foundation:** Bilinear tensor rank & cyclic transpose duality for automatic exact backward passes from $(U, V, W)$ | `[HYPOTHESIS]` (Phase 1–2) |
| **Elaye Karstadt & Oded Schwartz** — *Matrix Multiplication, a Little Faster* (2017/2020) | *SPAA* 2017 / *JACM* 2020 | Optional future Stage-3 pass for large FP32/FP64 $M_2(\cdot)$ blocks (explicitly skipped on FP16 `simdgroup_matrix` tiles) | `[SPECULATIVE]` |

---

## 3. Audited & Rejected References (`[QUARANTINED]` — Logged to Prevent Re-Checking)

| Citation | Verified Actual Paper | Reason Rejected |
| :--- | :--- | :--- |
| `arXiv:1909.10616` | H. Zhang et al., *Compiler-Level Matrix Multiplication Optimization for Deep Learning* (2019) | Apache TVM RL/greedy schedule auto-tuner (`G-BFS` / `N-A2C`) for ordinary real GEMM; zero algebraic factorization, zero Wedderburn–Artin, zero adjoints, Python/TVM-dependent. |
| `arXiv:math/0701664` | A. Akhmedov & B. D. Park, *Exotic Smooth Structures on Small 4-Manifolds* (*Invent. Math.*, 2008) | Pure 4-manifold geometric topology (`math.GT`); completely unrelated to associative algebras or GEMM compilation. |
