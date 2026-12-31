# wedderburn-gemm — Researcher & Mathematical Literature Registry

Canonical attribution ledger per [AGENTS.md §2](../AGENTS.md). Every external researcher, paper, hardware specification, and rejected citation is tracked here explicitly.

---

## 1. Tracked Independent Researchers

| Researcher / Handle | Source / Links | Core Contribution | Used / Adapted in `wedderburn-gemm` | Dropped / Not Used | Tracked In |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`@ElliotHaisee`** | X: `https://x.com/ElliotHaisee/status/2137148907125637362` (Dec 27, 2026) & `status/2137939750917157133` (Dec 29, 2026) | Demonstrated zero-dependency C++20 compiler factoring $\mathbb{C}$, $\mathbb{H}$, $\mathbb{R}[D_4]$, $\mathrm{Cl}(3,0)$, $\mathrm{Cl}(3,1)$, and $\mathbb{O}$ into verified FP64, NEON, and Apple Metal GEMMs with automatic backward passes, 1-dispatch tile fusion, and `MPS` comparisons | **`[PROVEN]`** (`Exp 003`, `Exp 012`) Clean-room reproduction & extension of target algebra catalog, `10k` random products + unaligned `103×19×99` + roofline `%ALU/%BW` methodology, 1-dispatch `0 B`-scratch tile fusion, and 30-epoch `Cl(3,1)` training benchmark | Zero external code imported (100% clean-room implementation from first-principles algebra) | [elliothaisee-x-notes.md](./notes/elliothaisee-x-notes.md) |
| **`@cirnosad`** (`Korobochka` / `evaccorp`) | `evaccorp/MarsMV4`; X: `https://x.com/cirnosad` | Abstract-algebraic design philosophy for compact cache-resident spinor/Clifford AI architectures (`CirnoMars` upstream lineage) and `MITNC-1.0` license lineage | Downstream architectural motivation for quaternion/Clifford projections & `C4-POLAR` in `CirnoMars` (`Exp 020+`) | Zero upstream `MarsMV4` or `SpinorFlow` code copied into `wedderburn-gemm` | Companion repo `CirnoMars` |

---

## 2. Verified Mathematical & Hardware Literature

| Author(s) & Paper / Specification | Venue / ID | Role in `wedderburn-gemm` | Epistemic Status |
| :--- | :--- | :--- | :---: |
| **Takanori Maehara & Kazuo Murota** — *A numerical algorithm for block-diagonal decomposition of matrix $*$-algebras with general irreducible components* (2010) & *Algorithm for Error-Controlled Simultaneous Block-Diagonalization of Matrices* (2011) | *Jpn. J. Ind. Appl. Math.* 27(2):263–293; *SIAM J. Matrix Anal. Appl.* 32(2):605–620 | **Primary Stage 1 Foundation:** Compile-time FP64 orthogonal Wedderburn–Artin splitting ($Q \in O(d)$, $\kappa_2 = 1$) for all real matrix $*$-algebras ($\mathbb{C}$, $\mathbb{H}$, $\mathbb{R}[G]$, nondegenerate $\mathrm{Cl}(p,q)$, including $\mathrm{Cl}(3,1) \cong M_4(\mathbb{R})$) | **`[PROVEN]`** (`Exp 001`–`012`) |
| **Kazuo Murota, Yoshihiro Kanno, Masakazu Kojima & Sadayoshi Kojima** — *A numerical algorithm for block-diagonal decomposition of matrix $*$-algebras with application to semidefinite programming* (2010) | *Jpn. J. Ind. Appl. Math.* 27(1):125–160 | Theoretical foundation for numerical commutant-based $*$-algebra decomposition | **`[PROVEN]`** (`Exp 001`) |
| **Murray R. Bremner** — *How to compute the Wedderburn decomposition of a finite-dimensional associative algebra* (2011) | `arXiv:1008.2006` (`math.RA`) | **Primary Stage 1B Foundation (Adapted):** Dickson–Cartan trace-form kernel $\mathrm{Rad}(\mathcal{A}) = \ker(G)$, adapted to orthogonal Jacobi splitting + polar-orthogonalized skew-dual generator ($J, \tau \in O(s)$) for Dual, $\mathbb{D}\mathbb{H}$, 2D/3D PGA $\mathrm{Cl}(3,0,1)$ | **`[PROVEN]`** (`Exp 006`, `Exp 008`) |
| **Field G. Van Zee & Tyler M. Smith** (2017) & **Field G. Van Zee** (2019) — *Implementing High-Performance Complex Matrix Multiplication via the 3m and 4m Methods* / *1M Method* | *ACM TOMS* 44(1) / BLIS | **Primary Stage 2 Foundation:** Packing $\mathbb{C}$ (and analogously $\mathbb{H}$, `Spinor` `3M`) into real GEMM micro-kernels (`simdgroup_matrix`, Metal 4, NEON, CUDA WMMA) | **`[PROVEN]`** (`Exp 002`, `Exp 011`) |
| **Nicholas J. Higham** — *Stability of a Method for Multiplying Complex Matrices with Three Real Matrix Multiplications* (1992) | *SIAM J. Matrix Anal. Appl.* 13(3) | **Precision-Gating Policy:** Rounding-error & dynamic-range skew bounds governing `STABLE` (`4M`/`16M`) vs. `MIN_MUL` (`3M`/`8M`) | **`[PROVEN]`** (`Exp 001`, `Exp 007`, `Exp 011`) |
| **Thomas D. Howell & Jean-Claude Lafon** (1975) & **Hans F. de Groote** (1975) — *Complexity of Quaternion Multiplication* | *Inf. Process. Lett.* | Exact non-commutative bilinear rank $R(\mathbb{H}) = 8$ (`Hyb8M`) and foundation for our Stage 1C Octonion rank `R(O) = 32/64` (`4 × 8M`) | **`[PROVEN]`** (`Exp 001`, `Exp 007`, `Exp 012`) |
| **Peter Bürgisser, Michael Clausen & M. Amin Shokrollahi** — *Algebraic Complexity Theory* (1997, Ch. 14) | Springer | **Primary Stage 3 Foundation:** Bilinear tensor rank & cyclic-transpose duality for automatic exact backward passes (`bwd_dA`, `bwd_dB`) from $(U, V, W)$ | **`[PROVEN]`** (`Exp 001`–`012`) |
| **Noah Amsel, David Persson, Christopher Musco & Robert M. Gower** — *The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm* (2025/2026) | `arXiv:2505.16932` (ICLR 2026) | **Phase 8 `C4-POLAR` Foundation (Adapted):** Optimal minimax polynomial triples $(a_t, b_t, c_t)$ fused in-register with upper-triangle Hermitian `HERK`/`HERSQ` on Metal 4 & CUDA/WMMA | **`[PROVEN]`** (`Exp 013`) |
| **Turbo-Muon AOL Preconditioning** (2025) | `arXiv:2512.04632` | **Phase 8 Preconditioner (Adapted via `CirnoMars Exp 046`):** Exact quaternion/complex Gershgorin row scaling `AOL_QuatH` / `AOL_C` (`||X_1||_2 ≤ 1/1.01`, exact $\mathbb{H}/\mathbb{C}$-equivariance) enabling `T=4` tail-aligned `Polar Express` | **`[PROVEN]`** (`Exp 013`) |
| **Tim Dettmers, Artidoro Pagnoni, Ari Holtzman & Luke Zettlemoyer** — *QLoRA: Efficient Finetuning of Quantized LLMs* (2023) | `arXiv:2305.14314` (NeurIPS 2023) | **Phase 9 `NF4_G32` Codebook (Adapted):** Public 16-level NormalFloat4 codebook (`g=32`, `0.5625 B/w`) adapted to split-half nibble packing for zero-`vzip` ARM64 NEON `vqtbl1q_s8` + `SDOT` and Metal 4 in-register tile unpack | **`[PROVEN]`** (`Exp 014`) |
| **Stuart P. Lloyd** (1982) & **Joel Max** (1960) — Optimal Scalar Quantization of $\mathcal{N}(0,1)$ | *IEEE Trans. Inf. Theory* | **Phase 9 `NF3_G16_U8` Codebook (Adapted):** Symmetric 8-level Lloyd–Max optimal Gaussian codebook (`g=16`, 48-bit LSB bitstream + FP16 macro + `u8` sub-scales = `0.4375 B/w`) with pure branchless NEON 48-bit unpack | **`[PROVEN]`** (`Exp 014`) |
| **NVIDIA PTX ISA 8.7+ (`sm_120a` Blackwell)** — `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` | Public NVIDIA PTX ISA Spec | **Phase 9 `NVFP4_G16` Primitive:** `E2M1` + `UE4M3` (`g=16`, `9 B/16` weights) guarded `#if __CUDA_ARCH__ >= 1200` PTX with bit-exact portable C++ fallback (`0` silent no-ops) | **`[PROVEN]`** (Mock) / **`[HYPOTHESIS]`** (`B200`) (`Exp 014`) |
| **Elaye Karstadt & Oded Schwartz** — *Matrix Multiplication, a Little Faster* (2017/2020) | *SPAA* 2017 / *JACM* 2020 | Optional future Stage-3 pass for very large FP32/FP64 $M_2(\cdot)$ blocks (explicitly skipped on FP16 tensor cores) | `[SPECULATIVE]` |

---

## 3. Audited & Rejected References (`[QUARANTINED]` — Logged to Prevent Re-Checking)

| Citation | Verified Actual Paper | Reason Rejected |
| :--- | :--- | :--- |
| `arXiv:1909.10616` | H. Zhang et al., *Compiler-Level Matrix Multiplication Optimization for Deep Learning* (2019) | Apache TVM RL/greedy schedule auto-tuner (`G-BFS` / `N-A2C`) for ordinary real GEMM; zero algebraic factorization, zero Wedderburn–Artin, zero adjoints, Python/TVM-dependent. |
| `arXiv:math/0701664` | A. Akhmedov & B. D. Park, *Exotic Smooth Structures on Small 4-Manifolds* (*Invent. Math.*, 2008) | Pure 4-manifold geometric topology (`math.GT`); completely unrelated to associative algebras or GEMM compilation. |
