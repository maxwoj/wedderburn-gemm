# wedderburn-gemm — Repository Organization

> **Rule:** Keep compiler source, locked export bundles, tests, benchmarks, tools, and research logs cleanly separated. Never commit compiled binaries, `.metallib`, or raw benchmark logs. Every public release must pass `./tools/check_clean_release.sh`.

```text
wedderburn-gemm/
├── LICENSE                          # MIT + NO CLAUDE License (MITNC-1.0)
├── README.md                        # Public overview, 9-algebra catalog & quickstart
├── STATUS.md                        # Producer dashboard, contract checklist & export SHA-256s
├── OVERVIEW.md                      # Five-stage compiler architecture & integration contract
├── ROADMAP.md                       # Falsifiable phased roadmap (Phases 0–12)
├── ORGANIZATION.md                  # This file
├── AGENTS.md                        # Epistemic discipline, provenance, verification & Hostile Review
├── Makefile                         # Zero-dependency C++20 / C11 / ObjC++ Metal build, test & sanitizer targets
├── .gitignore                       # Ignores build/, binaries, .metallib, temporary artifacts
├── src/                             # Zero-dependency C++20 compiler core:
│   ├── linalg_fp64.hpp              #   Exact compile-time FP64 linear algebra (Jacobi, SVD, QR)
│   ├── algebra_spec.hpp             #   Structure-constant specs (C, H, Cl(3,0), R[D4], Cl(3,1), radicals, O)
│   ├── maehara_murota.hpp           #   Stage 1 orthogonal Wedderburn-Artin decomposer (kappa_2 = 1)
│   ├── radical_decomp.hpp           #   Stage 1B Bremner trace-form radical & polar skew-dual pass
│   ├── octonion_plan.hpp            #   Stage 1C Cayley-Dickson non-associative Octonions (R = 32/64)
│   ├── bilinear_plan.hpp            #   Stage 2/3 bilinear (U,V,W) lowering & cyclic-transpose adjoints
│   ├── polar_ns5.hpp                #   FP64 C4-POLAR orthogonal block-diagonalization verifier
│   ├── abelian_butterfly.hpp        #   Phase 10 bounded-coeff O(d log d) FWHT/Radix-2/Good-Thomas CRT pass
│   ├── polar_v08_codegen.hpp        #   Phase 8 Hermitian HERK/HERSQ, AOL, & fused Polar Express emitter
│   ├── subbyte_v09_codegen.hpp      #   Phase 9 NF4_G32, NF3_G16_U8, NVFP4_G16, C11 ABI & diagnostics
│   ├── v011_ext_codegen.hpp         #   Phase 11 In-Pack NF4/NF3 QAT, Zero-Alloc NEON Merge & Soft Musec FP64
│   ├── gram_ns_v012_codegen.hpp     #   Phase 12 Gram Newton-Schulz (d=1,2,4), Real SYRK & NH12 Stability Helpers
│   ├── fused1d_codegen.hpp          #   Phase 7 1-dispatch tile-fused (0 B scratch) Metal emitter
│   ├── codegen.hpp                  #   Stage 4 multi-backend ABI/CPU/NEON/Metal 3 & 4 codegen
│   ├── cuda_codegen.hpp             #   Stage 4B zero-dependency CUDA/WMMA + cuBLAS plug-in emitter
│   ├── wedderburn_mps.h             #   Optional standalone Apple MPS-Factored plug-in
│   ├── spec_parser.hpp              #   Zero-dependency .wb custom algebra spec parser
│   ├── wb_autotune.hpp              #   Pure-C++20 -fno-exceptions -fno-rtti zero-spill 3D Pareto autotuner
│   ├── wb_autotune_cli.cpp          #   Standalone `wb_autotune` CLI driver
│   └── wb_compile.cpp               #   Standalone `wb_compile` CLI driver
├── examples/                        # Custom .wb specs (cl20, cl31, pga2d, boolean32, cyclic32, split_complex, cyclic_c3, bad_rx3)
├── formal/lean4/                    # Zero-Mathlib Lean v4.34.1 constructive bilinear certificates (WedderburnSpec/Certs/AxiomAudit)
├── exports/                         # Immutable, SHA-256-verified drop-in release bundles:
│   ├── cirnomars_v0.1/ .. v0.11/    #   Historical locked bundles (untouched)
│   └── cirnomars_v0.12/             #   Latest v0.12 superset bundle + MANIFEST.md + wb_schedule_lock.json
├── tests/                           # Requirement-traced FP64, NEON, Metal 4, CUDA mock, C11 & torture suites
├── benchmarks/                      # Empirical Apple Silicon roofline & all-algebra GEMM benchmarks
├── tools/                           # Automation scripts:
│   ├── check_clean_release.sh       #   Zero-PII / zero-path-leak / SHA-256 manifest hygiene gate
│   ├── verify_lean_certs.sh         #   3-layer Lean v4.34.1 kernel & constructive axiom audit gate
│   └── run_cuda_bench.sh            #   One-command NVIDIA GPU sm_XX build & cuBLAS parity/roofline runner
├── docs/                            # Operational guides (CLOUD_NVIDIA_GOOGLE_GUIDE.md)
└── research/
    ├── README.md                    # Research archive, specs & experiment index
    ├── CREDITS.md                   # Canonical provenance & mathematical literature ledger
    ├── specs/                       # Versioned requirement-traced subsystem specifications (Phases 7–12)
    ├── notes/                       # External researcher benchmark tracking notes
    └── experiments/                 # Numbered experiment logs (000-template .. 017-phase12-v012)
```
