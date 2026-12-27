# wedderburn-gemm — Repository Organization

> **Rule:** Keep compiler source, generated kernels, tests, benchmarks, and research logs cleanly separated. Never commit compiled binaries or raw benchmark logs.

```text
wedderburn-gemm/
├── AGENTS.md                        # Epistemic discipline, provenance, verification gates & Hostile Review
├── OVERVIEW.md                      # Compiler pipeline architecture & CirnoMars integration contract
├── ROADMAP.md                       # Falsifiable phased roadmap (Phases 0–4)
├── ORGANIZATION.md                  # This file
├── README.md                        # Entry point & quick build/verify commands
├── Makefile                         # Zero-dependency C++20 / ObjC++ Metal build & test targets
├── .gitignore                       # Ignores build intermediates, binaries, .metallib, logs
├── src/                             # Zero-dependency C++20 algebraic IR, Maehara-Murota pass & codegen
├── generated/                       # Emitted standalone C++20/NEON/Metal headers & shaders (exported to CirnoMars)
├── tests/                           # Mandatory FP64 oracle, 10k-product, unaligned GEMM & FD backward verifiers
├── benchmarks/                      # Empirical roofline & fused algebraic GEMM benchmarks (Metal / NEON)
└── research/
    ├── README.md                    # Research archive index
    ├── CREDITS.md                   # Canonical provenance & literature ledger
    ├── notes/
    │   └── elliothaisee-x-notes.md  # Tracking log for @ElliotHaisee's X posts & benchmarks
    └── experiments/
        └── 000-template.md          # Standard falsifiable experiment log template
```
