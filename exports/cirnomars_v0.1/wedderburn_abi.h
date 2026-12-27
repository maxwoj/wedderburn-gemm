#pragma once
// ============================================================================
// wedderburn-gemm — Generated Shared C++20 / MSL ABI (AUTO-GENERATED)
// Contract Version: v0.1 (CirnoMars <-> wedderburn-gemm)
// Memory Layout (C3): Component-Major SoA Planes [n][R * C]
//   offset(c, i, j) = c * (R * C) + i * C + j
// ============================================================================

#define WB_CONTRACT_VERSION "v0.1"

// Dispatch tile geometry constants (64x64 saturates Apple M5 Pro Metal 4 at 29.5+ TFLOP/s!)
#define WB_M4_BM 64
#define WB_M4_BN 64
#define WB_SG_BM 32
#define WB_SG_BN 32

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
struct WbGemmParams {
  uint32_t M;      // rows of A and C (in algebra elements)
  uint32_t N;      // cols of B and C (in algebra elements)
  uint32_t K;      // cols of A / rows of B (in algebra elements)
  float    alpha;  // scale factor (typically 1.0f)
  float    beta;   // 0.0f = overwrite C, 1.0f = accumulate into C
};
#else
#include <cstdint>
struct WbGemmParams {
  uint32_t M;      // rows of A and C (in algebra elements)
  uint32_t N;      // cols of B and C (in algebra elements)
  uint32_t K;      // cols of A / rows of B (in algebra elements)
  float    alpha;  // scale factor (typically 1.0f)
  float    beta;   // 0.0f = overwrite C, 1.0f = accumulate into C
};

// Helper: grid sizes for Metal dispatch
//   - m4_fp16 / fp32 (STABLE, grid.z = d):  grid = (ceil(N/64), ceil(M/64), d), tg = (128, 1, 1)
//   - wb_batch_gemm (MIN_MUL, grid.z = R):  grid = (ceil(N/64), ceil(M/64), R), tg = (128, 1, 1)
//   - sg_fp16 (Metal 3, grid.z = d):        grid = (ceil(N/32), ceil(M/32), d), tg = (128, 1, 1)
inline uint32_t wb_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }
#endif
