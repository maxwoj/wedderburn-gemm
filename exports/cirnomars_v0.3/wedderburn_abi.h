#pragma once
// ============================================================================
// wedderburn-gemm — Generated Shared C++20 / MSL ABI (AUTO-GENERATED)
// Contract Version: v0.3 (All 4 Algebras + Fused RM Bridges + GPU C4-POLAR)
// Memory Layout (C3): Component-Major SoA Planes [n][R * C]
// ============================================================================

#define WB_CONTRACT_VERSION "v0.3"
#define WB_M4_BM 64
#define WB_M4_BN 64
#define WB_SG_BM 32
#define WB_SG_BN 32

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#else
#include <cstdint>
#endif

struct WbGemmParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  float    alpha;
  float    beta;
};

struct WbBridgeParams {
  uint32_t M;      // rows (e.g. BT)
  uint32_t K_a;    // cols in algebra elements (D / d)
  uint32_t n;      // algebra dimension d (2, 4, 8, ...)
  float    alpha;
  float    beta;
};

struct WbAxpbyParams {
  uint32_t count;
  float    a;
  float    b;
};

struct WbPolarPackParams {
  uint32_t R;
  uint32_t C;
  float    eps_ns;
};

#if !defined(__METAL_VERSION__)
inline uint32_t wb_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

// Compiler-generated Wedderburn block-schedule descriptors for generic host dispatch
enum class WbDivType : uint8_t { R = 1, C = 2, H = 4 };
struct WbBlockGroupDesc {
  WbDivType div_type;
  uint32_t  mat_n;
  uint32_t  f_offset;
  uint32_t  batch_count;
};
struct WbAlgDesc {
  const char* slug;
  const char* name;
  const char* signature;
  uint32_t    dim;
  uint32_t    stable_rank;
  uint32_t    minmul_rank;
  bool        direct_leaf;
  uint32_t    num_groups;
  WbBlockGroupDesc groups[8];
};

static constexpr uint32_t WB_NUM_ALGEBRAS = 4U;
static constexpr WbAlgDesc WB_ALGEBRAS[4] = {
  {"c", "C", "C", 2U, 4U, 3U, true, 1U, {{WbDivType::C, 1U, 0U, 1U}}},
  {"h", "H", "H", 4U, 16U, 8U, true, 1U, {{WbDivType::H, 1U, 0U, 1U}}},
  {"cl30", "Cl(3,0)", "M_2(C)", 8U, 32U, 24U, false, 1U, {{WbDivType::C, 2U, 0U, 1U}}},
  {"d4", "R[D4]", "R + R + R + R + M_2(R)", 8U, 12U, 12U, false, 2U, {{WbDivType::R, 1U, 0U, 4U}, {WbDivType::R, 2U, 4U, 1U}}},
};

// ============================================================================
// Inline Dispatch-Grid & Threadgroup Helpers (Prevents tile/simdgroup bugs!)
// Contract v0.3 Wishlist #2: ALL wb_gemm_*_fp32, wb_gemm_*_m4_fp16, and
// wb_batch_gemm_* kernels use Metal 4 matmul2d<execution_simdgroups<4>>
// (64x64 tile, STRICTLY 128x1x1 threads = 4 simdgroups)!
// ============================================================================
struct WbDim3 { uint32_t x, y, z; };
struct WbDispatchSpec {
  WbDim3 grid;           // threadgroupsPerGrid (false) OR threadsPerGrid (true)
  WbDim3 tg;             // threadsPerThreadgroup
  bool   is_thread_grid; // false => dispatchThreadgroups, true => dispatchThreads
};

inline WbDispatchSpec wb_dispatch_m4(uint32_t M, uint32_t N, uint32_t z_slices) {
  return {{wb_ceil_div(N, WB_M4_BN), wb_ceil_div(M, WB_M4_BM), z_slices}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_sg(uint32_t M, uint32_t N, uint32_t z_slices) {
  return {{wb_ceil_div(N, WB_SG_BN), wb_ceil_div(M, WB_SG_BM), z_slices}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_group_m4(const WbAlgDesc& alg, uint32_t g, uint32_t M_a, uint32_t N_a) {
  const auto& grp = alg.groups[g];
  const uint32_t z = (grp.div_type == WbDivType::R) ? grp.batch_count : uint32_t(grp.div_type);
  return wb_dispatch_m4(M_a * grp.mat_n, N_a * grp.mat_n, z);
}
inline WbDispatchSpec wb_dispatch_group_sg(const WbAlgDesc& alg, uint32_t g, uint32_t M_a, uint32_t N_a) {
  const auto& grp = alg.groups[g];
  const uint32_t z = (grp.div_type == WbDivType::R) ? grp.batch_count : uint32_t(grp.div_type);
  return wb_dispatch_sg(M_a * grp.mat_n, N_a * grp.mat_n, z);
}
inline WbDispatchSpec wb_dispatch_2d(uint32_t cols, uint32_t rows) {
  return {{cols, rows, 1U}, {32U, 8U, 1U}, true};
}
inline WbDispatchSpec wb_dispatch_1d(uint32_t count) {
  return {{count, 1U, 1U}, {256U, 1U, 1U}, true};
}
inline WbDispatchSpec wb_dispatch_sum_sq_part(uint32_t count) {
  uint32_t n_part = wb_ceil_div(count, 256U);
  if (n_part > 256U) n_part = 256U;
  if (n_part == 0U) n_part = 1U;
  return {{n_part, 1U, 1U}, {256U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_sum_sq_final() {
  return {{1U, 1U, 1U}, {256U, 1U, 1U}, false};
}
#endif
