#pragma once
// ============================================================================
// wedderburn-gemm — Generated Shared C++20 / MSL ABI (AUTO-GENERATED)
// Contract Version: v0.8 (v0.7 + Native Hermitian HERK/HERSQ + Fused AOL_QuatH/AOL_C + Fused In-Register Polar Express)
// Memory Layout (C3): Component-Major SoA Planes [n][R * C]
// ============================================================================

#define WB_CONTRACT_VERSION "v0.8"
#define WB_M4_BM 64
#define WB_M4_BN 64
#define WB_M4_FUSED_BM 32
#define WB_M4_FUSED_BN 64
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

// Phase 8 (v0.8): Parameterized Polar Express / HERK / AOL ABI
struct WbPolarStepParams {
  uint32_t M;      // output rows (G for HERK/HERSQ/polar_b; Ka for polar_x)
  uint32_t N;      // output cols (G for HERK/HERSQ/polar_b; Na for polar_x)
  uint32_t K;      // reduction dim (Na for wide HERK, Ka for tall HERK; G for HERSQ/polar_b/polar_x)
  uint32_t tall;   // 0 = wide (Ka <= Na, A=X*X*, Xn=aX+BX); 1 = tall (Ka > Na, A=X^*X, Xn=aX+XB)
  float    a_t;    // linear coeff a_t
  float    b_t;    // quadratic coeff b_t
  float    c_t;    // quartic coeff c_t
  float    safety; // AOL safety divisor (default 1.01f) or init safety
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
struct WbSpinorDesc {
  bool      supported;       // true for simple M_n(D) algebras (e.g. Cl(3,0) ~= M_2(C) on C^2!)
  WbDivType div_type;        // division algebra D in {R, C, H}
  uint32_t  mat_n;           // n (e.g. 2 for M_2(C))
  uint32_t  spinor_real_dim; // n * delta (e.g. 4 for C^2 Pauli / S^3 spinor!)
  float     phi_scale;       // alpha_lambda (e.g. sqrt(2) for Cl(3,0))
  float     polar_fnorm_mul; // sqrt(delta) * alpha_lambda (e.g. 2.0f for Cl(3,0) on C^2!)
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
  WbSpinorDesc spinor;
};

static constexpr uint32_t WB_NUM_ALGEBRAS = 5U;
static constexpr WbAlgDesc WB_ALGEBRAS[5] = {
  {"c", "C", "C", 2U, 4U, 3U, true, 1U, {{WbDivType::C, 1U, 0U, 1U}}, {false, WbDivType::R, 1U, 0U, 1.0f, 1.0f}},
  {"h", "H", "H", 4U, 16U, 8U, true, 1U, {{WbDivType::H, 1U, 0U, 1U}}, {false, WbDivType::R, 1U, 0U, 1.0f, 1.0f}},
  {"cl30", "Cl(3,0)", "M_2(C)", 8U, 32U, 24U, false, 1U, {{WbDivType::C, 2U, 0U, 1U}}, {true, WbDivType::C, 2U, 4U, 1.41421356f, 2.0f}},
  {"d4", "R[D4]", "R + R + R + R + M_2(R)", 8U, 12U, 12U, false, 2U, {{WbDivType::R, 1U, 0U, 4U}, {WbDivType::R, 2U, 4U, 1U}}, {false, WbDivType::R, 1U, 0U, 1.0f, 1.0f}},
  {"cl31", "Cl(3,1)", "M_4(R)", 16U, 64U, 64U, false, 1U, {{WbDivType::R, 4U, 0U, 1U}}, {true, WbDivType::R, 4U, 4U, 2.0f, 2.0f}},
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
// Minimal left spinor-module dispatch (e.g. Cl(3,0) ~= M_2(C) acting on C^2 spinors!)
inline WbDispatchSpec wb_dispatch_spinor_m4(const WbAlgDesc& alg, uint32_t M, uint32_t N_s) {
  return wb_dispatch_m4(M, N_s * alg.spinor.mat_n, uint32_t(alg.spinor.div_type));
}
inline WbDispatchSpec wb_dispatch_spinor_dW_m4(const WbAlgDesc& alg, uint32_t K_s, uint32_t N_s) {
  return wb_dispatch_m4(K_s * alg.spinor.mat_n, N_s * alg.spinor.mat_n, uint32_t(alg.spinor.div_type));
}
// v0.5 Fused MIN_MUL (Howell-Lafon 8M / Gauss 3M) dispatch helpers
inline WbDispatchSpec wb_dispatch_minmul_fused_m4(uint32_t M, uint32_t N) {
  return {{wb_ceil_div(N, WB_M4_FUSED_BN), wb_ceil_div(M, WB_M4_FUSED_BM), 1U}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_minmul_batch_m4(const WbAlgDesc& alg, uint32_t M, uint32_t N) {
  return wb_dispatch_m4(M, N, alg.minmul_rank);
}

// Phase 8 (v0.8): Polar Express (arXiv:2505.16932) & Jordan Coefficient Helper + Dispatch Grids
struct WbPolarTriple {
  double a, b, c;
};

// polar_mode: 0 = Jordan fixed (3.4445, -4.7750, 2.0315); 1 = Polar Express (l=1e-3, tail-aligned for T<5)
inline WbPolarTriple wb_get_polar_triple(int polar_mode, int it, int total_iters, bool apply_safety = true) {
  static constexpr WbPolarTriple kJordan = {3.4445, -4.7750, 2.0315};
  static constexpr WbPolarTriple kPE[7] = {
      {8.28721201814563,   -23.595886519098837, 17.300387312530933},
      {4.107059111542203,   -2.9478499167379106, 0.5448431082926601},
      {3.9486908534822946,  -2.908902115962949,  0.5518191394370137},
      {3.3184196573706015,  -2.488488024314874,  0.51004894012372},
      {2.300652019954817,   -1.6689039845747493, 0.4188073119525673},
      {1.891301407787398,   -1.2679958271945868, 0.37680408948524835},
      {1.875,               -1.25,               0.375},
  };
  if (polar_mode <= 0) return kJordan;
  const int start = (total_iters < 5) ? (5 - total_iters) : 0;
  int idx = start + it;
  if (idx < 0) idx = 0;
  if (idx > 6) idx = 6;
  WbPolarTriple t = kPE[idx];
  if (apply_safety && it < total_iters - 1) {
    constexpr double s1 = 1.01;
    constexpr double s3 = s1 * s1 * s1;
    constexpr double s5 = s3 * s1 * s1;
    t.a /= s1;
    t.b /= s3;
    t.c /= s5;
  }
  return t;
}

// 1D upper-triangle tile count for G x G Hermitian kernels (tile_x >= tile_y)
inline uint32_t wb_herk_tri_tiles(uint32_t G, uint32_t tile = WB_M4_BM) {
  const uint32_t nt = wb_ceil_div(G, tile);
  return (nt * (nt + 1U)) / 2U;
}
inline WbDispatchSpec wb_dispatch_herk_m4(uint32_t G, uint32_t planes) {
  return {{wb_herk_tri_tiles(G, WB_M4_BM), 1U, planes}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_b_m4(uint32_t G, uint32_t planes) {
  return {{wb_herk_tri_tiles(G, WB_M4_BM), 1U, planes}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_x_m4(uint32_t M, uint32_t N, uint32_t planes) {
  return {{wb_ceil_div(N, WB_M4_BN), wb_ceil_div(M, WB_M4_BM), planes}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_aol_scales(uint32_t G) {
  return {{G, 1U, 1U}, {256U, 1U, 1U}, false};
}

inline WbDispatchSpec wb_dispatch_rm_minmul(uint32_t cols_a, uint32_t rows) {
  return wb_dispatch_2d(wb_ceil_div(cols_a, 4U), rows);
}
// v0.6 Gauss 3M Spinor (Cl(3,0) -> C^2) dispatch helpers
inline WbDispatchSpec wb_dispatch_spinor_3m_fused_m4(uint32_t M, uint32_t N_s) {
  return wb_dispatch_minmul_fused_m4(M, N_s * 2U);
}
inline WbDispatchSpec wb_dispatch_spinor_3m_batch_m4(uint32_t M, uint32_t N_s) {
  return wb_dispatch_m4(M, N_s * 2U, 3U);
}
inline WbDispatchSpec wb_dispatch_spinor_3m_dW_m4(uint32_t K_s, uint32_t N_s) {
  return wb_dispatch_m4(K_s * 2U, N_s * 2U, 3U);
}
#endif

#if !defined(__METAL_VERSION__)
// ============================================================================
// Stage 1B Non-Semisimple Radical Algebra Descriptors (Bremner Quotient)
// ============================================================================
struct WbRadicalAlgDesc {
  const char* slug;
  const char* name;
  const char* signature;
  uint32_t    dim;
  uint32_t    s_dim;
  uint32_t    rad_dim;
  bool        tau_is_identity;
  uint32_t    stable_rank;
  uint32_t    minmul_rank;
  uint32_t    num_groups;
  WbBlockGroupDesc groups[8];
};

static constexpr uint32_t WB_NUM_RADICAL_ALGEBRAS = 3U;
static constexpr WbRadicalAlgDesc WB_RADICAL_ALGEBRAS[3] = {
  {"dual", "Dual(eps^2=0)", "R (+) eps*R", 2U, 1U, 1U, true, 3U, 3U, 1U, {{WbDivType::R, 1U, 0U, 1U}}},
  {"dh", "DH(SE3)", "H (+) eps*H", 8U, 4U, 4U, true, 48U, 24U, 1U, {{WbDivType::H, 1U, 0U, 1U}}},
  {"pga3d", "Cl(3,0,1)", "M_2(C) (+) e0_skew*M_2(C)", 16U, 8U, 8U, false, 96U, 72U, 1U, {{WbDivType::C, 2U, 0U, 1U}}},
};
#endif
