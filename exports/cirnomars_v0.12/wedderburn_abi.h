#pragma once
// ============================================================================
// wedderburn-gemm — Generated Shared C++20 / MSL ABI (AUTO-GENERATED)
// Contract Version: v0.11 (v0.9/v0.10 + In-Pack QAT + NEON NF4 Merge + Soft Musec HERK + CUDA BF16)
// Memory Layout (C3): Component-Major SoA Planes [n][R * C]
// ============================================================================

#define WB_CONTRACT_VERSION "v0.12"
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

// Phase 8 (v0.8) + Phase 11 (v0.11): Parameterized Polar Express / HERK / AOL / Soft Musec ABI
struct WbPolarStepParams {
  uint32_t M;      // output rows (G for HERK/HERSQ/polar_b; Ka for polar_x)
  uint32_t N;      // output cols (G for HERK/HERSQ/polar_b; Na for polar_x)
  uint32_t K;      // reduction dim (Na for wide HERK, Ka for tall HERK; G for HERSQ/polar_b/polar_x)
  uint32_t tall;   // 0 = wide (Ka <= Na, A=X*X*, Xn=aX+BX); 1 = tall (Ka > Na, A=X^*X, Xn=aX+XB)
  float    a_t;    // linear coeff a_t
  float    b_t;    // quadratic coeff b_t
  float    c_t;    // quartic coeff c_t
  float    safety; // AOL safety divisor (default 1.01f) or init safety
#if defined(__METAL_VERSION__)
  float    diag_shift;        // Phase 11 (v0.11): Soft Musec diagonal shift (+d^2 I) in HERK
#else
  float    diag_shift = 0.0f; // Phase 11 (v0.11): Soft Musec diagonal shift (+d^2 I) in HERK (0 = v0.10 bit-exact)
#endif
};


// Phase 9 (v0.9): Sub-Byte GEMM Params (Shared C++20 / MSL / CUDA)
struct WbSubbyteGemmParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t K_pad;       // padded K (multiple of 32 for NF4_G32, 16 for NF3_G16 / NVFP4_G16)
  float    alpha;
  float    beta;
  float    tensor_scale;// macro scale for NVFP4_G16 (1.0f for NF4_G32)
  uint32_t flags;       // reserved (0)
};


// Phase 11 (v0.11): In-Pack NF4_G32 / NF3_G16 STE QAT Weight-Pack ABI (C++20 / MSL / CUDA)
enum WbQatMode : uint32_t {
  WB_QAT_OFF     = 0U, // bit-identical to v0.10 FP32->FP16/BF16 8M pack
  WB_QAT_NF4_G32 = 1U, // exact v0.9 NF4_G32 in-pack STE fake-quant
  WB_QAT_NF3_G16 = 2U  // exact v0.9 NF3_G16_U8 in-pack STE fake-quant
};

struct WbQatPackParams {
  uint32_t Ka;       // algebra input rows (group axis K)
  uint32_t Na;       // algebra output cols (N)
  uint32_t qat_mode; // 0 = off, 1 = NF4_G32 STE, 2 = NF3_G16 STE
  uint32_t flags;    // reserved (0)
};

#if !defined(__METAL_VERSION__)

// Phase 9 (v0.9): Structured Support Diagnostic ABI (Host C++20 / CUDA, -fno-exceptions -fno-rtti safe!)
enum WbSupportCode {
  WB_SUPPORT_OK = 0,
  WB_SUPPORT_ERR_UNKNOWN_ALGEBRA = 1,
  WB_SUPPORT_ERR_ZERO_DIM = 2,
  WB_SUPPORT_ERR_NON_ASSOCIATIVE_POLAR = 3,
  WB_SUPPORT_ERR_UNSUPPORTED_PRECISION = 4,
  WB_SUPPORT_ERR_SMEM_EXCEEDED = 5,
  WB_SUPPORT_ERR_REG_SPILL_RISK = 6
};

enum WbRegimeKind {
  WB_REGIME_FUSED_1D = 0,
  WB_REGIME_PACKED_M4_WMMA = 1,
  WB_REGIME_MINMUL_FUSED = 2,
  WB_REGIME_NEON_SDOT = 3,
  WB_REGIME_SUBBYTE_DECODE = 4,
  WB_REGIME_HERK_POLAR = 5
};

struct WbSupportDiagnostic {
  uint32_t    supported;          // 1 = supported, 0 = rejected
  uint32_t    code;               // WbSupportCode
  uint32_t    recommended_regime; // WbRegimeKind
  uint32_t    tile_m;
  uint32_t    tile_n;
  uint32_t    tile_k;
  uint32_t    smem_bytes;
  uint32_t    est_regs;
  const char* reason;             // static string literal, zero heap alloc
};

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

// polar_mode:
//   0 = Jordan fixed (3.4445, -4.7750, 2.0315)
//   1 = Polar Express (v0.8..v0.11: l=1e-3, tail-aligned for T<5, s=1.01 on it < T-1)
//   2 = Polar Express FP16-safe (v0.12 Dao-AILab MIT: s=1.05 on ALL iters -> (a/s, b/s^3, c/s^5))
//   3 = YouJiacheng 5-step Muon coefficients
inline WbPolarTriple wb_get_polar_triple(int polar_mode, int it, int total_iters, bool apply_safety = true) {
  static constexpr WbPolarTriple kJordan = {3.4445, -4.7750, 2.0315};
  static constexpr WbPolarTriple kYou[5] = {
      {4.0848, -6.8946, 2.9270},
      {3.9505, -6.3029, 2.6377},
      {3.7418, -5.5913, 2.3037},
      {2.8769, -3.1427, 1.2046},
      {2.8366, -3.0525, 1.2012},
  };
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
  if (polar_mode == 3) {
    const int idx = (it < 0) ? 0 : (it > 4 ? 4 : it);
    return kYou[idx];
  }
  const int start = (total_iters < 5) ? (5 - total_iters) : 0;
  int idx = start + it;
  if (idx < 0) idx = 0;
  if (idx > 6) idx = 6;
  WbPolarTriple t = kPE[idx];
  if (polar_mode == 2) {
    if (apply_safety) {
      constexpr double s1 = 1.05;
      constexpr double s3 = s1 * s1 * s1;
      constexpr double s5 = s3 * s1 * s1;
      t.a /= s1;
      t.b /= s3;
      t.c /= s5;
    }
    return t;
  }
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


// Phase 12 (v0.12): Gram Newton-Schulz, SYRK, & FP16 Safety (s = 1.05) Helpers
enum WbPolarMode : int {
  WB_POLAR_MODE_JORDAN       = 0,  // Legacy Jordan fixed (3.4445, -4.7750, 2.0315)
  WB_POLAR_MODE_PE           = 1,  // Polar Express (v0.8..v0.11 default: s = 1.01 on it < T-1)
  WB_POLAR_MODE_PE_FP16_SAFE = 2,  // Polar Express FP16-safe (Dao-AILab MIT: s = 1.05 on all iters)
  WB_POLAR_MODE_YOU          = 3   // YouJiacheng 5-step Muon polynomial
};

static constexpr double WB_POLAR_SAFETY_FP32 = 1.01;
static constexpr double WB_POLAR_SAFETY_FP16 = 1.05;
static constexpr float  WB_POLAR_EPS_DEFAULT = 1e-7f;

// Custom-safety coefficient lookup (scales (a/s, b/s^3, c/s^5) so FP16 sigma_max > 1 stays stable!)
inline WbPolarTriple wb_get_polar_triple_s(int polar_mode, int it, int total_iters,
                                           double safety_factor = WB_POLAR_SAFETY_FP16,
                                           bool apply_on_last = true) {
  static constexpr WbPolarTriple kJordan = {3.4445, -4.7750, 2.0315};
  static constexpr WbPolarTriple kYou[5] = {
      {4.0848, -6.8946, 2.9270},
      {3.9505, -6.3029, 2.6377},
      {3.7418, -5.5913, 2.3037},
      {2.8769, -3.1427, 1.2046},
      {2.8366, -3.0525, 1.2012},
  };
  static constexpr WbPolarTriple kPE[7] = {
      {8.28721201814563,   -23.595886519098837, 17.300387312530933},
      {4.107059111542203,   -2.9478499167379106, 0.5448431082926601},
      {3.9486908534822946,  -2.908902115962949,  0.5518191394370137},
      {3.3184196573706015,  -2.488488024314874,  0.51004894012372},
      {2.300652019954817,   -1.6689039845747493, 0.4188073119525673},
      {1.891301407787398,   -1.2679958271945868, 0.37680408948524835},
      {1.875,               -1.25,               0.375},
  };
  if (polar_mode <= WB_POLAR_MODE_JORDAN) return kJordan;
  if (polar_mode == WB_POLAR_MODE_YOU) {
    const int idx = (it < 0) ? 0 : (it > 4 ? 4 : it);
    return kYou[idx];
  }
  const int start = (total_iters < 5) ? (5 - total_iters) : 0;
  int idx = start + it;
  if (idx < 0) idx = 0;
  if (idx > 6) idx = 6;
  WbPolarTriple t = kPE[idx];
  if (safety_factor > 1.0 && (apply_on_last || it < total_iters - 1)) {
    const double s1 = safety_factor;
    const double s3 = s1 * s1 * s1;
    const double s5 = s3 * s1 * s1;
    t.a /= s1;
    t.b /= s3;
    t.c /= s5;
  }
  return t;
}

// Rectangular (alpha = max(M,N)/min(M,N) > 1) -> Gram Newton-Schulz; Square (M == N) -> SYRK/HERK Standard NS
inline bool wb_polar_should_use_gram(uint32_t M, uint32_t N) {
  return (M != N);
}

// Default midpoint restart bitmask for Gram Newton-Schulz (reset_indices = [2], i.e. 1-based t = 3)
inline uint32_t wb_polar_default_reset_mask(int total_iters) {
  return (total_iters >= 4) ? (1U << 2) : 0U;
}

// Metal 4 dispatch helpers for Phase 12 SYRK & Gram-NS kernels
inline WbDispatchSpec wb_dispatch_syrk_m4(uint32_t G) {
  return {{wb_herk_tri_tiles(G, WB_M4_BM), 1U, 1U}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_sym_mm_add_m4(uint32_t G, uint32_t planes) {
  return {{wb_herk_tri_tiles(G, WB_M4_BM), 1U, planes}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_add_eye(uint32_t G) {
  return {{wb_ceil_div(G, 16U), wb_ceil_div(G, 16U), 1U}, {16U, 16U, 1U}, false};
}


// Phase 9 (v0.9): Structured Shape/Regime Support Diagnostics (-fno-exceptions -fno-rtti safe)
inline bool wb_streq_local(const char* a, const char* b) {
  if (!a || !b) return false;
  while (*a && *b) { if (*a != *b) return false; ++a; ++b; }
  return (*a == '\0' && *b == '\0');
}

inline WbSupportDiagnostic wb_diagnose_support(const char* alg_slug,
                                               const char* backend,
                                               const char* prec,
                                               const char* op,
                                               uint32_t M, uint32_t N, uint32_t K) {
  WbSupportDiagnostic d{0U, WB_SUPPORT_ERR_UNKNOWN_ALGEBRA, WB_REGIME_PACKED_M4_WMMA, 0U, 0U, 0U, 0U, 0U, "unknown algebra"};
  if (M == 0U || N == 0U || K == 0U) {
    d.code = WB_SUPPORT_ERR_ZERO_DIM;
    d.reason = "invalid shape: M, N, and K must all be >= 1";
    return d;
  }
  const bool is_c = wb_streq_local(alg_slug, "c");
  const bool is_h = wb_streq_local(alg_slug, "h");
  const bool is_cl30 = wb_streq_local(alg_slug, "cl30") || wb_streq_local(alg_slug, "spinor");
  const bool is_d4 = wb_streq_local(alg_slug, "d4");
  const bool is_cl31 = wb_streq_local(alg_slug, "cl31");
  const bool is_oct = wb_streq_local(alg_slug, "o");
  const bool is_rad = wb_streq_local(alg_slug, "dual") || wb_streq_local(alg_slug, "dh") || wb_streq_local(alg_slug, "pga3d");
  if (!(is_c || is_h || is_cl30 || is_d4 || is_cl31 || is_oct || is_rad)) {
    d.code = WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
    d.reason = "unsupported algebra slug (expected c, h, cl30, spinor, d4, cl31, o, dual, dh, pga3d)";
    return d;
  }

  const bool is_polar = wb_streq_local(op, "polar");
  if (is_polar && (is_oct || is_rad)) {
    d.code = WB_SUPPORT_ERR_NON_ASSOCIATIVE_POLAR;
    d.reason = "C4-POLAR rejected fail-closed: algebra is non-associative or non-semisimple";
    return d;
  }

  const bool is_neon = wb_streq_local(backend, "neon");
  const bool is_m4 = wb_streq_local(backend, "metal4");
  const bool is_sm120 = wb_streq_local(backend, "cuda_sm120a");
  const bool is_cuda = is_sm120 || wb_streq_local(backend, "cuda_sm80") || wb_streq_local(backend, "cuda_sm89") || wb_streq_local(backend, "cuda_sm90");

  const bool is_nf4 = wb_streq_local(prec, "nf4_g32");
  const bool is_nf3 = wb_streq_local(prec, "nf3_g16_u8");
  const bool is_nvfp4 = wb_streq_local(prec, "nvfp4_g16");
  const bool is_w8 = wb_streq_local(prec, "w8");
  const bool is_bf16 = wb_streq_local(prec, "bf16");

  if (is_polar) {
    d.supported = 1U; d.code = WB_SUPPORT_OK; d.recommended_regime = WB_REGIME_HERK_POLAR;
    d.tile_m = 64U; d.tile_n = 64U; d.tile_k = 32U;
    d.smem_bytes = is_m4 ? 16384U : 21952U;
    d.est_regs = is_m4 ? 64U : 96U;
    d.reason = "ok: upper-triangle HERK + fused AOL/Polar Express (3 dispatches/iter)";
    return d;
  }

  if (is_neon) {
    if (is_nvfp4) {
      d.code = WB_SUPPORT_ERR_UNSUPPORTED_PRECISION;
      d.reason = "nvfp4_g16 targets CUDA sm_120a (use nf4_g32, nf3_g16_u8, or w8 on ARM64 NEON)";
      return d;
    }
    d.supported = 1U; d.code = WB_SUPPORT_OK;
    d.recommended_regime = (is_nf4 || is_nf3) ? WB_REGIME_SUBBYTE_DECODE : WB_REGIME_NEON_SDOT;
    d.tile_m = 1U; d.tile_n = 32U; d.tile_k = is_nf3 ? 16U : 32U;
    d.smem_bytes = 0U; d.est_regs = 24U;
    d.reason = (is_nf4 || is_nf3) ? "ok: ARM64 NEON vqtbl1q_s8 + SDOT sub-byte M=1 decode (0 B dequant buffer)"
                                  : (is_w8 ? "ok: ARM64 NEON single-stream W8A8 SDOT M=1 decode" : "ok: ARM64 NEON FP32 GEMM/GEMV");
    return d;
  }

  if (is_m4) {
    if (is_nf3 || is_nvfp4) {
      d.code = WB_SUPPORT_ERR_UNSUPPORTED_PRECISION;
      d.reason = "Metal 4 supports fp32, fp16, and nf4_g32 (use nf4_g32 on Metal 4 or nvfp4_g16 on CUDA)";
      return d;
    }
    if (is_nf4) {
      if (!(is_h || is_c || is_cl30)) {
        d.code = WB_SUPPORT_ERR_UNSUPPORTED_PRECISION;
        d.reason = "Metal 4 NF4_G32 in-register unpack currently supports c, h, and cl30/spinor";
        return d;
      }
      d.supported = 1U; d.code = WB_SUPPORT_OK; d.recommended_regime = WB_REGIME_SUBBYTE_DECODE;
      d.tile_m = 64U; d.tile_n = 64U; d.tile_k = 32U; d.smem_bytes = 4096U; d.est_regs = 72U;
      d.reason = "ok: Metal 4 in-register NF4_G32 tile unpack -> matmul2d (0 B full-weight dequant buffer)";
      return d;
    }
    d.supported = 1U; d.code = WB_SUPPORT_OK;
    if (is_h || is_c) {
      d.recommended_regime = WB_REGIME_MINMUL_FUSED;
      d.tile_m = 32U; d.tile_n = 64U; d.tile_k = 32U; d.smem_bytes = 8192U; d.est_regs = 80U;
      d.reason = "ok: Metal 4 Zero-Q_hat Hyb8M/Hyb3M epilogue-fused schedule";
    } else if (is_cl31 && M <= 256U && N <= 256U) {
      d.recommended_regime = WB_REGIME_FUSED_1D;
      d.tile_m = 64U; d.tile_n = 64U; d.tile_k = 32U; d.smem_bytes = 24576U; d.est_regs = 96U;
      d.reason = "ok: Metal 4 1-dispatch tile-fused M_4(R) schedule (0 B scratch)";
    } else {
      d.recommended_regime = WB_REGIME_PACKED_M4_WMMA;
      d.tile_m = 64U; d.tile_n = 64U; d.tile_k = 32U; d.smem_bytes = 16384U; d.est_regs = 64U;
      d.reason = "ok: Metal 4 Maehara-Murota packed block-Wedderburn matmul2d schedule";
    }
    return d;
  }

  if (is_cuda) {
    if (is_nf3) {
      d.code = WB_SUPPORT_ERR_UNSUPPORTED_PRECISION;
      d.reason = "nf3_g16_u8 targets ARM64 NEON (use nvfp4_g16, bf16, fp16, or fp32 on CUDA)";
      return d;
    }
    if (is_bf16) {
      d.supported = 1U; d.code = WB_SUPPORT_OK; d.recommended_regime = WB_REGIME_PACKED_M4_WMMA;
      d.tile_m = 64U; d.tile_n = 64U; d.tile_k = 16U; d.smem_bytes = 26624U; d.est_regs = 88U;
      d.reason = "ok: CUDA sm_80+ native BF16->FP32 WMMA / cuBLAS QuatH 8M & Polar Express (max 3.4e38)";
      return d;
    }
    if (is_nvfp4) {
      if (!(is_h || is_c || is_cl30)) {
        d.code = WB_SUPPORT_ERR_UNSUPPORTED_PRECISION;
        d.reason = "CUDA NVFP4_G16 targets c, h, and cl30/spinor";
        return d;
      }
      d.supported = 1U; d.code = WB_SUPPORT_OK; d.recommended_regime = WB_REGIME_SUBBYTE_DECODE;
      d.tile_m = 64U; d.tile_n = 64U; d.tile_k = 64U; d.smem_bytes = 18432U; d.est_regs = 96U;
      d.reason = is_sm120 ? "ok: Blackwell sm_120a native PTX mxf4nvf4.m16n8k64 (9 B/16 weights)"
                          : "ok: CUDA NVFP4_G16 bit-exact portable E2M1+UE4M3 fallback (pre-Blackwell)";
      return d;
    }
    d.supported = 1U; d.code = WB_SUPPORT_OK; d.recommended_regime = WB_REGIME_PACKED_M4_WMMA;
    d.tile_m = 64U; d.tile_n = 64U; d.tile_k = 16U; d.smem_bytes = 26624U; d.est_regs = 88U;
    d.reason = "ok: CUDA 2-stage double-buffered 128-bit WMMA / cuBLAS packed schedule";
    return d;
  }

  d.code = WB_SUPPORT_ERR_UNSUPPORTED_PRECISION;
  d.reason = "unknown backend (expected metal4, neon, cuda_sm80, cuda_sm89, cuda_sm90, cuda_sm120a)";
  return d;
}

inline WbDispatchSpec wb_dispatch_nf4_m4(uint32_t M, uint32_t N, uint32_t planes) {
  return {{wb_ceil_div(N, WB_M4_BN), wb_ceil_div(M, WB_M4_BM), planes}, {128U, 1U, 1U}, false};
}


// Phase 11 (v0.11): Inline Dispatch Helper for In-Pack QAT QuatH 8M Weight Pack (Metal)
inline WbDispatchSpec wb_dispatch_wbpack_h_8m(uint32_t Ka, uint32_t Na, uint32_t qat_mode) {
  if (qat_mode == WB_QAT_NF3_G16) {
    // Full-column FP16 macro-scale reduction + g=16 u8 sub-scale fake-quant: 4 warps cooperate along K
    return {{wb_ceil_div(Na, 32U), 1U, 1U}, {32U, 4U, 1U}, false};
  }
  // qat_mode == 0 (off) or 1 (NF4_G32): 1 TG per (32 cols x 32 K-rows), 100% coalesced, 0 B SMEM
  return {{wb_ceil_div(Na, 32U), wb_ceil_div(Ka, 32U), 1U}, {32U, 1U, 1U}, false};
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

#if !defined(__METAL_VERSION__)
// Phase 9 (v0.9): Verified Zero-Spill Autotune Lock Metadata
struct WbAutotuneLockEntry {
  const char* arch; const char* alg; const char* prec;
  uint32_t M, N, K, tile_m, tile_n, tile_k, smem_swizzle, in_reg_dequant, l1_k_blk, smem_bytes, est_regs;
};
static constexpr uint32_t WB_AUTOTUNE_LOCK_COUNT = 12U;
static constexpr WbAutotuneLockEntry WB_AUTOTUNE_LOCK[12] = {
  {"metal4", "h", "fp16", 64U, 768U, 768U, 64U, 64U, 16U, 0U, 0U, 16U, 16384U, 102U},
  {"metal4", "h", "nf4_g32", 64U, 768U, 768U, 32U, 64U, 32U, 1U, 1U, 32U, 8704U, 88U},
  {"metal4", "cl30", "nf4_g32", 64U, 768U, 768U, 64U, 64U, 32U, 1U, 1U, 32U, 17408U, 128U},
  {"neon", "h", "nf4_g32", 1U, 768U, 768U, 1U, 16U, 32U, 0U, 1U, 32U, 416U, 27U},
  {"neon", "h", "nf3_g16_u8", 1U, 768U, 768U, 1U, 16U, 16U, 0U, 1U, 32U, 352U, 27U},
  {"neon", "cl30", "nf4_g32", 1U, 384U, 384U, 1U, 16U, 32U, 0U, 1U, 32U, 544U, 27U},
  {"neon", "d4", "nf3_g16_u8", 1U, 384U, 384U, 1U, 16U, 16U, 0U, 1U, 32U, 480U, 27U},
  {"cuda_sm80", "h", "fp16", 256U, 768U, 768U, 64U, 64U, 16U, 0U, 0U, 16U, 24576U, 102U},
  {"cuda_sm89", "h", "fp16", 256U, 768U, 768U, 64U, 64U, 16U, 0U, 0U, 16U, 24576U, 102U},
  {"cuda_sm90", "h", "fp16", 256U, 768U, 768U, 64U, 64U, 16U, 0U, 0U, 16U, 24576U, 102U},
  {"cuda_sm120a", "h", "nvfp4_g16", 256U, 768U, 768U, 64U, 64U, 16U, 0U, 1U, 16U, 24576U, 112U},
  {"cuda_sm120a", "cl30", "nvfp4_g16", 256U, 768U, 768U, 64U, 64U, 16U, 0U, 1U, 16U, 24576U, 112U},
};
#endif
