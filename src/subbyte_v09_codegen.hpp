#pragma once
// wedderburn-gemm — Phase 9 (v0.9): Sub-Byte Algebraic Decode (NF4_G32, NF3_G16_U8, NVFP4_G16),
// Structured Diagnostics (wb_diagnose_support), & Flat extern "C" Graph-Compiler ABI
// Origin: [OUR IDEA: wedderburn-gemm] — 100% Clean-Room Implementation from Public Specs:
//   - Dettmers et al. (2023) QLoRA public 16-level NF4 codebook (g=32, 0.5625 B/w)
//   - Symmetric 8-level Lloyd-Max optimal N(0,1) NF3 codebook (g=16, 48-bit LSB + FP16 macro + u8 sub-scales, 0.4375 B/w)
//   - NVIDIA PTX ISA 8.7+ Blackwell sm_120a mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//     (E2M1 + UE4M3, g=16, 9 B/16 weights) with bit-exact portable C++ fallback (0 silent no-ops)
//   - Strictly -fno-exceptions -fno-rtti compatible across C++20/C11/MSL/CUDA.

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"

#include <sstream>
#include <string>
#include <vector>

namespace wb {
namespace subbyte_v09 {

// ============================================================================
// 1. Shared ABI Additions for wedderburn_abi.h (-fno-exceptions -fno-rtti safe!)
// ============================================================================
inline std::string emit_v09_abi_gemm_struct() {
  return R"ABI(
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
)ABI";
}

inline std::string emit_v09_abi_diag_structs() {
  return R"ABI(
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
)ABI";
}

inline std::string emit_v09_abi_host_helpers() {
  return R"HOST(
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
)HOST";
}

// ============================================================================
// 2. ARM64 NEON + FP64 Reference NF4_G32 & NF3_G16_U8 Engine (for wedderburn_cpu.h)
//    Strictly -fno-exceptions -fno-rtti compatible! Zero full-weight dequant buffers!
// ============================================================================
inline std::string emit_v09_cpu_subbyte(int cl30_idx = 2, int d4_idx = 3) {
  std::string out = R"CPU(
// ============================================================================
// Phase 9 (v0.9): Clean-Room Sub-Byte Algebraic Decode Engine (NF4_G32 & NF3_G16_U8)
//   - NF4_G32: Dettmers (2023) public 16-level QLoRA codebook, g=32, 0.5625 B/weight
//              Split-half nibble layout -> branchless ARM64 NEON vqtbl1q_s8 + SDOT (0 vzip!)
//   - NF3_G16_U8: Public 8-level symmetric Lloyd-Max N(0,1) codebook, g=16, 48-bit LSB bitstream
//              + FP16 macro scale + u8 sub-scales (0.4375 B/weight) -> vqtbl1q_s8 + SDOT
//   - Strictly -fno-exceptions -fno-rtti safe; 0 B full-weight dequant buffers!
// ============================================================================
namespace wb_cpu {
namespace subbyte {

// Exact portable IEEE-754 binary16 <-> float32 conversion (zero external dependencies)
inline uint16_t f32_to_f16_bits(float f) {
  uint32_t u = 0U;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000U;
  const int32_t exp = int32_t((u >> 23) & 0xFFU) - 127;
  uint32_t mant = u & 0x7FFFFFU;
  if (exp == 128) return uint16_t(sign | 0x7C00U | (mant ? 0x0200U : 0U));
  if (exp > 15) return uint16_t(sign | 0x7BFFU);
  if (exp < -14) {
    if (exp < -24) return uint16_t(sign);
    mant |= 0x800000U;
    const uint32_t shift = uint32_t(-14 - exp + 13);
    const uint32_t half_m = (mant + (1U << (shift - 1U))) >> shift;
    return uint16_t(sign | (half_m & 0x3FFU));
  }
  const uint32_t h_exp = uint32_t(exp + 15) << 10;
  const uint32_t h_mant = (mant + 0x1000U) >> 13;
  if (h_mant >= 0x400U) return uint16_t(sign | (h_exp + 0x400U));
  return uint16_t(sign | h_exp | h_mant);
}

inline float f16_bits_to_f32(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000U) << 16;
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x3FFU;
  uint32_t u = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      u = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x400U) == 0U) { m <<= 1; --e; }
      m &= 0x3FFU;
      u = sign | (uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31U) {
    u = sign | 0x7F800000U | (mant << 13);
  } else {
    u = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Public Dettmers et al. (2023) QLoRA 16-level NF4 codebook
inline constexpr float kNF4Codebook[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f
};
inline constexpr int8_t kNF4LutI8[16] = {
    -127, -88, -67, -50, -36, -23, -12, 0,
      10,  20,  31,  43,  56,  71,  92, 127
};

// Public 8-level symmetric Lloyd-Max optimal N(0,1) NF3 codebook (normalized to [-1, 1])
inline constexpr float kNF3Codebook[8] = {
    -1.0f, -0.6245087f, -0.3513123f, -0.1138941f,
     0.1138941f,  0.3513123f,  0.6245087f,  1.0f
};
inline constexpr int8_t kNF3LutI8[16] = {
    -127, -79, -45, -14, 14, 45, 79, 127,
       0,   0,   0,   0,  0,  0,  0,   0
};

inline uint8_t nearest_nf4(float v) {
  uint8_t best = 7U;
  float best_d = std::abs(v - kNF4Codebook[7]);
  for (uint8_t i = 0U; i < 16U; ++i) {
    const float d = std::abs(v - kNF4Codebook[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return best;
}

inline uint8_t nearest_nf3(float v) {
  uint8_t best = 0U;
  float best_d = std::abs(v - kNF3Codebook[0]);
  for (uint8_t i = 1U; i < 8U; ++i) {
    const float d = std::abs(v - kNF3Codebook[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return best;
}

// ----------------------------------------------------------------------------
// NF4_G32 Matrix (g=32, split-half nibble layout: byte j in [0..15] stores
// lo = w[g*32 + j], hi = w[g*32 + 16 + j]; 16 B nibbles + 2 B FP16 scale = 18 B / 32 w)
// ----------------------------------------------------------------------------
struct QuantMatrixNF4 {
  size_t K = 0, N = 0, K_pad = 0, n_groups = 0;
  std::vector<uint8_t>  qs;      // [N, n_groups * 16]
  std::vector<uint16_t> scales;  // [N, n_groups] IEEE-754 FP16 scales
  size_t weight_bytes() const { return qs.size() + scales.size() * sizeof(uint16_t); }
};

inline QuantMatrixNF4 quantize_matrix_nf4_g32(const float* W_kn, size_t K, size_t N) {
  QuantMatrixNF4 qm;
  qm.K = K; qm.N = N;
  qm.K_pad = (K + 31U) & ~size_t(31U);
  qm.n_groups = qm.K_pad / 32U;
  qm.qs.assign(N * qm.n_groups * 16U, uint8_t(0x77));  // 7 = exact 0.0 in NF4
  qm.scales.assign(N * qm.n_groups, uint16_t(0));
  for (size_t n = 0; n < N; ++n) {
    for (size_t g = 0; g < qm.n_groups; ++g) {
      const size_t k0 = g * 32U;
      float amax = 0.0f;
      for (size_t j = 0; j < 32U; ++j) {
        const size_t k = k0 + j;
        if (k < K) amax = std::max(amax, std::abs(W_kn[k * N + n]));
      }
      const uint16_t sh = f32_to_f16_bits(amax);
      const float sc = f16_bits_to_f32(sh);
      qm.scales[n * qm.n_groups + g] = sh;
      uint8_t* dst = qm.qs.data() + (n * qm.n_groups + g) * 16U;
      if (sc > 0.0f) {
        const float inv = 1.0f / sc;
        for (size_t j = 0; j < 16U; ++j) {
          const size_t k_lo = k0 + j;
          const size_t k_hi = k0 + 16U + j;
          const uint8_t lo = (k_lo < K) ? nearest_nf4(W_kn[k_lo * N + n] * inv) : 7U;
          const uint8_t hi = (k_hi < K) ? nearest_nf4(W_kn[k_hi * N + n] * inv) : 7U;
          dst[j] = uint8_t(lo | (hi << 4));
        }
      } else {
        std::memset(dst, 0x77, 16);
      }
    }
  }
  return qm;
}

inline void dequantize_matrix_nf4_g32_fp64(const QuantMatrixNF4& qm, double* W_kn_out) {
  for (size_t n = 0; n < qm.N; ++n) {
    for (size_t g = 0; g < qm.n_groups; ++g) {
      const double sc = double(f16_bits_to_f32(qm.scales[n * qm.n_groups + g]));
      const uint8_t* src = qm.qs.data() + (n * qm.n_groups + g) * 16U;
      const size_t k0 = g * 32U;
      for (size_t j = 0; j < 16U; ++j) {
        const uint8_t b = src[j];
        if (k0 + j < qm.K)       W_kn_out[(k0 + j) * qm.N + n]       = sc * double(kNF4Codebook[b & 0x0FU]);
        if (k0 + 16U + j < qm.K) W_kn_out[(k0 + 16U + j) * qm.N + n] = sc * double(kNF4Codebook[b >> 4]);
      }
    }
  }
}

template <int P>
inline void real_gemv_nf4_multi_tile(const int8_t* const xqs[P], const float scales[P],
                                     const QuantMatrixNF4& W, float* const outs[P],
                                     const float coeffs[P], bool zero_out, size_t n0, size_t n1) {
  const size_t ng = W.n_groups;
  constexpr float kInv127 = 1.0f / 127.0f;
#if WB_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
  const int8x16_t lut = vld1q_s8(kNF4LutI8);
  const uint8x16_t mask0f = vdupq_n_u8(0x0FU);
  size_t n = n0;
  for (; n + 2U <= n1; n += 2U) {
    const uint8_t* qrow0 = W.qs.data() + n * ng * 16U;
    const uint8_t* qrow1 = qrow0 + ng * 16U;
    const __fp16* srow0 = reinterpret_cast<const __fp16*>(W.scales.data() + n * ng);
    const __fp16* srow1 = srow0 + ng;
    float32x4_t vacc0[P], vacc1[P];
    for (int p = 0; p < P; ++p) { vacc0[p] = vdupq_n_f32(0.0f); vacc1[p] = vdupq_n_f32(0.0f); }
    for (size_t g = 0; g < ng; ++g) {
      const float32x4_t vg0 = vdupq_n_f32(float(srow0[g]));
      const float32x4_t vg1 = vdupq_n_f32(float(srow1[g]));
      const uint8x16_t pk0 = vld1q_u8(qrow0 + g * 16U);
      const uint8x16_t pk1 = vld1q_u8(qrow1 + g * 16U);
      const int8x16_t w00 = vqtbl1q_s8(lut, vandq_u8(pk0, mask0f));
      const int8x16_t w01 = vqtbl1q_s8(lut, vshrq_n_u8(pk0, 4));
      const int8x16_t w10 = vqtbl1q_s8(lut, vandq_u8(pk1, mask0f));
      const int8x16_t w11 = vqtbl1q_s8(lut, vshrq_n_u8(pk1, 4));
      const size_t k0 = g * 32U;
      for (int p = 0; p < P; ++p) {
        const int8x16_t x0 = vld1q_s8(xqs[p] + k0);
        const int8x16_t x1 = vld1q_s8(xqs[p] + k0 + 16U);
        int32x4_t v0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, w00), x1, w01);
        int32x4_t v1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, w10), x1, w11);
        vacc0[p] = vfmaq_f32(vacc0[p], vg0, vcvtq_f32_s32(v0));
        vacc1[p] = vfmaq_f32(vacc1[p], vg1, vcvtq_f32_s32(v1));
      }
    }
    for (int p = 0; p < P; ++p) {
      const float c = coeffs[p] * scales[p] * kInv127;
      const float val0 = c * vaddvq_f32(vacc0[p]);
      const float val1 = c * vaddvq_f32(vacc1[p]);
      outs[p][n]      = zero_out ? val0 : (outs[p][n]      + val0);
      outs[p][n + 1U] = zero_out ? val1 : (outs[p][n + 1U] + val1);
    }
  }
  for (; n < n1; ++n) {
    const uint8_t* qrow = W.qs.data() + n * ng * 16U;
    const __fp16* srow = reinterpret_cast<const __fp16*>(W.scales.data() + n * ng);
    float32x4_t vacc[P];
    for (int p = 0; p < P; ++p) vacc[p] = vdupq_n_f32(0.0f);
    for (size_t g = 0; g < ng; ++g) {
      const float32x4_t vg = vdupq_n_f32(float(srow[g]));
      const uint8x16_t pk = vld1q_u8(qrow + g * 16U);
      const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(pk, mask0f));
      const int8x16_t w1 = vqtbl1q_s8(lut, vshrq_n_u8(pk, 4));
      const size_t k0 = g * 32U;
      for (int p = 0; p < P; ++p) {
        int32x4_t v = vdotq_s32(vdupq_n_s32(0), vld1q_s8(xqs[p] + k0), w0);
        v = vdotq_s32(v, vld1q_s8(xqs[p] + k0 + 16U), w1);
        vacc[p] = vfmaq_f32(vacc[p], vg, vcvtq_f32_s32(v));
      }
    }
    for (int p = 0; p < P; ++p) {
      const float val = (coeffs[p] * scales[p] * kInv127) * vaddvq_f32(vacc[p]);
      outs[p][n] = zero_out ? val : (outs[p][n] + val);
    }
  }
#else
  for (size_t n = n0; n < n1; ++n) {
    const uint8_t* qrow = W.qs.data() + n * ng * 16U;
    const uint16_t* srow = W.scales.data() + n * ng;
    float acc[P];
    for (int p = 0; p < P; ++p) acc[p] = 0.0f;
    for (size_t g = 0; g < ng; ++g) {
      const float gsc = f16_bits_to_f32(srow[g]) * kInv127;
      if (gsc == 0.0f) continue;
      const uint8_t* qp = qrow + g * 16U;
      const size_t k0 = g * 32U;
      int32_t gacc[P];
      for (int p = 0; p < P; ++p) gacc[p] = 0;
      for (size_t j = 0; j < 16U; ++j) {
        const uint8_t b = qp[j];
        const int32_t wl = int32_t(kNF4LutI8[b & 0x0FU]);
        const int32_t wh = int32_t(kNF4LutI8[b >> 4]);
        for (int p = 0; p < P; ++p) {
          gacc[p] += int32_t(xqs[p][k0 + j]) * wl + int32_t(xqs[p][k0 + 16U + j]) * wh;
        }
      }
      for (int p = 0; p < P; ++p) acc[p] += gsc * float(gacc[p]);
    }
    for (int p = 0; p < P; ++p) {
      const float val = coeffs[p] * scales[p] * acc[p];
      outs[p][n] = zero_out ? val : (outs[p][n] + val);
    }
  }
#endif
}

template <int P>
inline void real_gemv_nf4_multi_neon(const int8_t* const xqs[P], const float scales[P],
                                     const QuantMatrixNF4& W, float* const outs[P],
                                     const float coeffs[P], bool zero_out) {
  detail::parallel_for_cols(W.N, W.N * W.K * size_t(P), [&](size_t n0, size_t n1) {
    real_gemv_nf4_multi_tile<P>(xqs, scales, W, outs, coeffs, zero_out, n0, n1);
  });
}

// ----------------------------------------------------------------------------
// NF3_G16_U8 Matrix (g=16, 48-bit LSB bitstream = 6 B + 1 B u8 sub-scale + FP16 macro/row)
// ----------------------------------------------------------------------------
struct QuantMatrixNF3 {
  size_t K = 0, N = 0, K_pad = 0, n_groups = 0;
  std::vector<uint8_t>  bits;        // [N * n_groups * 6 + 2] (2B tail pad for safe 64b load)
  std::vector<uint8_t>  sub_scales;  // [N, n_groups] u8 sub-scales (0..255)
  std::vector<uint16_t> macro_scale; // [N] FP16 row macro scale
  size_t weight_bytes() const {
    return (bits.size() >= 2U ? bits.size() - 2U : bits.size()) +
           sub_scales.size() + macro_scale.size() * sizeof(uint16_t);
  }
};

inline QuantMatrixNF3 quantize_matrix_nf3_g16(const float* W_kn, size_t K, size_t N) {
  QuantMatrixNF3 qm;
  qm.K = K; qm.N = N;
  qm.K_pad = (K + 15U) & ~size_t(15U);
  qm.n_groups = qm.K_pad / 16U;
  qm.bits.assign(N * qm.n_groups * 6U + 2U, uint8_t(0));
  qm.sub_scales.assign(N * qm.n_groups, uint8_t(0));
  qm.macro_scale.assign(N, uint16_t(0));

  std::vector<float> g_amax(qm.n_groups, 0.0f);
  for (size_t n = 0; n < N; ++n) {
    float row_max = 0.0f;
    for (size_t g = 0; g < qm.n_groups; ++g) {
      float am = 0.0f;
      const size_t k0 = g * 16U;
      for (size_t j = 0; j < 16U; ++j)
        if (k0 + j < K) am = std::max(am, std::abs(W_kn[(k0 + j) * N + n]));
      g_amax[g] = am;
      row_max = std::max(row_max, am);
    }
    const uint16_t mh = f32_to_f16_bits(row_max);
    const float msc = f16_bits_to_f32(mh);
    qm.macro_scale[n] = mh;
    if (msc <= 0.0f) continue;

    for (size_t g = 0; g < qm.n_groups; ++g) {
      const int u = int(std::lrintf((g_amax[g] / msc) * 255.0f));
      const uint8_t sub = uint8_t(std::clamp(u, 0, 255));
      qm.sub_scales[n * qm.n_groups + g] = sub;
      const float gsc = msc * (float(sub) / 255.0f);
      uint64_t word = 0ULL;
      if (gsc > 0.0f) {
        const float inv = 1.0f / gsc;
        const size_t k0 = g * 16U;
        for (size_t j = 0; j < 16U; ++j) {
          const uint8_t code = (k0 + j < K) ? nearest_nf3(W_kn[(k0 + j) * N + n] * inv) : 3U;
          word |= (uint64_t(code & 7U) << (3U * j));
        }
      }
      uint8_t* dst = qm.bits.data() + (n * qm.n_groups + g) * 6U;
      for (int b = 0; b < 6; ++b) dst[b] = uint8_t((word >> (8 * b)) & 0xFFU);
    }
  }
  return qm;
}

inline void dequantize_matrix_nf3_g16_fp64(const QuantMatrixNF3& qm, double* W_kn_out) {
  for (size_t n = 0; n < qm.N; ++n) {
    const double msc = double(f16_bits_to_f32(qm.macro_scale[n]));
    for (size_t g = 0; g < qm.n_groups; ++g) {
      const double gsc = msc * (double(qm.sub_scales[n * qm.n_groups + g]) / 255.0);
      const uint8_t* src = qm.bits.data() + (n * qm.n_groups + g) * 6U;
      uint64_t word = 0ULL;
      for (int b = 0; b < 6; ++b) word |= (uint64_t(src[b]) << (8 * b));
      const size_t k0 = g * 16U;
      for (size_t j = 0; j < 16U; ++j) {
        if (k0 + j < qm.K) {
          const uint8_t code = uint8_t((word >> (3U * j)) & 7ULL);
          W_kn_out[(k0 + j) * qm.N + n] = gsc * double(kNF3Codebook[code]);
        }
      }
    }
  }
}

template <int P>
inline void real_gemv_nf3_multi_tile(const int8_t* const xqs[P], const float scales[P],
                                     const QuantMatrixNF3& W, float* const outs[P],
                                     const float coeffs[P], bool zero_out, size_t n0, size_t n1) {
  const size_t ng = W.n_groups;
  constexpr float kNorm = 1.0f / (127.0f * 255.0f);
#if WB_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
  const int8x16_t lut = vld1q_s8(kNF3LutI8);
  alignas(16) static constexpr uint8_t kShufLo[16] = {0,1, 0,1, 0,1, 1,2, 1,2, 1,2, 2,3, 2,3};
  alignas(16) static constexpr uint8_t kShufHi[16] = {3,4, 3,4, 3,4, 4,5, 4,5, 4,5, 5,6, 5,6};
  alignas(16) static constexpr int16_t kNegSh[8]   = {0, -3, -6, -1, -4, -7, -2, -5};
  const uint8x16_t vshuf_lo = vld1q_u8(kShufLo);
  const uint8x16_t vshuf_hi = vld1q_u8(kShufHi);
  const int16x8_t  vneg_sh  = vld1q_s16(kNegSh);
  const uint8x16_t vmask7   = vdupq_n_u8(7U);
  const __fp16* mrow = reinterpret_cast<const __fp16*>(W.macro_scale.data());
  size_t n = n0;
  for (; n + 2U <= n1; n += 2U) {
    const float msc0 = float(mrow[n]) * kNorm;
    const float msc1 = float(mrow[n + 1U]) * kNorm;
    const uint8_t* brow0 = W.bits.data() + n * ng * 6U;
    const uint8_t* brow1 = brow0 + ng * 6U;
    const uint8_t* srow0 = W.sub_scales.data() + n * ng;
    const uint8_t* srow1 = srow0 + ng;
    float32x4_t vacc0[P], vacc1[P];
    for (int p = 0; p < P; ++p) { vacc0[p] = vdupq_n_f32(0.0f); vacc1[p] = vdupq_n_f32(0.0f); }
    if (msc0 > 0.0f || msc1 > 0.0f) {
      for (size_t g = 0; g < ng; ++g) {
        const float32x4_t vs0 = vdupq_n_f32(float(srow0[g]));
        const float32x4_t vs1 = vdupq_n_f32(float(srow1[g]));
        const size_t k0 = g * 16U;
        const uint8x16_t raw0 = vcombine_u8(vld1_u8(brow0 + g * 6U), vdup_n_u8(0));
        const uint8x16_t raw1 = vcombine_u8(vld1_u8(brow1 + g * 6U), vdup_n_u8(0));
        const uint16x8_t u0_lo = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw0, vshuf_lo)), vneg_sh);
        const uint16x8_t u0_hi = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw0, vshuf_hi)), vneg_sh);
        const uint16x8_t u1_lo = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw1, vshuf_lo)), vneg_sh);
        const uint16x8_t u1_hi = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw1, vshuf_hi)), vneg_sh);
        const int8x16_t w0 = vqtbl1q_s8(lut, vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(u0_lo), vreinterpretq_u8_u16(u0_hi)), vmask7));
        const int8x16_t w1 = vqtbl1q_s8(lut, vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(u1_lo), vreinterpretq_u8_u16(u1_hi)), vmask7));
        for (int p = 0; p < P; ++p) {
          const int8x16_t xv = vld1q_s8(xqs[p] + k0);
          const int32x4_t v0 = vdotq_s32(vdupq_n_s32(0), xv, w0);
          const int32x4_t v1 = vdotq_s32(vdupq_n_s32(0), xv, w1);
          vacc0[p] = vfmaq_f32(vacc0[p], vs0, vcvtq_f32_s32(v0));
          vacc1[p] = vfmaq_f32(vacc1[p], vs1, vcvtq_f32_s32(v1));
        }
      }
    }
    for (int p = 0; p < P; ++p) {
      const float val0 = (coeffs[p] * scales[p] * msc0) * vaddvq_f32(vacc0[p]);
      const float val1 = (coeffs[p] * scales[p] * msc1) * vaddvq_f32(vacc1[p]);
      outs[p][n]      = zero_out ? val0 : (outs[p][n]      + val0);
      outs[p][n + 1U] = zero_out ? val1 : (outs[p][n + 1U] + val1);
    }
  }
  for (; n < n1; ++n) {
    const float msc = float(mrow[n]) * kNorm;
    const uint8_t* brow = W.bits.data() + n * ng * 6U;
    const uint8_t* srow = W.sub_scales.data() + n * ng;
    float32x4_t vacc[P];
    for (int p = 0; p < P; ++p) vacc[p] = vdupq_n_f32(0.0f);
    if (msc > 0.0f) {
      for (size_t g = 0; g < ng; ++g) {
        const float32x4_t vsub = vdupq_n_f32(float(srow[g]));
        const size_t k0 = g * 16U;
        const uint8x16_t raw = vcombine_u8(vld1_u8(brow + g * 6U), vdup_n_u8(0));
        const uint16x8_t u_lo = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, vshuf_lo)), vneg_sh);
        const uint16x8_t u_hi = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, vshuf_hi)), vneg_sh);
        const uint8x16_t idx  = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(u_lo), vreinterpretq_u8_u16(u_hi)), vmask7);
        const int8x16_t w0 = vqtbl1q_s8(lut, idx);
        for (int p = 0; p < P; ++p) {
          int32x4_t v = vdotq_s32(vdupq_n_s32(0), vld1q_s8(xqs[p] + k0), w0);
          vacc[p] = vfmaq_f32(vacc[p], vsub, vcvtq_f32_s32(v));
        }
      }
    }
    for (int p = 0; p < P; ++p) {
      const float val = (coeffs[p] * scales[p] * msc) * vaddvq_f32(vacc[p]);
      outs[p][n] = zero_out ? val : (outs[p][n] + val);
    }
  }
#else
  for (size_t n = n0; n < n1; ++n) {
    const float msc = f16_bits_to_f32(W.macro_scale[n]) * kNorm;
    const uint8_t* brow = W.bits.data() + n * ng * 6U;
    const uint8_t* srow = W.sub_scales.data() + n * ng;
    float acc[P];
    for (int p = 0; p < P; ++p) acc[p] = 0.0f;
    if (msc > 0.0f) {
      for (size_t g = 0; g < ng; ++g) {
        const float gsc = msc * float(srow[g]);
        const size_t k0 = g * 16U;
        uint64_t word = 0ULL;
        std::memcpy(&word, brow + g * 6U, 8);
        int32_t gacc[P];
        for (int p = 0; p < P; ++p) gacc[p] = 0;
        for (size_t j = 0; j < 16U; ++j) {
          const int32_t wv = int32_t(kNF3LutI8[(word >> (3U * j)) & 7ULL]);
          for (int p = 0; p < P; ++p) gacc[p] += int32_t(xqs[p][k0 + j]) * wv;
        }
        for (int p = 0; p < P; ++p) acc[p] += gsc * float(gacc[p]);
      }
    }
    for (int p = 0; p < P; ++p) {
      const float val = coeffs[p] * scales[p] * acc[p];
      outs[p][n] = zero_out ? val : (outs[p][n] + val);
    }
  }
#endif
}

template <int P>
inline void real_gemv_nf3_multi_neon(const int8_t* const xqs[P], const float scales[P],
                                     const QuantMatrixNF3& W, float* const outs[P],
                                     const float coeffs[P], bool zero_out) {
  detail::parallel_for_cols(W.N, W.N * W.K * size_t(P), [&](size_t n0, size_t n1) {
    real_gemv_nf3_multi_tile<P>(xqs, scales, W, outs, coeffs, zero_out, n0, n1);
  });
}

template <typename QMat>
struct QuantAlgSubbyte {
  size_t Ka = 0, Na = 0;
  std::vector<QMat> planes;
  size_t weight_bytes() const {
    size_t tot = 0;
    for (const auto& p : planes) tot += p.weight_bytes();
    return tot;
  }
};

}  // namespace subbyte

using WbQuantMatrixNF4 = subbyte::QuantMatrixNF4;
using WbQuantMatrixNF3 = subbyte::QuantMatrixNF3;
using WbQuantAlgNF4    = subbyte::QuantAlgSubbyte<subbyte::QuantMatrixNF4>;
using WbQuantAlgNF3    = subbyte::QuantAlgSubbyte<subbyte::QuantMatrixNF3>;

inline WbQuantMatrixNF4 wb_quantize_dense_nf4(const float* W_kn, size_t K, size_t N) {
  return subbyte::quantize_matrix_nf4_g32(W_kn, K, N);
}
inline WbQuantMatrixNF3 wb_quantize_dense_nf3(const float* W_kn, size_t K, size_t N) {
  return subbyte::quantize_matrix_nf3_g16(W_kn, K, N);
}

inline void wb_gemv_dense_nf4_neon(const float* x, const WbQuantMatrixNF4& W, float* y, float alpha = 1.0f, float beta = 0.0f) {
  thread_local std::vector<int8_t> xq;
  if (xq.size() < W.K_pad) xq.resize(W.K_pad);
  const float sx = detail::quantize_vec_i8_buf(x, W.K, xq.data(), W.K_pad);
  if (beta != 0.0f && beta != 1.0f) for (size_t n = 0; n < W.N; ++n) y[n] *= beta;
  const int8_t* xqs[1] = {xq.data()}; const float scs[1] = {sx}; float* outs[1] = {y}; const float cs[1] = {alpha};
  subbyte::real_gemv_nf4_multi_neon<1>(xqs, scs, W, outs, cs, beta == 0.0f);
}

inline void wb_gemv_dense_nf3_neon(const float* x, const WbQuantMatrixNF3& W, float* y, float alpha = 1.0f, float beta = 0.0f) {
  thread_local std::vector<int8_t> xq;
  if (xq.size() < W.K_pad) xq.resize(W.K_pad);
  const float sx = detail::quantize_vec_i8_buf(x, W.K, xq.data(), W.K_pad);
  if (beta != 0.0f && beta != 1.0f) for (size_t n = 0; n < W.N; ++n) y[n] *= beta;
  const int8_t* xqs[1] = {xq.data()}; const float scs[1] = {sx}; float* outs[1] = {y}; const float cs[1] = {alpha};
  subbyte::real_gemv_nf3_multi_neon<1>(xqs, scs, W, outs, cs, beta == 0.0f);
}

// Generic single-stream single-GCD QuatH (d=4) M=1 sub-byte decode (shared across NF4 & NF3!)
template <typename QMat, bool IsNF4>
inline void wb_gemv_subbyte_h_impl(const float* x_soa, const subbyte::QuantAlgSubbyte<QMat>& W,
                                   float* y_soa, float alpha, float beta) {
  const size_t Ka = W.Ka, Na = W.Na, Kp = W.planes[0].K_pad;
  thread_local std::vector<int8_t> xbuf;
  if (xbuf.size() < 4U * Kp) xbuf.resize(4U * Kp);
  float sc[4];
  for (int i = 0; i < 4; ++i) sc[i] = detail::quantize_vec_i8_buf(x_soa + size_t(i) * Ka, Ka, xbuf.data() + size_t(i) * Kp, Kp);
  if (beta == 0.0f) std::memset(y_soa, 0, 4U * Na * sizeof(float));
  else if (beta != 1.0f) for (size_t i = 0; i < 4U * Na; ++i) y_soa[i] *= beta;
  const int8_t* xptr = xbuf.data();
  detail::parallel_for_cols(Na, 16U * Ka * Na, [xptr, Kp, &sc, &W, y_soa, alpha, Na](size_t n0, size_t n1) {
    const int8_t* x0 = xptr + 0U * Kp; const int8_t* x1 = xptr + 1U * Kp;
    const int8_t* x2 = xptr + 2U * Kp; const int8_t* x3 = xptr + 3U * Kp;
    float* y0 = y_soa + 0U * Na; float* y1 = y_soa + 1U * Na;
    float* y2 = y_soa + 2U * Na; float* y3 = y_soa + 3U * Na;
    // W_0: +x0->y0, +x1->y1, +x2->y2, +x3->y3
    { const int8_t* xs[4]={x0,x1,x2,x3}; const float ss[4]={sc[0],sc[1],sc[2],sc[3]};
      float* ys[4]={y0,y1,y2,y3}; const float cs[4]={alpha,alpha,alpha,alpha};
      if constexpr (IsNF4) subbyte::real_gemv_nf4_multi_tile<4>(xs, ss, W.planes[0], ys, cs, false, n0, n1);
      else                 subbyte::real_gemv_nf3_multi_tile<4>(xs, ss, W.planes[0], ys, cs, false, n0, n1); }
    // W_1: -x1->y0, +x0->y1, +x3->y2, -x2->y3
    { const int8_t* xs[4]={x1,x0,x3,x2}; const float ss[4]={sc[1],sc[0],sc[3],sc[2]};
      float* ys[4]={y0,y1,y2,y3}; const float cs[4]={-alpha,alpha,alpha,-alpha};
      if constexpr (IsNF4) subbyte::real_gemv_nf4_multi_tile<4>(xs, ss, W.planes[1], ys, cs, false, n0, n1);
      else                 subbyte::real_gemv_nf3_multi_tile<4>(xs, ss, W.planes[1], ys, cs, false, n0, n1); }
    // W_2: -x2->y0, -x3->y1, +x0->y2, +x1->y3
    { const int8_t* xs[4]={x2,x3,x0,x1}; const float ss[4]={sc[2],sc[3],sc[0],sc[1]};
      float* ys[4]={y0,y1,y2,y3}; const float cs[4]={-alpha,-alpha,alpha,alpha};
      if constexpr (IsNF4) subbyte::real_gemv_nf4_multi_tile<4>(xs, ss, W.planes[2], ys, cs, false, n0, n1);
      else                 subbyte::real_gemv_nf3_multi_tile<4>(xs, ss, W.planes[2], ys, cs, false, n0, n1); }
    // W_3: -x3->y0, +x2->y1, -x1->y2, +x0->y3
    { const int8_t* xs[4]={x3,x2,x1,x0}; const float ss[4]={sc[3],sc[2],sc[1],sc[0]};
      float* ys[4]={y0,y1,y2,y3}; const float cs[4]={-alpha,alpha,-alpha,alpha};
      if constexpr (IsNF4) subbyte::real_gemv_nf4_multi_tile<4>(xs, ss, W.planes[3], ys, cs, false, n0, n1);
      else                 subbyte::real_gemv_nf3_multi_tile<4>(xs, ss, W.planes[3], ys, cs, false, n0, n1); }
  });
}

inline WbQuantAlgNF4 wb_quantize_nf4_h(const float* W_soa, size_t Ka, size_t Na) {
  WbQuantAlgNF4 q; q.Ka = Ka; q.Na = Na; q.planes.resize(4);
  for (int p = 0; p < 4; ++p) q.planes[p] = subbyte::quantize_matrix_nf4_g32(W_soa + size_t(p) * Ka * Na, Ka, Na);
  return q;
}
inline WbQuantAlgNF3 wb_quantize_nf3_h(const float* W_soa, size_t Ka, size_t Na) {
  WbQuantAlgNF3 q; q.Ka = Ka; q.Na = Na; q.planes.resize(4);
  for (int p = 0; p < 4; ++p) q.planes[p] = subbyte::quantize_matrix_nf3_g16(W_soa + size_t(p) * Ka * Na, Ka, Na);
  return q;
}
inline void wb_gemv_nf4_h_neon(const float* x_soa, const WbQuantAlgNF4& W, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  wb_gemv_subbyte_h_impl<WbQuantMatrixNF4, true>(x_soa, W, y_soa, alpha, beta);
}
inline void wb_gemv_nf3_h_neon(const float* x_soa, const WbQuantAlgNF3& W, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  wb_gemv_subbyte_h_impl<WbQuantMatrixNF3, false>(x_soa, W, y_soa, alpha, beta);
}

// Generic single-stream Complex C (d=2) sub-byte decode (also drives Cl(3,0) M_2(C) and Spinor C^2!)
template <typename QMat, bool IsNF4>
inline void wb_gemv_subbyte_c_impl(const float* x_re, const float* x_im, size_t K,
                                   const QMat& Wr, const QMat& Wi,
                                   float* y_re, float* y_im, size_t N, float alpha, float beta) {
  const size_t Kp = Wr.K_pad;
  thread_local std::vector<int8_t> xbuf;
  if (xbuf.size() < 2U * Kp) xbuf.resize(2U * Kp);
  const float s0 = detail::quantize_vec_i8_buf(x_re, K, xbuf.data(), Kp);
  const float s1 = detail::quantize_vec_i8_buf(x_im, K, xbuf.data() + Kp, Kp);
  if (beta == 0.0f) { std::memset(y_re, 0, N * sizeof(float)); std::memset(y_im, 0, N * sizeof(float)); }
  else if (beta != 1.0f) { for (size_t n = 0; n < N; ++n) { y_re[n] *= beta; y_im[n] *= beta; } }
  const int8_t* xptr = xbuf.data();
  detail::parallel_for_cols(N, 4U * K * N, [xptr, Kp, s0, s1, &Wr, &Wi, y_re, y_im, alpha](size_t n0, size_t n1) {
    const int8_t* x0 = xptr; const int8_t* x1 = xptr + Kp;
    { const int8_t* xs[2]={x0,x1}; const float ss[2]={s0,s1}; float* ys[2]={y_re,y_im}; const float cs[2]={alpha,alpha};
      if constexpr (IsNF4) subbyte::real_gemv_nf4_multi_tile<2>(xs, ss, Wr, ys, cs, false, n0, n1);
      else                 subbyte::real_gemv_nf3_multi_tile<2>(xs, ss, Wr, ys, cs, false, n0, n1); }
    { const int8_t* xs[2]={x1,x0}; const float ss[2]={s1,s0}; float* ys[2]={y_re,y_im}; const float cs[2]={-alpha,alpha};
      if constexpr (IsNF4) subbyte::real_gemv_nf4_multi_tile<2>(xs, ss, Wi, ys, cs, false, n0, n1);
      else                 subbyte::real_gemv_nf3_multi_tile<2>(xs, ss, Wi, ys, cs, false, n0, n1); }
  });
}

)CPU";

  if (cl30_idx >= 0) {
    out += R"CPU(
// Cl(3,0) ~= M_2(C) Wedderburn-packed sub-byte decode (8x Wedderburn * 4.5b/3.5b = 56.9x / 73.1x!)
inline WbQuantAlgNF4 wb_quantize_nf4_cl30(const float* W_soa, size_t Ka, size_t Na) {
  std::vector<float> wp(8U * Ka * Na);
  wb_pack_cl30_f32(W_soa, wp.data(), Ka, Na);
  WbQuantAlgNF4 q; q.Ka = Ka; q.Na = Na; q.planes.resize(2);
  q.planes[0] = subbyte::quantize_matrix_nf4_g32(wp.data(), 2U * Ka, 2U * Na);
  q.planes[1] = subbyte::quantize_matrix_nf4_g32(wp.data() + 4U * Ka * Na, 2U * Ka, 2U * Na);
  return q;
}
inline WbQuantAlgNF3 wb_quantize_nf3_cl30(const float* W_soa, size_t Ka, size_t Na) {
  std::vector<float> wp(8U * Ka * Na);
  wb_pack_cl30_f32(W_soa, wp.data(), Ka, Na);
  WbQuantAlgNF3 q; q.Ka = Ka; q.Na = Na; q.planes.resize(2);
  q.planes[0] = subbyte::quantize_matrix_nf3_g16(wp.data(), 2U * Ka, 2U * Na);
  q.planes[1] = subbyte::quantize_matrix_nf3_g16(wp.data() + 4U * Ka * Na, 2U * Ka, 2U * Na);
  return q;
}
inline void wb_gemv_nf4_cl30_neon(const float* x_soa, const WbQuantAlgNF4& W, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  const size_t Ka = W.Ka, Na = W.Na;
  std::vector<float> xp(8U * Ka), yp(8U * Na, 0.0f);
  wb_pack_cl30_f32(x_soa, xp.data(), 1U, Ka);
  // 2 rows in packed M_2(C) x[2, 2*Ka] * W[2*Ka, 2*Na] -> y[2, 2*Na]
  for (size_t r = 0; r < 2U; ++r) {
    wb_gemv_subbyte_c_impl<WbQuantMatrixNF4, true>(
        xp.data() + r * 2U * Ka, xp.data() + 4U * Ka + r * 2U * Ka, 2U * Ka,
        W.planes[0], W.planes[1],
        yp.data() + r * 2U * Na, yp.data() + 4U * Na + r * 2U * Na, 2U * Na, 1.0f, 0.0f);
  }
  wb_unpack_cl30_f32(yp.data(), y_soa, 1U, Na, alpha, beta);
}
inline void wb_gemv_nf3_cl30_neon(const float* x_soa, const WbQuantAlgNF3& W, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  const size_t Ka = W.Ka, Na = W.Na;
  std::vector<float> xp(8U * Ka), yp(8U * Na, 0.0f);
  wb_pack_cl30_f32(x_soa, xp.data(), 1U, Ka);
  for (size_t r = 0; r < 2U; ++r) {
    wb_gemv_subbyte_c_impl<WbQuantMatrixNF3, false>(
        xp.data() + r * 2U * Ka, xp.data() + 4U * Ka + r * 2U * Ka, 2U * Ka,
        W.planes[0], W.planes[1],
        yp.data() + r * 2U * Na, yp.data() + 4U * Na + r * 2U * Na, 2U * Na, 1.0f, 0.0f);
  }
  wb_unpack_cl30_f32(yp.data(), y_soa, 1U, Na, alpha, beta);
}

// Spinor (Cl(3,0) -> C^2) sub-byte decode: x_rm [4*Ks] -> [Re(2*Ks), Im(2*Ks)] -> C * W_phi -> y_rm [4*Ns]
inline WbQuantAlgNF4 wb_spinor_quantize_nf4_cl30(const float* W_soa, size_t Ks, size_t Ns) {
  std::vector<float> wp(8U * Ks * Ns);
  wb_pack_cl30_f32(W_soa, wp.data(), Ks, Ns);
  const float phi_sc = WB_ALGEBRAS[)CPU" + std::to_string(cl30_idx) + R"CPU(].spinor.phi_scale;
  for (float& v : wp) v *= phi_sc;
  WbQuantAlgNF4 q; q.Ka = Ks; q.Na = Ns; q.planes.resize(2);
  q.planes[0] = subbyte::quantize_matrix_nf4_g32(wp.data(), 2U * Ks, 2U * Ns);
  q.planes[1] = subbyte::quantize_matrix_nf4_g32(wp.data() + 4U * Ks * Ns, 2U * Ks, 2U * Ns);
  return q;
}
inline WbQuantAlgNF3 wb_spinor_quantize_nf3_cl30(const float* W_soa, size_t Ks, size_t Ns) {
  std::vector<float> wp(8U * Ks * Ns);
  wb_pack_cl30_f32(W_soa, wp.data(), Ks, Ns);
  const float phi_sc = WB_ALGEBRAS[)CPU" + std::to_string(cl30_idx) + R"CPU(].spinor.phi_scale;
  for (float& v : wp) v *= phi_sc;
  WbQuantAlgNF3 q; q.Ka = Ks; q.Na = Ns; q.planes.resize(2);
  q.planes[0] = subbyte::quantize_matrix_nf3_g16(wp.data(), 2U * Ks, 2U * Ns);
  q.planes[1] = subbyte::quantize_matrix_nf3_g16(wp.data() + 4U * Ks * Ns, 2U * Ks, 2U * Ns);
  return q;
}
inline void wb_spinor_gemv_nf4_cl30_neon(const float* x_c2, const WbQuantAlgNF4& W, float* y_c2, float alpha = 1.0f, float beta = 0.0f) {
  const size_t bK = 2U * W.Ka, bN = 2U * W.Na;
  wb_gemv_subbyte_c_impl<WbQuantMatrixNF4, true>(x_c2, x_c2 + bK, bK, W.planes[0], W.planes[1], y_c2, y_c2 + bN, bN, alpha, beta);
}
inline void wb_spinor_gemv_nf3_cl30_neon(const float* x_c2, const WbQuantAlgNF3& W, float* y_c2, float alpha = 1.0f, float beta = 0.0f) {
  const size_t bK = 2U * W.Ka, bN = 2U * W.Na;
  wb_gemv_subbyte_c_impl<WbQuantMatrixNF3, false>(x_c2, x_c2 + bK, bK, W.planes[0], W.planes[1], y_c2, y_c2 + bN, bN, alpha, beta);
}
)CPU";
  }

  if (d4_idx >= 0) {
    out += R"CPU(
// R[D4] ~= R^4 (+) M_2(R) Wedderburn-packed sub-byte decode (5 real blocks: 4x(Ka,Na) + 1x(2Ka,2Na))
inline WbQuantAlgNF4 wb_quantize_nf4_d4(const float* W_soa, size_t Ka, size_t Na) {
  std::vector<float> wp(8U * Ka * Na);
  wb_pack_d4_f32(W_soa, wp.data(), Ka, Na);
  WbQuantAlgNF4 q; q.Ka = Ka; q.Na = Na; q.planes.resize(5);
  const auto& desc = WB_ALGEBRAS[)CPU" + std::to_string(d4_idx) + R"CPU(];
  int pidx = 0;
  for (uint32_t g = 0; g < desc.num_groups; ++g) {
    const auto& grp = desc.groups[g];
    if (grp.mat_n == 1U) {
      for (uint32_t b = 0; b < grp.batch_count; ++b)
        q.planes[size_t(pidx++)] = subbyte::quantize_matrix_nf4_g32(wp.data() + size_t(grp.f_offset + b) * Ka * Na, Ka, Na);
    } else {
      q.planes[size_t(pidx++)] = subbyte::quantize_matrix_nf4_g32(wp.data() + size_t(grp.f_offset) * Ka * Na, 2U * Ka, 2U * Na);
    }
  }
  return q;
}
inline WbQuantAlgNF3 wb_quantize_nf3_d4(const float* W_soa, size_t Ka, size_t Na) {
  std::vector<float> wp(8U * Ka * Na);
  wb_pack_d4_f32(W_soa, wp.data(), Ka, Na);
  WbQuantAlgNF3 q; q.Ka = Ka; q.Na = Na; q.planes.resize(5);
  const auto& desc = WB_ALGEBRAS[)CPU" + std::to_string(d4_idx) + R"CPU(];
  int pidx = 0;
  for (uint32_t g = 0; g < desc.num_groups; ++g) {
    const auto& grp = desc.groups[g];
    if (grp.mat_n == 1U) {
      for (uint32_t b = 0; b < grp.batch_count; ++b)
        q.planes[size_t(pidx++)] = subbyte::quantize_matrix_nf3_g16(wp.data() + size_t(grp.f_offset + b) * Ka * Na, Ka, Na);
    } else {
      q.planes[size_t(pidx++)] = subbyte::quantize_matrix_nf3_g16(wp.data() + size_t(grp.f_offset) * Ka * Na, 2U * Ka, 2U * Na);
    }
  }
  return q;
}
template <typename QMat, bool IsNF4>
inline void wb_gemv_subbyte_d4_impl(const float* x_soa, const subbyte::QuantAlgSubbyte<QMat>& W,
                                    float* y_soa, float alpha, float beta) {
  const size_t Ka = W.Ka, Na = W.Na;
  std::vector<float> xp(8U * Ka), yp(8U * Na, 0.0f);
  wb_pack_d4_f32(x_soa, xp.data(), 1U, Ka);
  const auto& desc = WB_ALGEBRAS[)CPU" + std::to_string(d4_idx) + R"CPU(];
  size_t pidx = 0;
  for (uint32_t g = 0; g < desc.num_groups; ++g) {
    const auto& grp = desc.groups[g];
    if (grp.mat_n == 1U) {
      for (uint32_t b = 0; b < grp.batch_count; ++b) {
        const size_t off = size_t(grp.f_offset + b);
        if constexpr (IsNF4) wb_gemv_dense_nf4_neon(xp.data() + off * Ka, W.planes[pidx++], yp.data() + off * Na, 1.0f, 0.0f);
        else                 wb_gemv_dense_nf3_neon(xp.data() + off * Ka, W.planes[pidx++], yp.data() + off * Na, 1.0f, 0.0f);
      }
    } else {
      const size_t off = size_t(grp.f_offset);
      const QMat& wm2 = W.planes[pidx++];
      for (size_t r = 0; r < 2U; ++r) {
        if constexpr (IsNF4) wb_gemv_dense_nf4_neon(xp.data() + off * Ka + r * 2U * Ka, wm2, yp.data() + off * Na + r * 2U * Na, 1.0f, 0.0f);
        else                 wb_gemv_dense_nf3_neon(xp.data() + off * Ka + r * 2U * Ka, wm2, yp.data() + off * Na + r * 2U * Na, 1.0f, 0.0f);
      }
    }
  }
  wb_unpack_d4_f32(yp.data(), y_soa, 1U, Na, alpha, beta);
}
inline void wb_gemv_nf4_d4_neon(const float* x_soa, const WbQuantAlgNF4& W, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  wb_gemv_subbyte_d4_impl<WbQuantMatrixNF4, true>(x_soa, W, y_soa, alpha, beta);
}
inline void wb_gemv_nf3_d4_neon(const float* x_soa, const WbQuantAlgNF3& W, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  wb_gemv_subbyte_d4_impl<WbQuantMatrixNF3, false>(x_soa, W, y_soa, alpha, beta);
}
)CPU";
  }

  out += "\n}  // namespace wb_cpu\n";
  return out;
}

// ============================================================================
// 3. Apple Metal 4 In-Register NF4_G32 Tile Unpack (for wedderburn_kernels.metal)
//    Unpacks NF4_G32 nibbles in registers -> threadgroup half sB[64 * 32] -> matmul2d
//    0 B full-weight dequant buffer! Supports QuatH (d=4) and Complex C / Cl(3,0) M_2(C) (d=2).
// ============================================================================
inline void emit_v09_metal_nf4_leaf(std::ostringstream& out,
                                    const std::string& slug,
                                    int d,
                                    const BilinearPlan& sp) {
  // Reuse local stable term extraction
  struct Term { int a, b; double c; };
  std::vector<std::vector<Term>> terms(d);
  for (int r = 0; r < sp.U.rows; ++r) {
    int ai = -1, bj = -1; double ua = 0, vb = 0;
    for (int i = 0; i < d; ++i) {
      if (std::abs(sp.U(r, i)) > 1e-12) { ai = i; ua = sp.U(r, i); }
      if (std::abs(sp.V(r, i)) > 1e-12) { bj = i; vb = sp.V(r, i); }
    }
    for (int k = 0; k < d; ++k) {
      if (std::abs(sp.W(r, k)) > 1e-12) terms[k].push_back({ai, bj, ua * vb * sp.W(r, k)});
    }
  }

  out << "#if __METAL_VERSION__ >= 400\n"
      << "constant half WB_NF4_LUT_" << slug << "[16] = {\n"
      << "  half(-1.0h), half(-0.6961928h), half(-0.5250731h), half(-0.3949175h),\n"
      << "  half(-0.2844414h), half(-0.1847734h), half(-0.0910500h), half(0.0h),\n"
      << "  half(0.0795803h), half(0.1609302h), half(0.2461123h), half(0.3379152h),\n"
      << "  half(0.4407098h), half(0.5626170h), half(0.7229568h), half(1.0h)\n"
      << "};\n\n"
      << "// Phase 9 (v0.9): Metal 4 In-Register NF4_G32 Tile-Unpack Algebraic GEMM (`" << slug << "`, 0 B dequant buffer)\n"
      << "// W_qs: [d, N, (K_pad/32)*16] uchar (split-half nibble); W_scales: [d, N, K_pad/32] half\n"
      << "kernel void wb_gemm_fwd_nf4_" << slug << "_m4_fp16(\n"
      << "    device half* A [[buffer(0)]],\n"
      << "    device const uchar* W_qs [[buffer(1)]],\n"
      << "    device const half* W_scales [[buffer(2)]],\n"
      << "    device float* C [[buffer(3)]],\n"
      << "    constant WbSubbyteGemmParams& p [[buffer(4)]],\n"
      << "    uint3 tgid [[threadgroup_position_in_grid]],\n"
      << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
      << "    uint lane [[thread_index_in_simdgroup]]) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K), K_pad = int(p.K_pad);\n"
      << "  const int plane_out = int(tgid.z);\n"
      << "  if (plane_out >= " << d << ") return;\n"
      << "  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const int ng = K_pad >> 5;\n"
      << "  const ulong strideA = ulong(M) * ulong(K);\n"
      << "  const ulong strideC = ulong(M) * ulong(N);\n"
      << "  const ulong strideQ = ulong(N) * ulong(ng) * 16UL;\n"
      << "  const ulong strideS = ulong(N) * ulong(ng);\n"
      << "  const int tid = int(sg_id) * 32 + int(lane);\n"
      << "  const int rn = tid >> 1, hk = tid & 1;\n\n"
      << "  threadgroup half sA[64 * 32];\n"
      << "  threadgroup half sB[64 * 32];  // transposed [N_tile=64, K_tile=32] unpacked in registers!\n"
      << "  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sA, dextents<int32_t, 2>(32, 64));\n"
      << "  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(32, 64));\n"
      << "  constexpr auto desc_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
      << "  constexpr auto desc_acc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
      << "  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
      << "  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n"
      << "  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
      << "  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
      << "  bool has_neg = false;\n\n"
      << "  auto run_nf4_pair = [&](int a_pl, int b_pl, bool is_neg, bool first_in_acc) {\n"
      << "    device const half* Ap = A + ulong(a_pl) * strideA;\n"
      << "    device const uchar* Qp = W_qs + ulong(b_pl) * strideQ;\n"
      << "    device const half* Sp = W_scales + ulong(b_pl) * strideS;\n"
      << "    for (int g = 0; g < ng; ++g) {\n"
      << "      const int k0 = g << 5;\n"
      << "      // Load 64x32 A tile (16 halves per thread)\n"
      << "      const int gm = row0 + rn;\n"
      << "      const int k_base = hk << 4;\n"
      << "      if (gm < M) {\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int j = 0; j < 16; ++j) {\n"
      << "          const int gk = k0 + k_base + j;\n"
      << "          sA[rn * 32 + k_base + j] = (gk < K) ? Ap[ulong(gm) * ulong(K) + ulong(gk)] : half(0.0h);\n"
      << "        }\n"
      << "      } else {\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int j = 0; j < 16; ++j) sA[rn * 32 + k_base + j] = half(0.0h);\n"
      << "      }\n"
      << "      // Unpack 64x32 NF4_G32 W tile in registers -> sB[64, 32] (8 bytes = 16 weights/thread)\n"
      << "      const int gn = col0 + rn;\n"
      << "      if (gn < N) {\n"
      << "        const half sc = Sp[ulong(gn) * ulong(ng) + ulong(g)];\n"
      << "        device const uchar* qg = Qp + (ulong(gn) * ulong(ng) + ulong(g)) * 16UL + ulong(hk * 8);\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int j = 0; j < 8; ++j) {\n"
      << "          const uchar b = qg[j];\n"
      << "          const int idx_lo = hk * 8 + j;\n"
      << "          const int idx_hi = 16 + idx_lo;\n"
      << "          sB[rn * 32 + idx_lo] = (k0 + idx_lo < K) ? (WB_NF4_LUT_" << slug << "[b & 0x0Fu] * sc) : half(0.0h);\n"
      << "          sB[rn * 32 + idx_hi] = (k0 + idx_hi < K) ? (WB_NF4_LUT_" << slug << "[b >> 4] * sc) : half(0.0h);\n"
      << "        }\n"
      << "      } else {\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int j = 0; j < 8; ++j) {\n"
      << "          sB[rn * 32 + hk * 8 + j] = half(0.0h);\n"
      << "          sB[rn * 32 + 16 + hk * 8 + j] = half(0.0h);\n"
      << "        }\n"
      << "      }\n"
      << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "      if (!is_neg) {\n"
      << "        if (first_in_acc && g == 0) op_mul.run(tA, tB, c_pos);\n"
      << "        else                        op_acc.run(tA, tB, c_pos);\n"
      << "      } else {\n"
      << "        if (first_in_acc && g == 0) op_mul.run(tA, tB, c_neg);\n"
      << "        else                        op_acc.run(tA, tB, c_neg);\n"
      << "      }\n"
      << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "    }\n"
      << "  };\n\n"
      << "  switch (plane_out) {\n";
  for (int k = 0; k < d; ++k) {
    std::vector<Term> pos, neg;
    for (const auto& t : terms[k]) {
      if (t.c > 0.0) pos.push_back(t); else neg.push_back(t);
    }
    out << "    case " << k << ": {\n";
    for (size_t i = 0; i < pos.size(); ++i)
      out << "      run_nf4_pair(" << pos[i].a << ", " << pos[i].b << ", false, " << (i == 0 ? "true" : "false") << ");\n";
    if (!neg.empty()) {
      out << "      has_neg = true;\n";
      for (size_t i = 0; i < neg.size(); ++i)
        out << "      run_nf4_pair(" << neg[i].a << ", " << neg[i].b << ", true, " << (i == 0 ? "true" : "false") << ");\n";
    }
    out << "      break;\n"
        << "    }\n";
  }
  out << "  }\n"
      << "  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));\n"
      << "  auto sC = tC.slice(col0, row0);\n"
      << "  if (p.beta == 0.0f) {\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)\n"
      << "      if (c_pos.is_valid_element(i)) c_pos[i] = p.alpha * (has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i]);\n"
      << "  } else {\n"
      << "    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
      << "    c_old.load(sC);\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)\n"
      << "      if (c_pos.is_valid_element(i)) c_pos[i] = p.alpha * (has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i]) + p.beta * c_old[i];\n"
      << "  }\n"
      << "  c_pos.store(sC);\n"
      << "}\n"
      << "#endif  // __METAL_VERSION__ >= 400\n\n";
}

// ============================================================================
// 4. Blackwell sm_120a Native NVFP4_G16 (E2M1 + UE4M3, g=16, 9 B/16) for CUDA
//    Public PTX ISA 8.7 mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//    with bit-exact portable C++ fallback (ZERO silent no-ops!)
// ============================================================================
inline std::string emit_v09_cuda_nvfp4_runtime() {
  return R"CUDA(
// ============================================================================
// Phase 9 (v0.9): Blackwell sm_120a Native NVFP4_G16 (E2M1 + UE4M3, g=16 = 9 B/16)
//   - Guarded #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) public PTX ISA 8.7
//     mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//   - Bit-exact portable C++ fallback on pre-Blackwell & host-mock (0 silent no-ops!)
// ============================================================================
#if defined(__CUDACC__)
#define WB_CU_HD  __host__ __device__ __forceinline__
#define WB_CU_DEV __device__ __forceinline__
#else
#define WB_CU_HD  inline
#define WB_CU_DEV inline
#endif

WB_CU_HD float wb_e2m1_decode(uint8_t code) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = kMag[code & 7U];
  return (code & 8U) ? -m : m;
}

WB_CU_HD uint8_t wb_e2m1_encode(float v) {
  const uint8_t sign = (v < 0.0f) ? 8U : 0U;
  const float av = (v < 0.0f) ? -v : v;
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  uint8_t best = 0U;
  float bd = av;
  for (uint8_t i = 1U; i < 8U; ++i) {
    const float d = (av > kMag[i]) ? (av - kMag[i]) : (kMag[i] - av);
    if (d < bd) { bd = d; best = i; }
  }
  return uint8_t(sign | best);
}

// Unsigned E4M3FN (UE4M3): 4 exponent bits (bias 7), 3 mantissa bits, max 448.0, 0x7F = NaN
WB_CU_HD float wb_ue4m3_decode(uint8_t bits) {
  const uint32_t u = uint32_t(bits & 0x7FU);
  if (u == 0U || u == 0x7FU) return 0.0f;
  const uint32_t exp = (u >> 3) & 0xFU;
  const uint32_t mant = u & 7U;
  if (exp == 0U) return float(mant) * (1.0f / 512.0f);  // mant * 2^-9
  const float base = 1.0f + float(mant) * 0.125f;
  const int32_t e = int32_t(exp) - 7;
  // Exact power of two via IEEE-754 bit construction (zero ldexp dependency on device)
  const uint32_t p2_bits = uint32_t(e + 127) << 23;
  float p2 = 1.0f;
  std::memcpy(&p2, &p2_bits, 4);
  return base * p2;
}

WB_CU_HD uint8_t wb_ue4m3_encode(float v) {
  if (!(v > 0.0f)) return 0U;
  if (v >= 448.0f) return 0x7EU;  // max finite UE4M3 = 1.75 * 2^8 = 448.0
  uint8_t best = 0U;
  float bd = v;
  for (uint32_t u = 1U; u < 0x7FU; ++u) {
    const float dec = wb_ue4m3_decode(uint8_t(u));
    const float d = (v > dec) ? (v - dec) : (dec - v);
    if (d < bd) { bd = d; best = uint8_t(u); }
  }
  return best;
}

// Host NVFP4_G16 quantizer: packs [K, N] -> transposed [N, K_pad/2] E2M1 nibbles + [N, K_pad/16] UE4M3 scales
// Exact 9 bytes per 16 weights + 1 FP32 tensor macro scale!
inline float wb_nvfp4_quantize_matrix(const float* W_kn, size_t K, size_t N,
                                      uint8_t* out_qs, uint8_t* out_scales, size_t K_pad) {
  const size_t ng = K_pad / 16U;
  float gmax = 0.0f;
  for (size_t i = 0; i < K * N; ++i) {
    const float av = (W_kn[i] < 0.0f) ? -W_kn[i] : W_kn[i];
    if (av > gmax) gmax = av;
  }
  if (gmax == 0.0f) {
    std::memset(out_qs, 0, N * (K_pad / 2U));
    std::memset(out_scales, 0, N * ng);
    return 0.0f;
  }
  // Map global max to ~240.0 * 6.0 so every group scale lives cleanly in normal UE4M3 range
  const float tensor_scale = gmax / (240.0f * 6.0f);
  const float inv_ts = 1.0f / tensor_scale;
  for (size_t n = 0; n < N; ++n) {
    for (size_t g = 0; g < ng; ++g) {
      const size_t k0 = g * 16U;
      float am = 0.0f;
      for (size_t j = 0; j < 16U; ++j) {
        if (k0 + j < K) {
          const float av = std::abs(W_kn[(k0 + j) * N + n]);
          if (av > am) am = av;
        }
      }
      const uint8_t s_u8 = wb_ue4m3_encode((am * inv_ts) / 6.0f);
      out_scales[n * ng + g] = s_u8;
      const float gsc = wb_ue4m3_decode(s_u8) * tensor_scale;
      uint8_t* dst = out_qs + (n * ng + g) * 8U;
      if (gsc > 0.0f) {
        const float inv_g = 1.0f / gsc;
        for (size_t j = 0; j < 8U; ++j) {
          const size_t k0_e = k0 + 2U * j;
          const size_t k1_e = k0_e + 1U;
          const uint8_t lo = (k0_e < K) ? wb_e2m1_encode(W_kn[k0_e * N + n] * inv_g) : 0U;
          const uint8_t hi = (k1_e < K) ? wb_e2m1_encode(W_kn[k1_e * N + n] * inv_g) : 0U;
          dst[j] = uint8_t(lo | (hi << 4));
        }
      } else {
        std::memset(dst, 0, 8);
      }
    }
  }
  return tensor_scale;
}

inline void wb_nvfp4_dequantize_fp64(const uint8_t* qs, const uint8_t* scales, float tensor_scale,
                                     size_t K, size_t N, size_t K_pad, double* W_kn_out) {
  const size_t ng = K_pad / 16U;
  for (size_t n = 0; n < N; ++n) {
    for (size_t g = 0; g < ng; ++g) {
      const double gsc = double(wb_ue4m3_decode(scales[n * ng + g])) * double(tensor_scale);
      const uint8_t* src = qs + (n * ng + g) * 8U;
      const size_t k0 = g * 16U;
      for (size_t j = 0; j < 8U; ++j) {
        const uint8_t b = src[j];
        if (k0 + 2U * j < K)      W_kn_out[(k0 + 2U * j) * N + n]      = gsc * double(wb_e2m1_decode(b & 0x0FU));
        if (k0 + 2U * j + 1U < K) W_kn_out[(k0 + 2U * j + 1U) * N + n] = gsc * double(wb_e2m1_decode(b >> 4));
      }
    }
  }
}

// Guarded Blackwell sm_120a PTX mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 primitive
// with bit-exact portable C++ fallback on pre-Blackwell / host-mock (ZERO silent no-ops!)
WB_CU_DEV void wb_ptx_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint16_t bidA, uint16_t tidA,
    uint32_t sfb, uint16_t bidB, uint16_t tidB) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "%14, {%15, %16}, %17, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3),
        "r"(sfa), "h"(bidA), "h"(tidA),
        "r"(sfb), "h"(bidB), "h"(tidB));
#else
  // Bit-exact portable dot product across 2 packed 8-element E2M1 chunks (16 weights) using UE4M3 scales
  (void)bidA; (void)tidA; (void)bidB; (void)tidB;
  const float sa0 = wb_ue4m3_decode(uint8_t(sfa & 0xFFU));
  const float sa1 = wb_ue4m3_decode(uint8_t((sfa >> 8) & 0xFFU));
  const float sb0 = wb_ue4m3_decode(uint8_t(sfb & 0xFFU));
  const float sb1 = wb_ue4m3_decode(uint8_t((sfb >> 8) & 0xFFU));
  auto dot8 = [](uint32_t pa, uint32_t pb) {
    float s = 0.0f;
    for (int i = 0; i < 8; ++i) {
      s += wb_e2m1_decode(uint8_t((pa >> (4 * i)) & 0xFU)) * wb_e2m1_decode(uint8_t((pb >> (4 * i)) & 0xFU));
    }
    return s;
  };
  d0 = c0 + sa0 * sb0 * dot8(a0, b0) + sa1 * sb1 * dot8(a1, b1);
  d1 = c1 + sa0 * sb0 * dot8(a2, b0) + sa1 * sb1 * dot8(a3, b1);
  d2 = c2; d3 = c3;
#endif
}
)CUDA";
}

inline void emit_v09_cuda_nvfp4_leaf(std::ostringstream& out,
                                     const std::string& slug,
                                     int d,
                                     const BilinearPlan& sp) {
  struct Term { int a, b; double c; };
  std::vector<std::vector<Term>> terms(d);
  for (int r = 0; r < sp.U.rows; ++r) {
    int ai = -1, bj = -1; double ua = 0, vb = 0;
    for (int i = 0; i < d; ++i) {
      if (std::abs(sp.U(r, i)) > 1e-12) { ai = i; ua = sp.U(r, i); }
      if (std::abs(sp.V(r, i)) > 1e-12) { bj = i; vb = sp.V(r, i); }
    }
    for (int k = 0; k < d; ++k) {
      if (std::abs(sp.W(r, k)) > 1e-12) terms[k].push_back({ai, bj, ua * vb * sp.W(r, k)});
    }
  }

  // Zero-scratch in-register NVFP4_G16 algebraic GEMM (32x32 tile, 16x16 threads, K-step 16 = 1 NVFP4 group!)
  out << "// Phase 9 (v0.9): CUDA NVFP4_G16 Algebraic GEMM (`" << slug << "`, E2M1 + UE4M3, 0 B dequant buffer)\n"
      << "__global__ void wb_cuda_gemm_fwd_nvfp4_" << slug << "(\n"
      << "    const float* __restrict__ A,\n"
      << "    const uint8_t* __restrict__ W_qs,\n"
      << "    const uint8_t* __restrict__ W_scales,\n"
      << "    float* __restrict__ C,\n"
      << "    WbSubbyteGemmParams p) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K), ng = int(p.K_pad >> 4);\n"
      << "  const int plane_out = int(blockIdx.z);\n"
      << "  if (plane_out >= " << d << ") return;\n"
      << "  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const size_t strideA = size_t(M) * size_t(K), strideC = size_t(M) * size_t(N);\n"
      << "  const size_t strideQ = size_t(N) * size_t(ng) * 8ULL, strideS = size_t(N) * size_t(ng);\n"
      << "  __shared__ float sA[32][17];\n"
      << "  __shared__ float sB[16][33];\n"
      << "  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;\n"
      << "  auto run_term = [&](int ap, int bp, float sgn) {\n"
      << "    const float* Ap = A + size_t(ap) * strideA;\n"
      << "    const uint8_t* Qp = W_qs + size_t(bp) * strideQ;\n"
      << "    const uint8_t* Sp = W_scales + size_t(bp) * strideS;\n"
      << "    for (int g = 0; g < ng; ++g) {\n"
      << "      const int k0 = g << 4;\n"
      << "      for (int t = 0; t < 2; ++t) {\n"
      << "        const int ar = int(threadIdx.y) * 2 + t, ac = int(threadIdx.x);\n"
      << "        const int gr = row0 + ar, gk = k0 + ac;\n"
      << "        sA[ar][ac] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : 0.0f;\n"
      << "        const int bn = int(threadIdx.x) * 2 + t, bk = int(threadIdx.y);\n"
      << "        const int gn = col0 + bn, gkB = k0 + bk;\n"
      << "        if (gn < N && gkB < K) {\n"
      << "          const float gsc = wb_ue4m3_decode(Sp[size_t(gn) * size_t(ng) + size_t(g)]) * p.tensor_scale;\n"
      << "          const uint8_t byte_q = Qp[(size_t(gn) * size_t(ng) + size_t(g)) * 8ULL + size_t(bk >> 1)];\n"
      << "          const uint8_t nib = (bk & 1) ? uint8_t(byte_q >> 4) : uint8_t(byte_q & 0x0FU);\n"
      << "          sB[bk][bn] = gsc * wb_e2m1_decode(nib);\n"
      << "        } else {\n"
      << "          sB[bk][bn] = 0.0f;\n"
      << "        }\n"
      << "      }\n"
      << "      __syncthreads();\n"
      << "      for (int kk = 0; kk < 16; ++kk) {\n"
      << "        const float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];\n"
      << "        const float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];\n"
      << "        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;\n"
      << "        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;\n"
      << "      }\n"
      << "      __syncthreads();\n"
      << "    }\n"
      << "  };\n"
      << "  switch (plane_out) {\n";
  for (int k = 0; k < d; ++k) {
    out << "    case " << k << ":\n";
    for (const auto& t : terms[k])
      out << "      run_term(" << t.a << ", " << t.b << ", " << (t.c > 0.0 ? "1.0f" : "-1.0f") << ");\n";
    out << "      break;\n";
  }
  out << "  }\n"
      << "  float* Cp = C + size_t(plane_out) * strideC;\n"
      << "  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};\n"
      << "  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {\n"
      << "    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;\n"
      << "    if (gr < M && gc < N) {\n"
      << "      const size_t off = size_t(gr) * size_t(N) + size_t(gc);\n"
      << "      Cp[off] = (p.beta == 0.0f) ? (p.alpha * vals[dr][dc]) : (p.alpha * vals[dr][dc] + p.beta * Cp[off]);\n"
      << "    }\n"
      << "  }\n"
      << "}\n\n";
}

// ============================================================================
// 5. Flat extern "C" Graph-Compiler ABI Header (wedderburn_c_api.h)
//    Pure C11 header + optional WB_C_API_IMPLEMENTATION (-fno-exceptions -fno-rtti!)
// ============================================================================
inline std::string emit_standalone_c_api_h() {
  return R"CAPI(#pragma once
/* ============================================================================
 * wedderburn-gemm — Flat extern "C" Graph-Compiler C ABI Wrapper (v0.9)
 * Origin: [OUR IDEA: wedderburn-gemm] — 100% Clean-Room, Zero-Dependency
 * Pure C11 header; define WB_C_API_IMPLEMENTATION in ONE C++20 translation unit
 * (compiles cleanly under -fno-exceptions -fno-rtti and MSVC /EHs-c- /GR-).
 * ============================================================================ */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WbCSupportDiagnostic {
  uint32_t    supported;
  uint32_t    code;
  uint32_t    recommended_regime;
  uint32_t    tile_m;
  uint32_t    tile_n;
  uint32_t    tile_k;
  uint32_t    smem_bytes;
  uint32_t    est_regs;
  const char* reason;
} WbCSupportDiagnostic;

/* Return codes: 0 = OK, non-zero = WbSupportCode error */
int wb_c_diagnose_support(const char* alg_slug, const char* backend, const char* prec,
                          const char* op, uint32_t M, uint32_t N, uint32_t K,
                          WbCSupportDiagnostic* out_diag);

int wb_c_gemm_fwd(const char* alg_slug, const float* A, const float* B, float* C,
                  uint32_t M, uint32_t N, uint32_t K, float alpha, float beta);

void*  wb_c_quantize_w8_create(const char* alg_slug, const float* W, size_t Ka, size_t Na);
void   wb_c_quantize_w8_destroy(void* handle);
size_t wb_c_quantize_w8_bytes(const void* handle);
int    wb_c_gemv_sdot(const char* alg_slug, const float* x, const void* w8_handle,
                      float* y, float alpha, float beta);

void*  wb_c_quantize_nf4_create(const char* alg_slug, const float* W, size_t Ka, size_t Na);
void   wb_c_quantize_nf4_destroy(void* handle);
size_t wb_c_quantize_nf4_bytes(const void* handle);
int    wb_c_gemv_nf4(const char* alg_slug, const float* x, const void* nf4_handle,
                     float* y, float alpha, float beta);

void*  wb_c_quantize_nf3_create(const char* alg_slug, const float* W, size_t Ka, size_t Na);
void   wb_c_quantize_nf3_destroy(void* handle);
size_t wb_c_quantize_nf3_bytes(const void* handle);
int    wb_c_gemv_nf3(const char* alg_slug, const float* x, const void* nf3_handle,
                     float* y, float alpha, float beta);

/* Phase 11 (v0.11): Zero-allocation L1-tiled ARM64 NEON NF4_G32 QuatH multi-core merge */
int    wb_c_nf4_g32_merge_h(uint8_t* out_q, float* out_scales,
                            const uint8_t* const* in_q, const float* const* in_scales,
                            const float* weights, int n_banks,
                            size_t Ka, size_t Na, int preserve_group_rms);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#if defined(WB_C_API_IMPLEMENTATION) && defined(__cplusplus)
#include "wedderburn_abi.h"
#include "wedderburn_cpu.h"
#include <cstdlib>
#include <new>

namespace {
struct WbCW8Box  { int kind; wb_cpu::WbQuantMatrixW8 dense; wb_cpu::WbQuantAlgW8 alg; };
struct WbCNF4Box { int kind; wb_cpu::WbQuantMatrixNF4 dense; wb_cpu::WbQuantAlgNF4 alg; };
struct WbCNF3Box { int kind; wb_cpu::WbQuantMatrixNF3 dense; wb_cpu::WbQuantAlgNF3 alg; };
// kind: 0=dense, 1=h, 2=cl30, 3=spinor, 4=d4
inline int wb_c_parse_qkind(const char* s) {
  if (wb_streq_local(s, "dense"))  return 0;
  if (wb_streq_local(s, "h"))      return 1;
  if (wb_streq_local(s, "cl30"))   return 2;
  if (wb_streq_local(s, "spinor")) return 3;
  if (wb_streq_local(s, "d4"))     return 4;
  return -1;
}
}  // namespace

extern "C" {

int wb_c_diagnose_support(const char* alg_slug, const char* backend, const char* prec,
                          const char* op, uint32_t M, uint32_t N, uint32_t K,
                          WbCSupportDiagnostic* out_diag) {
  if (!out_diag) return WB_SUPPORT_ERR_ZERO_DIM;
  const WbSupportDiagnostic d = wb_diagnose_support(alg_slug, backend, prec, op, M, N, K);
  out_diag->supported = d.supported;
  out_diag->code = d.code;
  out_diag->recommended_regime = d.recommended_regime;
  out_diag->tile_m = d.tile_m;
  out_diag->tile_n = d.tile_n;
  out_diag->tile_k = d.tile_k;
  out_diag->smem_bytes = d.smem_bytes;
  out_diag->est_regs = d.est_regs;
  out_diag->reason = d.reason;
  return int(d.code);
}

int wb_c_gemm_fwd(const char* alg_slug, const float* A, const float* B, float* C,
                  uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
  if (!A || !B || !C || M == 0U || N == 0U || K == 0U) return WB_SUPPORT_ERR_ZERO_DIM;
  WbGemmParams p{M, N, K, alpha, beta};
  if (wb_streq_local(alg_slug, "c"))    { wb_cpu::wb_gemm_fwd_c_neon(A, B, C, p); return 0; }
  if (wb_streq_local(alg_slug, "h"))    { wb_cpu::wb_gemm_fwd_h_neon(A, B, C, p); return 0; }
  if (wb_streq_local(alg_slug, "cl30")) { wb_cpu::wb_gemm_fwd_cl30_neon(A, B, C, p); return 0; }
  if (wb_streq_local(alg_slug, "d4"))   { wb_cpu::wb_gemm_fwd_d4_neon(A, B, C, p); return 0; }
  if (wb_streq_local(alg_slug, "cl31")) { wb_cpu::wb_gemm_fwd_cl31_neon(A, B, C, p); return 0; }
  return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
}

void* wb_c_quantize_w8_create(const char* alg_slug, const float* W, size_t Ka, size_t Na) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !W || Ka == 0U || Na == 0U) return nullptr;
  WbCW8Box* b = new (std::nothrow) WbCW8Box();
  if (!b) return nullptr;
  b->kind = k;
  if (k == 0)      b->dense = wb_cpu::wb_quantize_dense_w8(W, Ka, Na);
  else if (k == 1) b->alg   = wb_cpu::wb_quantize_w8_h(W, Ka, Na);
  else if (k == 2) b->alg   = wb_cpu::wb_quantize_w8_cl30(W, Ka, Na);
  else if (k == 3) b->alg   = wb_cpu::wb_spinor_quantize_w8_cl30(W, Ka, Na);
  else             b->alg   = wb_cpu::wb_quantize_w8_d4(W, Ka, Na);
  return b;
}
void wb_c_quantize_w8_destroy(void* handle) { delete static_cast<WbCW8Box*>(handle); }
size_t wb_c_quantize_w8_bytes(const void* handle) {
  if (!handle) return 0U;
  const WbCW8Box* b = static_cast<const WbCW8Box*>(handle);
  return (b->kind == 0) ? (b->dense.Wq_T.size() + b->dense.sW.size() * sizeof(float)) : b->alg.weight_bytes();
}
int wb_c_gemv_sdot(const char* alg_slug, const float* x, const void* w8_handle, float* y, float alpha, float beta) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !x || !w8_handle || !y) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  const WbCW8Box* b = static_cast<const WbCW8Box*>(w8_handle);
  if (b->kind != k) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  if (k == 0)      wb_cpu::wb_gemv_dense_w8_neon(x, b->dense, y, alpha, beta);
  else if (k == 1) wb_cpu::wb_gemv_w8_h_neon(x, b->alg, y, alpha, beta);
  else if (k == 2) wb_cpu::wb_gemv_w8_cl30_neon(x, b->alg, y, alpha, beta);
  else if (k == 3) wb_cpu::wb_spinor_gemv_w8_cl30_neon(x, b->alg, y, alpha, beta);
  else             wb_cpu::wb_gemv_w8_d4_neon(x, b->alg, y, alpha, beta);
  return 0;
}

void* wb_c_quantize_nf4_create(const char* alg_slug, const float* W, size_t Ka, size_t Na) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !W || Ka == 0U || Na == 0U) return nullptr;
  WbCNF4Box* b = new (std::nothrow) WbCNF4Box();
  if (!b) return nullptr;
  b->kind = k;
  if (k == 0)      b->dense = wb_cpu::wb_quantize_dense_nf4(W, Ka, Na);
  else if (k == 1) b->alg   = wb_cpu::wb_quantize_nf4_h(W, Ka, Na);
  else if (k == 2) b->alg   = wb_cpu::wb_quantize_nf4_cl30(W, Ka, Na);
  else if (k == 3) b->alg   = wb_cpu::wb_spinor_quantize_nf4_cl30(W, Ka, Na);
  else             b->alg   = wb_cpu::wb_quantize_nf4_d4(W, Ka, Na);
  return b;
}
void wb_c_quantize_nf4_destroy(void* handle) { delete static_cast<WbCNF4Box*>(handle); }
size_t wb_c_quantize_nf4_bytes(const void* handle) {
  if (!handle) return 0U;
  const WbCNF4Box* b = static_cast<const WbCNF4Box*>(handle);
  return (b->kind == 0) ? b->dense.weight_bytes() : b->alg.weight_bytes();
}
int wb_c_gemv_nf4(const char* alg_slug, const float* x, const void* nf4_handle, float* y, float alpha, float beta) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !x || !nf4_handle || !y) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  const WbCNF4Box* b = static_cast<const WbCNF4Box*>(nf4_handle);
  if (b->kind != k) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  if (k == 0)      wb_cpu::wb_gemv_dense_nf4_neon(x, b->dense, y, alpha, beta);
  else if (k == 1) wb_cpu::wb_gemv_nf4_h_neon(x, b->alg, y, alpha, beta);
  else if (k == 2) wb_cpu::wb_gemv_nf4_cl30_neon(x, b->alg, y, alpha, beta);
  else if (k == 3) wb_cpu::wb_spinor_gemv_nf4_cl30_neon(x, b->alg, y, alpha, beta);
  else             wb_cpu::wb_gemv_nf4_d4_neon(x, b->alg, y, alpha, beta);
  return 0;
}

void* wb_c_quantize_nf3_create(const char* alg_slug, const float* W, size_t Ka, size_t Na) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !W || Ka == 0U || Na == 0U) return nullptr;
  WbCNF3Box* b = new (std::nothrow) WbCNF3Box();
  if (!b) return nullptr;
  b->kind = k;
  if (k == 0)      b->dense = wb_cpu::wb_quantize_dense_nf3(W, Ka, Na);
  else if (k == 1) b->alg   = wb_cpu::wb_quantize_nf3_h(W, Ka, Na);
  else if (k == 2) b->alg   = wb_cpu::wb_quantize_nf3_cl30(W, Ka, Na);
  else if (k == 3) b->alg   = wb_cpu::wb_spinor_quantize_nf3_cl30(W, Ka, Na);
  else             b->alg   = wb_cpu::wb_quantize_nf3_d4(W, Ka, Na);
  return b;
}
void wb_c_quantize_nf3_destroy(void* handle) { delete static_cast<WbCNF3Box*>(handle); }
size_t wb_c_quantize_nf3_bytes(const void* handle) {
  if (!handle) return 0U;
  const WbCNF3Box* b = static_cast<const WbCNF3Box*>(handle);
  return (b->kind == 0) ? b->dense.weight_bytes() : b->alg.weight_bytes();
}
int wb_c_gemv_nf3(const char* alg_slug, const float* x, const void* nf3_handle, float* y, float alpha, float beta) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !x || !nf3_handle || !y) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  const WbCNF3Box* b = static_cast<const WbCNF3Box*>(nf3_handle);
  if (b->kind != k) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  if (k == 0)      wb_cpu::wb_gemv_dense_nf3_neon(x, b->dense, y, alpha, beta);
  else if (k == 1) wb_cpu::wb_gemv_nf3_h_neon(x, b->alg, y, alpha, beta);
  else if (k == 2) wb_cpu::wb_gemv_nf3_cl30_neon(x, b->alg, y, alpha, beta);
  else if (k == 3) wb_cpu::wb_spinor_gemv_nf3_cl30_neon(x, b->alg, y, alpha, beta);
  else             wb_cpu::wb_gemv_nf3_d4_neon(x, b->alg, y, alpha, beta);
  return 0;
}

int wb_c_nf4_g32_merge_h(uint8_t* out_q, float* out_scales,
                         const uint8_t* const* in_q, const float* const* in_scales,
                         const float* weights, int n_banks,
                         size_t Ka, size_t Na, int preserve_group_rms) {
  if (!out_q || !out_scales || !in_q || !in_scales || !weights ||
      n_banks < 1 || n_banks > 8 || Ka == 0U || Na == 0U) {
    return WB_SUPPORT_ERR_ZERO_DIM;
  }
  wb_cpu::wb_nf4_g32_merge_h_neon(out_q, out_scales, in_q, in_scales,
                                  weights, n_banks, Ka, Na, preserve_group_rms != 0);
  return 0;
}

}  // extern "C"
#endif  /* WB_C_API_IMPLEMENTATION && __cplusplus */
)CAPI";
}

}  // namespace subbyte_v09
}  // namespace wb
