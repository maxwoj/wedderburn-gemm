#pragma once
// wedderburn-gemm — Phase 11 (v0.11):
//   1. In-Pack NF4_G32 & NF3_G16 STE Fake-Quant QAT inside QuatH 8M Weight Packing (Metal 4 + CUDA)
//   2. Zero-Allocation L1-Tiled ARM64 NEON NF4_G32 QuatH Multi-Core Merge Kernel
//   3. Soft Musec Diagonal Damping (+ d^2 I) Reference & Coupled Polar Express Helper
// Origin: [OUR IDEA: wedderburn-gemm] — 100% Clean-Room Implementation from Public Specs (MITNC-1.0)
//   - Matches v0.9 Dettmers NF4_G32 & Lloyd-Max NF3_G16_U8 codebooks/scales bit-for-bit
//   - Strictly -fno-exceptions -fno-rtti safe across C++20/C11/MSL/CUDA

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"

#include <cmath>
#include <sstream>
#include <string>

namespace wb {
namespace v011_ext {

// ============================================================================
// 1. Shared ABI Additions for wedderburn_abi.h & wedderburn_kernels.metal
// ============================================================================
inline std::string emit_v11_abi_structs() {
  return R"ABI(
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
)ABI";
}

inline std::string emit_v11_abi_host_helpers() {
  return R"HOST(
// Phase 11 (v0.11): Inline Dispatch Helper for In-Pack QAT QuatH 8M Weight Pack (Metal)
inline WbDispatchSpec wb_dispatch_wbpack_h_8m(uint32_t Ka, uint32_t Na, uint32_t qat_mode) {
  if (qat_mode == WB_QAT_NF3_G16) {
    // Full-column FP16 macro-scale reduction + g=16 u8 sub-scale fake-quant: 4 warps cooperate along K
    return {{wb_ceil_div(Na, 32U), 1U, 1U}, {32U, 4U, 1U}, false};
  }
  // qat_mode == 0 (off) or 1 (NF4_G32): 1 TG per (32 cols x 32 K-rows), 100% coalesced, 0 B SMEM
  return {{wb_ceil_div(Na, 32U), wb_ceil_div(Ka, 32U), 1U}, {32U, 1U, 1U}, false};
}
)HOST";
}

// ============================================================================
// 2. CPU Extensions for wedderburn_cpu.h (Inside namespace wb_cpu)
//    - Exact FP64 QAT 8M Pack Oracle (wb_wbpack_h_8m_qat_fp64)
//    - Zero-Allocation L1-Tiled ARM64 NEON NF4_G32 QuatH Multi-Core Merge
//    - Exact FP64 HERK(+diag_shift) & Soft Musec Reference
//    Strictly -fno-exceptions -fno-rtti compatible!
// ============================================================================
inline std::string emit_v11_cpu_ext() {
  return R"CPU(
// ============================================================================
// Phase 11 (v0.11): In-Pack QAT FP64 Oracle, Zero-Alloc NEON NF4_G32 Multi-Core
// Merge Kernel, & Soft Musec FP64 Reference (Strictly -fno-exceptions -fno-rtti safe)
// ============================================================================
namespace wb_cpu {

// Exact FP32 golden oracle for wb_wbpack_h_8m_* (matches v0.9 NF4_G32 & NF3_G16_U8 bit-for-bit in FP32!)
inline void wb_wbpack_h_8m_qat_f32(const float* src_soa, float* dst_8m,
                                   size_t Ka, size_t Na, uint32_t qat_mode) {
  const size_t pl = Ka * Na;
  std::vector<float> fq(4U * pl, 0.0f);
  if (qat_mode == WB_QAT_OFF) {
    std::memcpy(fq.data(), src_soa, 4U * pl * sizeof(float));
  } else if (qat_mode == WB_QAT_NF4_G32) {
    for (int p = 0; p < 4; ++p) {
      auto qm = subbyte::quantize_matrix_nf4_g32(src_soa + size_t(p) * pl, Ka, Na);
      float* out_p = fq.data() + size_t(p) * pl;
      for (size_t n = 0; n < Na; ++n) {
        for (size_t g = 0; g < qm.n_groups; ++g) {
          const float sc = subbyte::f16_bits_to_f32(qm.scales[n * qm.n_groups + g]);
          const uint8_t* src = qm.qs.data() + (n * qm.n_groups + g) * 16U;
          const size_t k0 = g * 32U;
          for (size_t j = 0; j < 16U; ++j) {
            const uint8_t b = src[j];
            if (k0 + j < Ka)       out_p[(k0 + j) * Na + n]       = sc * subbyte::kNF4Codebook[b & 0x0FU];
            if (k0 + 16U + j < Ka) out_p[(k0 + 16U + j) * Na + n] = sc * subbyte::kNF4Codebook[b >> 4];
          }
        }
      }
    }
  } else if (qat_mode == WB_QAT_NF3_G16) {
    for (int p = 0; p < 4; ++p) {
      auto qm = subbyte::quantize_matrix_nf3_g16(src_soa + size_t(p) * pl, Ka, Na);
      float* out_p = fq.data() + size_t(p) * pl;
      for (size_t n = 0; n < Na; ++n) {
        const float msc = subbyte::f16_bits_to_f32(qm.macro_scale[n]);
        for (size_t g = 0; g < qm.n_groups; ++g) {
          const float gsc = msc * (float(qm.sub_scales[n * qm.n_groups + g]) / 255.0f);
          const uint8_t* src = qm.bits.data() + (n * qm.n_groups + g) * 6U;
          uint64_t word = 0ULL;
          for (int b = 0; b < 6; ++b) word |= (uint64_t(src[b]) << (8 * b));
          const size_t k0 = g * 16U;
          for (size_t j = 0; j < 16U; ++j) {
            if (k0 + j < Ka) {
              const uint8_t code = uint8_t((word >> (3U * j)) & 7ULL);
              out_p[(k0 + j) * Na + n] = (gsc > 0.0f) ? (gsc * subbyte::kNF3Codebook[code]) : 0.0f;
            }
          }
        }
      }
    }
  }
  for (size_t idx = 0; idx < pl; ++idx) {
    const float s0 = fq[0U * pl + idx];
    const float s1 = fq[1U * pl + idx];
    const float s2 = fq[2U * pl + idx];
    const float s3 = fq[3U * pl + idx];
    dst_8m[0U * pl + idx] =  s0 + s1;
    dst_8m[1U * pl + idx] =  s2 - s3;
    dst_8m[2U * pl + idx] =  s2 + s3;
    dst_8m[3U * pl + idx] = -s0 + s1;
    dst_8m[4U * pl + idx] =  s1 + s2;
    dst_8m[5U * pl + idx] =  s1 - s2;
    dst_8m[6U * pl + idx] =  s0 - s3;
    dst_8m[7U * pl + idx] =  s0 + s3;
  }
}

// Exact FP64 golden oracle for wb_wbpack_h_8m_* (matches v0.9 NF4_G32 & NF3_G16_U8 bit-for-bit!)
inline void wb_wbpack_h_8m_qat_fp64(const float* src_soa, double* dst_8m,
                                    size_t Ka, size_t Na, uint32_t qat_mode) {
  const size_t pl = Ka * Na;
  std::vector<double> fq(4U * pl, 0.0);
  if (qat_mode == WB_QAT_OFF) {
    for (size_t i = 0; i < 4U * pl; ++i) fq[i] = double(src_soa[i]);
  } else if (qat_mode == WB_QAT_NF4_G32) {
    for (int p = 0; p < 4; ++p) {
      auto qm = subbyte::quantize_matrix_nf4_g32(src_soa + size_t(p) * pl, Ka, Na);
      subbyte::dequantize_matrix_nf4_g32_fp64(qm, fq.data() + size_t(p) * pl);
    }
  } else if (qat_mode == WB_QAT_NF3_G16) {
    for (int p = 0; p < 4; ++p) {
      auto qm = subbyte::quantize_matrix_nf3_g16(src_soa + size_t(p) * pl, Ka, Na);
      subbyte::dequantize_matrix_nf3_g16_fp64(qm, fq.data() + size_t(p) * pl);
    }
  }
  for (size_t idx = 0; idx < pl; ++idx) {
    const double s0 = fq[0U * pl + idx];
    const double s1 = fq[1U * pl + idx];
    const double s2 = fq[2U * pl + idx];
    const double s3 = fq[3U * pl + idx];
    dst_8m[0U * pl + idx] =  s0 + s1;
    dst_8m[1U * pl + idx] =  s2 - s3;
    dst_8m[2U * pl + idx] =  s2 + s3;
    dst_8m[3U * pl + idx] = -s0 + s1;
    dst_8m[4U * pl + idx] =  s1 + s2;
    dst_8m[5U * pl + idx] =  s1 - s2;
    dst_8m[6U * pl + idx] =  s0 - s3;
    dst_8m[7U * pl + idx] =  s0 + s3;
  }
}

namespace v11_detail {

// Exact midpoint thresholds matching subbyte::nearest_nf4(v) tie-breaking bit-for-bit:
//   i != 6: v >  mid[i]  -> idx >= i + 1
//   i == 6: v >= mid[6]  -> idx >= 7  (because nearest_nf4 initializes best = 7)
inline constexpr float kNF4Mid[15] = {
    0.5f * (subbyte::kNF4Codebook[0]  + subbyte::kNF4Codebook[1]),
    0.5f * (subbyte::kNF4Codebook[1]  + subbyte::kNF4Codebook[2]),
    0.5f * (subbyte::kNF4Codebook[2]  + subbyte::kNF4Codebook[3]),
    0.5f * (subbyte::kNF4Codebook[3]  + subbyte::kNF4Codebook[4]),
    0.5f * (subbyte::kNF4Codebook[4]  + subbyte::kNF4Codebook[5]),
    0.5f * (subbyte::kNF4Codebook[5]  + subbyte::kNF4Codebook[6]),
    0.5f * (subbyte::kNF4Codebook[6]  + subbyte::kNF4Codebook[7]),
    0.5f * (subbyte::kNF4Codebook[7]  + subbyte::kNF4Codebook[8]),
    0.5f * (subbyte::kNF4Codebook[8]  + subbyte::kNF4Codebook[9]),
    0.5f * (subbyte::kNF4Codebook[9]  + subbyte::kNF4Codebook[10]),
    0.5f * (subbyte::kNF4Codebook[10] + subbyte::kNF4Codebook[11]),
    0.5f * (subbyte::kNF4Codebook[11] + subbyte::kNF4Codebook[12]),
    0.5f * (subbyte::kNF4Codebook[12] + subbyte::kNF4Codebook[13]),
    0.5f * (subbyte::kNF4Codebook[13] + subbyte::kNF4Codebook[14]),
    0.5f * (subbyte::kNF4Codebook[14] + subbyte::kNF4Codebook[15]),
};

#if WB_HAS_NEON
struct NF4BytePlaneLut {
  uint8x16_t b0, b1, b2, b3;
};

inline NF4BytePlaneLut make_nf4_byte_plane_lut() {
  alignas(16) uint8_t p0[16], p1[16], p2[16], p3[16];
  for (int i = 0; i < 16; ++i) {
    uint32_t u = 0U;
    std::memcpy(&u, &subbyte::kNF4Codebook[i], 4);
    p0[i] = uint8_t((u >>  0) & 0xFFU);
    p1[i] = uint8_t((u >>  8) & 0xFFU);
    p2[i] = uint8_t((u >> 16) & 0xFFU);
    p3[i] = uint8_t((u >> 24) & 0xFFU);
  }
  return {vld1q_u8(p0), vld1q_u8(p1), vld1q_u8(p2), vld1q_u8(p3)};
}

// Lookup 16 nibble indices [0..15] -> 4 exact IEEE-754 FP32 float32x4_t vectors (bit-exact kNF4Codebook!)
inline void nf4_lut16_to_f32x4(uint8x16_t idx, const NF4BytePlaneLut& lut,
                               float32x4_t& f0, float32x4_t& f1,
                               float32x4_t& f2, float32x4_t& f3) {
  const uint8x16_t c0 = vqtbl1q_u8(lut.b0, idx);
  const uint8x16_t c1 = vqtbl1q_u8(lut.b1, idx);
  const uint8x16_t c2 = vqtbl1q_u8(lut.b2, idx);
  const uint8x16_t c3 = vqtbl1q_u8(lut.b3, idx);
  const uint16x8_t lo01 = vreinterpretq_u16_u8(vzip1q_u8(c0, c1));
  const uint16x8_t hi01 = vreinterpretq_u16_u8(vzip2q_u8(c0, c1));
  const uint16x8_t lo23 = vreinterpretq_u16_u8(vzip1q_u8(c2, c3));
  const uint16x8_t hi23 = vreinterpretq_u16_u8(vzip2q_u8(c2, c3));
  f0 = vreinterpretq_f32_u16(vzip1q_u16(lo01, lo23));
  f1 = vreinterpretq_f32_u16(vzip2q_u16(lo01, lo23));
  f2 = vreinterpretq_f32_u16(vzip1q_u16(hi01, hi23));
  f3 = vreinterpretq_f32_u16(vzip2q_u16(hi01, hi23));
}

// Branchless exact nearest_nf4 on 4 floats using 15 sorted thresholds (bit-exact with scalar nearest_nf4!)
inline int32x4_t nf4_quantize_f32x4(float32x4_t v, const float32x4_t mids[15]) {
  int32x4_t idx = vdupq_n_s32(0);
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[0])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[1])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[2])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[3])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[4])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[5])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgeq_f32(v, mids[6])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[7])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[8])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[9])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[10])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[11])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[12])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[13])));
  idx = vsubq_s32(idx, vreinterpretq_s32_u32(vcgtq_f32(v, mids[14])));
  return idx;
}

inline uint8x16_t pack_16_nibbles(int32x4_t i0, int32x4_t i1, int32x4_t i2, int32x4_t i3) {
  const uint16x8_t u01 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(i0)),
                                      vmovn_u32(vreinterpretq_u32_s32(i1)));
  const uint16x8_t u23 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(i2)),
                                      vmovn_u32(vreinterpretq_u32_s32(i3)));
  return vcombine_u8(vmovn_u16(u01), vmovn_u16(u23));
}
#endif

template <typename ScaleT>
inline float load_scale_val(const ScaleT* ptr, size_t idx) {
  if constexpr (sizeof(ScaleT) == 2) return subbyte::f16_bits_to_f32(ptr[idx]);
  else                               return ptr[idx];
}

template <typename ScaleT>
inline float store_scale_val(ScaleT* ptr, size_t idx, float amax) {
  if constexpr (sizeof(ScaleT) == 2) {
    const uint16_t sh = subbyte::f32_to_f16_bits(amax);
    ptr[idx] = sh;
    return subbyte::f16_bits_to_f32(sh);
  } else {
    ptr[idx] = amax;
    return amax;
  }
}

// Scalar reference merge over a contiguous range of 32-element NF4 groups (0 B heap alloc)
template <typename ScaleT>
inline void nf4_g32_merge_range_scalar(
    uint8_t* out_q, ScaleT* out_scales,
    const uint8_t* const* in_q, const ScaleT* const* in_scales,
    const float* weights, int n_banks,
    size_t g0, size_t g1, bool preserve_group_rms) {
  float w_abs_sum = 0.0f;
  for (int b = 0; b < n_banks; ++b) w_abs_sum += std::abs(weights[b]);
  const float inv_w_abs = (w_abs_sum > 0.0f) ? (1.0f / w_abs_sum) : 0.0f;

  for (size_t gi = g0; gi < g1; ++gi) {
    float acc[32];
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float tgt_rms_num = 0.0f;

    for (int b = 0; b < n_banks; ++b) {
      const float sb = load_scale_val(in_scales[b], gi);
      const float ws = weights[b] * sb;
      const uint8_t* qp = in_q[b] + gi * 16U;
      if (preserve_group_rms) {
        float sum_sq_cb = 0.0f;
        for (int j = 0; j < 16; ++j) {
          const uint8_t byte = qp[j];
          const float cl = subbyte::kNF4Codebook[byte & 0x0FU];
          const float ch = subbyte::kNF4Codebook[byte >> 4];
          acc[j]      = std::fmaf(ws, cl, acc[j]);
          acc[16 + j] = std::fmaf(ws, ch, acc[16 + j]);
          sum_sq_cb += cl * cl + ch * ch;
        }
        tgt_rms_num += std::abs(weights[b]) * (std::abs(sb) * std::sqrt(sum_sq_cb * (1.0f / 32.0f)));
      } else if (ws != 0.0f) {
        for (int j = 0; j < 16; ++j) {
          const uint8_t byte = qp[j];
          acc[j]      = std::fmaf(ws, subbyte::kNF4Codebook[byte & 0x0FU], acc[j]);
          acc[16 + j] = std::fmaf(ws, subbyte::kNF4Codebook[byte >> 4],    acc[16 + j]);
        }
      }
    }

    if (preserve_group_rms && inv_w_abs > 0.0f) {
      float m_sq = 0.0f;
      for (int j = 0; j < 32; ++j) m_sq += acc[j] * acc[j];
      const float rms_m = std::sqrt(m_sq * (1.0f / 32.0f));
      if (rms_m > 1e-12f) {
        const float rscale = (tgt_rms_num * inv_w_abs) / rms_m;
        for (int j = 0; j < 32; ++j) acc[j] *= rscale;
      }
    }

    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(acc[j]));
    const float sc = store_scale_val(out_scales, gi, amax);
    uint8_t* dst = out_q + gi * 16U;
    if (sc > 0.0f) {
      const float inv = 1.0f / sc;
      for (int j = 0; j < 16; ++j) {
        const uint8_t lo = subbyte::nearest_nf4(acc[j] * inv);
        const uint8_t hi = subbyte::nearest_nf4(acc[16 + j] * inv);
        dst[j] = uint8_t(lo | (hi << 4));
      }
    } else {
      std::memset(dst, 0x77, 16);
    }
  }
}

// Zero-allocation L1-tiled ARM64 NEON merge over contiguous NF4_G32 groups [g0, g1)
template <typename ScaleT>
inline void nf4_g32_merge_range_neon(
    uint8_t* out_q, ScaleT* out_scales,
    const uint8_t* const* in_q, const ScaleT* const* in_scales,
    const float* weights, int n_banks,
    size_t g0, size_t g1, bool preserve_group_rms) {
#if WB_HAS_NEON
  const NF4BytePlaneLut lut = make_nf4_byte_plane_lut();
  const uint8x16_t mask0f = vdupq_n_u8(0x0FU);
  const uint8x16_t zero_q = vdupq_n_u8(0x77U);
  float32x4_t mids[15];
  for (int i = 0; i < 15; ++i) mids[i] = vdupq_n_f32(kNF4Mid[i]);

  float w_abs_sum = 0.0f;
  for (int b = 0; b < n_banks; ++b) w_abs_sum += std::abs(weights[b]);
  const float inv_w_abs = (w_abs_sum > 0.0f) ? (1.0f / w_abs_sum) : 0.0f;

  for (size_t gi = g0; gi < g1; ++gi) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    float32x4_t a4 = vdupq_n_f32(0.0f), a5 = vdupq_n_f32(0.0f);
    float32x4_t a6 = vdupq_n_f32(0.0f), a7 = vdupq_n_f32(0.0f);
    float tgt_rms_num = 0.0f;

    for (int b = 0; b < n_banks; ++b) {
      const float sb = load_scale_val(in_scales[b], gi);
      const float ws = weights[b] * sb;
      if (!preserve_group_rms && ws == 0.0f) continue;
      const uint8x16_t pk = vld1q_u8(in_q[b] + gi * 16U);
      const float32x4_t vws = vdupq_n_f32(ws);
      float32x4_t f0, f1, f2, f3, f4, f5, f6, f7;
      nf4_lut16_to_f32x4(vandq_u8(pk, mask0f), lut, f0, f1, f2, f3);
      nf4_lut16_to_f32x4(vshrq_n_u8(pk, 4),    lut, f4, f5, f6, f7);
      a0 = vfmaq_f32(a0, vws, f0); a1 = vfmaq_f32(a1, vws, f1);
      a2 = vfmaq_f32(a2, vws, f2); a3 = vfmaq_f32(a3, vws, f3);
      a4 = vfmaq_f32(a4, vws, f4); a5 = vfmaq_f32(a5, vws, f5);
      a6 = vfmaq_f32(a6, vws, f6); a7 = vfmaq_f32(a7, vws, f7);
      if (preserve_group_rms) {
        float32x4_t sq = vmulq_f32(f0, f0);
        sq = vfmaq_f32(sq, f1, f1); sq = vfmaq_f32(sq, f2, f2); sq = vfmaq_f32(sq, f3, f3);
        sq = vfmaq_f32(sq, f4, f4); sq = vfmaq_f32(sq, f5, f5); sq = vfmaq_f32(sq, f6, f6);
        sq = vfmaq_f32(sq, f7, f7);
        tgt_rms_num += std::abs(weights[b]) * (std::abs(sb) * std::sqrt(vaddvq_f32(sq) * (1.0f / 32.0f)));
      }
    }

    if (preserve_group_rms && inv_w_abs > 0.0f) {
      float32x4_t sq = vmulq_f32(a0, a0);
      sq = vfmaq_f32(sq, a1, a1); sq = vfmaq_f32(sq, a2, a2); sq = vfmaq_f32(sq, a3, a3);
      sq = vfmaq_f32(sq, a4, a4); sq = vfmaq_f32(sq, a5, a5); sq = vfmaq_f32(sq, a6, a6);
      sq = vfmaq_f32(sq, a7, a7);
      const float rms_m = std::sqrt(vaddvq_f32(sq) * (1.0f / 32.0f));
      if (rms_m > 1e-12f) {
        const float32x4_t vr = vdupq_n_f32((tgt_rms_num * inv_w_abs) / rms_m);
        a0 = vmulq_f32(a0, vr); a1 = vmulq_f32(a1, vr);
        a2 = vmulq_f32(a2, vr); a3 = vmulq_f32(a3, vr);
        a4 = vmulq_f32(a4, vr); a5 = vmulq_f32(a5, vr);
        a6 = vmulq_f32(a6, vr); a7 = vmulq_f32(a7, vr);
      }
    }

    float32x4_t mx0 = vmaxq_f32(vabsq_f32(a0), vabsq_f32(a1));
    float32x4_t mx1 = vmaxq_f32(vabsq_f32(a2), vabsq_f32(a3));
    float32x4_t mx2 = vmaxq_f32(vabsq_f32(a4), vabsq_f32(a5));
    float32x4_t mx3 = vmaxq_f32(vabsq_f32(a6), vabsq_f32(a7));
    const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(mx0, mx1), vmaxq_f32(mx2, mx3)));
    const float sc = store_scale_val(out_scales, gi, amax);
    uint8_t* dst = out_q + gi * 16U;
    if (sc > 0.0f) {
      const float32x4_t vinv = vdupq_n_f32(1.0f / sc);
      const uint8x16_t lo = pack_16_nibbles(
          nf4_quantize_f32x4(vmulq_f32(a0, vinv), mids),
          nf4_quantize_f32x4(vmulq_f32(a1, vinv), mids),
          nf4_quantize_f32x4(vmulq_f32(a2, vinv), mids),
          nf4_quantize_f32x4(vmulq_f32(a3, vinv), mids));
      const uint8x16_t hi = pack_16_nibbles(
          nf4_quantize_f32x4(vmulq_f32(a4, vinv), mids),
          nf4_quantize_f32x4(vmulq_f32(a5, vinv), mids),
          nf4_quantize_f32x4(vmulq_f32(a6, vinv), mids),
          nf4_quantize_f32x4(vmulq_f32(a7, vinv), mids));
      vst1q_u8(dst, vorrq_u8(lo, vshlq_n_u8(hi, 4)));
    } else {
      vst1q_u8(dst, zero_q);
    }
  }
#else
  nf4_g32_merge_range_scalar<ScaleT>(out_q, out_scales, in_q, in_scales, weights, n_banks, g0, g1, preserve_group_rms);
#endif
}

template <typename ScaleT>
inline void nf4_g32_merge_h_dispatch(
    uint8_t* out_q, ScaleT* out_scales,
    const uint8_t* const* in_q, const ScaleT* const* in_scales,
    const float* weights, int n_banks,
    size_t Ka, size_t Na, bool preserve_group_rms) {
  if (!out_q || !out_scales || !in_q || !in_scales || !weights ||
      n_banks < 1 || n_banks > 8 || Ka == 0U || Na == 0U) return;
  const size_t k_pad = (Ka + 31U) & ~size_t(31U);
  const size_t n_groups = k_pad / 32U;
  const size_t total_groups = 4U * Na * n_groups;
  detail::parallel_for_cols(total_groups, total_groups * 32U * size_t(n_banks),
                            [&](size_t g0, size_t g1) {
    nf4_g32_merge_range_neon<ScaleT>(out_q, out_scales, in_q, in_scales,
                                     weights, n_banks, g0, g1, preserve_group_rms);
  });
}

}  // namespace v11_detail

// Exact consumer signature (flat 4-plane NF4_G32 buffers + FP32 scales, 0 B heap alloc)
inline void wb_nf4_g32_merge_h_neon(
    uint8_t* out_q, float* out_scales,
    const uint8_t* const* in_q, const float* const* in_scales,
    const float* weights, int n_banks,
    size_t Ka, size_t Na,
    bool preserve_group_rms = false) {
  v11_detail::nf4_g32_merge_h_dispatch<float>(
      out_q, out_scales, in_q, in_scales, weights, n_banks, Ka, Na, preserve_group_rms);
}

// Scalar reference matching exact consumer signature (for verification)
inline void wb_nf4_g32_merge_h_ref(
    uint8_t* out_q, float* out_scales,
    const uint8_t* const* in_q, const float* const* in_scales,
    const float* weights, int n_banks,
    size_t Ka, size_t Na,
    bool preserve_group_rms = false) {
  if (!out_q || !out_scales || !in_q || !in_scales || !weights ||
      n_banks < 1 || n_banks > 8 || Ka == 0U || Na == 0U) return;
  const size_t k_pad = (Ka + 31U) & ~size_t(31U);
  const size_t total_groups = 4U * Na * (k_pad / 32U);
  v11_detail::nf4_g32_merge_range_scalar<float>(
      out_q, out_scales, in_q, in_scales, weights, n_banks, 0U, total_groups, preserve_group_rms);
}

// Native v0.9 FP16-scale flat overload (0 B heap alloc)
inline void wb_nf4_g32_merge_h_f16s_neon(
    uint8_t* out_q, uint16_t* out_scales,
    const uint8_t* const* in_q, const uint16_t* const* in_scales,
    const float* weights, int n_banks,
    size_t Ka, size_t Na,
    bool preserve_group_rms = false) {
  v11_detail::nf4_g32_merge_h_dispatch<uint16_t>(
      out_q, out_scales, in_q, in_scales, weights, n_banks, Ka, Na, preserve_group_rms);
}

// Direct zero-copy overload on v0.9 WbQuantAlgNF4 structs (pre-allocated `out` => 0 B heap alloc!)
inline void wb_nf4_g32_merge_h_neon(
    WbQuantAlgNF4& out,
    const WbQuantAlgNF4* const* in_banks,
    const float* weights, int n_banks,
    bool preserve_group_rms = false) {
  if (!in_banks || !weights || n_banks < 1 || n_banks > 8) return;
  const WbQuantAlgNF4& b0 = *in_banks[0];
  if (b0.planes.size() != 4U) return;
  if (out.planes.size() != 4U || out.Ka != b0.Ka || out.Na != b0.Na) {
    out.Ka = b0.Ka; out.Na = b0.Na;
    out.planes.resize(4U);
    for (int p = 0; p < 4; ++p) {
      out.planes[p].K = b0.planes[p].K;
      out.planes[p].N = b0.planes[p].N;
      out.planes[p].K_pad = b0.planes[p].K_pad;
      out.planes[p].n_groups = b0.planes[p].n_groups;
      out.planes[p].qs.resize(b0.planes[p].qs.size());
      out.planes[p].scales.resize(b0.planes[p].scales.size());
    }
  }
  const size_t ng_plane = b0.Na * b0.planes[0].n_groups;
  const uint8_t* q_ptrs[8];
  const uint16_t* s_ptrs[8];
  for (int p = 0; p < 4; ++p) {
    for (int b = 0; b < n_banks; ++b) {
      q_ptrs[b] = in_banks[b]->planes[p].qs.data();
      s_ptrs[b] = in_banks[b]->planes[p].scales.data();
    }
    detail::parallel_for_cols(ng_plane, ng_plane * 32U * size_t(n_banks),
                              [&](size_t g0, size_t g1) {
      v11_detail::nf4_g32_merge_range_neon<uint16_t>(
          out.planes[p].qs.data(), out.planes[p].scales.data(),
          q_ptrs, s_ptrs, weights, n_banks, g0, g1, preserve_group_rms);
    });
  }
}

// Phase 11 (v0.11): Exact FP64 Hermitian Gram + diag_shift*I Oracle (d=2 for C, d=4 for H)
inline void wb_herk_div_fp64(int d, const double* X, double* A,
                             uint32_t Ka, uint32_t Na, double diag_shift = 0.0) {
  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const size_t pl = size_t(Ka) * size_t(Na);
  const size_t plA = size_t(G) * size_t(G);
  auto mul_elem = [&](const double* a, const double* b, double* out) {
    if (d == 1) {
      out[0] = a[0] * b[0];
    } else if (d == 2) {
      out[0] = a[0] * b[0] - a[1] * b[1];
      out[1] = a[0] * b[1] + a[1] * b[0];
    } else {
      out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
      out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
      out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
      out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
    }
  };
  for (uint32_t i = 0; i < G; ++i) {
    for (uint32_t j = i; j < G; ++j) {
      double acc[4] = {0, 0, 0, 0};
      const uint32_t K = wide ? Na : Ka;
      for (uint32_t k = 0; k < K; ++k) {
        double xa[4] = {0, 0, 0, 0}, xb[4] = {0, 0, 0, 0}, pr[4] = {0, 0, 0, 0};
        const size_t pi = wide ? (size_t(i) * Na + k) : (size_t(k) * Na + i);
        const size_t pj = wide ? (size_t(j) * Na + k) : (size_t(k) * Na + j);
        for (int p = 0; p < d; ++p) {
          if (wide) {
            xa[p] = X[size_t(p) * pl + pi];
            xb[p] = (p == 0) ? X[pj] : -X[size_t(p) * pl + pj];
          } else {
            xa[p] = (p == 0) ? X[pi] : -X[size_t(p) * pl + pi];
            xb[p] = X[size_t(p) * pl + pj];
          }
        }
        mul_elem(xa, xb, pr);
        for (int p = 0; p < d; ++p) acc[p] += pr[p];
      }
      const size_t pu = size_t(i) * G + j, pl_idx = size_t(j) * G + i;
      if (i == j) {
        A[pu] = acc[0] + diag_shift;
        for (int p = 1; p < d; ++p) A[size_t(p) * plA + pu] = 0.0;
      } else {
        for (int p = 0; p < d; ++p) {
          A[size_t(p) * plA + pu] = acc[p];
          A[size_t(p) * plA + pl_idx] = (p == 0) ? acc[p] : -acc[p];
        }
      }
    }
  }
}

// Phase 11 (v0.11): Exact FP64 Soft Musec H(M, d_clip) = d_clip * (M M^* + d_clip^2 I)^{-1/2} M
// Computed via HERK(+d_tilde^2 I) + Coupled Polar Express (F-PE5 / T iters), exact H/C-linear!
inline void wb_soft_musec_div_fp64(int d, const double* M, double* H_out,
                                   uint32_t Ka, uint32_t Na, double d_clip,
                                   int iters = 5, double safety_init = 1.01) {
  const size_t pl = size_t(Ka) * size_t(Na);
  double sum_sq = 0.0;
  for (size_t i = 0; i < size_t(d) * pl; ++i) sum_sq += M[i] * M[i];
  if (sum_sq < 1e-30 || d_clip <= 0.0) {
    std::fill(H_out, H_out + size_t(d) * pl, 0.0);
    return;
  }
  const double s0 = std::sqrt(sum_sq + d_clip * d_clip) * safety_init;
  const double d_tilde = d_clip / s0;
  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const size_t plA = size_t(G) * size_t(G);

  std::vector<double> Y(size_t(d) * pl, 0.0), Yn(size_t(d) * pl, 0.0);
  std::vector<double> Z(size_t(d) * plA, 0.0), Zn(size_t(d) * plA, 0.0);
  std::vector<double> A(size_t(d) * plA, 0.0), Az(size_t(d) * plA, 0.0);
  std::vector<double> A2(size_t(d) * plA, 0.0), B(size_t(d) * plA, 0.0);

  for (size_t i = 0; i < size_t(d) * pl; ++i) Y[i] = M[i] / s0;
  for (uint32_t i = 0; i < G; ++i) Z[size_t(i) * G + i] = d_tilde;

  auto mul_elem = [&](const double* a, const double* b, double* out) {
    if (d == 1) {
      out[0] = a[0] * b[0];
    } else if (d == 2) {
      out[0] = a[0] * b[0] - a[1] * b[1];
      out[1] = a[0] * b[1] + a[1] * b[0];
    } else {
      out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
      out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
      out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
      out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
    }
  };
  auto alg_matmul = [&](const std::vector<double>& P, const std::vector<double>& Q,
                        std::vector<double>& R, uint32_t m, uint32_t n, uint32_t k) {
    const size_t plP = size_t(m) * k, plQ = size_t(k) * n, plR = size_t(m) * n;
    std::fill(R.begin(), R.end(), 0.0);
    for (uint32_t i = 0; i < m; ++i) {
      for (uint32_t l = 0; l < k; ++l) {
        double a[4] = {0, 0, 0, 0};
        const size_t pp = size_t(i) * k + l;
        for (int p = 0; p < d; ++p) a[p] = P[size_t(p) * plP + pp];
        for (uint32_t j = 0; j < n; ++j) {
          double b[4] = {0, 0, 0, 0}, pr[4] = {0, 0, 0, 0};
          const size_t pq = size_t(l) * n + j, po = size_t(i) * n + j;
          for (int p = 0; p < d; ++p) b[p] = Q[size_t(p) * plQ + pq];
          mul_elem(a, b, pr);
          for (int p = 0; p < d; ++p) R[size_t(p) * plR + po] += pr[p];
        }
      }
    }
  };

  for (int it = 0; it < iters; ++it) {
    const WbPolarTriple c = wb_get_polar_triple(1, it, iters, true);
    if (it == 0) {
      wb_herk_div_fp64(d, Y.data(), A.data(), Ka, Na, d_tilde * d_tilde);
    } else {
      wb_herk_div_fp64(d, Y.data(), A.data(), Ka, Na, 0.0);
      wb_herk_div_fp64(d, Z.data(), Az.data(), G, G, 0.0);
      for (size_t i = 0; i < A.size(); ++i) A[i] += Az[i];
    }
    alg_matmul(A, A, A2, G, G, G);
    for (size_t i = 0; i < A.size(); ++i) B[i] = c.b * A[i] + c.c * A2[i];
    if (wide) alg_matmul(B, Y, Yn, Ka, Na, Ka);
    else      alg_matmul(Y, B, Yn, Ka, Na, Na);
    for (size_t i = 0; i < Y.size(); ++i) Y[i] = c.a * Y[i] + Yn[i];
    if (it + 1 < iters) {
      alg_matmul(B, Z, Zn, G, G, G);
      for (size_t i = 0; i < Z.size(); ++i) Z[i] = c.a * Z[i] + Zn[i];
    }
  }
  for (size_t i = 0; i < size_t(d) * pl; ++i) H_out[i] = d_clip * Y[i];
}

inline void wb_soft_musec_h_fp64(const double* M, double* H_out, uint32_t Ka, uint32_t Na,
                                 double d_clip, int iters = 5, double safety_init = 1.01) {
  wb_soft_musec_div_fp64(4, M, H_out, Ka, Na, d_clip, iters, safety_init);
}
inline void wb_soft_musec_c_fp64(const double* M, double* H_out, uint32_t Ka, uint32_t Na,
                                 double d_clip, int iters = 5, double safety_init = 1.01) {
  wb_soft_musec_div_fp64(2, M, H_out, Ka, Na, d_clip, iters, safety_init);
}

}  // namespace wb_cpu
)CPU";
}

// ============================================================================
// 3. Helper to emit Howell-Lafon 8M V_hat linear combination lines from mp.V
// ============================================================================
inline std::string emit_v_lincomb(const Mat& V, int row, int d, const char* var_prefix) {
  std::ostringstream ss;
  bool first = true;
  for (int j = 0; j < d; ++j) {
    const double v = V(row, j);
    if (std::abs(v) < 1e-11) continue;
    if (!first) ss << (v >= 0.0 ? " + " : " - ");
    else if (v < 0.0) ss << "-";
    const double av = std::abs(v);
    if (std::abs(av - 1.0) < 1e-11) ss << var_prefix << j;
    else                            ss << av << "f * " << var_prefix << j;
    first = false;
  }
  return first ? "0.0f" : ss.str();
}

// ============================================================================
// 4. Apple Metal In-Pack QAT QuatH 8M Weight-Pack Kernels
//    - wb_wbpack_h_8m_f32_to_f16 (src, dst_f16, WbQatPackParams)
//    - wb_wbpack_h_8m_f32        (src, dst_f32, WbQatPackParams)
//    Bit-exact match with v0.9 CPU wb_quantize_nf4_h / wb_quantize_nf3_h!
// ============================================================================
inline void emit_v11_metal_qat_pack_h(std::ostringstream& out, const BilinearPlan& mp) {
  out << R"MSL(
// ============================================================================
// Phase 11 (v0.11): In-Pack NF4_G32 & NF3_G16 STE Fake-Quant QAT in QuatH 8M Pack
//   - qat_mode == 0 (WB_QAT_OFF):     bit-identical to v0.10 wb_soa_to_minmul_V_h_*
//   - qat_mode == 1 (WB_QAT_NF4_G32): bit-exact match to v0.9 CPU wb_quantize_nf4_h
//   - qat_mode == 2 (WB_QAT_NF3_G16): bit-exact match to v0.9 CPU wb_quantize_nf3_h
//   - 0 extra kernel dispatches, 0 extra global DRAM passes!
// ============================================================================
inline float wb_v11_round_f16_scale(float f) {
  const uint u = as_type<uint>(f);
  const uint sign = (u >> 16) & 0x8000u;
  const int exp = int((u >> 23) & 0xFFu) - 127;
  uint mant = u & 0x7FFFFFu;
  uint h = 0u;
  if (exp == 128) {
    h = sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u);
  } else if (exp > 15) {
    h = sign | 0x7BFFu;
  } else if (exp < -14) {
    if (exp < -24) {
      h = sign;
    } else {
      mant |= 0x800000u;
      const uint sh = uint(-14 - exp + 13);
      const uint hm = (mant + (1u << (sh - 1u))) >> sh;
      h = sign | (hm & 0x3FFu);
    }
  } else {
    const uint he = uint(exp + 15) << 10;
    const uint hm = (mant + 0x1000u) >> 13;
    h = (hm >= 0x400u) ? (sign | (he + 0x400u)) : (sign | he | hm);
  }
  const uint hs = (h & 0x8000u) << 16;
  const uint hexp = (h >> 10) & 0x1Fu;
  const uint hmant = h & 0x3FFu;
  uint out_u = 0u;
  if (hexp == 0u) {
    if (hmant == 0u) {
      out_u = hs;
    } else {
      uint m = hmant;
      int e = -14;
      while ((m & 0x400u) == 0u) { m <<= 1; --e; }
      m &= 0x3FFu;
      out_u = hs | (uint(e + 127) << 23) | (m << 13);
    }
  } else if (hexp == 31u) {
    out_u = hs | 0x7F800000u | (hmant << 13);
  } else {
    out_u = hs | ((hexp + 112u) << 23) | (hmant << 13);
  }
  return as_type<float>(out_u);
}

constant float kWbV11NF4Cb[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
     0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
     0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};

constant float kWbV11NF3Cb[8] = {
    -1.0f, -0.6245087f, -0.3513123f, -0.1138941f,
     0.1138941f, 0.3513123f, 0.6245087f, 1.0f};

// Mathematically exact IEEE-754 RNE positive division immune to Metal fastMathEnabled=YES!
// Markstein 2-FMA puts q within <=1 ULP; exact Sterbenz residual precise::fma(-cand, b, a)
// selects the exact IEEE-754 RNE quotient across 100% of positive normal FP32 inputs (0 ULP!).
inline float wb_v11_ieee_div(float a, float b) {
  if (a == 0.0f) return 0.0f;
  float y = fast::divide(1.0f, b);
  y = precise::fma(precise::fma(-b, y, 1.0f), y, y);
  float q = a * y;
  q = precise::fma(precise::fma(-q, b, a), y, q);
  const uint uq = as_type<uint>(q);
  const float q_lo = as_type<float>(uq - 1u);
  const float q_hi = as_type<float>(uq + 1u);
  const float e_mid = fabs(precise::fma(-q,    b, a));
  const float e_lo  = fabs(precise::fma(-q_lo, b, a));
  const float e_hi  = fabs(precise::fma(-q_hi, b, a));
  float best_q = q;
  float best_e = e_mid;
  if (e_lo < best_e || (e_lo == best_e && ((uq - 1u) & 1u) == 0u)) { best_q = q_lo; best_e = e_lo; }
  if (e_hi < best_e || (e_hi == best_e && ((uq + 1u) & 1u) == 0u)) { best_q = q_hi; }
  return best_q;
}

inline float wb_v11_fake_quant_nf4(float w, float sc, float inv_sc) {
  if (sc <= 0.0f) return 0.0f;
  // precise::fma(..., 0.0f) prevents Metal fastMath FP-contract from fusing (w * inv_sc - cb[i])!
  const float v = precise::fma(w, inv_sc, 0.0f);
  uint best = 7u;
  float best_d = fabs(v);
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 16u; ++i) {
    const float d = fabs(v - kWbV11NF4Cb[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return sc * kWbV11NF4Cb[best];
}

inline float wb_v11_fake_quant_nf3(float w, float gsc, float inv_gsc) {
  if (gsc <= 0.0f) return 0.0f;
  const float v = precise::fma(w, inv_gsc, 0.0f);
  uint best = 0u;
  float best_d = fabs(v - kWbV11NF3Cb[0]);
  #pragma clang loop unroll(full)
  for (uint i = 1u; i < 8u; ++i) {
    const float d = fabs(v - kWbV11NF3Cb[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return gsc * kWbV11NF3Cb[best];
}
)MSL";

  for (int dst_f16 = 0; dst_f16 < 2; ++dst_f16) {
    const char* kname = dst_f16 ? "wb_wbpack_h_8m_f32_to_f16" : "wb_wbpack_h_8m_f32";
    const char* dty   = dst_f16 ? "half" : "float";
    out << "\nkernel void " << kname << "(\n"
        << "    device const float* src [[buffer(0)]],\n"
        << "    device " << dty << "* dst [[buffer(1)]],\n"
        << "    constant WbQatPackParams& p [[buffer(2)]],\n"
        << "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        << "    uint3 tid  [[thread_position_in_threadgroup]]) {\n"
        << "  const uint Ka = p.Ka, Na = p.Na;\n"
        << "  const uint n = tgid.x * 32u + tid.x;\n"
        << "  const ulong stride = ulong(Ka) * ulong(Na);\n"
        << "  if (p.qat_mode == WB_QAT_OFF) {\n"
        << "    if (n >= Na) return;\n"
        << "    const uint k0 = tgid.y * 32u;\n"
        << "    const uint k1 = min(k0 + 32u, Ka);\n"
        << "    for (uint k = k0; k < k1; ++k) {\n"
        << "      const ulong pos = ulong(k) * ulong(Na) + ulong(n);\n"
        << "      const float s0 = src[0UL * stride + pos];\n"
        << "      const float s1 = src[1UL * stride + pos];\n"
        << "      const float s2 = src[2UL * stride + pos];\n"
        << "      const float s3 = src[3UL * stride + pos];\n";
    for (int r = 0; r < mp.rank; ++r) {
      std::string expr = emit_v_lincomb(mp.V, r, 4, "s");
      out << "      dst[" << r << "UL * stride + pos] = "
          << (dst_f16 ? ("half(" + expr + ")") : expr) << ";\n";
    }
    out << "    }\n"
        << "    return;\n"
        << "  }\n"
        << "  if (p.qat_mode == WB_QAT_NF4_G32) {\n"
        << "    if (n >= Na) return;\n"
        << "    const uint k0 = tgid.y * 32u;\n"
        << "    const uint k1 = min(k0 + 32u, Ka);\n"
        << "    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;\n"
        << "    for (uint k = k0; k < k1; ++k) {\n"
        << "      const ulong pos = ulong(k) * ulong(Na) + ulong(n);\n"
        << "      am0 = max(am0, fabs(src[0UL * stride + pos]));\n"
        << "      am1 = max(am1, fabs(src[1UL * stride + pos]));\n"
        << "      am2 = max(am2, fabs(src[2UL * stride + pos]));\n"
        << "      am3 = max(am3, fabs(src[3UL * stride + pos]));\n"
        << "    }\n"
        << "    const float sc0 = wb_v11_round_f16_scale(am0), inv0 = (sc0 > 0.0f) ? wb_v11_ieee_div(1.0f, sc0) : 0.0f;\n"
        << "    const float sc1 = wb_v11_round_f16_scale(am1), inv1 = (sc1 > 0.0f) ? wb_v11_ieee_div(1.0f, sc1) : 0.0f;\n"
        << "    const float sc2 = wb_v11_round_f16_scale(am2), inv2 = (sc2 > 0.0f) ? wb_v11_ieee_div(1.0f, sc2) : 0.0f;\n"
        << "    const float sc3 = wb_v11_round_f16_scale(am3), inv3 = (sc3 > 0.0f) ? wb_v11_ieee_div(1.0f, sc3) : 0.0f;\n"
        << "    for (uint k = k0; k < k1; ++k) {\n"
        << "      const ulong pos = ulong(k) * ulong(Na) + ulong(n);\n"
        << "      const float s0 = wb_v11_fake_quant_nf4(src[0UL * stride + pos], sc0, inv0);\n"
        << "      const float s1 = wb_v11_fake_quant_nf4(src[1UL * stride + pos], sc1, inv1);\n"
        << "      const float s2 = wb_v11_fake_quant_nf4(src[2UL * stride + pos], sc2, inv2);\n"
        << "      const float s3 = wb_v11_fake_quant_nf4(src[3UL * stride + pos], sc3, inv3);\n";
    for (int r = 0; r < mp.rank; ++r) {
      std::string expr = emit_v_lincomb(mp.V, r, 4, "s");
      out << "      dst[" << r << "UL * stride + pos] = "
          << (dst_f16 ? ("half(" + expr + ")") : expr) << ";\n";
    }
    out << "    }\n"
        << "    return;\n"
        << "  }\n"
        << "  // WB_QAT_NF3_G16: 4 threads along tid.y cooperate on full-col FP16 macro scale,\n"
        << "  // then each processes strided g=16 groups with exact u8 sub-scales (0 extra passes!)\n"
        << "  threadgroup float sh_max[4][4][32];  // [plane][ty][lane]\n"
        << "  float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;\n"
        << "  if (n < Na) {\n"
        << "    for (uint k = tid.y; k < Ka; k += 4u) {\n"
        << "      const ulong pos = ulong(k) * ulong(Na) + ulong(n);\n"
        << "      rm0 = max(rm0, fabs(src[0UL * stride + pos]));\n"
        << "      rm1 = max(rm1, fabs(src[1UL * stride + pos]));\n"
        << "      rm2 = max(rm2, fabs(src[2UL * stride + pos]));\n"
        << "      rm3 = max(rm3, fabs(src[3UL * stride + pos]));\n"
        << "    }\n"
        << "  }\n"
        << "  sh_max[0][tid.y][tid.x] = rm0;\n"
        << "  sh_max[1][tid.y][tid.x] = rm1;\n"
        << "  sh_max[2][tid.y][tid.x] = rm2;\n"
        << "  sh_max[3][tid.y][tid.x] = rm3;\n"
        << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  if (n >= Na) return;\n"
        << "  const float msc0 = wb_v11_round_f16_scale(max(max(sh_max[0][0][tid.x], sh_max[0][1][tid.x]), max(sh_max[0][2][tid.x], sh_max[0][3][tid.x])));\n"
        << "  const float msc1 = wb_v11_round_f16_scale(max(max(sh_max[1][0][tid.x], sh_max[1][1][tid.x]), max(sh_max[1][2][tid.x], sh_max[1][3][tid.x])));\n"
        << "  const float msc2 = wb_v11_round_f16_scale(max(max(sh_max[2][0][tid.x], sh_max[2][1][tid.x]), max(sh_max[2][2][tid.x], sh_max[2][3][tid.x])));\n"
        << "  const float msc3 = wb_v11_round_f16_scale(max(max(sh_max[3][0][tid.x], sh_max[3][1][tid.x]), max(sh_max[3][2][tid.x], sh_max[3][3][tid.x])));\n"
        << "  const float c255 = float(255u + (p.flags & 1u));\n"
        << "  const uint n_groups = (Ka + 15u) / 16u;\n"
        << "  for (uint g = tid.y; g < n_groups; g += 4u) {\n"
        << "    const uint k0 = g * 16u;\n"
        << "    const uint k1 = min(k0 + 16u, Ka);\n"
        << "    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;\n"
        << "    for (uint k = k0; k < k1; ++k) {\n"
        << "      const ulong pos = ulong(k) * ulong(Na) + ulong(n);\n"
        << "      am0 = max(am0, fabs(src[0UL * stride + pos]));\n"
        << "      am1 = max(am1, fabs(src[1UL * stride + pos]));\n"
        << "      am2 = max(am2, fabs(src[2UL * stride + pos]));\n"
        << "      am3 = max(am3, fabs(src[3UL * stride + pos]));\n"
        << "    }\n"
        << "    const float r0 = (msc0 > 0.0f) ? (wb_v11_ieee_div(am0, msc0) * 255.0f) : 0.0f;\n"
        << "    const float r1 = (msc1 > 0.0f) ? (wb_v11_ieee_div(am1, msc1) * 255.0f) : 0.0f;\n"
        << "    const float r2 = (msc2 > 0.0f) ? (wb_v11_ieee_div(am2, msc2) * 255.0f) : 0.0f;\n"
        << "    const float r3 = (msc3 > 0.0f) ? (wb_v11_ieee_div(am3, msc3) * 255.0f) : 0.0f;\n"
        << "    const float gs0 = (msc0 > 0.0f) ? (msc0 * wb_v11_ieee_div(float(clamp(int(rint(r0)), 0, 255)), c255)) : 0.0f;\n"
        << "    const float gs1 = (msc1 > 0.0f) ? (msc1 * wb_v11_ieee_div(float(clamp(int(rint(r1)), 0, 255)), c255)) : 0.0f;\n"
        << "    const float gs2 = (msc2 > 0.0f) ? (msc2 * wb_v11_ieee_div(float(clamp(int(rint(r2)), 0, 255)), c255)) : 0.0f;\n"
        << "    const float gs3 = (msc3 > 0.0f) ? (msc3 * wb_v11_ieee_div(float(clamp(int(rint(r3)), 0, 255)), c255)) : 0.0f;\n"
        << "    const float ig0 = (gs0 > 0.0f) ? wb_v11_ieee_div(1.0f, gs0) : 0.0f;\n"
        << "    const float ig1 = (gs1 > 0.0f) ? wb_v11_ieee_div(1.0f, gs1) : 0.0f;\n"
        << "    const float ig2 = (gs2 > 0.0f) ? wb_v11_ieee_div(1.0f, gs2) : 0.0f;\n"
        << "    const float ig3 = (gs3 > 0.0f) ? wb_v11_ieee_div(1.0f, gs3) : 0.0f;\n"
        << "    for (uint k = k0; k < k1; ++k) {\n"
        << "      const ulong pos = ulong(k) * ulong(Na) + ulong(n);\n"
        << "      const float s0 = wb_v11_fake_quant_nf3(src[0UL * stride + pos], gs0, ig0);\n"
        << "      const float s1 = wb_v11_fake_quant_nf3(src[1UL * stride + pos], gs1, ig1);\n"
        << "      const float s2 = wb_v11_fake_quant_nf3(src[2UL * stride + pos], gs2, ig2);\n"
        << "      const float s3 = wb_v11_fake_quant_nf3(src[3UL * stride + pos], gs3, ig3);\n";
    for (int r = 0; r < mp.rank; ++r) {
      std::string expr = emit_v_lincomb(mp.V, r, 4, "s");
      out << "      dst[" << r << "UL * stride + pos] = "
          << (dst_f16 ? ("half(" + expr + ")") : expr) << ";\n";
    }
    out << "    }\n"
        << "  }\n"
        << "}\n";
  }
}

// ============================================================================
// 5. CUDA In-Pack QAT QuatH 8M Weight-Pack Kernels (FP32, FP16, and BF16!)
// ============================================================================
inline void emit_v11_cuda_qat_pack_h(std::ostringstream& out, const BilinearPlan& mp) {
  out << R"CUDA(
// ----------------------------------------------------------------------------
// Phase 11 (v0.11) CUDA: In-Pack NF4_G32 & NF3_G16 STE QAT in QuatH 8M Pack
//   Supports FP32, FP16 (__half), and native BF16 (__nv_bfloat16, sm_80+)!
// ----------------------------------------------------------------------------
inline dim3 wb_cuda_grid_wbpack_h_8m(uint32_t Ka, uint32_t Na, uint32_t qat_mode) {
  if (qat_mode == WB_QAT_NF3_G16) return dim3(wb_ceil_div(Na, 32U), 1U, 1U);
  return dim3(wb_ceil_div(Na, 32U), wb_ceil_div(Ka, 32U), 1U);
}
inline dim3 wb_cuda_block_wbpack_h_8m(uint32_t qat_mode) {
  return (qat_mode == WB_QAT_NF3_G16) ? dim3(32U, 4U, 1U) : dim3(32U, 1U, 1U);
}

WB_CU_HD float wb_cu_v11_round_f16_scale(float f) {
  uint32_t u = 0U;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000U;
  const int32_t exp = int32_t((u >> 23) & 0xFFU) - 127;
  uint32_t mant = u & 0x7FFFFFU;
  uint32_t h = 0U;
  if (exp == 128) {
    h = sign | 0x7C00U | (mant != 0U ? 0x0200U : 0U);
  } else if (exp > 15) {
    h = sign | 0x7BFFU;
  } else if (exp < -14) {
    if (exp < -24) {
      h = sign;
    } else {
      mant |= 0x800000U;
      const uint32_t sh = uint32_t(-14 - exp + 13);
      const uint32_t hm = (mant + (1U << (sh - 1U))) >> sh;
      h = sign | (hm & 0x3FFU);
    }
  } else {
    const uint32_t he = uint32_t(exp + 15) << 10;
    const uint32_t hm = (mant + 0x1000U) >> 13;
    h = (hm >= 0x400U) ? (sign | (he + 0x400U)) : (sign | he | hm);
  }
  const uint32_t hs = (h & 0x8000U) << 16;
  const uint32_t hexp = (h >> 10) & 0x1FU;
  const uint32_t hmant = h & 0x3FFU;
  uint32_t out_u = 0U;
  if (hexp == 0U) {
    if (hmant == 0U) {
      out_u = hs;
    } else {
      uint32_t m = hmant;
      int32_t e = -14;
      while ((m & 0x400U) == 0U) { m <<= 1; --e; }
      m &= 0x3FFU;
      out_u = hs | (uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (hexp == 31U) {
    out_u = hs | 0x7F800000U | (hmant << 13);
  } else {
    out_u = hs | ((hexp + 112U) << 23) | (hmant << 13);
  }
  float out_f = 0.0f;
  std::memcpy(&out_f, &out_u, 4);
  return out_f;
}

WB_CU_HD float wb_cu_v11_fake_quant_nf4(float w, float sc, float inv_sc) {
  if (sc <= 0.0f) return 0.0f;
  static constexpr float cb[16] = {
      -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
      -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
       0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
       0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
  const float v = w * inv_sc;
  uint32_t best = 7U;
  float best_d = fabsf(v);
  for (uint32_t i = 0U; i < 16U; ++i) {
    const float d = fabsf(v - cb[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return sc * cb[best];
}

WB_CU_HD float wb_cu_v11_fake_quant_nf3(float w, float gsc, float inv_gsc) {
  if (gsc <= 0.0f) return 0.0f;
  static constexpr float cb[8] = {
      -1.0f, -0.6245087f, -0.3513123f, -0.1138941f,
       0.1138941f, 0.3513123f, 0.6245087f, 1.0f};
  const float v = w * inv_gsc;
  uint32_t best = 0U;
  float best_d = fabsf(v - cb[0]);
  for (uint32_t i = 1U; i < 8U; ++i) {
    const float d = fabsf(v - cb[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return gsc * cb[best];
}
)CUDA";

  struct OutKind { const char* name; const char* ty; const char* cvt; bool bf16_guard; };
  const OutKind kinds[3] = {
      {"wb_cuda_wbpack_h_8m_f32",        "float",         "",                  false},
      {"wb_cuda_wbpack_h_8m_f32_to_f16", "__half",        "__float2half",      false},
      {"wb_cuda_wbpack_h_8m_f32_to_bf16","__nv_bfloat16", "__float2bfloat16",  true},
  };
  for (const auto& k : kinds) {
    if (k.bf16_guard) {
      out << "\n#if WB_HAS_CUDA_BF16\n";
    }
    out << "__global__ void " << k.name << "(\n"
        << "    const float* __restrict__ src,\n"
        << "    " << k.ty << "* __restrict__ dst,\n"
        << "    WbQatPackParams p) {\n"
        << "  const uint32_t Ka = p.Ka, Na = p.Na;\n"
        << "  const uint32_t n = blockIdx.x * 32U + threadIdx.x;\n"
        << "  const size_t stride = size_t(Ka) * size_t(Na);\n"
        << "  if (p.qat_mode == WB_QAT_OFF) {\n"
        << "    if (n >= Na) return;\n"
        << "    const uint32_t k0 = blockIdx.y * 32U;\n"
        << "    const uint32_t k1 = (k0 + 32U < Ka) ? (k0 + 32U) : Ka;\n"
        << "    for (uint32_t kk = k0; kk < k1; ++kk) {\n"
        << "      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);\n"
        << "      const float s0 = src[0ULL * stride + pos];\n"
        << "      const float s1 = src[1ULL * stride + pos];\n"
        << "      const float s2 = src[2ULL * stride + pos];\n"
        << "      const float s3 = src[3ULL * stride + pos];\n";
    for (int r = 0; r < mp.rank; ++r) {
      std::string expr = emit_v_lincomb(mp.V, r, 4, "s");
      out << "      dst[" << r << "ULL * stride + pos] = "
          << (k.cvt[0] ? (std::string(k.cvt) + "(" + expr + ")") : expr) << ";\n";
    }
    out << "    }\n"
        << "    return;\n"
        << "  }\n"
        << "  if (p.qat_mode == WB_QAT_NF4_G32) {\n"
        << "    if (n >= Na) return;\n"
        << "    const uint32_t k0 = blockIdx.y * 32U;\n"
        << "    const uint32_t k1 = (k0 + 32U < Ka) ? (k0 + 32U) : Ka;\n"
        << "    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;\n"
        << "    for (uint32_t kk = k0; kk < k1; ++kk) {\n"
        << "      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);\n"
        << "      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > am0) am0 = v0;\n"
        << "      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > am1) am1 = v1;\n"
        << "      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > am2) am2 = v2;\n"
        << "      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > am3) am3 = v3;\n"
        << "    }\n"
        << "    const float sc0 = wb_cu_v11_round_f16_scale(am0), inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;\n"
        << "    const float sc1 = wb_cu_v11_round_f16_scale(am1), inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;\n"
        << "    const float sc2 = wb_cu_v11_round_f16_scale(am2), inv2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;\n"
        << "    const float sc3 = wb_cu_v11_round_f16_scale(am3), inv3 = (sc3 > 0.0f) ? (1.0f / sc3) : 0.0f;\n"
        << "    for (uint32_t kk = k0; kk < k1; ++kk) {\n"
        << "      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);\n"
        << "      const float s0 = wb_cu_v11_fake_quant_nf4(src[0ULL * stride + pos], sc0, inv0);\n"
        << "      const float s1 = wb_cu_v11_fake_quant_nf4(src[1ULL * stride + pos], sc1, inv1);\n"
        << "      const float s2 = wb_cu_v11_fake_quant_nf4(src[2ULL * stride + pos], sc2, inv2);\n"
        << "      const float s3 = wb_cu_v11_fake_quant_nf4(src[3ULL * stride + pos], sc3, inv3);\n";
    for (int r = 0; r < mp.rank; ++r) {
      std::string expr = emit_v_lincomb(mp.V, r, 4, "s");
      out << "      dst[" << r << "ULL * stride + pos] = "
          << (k.cvt[0] ? (std::string(k.cvt) + "(" + expr + ")") : expr) << ";\n";
    }
    out << "    }\n"
        << "    return;\n"
        << "  }\n"
        << "  __shared__ float sh_max[4][4][32];\n"
        << "  float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;\n"
        << "  if (n < Na) {\n"
        << "    for (uint32_t kk = threadIdx.y; kk < Ka; kk += 4U) {\n"
        << "      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);\n"
        << "      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > rm0) rm0 = v0;\n"
        << "      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > rm1) rm1 = v1;\n"
        << "      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > rm2) rm2 = v2;\n"
        << "      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > rm3) rm3 = v3;\n"
        << "    }\n"
        << "  }\n"
        << "  sh_max[0][threadIdx.y][threadIdx.x] = rm0;\n"
        << "  sh_max[1][threadIdx.y][threadIdx.x] = rm1;\n"
        << "  sh_max[2][threadIdx.y][threadIdx.x] = rm2;\n"
        << "  sh_max[3][threadIdx.y][threadIdx.x] = rm3;\n"
        << "  __syncthreads();\n"
        << "  if (n >= Na) return;\n"
        << "  auto max4 = [&](int pl_i) {\n"
        << "    float a = sh_max[pl_i][0][threadIdx.x], b = sh_max[pl_i][1][threadIdx.x];\n"
        << "    float c = sh_max[pl_i][2][threadIdx.x], d = sh_max[pl_i][3][threadIdx.x];\n"
        << "    float ab = (a > b) ? a : b, cd = (c > d) ? c : d;\n"
        << "    return (ab > cd) ? ab : cd;\n"
        << "  };\n"
        << "  const float msc0 = wb_cu_v11_round_f16_scale(max4(0));\n"
        << "  const float msc1 = wb_cu_v11_round_f16_scale(max4(1));\n"
        << "  const float msc2 = wb_cu_v11_round_f16_scale(max4(2));\n"
        << "  const float msc3 = wb_cu_v11_round_f16_scale(max4(3));\n"
        << "  const uint32_t n_groups = (Ka + 15U) / 16U;\n"
        << "  auto q_sub = [](float am, float msc) -> float {\n"
        << "    if (msc <= 0.0f) return 0.0f;\n"
        << "    int u = int(rintf((am / msc) * 255.0f));\n"
        << "    if (u < 0) u = 0; if (u > 255) u = 255;\n"
        << "    return msc * (float(u) / 255.0f);\n"
        << "  };\n"
        << "  for (uint32_t g = threadIdx.y; g < n_groups; g += 4U) {\n"
        << "    const uint32_t k0 = g * 16U;\n"
        << "    const uint32_t k1 = (k0 + 16U < Ka) ? (k0 + 16U) : Ka;\n"
        << "    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;\n"
        << "    for (uint32_t kk = k0; kk < k1; ++kk) {\n"
        << "      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);\n"
        << "      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > am0) am0 = v0;\n"
        << "      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > am1) am1 = v1;\n"
        << "      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > am2) am2 = v2;\n"
        << "      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > am3) am3 = v3;\n"
        << "    }\n"
        << "    const float gs0 = q_sub(am0, msc0), ig0 = (gs0 > 0.0f) ? (1.0f / gs0) : 0.0f;\n"
        << "    const float gs1 = q_sub(am1, msc1), ig1 = (gs1 > 0.0f) ? (1.0f / gs1) : 0.0f;\n"
        << "    const float gs2 = q_sub(am2, msc2), ig2 = (gs2 > 0.0f) ? (1.0f / gs2) : 0.0f;\n"
        << "    const float gs3 = q_sub(am3, msc3), ig3 = (gs3 > 0.0f) ? (1.0f / gs3) : 0.0f;\n"
        << "    for (uint32_t kk = k0; kk < k1; ++kk) {\n"
        << "      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);\n"
        << "      const float s0 = wb_cu_v11_fake_quant_nf3(src[0ULL * stride + pos], gs0, ig0);\n"
        << "      const float s1 = wb_cu_v11_fake_quant_nf3(src[1ULL * stride + pos], gs1, ig1);\n"
        << "      const float s2 = wb_cu_v11_fake_quant_nf3(src[2ULL * stride + pos], gs2, ig2);\n"
        << "      const float s3 = wb_cu_v11_fake_quant_nf3(src[3ULL * stride + pos], gs3, ig3);\n";
    for (int r = 0; r < mp.rank; ++r) {
      std::string expr = emit_v_lincomb(mp.V, r, 4, "s");
      out << "      dst[" << r << "ULL * stride + pos] = "
          << (k.cvt[0] ? (std::string(k.cvt) + "(" + expr + ")") : expr) << ";\n";
    }
    out << "    }\n"
        << "  }\n"
        << "}\n";
    if (k.bf16_guard) {
      out << "#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800\n";
    }
  }
}

}  // namespace v011_ext
}  // namespace wb
