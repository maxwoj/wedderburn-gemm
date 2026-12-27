#pragma once
// ============================================================================
// wedderburn-gemm — Generated Zero-Dependency CPU Reference & ARM64 NEON Header
// Contract Version: v0.1 (C4.3) — AUTO-GENERATED from Stage 0-3 IR
// Includes:
//   - Golden FP64 forward + automatic cyclic-transpose backward (dA, dB)
//   - Single-pass fused ARM64 NEON M=1 streaming GEMV (FP32 & INT8 weights)
//   - ARM64 NEON M=64 chunk prefill GEMM (FP32)
// ============================================================================

#include "wedderburn_abi.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define WB_HAS_NEON 1
#else
#define WB_HAS_NEON 0
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#define WB_HAS_GCD 1
#else
#define WB_HAS_GCD 0
#endif

namespace wb_cpu {

// ----------------------------------------------------------------------------
// Algebra: C (dim=2, signature=C)
// ----------------------------------------------------------------------------

inline void wb_gemm_fwd_c_fp64(
    const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sC; ++idx)
    C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[4] = {0,0,1,1};
  static constexpr int nz_j[4] = {0,1,0,1};
  static constexpr int nz_k[4] = {0,1,1,0};
  static constexpr double nz_v[4] = {1.0,1.0,1.0,-1.0};
  for (size_t e = 0; e < 4; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m) {
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * Ap[m * K + k];
        const double* br = Bp + k * N;
        double* cr = Cp + m * N;
        for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
      }
    }
  }
}

inline void wb_gemm_bwd_dA_c_fp64(
    const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sDA; ++idx)
    dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
  static constexpr int nz_i[4] = {0,0,1,1};
  static constexpr int nz_j[4] = {0,1,0,1};
  static constexpr int nz_k[4] = {0,1,1,0};
  static constexpr double nz_v[4] = {1.0,1.0,1.0,-1.0};
  for (size_t e = 0; e < 4; ++e) {
    const double sc = alpha * nz_v[e];
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    const double* Bp  = B  + size_t(nz_j[e]) * sB;
    double* dAp       = dA + size_t(nz_i[e]) * sDA;
    for (size_t m = 0; m < M; ++m) {
      const double* dcr = dCp + m * N;
      double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N;
        double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_gemm_bwd_dB_c_fp64(
    const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sDB; ++idx)
    dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
  static constexpr int nz_i[4] = {0,0,1,1};
  static constexpr int nz_j[4] = {0,1,0,1};
  static constexpr int nz_k[4] = {0,1,1,0};
  static constexpr double nz_v[4] = {1.0,1.0,1.0,-1.0};
  for (size_t e = 0; e < 4; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap  = A  + size_t(nz_i[e]) * sA;
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    double* dBp       = dB + size_t(nz_j[e]) * sDB;
    for (size_t m = 0; m < M; ++m) {
      const double* ar  = Ap  + m * K;
      const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k];
        double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

// Single-pass register-pinned ARM64 NEON M=1 streaming GEMV (FP32) — reads B ONCE!
// Automatically parallelizes N strips across Apple Silicon P-cores via GCD when N >= 128.
inline void wb_gemv_fwd_c_neon_range(
    const float* x, const float* B, float* y, const WbGemmParams& p,
    size_t n_begin, size_t n_end) {
  const size_t N = p.N, K = p.K;
  const size_t sB = K * N;
  const float alpha = p.alpha, beta = p.beta;
  size_t n0 = n_begin;
#if WB_HAS_NEON
  for (; n0 + 16 <= n_end; n0 += 16) {
    float32x4_t acc_0_0 = vdupq_n_f32(0.0f), acc_0_1 = vdupq_n_f32(0.0f),
                acc_0_2 = vdupq_n_f32(0.0f), acc_0_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_1_0 = vdupq_n_f32(0.0f), acc_1_1 = vdupq_n_f32(0.0f),
                acc_1_2 = vdupq_n_f32(0.0f), acc_1_3 = vdupq_n_f32(0.0f);
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 0 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0);
        const float32x4_t b1 = vld1q_f32(br + 4);
        const float32x4_t b2 = vld1q_f32(br + 8);
        const float32x4_t b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[1 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 1 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0);
        const float32x4_t b1 = vld1q_f32(br + 4);
        const float32x4_t b2 = vld1q_f32(br + 8);
        const float32x4_t b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(-x[1 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
    }
    const float32x4_t va = vdupq_n_f32(alpha);
    const float32x4_t vb = vdupq_n_f32(beta);
    if (beta == 0.0f) {
      float* yp0 = y + 0 * N + n0;
      vst1q_f32(yp0 + 0,  vmulq_f32(acc_0_0, va));
      vst1q_f32(yp0 + 4,  vmulq_f32(acc_0_1, va));
      vst1q_f32(yp0 + 8,  vmulq_f32(acc_0_2, va));
      vst1q_f32(yp0 + 12, vmulq_f32(acc_0_3, va));
      float* yp1 = y + 1 * N + n0;
      vst1q_f32(yp1 + 0,  vmulq_f32(acc_1_0, va));
      vst1q_f32(yp1 + 4,  vmulq_f32(acc_1_1, va));
      vst1q_f32(yp1 + 8,  vmulq_f32(acc_1_2, va));
      vst1q_f32(yp1 + 12, vmulq_f32(acc_1_3, va));
    } else {
      float* yp0 = y + 0 * N + n0;
      vst1q_f32(yp0 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 0),  vb), acc_0_0, va));
      vst1q_f32(yp0 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 4),  vb), acc_0_1, va));
      vst1q_f32(yp0 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 8),  vb), acc_0_2, va));
      vst1q_f32(yp0 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 12), vb), acc_0_3, va));
      float* yp1 = y + 1 * N + n0;
      vst1q_f32(yp1 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 0),  vb), acc_1_0, va));
      vst1q_f32(yp1 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 4),  vb), acc_1_1, va));
      vst1q_f32(yp1 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 8),  vb), acc_1_2, va));
      vst1q_f32(yp1 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 12), vb), acc_1_3, va));
    }
  }
#endif
  for (size_t n = n0; n < n_end; ++n) {
    float acc[2] = {0.0f};
    { float p_acc[2] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = B[0 * sB + k * N + n];
        p_acc[0] += bv * x[0 * K + k];
        p_acc[1] += bv * x[1 * K + k];
      }
      for (int ko = 0; ko < 2; ++ko) acc[ko] += p_acc[ko];
    }
    { float p_acc[2] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = B[1 * sB + k * N + n];
        p_acc[0] -= bv * x[1 * K + k];
        p_acc[1] += bv * x[0 * K + k];
      }
      for (int ko = 0; ko < 2; ++ko) acc[ko] += p_acc[ko];
    }
    for (int ko = 0; ko < 2; ++ko) {
      float& dst = y[size_t(ko) * N + n];
      dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst);
    }
  }
}

inline void wb_gemv_fwd_c_neon(
    const float* x, const float* B, float* y, const WbGemmParams& p) {
#if WB_HAS_GCD
  if (size_t(p.K) * size_t(p.N) >= 160000) {
    constexpr size_t kChunk = 80;  // 5 x 16 NEON strips per GCD task
    const size_t n_tasks = (p.N + kChunk - 1) / kChunk;
    struct Ctx { const float* x; const float* B; float* y; WbGemmParams p; size_t chunk; };
    Ctx ctx{x, B, y, p, kChunk};
    dispatch_apply_f(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,
                     [](void* raw, size_t tid) {
                       const Ctx* c = static_cast<const Ctx*>(raw);
                       size_t b = tid * c->chunk;
                       size_t e = std::min(size_t(c->p.N), b + c->chunk);
                       wb_gemv_fwd_c_neon_range(c->x, c->B, c->y, c->p, b, e);
                     });
    return;
  }
#endif
  wb_gemv_fwd_c_neon_range(x, B, y, p, 0, p.N);
}

// Single-pass register-pinned ARM64 NEON M=1 streaming GEMV (INT8 weights, per-plane scale[d])
inline void wb_gemv_fwd_c_neon_i8_range(
    const float* x, const int8_t* B_q8, const float* B_scale,
    float* y, const WbGemmParams& p, size_t n_begin, size_t n_end) {
  const size_t N = p.N, K = p.K;
  const size_t sB = K * N;
  const float alpha = p.alpha, beta = p.beta;
  size_t n0 = n_begin;
#if WB_HAS_NEON
  for (; n0 + 16 <= n_end; n0 += 16) {
    float32x4_t acc_0_0 = vdupq_n_f32(0.0f), acc_0_1 = vdupq_n_f32(0.0f),
                acc_0_2 = vdupq_n_f32(0.0f), acc_0_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_1_0 = vdupq_n_f32(0.0f), acc_1_1 = vdupq_n_f32(0.0f),
                acc_1_2 = vdupq_n_f32(0.0f), acc_1_3 = vdupq_n_f32(0.0f);
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      const int8_t* Bp = B_q8 + 0 * sB + n0;
      const float sc = B_scale[0];
      for (size_t k = 0; k < K; ++k) {
        const int8x16_t q16 = vld1q_s8(Bp + k * N);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(q16));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(q16));
        const float32x4_t b0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        const float32x4_t b1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        const float32x4_t b2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        const float32x4_t b3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        { const float32x4_t vc = vdupq_n_f32(sc * x[0 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[1 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      const int8_t* Bp = B_q8 + 1 * sB + n0;
      const float sc = B_scale[1];
      for (size_t k = 0; k < K; ++k) {
        const int8x16_t q16 = vld1q_s8(Bp + k * N);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(q16));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(q16));
        const float32x4_t b0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        const float32x4_t b1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        const float32x4_t b2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        const float32x4_t b3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        { const float32x4_t vc = vdupq_n_f32(-sc * x[1 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[0 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
    }
    const float32x4_t va = vdupq_n_f32(alpha);
    const float32x4_t vb = vdupq_n_f32(beta);
    if (beta == 0.0f) {
      float* yp0 = y + 0 * N + n0;
      vst1q_f32(yp0 + 0,  vmulq_f32(acc_0_0, va));
      vst1q_f32(yp0 + 4,  vmulq_f32(acc_0_1, va));
      vst1q_f32(yp0 + 8,  vmulq_f32(acc_0_2, va));
      vst1q_f32(yp0 + 12, vmulq_f32(acc_0_3, va));
      float* yp1 = y + 1 * N + n0;
      vst1q_f32(yp1 + 0,  vmulq_f32(acc_1_0, va));
      vst1q_f32(yp1 + 4,  vmulq_f32(acc_1_1, va));
      vst1q_f32(yp1 + 8,  vmulq_f32(acc_1_2, va));
      vst1q_f32(yp1 + 12, vmulq_f32(acc_1_3, va));
    } else {
      float* yp0 = y + 0 * N + n0;
      vst1q_f32(yp0 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 0),  vb), acc_0_0, va));
      vst1q_f32(yp0 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 4),  vb), acc_0_1, va));
      vst1q_f32(yp0 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 8),  vb), acc_0_2, va));
      vst1q_f32(yp0 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 12), vb), acc_0_3, va));
      float* yp1 = y + 1 * N + n0;
      vst1q_f32(yp1 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 0),  vb), acc_1_0, va));
      vst1q_f32(yp1 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 4),  vb), acc_1_1, va));
      vst1q_f32(yp1 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 8),  vb), acc_1_2, va));
      vst1q_f32(yp1 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 12), vb), acc_1_3, va));
    }
  }
#endif
  for (size_t n = n0; n < n_end; ++n) {
    float acc[2] = {0.0f};
    { const float sc = B_scale[0];
      float p_acc[2] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = float(B_q8[0 * sB + k * N + n]) * sc;
        p_acc[0] += bv * x[0 * K + k];
        p_acc[1] += bv * x[1 * K + k];
      }
      for (int ko = 0; ko < 2; ++ko) acc[ko] += p_acc[ko];
    }
    { const float sc = B_scale[1];
      float p_acc[2] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = float(B_q8[1 * sB + k * N + n]) * sc;
        p_acc[0] -= bv * x[1 * K + k];
        p_acc[1] += bv * x[0 * K + k];
      }
      for (int ko = 0; ko < 2; ++ko) acc[ko] += p_acc[ko];
    }
    for (int ko = 0; ko < 2; ++ko) {
      float& dst = y[size_t(ko) * N + n];
      dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst);
    }
  }
}

inline void wb_gemv_fwd_c_neon_i8(
    const float* x, const int8_t* B_q8, const float* B_scale,
    float* y, const WbGemmParams& p) {
#if WB_HAS_GCD
  if (size_t(p.K) * size_t(p.N) >= 160000) {
    constexpr size_t kChunk = 80;
    const size_t n_tasks = (p.N + kChunk - 1) / kChunk;
    struct Ctx { const float* x; const int8_t* B; const float* sc; float* y; WbGemmParams p; size_t chunk; };
    Ctx ctx{x, B_q8, B_scale, y, p, kChunk};
    dispatch_apply_f(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,
                     [](void* raw, size_t tid) {
                       const Ctx* c = static_cast<const Ctx*>(raw);
                       size_t b = tid * c->chunk;
                       size_t e = std::min(size_t(c->p.N), b + c->chunk);
                       wb_gemv_fwd_c_neon_i8_range(c->x, c->B, c->sc, c->y, c->p, b, e);
                     });
    return;
  }
#endif
  wb_gemv_fwd_c_neon_i8_range(x, B_q8, B_scale, y, p, 0, p.N);
}

// Chunk prefill ARM64 NEON GEMM (FP32, MIN_MUL rank=3)
inline void wb_gemm_fwd_c_neon(
    const float* A, const float* B, float* C, const WbGemmParams& p) {
  if (p.M == 1) { wb_gemv_fwd_c_neon(A, B, C, p); return; }
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t sA = M * K, sB = K * N, sC = M * N;
  const float alpha = p.alpha, beta = p.beta;
  for (size_t idx = 0; idx < 2 * sC; ++idx)
    C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);
  std::vector<float> Ah(sA), Bh(sB), Ph(sC);
  static constexpr float U[3][2] = {
    {1.0f, 0.0f},
    {0.0f, 1.0f},
    {1.0f, 1.0f}
  };
  static constexpr float V[3][2] = {
    {1.0f, 0.0f},
    {0.0f, 1.0f},
    {1.0f, 1.0f}
  };
  static constexpr float W[3][2] = {
    {1.0f, -1.0f},
    {-1.0f, -1.0f},
    {0.0f, 1.0f}
  };
  for (int r = 0; r < 3; ++r) {
    std::fill(Ah.begin(), Ah.end(), 0.0f);
    for (int i = 0; i < 2; ++i) {
      const float u = U[r][i];
      if (u == 0.0f) continue;
      const float* Ap = A + size_t(i) * sA;
      for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx];
    }
    std::fill(Bh.begin(), Bh.end(), 0.0f);
    for (int j = 0; j < 2; ++j) {
      const float v = V[r][j];
      if (v == 0.0f) continue;
      const float* Bp = B + size_t(j) * sB;
      for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx];
    }
    std::fill(Ph.begin(), Ph.end(), 0.0f);
    for (size_t m = 0; m < M; ++m) {
      float* pr = Ph.data() + m * N;
      for (size_t k = 0; k < K; ++k) {
        const float av = Ah[m * K + k];
        const float* br = Bh.data() + k * N;
#if WB_HAS_NEON
        const float32x4_t va = vdupq_n_f32(av);
        size_t n = 0;
        for (; n + 16 <= N; n += 16) {
          vst1q_f32(pr + n + 0,  vfmaq_f32(vld1q_f32(pr + n + 0),  vld1q_f32(br + n + 0),  va));
          vst1q_f32(pr + n + 4,  vfmaq_f32(vld1q_f32(pr + n + 4),  vld1q_f32(br + n + 4),  va));
          vst1q_f32(pr + n + 8,  vfmaq_f32(vld1q_f32(pr + n + 8),  vld1q_f32(br + n + 8),  va));
          vst1q_f32(pr + n + 12, vfmaq_f32(vld1q_f32(pr + n + 12), vld1q_f32(br + n + 12), va));
        }
        for (; n + 4 <= N; n += 4) {
          vst1q_f32(pr + n, vfmaq_f32(vld1q_f32(pr + n), vld1q_f32(br + n), va));
        }
        for (; n < N; ++n) pr[n] += av * br[n];
#else
        for (size_t n = 0; n < N; ++n) pr[n] += av * br[n];
#endif
      }
    }
    for (int k = 0; k < 2; ++k) {
      const float w = alpha * W[r][k];
      if (w == 0.0f) continue;
      float* Cp = C + size_t(k) * sC;
      for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx];
    }
  }
}

// ----------------------------------------------------------------------------
// Algebra: H (dim=4, signature=H)
// ----------------------------------------------------------------------------

inline void wb_gemm_fwd_h_fp64(
    const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 4 * sC; ++idx)
    C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[16] = {0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3};
  static constexpr int nz_j[16] = {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  static constexpr int nz_k[16] = {0,1,2,3,1,0,3,2,2,3,0,1,3,2,1,0};
  static constexpr double nz_v[16] = {1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 16; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m) {
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * Ap[m * K + k];
        const double* br = Bp + k * N;
        double* cr = Cp + m * N;
        for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
      }
    }
  }
}

inline void wb_gemm_bwd_dA_h_fp64(
    const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 4 * sDA; ++idx)
    dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
  static constexpr int nz_i[16] = {0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3};
  static constexpr int nz_j[16] = {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  static constexpr int nz_k[16] = {0,1,2,3,1,0,3,2,2,3,0,1,3,2,1,0};
  static constexpr double nz_v[16] = {1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 16; ++e) {
    const double sc = alpha * nz_v[e];
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    const double* Bp  = B  + size_t(nz_j[e]) * sB;
    double* dAp       = dA + size_t(nz_i[e]) * sDA;
    for (size_t m = 0; m < M; ++m) {
      const double* dcr = dCp + m * N;
      double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N;
        double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_gemm_bwd_dB_h_fp64(
    const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 4 * sDB; ++idx)
    dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
  static constexpr int nz_i[16] = {0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3};
  static constexpr int nz_j[16] = {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  static constexpr int nz_k[16] = {0,1,2,3,1,0,3,2,2,3,0,1,3,2,1,0};
  static constexpr double nz_v[16] = {1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 16; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap  = A  + size_t(nz_i[e]) * sA;
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    double* dBp       = dB + size_t(nz_j[e]) * sDB;
    for (size_t m = 0; m < M; ++m) {
      const double* ar  = Ap  + m * K;
      const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k];
        double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

// Single-pass register-pinned ARM64 NEON M=1 streaming GEMV (FP32) — reads B ONCE!
// Automatically parallelizes N strips across Apple Silicon P-cores via GCD when N >= 128.
inline void wb_gemv_fwd_h_neon_range(
    const float* x, const float* B, float* y, const WbGemmParams& p,
    size_t n_begin, size_t n_end) {
  const size_t N = p.N, K = p.K;
  const size_t sB = K * N;
  const float alpha = p.alpha, beta = p.beta;
  size_t n0 = n_begin;
#if WB_HAS_NEON
  for (; n0 + 16 <= n_end; n0 += 16) {
    float32x4_t acc_0_0 = vdupq_n_f32(0.0f), acc_0_1 = vdupq_n_f32(0.0f),
                acc_0_2 = vdupq_n_f32(0.0f), acc_0_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_1_0 = vdupq_n_f32(0.0f), acc_1_1 = vdupq_n_f32(0.0f),
                acc_1_2 = vdupq_n_f32(0.0f), acc_1_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_2_0 = vdupq_n_f32(0.0f), acc_2_1 = vdupq_n_f32(0.0f),
                acc_2_2 = vdupq_n_f32(0.0f), acc_2_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_3_0 = vdupq_n_f32(0.0f), acc_3_1 = vdupq_n_f32(0.0f),
                acc_3_2 = vdupq_n_f32(0.0f), acc_3_3 = vdupq_n_f32(0.0f);
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f),
                  p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f),
                  p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 0 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0);
        const float32x4_t b1 = vld1q_f32(br + 4);
        const float32x4_t b2 = vld1q_f32(br + 8);
        const float32x4_t b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[1 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[2 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc);
          p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc);
          p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[3 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc);
          p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc);
          p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0);
      acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2);
      acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0);
      acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2);
      acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f),
                  p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f),
                  p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 1 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0);
        const float32x4_t b1 = vld1q_f32(br + 4);
        const float32x4_t b2 = vld1q_f32(br + 8);
        const float32x4_t b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(-x[1 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[3 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc);
          p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc);
          p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-x[2 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc);
          p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc);
          p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0);
      acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2);
      acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0);
      acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2);
      acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f),
                  p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f),
                  p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 2 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0);
        const float32x4_t b1 = vld1q_f32(br + 4);
        const float32x4_t b2 = vld1q_f32(br + 8);
        const float32x4_t b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(-x[2 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-x[3 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc);
          p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc);
          p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[1 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc);
          p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc);
          p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0);
      acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2);
      acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0);
      acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2);
      acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f),
                  p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f),
                  p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 3 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0);
        const float32x4_t b1 = vld1q_f32(br + 4);
        const float32x4_t b2 = vld1q_f32(br + 8);
        const float32x4_t b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(-x[3 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[2 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-x[1 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc);
          p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc);
          p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc);
          p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc);
          p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0);
      acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2);
      acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0);
      acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2);
      acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    const float32x4_t va = vdupq_n_f32(alpha);
    const float32x4_t vb = vdupq_n_f32(beta);
    if (beta == 0.0f) {
      float* yp0 = y + 0 * N + n0;
      vst1q_f32(yp0 + 0,  vmulq_f32(acc_0_0, va));
      vst1q_f32(yp0 + 4,  vmulq_f32(acc_0_1, va));
      vst1q_f32(yp0 + 8,  vmulq_f32(acc_0_2, va));
      vst1q_f32(yp0 + 12, vmulq_f32(acc_0_3, va));
      float* yp1 = y + 1 * N + n0;
      vst1q_f32(yp1 + 0,  vmulq_f32(acc_1_0, va));
      vst1q_f32(yp1 + 4,  vmulq_f32(acc_1_1, va));
      vst1q_f32(yp1 + 8,  vmulq_f32(acc_1_2, va));
      vst1q_f32(yp1 + 12, vmulq_f32(acc_1_3, va));
      float* yp2 = y + 2 * N + n0;
      vst1q_f32(yp2 + 0,  vmulq_f32(acc_2_0, va));
      vst1q_f32(yp2 + 4,  vmulq_f32(acc_2_1, va));
      vst1q_f32(yp2 + 8,  vmulq_f32(acc_2_2, va));
      vst1q_f32(yp2 + 12, vmulq_f32(acc_2_3, va));
      float* yp3 = y + 3 * N + n0;
      vst1q_f32(yp3 + 0,  vmulq_f32(acc_3_0, va));
      vst1q_f32(yp3 + 4,  vmulq_f32(acc_3_1, va));
      vst1q_f32(yp3 + 8,  vmulq_f32(acc_3_2, va));
      vst1q_f32(yp3 + 12, vmulq_f32(acc_3_3, va));
    } else {
      float* yp0 = y + 0 * N + n0;
      vst1q_f32(yp0 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 0),  vb), acc_0_0, va));
      vst1q_f32(yp0 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 4),  vb), acc_0_1, va));
      vst1q_f32(yp0 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 8),  vb), acc_0_2, va));
      vst1q_f32(yp0 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 12), vb), acc_0_3, va));
      float* yp1 = y + 1 * N + n0;
      vst1q_f32(yp1 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 0),  vb), acc_1_0, va));
      vst1q_f32(yp1 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 4),  vb), acc_1_1, va));
      vst1q_f32(yp1 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 8),  vb), acc_1_2, va));
      vst1q_f32(yp1 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 12), vb), acc_1_3, va));
      float* yp2 = y + 2 * N + n0;
      vst1q_f32(yp2 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp2 + 0),  vb), acc_2_0, va));
      vst1q_f32(yp2 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp2 + 4),  vb), acc_2_1, va));
      vst1q_f32(yp2 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp2 + 8),  vb), acc_2_2, va));
      vst1q_f32(yp2 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp2 + 12), vb), acc_2_3, va));
      float* yp3 = y + 3 * N + n0;
      vst1q_f32(yp3 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp3 + 0),  vb), acc_3_0, va));
      vst1q_f32(yp3 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp3 + 4),  vb), acc_3_1, va));
      vst1q_f32(yp3 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp3 + 8),  vb), acc_3_2, va));
      vst1q_f32(yp3 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp3 + 12), vb), acc_3_3, va));
    }
  }
#endif
  for (size_t n = n0; n < n_end; ++n) {
    float acc[4] = {0.0f};
    { float p_acc[4] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = B[0 * sB + k * N + n];
        p_acc[0] += bv * x[0 * K + k];
        p_acc[1] += bv * x[1 * K + k];
        p_acc[2] += bv * x[2 * K + k];
        p_acc[3] += bv * x[3 * K + k];
      }
      for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko];
    }
    { float p_acc[4] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = B[1 * sB + k * N + n];
        p_acc[0] -= bv * x[1 * K + k];
        p_acc[1] += bv * x[0 * K + k];
        p_acc[2] += bv * x[3 * K + k];
        p_acc[3] -= bv * x[2 * K + k];
      }
      for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko];
    }
    { float p_acc[4] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = B[2 * sB + k * N + n];
        p_acc[0] -= bv * x[2 * K + k];
        p_acc[1] -= bv * x[3 * K + k];
        p_acc[2] += bv * x[0 * K + k];
        p_acc[3] += bv * x[1 * K + k];
      }
      for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko];
    }
    { float p_acc[4] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = B[3 * sB + k * N + n];
        p_acc[0] -= bv * x[3 * K + k];
        p_acc[1] += bv * x[2 * K + k];
        p_acc[2] -= bv * x[1 * K + k];
        p_acc[3] += bv * x[0 * K + k];
      }
      for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko];
    }
    for (int ko = 0; ko < 4; ++ko) {
      float& dst = y[size_t(ko) * N + n];
      dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst);
    }
  }
}

inline void wb_gemv_fwd_h_neon(
    const float* x, const float* B, float* y, const WbGemmParams& p) {
#if WB_HAS_GCD
  if (size_t(p.K) * size_t(p.N) >= 160000) {
    constexpr size_t kChunk = 80;  // 5 x 16 NEON strips per GCD task
    const size_t n_tasks = (p.N + kChunk - 1) / kChunk;
    struct Ctx { const float* x; const float* B; float* y; WbGemmParams p; size_t chunk; };
    Ctx ctx{x, B, y, p, kChunk};
    dispatch_apply_f(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,
                     [](void* raw, size_t tid) {
                       const Ctx* c = static_cast<const Ctx*>(raw);
                       size_t b = tid * c->chunk;
                       size_t e = std::min(size_t(c->p.N), b + c->chunk);
                       wb_gemv_fwd_h_neon_range(c->x, c->B, c->y, c->p, b, e);
                     });
    return;
  }
#endif
  wb_gemv_fwd_h_neon_range(x, B, y, p, 0, p.N);
}

// Single-pass register-pinned ARM64 NEON M=1 streaming GEMV (INT8 weights, per-plane scale[d])
inline void wb_gemv_fwd_h_neon_i8_range(
    const float* x, const int8_t* B_q8, const float* B_scale,
    float* y, const WbGemmParams& p, size_t n_begin, size_t n_end) {
  const size_t N = p.N, K = p.K;
  const size_t sB = K * N;
  const float alpha = p.alpha, beta = p.beta;
  size_t n0 = n_begin;
#if WB_HAS_NEON
  for (; n0 + 16 <= n_end; n0 += 16) {
    float32x4_t acc_0_0 = vdupq_n_f32(0.0f), acc_0_1 = vdupq_n_f32(0.0f),
                acc_0_2 = vdupq_n_f32(0.0f), acc_0_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_1_0 = vdupq_n_f32(0.0f), acc_1_1 = vdupq_n_f32(0.0f),
                acc_1_2 = vdupq_n_f32(0.0f), acc_1_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_2_0 = vdupq_n_f32(0.0f), acc_2_1 = vdupq_n_f32(0.0f),
                acc_2_2 = vdupq_n_f32(0.0f), acc_2_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_3_0 = vdupq_n_f32(0.0f), acc_3_1 = vdupq_n_f32(0.0f),
                acc_3_2 = vdupq_n_f32(0.0f), acc_3_3 = vdupq_n_f32(0.0f);
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f),
                  p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f),
                  p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const int8_t* Bp = B_q8 + 0 * sB + n0;
      const float sc = B_scale[0];
      for (size_t k = 0; k < K; ++k) {
        const int8x16_t q16 = vld1q_s8(Bp + k * N);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(q16));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(q16));
        const float32x4_t b0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        const float32x4_t b1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        const float32x4_t b2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        const float32x4_t b3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        { const float32x4_t vc = vdupq_n_f32(sc * x[0 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[1 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[2 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc);
          p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc);
          p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[3 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc);
          p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc);
          p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0);
      acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2);
      acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0);
      acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2);
      acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f),
                  p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f),
                  p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const int8_t* Bp = B_q8 + 1 * sB + n0;
      const float sc = B_scale[1];
      for (size_t k = 0; k < K; ++k) {
        const int8x16_t q16 = vld1q_s8(Bp + k * N);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(q16));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(q16));
        const float32x4_t b0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        const float32x4_t b1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        const float32x4_t b2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        const float32x4_t b3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        { const float32x4_t vc = vdupq_n_f32(-sc * x[1 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[0 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[3 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc);
          p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc);
          p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-sc * x[2 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc);
          p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc);
          p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0);
      acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2);
      acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0);
      acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2);
      acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f),
                  p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f),
                  p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const int8_t* Bp = B_q8 + 2 * sB + n0;
      const float sc = B_scale[2];
      for (size_t k = 0; k < K; ++k) {
        const int8x16_t q16 = vld1q_s8(Bp + k * N);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(q16));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(q16));
        const float32x4_t b0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        const float32x4_t b1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        const float32x4_t b2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        const float32x4_t b3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        { const float32x4_t vc = vdupq_n_f32(-sc * x[2 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-sc * x[3 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[0 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc);
          p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc);
          p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[1 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc);
          p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc);
          p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0);
      acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2);
      acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0);
      acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2);
      acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f),
                  p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f),
                  p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f),
                  p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f),
                  p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const int8_t* Bp = B_q8 + 3 * sB + n0;
      const float sc = B_scale[3];
      for (size_t k = 0; k < K; ++k) {
        const int8x16_t q16 = vld1q_s8(Bp + k * N);
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(q16));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(q16));
        const float32x4_t b0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        const float32x4_t b1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        const float32x4_t b2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        const float32x4_t b3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        { const float32x4_t vc = vdupq_n_f32(-sc * x[3 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc);
          p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc);
          p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[2 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc);
          p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc);
          p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-sc * x[1 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc);
          p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc);
          p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(sc * x[0 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc);
          p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc);
          p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0);
      acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2);
      acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0);
      acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2);
      acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0);
      acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2);
      acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0);
      acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2);
      acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    const float32x4_t va = vdupq_n_f32(alpha);
    const float32x4_t vb = vdupq_n_f32(beta);
    if (beta == 0.0f) {
      float* yp0 = y + 0 * N + n0;
      vst1q_f32(yp0 + 0,  vmulq_f32(acc_0_0, va));
      vst1q_f32(yp0 + 4,  vmulq_f32(acc_0_1, va));
      vst1q_f32(yp0 + 8,  vmulq_f32(acc_0_2, va));
      vst1q_f32(yp0 + 12, vmulq_f32(acc_0_3, va));
      float* yp1 = y + 1 * N + n0;
      vst1q_f32(yp1 + 0,  vmulq_f32(acc_1_0, va));
      vst1q_f32(yp1 + 4,  vmulq_f32(acc_1_1, va));
      vst1q_f32(yp1 + 8,  vmulq_f32(acc_1_2, va));
      vst1q_f32(yp1 + 12, vmulq_f32(acc_1_3, va));
      float* yp2 = y + 2 * N + n0;
      vst1q_f32(yp2 + 0,  vmulq_f32(acc_2_0, va));
      vst1q_f32(yp2 + 4,  vmulq_f32(acc_2_1, va));
      vst1q_f32(yp2 + 8,  vmulq_f32(acc_2_2, va));
      vst1q_f32(yp2 + 12, vmulq_f32(acc_2_3, va));
      float* yp3 = y + 3 * N + n0;
      vst1q_f32(yp3 + 0,  vmulq_f32(acc_3_0, va));
      vst1q_f32(yp3 + 4,  vmulq_f32(acc_3_1, va));
      vst1q_f32(yp3 + 8,  vmulq_f32(acc_3_2, va));
      vst1q_f32(yp3 + 12, vmulq_f32(acc_3_3, va));
    } else {
      float* yp0 = y + 0 * N + n0;
      vst1q_f32(yp0 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 0),  vb), acc_0_0, va));
      vst1q_f32(yp0 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 4),  vb), acc_0_1, va));
      vst1q_f32(yp0 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 8),  vb), acc_0_2, va));
      vst1q_f32(yp0 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp0 + 12), vb), acc_0_3, va));
      float* yp1 = y + 1 * N + n0;
      vst1q_f32(yp1 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 0),  vb), acc_1_0, va));
      vst1q_f32(yp1 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 4),  vb), acc_1_1, va));
      vst1q_f32(yp1 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 8),  vb), acc_1_2, va));
      vst1q_f32(yp1 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp1 + 12), vb), acc_1_3, va));
      float* yp2 = y + 2 * N + n0;
      vst1q_f32(yp2 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp2 + 0),  vb), acc_2_0, va));
      vst1q_f32(yp2 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp2 + 4),  vb), acc_2_1, va));
      vst1q_f32(yp2 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp2 + 8),  vb), acc_2_2, va));
      vst1q_f32(yp2 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp2 + 12), vb), acc_2_3, va));
      float* yp3 = y + 3 * N + n0;
      vst1q_f32(yp3 + 0,  vfmaq_f32(vmulq_f32(vld1q_f32(yp3 + 0),  vb), acc_3_0, va));
      vst1q_f32(yp3 + 4,  vfmaq_f32(vmulq_f32(vld1q_f32(yp3 + 4),  vb), acc_3_1, va));
      vst1q_f32(yp3 + 8,  vfmaq_f32(vmulq_f32(vld1q_f32(yp3 + 8),  vb), acc_3_2, va));
      vst1q_f32(yp3 + 12, vfmaq_f32(vmulq_f32(vld1q_f32(yp3 + 12), vb), acc_3_3, va));
    }
  }
#endif
  for (size_t n = n0; n < n_end; ++n) {
    float acc[4] = {0.0f};
    { const float sc = B_scale[0];
      float p_acc[4] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = float(B_q8[0 * sB + k * N + n]) * sc;
        p_acc[0] += bv * x[0 * K + k];
        p_acc[1] += bv * x[1 * K + k];
        p_acc[2] += bv * x[2 * K + k];
        p_acc[3] += bv * x[3 * K + k];
      }
      for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko];
    }
    { const float sc = B_scale[1];
      float p_acc[4] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = float(B_q8[1 * sB + k * N + n]) * sc;
        p_acc[0] -= bv * x[1 * K + k];
        p_acc[1] += bv * x[0 * K + k];
        p_acc[2] += bv * x[3 * K + k];
        p_acc[3] -= bv * x[2 * K + k];
      }
      for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko];
    }
    { const float sc = B_scale[2];
      float p_acc[4] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = float(B_q8[2 * sB + k * N + n]) * sc;
        p_acc[0] -= bv * x[2 * K + k];
        p_acc[1] -= bv * x[3 * K + k];
        p_acc[2] += bv * x[0 * K + k];
        p_acc[3] += bv * x[1 * K + k];
      }
      for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko];
    }
    { const float sc = B_scale[3];
      float p_acc[4] = {0.0f};
      for (size_t k = 0; k < K; ++k) {
        const float bv = float(B_q8[3 * sB + k * N + n]) * sc;
        p_acc[0] -= bv * x[3 * K + k];
        p_acc[1] += bv * x[2 * K + k];
        p_acc[2] -= bv * x[1 * K + k];
        p_acc[3] += bv * x[0 * K + k];
      }
      for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko];
    }
    for (int ko = 0; ko < 4; ++ko) {
      float& dst = y[size_t(ko) * N + n];
      dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst);
    }
  }
}

inline void wb_gemv_fwd_h_neon_i8(
    const float* x, const int8_t* B_q8, const float* B_scale,
    float* y, const WbGemmParams& p) {
#if WB_HAS_GCD
  if (size_t(p.K) * size_t(p.N) >= 160000) {
    constexpr size_t kChunk = 80;
    const size_t n_tasks = (p.N + kChunk - 1) / kChunk;
    struct Ctx { const float* x; const int8_t* B; const float* sc; float* y; WbGemmParams p; size_t chunk; };
    Ctx ctx{x, B_q8, B_scale, y, p, kChunk};
    dispatch_apply_f(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,
                     [](void* raw, size_t tid) {
                       const Ctx* c = static_cast<const Ctx*>(raw);
                       size_t b = tid * c->chunk;
                       size_t e = std::min(size_t(c->p.N), b + c->chunk);
                       wb_gemv_fwd_h_neon_i8_range(c->x, c->B, c->sc, c->y, c->p, b, e);
                     });
    return;
  }
#endif
  wb_gemv_fwd_h_neon_i8_range(x, B_q8, B_scale, y, p, 0, p.N);
}

// Chunk prefill ARM64 NEON GEMM (FP32, MIN_MUL rank=8)
inline void wb_gemm_fwd_h_neon(
    const float* A, const float* B, float* C, const WbGemmParams& p) {
  if (p.M == 1) { wb_gemv_fwd_h_neon(A, B, C, p); return; }
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t sA = M * K, sB = K * N, sC = M * N;
  const float alpha = p.alpha, beta = p.beta;
  for (size_t idx = 0; idx < 4 * sC; ++idx)
    C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);
  std::vector<float> Ah(sA), Bh(sB), Ph(sC);
  static constexpr float U[8][4] = {
    {1.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, -1.0f, 1.0f},
    {-1.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 1.0f, 1.0f},
    {0.0f, 1.0f, 0.0f, 1.0f},
    {0.0f, 1.0f, 0.0f, -1.0f},
    {1.0f, 0.0f, 1.0f, 0.0f},
    {1.0f, 0.0f, -1.0f, 0.0f}
  };
  static constexpr float V[8][4] = {
    {1.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 1.0f, -1.0f},
    {0.0f, 0.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 1.0f, 1.0f, 0.0f},
    {0.0f, 1.0f, -1.0f, 0.0f},
    {1.0f, 0.0f, 0.0f, -1.0f},
    {1.0f, 0.0f, 0.0f, 1.0f}
  };
  static constexpr float W[8][4] = {
    {0.0f, 1.0f, 0.0f, 0.0f},
    {1.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, -1.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, -1.0f},
    {-0.5f, -0.5f, 0.5f, 0.5f},
    {-0.5f, -0.5f, -0.5f, -0.5f},
    {0.5f, -0.5f, 0.5f, -0.5f},
    {0.5f, -0.5f, -0.5f, 0.5f}
  };
  for (int r = 0; r < 8; ++r) {
    std::fill(Ah.begin(), Ah.end(), 0.0f);
    for (int i = 0; i < 4; ++i) {
      const float u = U[r][i];
      if (u == 0.0f) continue;
      const float* Ap = A + size_t(i) * sA;
      for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx];
    }
    std::fill(Bh.begin(), Bh.end(), 0.0f);
    for (int j = 0; j < 4; ++j) {
      const float v = V[r][j];
      if (v == 0.0f) continue;
      const float* Bp = B + size_t(j) * sB;
      for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx];
    }
    std::fill(Ph.begin(), Ph.end(), 0.0f);
    for (size_t m = 0; m < M; ++m) {
      float* pr = Ph.data() + m * N;
      for (size_t k = 0; k < K; ++k) {
        const float av = Ah[m * K + k];
        const float* br = Bh.data() + k * N;
#if WB_HAS_NEON
        const float32x4_t va = vdupq_n_f32(av);
        size_t n = 0;
        for (; n + 16 <= N; n += 16) {
          vst1q_f32(pr + n + 0,  vfmaq_f32(vld1q_f32(pr + n + 0),  vld1q_f32(br + n + 0),  va));
          vst1q_f32(pr + n + 4,  vfmaq_f32(vld1q_f32(pr + n + 4),  vld1q_f32(br + n + 4),  va));
          vst1q_f32(pr + n + 8,  vfmaq_f32(vld1q_f32(pr + n + 8),  vld1q_f32(br + n + 8),  va));
          vst1q_f32(pr + n + 12, vfmaq_f32(vld1q_f32(pr + n + 12), vld1q_f32(br + n + 12), va));
        }
        for (; n + 4 <= N; n += 4) {
          vst1q_f32(pr + n, vfmaq_f32(vld1q_f32(pr + n), vld1q_f32(br + n), va));
        }
        for (; n < N; ++n) pr[n] += av * br[n];
#else
        for (size_t n = 0; n < N; ++n) pr[n] += av * br[n];
#endif
      }
    }
    for (int k = 0; k < 4; ++k) {
      const float w = alpha * W[r][k];
      if (w == 0.0f) continue;
      float* Cp = C + size_t(k) * sC;
      for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx];
    }
  }
}

}  // namespace wb_cpu
