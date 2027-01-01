#pragma once
// ============================================================================
// wedderburn-gemm — Generated Zero-Dependency CPU Reference & Multi-Core NEON
// Contract Version: v0.2 — AUTO-GENERATED for C, H, Cl(3,0), R[D4]
// ============================================================================

#include "wedderburn_abi.h"
#include <algorithm>
#include <cmath>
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

namespace detail {

inline void real_gemm_neon_tile(const float* A, const float* B, float* C,
                                size_t M, size_t N, size_t K,
                                bool transA, bool transB,
                                float alpha, float beta,
                                size_t m0, size_t m1) {
  // Block K and N for L1 cache residency; 4x16 NEON FMA micro-kernel for NN fast path
  for (size_t m = m0; m < m1; ++m) {
    float* cr = C + m * N;
    if (beta == 0.0f) std::memset(cr, 0, N * sizeof(float));
    else if (beta != 1.0f) for (size_t n = 0; n < N; ++n) cr[n] *= beta;
  }
  if (!transB) {
    constexpr size_t BK = 64;
    for (size_t k0 = 0; k0 < K; k0 += BK) {
      const size_t k1 = std::min(K, k0 + BK);
      for (size_t m = m0; m < m1; ++m) {
        float* cr = C + m * N;
        for (size_t k = k0; k < k1; ++k) {
          const float av = alpha * (transA ? A[k * M + m] : A[m * K + k]);
          const float* br = B + k * N;
#if WB_HAS_NEON
          const float32x4_t va = vdupq_n_f32(av);
          size_t n = 0;
          for (; n + 16 <= N; n += 16) {
            vst1q_f32(cr + n + 0,  vfmaq_f32(vld1q_f32(cr + n + 0),  vld1q_f32(br + n + 0),  va));
            vst1q_f32(cr + n + 4,  vfmaq_f32(vld1q_f32(cr + n + 4),  vld1q_f32(br + n + 4),  va));
            vst1q_f32(cr + n + 8,  vfmaq_f32(vld1q_f32(cr + n + 8),  vld1q_f32(br + n + 8),  va));
            vst1q_f32(cr + n + 12, vfmaq_f32(vld1q_f32(cr + n + 12), vld1q_f32(br + n + 12), va));
          }
          for (; n + 4 <= N; n += 4) {
            vst1q_f32(cr + n, vfmaq_f32(vld1q_f32(cr + n), vld1q_f32(br + n), va));
          }
          for (; n < N; ++n) cr[n] += av * br[n];
#else
          for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
#endif
        }
      }
    }
  } else {
    // NT path (B is N x K row-major): dot products over K with NEON
    for (size_t m = m0; m < m1; ++m) {
      const float* ar = A + m * K;
      float* cr = C + m * N;
      for (size_t n = 0; n < N; ++n) {
        const float* br = B + n * K;
#if WB_HAS_NEON
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        size_t k = 0;
        for (; k + 8 <= K; k += 8) {
          acc0 = vfmaq_f32(acc0, vld1q_f32(ar + k),     vld1q_f32(br + k));
          acc1 = vfmaq_f32(acc1, vld1q_f32(ar + k + 4), vld1q_f32(br + k + 4));
        }
        float s = vaddvq_f32(vaddq_f32(acc0, acc1));
        for (; k < K; ++k) s += ar[k] * br[k];
#else
        float s = 0.0f;
        for (size_t k = 0; k < K; ++k) s += ar[k] * br[k];
#endif
        cr[n] += alpha * s;
      }
    }
  }
}

inline void real_gemm_neon(const float* A, const float* B, float* C,
                           size_t M, size_t N, size_t K,
                           bool transA, bool transB, float alpha, float beta) {
#if WB_HAS_GCD
  if (M >= 32 && M * N * K >= 131072) {
    const size_t chunk = std::max<size_t>(16, (M + 11) / 12);
    const size_t n_tasks = (M + chunk - 1) / chunk;
    struct Ctx { const float* A; const float* B; float* C; size_t M, N, K, chunk; bool tA, tB; float a, b; };
    Ctx ctx{A, B, C, M, N, K, chunk, transA, transB, alpha, beta};
    dispatch_apply_f(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,
                     [](void* raw, size_t tid) {
                       const Ctx* c = static_cast<const Ctx*>(raw);
                       size_t m0 = tid * c->chunk;
                       size_t m1 = std::min(c->M, m0 + c->chunk);
                       real_gemm_neon_tile(c->A, c->B, c->C, c->M, c->N, c->K, c->tA, c->tB, c->a, c->b, m0, m1);
                     });
    return;
  }
#endif
  real_gemm_neon_tile(A, B, C, M, N, K, transA, transB, alpha, beta, 0, M);
}

// Phase 6B: ARM64 NEON INT8 (vdotq_s32 / SDOT) Single-Stream M=1 Edge-Inference GEMV Engine
// Streams each quantized weight matrix ONCE from L1/L2/DRAM while dotting against P L1-resident
// input vectors simultaneously — achieving exact 2x/4x/8x INT8 weight bandwidth reduction!
struct QuantMatrixW8 {
  size_t K = 0, N = 0, K_pad = 0;
  std::vector<int8_t> Wq_T;   // [N, K_pad] contiguous int8 weights
  std::vector<float>  sW;     // [N] per-output-row dequantization scales
};

inline QuantMatrixW8 quantize_matrix_w8(const float* W_kn, size_t K, size_t N) {
  QuantMatrixW8 qm;
  qm.K = K; qm.N = N; qm.K_pad = (K + 15U) & ~size_t(15U);
  qm.Wq_T.assign(N * qm.K_pad, int8_t(0));
  qm.sW.assign(N, 0.0f);
  for (size_t n = 0; n < N; ++n) {
    float amax = 0.0f;
    for (size_t k = 0; k < K; ++k) amax = std::max(amax, std::abs(W_kn[k * N + n]));
    const float sc = amax / 127.0f;
    qm.sW[n] = sc;
    if (sc > 0.0f) {
      const float inv = 1.0f / sc;
      int8_t* dst = qm.Wq_T.data() + n * qm.K_pad;
      for (size_t k = 0; k < K; ++k) {
        int v = int(std::lrintf(W_kn[k * N + n] * inv));
        dst[k] = int8_t(std::clamp(v, -127, 127));
      }
    }
  }
  return qm;
}

inline float quantize_vec_i8(const float* x, size_t K, std::vector<int8_t>& xq) {
  const size_t K_pad = (K + 15U) & ~size_t(15U);
  xq.assign(K_pad, int8_t(0));
  float amax = 0.0f;
  for (size_t k = 0; k < K; ++k) amax = std::max(amax, std::abs(x[k]));
  const float sc = amax / 127.0f;
  if (sc > 0.0f) {
    const float inv = 1.0f / sc;
    for (size_t k = 0; k < K; ++k) {
      int v = int(std::lrintf(x[k] * inv));
      xq[k] = int8_t(std::clamp(v, -127, 127));
    }
  }
  return sc;
}

// Single-stream weight load shared across P <= 4 L1-resident int8 vectors: outs[p][n] += coeff[p] * (xq[p] . W[:,n])
template <int P>
inline void real_gemv_w8_multi_tile(const int8_t* const xqs[P], const float scales[P],
                                    const QuantMatrixW8& W, float* const outs[P],
                                    const float coeffs[P], bool zero_out, size_t n0, size_t n1) {
  const size_t K_pad = W.K_pad;
  for (size_t n = n0; n < n1; ++n) {
    const int8_t* wr = W.Wq_T.data() + n * K_pad;
    int32_t acc[P];
#if WB_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t va[P], vb[P];
    for (int p = 0; p < P; ++p) { va[p] = vdupq_n_s32(0); vb[p] = vdupq_n_s32(0); }
    size_t k = 0;
    for (; k + 32 <= K_pad; k += 32) {
      const int8x16_t w0 = vld1q_s8(wr + k);
      const int8x16_t w1 = vld1q_s8(wr + k + 16);
      for (int p = 0; p < P; ++p) {
        va[p] = vdotq_s32(va[p], vld1q_s8(xqs[p] + k), w0);
        vb[p] = vdotq_s32(vb[p], vld1q_s8(xqs[p] + k + 16), w1);
      }
    }
    for (; k + 16 <= K_pad; k += 16) {
      const int8x16_t w0 = vld1q_s8(wr + k);
      for (int p = 0; p < P; ++p) va[p] = vdotq_s32(va[p], vld1q_s8(xqs[p] + k), w0);
    }
    for (int p = 0; p < P; ++p) acc[p] = vaddvq_s32(vaddq_s32(va[p], vb[p]));
#else
    for (int p = 0; p < P; ++p) acc[p] = 0;
    for (size_t k = 0; k < W.K; ++k) {
      const int32_t wv = int32_t(wr[k]);
      for (int p = 0; p < P; ++p) acc[p] += int32_t(xqs[p][k]) * wv;
    }
#endif
    const float sw = W.sW[n];
    for (int p = 0; p < P; ++p) {
      const float val = coeffs[p] * scales[p] * sw * float(acc[p]);
      outs[p][n] = zero_out ? val : (outs[p][n] + val);
    }
  }
}

template <class Fn>
inline void parallel_for_cols(size_t N, size_t total_macs, Fn&& fn) {
#if WB_HAS_GCD
  if (N >= 128 && total_macs >= 262144) {
    const size_t chunk = std::max<size_t>(32, (N + 7) / 8);
    const size_t n_tasks = (N + chunk - 1) / chunk;
    struct Ctx { size_t N, chunk; Fn* fn; };
    Ctx ctx{N, chunk, &fn};
    dispatch_apply_f(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,
                     [](void* raw, size_t tid) {
                       const Ctx* c = static_cast<const Ctx*>(raw);
                       size_t n0 = tid * c->chunk, n1 = std::min(c->N, n0 + c->chunk);
                       (*c->fn)(n0, n1);
                     });
    return;
  }
#endif
  (void)total_macs;
  fn(0, N);
}

inline float quantize_vec_i8_buf(const float* x, size_t K, int8_t* dst, size_t K_pad) {
  float amax = 0.0f;
  for (size_t k = 0; k < K; ++k) amax = std::max(amax, std::abs(x[k]));
  const float sc = amax / 127.0f;
  if (sc > 0.0f) {
    const float inv = 1.0f / sc;
    for (size_t k = 0; k < K; ++k) {
      int v = int(std::lrintf(x[k] * inv));
      dst[k] = int8_t(std::clamp(v, -127, 127));
    }
  } else {
    std::memset(dst, 0, K);
  }
  for (size_t k = K; k < K_pad; ++k) dst[k] = 0;
  return sc;
}

template <int P>
inline void real_gemv_w8_multi_neon(const int8_t* const xqs[P], const float scales[P],
                                    const QuantMatrixW8& W, float* const outs[P],
                                    const float coeffs[P], bool zero_out) {
  parallel_for_cols(W.N, W.N * W.K * size_t(P), [&](size_t n0, size_t n1) {
    real_gemv_w8_multi_tile<P>(xqs, scales, W, outs, coeffs, zero_out, n0, n1);
  });
}

struct QuantAlgW8 {
  size_t Ka = 0, Na = 0;
  std::vector<QuantMatrixW8> planes;
  size_t weight_bytes() const {
    size_t tot = 0;
    for (const auto& p : planes) tot += p.Wq_T.size() + p.sW.size() * sizeof(float);
    return tot;
  }
};

}  // namespace detail

using WbQuantMatrixW8 = detail::QuantMatrixW8;
using WbQuantAlgW8 = detail::QuantAlgW8;
inline WbQuantMatrixW8 wb_quantize_dense_w8(const float* W_kn, size_t K, size_t N) {
  return detail::quantize_matrix_w8(W_kn, K, N);
}
inline void wb_gemv_dense_w8_neon(const float* x, const WbQuantMatrixW8& W, float* y, float alpha = 1.0f, float beta = 0.0f) {
  thread_local std::vector<int8_t> xq;
  if (xq.size() < W.K_pad) xq.resize(W.K_pad);
  const float sx = detail::quantize_vec_i8_buf(x, W.K, xq.data(), W.K_pad);
  if (beta != 0.0f && beta != 1.0f) for (size_t n = 0; n < W.N; ++n) y[n] *= beta;
  const int8_t* xqs[1] = {xq.data()}; const float scs[1] = {sx}; float* outs[1] = {y}; const float cs[1] = {alpha};
  detail::real_gemv_w8_multi_neon<1>(xqs, scs, W, outs, cs, beta == 0.0f);
}

// ----------------------------------------------------------------------------
// Algebra: C (dim=2, sig=C)
// ----------------------------------------------------------------------------

inline void wb_gemm_fwd_c_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[4] = {0,0,1,1};
  static constexpr int nz_j[4] = {0,1,0,1};
  static constexpr int nz_k[4] = {0,1,1,0};
  static constexpr double nz_v[4] = {1.0,1.0,1.0,-1.0};
  for (size_t e = 0; e < 4; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m)
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * Ap[m * K + k];
        const double* br = Bp + k * N;
        double* cr = Cp + m * N;
        for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
      }
  }
}

inline void wb_gemm_bwd_dA_c_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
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
      const double* dcr = dCp + m * N; double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N; double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_gemm_bwd_dB_c_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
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
      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k]; double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

inline void wb_gemv_fwd_c_neon_range(const float* x, const float* B, float* y, const WbGemmParams& p, size_t n_begin, size_t n_end) {
  const size_t N = p.N, K = p.K, sB = K * N;
  const float alpha = p.alpha, beta = p.beta;
  size_t n0 = n_begin;
#if WB_HAS_NEON
  for (; n0 + 16 <= n_end; n0 += 16) {
    float32x4_t acc_0_0 = vdupq_n_f32(0.0f), acc_0_1 = vdupq_n_f32(0.0f), acc_0_2 = vdupq_n_f32(0.0f), acc_0_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_1_0 = vdupq_n_f32(0.0f), acc_1_1 = vdupq_n_f32(0.0f), acc_1_2 = vdupq_n_f32(0.0f), acc_1_3 = vdupq_n_f32(0.0f);
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f), p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f), p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 0 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0), b1 = vld1q_f32(br + 4), b2 = vld1q_f32(br + 8), b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc); p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc); p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[1 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc); p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc); p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0); acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2); acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0); acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2); acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f), p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f), p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 1 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0), b1 = vld1q_f32(br + 4), b2 = vld1q_f32(br + 8), b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(-x[1 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc); p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc); p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc); p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc); p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0); acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2); acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0); acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2); acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
    }
    const float32x4_t va = vdupq_n_f32(alpha), vb = vdupq_n_f32(beta);
    if (beta == 0.0f) {
      { float* yp = y + 0 * N + n0; vst1q_f32(yp+0, vmulq_f32(acc_0_0, va)); vst1q_f32(yp+4, vmulq_f32(acc_0_1, va)); vst1q_f32(yp+8, vmulq_f32(acc_0_2, va)); vst1q_f32(yp+12, vmulq_f32(acc_0_3, va)); }
      { float* yp = y + 1 * N + n0; vst1q_f32(yp+0, vmulq_f32(acc_1_0, va)); vst1q_f32(yp+4, vmulq_f32(acc_1_1, va)); vst1q_f32(yp+8, vmulq_f32(acc_1_2, va)); vst1q_f32(yp+12, vmulq_f32(acc_1_3, va)); }
    } else {
      { float* yp = y + 0 * N + n0; vst1q_f32(yp+0, vfmaq_f32(vmulq_f32(vld1q_f32(yp+0), vb), acc_0_0, va)); vst1q_f32(yp+4, vfmaq_f32(vmulq_f32(vld1q_f32(yp+4), vb), acc_0_1, va)); vst1q_f32(yp+8, vfmaq_f32(vmulq_f32(vld1q_f32(yp+8), vb), acc_0_2, va)); vst1q_f32(yp+12, vfmaq_f32(vmulq_f32(vld1q_f32(yp+12), vb), acc_0_3, va)); }
      { float* yp = y + 1 * N + n0; vst1q_f32(yp+0, vfmaq_f32(vmulq_f32(vld1q_f32(yp+0), vb), acc_1_0, va)); vst1q_f32(yp+4, vfmaq_f32(vmulq_f32(vld1q_f32(yp+4), vb), acc_1_1, va)); vst1q_f32(yp+8, vfmaq_f32(vmulq_f32(vld1q_f32(yp+8), vb), acc_1_2, va)); vst1q_f32(yp+12, vfmaq_f32(vmulq_f32(vld1q_f32(yp+12), vb), acc_1_3, va)); }
    }
  }
#endif
  for (size_t n = n0; n < n_end; ++n) {
    float acc[2] = {0.0f};
    { float p_acc[2] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = B[0 * sB + k * N + n];
      p_acc[0] += bv * x[0 * K + k];
      p_acc[1] += bv * x[1 * K + k];
    } for (int ko = 0; ko < 2; ++ko) acc[ko] += p_acc[ko]; }
    { float p_acc[2] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = B[1 * sB + k * N + n];
      p_acc[0] -= bv * x[1 * K + k];
      p_acc[1] += bv * x[0 * K + k];
    } for (int ko = 0; ko < 2; ++ko) acc[ko] += p_acc[ko]; }
    for (int ko = 0; ko < 2; ++ko) { float& dst = y[size_t(ko) * N + n]; dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst); }
  }
}

inline void wb_gemv_fwd_c_neon(const float* x, const float* B, float* y, const WbGemmParams& p) {
#if WB_HAS_GCD
  if (size_t(p.K) * size_t(p.N) >= 160000) {
    constexpr size_t kChunk = 80; const size_t nt = (p.N + kChunk - 1) / kChunk;
    struct Ctx { const float* x; const float* B; float* y; WbGemmParams p; size_t c; }; Ctx ctx{x, B, y, p, kChunk};
    dispatch_apply_f(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, [](void* raw, size_t tid) { const Ctx* c = static_cast<const Ctx*>(raw); size_t b = tid * c->c; wb_gemv_fwd_c_neon_range(c->x, c->B, c->y, c->p, b, std::min(size_t(c->p.N), b + c->c)); }); return;
  }
#endif
  wb_gemv_fwd_c_neon_range(x, B, y, p, 0, p.N);
}

inline void wb_gemv_fwd_c_neon_i8(const float* x, const int8_t* B_q8, const float* B_scale, float* y, const WbGemmParams& p) {
  const size_t N = p.N, K = p.K, sB = K * N; const float alpha = p.alpha, beta = p.beta;
  for (size_t n = 0; n < N; ++n) {
    float acc[2] = {0.0f};
    { const float sc = B_scale[0]; float p_acc[2] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = float(B_q8[0 * sB + k * N + n]) * sc;
      p_acc[0] += bv * x[0 * K + k];
      p_acc[1] += bv * x[1 * K + k];
    } for (int ko = 0; ko < 2; ++ko) acc[ko] += p_acc[ko]; }
    { const float sc = B_scale[1]; float p_acc[2] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = float(B_q8[1 * sB + k * N + n]) * sc;
      p_acc[0] -= bv * x[1 * K + k];
      p_acc[1] += bv * x[0 * K + k];
    } for (int ko = 0; ko < 2; ++ko) acc[ko] += p_acc[ko]; }
    for (int ko = 0; ko < 2; ++ko) { float& dst = y[size_t(ko) * N + n]; dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst); }
  }
}

inline void wb_gemm_fwd_c_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  if (p.M == 1) { wb_gemv_fwd_c_neon(A, B, C, p); return; }
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const float alpha = p.alpha, beta = p.beta;
  for (size_t idx = 0; idx < 2 * sC; ++idx) C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);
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
    for (int i = 0; i < 2; ++i) { const float u = U[r][i]; if (u == 0.0f) continue; const float* Ap = A + size_t(i) * sA; for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx]; }
    std::fill(Bh.begin(), Bh.end(), 0.0f);
    for (int j = 0; j < 2; ++j) { const float v = V[r][j]; if (v == 0.0f) continue; const float* Bp = B + size_t(j) * sB; for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx]; }
    detail::real_gemm_neon(Ah.data(), Bh.data(), Ph.data(), M, N, K, false, false, 1.0f, 0.0f);
    for (int k = 0; k < 2; ++k) { const float w = alpha * W[r][k]; if (w == 0.0f) continue; float* Cp = C + size_t(k) * sC; for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx]; }
  }
}

inline void wb_gemm_bwd_dA_c_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const float alpha = p.alpha, beta = p.beta;
  for (size_t idx = 0; idx < 2 * sC; ++idx) C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);
  std::vector<float> Ah(sA), Bh(sB), Ph(sC);
  static constexpr float U[3][2] = {
    {1.0f, -1.0f},
    {-1.0f, -1.0f},
    {0.0f, 1.0f}
  };
  static constexpr float V[3][2] = {
    {1.0f, 0.0f},
    {0.0f, 1.0f},
    {1.0f, 1.0f}
  };
  static constexpr float W[3][2] = {
    {1.0f, 0.0f},
    {0.0f, 1.0f},
    {1.0f, 1.0f}
  };
  for (int r = 0; r < 3; ++r) {
    std::fill(Ah.begin(), Ah.end(), 0.0f);
    for (int i = 0; i < 2; ++i) { const float u = U[r][i]; if (u == 0.0f) continue; const float* Ap = A + size_t(i) * sA; for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx]; }
    std::fill(Bh.begin(), Bh.end(), 0.0f);
    for (int j = 0; j < 2; ++j) { const float v = V[r][j]; if (v == 0.0f) continue; const float* Bp = B + size_t(j) * sB; for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx]; }
    detail::real_gemm_neon(Ah.data(), Bh.data(), Ph.data(), M, N, K, false, true, 1.0f, 0.0f);
    for (int k = 0; k < 2; ++k) { const float w = alpha * W[r][k]; if (w == 0.0f) continue; float* Cp = C + size_t(k) * sC; for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx]; }
  }
}

inline void wb_gemm_bwd_dB_c_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const float alpha = p.alpha, beta = p.beta;
  for (size_t idx = 0; idx < 2 * sC; ++idx) C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);
  std::vector<float> Ah(sA), Bh(sB), Ph(sC);
  static constexpr float U[3][2] = {
    {1.0f, 0.0f},
    {0.0f, 1.0f},
    {1.0f, 1.0f}
  };
  static constexpr float V[3][2] = {
    {1.0f, -1.0f},
    {-1.0f, -1.0f},
    {0.0f, 1.0f}
  };
  static constexpr float W[3][2] = {
    {1.0f, 0.0f},
    {0.0f, 1.0f},
    {1.0f, 1.0f}
  };
  for (int r = 0; r < 3; ++r) {
    std::fill(Ah.begin(), Ah.end(), 0.0f);
    for (int i = 0; i < 2; ++i) { const float u = U[r][i]; if (u == 0.0f) continue; const float* Ap = A + size_t(i) * sA; for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx]; }
    std::fill(Bh.begin(), Bh.end(), 0.0f);
    for (int j = 0; j < 2; ++j) { const float v = V[r][j]; if (v == 0.0f) continue; const float* Bp = B + size_t(j) * sB; for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx]; }
    detail::real_gemm_neon(Ah.data(), Bh.data(), Ph.data(), M, N, K, true, false, 1.0f, 0.0f);
    for (int k = 0; k < 2; ++k) { const float w = alpha * W[r][k]; if (w == 0.0f) continue; float* Cp = C + size_t(k) * sC; for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx]; }
  }
}

inline void wb_polar_ns5_c_f32(const float* B_in, float* U_out, size_t Ka, size_t Na, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const size_t total = size_t(2) * Ka * Na;
  double sum_sq = 0.0;
  for (size_t i = 0; i < total; ++i) sum_sq += double(B_in[i]) * double(B_in[i]);
  const double fnorm = std::sqrt(double(2) * sum_sq);
  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }
  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));
  std::vector<float> X(total), X_next(total);
  for (size_t i = 0; i < total; ++i) X[i] = B_in[i] * inv_f;
  const size_t r = std::min(Ka, Na);
  const size_t rr = size_t(2) * r * r;
  std::vector<float> A(rr), A2(rr), M(rr);
  for (int it = 0; it < 5; ++it) {
    if (Ka <= Na) {
      wb_gemm_bwd_dA_c_neon(X.data(), X.data(), A.data(), {uint32_t(Ka), uint32_t(Ka), uint32_t(Na), 1.0f, 0.0f});
      wb_gemm_fwd_c_neon(A.data(), A.data(), A2.data(), {uint32_t(Ka), uint32_t(Ka), uint32_t(Ka), 1.0f, 0.0f});
      for (size_t i = 0; i < rr; ++i) M[i] = kB * A[i] + kC * A2[i];
      X_next = X;
      wb_gemm_fwd_c_neon(M.data(), X.data(), X_next.data(), {uint32_t(Ka), uint32_t(Na), uint32_t(Ka), 1.0f, kA});
    } else {
      wb_gemm_bwd_dB_c_neon(X.data(), X.data(), A.data(), {uint32_t(Na), uint32_t(Na), uint32_t(Ka), 1.0f, 0.0f});
      wb_gemm_fwd_c_neon(A.data(), A.data(), A2.data(), {uint32_t(Na), uint32_t(Na), uint32_t(Na), 1.0f, 0.0f});
      for (size_t i = 0; i < rr; ++i) M[i] = kB * A[i] + kC * A2[i];
      X_next = X;
      wb_gemm_fwd_c_neon(X.data(), M.data(), X_next.data(), {uint32_t(Ka), uint32_t(Na), uint32_t(Na), 1.0f, kA});
    }
    X.swap(X_next);
  }
  std::memcpy(U_out, X.data(), total * sizeof(float));
}

inline WbQuantAlgW8 wb_quantize_w8_c(const float* W_soa, size_t Ka, size_t Na) {
  WbQuantAlgW8 q; q.Ka = Ka; q.Na = Na; q.planes.reserve(2);
  for (int p = 0; p < 2; ++p) q.planes.push_back(detail::quantize_matrix_w8(W_soa + size_t(p) * Ka * Na, Ka, Na));
  return q;
}

inline void wb_gemv_w8_c_neon(const float* x_soa, const WbQuantAlgW8& Wq, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  const size_t Ka = Wq.Ka, Na = Wq.Na, Kp = Wq.planes[0].K_pad;
  thread_local std::vector<int8_t> xbuf;
  if (xbuf.size() < 2 * Kp) xbuf.resize(2 * Kp);
  const int8_t* xptr = xbuf.data();
  float sx[2];
  for (int p = 0; p < 2; ++p) sx[p] = detail::quantize_vec_i8_buf(x_soa + size_t(p) * Ka, Ka, xbuf.data() + size_t(p) * Kp, Kp);
  if (beta != 0.0f && beta != 1.0f) for (size_t i = 0; i < 2 * Na; ++i) y_soa[i] *= beta;
  const bool z0 = (beta == 0.0f);
  detail::parallel_for_cols(Na, size_t(4) * Ka * Na, [&](size_t n0, size_t n1) {
    {
      const int8_t* xp[2] = {xptr + 0 * Kp, xptr + 1 * Kp};
      const float sp[2] = {sx[0], sx[1]};
      float* op[2] = {y_soa + 0 * Na, y_soa + 1 * Na};
      const float cp[2] = {alpha, alpha};
      detail::real_gemv_w8_multi_tile<2>(xp, sp, Wq.planes[0], op, cp, z0, n0, n1);
    }
    {
      const int8_t* xp[2] = {xptr + 1 * Kp, xptr + 0 * Kp};
      const float sp[2] = {sx[1], sx[0]};
      float* op[2] = {y_soa + 0 * Na, y_soa + 1 * Na};
      const float cp[2] = {-alpha, alpha};
      detail::real_gemv_w8_multi_tile<2>(xp, sp, Wq.planes[1], op, cp, false, n0, n1);
    }
  });
}

// ----------------------------------------------------------------------------
// Algebra: H (dim=4, sig=H)
// ----------------------------------------------------------------------------

inline void wb_gemm_fwd_h_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 4 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[16] = {0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3};
  static constexpr int nz_j[16] = {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  static constexpr int nz_k[16] = {0,1,2,3,1,0,3,2,2,3,0,1,3,2,1,0};
  static constexpr double nz_v[16] = {1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 16; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m)
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * Ap[m * K + k];
        const double* br = Bp + k * N;
        double* cr = Cp + m * N;
        for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
      }
  }
}

inline void wb_gemm_bwd_dA_h_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 4 * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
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
      const double* dcr = dCp + m * N; double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N; double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_gemm_bwd_dB_h_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 4 * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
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
      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k]; double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

inline void wb_gemv_fwd_h_neon_range(const float* x, const float* B, float* y, const WbGemmParams& p, size_t n_begin, size_t n_end) {
  const size_t N = p.N, K = p.K, sB = K * N;
  const float alpha = p.alpha, beta = p.beta;
  size_t n0 = n_begin;
#if WB_HAS_NEON
  for (; n0 + 16 <= n_end; n0 += 16) {
    float32x4_t acc_0_0 = vdupq_n_f32(0.0f), acc_0_1 = vdupq_n_f32(0.0f), acc_0_2 = vdupq_n_f32(0.0f), acc_0_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_1_0 = vdupq_n_f32(0.0f), acc_1_1 = vdupq_n_f32(0.0f), acc_1_2 = vdupq_n_f32(0.0f), acc_1_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_2_0 = vdupq_n_f32(0.0f), acc_2_1 = vdupq_n_f32(0.0f), acc_2_2 = vdupq_n_f32(0.0f), acc_2_3 = vdupq_n_f32(0.0f);
    float32x4_t acc_3_0 = vdupq_n_f32(0.0f), acc_3_1 = vdupq_n_f32(0.0f), acc_3_2 = vdupq_n_f32(0.0f), acc_3_3 = vdupq_n_f32(0.0f);
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f), p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f), p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f), p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f), p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 0 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0), b1 = vld1q_f32(br + 4), b2 = vld1q_f32(br + 8), b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc); p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc); p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[1 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc); p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc); p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[2 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc); p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc); p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[3 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc); p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc); p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0); acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2); acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0); acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2); acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0); acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2); acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0); acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2); acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f), p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f), p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f), p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f), p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 1 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0), b1 = vld1q_f32(br + 4), b2 = vld1q_f32(br + 8), b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(-x[1 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc); p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc); p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc); p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc); p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[3 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc); p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc); p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-x[2 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc); p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc); p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0); acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2); acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0); acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2); acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0); acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2); acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0); acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2); acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f), p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f), p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f), p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f), p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 2 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0), b1 = vld1q_f32(br + 4), b2 = vld1q_f32(br + 8), b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(-x[2 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc); p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc); p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-x[3 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc); p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc); p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc); p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc); p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[1 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc); p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc); p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0); acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2); acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0); acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2); acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0); acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2); acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0); acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2); acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    {
      float32x4_t p_0_0 = vdupq_n_f32(0.0f), p_0_1 = vdupq_n_f32(0.0f), p_0_2 = vdupq_n_f32(0.0f), p_0_3 = vdupq_n_f32(0.0f);
      float32x4_t p_1_0 = vdupq_n_f32(0.0f), p_1_1 = vdupq_n_f32(0.0f), p_1_2 = vdupq_n_f32(0.0f), p_1_3 = vdupq_n_f32(0.0f);
      float32x4_t p_2_0 = vdupq_n_f32(0.0f), p_2_1 = vdupq_n_f32(0.0f), p_2_2 = vdupq_n_f32(0.0f), p_2_3 = vdupq_n_f32(0.0f);
      float32x4_t p_3_0 = vdupq_n_f32(0.0f), p_3_1 = vdupq_n_f32(0.0f), p_3_2 = vdupq_n_f32(0.0f), p_3_3 = vdupq_n_f32(0.0f);
      const float* Bp = B + 3 * sB + n0;
      for (size_t k = 0; k < K; ++k) {
        const float* br = Bp + k * N;
        const float32x4_t b0 = vld1q_f32(br + 0), b1 = vld1q_f32(br + 4), b2 = vld1q_f32(br + 8), b3 = vld1q_f32(br + 12);
        { const float32x4_t vc = vdupq_n_f32(-x[3 * K + k]);
          p_0_0 = vfmaq_f32(p_0_0, b0, vc); p_0_1 = vfmaq_f32(p_0_1, b1, vc);
          p_0_2 = vfmaq_f32(p_0_2, b2, vc); p_0_3 = vfmaq_f32(p_0_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[2 * K + k]);
          p_1_0 = vfmaq_f32(p_1_0, b0, vc); p_1_1 = vfmaq_f32(p_1_1, b1, vc);
          p_1_2 = vfmaq_f32(p_1_2, b2, vc); p_1_3 = vfmaq_f32(p_1_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(-x[1 * K + k]);
          p_2_0 = vfmaq_f32(p_2_0, b0, vc); p_2_1 = vfmaq_f32(p_2_1, b1, vc);
          p_2_2 = vfmaq_f32(p_2_2, b2, vc); p_2_3 = vfmaq_f32(p_2_3, b3, vc); }
        { const float32x4_t vc = vdupq_n_f32(x[0 * K + k]);
          p_3_0 = vfmaq_f32(p_3_0, b0, vc); p_3_1 = vfmaq_f32(p_3_1, b1, vc);
          p_3_2 = vfmaq_f32(p_3_2, b2, vc); p_3_3 = vfmaq_f32(p_3_3, b3, vc); }
      }
      acc_0_0 = vaddq_f32(acc_0_0, p_0_0); acc_0_1 = vaddq_f32(acc_0_1, p_0_1);
      acc_0_2 = vaddq_f32(acc_0_2, p_0_2); acc_0_3 = vaddq_f32(acc_0_3, p_0_3);
      acc_1_0 = vaddq_f32(acc_1_0, p_1_0); acc_1_1 = vaddq_f32(acc_1_1, p_1_1);
      acc_1_2 = vaddq_f32(acc_1_2, p_1_2); acc_1_3 = vaddq_f32(acc_1_3, p_1_3);
      acc_2_0 = vaddq_f32(acc_2_0, p_2_0); acc_2_1 = vaddq_f32(acc_2_1, p_2_1);
      acc_2_2 = vaddq_f32(acc_2_2, p_2_2); acc_2_3 = vaddq_f32(acc_2_3, p_2_3);
      acc_3_0 = vaddq_f32(acc_3_0, p_3_0); acc_3_1 = vaddq_f32(acc_3_1, p_3_1);
      acc_3_2 = vaddq_f32(acc_3_2, p_3_2); acc_3_3 = vaddq_f32(acc_3_3, p_3_3);
    }
    const float32x4_t va = vdupq_n_f32(alpha), vb = vdupq_n_f32(beta);
    if (beta == 0.0f) {
      { float* yp = y + 0 * N + n0; vst1q_f32(yp+0, vmulq_f32(acc_0_0, va)); vst1q_f32(yp+4, vmulq_f32(acc_0_1, va)); vst1q_f32(yp+8, vmulq_f32(acc_0_2, va)); vst1q_f32(yp+12, vmulq_f32(acc_0_3, va)); }
      { float* yp = y + 1 * N + n0; vst1q_f32(yp+0, vmulq_f32(acc_1_0, va)); vst1q_f32(yp+4, vmulq_f32(acc_1_1, va)); vst1q_f32(yp+8, vmulq_f32(acc_1_2, va)); vst1q_f32(yp+12, vmulq_f32(acc_1_3, va)); }
      { float* yp = y + 2 * N + n0; vst1q_f32(yp+0, vmulq_f32(acc_2_0, va)); vst1q_f32(yp+4, vmulq_f32(acc_2_1, va)); vst1q_f32(yp+8, vmulq_f32(acc_2_2, va)); vst1q_f32(yp+12, vmulq_f32(acc_2_3, va)); }
      { float* yp = y + 3 * N + n0; vst1q_f32(yp+0, vmulq_f32(acc_3_0, va)); vst1q_f32(yp+4, vmulq_f32(acc_3_1, va)); vst1q_f32(yp+8, vmulq_f32(acc_3_2, va)); vst1q_f32(yp+12, vmulq_f32(acc_3_3, va)); }
    } else {
      { float* yp = y + 0 * N + n0; vst1q_f32(yp+0, vfmaq_f32(vmulq_f32(vld1q_f32(yp+0), vb), acc_0_0, va)); vst1q_f32(yp+4, vfmaq_f32(vmulq_f32(vld1q_f32(yp+4), vb), acc_0_1, va)); vst1q_f32(yp+8, vfmaq_f32(vmulq_f32(vld1q_f32(yp+8), vb), acc_0_2, va)); vst1q_f32(yp+12, vfmaq_f32(vmulq_f32(vld1q_f32(yp+12), vb), acc_0_3, va)); }
      { float* yp = y + 1 * N + n0; vst1q_f32(yp+0, vfmaq_f32(vmulq_f32(vld1q_f32(yp+0), vb), acc_1_0, va)); vst1q_f32(yp+4, vfmaq_f32(vmulq_f32(vld1q_f32(yp+4), vb), acc_1_1, va)); vst1q_f32(yp+8, vfmaq_f32(vmulq_f32(vld1q_f32(yp+8), vb), acc_1_2, va)); vst1q_f32(yp+12, vfmaq_f32(vmulq_f32(vld1q_f32(yp+12), vb), acc_1_3, va)); }
      { float* yp = y + 2 * N + n0; vst1q_f32(yp+0, vfmaq_f32(vmulq_f32(vld1q_f32(yp+0), vb), acc_2_0, va)); vst1q_f32(yp+4, vfmaq_f32(vmulq_f32(vld1q_f32(yp+4), vb), acc_2_1, va)); vst1q_f32(yp+8, vfmaq_f32(vmulq_f32(vld1q_f32(yp+8), vb), acc_2_2, va)); vst1q_f32(yp+12, vfmaq_f32(vmulq_f32(vld1q_f32(yp+12), vb), acc_2_3, va)); }
      { float* yp = y + 3 * N + n0; vst1q_f32(yp+0, vfmaq_f32(vmulq_f32(vld1q_f32(yp+0), vb), acc_3_0, va)); vst1q_f32(yp+4, vfmaq_f32(vmulq_f32(vld1q_f32(yp+4), vb), acc_3_1, va)); vst1q_f32(yp+8, vfmaq_f32(vmulq_f32(vld1q_f32(yp+8), vb), acc_3_2, va)); vst1q_f32(yp+12, vfmaq_f32(vmulq_f32(vld1q_f32(yp+12), vb), acc_3_3, va)); }
    }
  }
#endif
  for (size_t n = n0; n < n_end; ++n) {
    float acc[4] = {0.0f};
    { float p_acc[4] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = B[0 * sB + k * N + n];
      p_acc[0] += bv * x[0 * K + k];
      p_acc[1] += bv * x[1 * K + k];
      p_acc[2] += bv * x[2 * K + k];
      p_acc[3] += bv * x[3 * K + k];
    } for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko]; }
    { float p_acc[4] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = B[1 * sB + k * N + n];
      p_acc[0] -= bv * x[1 * K + k];
      p_acc[1] += bv * x[0 * K + k];
      p_acc[2] += bv * x[3 * K + k];
      p_acc[3] -= bv * x[2 * K + k];
    } for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko]; }
    { float p_acc[4] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = B[2 * sB + k * N + n];
      p_acc[0] -= bv * x[2 * K + k];
      p_acc[1] -= bv * x[3 * K + k];
      p_acc[2] += bv * x[0 * K + k];
      p_acc[3] += bv * x[1 * K + k];
    } for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko]; }
    { float p_acc[4] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = B[3 * sB + k * N + n];
      p_acc[0] -= bv * x[3 * K + k];
      p_acc[1] += bv * x[2 * K + k];
      p_acc[2] -= bv * x[1 * K + k];
      p_acc[3] += bv * x[0 * K + k];
    } for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko]; }
    for (int ko = 0; ko < 4; ++ko) { float& dst = y[size_t(ko) * N + n]; dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst); }
  }
}

inline void wb_gemv_fwd_h_neon(const float* x, const float* B, float* y, const WbGemmParams& p) {
#if WB_HAS_GCD
  if (size_t(p.K) * size_t(p.N) >= 160000) {
    constexpr size_t kChunk = 80; const size_t nt = (p.N + kChunk - 1) / kChunk;
    struct Ctx { const float* x; const float* B; float* y; WbGemmParams p; size_t c; }; Ctx ctx{x, B, y, p, kChunk};
    dispatch_apply_f(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, [](void* raw, size_t tid) { const Ctx* c = static_cast<const Ctx*>(raw); size_t b = tid * c->c; wb_gemv_fwd_h_neon_range(c->x, c->B, c->y, c->p, b, std::min(size_t(c->p.N), b + c->c)); }); return;
  }
#endif
  wb_gemv_fwd_h_neon_range(x, B, y, p, 0, p.N);
}

inline void wb_gemv_fwd_h_neon_i8(const float* x, const int8_t* B_q8, const float* B_scale, float* y, const WbGemmParams& p) {
  const size_t N = p.N, K = p.K, sB = K * N; const float alpha = p.alpha, beta = p.beta;
  for (size_t n = 0; n < N; ++n) {
    float acc[4] = {0.0f};
    { const float sc = B_scale[0]; float p_acc[4] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = float(B_q8[0 * sB + k * N + n]) * sc;
      p_acc[0] += bv * x[0 * K + k];
      p_acc[1] += bv * x[1 * K + k];
      p_acc[2] += bv * x[2 * K + k];
      p_acc[3] += bv * x[3 * K + k];
    } for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko]; }
    { const float sc = B_scale[1]; float p_acc[4] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = float(B_q8[1 * sB + k * N + n]) * sc;
      p_acc[0] -= bv * x[1 * K + k];
      p_acc[1] += bv * x[0 * K + k];
      p_acc[2] += bv * x[3 * K + k];
      p_acc[3] -= bv * x[2 * K + k];
    } for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko]; }
    { const float sc = B_scale[2]; float p_acc[4] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = float(B_q8[2 * sB + k * N + n]) * sc;
      p_acc[0] -= bv * x[2 * K + k];
      p_acc[1] -= bv * x[3 * K + k];
      p_acc[2] += bv * x[0 * K + k];
      p_acc[3] += bv * x[1 * K + k];
    } for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko]; }
    { const float sc = B_scale[3]; float p_acc[4] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = float(B_q8[3 * sB + k * N + n]) * sc;
      p_acc[0] -= bv * x[3 * K + k];
      p_acc[1] += bv * x[2 * K + k];
      p_acc[2] -= bv * x[1 * K + k];
      p_acc[3] += bv * x[0 * K + k];
    } for (int ko = 0; ko < 4; ++ko) acc[ko] += p_acc[ko]; }
    for (int ko = 0; ko < 4; ++ko) { float& dst = y[size_t(ko) * N + n]; dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst); }
  }
}

inline void wb_gemm_fwd_h_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  if (p.M == 1) { wb_gemv_fwd_h_neon(A, B, C, p); return; }
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const float alpha = p.alpha, beta = p.beta;
  for (size_t idx = 0; idx < 4 * sC; ++idx) C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);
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
    for (int i = 0; i < 4; ++i) { const float u = U[r][i]; if (u == 0.0f) continue; const float* Ap = A + size_t(i) * sA; for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx]; }
    std::fill(Bh.begin(), Bh.end(), 0.0f);
    for (int j = 0; j < 4; ++j) { const float v = V[r][j]; if (v == 0.0f) continue; const float* Bp = B + size_t(j) * sB; for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx]; }
    detail::real_gemm_neon(Ah.data(), Bh.data(), Ph.data(), M, N, K, false, false, 1.0f, 0.0f);
    for (int k = 0; k < 4; ++k) { const float w = alpha * W[r][k]; if (w == 0.0f) continue; float* Cp = C + size_t(k) * sC; for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx]; }
  }
}

inline void wb_gemm_bwd_dA_h_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const float alpha = p.alpha, beta = p.beta;
  for (size_t idx = 0; idx < 4 * sC; ++idx) C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);
  std::vector<float> Ah(sA), Bh(sB), Ph(sC);
  static constexpr float U[8][4] = {
    {0.0f, 1.0f, 0.0f, 0.0f},
    {1.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, -1.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, -1.0f},
    {-0.5f, -0.5f, 0.5f, 0.5f},
    {-0.5f, -0.5f, -0.5f, -0.5f},
    {0.5f, -0.5f, 0.5f, -0.5f},
    {0.5f, -0.5f, -0.5f, 0.5f}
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
    {1.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, -1.0f, 1.0f},
    {-1.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 1.0f, 1.0f},
    {0.0f, 1.0f, 0.0f, 1.0f},
    {0.0f, 1.0f, 0.0f, -1.0f},
    {1.0f, 0.0f, 1.0f, 0.0f},
    {1.0f, 0.0f, -1.0f, 0.0f}
  };
  for (int r = 0; r < 8; ++r) {
    std::fill(Ah.begin(), Ah.end(), 0.0f);
    for (int i = 0; i < 4; ++i) { const float u = U[r][i]; if (u == 0.0f) continue; const float* Ap = A + size_t(i) * sA; for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx]; }
    std::fill(Bh.begin(), Bh.end(), 0.0f);
    for (int j = 0; j < 4; ++j) { const float v = V[r][j]; if (v == 0.0f) continue; const float* Bp = B + size_t(j) * sB; for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx]; }
    detail::real_gemm_neon(Ah.data(), Bh.data(), Ph.data(), M, N, K, false, true, 1.0f, 0.0f);
    for (int k = 0; k < 4; ++k) { const float w = alpha * W[r][k]; if (w == 0.0f) continue; float* Cp = C + size_t(k) * sC; for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx]; }
  }
}

inline void wb_gemm_bwd_dB_h_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const float alpha = p.alpha, beta = p.beta;
  for (size_t idx = 0; idx < 4 * sC; ++idx) C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);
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
    {0.0f, 1.0f, 0.0f, 0.0f},
    {1.0f, 0.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, -1.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, -1.0f},
    {-0.5f, -0.5f, 0.5f, 0.5f},
    {-0.5f, -0.5f, -0.5f, -0.5f},
    {0.5f, -0.5f, 0.5f, -0.5f},
    {0.5f, -0.5f, -0.5f, 0.5f}
  };
  static constexpr float W[8][4] = {
    {1.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 1.0f, -1.0f},
    {0.0f, 0.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, 0.0f, 0.0f},
    {0.0f, 1.0f, 1.0f, 0.0f},
    {0.0f, 1.0f, -1.0f, 0.0f},
    {1.0f, 0.0f, 0.0f, -1.0f},
    {1.0f, 0.0f, 0.0f, 1.0f}
  };
  for (int r = 0; r < 8; ++r) {
    std::fill(Ah.begin(), Ah.end(), 0.0f);
    for (int i = 0; i < 4; ++i) { const float u = U[r][i]; if (u == 0.0f) continue; const float* Ap = A + size_t(i) * sA; for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx]; }
    std::fill(Bh.begin(), Bh.end(), 0.0f);
    for (int j = 0; j < 4; ++j) { const float v = V[r][j]; if (v == 0.0f) continue; const float* Bp = B + size_t(j) * sB; for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx]; }
    detail::real_gemm_neon(Ah.data(), Bh.data(), Ph.data(), M, N, K, true, false, 1.0f, 0.0f);
    for (int k = 0; k < 4; ++k) { const float w = alpha * W[r][k]; if (w == 0.0f) continue; float* Cp = C + size_t(k) * sC; for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx]; }
  }
}

inline void wb_polar_ns5_h_f32(const float* B_in, float* U_out, size_t Ka, size_t Na, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const size_t total = size_t(4) * Ka * Na;
  double sum_sq = 0.0;
  for (size_t i = 0; i < total; ++i) sum_sq += double(B_in[i]) * double(B_in[i]);
  const double fnorm = std::sqrt(double(4) * sum_sq);
  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }
  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));
  std::vector<float> X(total), X_next(total);
  for (size_t i = 0; i < total; ++i) X[i] = B_in[i] * inv_f;
  const size_t r = std::min(Ka, Na);
  const size_t rr = size_t(4) * r * r;
  std::vector<float> A(rr), A2(rr), M(rr);
  for (int it = 0; it < 5; ++it) {
    if (Ka <= Na) {
      wb_gemm_bwd_dA_h_neon(X.data(), X.data(), A.data(), {uint32_t(Ka), uint32_t(Ka), uint32_t(Na), 1.0f, 0.0f});
      wb_gemm_fwd_h_neon(A.data(), A.data(), A2.data(), {uint32_t(Ka), uint32_t(Ka), uint32_t(Ka), 1.0f, 0.0f});
      for (size_t i = 0; i < rr; ++i) M[i] = kB * A[i] + kC * A2[i];
      X_next = X;
      wb_gemm_fwd_h_neon(M.data(), X.data(), X_next.data(), {uint32_t(Ka), uint32_t(Na), uint32_t(Ka), 1.0f, kA});
    } else {
      wb_gemm_bwd_dB_h_neon(X.data(), X.data(), A.data(), {uint32_t(Na), uint32_t(Na), uint32_t(Ka), 1.0f, 0.0f});
      wb_gemm_fwd_h_neon(A.data(), A.data(), A2.data(), {uint32_t(Na), uint32_t(Na), uint32_t(Na), 1.0f, 0.0f});
      for (size_t i = 0; i < rr; ++i) M[i] = kB * A[i] + kC * A2[i];
      X_next = X;
      wb_gemm_fwd_h_neon(X.data(), M.data(), X_next.data(), {uint32_t(Ka), uint32_t(Na), uint32_t(Na), 1.0f, kA});
    }
    X.swap(X_next);
  }
  std::memcpy(U_out, X.data(), total * sizeof(float));
}

inline WbQuantAlgW8 wb_quantize_w8_h(const float* W_soa, size_t Ka, size_t Na) {
  WbQuantAlgW8 q; q.Ka = Ka; q.Na = Na; q.planes.reserve(4);
  for (int p = 0; p < 4; ++p) q.planes.push_back(detail::quantize_matrix_w8(W_soa + size_t(p) * Ka * Na, Ka, Na));
  return q;
}

inline void wb_gemv_w8_h_neon(const float* x_soa, const WbQuantAlgW8& Wq, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  const size_t Ka = Wq.Ka, Na = Wq.Na, Kp = Wq.planes[0].K_pad;
  thread_local std::vector<int8_t> xbuf;
  if (xbuf.size() < 4 * Kp) xbuf.resize(4 * Kp);
  const int8_t* xptr = xbuf.data();
  float sx[4];
  for (int p = 0; p < 4; ++p) sx[p] = detail::quantize_vec_i8_buf(x_soa + size_t(p) * Ka, Ka, xbuf.data() + size_t(p) * Kp, Kp);
  if (beta != 0.0f && beta != 1.0f) for (size_t i = 0; i < 4 * Na; ++i) y_soa[i] *= beta;
  const bool z0 = (beta == 0.0f);
  detail::parallel_for_cols(Na, size_t(16) * Ka * Na, [&](size_t n0, size_t n1) {
    {
      const int8_t* xp[4] = {xptr + 0 * Kp, xptr + 1 * Kp, xptr + 2 * Kp, xptr + 3 * Kp};
      const float sp[4] = {sx[0], sx[1], sx[2], sx[3]};
      float* op[4] = {y_soa + 0 * Na, y_soa + 1 * Na, y_soa + 2 * Na, y_soa + 3 * Na};
      const float cp[4] = {alpha, alpha, alpha, alpha};
      detail::real_gemv_w8_multi_tile<4>(xp, sp, Wq.planes[0], op, cp, z0, n0, n1);
    }
    {
      const int8_t* xp[4] = {xptr + 1 * Kp, xptr + 0 * Kp, xptr + 3 * Kp, xptr + 2 * Kp};
      const float sp[4] = {sx[1], sx[0], sx[3], sx[2]};
      float* op[4] = {y_soa + 0 * Na, y_soa + 1 * Na, y_soa + 2 * Na, y_soa + 3 * Na};
      const float cp[4] = {-alpha, alpha, alpha, -alpha};
      detail::real_gemv_w8_multi_tile<4>(xp, sp, Wq.planes[1], op, cp, false, n0, n1);
    }
    {
      const int8_t* xp[4] = {xptr + 2 * Kp, xptr + 3 * Kp, xptr + 0 * Kp, xptr + 1 * Kp};
      const float sp[4] = {sx[2], sx[3], sx[0], sx[1]};
      float* op[4] = {y_soa + 0 * Na, y_soa + 1 * Na, y_soa + 2 * Na, y_soa + 3 * Na};
      const float cp[4] = {-alpha, -alpha, alpha, alpha};
      detail::real_gemv_w8_multi_tile<4>(xp, sp, Wq.planes[2], op, cp, false, n0, n1);
    }
    {
      const int8_t* xp[4] = {xptr + 3 * Kp, xptr + 2 * Kp, xptr + 1 * Kp, xptr + 0 * Kp};
      const float sp[4] = {sx[3], sx[2], sx[1], sx[0]};
      float* op[4] = {y_soa + 0 * Na, y_soa + 1 * Na, y_soa + 2 * Na, y_soa + 3 * Na};
      const float cp[4] = {-alpha, alpha, -alpha, alpha};
      detail::real_gemv_w8_multi_tile<4>(xp, sp, Wq.planes[3], op, cp, false, n0, n1);
    }
  });
}

// ----------------------------------------------------------------------------
// Algebra: Cl(3,0) (dim=8, sig=M_2(C))
// ----------------------------------------------------------------------------

inline void wb_gemm_fwd_cl30_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[64] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7};
  static constexpr int nz_j[64] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[64] = {0,1,2,3,4,5,6,7,1,0,3,2,5,4,7,6,2,3,0,1,6,7,4,5,3,2,1,0,7,6,5,4,4,5,6,7,0,1,2,3,5,4,7,6,1,0,3,2,6,7,4,5,2,3,0,1,7,6,5,4,3,2,1,0};
  static constexpr double nz_v[64] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 64; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m)
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * Ap[m * K + k];
        const double* br = Bp + k * N;
        double* cr = Cp + m * N;
        for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
      }
  }
}

inline void wb_gemm_bwd_dA_cl30_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
  static constexpr int nz_i[64] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7};
  static constexpr int nz_j[64] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[64] = {0,1,2,3,4,5,6,7,1,0,3,2,5,4,7,6,2,3,0,1,6,7,4,5,3,2,1,0,7,6,5,4,4,5,6,7,0,1,2,3,5,4,7,6,1,0,3,2,6,7,4,5,2,3,0,1,7,6,5,4,3,2,1,0};
  static constexpr double nz_v[64] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 64; ++e) {
    const double sc = alpha * nz_v[e];
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    const double* Bp  = B  + size_t(nz_j[e]) * sB;
    double* dAp       = dA + size_t(nz_i[e]) * sDA;
    for (size_t m = 0; m < M; ++m) {
      const double* dcr = dCp + m * N; double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N; double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_gemm_bwd_dB_cl30_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
  static constexpr int nz_i[64] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7};
  static constexpr int nz_j[64] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[64] = {0,1,2,3,4,5,6,7,1,0,3,2,5,4,7,6,2,3,0,1,6,7,4,5,3,2,1,0,7,6,5,4,4,5,6,7,0,1,2,3,5,4,7,6,1,0,3,2,6,7,4,5,2,3,0,1,7,6,5,4,3,2,1,0};
  static constexpr double nz_v[64] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 64; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap  = A  + size_t(nz_i[e]) * sA;
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    double* dBp       = dB + size_t(nz_j[e]) * sDB;
    for (size_t m = 0; m < M; ++m) {
      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k]; double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

inline void wb_pack_cl30_f32(const float* src, float* dst, size_t R, size_t C) {
  const size_t plane = R * C;
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      const size_t pos = r * C + c;
      const float x0 = src[0 * plane + pos];
      const float x1 = src[1 * plane + pos];
      const float x2 = src[2 * plane + pos];
      const float x3 = src[3 * plane + pos];
      const float x4 = src[4 * plane + pos];
      const float x5 = src[5 * plane + pos];
      const float x6 = src[6 * plane + pos];
      const float x7 = src[7 * plane + pos];
      dst[0 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 0)] = 0.707106781f * x0 - 0.707106781f * x1;
      dst[0 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 1)] = -0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5;
      dst[0 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 0)] = -0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5;
      dst[0 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 1)] = 0.707106781f * x0 + 0.707106781f * x1;
      dst[4 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 0)] = 0.707106781f * x6 - 0.707106781f * x7;
      dst[4 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 1)] = -0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5;
      dst[4 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 0)] = 0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5;
      dst[4 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 1)] = -0.707106781f * x6 - 0.707106781f * x7;
    }
  }
}

inline void wb_unpack_cl30_f32(const float* src, float* dst, size_t R, size_t C, float alpha, float beta) {
  const size_t plane = R * C;
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      const size_t pos = r * C + c;
      const float y0 = src[0 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 0)];
      const float y1 = src[0 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 1)];
      const float y2 = src[0 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 0)];
      const float y3 = src[0 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 1)];
      const float y4 = src[4 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 0)];
      const float y5 = src[4 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 1)];
      const float y6 = src[4 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 0)];
      const float y7 = src[4 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 1)];
      { float& out_v = dst[0 * plane + pos]; const float v = y0 + y3; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[1 * plane + pos]; const float v = -y0 + y3; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[2 * plane + pos]; const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[3 * plane + pos]; const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[4 * plane + pos]; const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[5 * plane + pos]; const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[6 * plane + pos]; const float v = y4 - y7; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[7 * plane + pos]; const float v = -y4 - y7; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
    }
  }
}

inline void wb_gemm_fwd_cl30_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = M, colsA = K;
  const size_t rowsB = K, colsB = N;
  std::vector<float> Ap(8 * M * K), Bp(8 * K * N), Cp(8 * M * N, 0.0f);
  wb_pack_cl30_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_cl30_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    WbGemmParams bp{uint32_t(M * 2), uint32_t(N * 2), uint32_t(K * 2), 1.0f, 0.0f};
    wb_gemm_fwd_c_neon(blkA, blkB, blkC, bp);
  }
  wb_unpack_cl30_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_gemm_bwd_dA_cl30_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = M, colsA = K;
  const size_t rowsB = N, colsB = K;
  std::vector<float> Ap(8 * M * K), Bp(8 * K * N), Cp(8 * M * N, 0.0f);
  wb_pack_cl30_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_cl30_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    WbGemmParams bp{uint32_t(M * 2), uint32_t(N * 2), uint32_t(K * 2), 1.0f, 0.0f};
    wb_gemm_bwd_dA_c_neon(blkA, blkB, blkC, bp);
  }
  wb_unpack_cl30_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_gemm_bwd_dB_cl30_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = K, colsA = M;
  const size_t rowsB = K, colsB = N;
  std::vector<float> Ap(8 * M * K), Bp(8 * K * N), Cp(8 * M * N, 0.0f);
  wb_pack_cl30_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_cl30_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    WbGemmParams bp{uint32_t(M * 2), uint32_t(N * 2), uint32_t(K * 2), 1.0f, 0.0f};
    wb_gemm_bwd_dB_c_neon(blkA, blkB, blkC, bp);
  }
  wb_unpack_cl30_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_polar_ns5_cl30_f32(const float* B_in, float* U_out, size_t Ka, size_t Na, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const size_t plane = Ka * Na, total = size_t(8) * plane;
  double sum_sq = 0.0;
  for (size_t i = 0; i < total; ++i) sum_sq += double(B_in[i]) * double(B_in[i]);
  const double fnorm = std::sqrt(double(8) * sum_sq);
  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }
  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));
  std::vector<float> Xp(total, 0.0f);
  for (size_t r = 0; r < Ka; ++r) {
    for (size_t c = 0; c < Na; ++c) {
      const size_t pos = r * Na + c;
      const float x0 = inv_f * B_in[0 * plane + pos];
      const float x1 = inv_f * B_in[1 * plane + pos];
      const float x2 = inv_f * B_in[2 * plane + pos];
      const float x3 = inv_f * B_in[3 * plane + pos];
      const float x4 = inv_f * B_in[4 * plane + pos];
      const float x5 = inv_f * B_in[5 * plane + pos];
      const float x6 = inv_f * B_in[6 * plane + pos];
      const float x7 = inv_f * B_in[7 * plane + pos];
      Xp[0 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 0)] = x0 - x1;
      Xp[0 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 1)] = -0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5;
      Xp[0 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 0)] = -0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5;
      Xp[0 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 1)] = x0 + x1;
      Xp[4 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 0)] = x6 - x7;
      Xp[4 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 1)] = -0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5;
      Xp[4 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 0)] = 0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5;
      Xp[4 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 1)] = -x6 - x7;
    }
  }
  {
    const size_t bK = Ka * 2, bN = Na * 2, br = std::min(bK, bN);
    const size_t bsz = size_t(2) * bK * bN, brr = size_t(2) * br * br;
    float* blkX = Xp.data() + 0 * plane;
    std::vector<float> Xn(bsz), A(brr), A2(brr), M(brr);
    for (int it = 0; it < 5; ++it) {
      if (bK <= bN) {
        wb_gemm_bwd_dA_c_neon(blkX, blkX, A.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bN), 1.0f, 0.0f});
        wb_gemm_fwd_c_neon(A.data(), A.data(), A2.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bK), 1.0f, 0.0f});
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        wb_gemm_fwd_c_neon(M.data(), blkX, Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bK), 1.0f, kA});
      } else {
        wb_gemm_bwd_dB_c_neon(blkX, blkX, A.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bK), 1.0f, 0.0f});
        wb_gemm_fwd_c_neon(A.data(), A.data(), A2.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bN), 1.0f, 0.0f});
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        wb_gemm_fwd_c_neon(blkX, M.data(), Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bN), 1.0f, kA});
      }
      std::memcpy(blkX, Xn.data(), bsz * sizeof(float));
    }
  }
  for (size_t r = 0; r < Ka; ++r) {
    for (size_t c = 0; c < Na; ++c) {
      const size_t pos = r * Na + c;
      const float y0 = Xp[0 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 0)];
      const float y1 = Xp[0 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 1)];
      const float y2 = Xp[0 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 0)];
      const float y3 = Xp[0 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 1)];
      const float y4 = Xp[4 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 0)];
      const float y5 = Xp[4 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 1)];
      const float y6 = Xp[4 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 0)];
      const float y7 = Xp[4 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 1)];
      U_out[0 * plane + pos] = 0.5f * y0 + 0.5f * y3;
      U_out[1 * plane + pos] = -0.5f * y0 + 0.5f * y3;
      U_out[2 * plane + pos] = -0.499546297f * y1 - 0.499546297f * y2 - 0.0212954681f * y5 + 0.0212954681f * y6;
      U_out[3 * plane + pos] = 0.499546297f * y1 - 0.499546297f * y2 + 0.0212954681f * y5 + 0.0212954681f * y6;
      U_out[4 * plane + pos] = -0.0212954681f * y1 - 0.0212954681f * y2 + 0.499546297f * y5 - 0.499546297f * y6;
      U_out[5 * plane + pos] = 0.0212954681f * y1 - 0.0212954681f * y2 - 0.499546297f * y5 - 0.499546297f * y6;
      U_out[6 * plane + pos] = 0.5f * y4 - 0.5f * y7;
      U_out[7 * plane + pos] = -0.5f * y4 - 0.5f * y7;
    }
  }
}

inline void wb_spinor_pack_phi_cl30_fp64(const double* W, double* Wp, size_t Ks, size_t Ns) {
  const size_t plane = Ks * Ns;
  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {
    const size_t pos = r * Ns + c;
    const double x0 = W[0 * plane + pos];
    const double x1 = W[1 * plane + pos];
    const double x2 = W[2 * plane + pos];
    const double x3 = W[3 * plane + pos];
    const double x4 = W[4 * plane + pos];
    const double x5 = W[5 * plane + pos];
    const double x6 = W[6 * plane + pos];
    const double x7 = W[7 * plane + pos];
    Wp[0 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 0)] = 1.0 * x0 - 1.0 * x1;
    Wp[0 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 1)] = -0.99909259438280817 * x2 + 0.99909259438280829 * x3 - 0.0425909362356649 * x4 + 0.042590936235664893 * x5;
    Wp[0 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 0)] = -0.99909259438280829 * x2 - 0.99909259438280829 * x3 - 0.042590936235664907 * x4 - 0.0425909362356649 * x5;
    Wp[0 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 1)] = 1.0 * x0 + 1.0 * x1;
    Wp[4 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 0)] = 1.0 * x6 - 1.0 * x7;
    Wp[4 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 1)] = -0.042590936235664789 * x2 + 0.042590936235664789 * x3 + 0.99909259438280817 * x4 - 0.99909259438280795 * x5;
    Wp[4 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 0)] = 0.042590936235665032 * x2 + 0.042590936235665039 * x3 - 0.9990925943828084 * x4 - 0.9990925943828084 * x5;
    Wp[4 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 1)] = -1.0 * x6 - 1.0 * x7;
  }
}

inline void wb_spinor_fwd_cl30_fp64(const double* X, const double* W, double* Y, const WbGemmParams& p) {
  std::vector<double> Wp(8 * size_t(p.K) * p.N);
  wb_spinor_pack_phi_cl30_fp64(W, Wp.data(), p.K, p.N);
  WbGemmParams gp{p.M, p.N * 2U, p.K * 2U, p.alpha, p.beta};
  wb_gemm_fwd_c_fp64(X, Wp.data(), Y, gp);
}

inline void wb_spinor_bwd_dX_cl30_fp64(const double* dY, const double* W, double* dX, const WbGemmParams& p) {
  std::vector<double> Wp(8 * size_t(p.K) * p.N);
  wb_spinor_pack_phi_cl30_fp64(W, Wp.data(), p.K, p.N);
  WbGemmParams gp{p.M, p.N * 2U, p.K * 2U, p.alpha, p.beta};
  wb_gemm_bwd_dA_c_fp64(dY, Wp.data(), dX, gp);
}

inline void wb_spinor_bwd_dW_cl30_fp64(const double* X, const double* dY, double* dW, const WbGemmParams& p) {
  const size_t Ks = p.K, Ns = p.N, plane = Ks * Ns;
  std::vector<double> Gp(8 * plane, 0.0);
  WbGemmParams gp{p.M, p.N * 2U, p.K * 2U, 1.0f, 0.0f};
  wb_gemm_bwd_dB_c_fp64(X, dY, Gp.data(), gp);
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {
    const size_t pos = r * Ns + c;
    const double y0 = Gp[0 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 0)];
    const double y1 = Gp[0 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 1)];
    const double y2 = Gp[0 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 0)];
    const double y3 = Gp[0 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 1)];
    const double y4 = Gp[4 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 0)];
    const double y5 = Gp[4 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 1)];
    const double y6 = Gp[4 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 0)];
    const double y7 = Gp[4 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 1)];
    { double& dst = dW[0 * plane + pos]; const double v = 1.0 * y0 + 1.0 * y3; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[1 * plane + pos]; const double v = -1.0 * y0 + 1.0 * y3; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[2 * plane + pos]; const double v = -0.99909259438280817 * y1 - 0.99909259438280829 * y2 - 0.042590936235664789 * y5 + 0.042590936235665032 * y6; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[3 * plane + pos]; const double v = 0.99909259438280829 * y1 - 0.99909259438280829 * y2 + 0.042590936235664789 * y5 + 0.042590936235665039 * y6; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[4 * plane + pos]; const double v = -0.0425909362356649 * y1 - 0.042590936235664907 * y2 + 0.99909259438280817 * y5 - 0.9990925943828084 * y6; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[5 * plane + pos]; const double v = 0.042590936235664893 * y1 - 0.0425909362356649 * y2 - 0.99909259438280795 * y5 - 0.9990925943828084 * y6; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[6 * plane + pos]; const double v = 1.0 * y4 - 1.0 * y7; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[7 * plane + pos]; const double v = -1.0 * y4 - 1.0 * y7; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
  }
}

inline void wb_spinor_fwd_cl30_neon(const float* X, const float* W, float* Y, const WbGemmParams& p) {
  std::vector<float> Wp(8 * size_t(p.K) * p.N);
  wb_pack_cl30_f32(W, Wp.data(), p.K, p.N);
  WbGemmParams gp{p.M, p.N * 2U, p.K * 2U, p.alpha * 1.41421356f, p.beta};
  wb_gemm_fwd_c_neon(X, Wp.data(), Y, gp);
}

inline void wb_spinor_bwd_dX_cl30_neon(const float* dY, const float* W, float* dX, const WbGemmParams& p) {
  std::vector<float> Wp(8 * size_t(p.N) * p.K);
  wb_pack_cl30_f32(W, Wp.data(), p.N, p.K);
  WbGemmParams gp{p.M, p.N * 2U, p.K * 2U, p.alpha * 1.41421356f, p.beta};
  wb_gemm_bwd_dA_c_neon(dY, Wp.data(), dX, gp);
}

inline void wb_spinor_bwd_dW_cl30_neon(const float* X, const float* dY, float* dW, const WbGemmParams& p) {
  std::vector<float> Gp(8 * size_t(p.M) * p.N, 0.0f);
  WbGemmParams gp{p.M * 2U, p.N * 2U, p.K, 1.0f, 0.0f};
  wb_gemm_bwd_dB_c_neon(X, dY, Gp.data(), gp);
  wb_unpack_cl30_f32(Gp.data(), dW, p.M, p.N, p.alpha, p.beta);
}

inline void wb_spinor_polar_ns5_cl30_f32(const float* W_in, float* U_out, size_t Ks, size_t Ns, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const size_t plane = Ks * Ns, total = size_t(8) * plane;
  double sum_sq = 0.0;
  for (size_t i = 0; i < total; ++i) sum_sq += double(W_in[i]) * double(W_in[i]);
  const double fnorm = std::sqrt(4.0000000000000053 * sum_sq);
  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }
  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));
  std::vector<float> Xp(total, 0.0f);
  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {
    const size_t pos = r * Ns + c;
    const float x0 = inv_f * W_in[0 * plane + pos];
    const float x1 = inv_f * W_in[1 * plane + pos];
    const float x2 = inv_f * W_in[2 * plane + pos];
    const float x3 = inv_f * W_in[3 * plane + pos];
    const float x4 = inv_f * W_in[4 * plane + pos];
    const float x5 = inv_f * W_in[5 * plane + pos];
    const float x6 = inv_f * W_in[6 * plane + pos];
    const float x7 = inv_f * W_in[7 * plane + pos];
    Xp[0 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 0)] = x0 - x1;
    Xp[0 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 1)] = -0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5;
    Xp[0 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 0)] = -0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5;
    Xp[0 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 1)] = x0 + x1;
    Xp[4 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 0)] = x6 - x7;
    Xp[4 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 1)] = -0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5;
    Xp[4 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 0)] = 0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5;
    Xp[4 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 1)] = -x6 - x7;
  }
  const size_t bK = Ks * 2, bN = Ns * 2, br = std::min(bK, bN);
  const size_t brr = size_t(2) * br * br;
  std::vector<float> Xn(total), A(brr), A2(brr), M(brr);
  for (int it = 0; it < 5; ++it) {
    if (bK <= bN) {
      wb_gemm_bwd_dA_c_neon(Xp.data(), Xp.data(), A.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bN), 1.0f, 0.0f});
      wb_gemm_fwd_c_neon(A.data(), A.data(), A2.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bK), 1.0f, 0.0f});
      for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
      Xn = Xp;
      wb_gemm_fwd_c_neon(M.data(), Xp.data(), Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bK), 1.0f, kA});
    } else {
      wb_gemm_bwd_dB_c_neon(Xp.data(), Xp.data(), A.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bK), 1.0f, 0.0f});
      wb_gemm_fwd_c_neon(A.data(), A.data(), A2.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bN), 1.0f, 0.0f});
      for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
      Xn = Xp;
      wb_gemm_fwd_c_neon(Xp.data(), M.data(), Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bN), 1.0f, kA});
    }
    Xp.swap(Xn);
  }
  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {
    const size_t pos = r * Ns + c;
    const float y0 = Xp[0 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 0)];
    const float y1 = Xp[0 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 1)];
    const float y2 = Xp[0 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 0)];
    const float y3 = Xp[0 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 1)];
    const float y4 = Xp[4 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 0)];
    const float y5 = Xp[4 * plane + (r * 2 + 0) * (Ns * 2) + (c * 2 + 1)];
    const float y6 = Xp[4 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 0)];
    const float y7 = Xp[4 * plane + (r * 2 + 1) * (Ns * 2) + (c * 2 + 1)];
    U_out[0 * plane + pos] = 0.5f * y0 + 0.5f * y3;
    U_out[1 * plane + pos] = -0.5f * y0 + 0.5f * y3;
    U_out[2 * plane + pos] = -0.499546297f * y1 - 0.499546297f * y2 - 0.0212954681f * y5 + 0.0212954681f * y6;
    U_out[3 * plane + pos] = 0.499546297f * y1 - 0.499546297f * y2 + 0.0212954681f * y5 + 0.0212954681f * y6;
    U_out[4 * plane + pos] = -0.0212954681f * y1 - 0.0212954681f * y2 + 0.499546297f * y5 - 0.499546297f * y6;
    U_out[5 * plane + pos] = 0.0212954681f * y1 - 0.0212954681f * y2 - 0.499546297f * y5 - 0.499546297f * y6;
    U_out[6 * plane + pos] = 0.5f * y4 - 0.5f * y7;
    U_out[7 * plane + pos] = -0.5f * y4 - 0.5f * y7;
  }
}

inline WbQuantAlgW8 wb_spinor_quantize_w8_cl30(const float* W, size_t Ks, size_t Ns) {
  std::vector<float> Wp(8 * Ks * Ns);
  wb_pack_cl30_f32(W, Wp.data(), Ks, Ns);
  const float sc = 1.41421356f;
  for (float& v : Wp) v *= sc;
  WbQuantAlgW8 q; q.Ka = Ks; q.Na = Ns;
  const size_t bK = Ks * 2, bN = Ns * 2;
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data(), bK, bN));
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + bK * bN, bK, bN));
  return q;
}

inline void wb_spinor_gemv_w8_cl30_neon(const float* x_c2, const WbQuantAlgW8& Wq, float* y_c2, float alpha = 1.0f, float beta = 0.0f) {
  const size_t bK = Wq.Ka * 2, bN = Wq.Na * 2, Kp = Wq.planes[0].K_pad;
  thread_local std::vector<int8_t> xbuf;
  if (xbuf.size() < 2 * Kp) xbuf.resize(2 * Kp);
  const int8_t* xptr = xbuf.data();
  const float s0 = detail::quantize_vec_i8_buf(x_c2, bK, xbuf.data(), Kp);
  const float s1 = detail::quantize_vec_i8_buf(x_c2 + bK, bK, xbuf.data() + Kp, Kp);
  if (beta != 0.0f && beta != 1.0f) for (size_t i = 0; i < 2 * bN; ++i) y_c2[i] *= beta;
  const int8_t* x_re[2] = {xptr, xptr + Kp}; const float sc_re[2] = {s0, s1};
  const int8_t* x_im[2] = {xptr + Kp, xptr}; const float sc_im[2] = {s1, s0};
  float* o_re[2] = {y_c2, y_c2 + bN}; const float c_re[2] = {alpha, alpha}; const float c_im[2] = {-alpha, alpha};
  const bool z0 = (beta == 0.0f);
  detail::parallel_for_cols(bN, 4 * bK * bN, [&](size_t n0, size_t n1) {
    detail::real_gemv_w8_multi_tile<2>(x_re, sc_re, Wq.planes[0], o_re, c_re, z0, n0, n1);
    detail::real_gemv_w8_multi_tile<2>(x_im, sc_im, Wq.planes[1], o_re, c_im, false, n0, n1);
  });
}

inline WbQuantAlgW8 wb_quantize_w8_cl30(const float* W_soa, size_t Ka, size_t Na) {
  std::vector<float> Wp(8 * Ka * Na);
  wb_pack_cl30_f32(W_soa, Wp.data(), Ka, Na);
  WbQuantAlgW8 q; q.Ka = Ka; q.Na = Na;
  const size_t pl = Ka * Na;
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + 0 * pl, Ka * 2, Na * 2));
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + 4 * pl, Ka * 2, Na * 2));
  return q;
}

inline void wb_gemv_w8_cl30_neon(const float* x_soa, const WbQuantAlgW8& Wq, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  const size_t Ka = Wq.Ka, Na = Wq.Na;
  std::vector<float> xp(8 * Ka), yp(8 * Na, 0.0f);
  wb_pack_cl30_f32(x_soa, xp.data(), 1, Ka);
  {
    const size_t bK = Ka * 2, bN = Na * 2;
    const float* bx0 = xp.data() + 0 * Ka;
    const float* bx1 = xp.data() + 4 * Ka;
    float* by0 = yp.data() + 0 * Na;
    float* by1 = yp.data() + 4 * Na;
    const size_t Kp = Wq.planes[0].K_pad;
    thread_local std::vector<int8_t> xbuf;
    if (xbuf.size() < 4 * Kp) xbuf.resize(4 * Kp);
    const int8_t* xptr = xbuf.data();
    float s0[2], s1[2];
    for (int r = 0; r < 2; ++r) {
      s0[r] = detail::quantize_vec_i8_buf(bx0 + size_t(r) * bK, bK, xbuf.data() + size_t(r) * Kp, Kp);
      s1[r] = detail::quantize_vec_i8_buf(bx1 + size_t(r) * bK, bK, xbuf.data() + size_t(2 + r) * Kp, Kp);
    }
    const int8_t* x_re[4]; const int8_t* x_im[4];
    float sc_re[4], sc_im[4], c_re[4], c_im[4];
    float* outs[4];
    for (int r = 0; r < 2; ++r) {
      x_re[r] = xptr + size_t(r) * Kp; sc_re[r] = s0[r]; c_re[r] = 1.0f; outs[r] = by0 + size_t(r) * bN;
      x_re[2 + r] = xptr + size_t(2 + r) * Kp; sc_re[2 + r] = s1[r]; c_re[2 + r] = 1.0f; outs[2 + r] = by1 + size_t(r) * bN;
      x_im[r] = xptr + size_t(2 + r) * Kp; sc_im[r] = s1[r]; c_im[r] = -1.0f;
      x_im[2 + r] = xptr + size_t(r) * Kp; sc_im[2 + r] = s0[r]; c_im[2 + r] = 1.0f;
    }
    detail::parallel_for_cols(bN, 2 * size_t(4) * bK * bN, [&](size_t n0, size_t n1) {
      detail::real_gemv_w8_multi_tile<4>(x_re, sc_re, Wq.planes[0], outs, c_re, true, n0, n1);
      detail::real_gemv_w8_multi_tile<4>(x_im, sc_im, Wq.planes[1], outs, c_im, false, n0, n1);
    });
  }
  wb_unpack_cl30_f32(yp.data(), y_soa, 1, Na, alpha, beta);
}

// ----------------------------------------------------------------------------
// Algebra: R[D4] (dim=8, sig=R + R + R + R + M_2(R))
// ----------------------------------------------------------------------------

inline void wb_gemm_fwd_d4_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[64] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7};
  static constexpr int nz_j[64] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[64] = {0,1,2,3,4,5,6,7,1,2,3,0,7,4,5,6,2,3,0,1,6,7,4,5,3,0,1,2,5,6,7,4,4,5,6,7,0,1,2,3,5,6,7,4,3,0,1,2,6,7,4,5,2,3,0,1,7,4,5,6,1,2,3,0};
  static constexpr double nz_v[64] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0};
  for (size_t e = 0; e < 64; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m)
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * Ap[m * K + k];
        const double* br = Bp + k * N;
        double* cr = Cp + m * N;
        for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
      }
  }
}

inline void wb_gemm_bwd_dA_d4_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
  static constexpr int nz_i[64] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7};
  static constexpr int nz_j[64] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[64] = {0,1,2,3,4,5,6,7,1,2,3,0,7,4,5,6,2,3,0,1,6,7,4,5,3,0,1,2,5,6,7,4,4,5,6,7,0,1,2,3,5,6,7,4,3,0,1,2,6,7,4,5,2,3,0,1,7,4,5,6,1,2,3,0};
  static constexpr double nz_v[64] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0};
  for (size_t e = 0; e < 64; ++e) {
    const double sc = alpha * nz_v[e];
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    const double* Bp  = B  + size_t(nz_j[e]) * sB;
    double* dAp       = dA + size_t(nz_i[e]) * sDA;
    for (size_t m = 0; m < M; ++m) {
      const double* dcr = dCp + m * N; double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N; double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_gemm_bwd_dB_d4_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
  static constexpr int nz_i[64] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7};
  static constexpr int nz_j[64] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[64] = {0,1,2,3,4,5,6,7,1,2,3,0,7,4,5,6,2,3,0,1,6,7,4,5,3,0,1,2,5,6,7,4,4,5,6,7,0,1,2,3,5,6,7,4,3,0,1,2,6,7,4,5,2,3,0,1,7,4,5,6,1,2,3,0};
  static constexpr double nz_v[64] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0};
  for (size_t e = 0; e < 64; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap  = A  + size_t(nz_i[e]) * sA;
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    double* dBp       = dB + size_t(nz_j[e]) * sDB;
    for (size_t m = 0; m < M; ++m) {
      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k]; double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

inline void wb_pack_d4_f32(const float* src, float* dst, size_t R, size_t C) {
  const size_t plane = R * C;
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      const size_t pos = r * C + c;
      const float x0 = src[0 * plane + pos];
      const float x1 = src[1 * plane + pos];
      const float x2 = src[2 * plane + pos];
      const float x3 = src[3 * plane + pos];
      const float x4 = src[4 * plane + pos];
      const float x5 = src[5 * plane + pos];
      const float x6 = src[6 * plane + pos];
      const float x7 = src[7 * plane + pos];
      dst[0 * plane + pos] = 0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 - 0.353553391f * x4 + 0.353553391f * x5 - 0.353553391f * x6 + 0.353553391f * x7;
      dst[1 * plane + pos] = 0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 + 0.353553391f * x4 + 0.353553391f * x5 + 0.353553391f * x6 + 0.353553391f * x7;
      dst[2 * plane + pos] = 0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 + 0.353553391f * x4 - 0.353553391f * x5 + 0.353553391f * x6 - 0.353553391f * x7;
      dst[3 * plane + pos] = 0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 - 0.353553391f * x4 - 0.353553391f * x5 - 0.353553391f * x6 - 0.353553391f * x7;
      dst[4 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 0)] = 0.5f * x0 - 0.5f * x2 - 0.332182725f * x4 + 0.373703943f * x5 + 0.332182725f * x6 - 0.373703943f * x7;
      dst[4 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 1)] = 0.5f * x1 - 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7;
      dst[4 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 0)] = -0.5f * x1 + 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7;
      dst[4 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 1)] = 0.5f * x0 - 0.5f * x2 + 0.332182725f * x4 - 0.373703943f * x5 - 0.332182725f * x6 + 0.373703943f * x7;
    }
  }
}

inline void wb_unpack_d4_f32(const float* src, float* dst, size_t R, size_t C, float alpha, float beta) {
  const size_t plane = R * C;
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      const size_t pos = r * C + c;
      const float y0 = src[0 * plane + pos];
      const float y1 = src[1 * plane + pos];
      const float y2 = src[2 * plane + pos];
      const float y3 = src[3 * plane + pos];
      const float y4 = src[4 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 0)];
      const float y5 = src[4 * plane + (r * 2 + 0) * (C * 2) + (c * 2 + 1)];
      const float y6 = src[4 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 0)];
      const float y7 = src[4 * plane + (r * 2 + 1) * (C * 2) + (c * 2 + 1)];
      { float& out_v = dst[0 * plane + pos]; const float v = y0 + y1 + y2 + y3 + y4 + y7; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[1 * plane + pos]; const float v = -y0 + y1 - y2 + y3 + y5 - y6; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[2 * plane + pos]; const float v = y0 + y1 + y2 + y3 - y4 - y7; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[3 * plane + pos]; const float v = -y0 + y1 - y2 + y3 - y5 + y6; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[4 * plane + pos]; const float v = -y0 + y1 + y2 - y3 - 0.66436545f * y4 - 0.747407886f * y5 - 0.747407886f * y6 + 0.66436545f * y7; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[5 * plane + pos]; const float v = y0 + y1 - y2 - y3 + 0.747407886f * y4 - 0.66436545f * y5 - 0.66436545f * y6 - 0.747407886f * y7; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[6 * plane + pos]; const float v = -y0 + y1 + y2 - y3 + 0.66436545f * y4 + 0.747407886f * y5 + 0.747407886f * y6 - 0.66436545f * y7; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[7 * plane + pos]; const float v = y0 + y1 - y2 - y3 - 0.747407886f * y4 + 0.66436545f * y5 + 0.66436545f * y6 + 0.747407886f * y7; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
    }
  }
}

inline void wb_gemm_fwd_d4_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = M, colsA = K;
  const size_t rowsB = K, colsB = N;
  std::vector<float> Ap(8 * M * K), Bp(8 * K * N), Cp(8 * M * N, 0.0f);
  wb_pack_d4_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_d4_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, false, false, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 1 * pA;
    const float* blkB = Bp.data() + 1 * pB;
    float* blkC = Cp.data() + 1 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, false, false, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 2 * pA;
    const float* blkB = Bp.data() + 2 * pB;
    float* blkC = Cp.data() + 2 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, false, false, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 3 * pA;
    const float* blkB = Bp.data() + 3 * pB;
    float* blkC = Cp.data() + 3 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, false, false, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 4 * pA;
    const float* blkB = Bp.data() + 4 * pB;
    float* blkC = Cp.data() + 4 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 2, N * 2, K * 2, false, false, 1.0f, 0.0f);
  }
  wb_unpack_d4_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_gemm_bwd_dA_d4_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = M, colsA = K;
  const size_t rowsB = N, colsB = K;
  std::vector<float> Ap(8 * M * K), Bp(8 * K * N), Cp(8 * M * N, 0.0f);
  wb_pack_d4_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_d4_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, false, true, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 1 * pA;
    const float* blkB = Bp.data() + 1 * pB;
    float* blkC = Cp.data() + 1 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, false, true, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 2 * pA;
    const float* blkB = Bp.data() + 2 * pB;
    float* blkC = Cp.data() + 2 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, false, true, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 3 * pA;
    const float* blkB = Bp.data() + 3 * pB;
    float* blkC = Cp.data() + 3 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, false, true, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 4 * pA;
    const float* blkB = Bp.data() + 4 * pB;
    float* blkC = Cp.data() + 4 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 2, N * 2, K * 2, false, true, 1.0f, 0.0f);
  }
  wb_unpack_d4_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_gemm_bwd_dB_d4_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = K, colsA = M;
  const size_t rowsB = K, colsB = N;
  std::vector<float> Ap(8 * M * K), Bp(8 * K * N), Cp(8 * M * N, 0.0f);
  wb_pack_d4_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_d4_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, true, false, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 1 * pA;
    const float* blkB = Bp.data() + 1 * pB;
    float* blkC = Cp.data() + 1 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, true, false, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 2 * pA;
    const float* blkB = Bp.data() + 2 * pB;
    float* blkC = Cp.data() + 2 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, true, false, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 3 * pA;
    const float* blkB = Bp.data() + 3 * pB;
    float* blkC = Cp.data() + 3 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 1, N * 1, K * 1, true, false, 1.0f, 0.0f);
  }
  {
    const float* blkA = Ap.data() + 4 * pA;
    const float* blkB = Bp.data() + 4 * pB;
    float* blkC = Cp.data() + 4 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 2, N * 2, K * 2, true, false, 1.0f, 0.0f);
  }
  wb_unpack_d4_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_polar_ns5_d4_f32(const float* B_in, float* U_out, size_t Ka, size_t Na, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const size_t plane = Ka * Na, total = size_t(8) * plane;
  double sum_sq = 0.0;
  for (size_t i = 0; i < total; ++i) sum_sq += double(B_in[i]) * double(B_in[i]);
  const double fnorm = std::sqrt(double(8) * sum_sq);
  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }
  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));
  std::vector<float> Xp(total, 0.0f);
  for (size_t r = 0; r < Ka; ++r) {
    for (size_t c = 0; c < Na; ++c) {
      const size_t pos = r * Na + c;
      const float x0 = inv_f * B_in[0 * plane + pos];
      const float x1 = inv_f * B_in[1 * plane + pos];
      const float x2 = inv_f * B_in[2 * plane + pos];
      const float x3 = inv_f * B_in[3 * plane + pos];
      const float x4 = inv_f * B_in[4 * plane + pos];
      const float x5 = inv_f * B_in[5 * plane + pos];
      const float x6 = inv_f * B_in[6 * plane + pos];
      const float x7 = inv_f * B_in[7 * plane + pos];
      Xp[0 * plane + pos] = x0 - x1 + x2 - x3 - x4 + x5 - x6 + x7;
      Xp[1 * plane + pos] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
      Xp[2 * plane + pos] = x0 - x1 + x2 - x3 + x4 - x5 + x6 - x7;
      Xp[3 * plane + pos] = x0 + x1 + x2 + x3 - x4 - x5 - x6 - x7;
      Xp[4 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 0)] = x0 - x2 - 0.66436545f * x4 + 0.747407886f * x5 + 0.66436545f * x6 - 0.747407886f * x7;
      Xp[4 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 1)] = x1 - x3 - 0.747407886f * x4 - 0.66436545f * x5 + 0.747407886f * x6 + 0.66436545f * x7;
      Xp[4 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 0)] = -x1 + x3 - 0.747407886f * x4 - 0.66436545f * x5 + 0.747407886f * x6 + 0.66436545f * x7;
      Xp[4 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 1)] = x0 - x2 + 0.66436545f * x4 - 0.747407886f * x5 - 0.66436545f * x6 + 0.747407886f * x7;
    }
  }
  {
    const size_t bK = Ka * 1, bN = Na * 1, br = std::min(bK, bN);
    const size_t bsz = size_t(1) * bK * bN, brr = size_t(1) * br * br;
    float* blkX = Xp.data() + 0 * plane;
    std::vector<float> Xn(bsz), A(brr), A2(brr), M(brr);
    for (int it = 0; it < 5; ++it) {
      if (bK <= bN) {
        detail::real_gemm_neon(blkX, blkX, A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(M.data(), blkX, Xn.data(), bK, bN, bK, false, false, 1.0f, kA);
      } else {
        detail::real_gemm_neon(blkX, blkX, A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(blkX, M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);
      }
      std::memcpy(blkX, Xn.data(), bsz * sizeof(float));
    }
  }
  {
    const size_t bK = Ka * 1, bN = Na * 1, br = std::min(bK, bN);
    const size_t bsz = size_t(1) * bK * bN, brr = size_t(1) * br * br;
    float* blkX = Xp.data() + 1 * plane;
    std::vector<float> Xn(bsz), A(brr), A2(brr), M(brr);
    for (int it = 0; it < 5; ++it) {
      if (bK <= bN) {
        detail::real_gemm_neon(blkX, blkX, A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(M.data(), blkX, Xn.data(), bK, bN, bK, false, false, 1.0f, kA);
      } else {
        detail::real_gemm_neon(blkX, blkX, A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(blkX, M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);
      }
      std::memcpy(blkX, Xn.data(), bsz * sizeof(float));
    }
  }
  {
    const size_t bK = Ka * 1, bN = Na * 1, br = std::min(bK, bN);
    const size_t bsz = size_t(1) * bK * bN, brr = size_t(1) * br * br;
    float* blkX = Xp.data() + 2 * plane;
    std::vector<float> Xn(bsz), A(brr), A2(brr), M(brr);
    for (int it = 0; it < 5; ++it) {
      if (bK <= bN) {
        detail::real_gemm_neon(blkX, blkX, A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(M.data(), blkX, Xn.data(), bK, bN, bK, false, false, 1.0f, kA);
      } else {
        detail::real_gemm_neon(blkX, blkX, A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(blkX, M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);
      }
      std::memcpy(blkX, Xn.data(), bsz * sizeof(float));
    }
  }
  {
    const size_t bK = Ka * 1, bN = Na * 1, br = std::min(bK, bN);
    const size_t bsz = size_t(1) * bK * bN, brr = size_t(1) * br * br;
    float* blkX = Xp.data() + 3 * plane;
    std::vector<float> Xn(bsz), A(brr), A2(brr), M(brr);
    for (int it = 0; it < 5; ++it) {
      if (bK <= bN) {
        detail::real_gemm_neon(blkX, blkX, A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(M.data(), blkX, Xn.data(), bK, bN, bK, false, false, 1.0f, kA);
      } else {
        detail::real_gemm_neon(blkX, blkX, A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(blkX, M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);
      }
      std::memcpy(blkX, Xn.data(), bsz * sizeof(float));
    }
  }
  {
    const size_t bK = Ka * 2, bN = Na * 2, br = std::min(bK, bN);
    const size_t bsz = size_t(1) * bK * bN, brr = size_t(1) * br * br;
    float* blkX = Xp.data() + 4 * plane;
    std::vector<float> Xn(bsz), A(brr), A2(brr), M(brr);
    for (int it = 0; it < 5; ++it) {
      if (bK <= bN) {
        detail::real_gemm_neon(blkX, blkX, A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(M.data(), blkX, Xn.data(), bK, bN, bK, false, false, 1.0f, kA);
      } else {
        detail::real_gemm_neon(blkX, blkX, A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(blkX, M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);
      }
      std::memcpy(blkX, Xn.data(), bsz * sizeof(float));
    }
  }
  for (size_t r = 0; r < Ka; ++r) {
    for (size_t c = 0; c < Na; ++c) {
      const size_t pos = r * Na + c;
      const float y0 = Xp[0 * plane + pos];
      const float y1 = Xp[1 * plane + pos];
      const float y2 = Xp[2 * plane + pos];
      const float y3 = Xp[3 * plane + pos];
      const float y4 = Xp[4 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 0)];
      const float y5 = Xp[4 * plane + (r * 2 + 0) * (Na * 2) + (c * 2 + 1)];
      const float y6 = Xp[4 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 0)];
      const float y7 = Xp[4 * plane + (r * 2 + 1) * (Na * 2) + (c * 2 + 1)];
      U_out[0 * plane + pos] = 0.125f * y0 + 0.125f * y1 + 0.125f * y2 + 0.125f * y3 + 0.25f * y4 + 0.25f * y7;
      U_out[1 * plane + pos] = -0.125f * y0 + 0.125f * y1 - 0.125f * y2 + 0.125f * y3 + 0.25f * y5 - 0.25f * y6;
      U_out[2 * plane + pos] = 0.125f * y0 + 0.125f * y1 + 0.125f * y2 + 0.125f * y3 - 0.25f * y4 - 0.25f * y7;
      U_out[3 * plane + pos] = -0.125f * y0 + 0.125f * y1 - 0.125f * y2 + 0.125f * y3 - 0.25f * y5 + 0.25f * y6;
      U_out[4 * plane + pos] = -0.125f * y0 + 0.125f * y1 + 0.125f * y2 - 0.125f * y3 - 0.166091363f * y4 - 0.186851972f * y5 - 0.186851972f * y6 + 0.166091363f * y7;
      U_out[5 * plane + pos] = 0.125f * y0 + 0.125f * y1 - 0.125f * y2 - 0.125f * y3 + 0.186851972f * y4 - 0.166091363f * y5 - 0.166091363f * y6 - 0.186851972f * y7;
      U_out[6 * plane + pos] = -0.125f * y0 + 0.125f * y1 + 0.125f * y2 - 0.125f * y3 + 0.166091363f * y4 + 0.186851972f * y5 + 0.186851972f * y6 - 0.166091363f * y7;
      U_out[7 * plane + pos] = 0.125f * y0 + 0.125f * y1 - 0.125f * y2 - 0.125f * y3 - 0.186851972f * y4 + 0.166091363f * y5 + 0.166091363f * y6 + 0.186851972f * y7;
    }
  }
}

inline WbQuantAlgW8 wb_quantize_w8_d4(const float* W_soa, size_t Ka, size_t Na) {
  std::vector<float> Wp(8 * Ka * Na);
  wb_pack_d4_f32(W_soa, Wp.data(), Ka, Na);
  WbQuantAlgW8 q; q.Ka = Ka; q.Na = Na;
  const size_t pl = Ka * Na;
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + 0 * pl, Ka * 1, Na * 1));
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + 1 * pl, Ka * 1, Na * 1));
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + 2 * pl, Ka * 1, Na * 1));
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + 3 * pl, Ka * 1, Na * 1));
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + 4 * pl, Ka * 2, Na * 2));
  return q;
}

inline void wb_gemv_w8_d4_neon(const float* x_soa, const WbQuantAlgW8& Wq, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  const size_t Ka = Wq.Ka, Na = Wq.Na;
  std::vector<float> xp(8 * Ka), yp(8 * Na, 0.0f);
  wb_pack_d4_f32(x_soa, xp.data(), 1, Ka);
  {
    const size_t bK = Ka * 1, bN = Na * 1;
    const float* bx = xp.data() + 0 * Ka;
    float* by = yp.data() + 0 * Na;
    std::vector<int8_t> xq[1]; float sx[1];
    const int8_t* xqs[1]; float* outs[1]; float cs[1];
    for (int r = 0; r < 1; ++r) {
      sx[r] = detail::quantize_vec_i8(bx + size_t(r) * bK, bK, xq[r]);
      xqs[r] = xq[r].data(); outs[r] = by + size_t(r) * bN; cs[r] = 1.0f;
    }
    detail::real_gemv_w8_multi_neon<1>(xqs, sx, Wq.planes[0], outs, cs, true);
  }
  {
    const size_t bK = Ka * 1, bN = Na * 1;
    const float* bx = xp.data() + 1 * Ka;
    float* by = yp.data() + 1 * Na;
    std::vector<int8_t> xq[1]; float sx[1];
    const int8_t* xqs[1]; float* outs[1]; float cs[1];
    for (int r = 0; r < 1; ++r) {
      sx[r] = detail::quantize_vec_i8(bx + size_t(r) * bK, bK, xq[r]);
      xqs[r] = xq[r].data(); outs[r] = by + size_t(r) * bN; cs[r] = 1.0f;
    }
    detail::real_gemv_w8_multi_neon<1>(xqs, sx, Wq.planes[1], outs, cs, true);
  }
  {
    const size_t bK = Ka * 1, bN = Na * 1;
    const float* bx = xp.data() + 2 * Ka;
    float* by = yp.data() + 2 * Na;
    std::vector<int8_t> xq[1]; float sx[1];
    const int8_t* xqs[1]; float* outs[1]; float cs[1];
    for (int r = 0; r < 1; ++r) {
      sx[r] = detail::quantize_vec_i8(bx + size_t(r) * bK, bK, xq[r]);
      xqs[r] = xq[r].data(); outs[r] = by + size_t(r) * bN; cs[r] = 1.0f;
    }
    detail::real_gemv_w8_multi_neon<1>(xqs, sx, Wq.planes[2], outs, cs, true);
  }
  {
    const size_t bK = Ka * 1, bN = Na * 1;
    const float* bx = xp.data() + 3 * Ka;
    float* by = yp.data() + 3 * Na;
    std::vector<int8_t> xq[1]; float sx[1];
    const int8_t* xqs[1]; float* outs[1]; float cs[1];
    for (int r = 0; r < 1; ++r) {
      sx[r] = detail::quantize_vec_i8(bx + size_t(r) * bK, bK, xq[r]);
      xqs[r] = xq[r].data(); outs[r] = by + size_t(r) * bN; cs[r] = 1.0f;
    }
    detail::real_gemv_w8_multi_neon<1>(xqs, sx, Wq.planes[3], outs, cs, true);
  }
  {
    const size_t bK = Ka * 2, bN = Na * 2;
    const float* bx = xp.data() + 4 * Ka;
    float* by = yp.data() + 4 * Na;
    std::vector<int8_t> xq[2]; float sx[2];
    const int8_t* xqs[2]; float* outs[2]; float cs[2];
    for (int r = 0; r < 2; ++r) {
      sx[r] = detail::quantize_vec_i8(bx + size_t(r) * bK, bK, xq[r]);
      xqs[r] = xq[r].data(); outs[r] = by + size_t(r) * bN; cs[r] = 1.0f;
    }
    detail::real_gemv_w8_multi_neon<2>(xqs, sx, Wq.planes[4], outs, cs, true);
  }
  wb_unpack_d4_f32(yp.data(), y_soa, 1, Na, alpha, beta);
}

// ----------------------------------------------------------------------------
// Algebra: Cl(3,1) (dim=16, sig=M_4(R))
// ----------------------------------------------------------------------------

inline void wb_gemm_fwd_cl31_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 16 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[256] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15};
  static constexpr int nz_j[256] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
  static constexpr int nz_k[256] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,2,3,0,1,6,7,4,5,10,11,8,9,14,15,12,13,3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12,4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11,5,4,7,6,1,0,3,2,13,12,15,14,9,8,11,10,6,7,4,5,2,3,0,1,14,15,12,13,10,11,8,9,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,9,8,11,10,13,12,15,14,1,0,3,2,5,4,7,6,10,11,8,9,14,15,12,13,2,3,0,1,6,7,4,5,11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4,12,13,14,15,8,9,10,11,4,5,6,7,0,1,2,3,13,12,15,14,9,8,11,10,5,4,7,6,1,0,3,2,14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};
  static constexpr double nz_v[256] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0};
  for (size_t e = 0; e < 256; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m)
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * Ap[m * K + k];
        const double* br = Bp + k * N;
        double* cr = Cp + m * N;
        for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
      }
  }
}

inline void wb_gemm_bwd_dA_cl31_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 16 * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
  static constexpr int nz_i[256] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15};
  static constexpr int nz_j[256] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
  static constexpr int nz_k[256] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,2,3,0,1,6,7,4,5,10,11,8,9,14,15,12,13,3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12,4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11,5,4,7,6,1,0,3,2,13,12,15,14,9,8,11,10,6,7,4,5,2,3,0,1,14,15,12,13,10,11,8,9,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,9,8,11,10,13,12,15,14,1,0,3,2,5,4,7,6,10,11,8,9,14,15,12,13,2,3,0,1,6,7,4,5,11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4,12,13,14,15,8,9,10,11,4,5,6,7,0,1,2,3,13,12,15,14,9,8,11,10,5,4,7,6,1,0,3,2,14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};
  static constexpr double nz_v[256] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0};
  for (size_t e = 0; e < 256; ++e) {
    const double sc = alpha * nz_v[e];
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    const double* Bp  = B  + size_t(nz_j[e]) * sB;
    double* dAp       = dA + size_t(nz_i[e]) * sDA;
    for (size_t m = 0; m < M; ++m) {
      const double* dcr = dCp + m * N; double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N; double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_gemm_bwd_dB_cl31_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 16 * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
  static constexpr int nz_i[256] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15};
  static constexpr int nz_j[256] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
  static constexpr int nz_k[256] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,2,3,0,1,6,7,4,5,10,11,8,9,14,15,12,13,3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12,4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11,5,4,7,6,1,0,3,2,13,12,15,14,9,8,11,10,6,7,4,5,2,3,0,1,14,15,12,13,10,11,8,9,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,9,8,11,10,13,12,15,14,1,0,3,2,5,4,7,6,10,11,8,9,14,15,12,13,2,3,0,1,6,7,4,5,11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4,12,13,14,15,8,9,10,11,4,5,6,7,0,1,2,3,13,12,15,14,9,8,11,10,5,4,7,6,1,0,3,2,14,15,12,13,10,11,8,9,6,7,4,5,2,3,0,1,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0};
  static constexpr double nz_v[256] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0};
  for (size_t e = 0; e < 256; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap  = A  + size_t(nz_i[e]) * sA;
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    double* dBp       = dB + size_t(nz_j[e]) * sDB;
    for (size_t m = 0; m < M; ++m) {
      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k]; double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

inline void wb_pack_cl31_f32(const float* src, float* dst, size_t R, size_t C) {
  const size_t plane = R * C;
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      const size_t pos = r * C + c;
      const float x0 = src[0 * plane + pos];
      const float x1 = src[1 * plane + pos];
      const float x2 = src[2 * plane + pos];
      const float x3 = src[3 * plane + pos];
      const float x4 = src[4 * plane + pos];
      const float x5 = src[5 * plane + pos];
      const float x6 = src[6 * plane + pos];
      const float x7 = src[7 * plane + pos];
      const float x8 = src[8 * plane + pos];
      const float x9 = src[9 * plane + pos];
      const float x10 = src[10 * plane + pos];
      const float x11 = src[11 * plane + pos];
      const float x12 = src[12 * plane + pos];
      const float x13 = src[13 * plane + pos];
      const float x14 = src[14 * plane + pos];
      const float x15 = src[15 * plane + pos];
      dst[0 * plane + (r * 4 + 0) * (C * 4) + (c * 4 + 0)] = 0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14;
      dst[0 * plane + (r * 4 + 0) * (C * 4) + (c * 4 + 1)] = 0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15;
      dst[0 * plane + (r * 4 + 0) * (C * 4) + (c * 4 + 2)] = 0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15;
      dst[0 * plane + (r * 4 + 0) * (C * 4) + (c * 4 + 3)] = 0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15;
      dst[0 * plane + (r * 4 + 1) * (C * 4) + (c * 4 + 0)] = 0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15;
      dst[0 * plane + (r * 4 + 1) * (C * 4) + (c * 4 + 1)] = 0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14;
      dst[0 * plane + (r * 4 + 1) * (C * 4) + (c * 4 + 2)] = -0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15;
      dst[0 * plane + (r * 4 + 1) * (C * 4) + (c * 4 + 3)] = -0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15;
      dst[0 * plane + (r * 4 + 2) * (C * 4) + (c * 4 + 0)] = 0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15;
      dst[0 * plane + (r * 4 + 2) * (C * 4) + (c * 4 + 1)] = -0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15;
      dst[0 * plane + (r * 4 + 2) * (C * 4) + (c * 4 + 2)] = 0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14;
      dst[0 * plane + (r * 4 + 2) * (C * 4) + (c * 4 + 3)] = 0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15;
      dst[0 * plane + (r * 4 + 3) * (C * 4) + (c * 4 + 0)] = 0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15;
      dst[0 * plane + (r * 4 + 3) * (C * 4) + (c * 4 + 1)] = -0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15;
      dst[0 * plane + (r * 4 + 3) * (C * 4) + (c * 4 + 2)] = 0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15;
      dst[0 * plane + (r * 4 + 3) * (C * 4) + (c * 4 + 3)] = 0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14;
    }
  }
}

inline void wb_unpack_cl31_f32(const float* src, float* dst, size_t R, size_t C, float alpha, float beta) {
  const size_t plane = R * C;
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      const size_t pos = r * C + c;
      const float y0 = src[0 * plane + (r * 4 + 0) * (C * 4) + (c * 4 + 0)];
      const float y1 = src[0 * plane + (r * 4 + 0) * (C * 4) + (c * 4 + 1)];
      const float y2 = src[0 * plane + (r * 4 + 0) * (C * 4) + (c * 4 + 2)];
      const float y3 = src[0 * plane + (r * 4 + 0) * (C * 4) + (c * 4 + 3)];
      const float y4 = src[0 * plane + (r * 4 + 1) * (C * 4) + (c * 4 + 0)];
      const float y5 = src[0 * plane + (r * 4 + 1) * (C * 4) + (c * 4 + 1)];
      const float y6 = src[0 * plane + (r * 4 + 1) * (C * 4) + (c * 4 + 2)];
      const float y7 = src[0 * plane + (r * 4 + 1) * (C * 4) + (c * 4 + 3)];
      const float y8 = src[0 * plane + (r * 4 + 2) * (C * 4) + (c * 4 + 0)];
      const float y9 = src[0 * plane + (r * 4 + 2) * (C * 4) + (c * 4 + 1)];
      const float y10 = src[0 * plane + (r * 4 + 2) * (C * 4) + (c * 4 + 2)];
      const float y11 = src[0 * plane + (r * 4 + 2) * (C * 4) + (c * 4 + 3)];
      const float y12 = src[0 * plane + (r * 4 + 3) * (C * 4) + (c * 4 + 0)];
      const float y13 = src[0 * plane + (r * 4 + 3) * (C * 4) + (c * 4 + 1)];
      const float y14 = src[0 * plane + (r * 4 + 3) * (C * 4) + (c * 4 + 2)];
      const float y15 = src[0 * plane + (r * 4 + 3) * (C * 4) + (c * 4 + 3)];
      { float& out_v = dst[0 * plane + pos]; const float v = y0 + y5 + y10 + y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[1 * plane + pos]; const float v = 0.331456824f * y0 + 0.209869082f * y1 + 0.332512907f * y2 + 0.857628421f * y3 + 0.209869082f * y4 + 0.931708073f * y5 - 0.168871534f * y6 - 0.243633824f * y7 + 0.332512907f * y8 - 0.168871534f * y9 - 0.891169112f * y10 + 0.258331543f * y11 + 0.857628421f * y12 - 0.243633824f * y13 + 0.258331543f * y14 - 0.371995786f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[2 * plane + pos]; const float v = 0.929003835f * y0 - 0.175809724f * y1 - 0.235790566f * y2 - 0.224601033f * y3 - 0.175809724f * y4 - 0.0524327384f * y5 - 0.936938903f * y6 + 0.297468051f * y7 - 0.235790566f * y8 - 0.936938903f * y9 + 0.0149114801f * y10 - 0.257538248f * y11 - 0.224601033f * y12 + 0.297468051f * y13 - 0.257538248f * y14 - 0.891482577f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[3 * plane + pos]; const float v = -0.125704566f * y1 - 0.490702761f * y2 - 0.862211785f * y3 + 0.125704566f * y4 - 0.862211785f * y6 + 0.490702761f * y7 + 0.490702761f * y8 + 0.862211785f * y9 - 0.125704566f * y11 + 0.862211785f * y12 - 0.490702761f * y13 + 0.125704566f * y14; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[4 * plane + pos]; const float v = -0.164585077f * y0 - 0.569707595f * y1 - 0.661279078f * y2 + 0.459407216f * y3 - 0.569707595f * y4 + 0.359403499f * y5 + 0.301089721f * y6 + 0.674986934f * y7 - 0.661279078f * y8 + 0.301089721f * y9 - 0.453426137f * y10 - 0.516197345f * y11 + 0.459407216f * y12 + 0.674986934f * y13 - 0.516197345f * y14 + 0.258607715f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[5 * plane + pos]; const float v = 0.565598409f * y1 - 0.749471597f * y2 + 0.344079592f * y3 - 0.565598409f * y4 + 0.344079592f * y6 + 0.749471597f * y7 + 0.749471597f * y8 - 0.344079592f * y9 + 0.565598409f * y11 - 0.344079592f * y12 - 0.749471597f * y13 - 0.565598409f * y14; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[6 * plane + pos]; const float v = -0.815044049f * y1 - 0.444413238f * y2 + 0.371752703f * y3 + 0.815044049f * y4 + 0.371752703f * y6 + 0.444413238f * y7 + 0.444413238f * y8 - 0.371752703f * y9 - 0.815044049f * y11 - 0.371752703f * y12 - 0.444413238f * y13 + 0.815044049f * y14; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[7 * plane + pos]; const float v = -0.774905908f * y1 + 0.629720539f * y2 - 0.0545240974f * y3 + 0.774905908f * y4 + 0.0545240974f * y6 + 0.629720539f * y7 - 0.629720539f * y8 - 0.0545240974f * y9 + 0.774905908f * y11 + 0.0545240974f * y12 - 0.629720539f * y13 - 0.774905908f * y14; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[8 * plane + pos]; const float v = 0.632074891f * y1 + 0.772216215f * y2 - 0.0645247932f * y3 - 0.632074891f * y4 + 0.0645247932f * y6 + 0.772216215f * y7 - 0.772216215f * y8 - 0.0645247932f * y9 - 0.632074891f * y11 + 0.0645247932f * y12 - 0.772216215f * y13 + 0.632074891f * y14; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[9 * plane + pos]; const float v = -0.334086539f * y0 - 0.474224364f * y1 + 0.811583485f * y2 - 0.0694959344f * y3 - 0.474224364f * y4 + 0.331687368f * y5 + 0.0681877556f * y6 + 0.812677779f * y7 + 0.811583485f * y8 + 0.0681877556f * y9 + 0.409160339f * y10 + 0.411424956f * y11 - 0.0694959344f * y12 + 0.812677779f * y13 + 0.411424956f * y14 - 0.406761168f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[10 * plane + pos]; const float v = 0.278713875f * y0 + 0.775854895f * y1 + 0.564083066f * y2 - 0.0466696036f * y3 + 0.775854895f * y4 - 0.280378776f * y5 + 0.0488757551f * y6 + 0.56307023f * y7 + 0.564083066f * y8 + 0.0488757551f * y9 - 0.405320548f * y10 - 0.717730248f * y11 - 0.0466696036f * y12 + 0.56307023f * y13 - 0.717730248f * y14 + 0.406985448f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[11 * plane + pos]; const float v = 0.402749292f * y0 + 0.697476416f * y1 - 0.553093481f * y2 + 0.21308979f * y3 + 0.697476416f * y4 - 0.243839892f * y5 + 0.407231999f * y6 + 0.536871359f * y7 - 0.553093481f * y8 + 0.407231999f * y9 + 0.355107966f * y10 + 0.634151427f * y11 + 0.21308979f * y12 + 0.536871359f * y13 + 0.634151427f * y14 - 0.514017366f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[12 * plane + pos]; const float v = 0.900391449f * y0 - 0.4161229f * y1 + 0.126524236f * y2 - 0.0113397236f * y3 - 0.4161229f * y4 - 0.900761474f * y5 + 0.00989528643f * y6 + 0.123986221f * y7 + 0.126524236f * y8 + 0.00989528643f * y9 - 0.817498055f * y10 + 0.561774537f * y11 - 0.0113397236f * y12 + 0.123986221f * y13 + 0.561774537f * y14 + 0.81786808f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[13 * plane + pos]; const float v = 0.243455232f * y0 - 0.21734434f * y1 + 0.253979191f * y2 + 0.910486441f * y3 - 0.21734434f * y4 - 0.958456337f * y5 + 0.0369579152f * y6 - 0.18098895f * y7 + 0.253979191f * y8 + 0.0369579152f * y9 + 0.914053008f * y10 - 0.31406334f * y11 + 0.910486441f * y12 - 0.18098895f * y13 - 0.31406334f * y14 - 0.199051903f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[14 * plane + pos]; const float v = 0.882339253f * y0 - 0.258397793f * y1 + 0.182385f * y2 - 0.348487782f * y3 - 0.258397793f * y4 + 0.147998504f * y5 + 0.91029268f * y6 - 0.287566098f * y7 + 0.182385f * y8 + 0.91029268f * y9 - 0.195973036f * y10 - 0.315749137f * y11 - 0.348487782f * y12 - 0.287566098f * y13 - 0.315749137f * y14 - 0.834364721f * y15; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
      { float& out_v = dst[15 * plane + pos]; const float v = 0.00147180456f * y1 - 0.0844639564f * y2 - 0.996425448f * y3 - 0.00147180456f * y4 + 0.996425448f * y6 - 0.0844639564f * y7 + 0.0844639564f * y8 - 0.996425448f * y9 - 0.00147180456f * y11 + 0.996425448f * y12 + 0.0844639564f * y13 + 0.00147180456f * y14; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }
    }
  }
}

inline void wb_gemm_fwd_cl31_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = M, colsA = K;
  const size_t rowsB = K, colsB = N;
  std::vector<float> Ap(16 * M * K), Bp(16 * K * N), Cp(16 * M * N, 0.0f);
  wb_pack_cl31_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_cl31_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 4, N * 4, K * 4, false, false, 1.0f, 0.0f);
  }
  wb_unpack_cl31_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_gemm_bwd_dA_cl31_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = M, colsA = K;
  const size_t rowsB = N, colsB = K;
  std::vector<float> Ap(16 * M * K), Bp(16 * K * N), Cp(16 * M * N, 0.0f);
  wb_pack_cl31_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_cl31_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 4, N * 4, K * 4, false, true, 1.0f, 0.0f);
  }
  wb_unpack_cl31_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_gemm_bwd_dB_cl31_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K;
  const size_t rowsA = K, colsA = M;
  const size_t rowsB = K, colsB = N;
  std::vector<float> Ap(16 * M * K), Bp(16 * K * N), Cp(16 * M * N, 0.0f);
  wb_pack_cl31_f32(A, Ap.data(), rowsA, colsA);
  wb_pack_cl31_f32(B, Bp.data(), rowsB, colsB);
  const size_t pA = M * K, pB = K * N, pC = M * N;
  {
    const float* blkA = Ap.data() + 0 * pA;
    const float* blkB = Bp.data() + 0 * pB;
    float* blkC = Cp.data() + 0 * pC;
    detail::real_gemm_neon(blkA, blkB, blkC, M * 4, N * 4, K * 4, true, false, 1.0f, 0.0f);
  }
  wb_unpack_cl31_f32(Cp.data(), C, M, N, p.alpha, p.beta);
}

inline void wb_polar_ns5_cl31_f32(const float* B_in, float* U_out, size_t Ka, size_t Na, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const size_t plane = Ka * Na, total = size_t(16) * plane;
  double sum_sq = 0.0;
  for (size_t i = 0; i < total; ++i) sum_sq += double(B_in[i]) * double(B_in[i]);
  const double fnorm = std::sqrt(double(16) * sum_sq);
  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }
  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));
  std::vector<float> Xp(total, 0.0f);
  for (size_t r = 0; r < Ka; ++r) {
    for (size_t c = 0; c < Na; ++c) {
      const size_t pos = r * Na + c;
      const float x0 = inv_f * B_in[0 * plane + pos];
      const float x1 = inv_f * B_in[1 * plane + pos];
      const float x2 = inv_f * B_in[2 * plane + pos];
      const float x3 = inv_f * B_in[3 * plane + pos];
      const float x4 = inv_f * B_in[4 * plane + pos];
      const float x5 = inv_f * B_in[5 * plane + pos];
      const float x6 = inv_f * B_in[6 * plane + pos];
      const float x7 = inv_f * B_in[7 * plane + pos];
      const float x8 = inv_f * B_in[8 * plane + pos];
      const float x9 = inv_f * B_in[9 * plane + pos];
      const float x10 = inv_f * B_in[10 * plane + pos];
      const float x11 = inv_f * B_in[11 * plane + pos];
      const float x12 = inv_f * B_in[12 * plane + pos];
      const float x13 = inv_f * B_in[13 * plane + pos];
      const float x14 = inv_f * B_in[14 * plane + pos];
      const float x15 = inv_f * B_in[15 * plane + pos];
      Xp[0 * plane + (r * 4 + 0) * (Na * 4) + (c * 4 + 0)] = x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14;
      Xp[0 * plane + (r * 4 + 0) * (Na * 4) + (c * 4 + 1)] = 0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15;
      Xp[0 * plane + (r * 4 + 0) * (Na * 4) + (c * 4 + 2)] = 0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15;
      Xp[0 * plane + (r * 4 + 0) * (Na * 4) + (c * 4 + 3)] = 0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15;
      Xp[0 * plane + (r * 4 + 1) * (Na * 4) + (c * 4 + 0)] = 0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15;
      Xp[0 * plane + (r * 4 + 1) * (Na * 4) + (c * 4 + 1)] = x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14;
      Xp[0 * plane + (r * 4 + 1) * (Na * 4) + (c * 4 + 2)] = -0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15;
      Xp[0 * plane + (r * 4 + 1) * (Na * 4) + (c * 4 + 3)] = -0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15;
      Xp[0 * plane + (r * 4 + 2) * (Na * 4) + (c * 4 + 0)] = 0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15;
      Xp[0 * plane + (r * 4 + 2) * (Na * 4) + (c * 4 + 1)] = -0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15;
      Xp[0 * plane + (r * 4 + 2) * (Na * 4) + (c * 4 + 2)] = x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14;
      Xp[0 * plane + (r * 4 + 2) * (Na * 4) + (c * 4 + 3)] = 0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15;
      Xp[0 * plane + (r * 4 + 3) * (Na * 4) + (c * 4 + 0)] = 0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15;
      Xp[0 * plane + (r * 4 + 3) * (Na * 4) + (c * 4 + 1)] = -0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15;
      Xp[0 * plane + (r * 4 + 3) * (Na * 4) + (c * 4 + 2)] = 0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15;
      Xp[0 * plane + (r * 4 + 3) * (Na * 4) + (c * 4 + 3)] = x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14;
    }
  }
  {
    const size_t bK = Ka * 4, bN = Na * 4, br = std::min(bK, bN);
    const size_t bsz = size_t(1) * bK * bN, brr = size_t(1) * br * br;
    float* blkX = Xp.data() + 0 * plane;
    std::vector<float> Xn(bsz), A(brr), A2(brr), M(brr);
    for (int it = 0; it < 5; ++it) {
      if (bK <= bN) {
        detail::real_gemm_neon(blkX, blkX, A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(M.data(), blkX, Xn.data(), bK, bN, bK, false, false, 1.0f, kA);
      } else {
        detail::real_gemm_neon(blkX, blkX, A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);
        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);
        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));
        detail::real_gemm_neon(blkX, M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);
      }
      std::memcpy(blkX, Xn.data(), bsz * sizeof(float));
    }
  }
  for (size_t r = 0; r < Ka; ++r) {
    for (size_t c = 0; c < Na; ++c) {
      const size_t pos = r * Na + c;
      const float y0 = Xp[0 * plane + (r * 4 + 0) * (Na * 4) + (c * 4 + 0)];
      const float y1 = Xp[0 * plane + (r * 4 + 0) * (Na * 4) + (c * 4 + 1)];
      const float y2 = Xp[0 * plane + (r * 4 + 0) * (Na * 4) + (c * 4 + 2)];
      const float y3 = Xp[0 * plane + (r * 4 + 0) * (Na * 4) + (c * 4 + 3)];
      const float y4 = Xp[0 * plane + (r * 4 + 1) * (Na * 4) + (c * 4 + 0)];
      const float y5 = Xp[0 * plane + (r * 4 + 1) * (Na * 4) + (c * 4 + 1)];
      const float y6 = Xp[0 * plane + (r * 4 + 1) * (Na * 4) + (c * 4 + 2)];
      const float y7 = Xp[0 * plane + (r * 4 + 1) * (Na * 4) + (c * 4 + 3)];
      const float y8 = Xp[0 * plane + (r * 4 + 2) * (Na * 4) + (c * 4 + 0)];
      const float y9 = Xp[0 * plane + (r * 4 + 2) * (Na * 4) + (c * 4 + 1)];
      const float y10 = Xp[0 * plane + (r * 4 + 2) * (Na * 4) + (c * 4 + 2)];
      const float y11 = Xp[0 * plane + (r * 4 + 2) * (Na * 4) + (c * 4 + 3)];
      const float y12 = Xp[0 * plane + (r * 4 + 3) * (Na * 4) + (c * 4 + 0)];
      const float y13 = Xp[0 * plane + (r * 4 + 3) * (Na * 4) + (c * 4 + 1)];
      const float y14 = Xp[0 * plane + (r * 4 + 3) * (Na * 4) + (c * 4 + 2)];
      const float y15 = Xp[0 * plane + (r * 4 + 3) * (Na * 4) + (c * 4 + 3)];
      U_out[0 * plane + pos] = 0.25f * y0 + 0.25f * y5 + 0.25f * y10 + 0.25f * y15;
      U_out[1 * plane + pos] = 0.0828642061f * y0 + 0.0524672704f * y1 + 0.0831282267f * y2 + 0.214407105f * y3 + 0.0524672704f * y4 + 0.232927018f * y5 - 0.0422178835f * y6 - 0.0609084561f * y7 + 0.0831282267f * y8 - 0.0422178835f * y9 - 0.222792278f * y10 + 0.0645828857f * y11 + 0.214407105f * y12 - 0.0609084561f * y13 + 0.0645828857f * y14 - 0.0929989464f * y15;
      U_out[2 * plane + pos] = 0.232250959f * y0 - 0.0439524309f * y1 - 0.0589476414f * y2 - 0.0561502583f * y3 - 0.0439524309f * y4 - 0.0131081846f * y5 - 0.234234726f * y6 + 0.0743670128f * y7 - 0.0589476414f * y8 - 0.234234726f * y9 + 0.00372787002f * y10 - 0.0643845621f * y11 - 0.0561502583f * y12 + 0.0743670128f * y13 - 0.0643845621f * y14 - 0.222870644f * y15;
      U_out[3 * plane + pos] = -0.0314261415f * y1 - 0.12267569f * y2 - 0.215552946f * y3 + 0.0314261415f * y4 - 0.215552946f * y6 + 0.12267569f * y7 + 0.12267569f * y8 + 0.215552946f * y9 - 0.0314261415f * y11 + 0.215552946f * y12 - 0.12267569f * y13 + 0.0314261415f * y14;
      U_out[4 * plane + pos] = -0.0411462692f * y0 - 0.142426899f * y1 - 0.16531977f * y2 + 0.114851804f * y3 - 0.142426899f * y4 + 0.0898508747f * y5 + 0.0752724303f * y6 + 0.168746734f * y7 - 0.16531977f * y8 + 0.0752724303f * y9 - 0.113356534f * y10 - 0.129049336f * y11 + 0.114851804f * y12 + 0.168746734f * y13 - 0.129049336f * y14 + 0.0646519289f * y15;
      U_out[5 * plane + pos] = 0.141399602f * y1 - 0.187367899f * y2 + 0.086019898f * y3 - 0.141399602f * y4 + 0.086019898f * y6 + 0.187367899f * y7 + 0.187367899f * y8 - 0.086019898f * y9 + 0.141399602f * y11 - 0.086019898f * y12 - 0.187367899f * y13 - 0.141399602f * y14;
      U_out[6 * plane + pos] = -0.203761012f * y1 - 0.111103309f * y2 + 0.0929381757f * y3 + 0.203761012f * y4 + 0.0929381757f * y6 + 0.111103309f * y7 + 0.111103309f * y8 - 0.0929381757f * y9 - 0.203761012f * y11 - 0.0929381757f * y12 - 0.111103309f * y13 + 0.203761012f * y14;
      U_out[7 * plane + pos] = -0.193726477f * y1 + 0.157430135f * y2 - 0.0136310243f * y3 + 0.193726477f * y4 + 0.0136310243f * y6 + 0.157430135f * y7 - 0.157430135f * y8 - 0.0136310243f * y9 + 0.193726477f * y11 + 0.0136310243f * y12 - 0.157430135f * y13 - 0.193726477f * y14;
      U_out[8 * plane + pos] = 0.158018723f * y1 + 0.193054054f * y2 - 0.0161311983f * y3 - 0.158018723f * y4 + 0.0161311983f * y6 + 0.193054054f * y7 - 0.193054054f * y8 - 0.0161311983f * y9 - 0.158018723f * y11 + 0.0161311983f * y12 - 0.193054054f * y13 + 0.158018723f * y14;
      U_out[9 * plane + pos] = -0.0835216347f * y0 - 0.118556091f * y1 + 0.202895871f * y2 - 0.0173739836f * y3 - 0.118556091f * y4 + 0.0829218419f * y5 + 0.0170469389f * y6 + 0.203169445f * y7 + 0.202895871f * y8 + 0.0170469389f * y9 + 0.102290085f * y10 + 0.102856239f * y11 - 0.0173739836f * y12 + 0.203169445f * y13 + 0.102856239f * y14 - 0.101690292f * y15;
      U_out[10 * plane + pos] = 0.0696784687f * y0 + 0.193963724f * y1 + 0.141020767f * y2 - 0.0116674009f * y3 + 0.193963724f * y4 - 0.0700946939f * y5 + 0.0122189388f * y6 + 0.140767558f * y7 + 0.141020767f * y8 + 0.0122189388f * y9 - 0.101330137f * y10 - 0.179432562f * y11 - 0.0116674009f * y12 + 0.140767558f * y13 - 0.179432562f * y14 + 0.101746362f * y15;
      U_out[11 * plane + pos] = 0.100687323f * y0 + 0.174369104f * y1 - 0.13827337f * y2 + 0.0532724475f * y3 + 0.174369104f * y4 - 0.0609599729f * y5 + 0.101808f * y6 + 0.13421784f * y7 - 0.13827337f * y8 + 0.101808f * y9 + 0.0887769915f * y10 + 0.158537857f * y11 + 0.0532724475f * y12 + 0.13421784f * y13 + 0.158537857f * y14 - 0.128504341f * y15;
      U_out[12 * plane + pos] = 0.225097862f * y0 - 0.104030725f * y1 + 0.031631059f * y2 - 0.00283493089f * y3 - 0.104030725f * y4 - 0.225190368f * y5 + 0.00247382161f * y6 + 0.0309965554f * y7 + 0.031631059f * y8 + 0.00247382161f * y9 - 0.204374514f * y10 + 0.140443634f * y11 - 0.00283493089f * y12 + 0.0309965554f * y13 + 0.140443634f * y14 + 0.20446702f * y15;
      U_out[13 * plane + pos] = 0.0608638079f * y0 - 0.0543360851f * y1 + 0.0634947977f * y2 + 0.22762161f * y3 - 0.0543360851f * y4 - 0.239614084f * y5 + 0.0092394788f * y6 - 0.0452472375f * y7 + 0.0634947977f * y8 + 0.0092394788f * y9 + 0.228513252f * y10 - 0.078515835f * y11 + 0.22762161f * y12 - 0.0452472375f * y13 - 0.078515835f * y14 - 0.0497629757f * y15;
      U_out[14 * plane + pos] = 0.220584813f * y0 - 0.0645994482f * y1 + 0.0455962501f * y2 - 0.0871219455f * y3 - 0.0645994482f * y4 + 0.0369996259f * y5 + 0.22757317f * y6 - 0.0718915245f * y7 + 0.0455962501f * y8 + 0.22757317f * y9 - 0.048993259f * y10 - 0.0789372844f * y11 - 0.0871219455f * y12 - 0.0718915245f * y13 - 0.0789372844f * y14 - 0.20859118f * y15;
      U_out[15 * plane + pos] = 0.00036795114f * y1 - 0.0211159891f * y2 - 0.249106362f * y3 - 0.00036795114f * y4 + 0.249106362f * y6 - 0.0211159891f * y7 + 0.0211159891f * y8 - 0.249106362f * y9 - 0.00036795114f * y11 + 0.249106362f * y12 + 0.0211159891f * y13 + 0.00036795114f * y14;
    }
  }
}

inline void wb_spinor_pack_phi_cl31_fp64(const double* W, double* Wp, size_t Ks, size_t Ns) {
  const size_t plane = Ks * Ns;
  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {
    const size_t pos = r * Ns + c;
    const double x0 = W[0 * plane + pos];
    const double x1 = W[1 * plane + pos];
    const double x2 = W[2 * plane + pos];
    const double x3 = W[3 * plane + pos];
    const double x4 = W[4 * plane + pos];
    const double x5 = W[5 * plane + pos];
    const double x6 = W[6 * plane + pos];
    const double x7 = W[7 * plane + pos];
    const double x8 = W[8 * plane + pos];
    const double x9 = W[9 * plane + pos];
    const double x10 = W[10 * plane + pos];
    const double x11 = W[11 * plane + pos];
    const double x12 = W[12 * plane + pos];
    const double x13 = W[13 * plane + pos];
    const double x14 = W[14 * plane + pos];
    const double x15 = W[15 * plane + pos];
    Wp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 0)] = 1.0 * x0 + 0.33145682442293056 * x1 + 0.92900383533148612 * x2 - 0.16458507673194456 * x4 - 0.33408653865294463 * x9 + 0.27871387499306222 * x10 + 0.40274929166901546 * x11 + 0.90039144852516839 * x12 + 0.24345523166640962 * x13 + 0.88233925348154263 * x14;
    Wp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 1)] = 0.20986908160000955 * x1 - 0.17580972366491154 * x2 - 0.12570456614963227 * x3 - 0.569707595022656 * x4 + 0.56559840890029711 * x5 - 0.81504404905415295 * x6 - 0.77490590772476398 * x7 + 0.63207489110436432 * x8 - 0.47422436393738215 * x9 + 0.77585489533748608 * x10 + 0.69747641566024199 * x11 - 0.41612289989903062 * x12 - 0.21734434037991812 * x13 - 0.2583977928272006 * x14 + 0.0014718045619751847 * x15;
    Wp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 2)] = 0.33251290667419553 * x1 - 0.23579056575562282 * x2 - 0.49070276094866067 * x3 - 0.66127907801353203 * x4 - 0.74947159672172825 * x5 - 0.44441323799449062 * x6 + 0.62972053879264356 * x7 + 0.77221621524875772 * x8 + 0.81158348457454144 * x9 + 0.56408306601439973 * x10 - 0.5530934813455004 * x11 + 0.12652423590779835 * x12 + 0.25397919096615768 * x13 + 0.18238500035961799 * x14 - 0.084463956393186629 * x15;
    Wp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 3)] = 0.85762842130314021 * x1 - 0.22460103317862234 * x2 - 0.86221178514707086 * x3 + 0.45940721552041119 * x4 + 0.3440795918923964 * x5 + 0.3717527027429221 * x6 - 0.054524097387900559 * x7 - 0.064524793237122444 * x8 - 0.069495934448917579 * x9 - 0.046669603630284641 * x10 + 0.21308978987967828 * x11 - 0.01133972355582501 * x12 + 0.91048644055540628 * x13 - 0.34848778181091489 * x14 - 0.99642544822066126 * x15;
    Wp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 0)] = 0.20986908160000955 * x1 - 0.17580972366491154 * x2 + 0.1257045661496323 * x3 - 0.569707595022656 * x4 - 0.565598408900297 * x5 + 0.81504404905415284 * x6 + 0.7749059077247642 * x7 - 0.63207489110436443 * x8 - 0.4742243639373821 * x9 + 0.77585489533748597 * x10 + 0.6974764156602421 * x11 - 0.41612289989903067 * x12 - 0.21734434037991818 * x13 - 0.25839779282720055 * x14 - 0.0014718045619751877 * x15;
    Wp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 1)] = 1.0 * x0 + 0.93170807291301816 * x1 - 0.052432738418352914 * x2 + 0.35940349860660098 * x4 + 0.33168736755372707 * x9 - 0.28037877562999269 * x10 - 0.24383989174831505 * x11 - 0.9007614736330074 * x12 - 0.95845633709532163 * x13 + 0.14799850362078396 * x14;
    Wp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 2)] = -0.16887153411709624 * x1 - 0.93693890276453395 * x2 - 0.86221178514706953 * x3 + 0.30108972127152772 * x4 + 0.3440795918923974 * x5 + 0.37175270274292088 * x6 + 0.05452409738790083 * x7 + 0.064524793237122985 * x8 + 0.06818775558675394 * x9 + 0.048875755060535563 * x10 + 0.40723199850279035 * x11 + 0.0098952864315491641 * x12 + 0.036957915211993722 * x13 + 0.91029267983232454 * x14 + 0.99642544822065993 * x15;
    Wp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 3)] = -0.24363382446208046 * x1 + 0.29746805121426523 * x2 + 0.49070276094865994 * x3 + 0.6749869340272252 * x4 + 0.74947159672172858 * x5 + 0.44441323799449051 * x6 + 0.62972053879264323 * x7 + 0.77221621524875783 * x8 + 0.81267777922218842 * x9 + 0.56307023018834013 * x10 + 0.53687135906596584 * x11 + 0.12398622143026328 * x12 - 0.18098895018708289 * x13 - 0.28756609784835058 * x14 - 0.084463956393185796 * x15;
    Wp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 0)] = 0.33251290667419559 * x1 - 0.23579056575562285 * x2 + 0.49070276094866067 * x3 - 0.66127907801353203 * x4 + 0.74947159672172814 * x5 + 0.44441323799449067 * x6 - 0.62972053879264345 * x7 - 0.77221621524875772 * x8 + 0.81158348457454166 * x9 + 0.56408306601439961 * x10 - 0.5530934813455004 * x11 + 0.12652423590779832 * x12 + 0.25397919096615768 * x13 + 0.18238500035961797 * x14 + 0.08446395639318667 * x15;
    Wp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 1)] = -0.16887153411709627 * x1 - 0.93693890276453395 * x2 + 0.86221178514706953 * x3 + 0.30108972127152772 * x4 - 0.34407959189239745 * x5 - 0.37175270274292094 * x6 - 0.054524097387900809 * x7 - 0.064524793237122999 * x8 + 0.068187755586753968 * x9 + 0.048875755060535556 * x10 + 0.40723199850279046 * x11 + 0.009895286431549178 * x12 + 0.036957915211993722 * x13 + 0.91029267983232431 * x14 - 0.99642544822065993 * x15;
    Wp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 2)] = 1.0 * x0 - 0.8911691117758771 * x1 + 0.014911480063292388 * x2 - 0.45342613729130993 * x4 + 0.40916033936198576 * x9 - 0.4053205475199344 * x10 + 0.35510796607476564 * x11 - 0.8174980553195994 * x12 + 0.9140530080473801 * x13 - 0.19597303618044096 * x14;
    Wp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 3)] = 0.25833154293777649 * x1 - 0.25753824832315342 * x2 - 0.12570456614963227 * x3 - 0.5161973447697028 * x4 + 0.56559840890029645 * x5 - 0.81504404905415284 * x6 + 0.7749059077247642 * x7 - 0.63207489110436366 * x8 + 0.41142495579032723 * x9 - 0.71773024804671637 * x10 + 0.63415142727804696 * x11 + 0.56177453714373693 * x12 - 0.3140633400110493 * x13 - 0.31574913741407007 * x14 - 0.0014718045619738713 * x15;
    Wp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 0)] = 0.85762842130314021 * x1 - 0.22460103317862234 * x2 + 0.86221178514707086 * x3 + 0.45940721552041119 * x4 - 0.3440795918923964 * x5 - 0.37175270274292205 * x6 + 0.054524097387900566 * x7 + 0.064524793237122458 * x8 - 0.069495934448917593 * x9 - 0.046669603630284676 * x10 + 0.21308978987967828 * x11 - 0.011339723555825005 * x12 + 0.9104864405554064 * x13 - 0.34848778181091478 * x14 + 0.99642544822066104 * x15;
    Wp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 1)] = -0.24363382446208037 * x1 + 0.29746805121426523 * x2 - 0.49070276094865994 * x3 + 0.67498693402722498 * x4 - 0.74947159672172858 * x5 - 0.44441323799449051 * x6 - 0.62972053879264311 * x7 - 0.77221621524875794 * x8 + 0.81267777922218842 * x9 + 0.56307023018834013 * x10 + 0.53687135906596584 * x11 + 0.12398622143026328 * x12 - 0.18098895018708291 * x13 - 0.28756609784835058 * x14 + 0.084463956393185796 * x15;
    Wp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 2)] = 0.25833154293777649 * x1 - 0.25753824832315347 * x2 + 0.12570456614963227 * x3 - 0.51619734476970269 * x4 - 0.56559840890029667 * x5 + 0.81504404905415262 * x6 - 0.7749059077247642 * x7 + 0.63207489110436355 * x8 + 0.41142495579032728 * x9 - 0.71773024804671637 * x10 + 0.63415142727804696 * x11 + 0.56177453714373693 * x12 - 0.3140633400110493 * x13 - 0.31574913741407012 * x14 + 0.0014718045619738619 * x15;
    Wp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 3)] = 1.0 * x0 - 0.37199578556007157 * x1 - 0.8914825769764253 * x2 + 0.25860771541665284 * x4 - 0.40676116826277048 * x9 + 0.40698544815686299 * x10 - 0.51401736599546499 * x11 + 0.81786808042744097 * x12 - 0.19905190261846958 * x13 - 0.83436472092188485 * x14;
  }
}

inline void wb_spinor_fwd_cl31_fp64(const double* X, const double* W, double* Y, const WbGemmParams& p) {
  std::vector<double> Wp(16 * size_t(p.K) * p.N);
  wb_spinor_pack_phi_cl31_fp64(W, Wp.data(), p.K, p.N);
  WbGemmParams gp{p.M, p.N * 4U, p.K * 4U, p.alpha, p.beta};
  for (size_t m = 0; m < gp.M; ++m) for (size_t c = 0; c < gp.N; ++c) {
    double acc = 0.0; for (size_t k = 0; k < gp.K; ++k) acc += X[m * gp.K + k] * Wp[k * gp.N + c];
    double& dst = Y[m * gp.N + c]; dst = (gp.beta == 0.0f) ? (double(gp.alpha) * acc) : (double(gp.alpha) * acc + double(gp.beta) * dst);
  }
}

inline void wb_spinor_bwd_dX_cl31_fp64(const double* dY, const double* W, double* dX, const WbGemmParams& p) {
  std::vector<double> Wp(16 * size_t(p.K) * p.N);
  wb_spinor_pack_phi_cl31_fp64(W, Wp.data(), p.K, p.N);
  WbGemmParams gp{p.M, p.N * 4U, p.K * 4U, p.alpha, p.beta};
  for (size_t m = 0; m < gp.M; ++m) for (size_t k = 0; k < gp.K; ++k) {
    double acc = 0.0; for (size_t c = 0; c < gp.N; ++c) acc += dY[m * gp.N + c] * Wp[k * gp.N + c];
    double& dst = dX[m * gp.K + k]; dst = (gp.beta == 0.0f) ? (double(gp.alpha) * acc) : (double(gp.alpha) * acc + double(gp.beta) * dst);
  }
}

inline void wb_spinor_bwd_dW_cl31_fp64(const double* X, const double* dY, double* dW, const WbGemmParams& p) {
  const size_t Ks = p.K, Ns = p.N, plane = Ks * Ns;
  std::vector<double> Gp(16 * plane, 0.0);
  WbGemmParams gp{p.M, p.N * 4U, p.K * 4U, 1.0f, 0.0f};
  for (size_t k = 0; k < gp.K; ++k) for (size_t c = 0; c < gp.N; ++c) {
    double acc = 0.0; for (size_t m = 0; m < gp.M; ++m) acc += X[m * gp.K + k] * dY[m * gp.N + c];
    Gp[k * gp.N + c] = acc;
  }
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {
    const size_t pos = r * Ns + c;
    const double y0 = Gp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 0)];
    const double y1 = Gp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 1)];
    const double y2 = Gp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 2)];
    const double y3 = Gp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 3)];
    const double y4 = Gp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 0)];
    const double y5 = Gp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 1)];
    const double y6 = Gp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 2)];
    const double y7 = Gp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 3)];
    const double y8 = Gp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 0)];
    const double y9 = Gp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 1)];
    const double y10 = Gp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 2)];
    const double y11 = Gp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 3)];
    const double y12 = Gp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 0)];
    const double y13 = Gp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 1)];
    const double y14 = Gp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 2)];
    const double y15 = Gp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 3)];
    { double& dst = dW[0 * plane + pos]; const double v = 1.0 * y0 + 1.0 * y5 + 1.0 * y10 + 1.0 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[1 * plane + pos]; const double v = 0.33145682442293056 * y0 + 0.20986908160000955 * y1 + 0.33251290667419553 * y2 + 0.85762842130314021 * y3 + 0.20986908160000955 * y4 + 0.93170807291301816 * y5 - 0.16887153411709624 * y6 - 0.24363382446208046 * y7 + 0.33251290667419559 * y8 - 0.16887153411709627 * y9 - 0.8911691117758771 * y10 + 0.25833154293777649 * y11 + 0.85762842130314021 * y12 - 0.24363382446208037 * y13 + 0.25833154293777649 * y14 - 0.37199578556007157 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[2 * plane + pos]; const double v = 0.92900383533148612 * y0 - 0.17580972366491154 * y1 - 0.23579056575562282 * y2 - 0.22460103317862234 * y3 - 0.17580972366491154 * y4 - 0.052432738418352914 * y5 - 0.93693890276453395 * y6 + 0.29746805121426523 * y7 - 0.23579056575562285 * y8 - 0.93693890276453395 * y9 + 0.014911480063292388 * y10 - 0.25753824832315342 * y11 - 0.22460103317862234 * y12 + 0.29746805121426523 * y13 - 0.25753824832315347 * y14 - 0.8914825769764253 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[3 * plane + pos]; const double v = -0.12570456614963227 * y1 - 0.49070276094866067 * y2 - 0.86221178514707086 * y3 + 0.1257045661496323 * y4 - 0.86221178514706953 * y6 + 0.49070276094865994 * y7 + 0.49070276094866067 * y8 + 0.86221178514706953 * y9 - 0.12570456614963227 * y11 + 0.86221178514707086 * y12 - 0.49070276094865994 * y13 + 0.12570456614963227 * y14; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[4 * plane + pos]; const double v = -0.16458507673194456 * y0 - 0.569707595022656 * y1 - 0.66127907801353203 * y2 + 0.45940721552041119 * y3 - 0.569707595022656 * y4 + 0.35940349860660098 * y5 + 0.30108972127152772 * y6 + 0.6749869340272252 * y7 - 0.66127907801353203 * y8 + 0.30108972127152772 * y9 - 0.45342613729130993 * y10 - 0.5161973447697028 * y11 + 0.45940721552041119 * y12 + 0.67498693402722498 * y13 - 0.51619734476970269 * y14 + 0.25860771541665284 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[5 * plane + pos]; const double v = 0.56559840890029711 * y1 - 0.74947159672172825 * y2 + 0.3440795918923964 * y3 - 0.565598408900297 * y4 + 0.3440795918923974 * y6 + 0.74947159672172858 * y7 + 0.74947159672172814 * y8 - 0.34407959189239745 * y9 + 0.56559840890029645 * y11 - 0.3440795918923964 * y12 - 0.74947159672172858 * y13 - 0.56559840890029667 * y14; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[6 * plane + pos]; const double v = -0.81504404905415295 * y1 - 0.44441323799449062 * y2 + 0.3717527027429221 * y3 + 0.81504404905415284 * y4 + 0.37175270274292088 * y6 + 0.44441323799449051 * y7 + 0.44441323799449067 * y8 - 0.37175270274292094 * y9 - 0.81504404905415284 * y11 - 0.37175270274292205 * y12 - 0.44441323799449051 * y13 + 0.81504404905415262 * y14; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[7 * plane + pos]; const double v = -0.77490590772476398 * y1 + 0.62972053879264356 * y2 - 0.054524097387900559 * y3 + 0.7749059077247642 * y4 + 0.05452409738790083 * y6 + 0.62972053879264323 * y7 - 0.62972053879264345 * y8 - 0.054524097387900809 * y9 + 0.7749059077247642 * y11 + 0.054524097387900566 * y12 - 0.62972053879264311 * y13 - 0.7749059077247642 * y14; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[8 * plane + pos]; const double v = 0.63207489110436432 * y1 + 0.77221621524875772 * y2 - 0.064524793237122444 * y3 - 0.63207489110436443 * y4 + 0.064524793237122985 * y6 + 0.77221621524875783 * y7 - 0.77221621524875772 * y8 - 0.064524793237122999 * y9 - 0.63207489110436366 * y11 + 0.064524793237122458 * y12 - 0.77221621524875794 * y13 + 0.63207489110436355 * y14; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[9 * plane + pos]; const double v = -0.33408653865294463 * y0 - 0.47422436393738215 * y1 + 0.81158348457454144 * y2 - 0.069495934448917579 * y3 - 0.4742243639373821 * y4 + 0.33168736755372707 * y5 + 0.06818775558675394 * y6 + 0.81267777922218842 * y7 + 0.81158348457454166 * y8 + 0.068187755586753968 * y9 + 0.40916033936198576 * y10 + 0.41142495579032723 * y11 - 0.069495934448917593 * y12 + 0.81267777922218842 * y13 + 0.41142495579032728 * y14 - 0.40676116826277048 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[10 * plane + pos]; const double v = 0.27871387499306222 * y0 + 0.77585489533748608 * y1 + 0.56408306601439973 * y2 - 0.046669603630284641 * y3 + 0.77585489533748597 * y4 - 0.28037877562999269 * y5 + 0.048875755060535563 * y6 + 0.56307023018834013 * y7 + 0.56408306601439961 * y8 + 0.048875755060535556 * y9 - 0.4053205475199344 * y10 - 0.71773024804671637 * y11 - 0.046669603630284676 * y12 + 0.56307023018834013 * y13 - 0.71773024804671637 * y14 + 0.40698544815686299 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[11 * plane + pos]; const double v = 0.40274929166901546 * y0 + 0.69747641566024199 * y1 - 0.5530934813455004 * y2 + 0.21308978987967828 * y3 + 0.6974764156602421 * y4 - 0.24383989174831505 * y5 + 0.40723199850279035 * y6 + 0.53687135906596584 * y7 - 0.5530934813455004 * y8 + 0.40723199850279046 * y9 + 0.35510796607476564 * y10 + 0.63415142727804696 * y11 + 0.21308978987967828 * y12 + 0.53687135906596584 * y13 + 0.63415142727804696 * y14 - 0.51401736599546499 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[12 * plane + pos]; const double v = 0.90039144852516839 * y0 - 0.41612289989903062 * y1 + 0.12652423590779835 * y2 - 0.01133972355582501 * y3 - 0.41612289989903067 * y4 - 0.9007614736330074 * y5 + 0.0098952864315491641 * y6 + 0.12398622143026328 * y7 + 0.12652423590779832 * y8 + 0.009895286431549178 * y9 - 0.8174980553195994 * y10 + 0.56177453714373693 * y11 - 0.011339723555825005 * y12 + 0.12398622143026328 * y13 + 0.56177453714373693 * y14 + 0.81786808042744097 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[13 * plane + pos]; const double v = 0.24345523166640962 * y0 - 0.21734434037991812 * y1 + 0.25397919096615768 * y2 + 0.91048644055540628 * y3 - 0.21734434037991818 * y4 - 0.95845633709532163 * y5 + 0.036957915211993722 * y6 - 0.18098895018708289 * y7 + 0.25397919096615768 * y8 + 0.036957915211993722 * y9 + 0.9140530080473801 * y10 - 0.3140633400110493 * y11 + 0.9104864405554064 * y12 - 0.18098895018708291 * y13 - 0.3140633400110493 * y14 - 0.19905190261846958 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[14 * plane + pos]; const double v = 0.88233925348154263 * y0 - 0.2583977928272006 * y1 + 0.18238500035961799 * y2 - 0.34848778181091489 * y3 - 0.25839779282720055 * y4 + 0.14799850362078396 * y5 + 0.91029267983232454 * y6 - 0.28756609784835058 * y7 + 0.18238500035961797 * y8 + 0.91029267983232431 * y9 - 0.19597303618044096 * y10 - 0.31574913741407007 * y11 - 0.34848778181091478 * y12 - 0.28756609784835058 * y13 - 0.31574913741407012 * y14 - 0.83436472092188485 * y15; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
    { double& dst = dW[15 * plane + pos]; const double v = 0.0014718045619751847 * y1 - 0.084463956393186629 * y2 - 0.99642544822066126 * y3 - 0.0014718045619751877 * y4 + 0.99642544822065993 * y6 - 0.084463956393185796 * y7 + 0.08446395639318667 * y8 - 0.99642544822065993 * y9 - 0.0014718045619738713 * y11 + 0.99642544822066104 * y12 + 0.084463956393185796 * y13 + 0.0014718045619738619 * y14; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }
  }
}

inline void wb_spinor_fwd_cl31_neon(const float* X, const float* W, float* Y, const WbGemmParams& p) {
  std::vector<float> Wp(16 * size_t(p.K) * p.N);
  wb_pack_cl31_f32(W, Wp.data(), p.K, p.N);
  WbGemmParams gp{p.M, p.N * 4U, p.K * 4U, p.alpha * 2.0f, p.beta};
  detail::real_gemm_neon(X, Wp.data(), Y, gp.M, gp.N, gp.K, false, false, gp.alpha, gp.beta);
}

inline void wb_spinor_bwd_dX_cl31_neon(const float* dY, const float* W, float* dX, const WbGemmParams& p) {
  std::vector<float> Wp(16 * size_t(p.N) * p.K);
  wb_pack_cl31_f32(W, Wp.data(), p.N, p.K);
  WbGemmParams gp{p.M, p.N * 4U, p.K * 4U, p.alpha * 2.0f, p.beta};
  detail::real_gemm_neon(dY, Wp.data(), dX, gp.M, gp.N, gp.K, false, true, gp.alpha, gp.beta);
}

inline void wb_spinor_bwd_dW_cl31_neon(const float* X, const float* dY, float* dW, const WbGemmParams& p) {
  std::vector<float> Gp(16 * size_t(p.M) * p.N, 0.0f);
  WbGemmParams gp{p.M * 4U, p.N * 4U, p.K, 1.0f, 0.0f};
  detail::real_gemm_neon(X, dY, Gp.data(), gp.M, gp.N, gp.K, true, false, 1.0f, 0.0f);
  wb_unpack_cl31_f32(Gp.data(), dW, p.M, p.N, p.alpha, p.beta);
}

inline void wb_spinor_polar_ns5_cl31_f32(const float* W_in, float* U_out, size_t Ks, size_t Ns, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const size_t plane = Ks * Ns, total = size_t(16) * plane;
  double sum_sq = 0.0;
  for (size_t i = 0; i < total; ++i) sum_sq += double(W_in[i]) * double(W_in[i]);
  const double fnorm = std::sqrt(4.0000000000000124 * sum_sq);
  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }
  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));
  std::vector<float> Xp(total, 0.0f);
  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {
    const size_t pos = r * Ns + c;
    const float x0 = inv_f * W_in[0 * plane + pos];
    const float x1 = inv_f * W_in[1 * plane + pos];
    const float x2 = inv_f * W_in[2 * plane + pos];
    const float x3 = inv_f * W_in[3 * plane + pos];
    const float x4 = inv_f * W_in[4 * plane + pos];
    const float x5 = inv_f * W_in[5 * plane + pos];
    const float x6 = inv_f * W_in[6 * plane + pos];
    const float x7 = inv_f * W_in[7 * plane + pos];
    const float x8 = inv_f * W_in[8 * plane + pos];
    const float x9 = inv_f * W_in[9 * plane + pos];
    const float x10 = inv_f * W_in[10 * plane + pos];
    const float x11 = inv_f * W_in[11 * plane + pos];
    const float x12 = inv_f * W_in[12 * plane + pos];
    const float x13 = inv_f * W_in[13 * plane + pos];
    const float x14 = inv_f * W_in[14 * plane + pos];
    const float x15 = inv_f * W_in[15 * plane + pos];
    Xp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 0)] = x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14;
    Xp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 1)] = 0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15;
    Xp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 2)] = 0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15;
    Xp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 3)] = 0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15;
    Xp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 0)] = 0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15;
    Xp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 1)] = x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14;
    Xp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 2)] = -0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15;
    Xp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 3)] = -0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15;
    Xp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 0)] = 0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15;
    Xp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 1)] = -0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15;
    Xp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 2)] = x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14;
    Xp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 3)] = 0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15;
    Xp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 0)] = 0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15;
    Xp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 1)] = -0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15;
    Xp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 2)] = 0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15;
    Xp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 3)] = x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14;
  }
  const size_t bK = Ks * 4, bN = Ns * 4, br = std::min(bK, bN);
  const size_t brr = size_t(1) * br * br;
  std::vector<float> Xn(total), A(brr), A2(brr), M(brr);
  for (int it = 0; it < 5; ++it) {
    if (bK <= bN) {
      detail::real_gemm_neon(Xp.data(), Xp.data(), A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);
      detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);
      for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
      Xn = Xp;
      detail::real_gemm_neon(M.data(), Xp.data(), Xn.data(), bK, bN, bK, false, false, 1.0f, kA);
    } else {
      detail::real_gemm_neon(Xp.data(), Xp.data(), A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);
      detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);
      for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];
      Xn = Xp;
      detail::real_gemm_neon(Xp.data(), M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);
    }
    Xp.swap(Xn);
  }
  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {
    const size_t pos = r * Ns + c;
    const float y0 = Xp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 0)];
    const float y1 = Xp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 1)];
    const float y2 = Xp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 2)];
    const float y3 = Xp[0 * plane + (r * 4 + 0) * (Ns * 4) + (c * 4 + 3)];
    const float y4 = Xp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 0)];
    const float y5 = Xp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 1)];
    const float y6 = Xp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 2)];
    const float y7 = Xp[0 * plane + (r * 4 + 1) * (Ns * 4) + (c * 4 + 3)];
    const float y8 = Xp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 0)];
    const float y9 = Xp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 1)];
    const float y10 = Xp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 2)];
    const float y11 = Xp[0 * plane + (r * 4 + 2) * (Ns * 4) + (c * 4 + 3)];
    const float y12 = Xp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 0)];
    const float y13 = Xp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 1)];
    const float y14 = Xp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 2)];
    const float y15 = Xp[0 * plane + (r * 4 + 3) * (Ns * 4) + (c * 4 + 3)];
    U_out[0 * plane + pos] = 0.25f * y0 + 0.25f * y5 + 0.25f * y10 + 0.25f * y15;
    U_out[1 * plane + pos] = 0.0828642061f * y0 + 0.0524672704f * y1 + 0.0831282267f * y2 + 0.214407105f * y3 + 0.0524672704f * y4 + 0.232927018f * y5 - 0.0422178835f * y6 - 0.0609084561f * y7 + 0.0831282267f * y8 - 0.0422178835f * y9 - 0.222792278f * y10 + 0.0645828857f * y11 + 0.214407105f * y12 - 0.0609084561f * y13 + 0.0645828857f * y14 - 0.0929989464f * y15;
    U_out[2 * plane + pos] = 0.232250959f * y0 - 0.0439524309f * y1 - 0.0589476414f * y2 - 0.0561502583f * y3 - 0.0439524309f * y4 - 0.0131081846f * y5 - 0.234234726f * y6 + 0.0743670128f * y7 - 0.0589476414f * y8 - 0.234234726f * y9 + 0.00372787002f * y10 - 0.0643845621f * y11 - 0.0561502583f * y12 + 0.0743670128f * y13 - 0.0643845621f * y14 - 0.222870644f * y15;
    U_out[3 * plane + pos] = -0.0314261415f * y1 - 0.12267569f * y2 - 0.215552946f * y3 + 0.0314261415f * y4 - 0.215552946f * y6 + 0.12267569f * y7 + 0.12267569f * y8 + 0.215552946f * y9 - 0.0314261415f * y11 + 0.215552946f * y12 - 0.12267569f * y13 + 0.0314261415f * y14;
    U_out[4 * plane + pos] = -0.0411462692f * y0 - 0.142426899f * y1 - 0.16531977f * y2 + 0.114851804f * y3 - 0.142426899f * y4 + 0.0898508747f * y5 + 0.0752724303f * y6 + 0.168746734f * y7 - 0.16531977f * y8 + 0.0752724303f * y9 - 0.113356534f * y10 - 0.129049336f * y11 + 0.114851804f * y12 + 0.168746734f * y13 - 0.129049336f * y14 + 0.0646519289f * y15;
    U_out[5 * plane + pos] = 0.141399602f * y1 - 0.187367899f * y2 + 0.086019898f * y3 - 0.141399602f * y4 + 0.086019898f * y6 + 0.187367899f * y7 + 0.187367899f * y8 - 0.086019898f * y9 + 0.141399602f * y11 - 0.086019898f * y12 - 0.187367899f * y13 - 0.141399602f * y14;
    U_out[6 * plane + pos] = -0.203761012f * y1 - 0.111103309f * y2 + 0.0929381757f * y3 + 0.203761012f * y4 + 0.0929381757f * y6 + 0.111103309f * y7 + 0.111103309f * y8 - 0.0929381757f * y9 - 0.203761012f * y11 - 0.0929381757f * y12 - 0.111103309f * y13 + 0.203761012f * y14;
    U_out[7 * plane + pos] = -0.193726477f * y1 + 0.157430135f * y2 - 0.0136310243f * y3 + 0.193726477f * y4 + 0.0136310243f * y6 + 0.157430135f * y7 - 0.157430135f * y8 - 0.0136310243f * y9 + 0.193726477f * y11 + 0.0136310243f * y12 - 0.157430135f * y13 - 0.193726477f * y14;
    U_out[8 * plane + pos] = 0.158018723f * y1 + 0.193054054f * y2 - 0.0161311983f * y3 - 0.158018723f * y4 + 0.0161311983f * y6 + 0.193054054f * y7 - 0.193054054f * y8 - 0.0161311983f * y9 - 0.158018723f * y11 + 0.0161311983f * y12 - 0.193054054f * y13 + 0.158018723f * y14;
    U_out[9 * plane + pos] = -0.0835216347f * y0 - 0.118556091f * y1 + 0.202895871f * y2 - 0.0173739836f * y3 - 0.118556091f * y4 + 0.0829218419f * y5 + 0.0170469389f * y6 + 0.203169445f * y7 + 0.202895871f * y8 + 0.0170469389f * y9 + 0.102290085f * y10 + 0.102856239f * y11 - 0.0173739836f * y12 + 0.203169445f * y13 + 0.102856239f * y14 - 0.101690292f * y15;
    U_out[10 * plane + pos] = 0.0696784687f * y0 + 0.193963724f * y1 + 0.141020767f * y2 - 0.0116674009f * y3 + 0.193963724f * y4 - 0.0700946939f * y5 + 0.0122189388f * y6 + 0.140767558f * y7 + 0.141020767f * y8 + 0.0122189388f * y9 - 0.101330137f * y10 - 0.179432562f * y11 - 0.0116674009f * y12 + 0.140767558f * y13 - 0.179432562f * y14 + 0.101746362f * y15;
    U_out[11 * plane + pos] = 0.100687323f * y0 + 0.174369104f * y1 - 0.13827337f * y2 + 0.0532724475f * y3 + 0.174369104f * y4 - 0.0609599729f * y5 + 0.101808f * y6 + 0.13421784f * y7 - 0.13827337f * y8 + 0.101808f * y9 + 0.0887769915f * y10 + 0.158537857f * y11 + 0.0532724475f * y12 + 0.13421784f * y13 + 0.158537857f * y14 - 0.128504341f * y15;
    U_out[12 * plane + pos] = 0.225097862f * y0 - 0.104030725f * y1 + 0.031631059f * y2 - 0.00283493089f * y3 - 0.104030725f * y4 - 0.225190368f * y5 + 0.00247382161f * y6 + 0.0309965554f * y7 + 0.031631059f * y8 + 0.00247382161f * y9 - 0.204374514f * y10 + 0.140443634f * y11 - 0.00283493089f * y12 + 0.0309965554f * y13 + 0.140443634f * y14 + 0.20446702f * y15;
    U_out[13 * plane + pos] = 0.0608638079f * y0 - 0.0543360851f * y1 + 0.0634947977f * y2 + 0.22762161f * y3 - 0.0543360851f * y4 - 0.239614084f * y5 + 0.0092394788f * y6 - 0.0452472375f * y7 + 0.0634947977f * y8 + 0.0092394788f * y9 + 0.228513252f * y10 - 0.078515835f * y11 + 0.22762161f * y12 - 0.0452472375f * y13 - 0.078515835f * y14 - 0.0497629757f * y15;
    U_out[14 * plane + pos] = 0.220584813f * y0 - 0.0645994482f * y1 + 0.0455962501f * y2 - 0.0871219455f * y3 - 0.0645994482f * y4 + 0.0369996259f * y5 + 0.22757317f * y6 - 0.0718915245f * y7 + 0.0455962501f * y8 + 0.22757317f * y9 - 0.048993259f * y10 - 0.0789372844f * y11 - 0.0871219455f * y12 - 0.0718915245f * y13 - 0.0789372844f * y14 - 0.20859118f * y15;
    U_out[15 * plane + pos] = 0.00036795114f * y1 - 0.0211159891f * y2 - 0.249106362f * y3 - 0.00036795114f * y4 + 0.249106362f * y6 - 0.0211159891f * y7 + 0.0211159891f * y8 - 0.249106362f * y9 - 0.00036795114f * y11 + 0.249106362f * y12 + 0.0211159891f * y13 + 0.00036795114f * y14;
  }
}

inline WbQuantAlgW8 wb_quantize_w8_cl31(const float* W_soa, size_t Ka, size_t Na) {
  std::vector<float> Wp(16 * Ka * Na);
  wb_pack_cl31_f32(W_soa, Wp.data(), Ka, Na);
  WbQuantAlgW8 q; q.Ka = Ka; q.Na = Na;
  const size_t pl = Ka * Na;
  q.planes.push_back(detail::quantize_matrix_w8(Wp.data() + 0 * pl, Ka * 4, Na * 4));
  return q;
}

inline void wb_gemv_w8_cl31_neon(const float* x_soa, const WbQuantAlgW8& Wq, float* y_soa, float alpha = 1.0f, float beta = 0.0f) {
  const size_t Ka = Wq.Ka, Na = Wq.Na;
  std::vector<float> xp(16 * Ka), yp(16 * Na, 0.0f);
  wb_pack_cl31_f32(x_soa, xp.data(), 1, Ka);
  {
    const size_t bK = Ka * 4, bN = Na * 4;
    const float* bx = xp.data() + 0 * Ka;
    float* by = yp.data() + 0 * Na;
    std::vector<int8_t> xq[4]; float sx[4];
    const int8_t* xqs[4]; float* outs[4]; float cs[4];
    for (int r = 0; r < 4; ++r) {
      sx[r] = detail::quantize_vec_i8(bx + size_t(r) * bK, bK, xq[r]);
      xqs[r] = xq[r].data(); outs[r] = by + size_t(r) * bN; cs[r] = 1.0f;
    }
    detail::real_gemv_w8_multi_neon<4>(xqs, sx, Wq.planes[0], outs, cs, true);
  }
  wb_unpack_cl31_f32(yp.data(), y_soa, 1, Na, alpha, beta);
}

}  // namespace wb_cpu

// ============================================================================
// Phase 8 (v0.8): Exact FP64 Reference — Polar Express + AOL_QuatH / AOL_C
// Matches CirnoMars Exp 046 PolarIterQuatHFP64 bit-for-bit (< 1e-14).
// ============================================================================
namespace wb_cpu {

inline void wb_polar_iter_div_fp64(int d, const double* M, double* U, uint32_t Ka, uint32_t Na,
                                   int polar_mode, int iters, bool aol_precond,
                                   double safety_init = 1.01,
                                   double* out_post_aol_spec = nullptr,
                                   double* out_lemma1_tr = nullptr) {
  const size_t pl = size_t(Ka) * size_t(Na);
  double sum_sq = 0.0;
  for (size_t i = 0; i < size_t(d) * pl; ++i) sum_sq += M[i] * M[i];
  const double fn = std::sqrt(double(d) * sum_sq);
  if (fn < 1e-12) {
    std::fill(U, U + size_t(d) * pl, 0.0);
    if (out_post_aol_spec) *out_post_aol_spec = 0.0;
    if (out_lemma1_tr) *out_lemma1_tr = 0.0;
    return;
  }
  const double inv_f = 1.0 / (fn * (aol_precond ? 1.0 : safety_init) + 1e-12);
  std::vector<double> X(size_t(d) * pl, 0.0);
  for (size_t i = 0; i < size_t(d) * pl; ++i) X[i] = M[i] * inv_f;

  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const size_t plA = size_t(G) * size_t(G);
  std::vector<double> A(size_t(d) * plA, 0.0), A2(size_t(d) * plA, 0.0),
                      B(size_t(d) * plA, 0.0), Xn(size_t(d) * pl, 0.0);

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

  auto compute_gram = [&]() {
    std::fill(A.begin(), A.end(), 0.0);
    if (wide) {
      for (uint32_t i = 0; i < G; ++i) {
        for (uint32_t j = i; j < G; ++j) {
          double acc[4] = {0, 0, 0, 0};
          for (uint32_t k = 0; k < Na; ++k) {
            double xa[4], xb[4], pr[4];
            size_t pi = size_t(i) * Na + k, pj = size_t(j) * Na + k;
            for (int p = 0; p < d; ++p) {
              xa[p] = X[size_t(p) * pl + pi];
              xb[p] = (p == 0) ? X[pj] : -X[size_t(p) * pl + pj];
            }
            mul_elem(xa, xb, pr);
            for (int p = 0; p < d; ++p) acc[p] += pr[p];
          }
          size_t pu = size_t(i) * G + j, pl_idx = size_t(j) * G + i;
          if (i == j) {
            A[pu] = acc[0];
            for (int p = 1; p < d; ++p) A[size_t(p) * plA + pu] = 0.0;
          } else {
            for (int p = 0; p < d; ++p) {
              A[size_t(p) * plA + pu] = acc[p];
              A[size_t(p) * plA + pl_idx] = (p == 0) ? acc[p] : -acc[p];
            }
          }
        }
      }
    } else {
      for (uint32_t i = 0; i < G; ++i) {
        for (uint32_t j = i; j < G; ++j) {
          double acc[4] = {0, 0, 0, 0};
          for (uint32_t k = 0; k < Ka; ++k) {
            double xa[4], xb[4], pr[4];
            size_t pi = size_t(k) * Na + i, pj = size_t(k) * Na + j;
            for (int p = 0; p < d; ++p) {
              xa[p] = (p == 0) ? X[pi] : -X[size_t(p) * pl + pi];
              xb[p] = X[size_t(p) * pl + pj];
            }
            mul_elem(xa, xb, pr);
            for (int p = 0; p < d; ++p) acc[p] += pr[p];
          }
          size_t pu = size_t(i) * G + j, pl_idx = size_t(j) * G + i;
          if (i == j) {
            A[pu] = acc[0];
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
  };

  auto alg_matmul = [&](const std::vector<double>& P, const std::vector<double>& Q,
                        std::vector<double>& R, uint32_t m, uint32_t n, uint32_t k) {
    const size_t plP = size_t(m) * k, plQ = size_t(k) * n, plR = size_t(m) * n;
    std::fill(R.begin(), R.end(), 0.0);
    for (uint32_t i = 0; i < m; ++i) {
      for (uint32_t l = 0; l < k; ++l) {
        double a[4];
        size_t pp = size_t(i) * k + l;
        for (int p = 0; p < d; ++p) a[p] = P[size_t(p) * plP + pp];
        for (uint32_t j = 0; j < n; ++j) {
          double b[4], pr[4];
          size_t pq = size_t(l) * n + j, p_out = size_t(i) * n + j;
          for (int p = 0; p < d; ++p) b[p] = Q[size_t(p) * plQ + pq];
          mul_elem(a, b, pr);
          for (int p = 0; p < d; ++p) R[size_t(p) * plR + p_out] += pr[p];
        }
      }
    }
  };

  bool have_A = false;
  if (aol_precond) {
    compute_gram();
    std::vector<double> s_aol(G, 0.0);
    for (uint32_t i = 0; i < G; ++i) {
      double rs = 0.0;
      for (uint32_t j = 0; j < G; ++j) {
        double n2 = 0.0;
        size_t pa = size_t(i) * G + j;
        for (int p = 0; p < d; ++p) { double v = A[size_t(p) * plA + pa]; n2 += v * v; }
        rs += std::sqrt(n2);
      }
      s_aol[i] = (rs > 1e-12) ? (1.0 / (std::sqrt(rs) * safety_init)) : 0.0;
    }
    for (int p = 0; p < d; ++p) {
      for (uint32_t i = 0; i < G; ++i)
        for (uint32_t j = 0; j < G; ++j)
          A[size_t(p) * plA + size_t(i) * G + j] *= s_aol[i] * s_aol[j];
      for (uint32_t r = 0; r < Ka; ++r)
        for (uint32_t c = 0; c < Na; ++c)
          X[size_t(p) * pl + size_t(r) * Na + c] *= s_aol[wide ? r : c];
    }
    if (out_post_aol_spec) {
      std::vector<double> v(size_t(d) * G, 0.0), w(size_t(d) * G, 0.0);
      for (uint32_t i = 0; i < G; ++i) {
        v[i] = 1.0;
        if (d >= 2) v[G + i] = 0.1 * double((i % 5) - 2);
        if (d == 4) { v[2*G + i] = -0.2 * double((i % 3) - 1); v[3*G + i] = 0.15; }
      }
      auto nrm = [&](const std::vector<double>& z) {
        double s = 0.0; for (double x : z) s += x * x; return std::sqrt(s);
      };
      double n0 = std::max(1e-30, nrm(v));
      for (double& x : v) x /= n0;
      double lam = 0.0;
      for (int it = 0; it < 60; ++it) {
        std::fill(w.begin(), w.end(), 0.0);
        for (uint32_t i = 0; i < G; ++i) {
          for (uint32_t j = 0; j < G; ++j) {
            double a[4], vj[4], pr[4];
            size_t pa = size_t(i) * G + j;
            for (int p = 0; p < d; ++p) { a[p] = A[size_t(p) * plA + pa]; vj[p] = v[size_t(p) * G + j]; }
            mul_elem(a, vj, pr);
            for (int p = 0; p < d; ++p) w[size_t(p) * G + i] += pr[p];
          }
        }
        lam = nrm(w);
        if (lam < 1e-30) break;
        for (size_t i = 0; i < v.size(); ++i) v[i] = w[i] / lam;
      }
      *out_post_aol_spec = std::sqrt(std::max(0.0, lam));
    }
    have_A = true;
  }

  for (int it = 0; it < iters; ++it) {
    const WbPolarTriple c = wb_get_polar_triple(polar_mode, it, iters, true);
    if (!have_A) compute_gram();
    have_A = false;
    alg_matmul(A, A, A2, G, G, G);
    for (size_t i = 0; i < A.size(); ++i) B[i] = c.b * A[i] + c.c * A2[i];
    if (wide) alg_matmul(B, X, Xn, Ka, Na, Ka);
    else      alg_matmul(X, B, Xn, Ka, Na, Na);
    for (size_t i = 0; i < X.size(); ++i) X[i] = c.a * X[i] + Xn[i];
  }

  std::copy(X.begin(), X.end(), U);
  if (out_lemma1_tr) {
    double tr = 0.0;
    for (size_t i = 0; i < size_t(d) * pl; ++i) tr += U[i] * M[i];
    *out_lemma1_tr = tr;
  }
}

inline void wb_polar_express_h_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                    int polar_mode, int iters, bool aol_precond,
                                    double safety_init = 1.01,
                                    double* out_post_aol_spec = nullptr,
                                    double* out_lemma1_tr = nullptr) {
  wb_polar_iter_div_fp64(4, M, U, Ka, Na, polar_mode, iters, aol_precond, safety_init,
                         out_post_aol_spec, out_lemma1_tr);
}

inline void wb_polar_express_r_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                    int polar_mode, int iters, bool aol_precond,
                                    double safety_init = 1.0,
                                    double* out_post_aol_spec = nullptr,
                                    double* out_lemma1_tr = nullptr) {
  wb_polar_iter_div_fp64(1, M, U, Ka, Na, polar_mode, iters, aol_precond, safety_init,
                         out_post_aol_spec, out_lemma1_tr);
}

inline void wb_polar_express_c_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                    int polar_mode, int iters, bool aol_precond,
                                    double safety_init = 1.01,
                                    double* out_post_aol_spec = nullptr,
                                    double* out_lemma1_tr = nullptr) {
  wb_polar_iter_div_fp64(2, M, U, Ka, Na, polar_mode, iters, aol_precond, safety_init,
                         out_post_aol_spec, out_lemma1_tr);
}

}  // namespace wb_cpu

// ============================================================================
// Phase 12 (v0.12): Exact FP64 Gram Newton-Schulz (d in {1, 2, 4}) with
// Midpoint Restart + AOL R_0 Reuse + Nakatsukasa-Higham (2012) Stability Audit
// ============================================================================
namespace wb_cpu {

struct WbNH12PolarMetrics {
  double orth_err;     // ||U^* U - I_G||_F / sqrt(d * G) (or U U^* for wide)
  double bwd_res;      // ||A - U H||_F / ||A||_F  (Nakatsukasa & Higham 2012 Eq. 2.1a)
  double herm_asym;    // ||H - H^*||_max
  double min_h_diag;   // min real diagonal entry of H (quick PSD sanity check)
};

// Exact FP64 Gram Newton-Schulz over division algebra D (d=1: R, d=2: C, d=4: H).
// Reuses R_0 directly when aol_precond == true. Never folds +a_t I into Z_t.
inline void wb_polar_gram_div_fp64(int d, const double* M, double* U, uint32_t Ka, uint32_t Na,
                                   int polar_mode, int iters, bool aol_precond,
                                   uint32_t reset_mask = (1U << 2),
                                   double safety_init = 1.0,
                                   double ns_eps = 1e-7,
                                   bool skip_norm = false) {
  const size_t pl = size_t(Ka) * size_t(Na);
  std::vector<double> X(size_t(d) * pl, 0.0);
  if (skip_norm) {
    std::copy(M, M + size_t(d) * pl, X.begin());
  } else {
    double sum_sq = 0.0;
    for (size_t i = 0; i < size_t(d) * pl; ++i) sum_sq += M[i] * M[i];
    const double fn = std::sqrt(double(d) * sum_sq);
    if (fn < 1e-30) {
      std::fill(U, U + size_t(d) * pl, 0.0);
      return;
    }
    const double inv_f = 1.0 / (fn * (aol_precond ? 1.0 : safety_init) + ns_eps);
    for (size_t i = 0; i < size_t(d) * pl; ++i) X[i] = M[i] * inv_f;
  }

  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const size_t plG = size_t(G) * size_t(G);
  std::vector<double> R(size_t(d) * plG, 0.0), R2(size_t(d) * plG, 0.0),
                      Z(size_t(d) * plG, 0.0), Q(size_t(d) * plG, 0.0),
                      Qn(size_t(d) * plG, 0.0), RZ(size_t(d) * plG, 0.0),
                      Rn(size_t(d) * plG, 0.0), Xn(size_t(d) * pl, 0.0);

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

  auto compute_gram = [&]() {
    std::fill(R.begin(), R.end(), 0.0);
    for (uint32_t i = 0; i < G; ++i) {
      for (uint32_t j = i; j < G; ++j) {
        double acc[4] = {0, 0, 0, 0};
        const uint32_t Klen = wide ? Na : Ka;
        for (uint32_t k = 0; k < Klen; ++k) {
          double xa[4], xb[4], pr[4];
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
        const size_t pu = size_t(i) * G + j, pl_i = size_t(j) * G + i;
        if (i == j) {
          R[pu] = acc[0];
          for (int p = 1; p < d; ++p) R[size_t(p) * plG + pu] = 0.0;
        } else {
          for (int p = 0; p < d; ++p) {
            R[size_t(p) * plG + pu] = acc[p];
            R[size_t(p) * plG + pl_i] = (p == 0) ? acc[p] : -acc[p];
          }
        }
      }
    }
  };

  auto alg_matmul = [&](const std::vector<double>& P, const std::vector<double>& B,
                        std::vector<double>& Out, uint32_t m, uint32_t n, uint32_t k) {
    const size_t plP = size_t(m) * k, plB = size_t(k) * n, plO = size_t(m) * n;
    std::fill(Out.begin(), Out.end(), 0.0);
    for (uint32_t i = 0; i < m; ++i) {
      for (uint32_t l = 0; l < k; ++l) {
        double a[4];
        const size_t pp = size_t(i) * k + l;
        for (int p = 0; p < d; ++p) a[p] = P[size_t(p) * plP + pp];
        for (uint32_t j = 0; j < n; ++j) {
          double b[4], pr[4];
          const size_t pb = size_t(l) * n + j, po = size_t(i) * n + j;
          for (int p = 0; p < d; ++p) b[p] = B[size_t(p) * plB + pb];
          mul_elem(a, b, pr);
          for (int p = 0; p < d; ++p) Out[size_t(p) * plO + po] += pr[p];
        }
      }
    }
  };

  compute_gram();
  if (aol_precond) {
    const double aol_safe = (safety_init > 0.0) ? safety_init : 1.01;
    std::vector<double> s_aol(G, 0.0);
    for (uint32_t i = 0; i < G; ++i) {
      double rs = 0.0;
      for (uint32_t j = 0; j < G; ++j) {
        double n2 = 0.0;
        const size_t pa = size_t(i) * G + j;
        for (int p = 0; p < d; ++p) { double v = R[size_t(p) * plG + pa]; n2 += v * v; }
        rs += std::sqrt(n2);
      }
      s_aol[i] = (rs > 1e-12) ? (1.0 / (std::sqrt(rs) * aol_safe)) : 0.0;
    }
    for (int p = 0; p < d; ++p) {
      for (uint32_t i = 0; i < G; ++i)
        for (uint32_t j = 0; j < G; ++j)
          R[size_t(p) * plG + size_t(i) * G + j] *= s_aol[i] * s_aol[j];
      for (uint32_t r = 0; r < Ka; ++r)
        for (uint32_t c = 0; c < Na; ++c)
          X[size_t(p) * pl + size_t(r) * Na + c] *= s_aol[wide ? r : c];
    }
  }

  bool q_is_eye = true;
  for (int it = 0; it < iters; ++it) {
    const bool do_reset = (it > 0) && (it < 31) && ((reset_mask & (1U << it)) != 0U);
    if (do_reset && !q_is_eye) {
      if (wide) alg_matmul(Q, X, Xn, Ka, Na, Ka);
      else      alg_matmul(X, Q, Xn, Ka, Na, Na);
      X.swap(Xn);
      compute_gram();
      q_is_eye = true;
    }

    const WbPolarTriple c = wb_get_polar_triple(polar_mode, it, iters, true);
    // Z = b_t * R + c_t * R^2  (never fold +a_t I into Z!)
    alg_matmul(R, R, R2, G, G, G);
    for (size_t i = 0; i < R.size(); ++i) Z[i] = c.b * R[i] + c.c * R2[i];

    // Q = Q * Z + a_t * Q (or Z + a_t * I when Q == I)
    if (q_is_eye) {
      Q = Z;
      for (uint32_t i = 0; i < G; ++i) Q[size_t(i) * G + i] += c.a;
      q_is_eye = false;
    } else {
      alg_matmul(Q, Z, Qn, G, G, G);
      for (size_t i = 0; i < Q.size(); ++i) Q[i] = c.a * Q[i] + Qn[i];
    }

    // Update R only if another step remains without an immediate reset
    const bool next_is_reset = (it + 1 < iters) && ((it + 1) < 31) && ((reset_mask & (1U << (it + 1))) != 0U);
    if (it < iters - 1 && !next_is_reset) {
      alg_matmul(R, Z, RZ, G, G, G);
      for (size_t i = 0; i < R.size(); ++i) RZ[i] = c.a * R[i] + RZ[i];
      alg_matmul(Z, RZ, Rn, G, G, G);
      for (size_t i = 0; i < R.size(); ++i) R[i] = c.a * RZ[i] + Rn[i];
    }
  }

  if (!q_is_eye) {
    if (wide) alg_matmul(Q, X, Xn, Ka, Na, Ka);
    else      alg_matmul(X, Q, Xn, Ka, Na, Na);
    std::copy(Xn.begin(), Xn.end(), U);
  } else {
    std::copy(X.begin(), X.end(), U);
  }
}

inline void wb_polar_gram_r_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                 int polar_mode, int iters, bool aol_precond,
                                 uint32_t reset_mask = (1U << 2), double safety_init = 1.0,
                                 double ns_eps = 1e-7, bool skip_norm = false) {
  wb_polar_gram_div_fp64(1, M, U, Ka, Na, polar_mode, iters, aol_precond, reset_mask, safety_init, ns_eps, skip_norm);
}
inline void wb_polar_gram_c_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                 int polar_mode, int iters, bool aol_precond,
                                 uint32_t reset_mask = (1U << 2), double safety_init = 1.0,
                                 double ns_eps = 1e-7, bool skip_norm = false) {
  wb_polar_gram_div_fp64(2, M, U, Ka, Na, polar_mode, iters, aol_precond, reset_mask, safety_init, ns_eps, skip_norm);
}
inline void wb_polar_gram_h_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                 int polar_mode, int iters, bool aol_precond,
                                 uint32_t reset_mask = (1U << 2), double safety_init = 1.0,
                                 double ns_eps = 1e-7, bool skip_norm = false) {
  wb_polar_gram_div_fp64(4, M, U, Ka, Na, polar_mode, iters, aol_precond, reset_mask, safety_init, ns_eps, skip_norm);
}

// Compute Nakatsukasa & Higham (2012) orthogonality & polar backward stability metrics in FP64
inline WbNH12PolarMetrics wb_nh12_polar_metrics_fp64(int d, const double* A, const double* U,
                                                     uint32_t Ka, uint32_t Na) {
  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const uint32_t Klen = wide ? Na : Ka;
  const size_t pl = size_t(Ka) * size_t(Na), plG = size_t(G) * size_t(G);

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

  // 1. Orthogonality error: ||U U^* - I||_F / sqrt(G) (algebraic Frobenius = real-embedded / sqrt(d))
  double orth_sq = 0.0;
  std::vector<double> Hraw(size_t(d) * plG, 0.0);
  for (uint32_t i = 0; i < G; ++i) {
    for (uint32_t j = 0; j < G; ++j) {
      double acc_u[4] = {0, 0, 0, 0}, acc_h[4] = {0, 0, 0, 0};
      for (uint32_t k = 0; k < Klen; ++k) {
        double ua[4], ub[4], aa[4], pr[4];
        const size_t pi = wide ? (size_t(i) * Na + k) : (size_t(k) * Na + i);
        const size_t pj = wide ? (size_t(j) * Na + k) : (size_t(k) * Na + j);
        for (int p = 0; p < d; ++p) {
          if (wide) {
            ua[p] = U[size_t(p) * pl + pi];
            aa[p] = A[size_t(p) * pl + pi];
            ub[p] = (p == 0) ? U[pj] : -U[size_t(p) * pl + pj];
          } else {
            ua[p] = (p == 0) ? U[pi] : -U[size_t(p) * pl + pi];
            ub[p] = U[size_t(p) * pl + pj];
            aa[p] = A[size_t(p) * pl + pj];
          }
        }
        mul_elem(ua, ub, pr);
        for (int p = 0; p < d; ++p) acc_u[p] += pr[p];
        if (wide) mul_elem(aa, ub, pr);
        else      mul_elem(ua, aa, pr);
        for (int p = 0; p < d; ++p) acc_h[p] += pr[p];
      }
      if (i == j) acc_u[0] -= 1.0;
      for (int p = 0; p < d; ++p) orth_sq += acc_u[p] * acc_u[p];
      for (int p = 0; p < d; ++p) Hraw[size_t(p) * plG + size_t(i) * G + j] = acc_h[p];
    }
  }

  // Symmetrize H = 0.5 * (Hraw + Hraw^*) per Nakatsukasa & Higham (2012) Sec. 2
  std::vector<double> H(size_t(d) * plG, 0.0);
  double herm_asym = 0.0, min_h_diag = 1e300;
  for (uint32_t i = 0; i < G; ++i) {
    for (uint32_t j = 0; j < G; ++j) {
      for (int p = 0; p < d; ++p) {
        const double hij = Hraw[size_t(p) * plG + size_t(i) * G + j];
        const double hji = Hraw[size_t(p) * plG + size_t(j) * G + i];
        const double conj_ji = (p == 0) ? hji : -hji;
        const double diff = std::abs(hij - conj_ji);
        if (diff > herm_asym) herm_asym = diff;
        H[size_t(p) * plG + size_t(i) * G + j] = 0.5 * (hij + conj_ji);
      }
      if (i == j) {
        const double hd = H[size_t(i) * G + i];
        if (hd < min_h_diag) min_h_diag = hd;
      }
    }
  }

  // Backward residual: ||A - H U||_F / ||A||_F (wide) or ||A - U H||_F / ||A||_F (tall)
  double res_sq = 0.0, a_sq = 0.0;
  for (uint32_t r = 0; r < Ka; ++r) {
    for (uint32_t c = 0; c < Na; ++c) {
      double acc[4] = {0, 0, 0, 0};
      for (uint32_t k = 0; k < G; ++k) {
        double lhs[4], rhs[4], pr[4];
        if (wide) {
          for (int p = 0; p < d; ++p) {
            lhs[p] = H[size_t(p) * plG + size_t(r) * G + k];
            rhs[p] = U[size_t(p) * pl + size_t(k) * Na + c];
          }
        } else {
          for (int p = 0; p < d; ++p) {
            lhs[p] = U[size_t(p) * pl + size_t(r) * Na + k];
            rhs[p] = H[size_t(p) * plG + size_t(k) * G + c];
          }
        }
        mul_elem(lhs, rhs, pr);
        for (int p = 0; p < d; ++p) acc[p] += pr[p];
      }
      for (int p = 0; p < d; ++p) {
        const double av = A[size_t(p) * pl + size_t(r) * Na + c];
        const double dv = av - acc[p];
        res_sq += dv * dv;
        a_sq += av * av;
      }
    }
  }

  WbNH12PolarMetrics m;
  m.orth_err = std::sqrt(orth_sq / double(G));
  m.bwd_res = (a_sq > 1e-30) ? std::sqrt(res_sq / a_sq) : 0.0;
  m.herm_asym = herm_asym;
  m.min_h_diag = (G > 0) ? min_h_diag : 0.0;
  return m;
}

}  // namespace wb_cpu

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
  const float phi_sc = WB_ALGEBRAS[2].spinor.phi_scale;
  for (float& v : wp) v *= phi_sc;
  WbQuantAlgNF4 q; q.Ka = Ks; q.Na = Ns; q.planes.resize(2);
  q.planes[0] = subbyte::quantize_matrix_nf4_g32(wp.data(), 2U * Ks, 2U * Ns);
  q.planes[1] = subbyte::quantize_matrix_nf4_g32(wp.data() + 4U * Ks * Ns, 2U * Ks, 2U * Ns);
  return q;
}
inline WbQuantAlgNF3 wb_spinor_quantize_nf3_cl30(const float* W_soa, size_t Ks, size_t Ns) {
  std::vector<float> wp(8U * Ks * Ns);
  wb_pack_cl30_f32(W_soa, wp.data(), Ks, Ns);
  const float phi_sc = WB_ALGEBRAS[2].spinor.phi_scale;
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

// R[D4] ~= R^4 (+) M_2(R) Wedderburn-packed sub-byte decode (5 real blocks: 4x(Ka,Na) + 1x(2Ka,2Na))
inline WbQuantAlgNF4 wb_quantize_nf4_d4(const float* W_soa, size_t Ka, size_t Na) {
  std::vector<float> wp(8U * Ka * Na);
  wb_pack_d4_f32(W_soa, wp.data(), Ka, Na);
  WbQuantAlgNF4 q; q.Ka = Ka; q.Na = Na; q.planes.resize(5);
  const auto& desc = WB_ALGEBRAS[3];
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
  const auto& desc = WB_ALGEBRAS[3];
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
  const auto& desc = WB_ALGEBRAS[3];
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

}  // namespace wb_cpu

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

namespace wb_cpu {

// Radical Algebra FP64 Oracle: Dual(eps^2=0) (R (+) eps*R)
inline void wb_rad_fwd_dual_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[3] = {0,0,1};
  static constexpr int nz_j[3] = {0,1,0};
  static constexpr int nz_k[3] = {0,1,1};
  static constexpr double nz_v[3] = {1.0,1.0,1.0};
  for (size_t e = 0; e < 3; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m) for (size_t k = 0; k < K; ++k) {
      const double av = sc * Ap[m * K + k]; const double* br = Bp + k * N; double* cr = Cp + m * N;
      for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
    }
  }
}

inline void wb_rad_bwd_dA_dual_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
  static constexpr int nz_i[3] = {0,0,1};
  static constexpr int nz_j[3] = {0,1,0};
  static constexpr int nz_k[3] = {0,1,1};
  static constexpr double nz_v[3] = {1.0,1.0,1.0};
  for (size_t e = 0; e < 3; ++e) {
    const double sc = alpha * nz_v[e];
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    const double* Bp  = B  + size_t(nz_j[e]) * sB;
    double* dAp       = dA + size_t(nz_i[e]) * sDA;
    for (size_t m = 0; m < M; ++m) {
      const double* dcr = dCp + m * N; double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N; double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_rad_bwd_dB_dual_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 2 * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
  static constexpr int nz_i[3] = {0,0,1};
  static constexpr int nz_j[3] = {0,1,0};
  static constexpr int nz_k[3] = {0,1,1};
  static constexpr double nz_v[3] = {1.0,1.0,1.0};
  for (size_t e = 0; e < 3; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap  = A  + size_t(nz_i[e]) * sA;
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    double* dBp       = dB + size_t(nz_j[e]) * sDB;
    for (size_t m = 0; m < M; ++m) {
      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k]; double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

// Radical Algebra FP64 Oracle: DH(SE3) (H (+) eps*H)
inline void wb_rad_fwd_dh_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[48] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7};
  static constexpr int nz_j[48] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  static constexpr int nz_k[48] = {0,1,2,3,4,5,6,7,1,0,3,2,5,4,7,6,2,3,0,1,6,7,4,5,3,2,1,0,7,6,5,4,4,5,6,7,5,4,7,6,6,7,4,5,7,6,5,4};
  static constexpr double nz_v[48] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 48; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m) for (size_t k = 0; k < K; ++k) {
      const double av = sc * Ap[m * K + k]; const double* br = Bp + k * N; double* cr = Cp + m * N;
      for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
    }
  }
}

inline void wb_rad_bwd_dA_dh_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
  static constexpr int nz_i[48] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7};
  static constexpr int nz_j[48] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  static constexpr int nz_k[48] = {0,1,2,3,4,5,6,7,1,0,3,2,5,4,7,6,2,3,0,1,6,7,4,5,3,2,1,0,7,6,5,4,4,5,6,7,5,4,7,6,6,7,4,5,7,6,5,4};
  static constexpr double nz_v[48] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 48; ++e) {
    const double sc = alpha * nz_v[e];
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    const double* Bp  = B  + size_t(nz_j[e]) * sB;
    double* dAp       = dA + size_t(nz_i[e]) * sDA;
    for (size_t m = 0; m < M; ++m) {
      const double* dcr = dCp + m * N; double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N; double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_rad_bwd_dB_dh_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 8 * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
  static constexpr int nz_i[48] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7};
  static constexpr int nz_j[48] = {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3};
  static constexpr int nz_k[48] = {0,1,2,3,4,5,6,7,1,0,3,2,5,4,7,6,2,3,0,1,6,7,4,5,3,2,1,0,7,6,5,4,4,5,6,7,5,4,7,6,6,7,4,5,7,6,5,4};
  static constexpr double nz_v[48] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0};
  for (size_t e = 0; e < 48; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap  = A  + size_t(nz_i[e]) * sA;
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    double* dBp       = dB + size_t(nz_j[e]) * sDB;
    for (size_t m = 0; m < M; ++m) {
      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k]; double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

// Radical Algebra FP64 Oracle: Cl(3,0,1) (M_2(C) (+) e0_skew*M_2(C))
inline void wb_rad_fwd_pga3d_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 16 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);
  static constexpr int nz_i[192] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9,10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15};
  static constexpr int nz_j[192] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[192] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,2,3,0,1,6,7,4,5,10,11,8,9,14,15,12,13,3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12,4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11,5,4,7,6,1,0,3,2,13,12,15,14,9,8,11,10,6,7,4,5,2,3,0,1,14,15,12,13,10,11,8,9,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8,8,9,10,11,12,13,14,15,9,8,11,10,13,12,15,14,10,11,8,9,14,15,12,13,11,10,9,8,15,14,13,12,12,13,14,15,8,9,10,11,13,12,15,14,9,8,11,10,14,15,12,13,10,11,8,9,15,14,13,12,11,10,9,8};
  static constexpr double nz_v[192] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0};
  for (size_t e = 0; e < 192; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap = A + size_t(nz_i[e]) * sA;
    const double* Bp = B + size_t(nz_j[e]) * sB;
    double* Cp = C + size_t(nz_k[e]) * sC;
    for (size_t m = 0; m < M; ++m) for (size_t k = 0; k < K; ++k) {
      const double av = sc * Ap[m * K + k]; const double* br = Bp + k * N; double* cr = Cp + m * N;
      for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];
    }
  }
}

inline void wb_rad_bwd_dA_pga3d_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 16 * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);
  static constexpr int nz_i[192] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9,10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15};
  static constexpr int nz_j[192] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[192] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,2,3,0,1,6,7,4,5,10,11,8,9,14,15,12,13,3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12,4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11,5,4,7,6,1,0,3,2,13,12,15,14,9,8,11,10,6,7,4,5,2,3,0,1,14,15,12,13,10,11,8,9,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8,8,9,10,11,12,13,14,15,9,8,11,10,13,12,15,14,10,11,8,9,14,15,12,13,11,10,9,8,15,14,13,12,12,13,14,15,8,9,10,11,13,12,15,14,9,8,11,10,14,15,12,13,10,11,8,9,15,14,13,12,11,10,9,8};
  static constexpr double nz_v[192] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0};
  for (size_t e = 0; e < 192; ++e) {
    const double sc = alpha * nz_v[e];
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    const double* Bp  = B  + size_t(nz_j[e]) * sB;
    double* dAp       = dA + size_t(nz_i[e]) * sDA;
    for (size_t m = 0; m < M; ++m) {
      const double* dcr = dCp + m * N; double* dar = dAp + m * K;
      for (size_t k = 0; k < K; ++k) {
        const double* br = Bp + k * N; double acc = 0.0;
        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];
        dar[k] += sc * acc;
      }
    }
  }
}

inline void wb_rad_bwd_dB_pga3d_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {
  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;
  const double alpha = double(p.alpha), beta = double(p.beta);
  for (size_t idx = 0; idx < 16 * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);
  static constexpr int nz_i[192] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9,10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15};
  static constexpr int nz_j[192] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7};
  static constexpr int nz_k[192] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14,2,3,0,1,6,7,4,5,10,11,8,9,14,15,12,13,3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12,4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11,5,4,7,6,1,0,3,2,13,12,15,14,9,8,11,10,6,7,4,5,2,3,0,1,14,15,12,13,10,11,8,9,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9,8,8,9,10,11,12,13,14,15,9,8,11,10,13,12,15,14,10,11,8,9,14,15,12,13,11,10,9,8,15,14,13,12,12,13,14,15,8,9,10,11,13,12,15,14,9,8,11,10,14,15,12,13,10,11,8,9,15,14,13,12,11,10,9,8};
  static constexpr double nz_v[192] = {1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,1.0,-1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,1.0,1.0,1.0,-1.0,-1.0,-1.0,-1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0,1.0,-1.0,1.0,-1.0,-1.0,1.0,-1.0,1.0};
  for (size_t e = 0; e < 192; ++e) {
    const double sc = alpha * nz_v[e];
    const double* Ap  = A  + size_t(nz_i[e]) * sA;
    const double* dCp = dC + size_t(nz_k[e]) * sDC;
    double* dBp       = dB + size_t(nz_j[e]) * sDB;
    for (size_t m = 0; m < M; ++m) {
      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;
      for (size_t k = 0; k < K; ++k) {
        const double av = sc * ar[k]; double* dbr = dBp + k * N;
        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];
      }
    }
  }
}

}  // namespace wb_cpu
