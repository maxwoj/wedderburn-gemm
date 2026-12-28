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
