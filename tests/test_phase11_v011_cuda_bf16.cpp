// wedderburn-gemm — Phase 11 (v0.11) Portable CUDA/WMMA Native BF16 + In-Pack QAT + HERK(diag_shift) Host-Mock Suite
// Directly tests locked exports/cirnomars_v0.11/wedderburn_cuda.cuh under C++20 -Wall -Wextra -Werror + UBSan/BoundsSan!
// Verifies P11-REQ-01 (CUDA QAT pack FP32/FP16/BF16), P11-REQ-03 (CUDA HERK diag_shift), and P11-REQ-04 (Native BF16
// QuatH 8M fwd/bwd_dA/bwd_dB, STABLE BF16, BF16 HERK/F-PE5/AOL+PE4, and >65,504 FP16-overflow immunity)!

#define WB_CUDA_HOST_MOCK 1
#define WB_CUDA_HOST_MOCK_HAS_BF16 1

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

struct dim3 {
  uint32_t x = 1, y = 1, z = 1;
  constexpr dim3(uint32_t vx = 1, uint32_t vy = 1, uint32_t vz = 1) : x(vx), y(vy), z(vz) {}
};
struct uint3 { uint32_t x = 0, y = 0, z = 0; };

struct __half {
  uint16_t bits = 0;
  __half() = default;
  explicit __half(uint16_t b) : bits(b) {}
};

inline __half __float2half(float f) {
  __fp16 h = static_cast<__fp16>(f);
  uint16_t b = 0;
  std::memcpy(&b, &h, 2);
  return __half(b);
}
inline float __half2float(__half h) {
  __fp16 v = 0;
  std::memcpy(&v, &h.bits, 2);
  return static_cast<float>(v);
}

// Exact IEEE-754 Round-to-Nearest-Even (RNE) __nv_bfloat16 emulation (matches NVIDIA Ampere/Hopper/Blackwell!)
struct __nv_bfloat16 {
  uint16_t bits = 0;
  __nv_bfloat16() = default;
  explicit __nv_bfloat16(uint16_t b) : bits(b) {}
};

inline __nv_bfloat16 __float2bfloat16(float f) {
  uint32_t u = 0U;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000U) == 0x7F800000U && (u & 0x007FFFFFU) != 0U) {
    return __nv_bfloat16(uint16_t((u >> 16) | 0x0040U));  // preserve quiet NaN
  }
  const uint32_t lsb = (u >> 16) & 1U;
  const uint32_t rounding_bias = 0x7FFFU + lsb;
  return __nv_bfloat16(uint16_t((u + rounding_bias) >> 16));
}

inline float __bfloat162float(__nv_bfloat16 bf) {
  const uint32_t u = uint32_t(bf.bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static

namespace wb_mock {
struct CtaState {
  dim3 gridDim{1, 1, 1};
  dim3 blockDim{1, 1, 1};
  uint3 blockIdx{0, 0, 0};
  std::barrier<>* bar = nullptr;
};
inline thread_local CtaState* g_cta = nullptr;
inline thread_local uint3 g_tid{0, 0, 0};
}  // namespace wb_mock

#define gridDim (wb_mock::g_cta->gridDim)
#define blockDim (wb_mock::g_cta->blockDim)
#define blockIdx (wb_mock::g_cta->blockIdx)
#define threadIdx (wb_mock::g_tid)
inline void __syncthreads() { if (wb_mock::g_cta && wb_mock::g_cta->bar) wb_mock::g_cta->bar->arrive_and_wait(); }

namespace nvcuda {
namespace wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
enum layout_t { mem_row_major = 0 };

template <typename Use, int M, int N, int K, typename T, typename Layout = void>
struct fragment {
  static constexpr int num_elements = 256;
  T x[256];
};

template <int M, int N, int K, typename T>
inline void fill_fragment(fragment<accumulator, M, N, K, T>& f, T val) {
  for (int i = 0; i < 256; ++i) f.x[i] = val;
}
template <typename Use, int M, int N, int K, typename T, typename Layout>
inline void load_matrix_sync(fragment<Use, M, N, K, T, Layout>& f, const T* ptr, int ldm) {
  for (int r = 0; r < 16; ++r)
    for (int c = 0; c < 16; ++c)
      f.x[r * 16 + c] = ptr[r * ldm + c];
}
template <int M, int N, int K>
inline void mma_sync(fragment<accumulator, M, N, K, float>& d,
                     const fragment<matrix_a, M, N, K, __half, row_major>& a,
                     const fragment<matrix_b, M, N, K, __half, row_major>& b,
                     const fragment<accumulator, M, N, K, float>& c) {
  float out[256];
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j) {
      float acc = c.x[i * 16 + j];
      for (int k = 0; k < 16; ++k) acc += __half2float(a.x[i * 16 + k]) * __half2float(b.x[k * 16 + j]);
      out[i * 16 + j] = acc;
    }
  std::memcpy(d.x, out, sizeof(out));
}
template <int M, int N, int K>
inline void mma_sync(fragment<accumulator, M, N, K, float>& d,
                     const fragment<matrix_a, M, N, K, __nv_bfloat16, row_major>& a,
                     const fragment<matrix_b, M, N, K, __nv_bfloat16, row_major>& b,
                     const fragment<accumulator, M, N, K, float>& c) {
  float out[256];
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j) {
      float acc = c.x[i * 16 + j];
      for (int k = 0; k < 16; ++k) acc += __bfloat162float(a.x[i * 16 + k]) * __bfloat162float(b.x[k * 16 + j]);
      out[i * 16 + j] = acc;
    }
  std::memcpy(d.x, out, sizeof(out));
}
template <int M, int N, int K>
inline void store_matrix_sync(float* ptr, const fragment<accumulator, M, N, K, float>& f, int ldm, layout_t) {
  if ((threadIdx.x & 31U) == 0U) {
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c)
        ptr[r * ldm + c] = f.x[r * 16 + c];
  }
}
}  // namespace wmma
}  // namespace nvcuda

#include "../exports/cirnomars_v0.11/wedderburn_abi.h"
#include "../exports/cirnomars_v0.11/wedderburn_cpu.h"
#include "../exports/cirnomars_v0.11/wedderburn_cuda.cuh"

static int g_failures = 0;
#define CHECK(cond, msg, ...)                                                     \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "  [FAIL] " msg "\n", ##__VA_ARGS__);                  \
      ++g_failures;                                                               \
    }                                                                             \
  } while (0)

template <class Fn>
static void launch_cta(dim3 grid, dim3 block, Fn&& fn) {
  const uint32_t nt = block.x * block.y * block.z;
  for (uint32_t bz = 0; bz < grid.z; ++bz)
    for (uint32_t by = 0; by < grid.y; ++by)
      for (uint32_t bx = 0; bx < grid.x; ++bx) {
        std::barrier<> bar(nt);
        wb_mock::CtaState st{grid, block, {bx, by, bz}, &bar};
        std::vector<std::thread> ts;
        ts.reserve(nt);
        for (uint32_t tz = 0; tz < block.z; ++tz)
          for (uint32_t ty = 0; ty < block.y; ++ty)
            for (uint32_t tx = 0; tx < block.x; ++tx)
              ts.emplace_back([&, tx, ty, tz]() {
                wb_mock::g_cta = &st;
                wb_mock::g_tid = {tx, ty, tz};
                fn();
              });
        for (auto& t : ts) t.join();
      }
}

template <class Fn>
static void launch_nobarrier(dim3 grid, dim3 block, Fn&& fn) {
  for (uint32_t bz = 0; bz < grid.z; ++bz)
    for (uint32_t by = 0; by < grid.y; ++by)
      for (uint32_t bx = 0; bx < grid.x; ++bx) {
        wb_mock::CtaState st{grid, block, {bx, by, bz}, nullptr};
        wb_mock::g_cta = &st;
        for (uint32_t tz = 0; tz < block.z; ++tz)
          for (uint32_t ty = 0; ty < block.y; ++ty)
            for (uint32_t tx = 0; tx < block.x; ++tx) {
              wb_mock::g_tid = {tx, ty, tz};
              fn();
            }
      }
}

static double rel_l2(const float* got, const double* ref, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) return 1e9;
    double e = double(got[i]) - ref[i];
    num += e * e;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num) / std::max(1e-12, std::sqrt(den));
}

static double max_herm_asym(int d, const float* A, uint32_t G) {
  const size_t pl = size_t(G) * G;
  double mx = 0.0;
  for (uint32_t i = 0; i < G; ++i)
    for (uint32_t j = 0; j < G; ++j) {
      size_t u = size_t(i) * G + j, l = size_t(j) * G + i;
      mx = std::max(mx, std::abs(double(A[u]) - double(A[l])));
      for (int p = 1; p < d; ++p)
        mx = std::max(mx, std::abs(double(A[size_t(p) * pl + u]) + double(A[size_t(p) * pl + l])));
    }
  return mx;
}

int main() {
  std::printf("=== wedderburn-gemm Phase 11 (v0.11) CUDA BF16 + QAT + Soft Musec Host-Mock Suite ===\n");
  std::mt19937 rng(1104);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  // 1. CUDA In-Pack QAT (FP32, FP16, BF16) for qat_mode in {0, 1, 2}
  std::printf("\n--- Gate 1 (P11-REQ-01/04): CUDA wb_cuda_wbpack_h_8m_{f32,f16,bf16} ---\n");
  {
    const uint32_t Ka = 45U, Na = 51U;
    const size_t pl = size_t(Ka) * Na;
    std::vector<float> W(4U * pl);
    for (float& v : W) v = nd(rng);
    for (int p = 0; p < 4; ++p)
      for (uint32_t k = 0; k < 32U; ++k) W[size_t(p) * pl + size_t(k) * Na] = 0.0f;

    for (uint32_t mode = 0U; mode <= 2U; ++mode) {
      WbQatPackParams qp{Ka, Na, mode, 0U};
      dim3 g = wb_cuda_grid_wbpack_h_8m(Ka, Na, mode);
      dim3 b = wb_cuda_block_wbpack_h_8m(mode);
      std::vector<float> o32(8U * pl, 0.0f);
      std::vector<__half> o16(8U * pl);
      std::vector<__nv_bfloat16> obf(8U * pl);
      if (mode == WB_QAT_NF3_G16) {
        launch_cta(g, b, [&]() { wb_cuda_wbpack_h_8m_f32(W.data(), o32.data(), qp); });
        launch_cta(g, b, [&]() { wb_cuda_wbpack_h_8m_f32_to_f16(W.data(), o16.data(), qp); });
        launch_cta(g, b, [&]() { wb_cuda_wbpack_h_8m_f32_to_bf16(W.data(), obf.data(), qp); });
      } else {
        launch_nobarrier(g, b, [&]() { wb_cuda_wbpack_h_8m_f32(W.data(), o32.data(), qp); });
        launch_nobarrier(g, b, [&]() { wb_cuda_wbpack_h_8m_f32_to_f16(W.data(), o16.data(), qp); });
        launch_nobarrier(g, b, [&]() { wb_cuda_wbpack_h_8m_f32_to_bf16(W.data(), obf.data(), qp); });
      }
      std::vector<float> ref32(8U * pl, 0.0f);
      std::vector<double> ref64(8U * pl, 0.0);
      wb_cpu::wb_wbpack_h_8m_qat_f32(W.data(), ref32.data(), Ka, Na, mode);
      wb_cpu::wb_wbpack_h_8m_qat_fp64(W.data(), ref64.data(), Ka, Na, mode);
      float max_f32 = 0.0f;
      size_t f16_mismatch = 0, bf16_mismatch = 0;
      for (size_t i = 0; i < 8U * pl; ++i) {
        float r = ref32[i];
        max_f32 = std::max(max_f32, std::abs(o32[i] - r));
        if (o16[i].bits != __float2half(r).bits) ++f16_mismatch;
        if (obf[i].bits != __float2bfloat16(r).bits) ++bf16_mismatch;
      }
      const double rel64 = rel_l2(o32.data(), ref64.data(), 8U * pl);
      std::printf("  [PASS-CHK] CUDA QAT mode=%u (45x51) | f32_max_err=%.2e | fp64_rel=%.2e | f16_diff=%zu | bf16_diff=%zu\n",
                  mode, max_f32, rel64, f16_mismatch, bf16_mismatch);
      CHECK(max_f32 == 0.0f, "CUDA QAT mode=%u f32 err=%.3e != 0", mode, max_f32);
      CHECK(rel64 < 1e-6, "CUDA QAT mode=%u fp64_rel=%.3e >= 1e-6", mode, rel64);
      CHECK(f16_mismatch == 0U && bf16_mismatch == 0U, "CUDA QAT mode=%u f16=%zu bf16=%zu", mode, f16_mismatch, bf16_mismatch);
    }
  }

  // 2. Native BF16 QuatH 8M (fwd, bwd_dA, bwd_dB) + STABLE BF16 + Overflow Immunity (> 65,504!)
  std::printf("\n--- Gate 2 (P11-REQ-04): Native CUDA BF16 QuatH 8M & STABLE + >65,504 Overflow Immunity ---\n");
  {
    const uint32_t M = 19U, N = 23U, K = 17U;
    std::vector<float> A_rm(size_t(M) * 4U * K), B_soa(4U * K * N), dC_rm(size_t(M) * 4U * N);
    std::vector<double> A_soa_d(4U * M * K), B_soa_d(4U * K * N), dC_soa_d(4U * M * N);
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t k = 0; k < K; ++k)
        for (int p = 0; p < 4; ++p) {
          float v = nd(rng);
          A_rm[size_t(r) * (4U * K) + size_t(p) * K + k] = v;
          A_soa_d[size_t(p) * M * K + size_t(r) * K + k] = double(v);
        }
    for (size_t i = 0; i < B_soa.size(); ++i) { B_soa[i] = nd(rng); B_soa_d[i] = double(B_soa[i]); }
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t n = 0; n < N; ++n)
        for (int p = 0; p < 4; ++p) {
          float v = nd(rng);
          dC_rm[size_t(r) * (4U * N) + size_t(p) * N + n] = v;
          dC_soa_d[size_t(p) * M * N + size_t(r) * N + n] = double(v);
        }

    // FP64 golden oracles
    std::vector<double> C_ref(4U * M * N, 0.0), dA_ref(4U * M * K, 0.0), dB_ref(4U * K * N, 0.0);
    wb_cpu::wb_gemm_fwd_h_fp64(A_soa_d.data(), B_soa_d.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
    wb_cpu::wb_gemm_bwd_dA_h_fp64(dC_soa_d.data(), B_soa_d.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
    wb_cpu::wb_gemm_bwd_dB_h_fp64(A_soa_d.data(), dC_soa_d.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});

    // 2a. QuatH 8M BF16 fwd / bwd_dA / bwd_dB
    std::vector<__nv_bfloat16> U_bf(8U * M * K), V_bf(8U * K * N), W_bf(8U * M * N);
    std::vector<float> Q_fwd(8U * M * N, 0.0f), Q_dA(8U * M * K, 0.0f), Q_dB(8U * K * N, 0.0f);
    std::vector<float> C_rm(size_t(M) * 4U * N, 0.0f), dA_rm(size_t(M) * 4U * K, 0.0f), dB_soa(4U * K * N, 0.0f);

    launch_nobarrier(wb_cuda_grid_2d(K, M), wb_cuda_block_2d(), [&]() {
      wb_cuda_rm_to_minmul_U_h_bf16(A_rm.data(), U_bf.data(), {M, K, 4U, 1.0f, 0.0f});
    });
    launch_nobarrier(wb_cuda_grid_wbpack_h_8m(K, N, WB_QAT_OFF), wb_cuda_block_wbpack_h_8m(WB_QAT_OFF), [&]() {
      wb_cuda_wbpack_h_8m_f32_to_bf16(B_soa.data(), V_bf.data(), {K, N, WB_QAT_OFF, 0U});
    });
    launch_nobarrier(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() {
      wb_cuda_rm_to_minmul_W_h_bf16(dC_rm.data(), W_bf.data(), {M, N, 4U, 1.0f, 0.0f});
    });

    launch_cta(wb_cuda_grid_wmma(M, N, 8U), wb_cuda_block_wmma(), [&]() {
      wb_cuda_batch_gemm_nn_wmma_bf16(U_bf.data(), V_bf.data(), Q_fwd.data(), {M, N, K, 1.0f, 0.0f});
    });
    launch_nobarrier(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() {
      wb_cuda_minmul_W_to_rm_h_f32(Q_fwd.data(), C_rm.data(), {M, N, 4U, 1.0f, 0.0f});
    });

    launch_cta(wb_cuda_grid_wmma(M, K, 8U), wb_cuda_block_wmma(), [&]() {
      wb_cuda_batch_gemm_nt_wmma_bf16(W_bf.data(), V_bf.data(), Q_dA.data(), {M, K, N, 1.0f, 0.0f});
    });
    launch_nobarrier(wb_cuda_grid_2d(K, M), wb_cuda_block_2d(), [&]() {
      wb_cuda_minmul_U_to_rm_h_f32(Q_dA.data(), dA_rm.data(), {M, K, 4U, 1.0f, 0.0f});
    });

    launch_cta(wb_cuda_grid_wmma(K, N, 8U), wb_cuda_block_wmma(), [&]() {
      wb_cuda_batch_gemm_tn_wmma_bf16(U_bf.data(), W_bf.data(), Q_dB.data(), {K, N, M, 1.0f, 0.0f});
    });
    launch_nobarrier(wb_cuda_grid_1d(K * N), wb_cuda_block_1d(), [&]() {
      wb_cuda_recombine_V_h_f32(Q_dB.data(), dB_soa.data(), {K, N, M, 1.0f, 0.0f});
    });

    auto rm_to_soa_f = [](const std::vector<float>& rm, uint32_t R, uint32_t C) {
      std::vector<float> soa(4U * R * C);
      for (uint32_t r = 0; r < R; ++r)
        for (uint32_t c = 0; c < C; ++c)
          for (int p = 0; p < 4; ++p)
            soa[size_t(p) * R * C + size_t(r) * C + c] = rm[size_t(r) * (4U * C) + size_t(p) * C + c];
      return soa;
    };
    const auto C_soa = rm_to_soa_f(C_rm, M, N);
    const auto dA_soa = rm_to_soa_f(dA_rm, M, K);
    const double e_fwd = rel_l2(C_soa.data(), C_ref.data(), C_ref.size());
    const double e_dA  = rel_l2(dA_soa.data(), dA_ref.data(), dA_ref.size());
    const double e_dB  = rel_l2(dB_soa.data(), dB_ref.data(), dB_ref.size());
    std::printf("  [PASS-CHK] QuatH 8M BF16 (19x23x17) | fwd=%.2e | bwd_dA=%.2e | bwd_dB=%.2e\n", e_fwd, e_dA, e_dB);
    CHECK(e_fwd < 1.5e-2 && e_dA < 1.5e-2 && e_dB < 1.5e-2, "QuatH 8M BF16 err too high");

    // 2b. Overflow Immunity Test: scale = 1e5 (> FP16 max 65,504 -> FP16 overflows to Inf, BF16 stays exact!)
    std::vector<__nv_bfloat16> A_big(4U * M * K), B_big(4U * K * N);
    std::vector<double> A_big_d(4U * M * K), B_big_d(4U * K * N), C_big_ref(4U * M * N, 0.0);
    for (size_t i = 0; i < A_big.size(); ++i) {
      float v = float(A_soa_d[i]) * 1.0e5f;
      A_big[i] = __float2bfloat16(v); A_big_d[i] = double(v);
    }
    for (size_t i = 0; i < B_big.size(); ++i) {
      float v = float(B_soa_d[i]) * 1.0e5f;
      B_big[i] = __float2bfloat16(v); B_big_d[i] = double(v);
    }
    wb_cpu::wb_gemm_fwd_h_fp64(A_big_d.data(), B_big_d.data(), C_big_ref.data(), {M, N, K, 1.0f, 0.0f});
    std::vector<float> C_big(4U * M * N, 0.0f);
    launch_cta(wb_cuda_grid_wmma(M, N, 4U), wb_cuda_block_wmma(), [&]() {
      wb_cuda_gemm_fwd_h_wmma_bf16(A_big.data(), B_big.data(), C_big.data(), {M, N, K, 1.0f, 0.0f});
    });
    const double e_big = rel_l2(C_big.data(), C_big_ref.data(), C_big_ref.size());
    std::printf("  [PASS-CHK] BF16 >65,504 Overflow Immunity (scale=1e5, out~1e10) | relL2=%.2e (0 NaN/Inf)\n", e_big);
    CHECK(e_big < 1.5e-2, "BF16 overflow immunity failed: relL2=%.3e", e_big);
  }

  // 3. CUDA BF16 HERK(+diag_shift) + F-PE5 + AOL+PE4
  std::printf("\n--- Gate 3 (P11-REQ-03/04): CUDA BF16 HERK(diag_shift) + F-PE5 + AOL+PE4 ---\n");
  {
    const uint32_t Ka = 18U, Na = 24U, G = Ka, K = Na, tall = 0U;
    const size_t nX = 4U * Ka * Na, nA = 4U * G * G;
    std::vector<float> W(nX);
    std::vector<double> Wd(nX);
    for (size_t i = 0; i < nX; ++i) { W[i] = nd(rng); Wd[i] = double(W[i]); }

    // 3a. HERK with diag_shift = 0.25 in FP32, FP16, and BF16!
    std::vector<__half> Wh(nX);
    std::vector<__nv_bfloat16> Wbf(nX);
    for (size_t i = 0; i < nX; ++i) { Wh[i] = __float2half(W[i]); Wbf[i] = __float2bfloat16(W[i]); }
    std::vector<double> Aref(nA, 0.0);
    wb_cpu::wb_herk_div_fp64(4, Wd.data(), Aref.data(), Ka, Na, 0.25);

    std::vector<float> A32(nA, 0.0f), A16(nA, 0.0f), Abf(nA, 0.0f);
    WbPolarStepParams hp{G, G, K, tall, 0.0f, 0.0f, 0.0f, 1.01f, 0.25f};
    launch_cta(wb_cuda_grid_herk_fp32(G, 4U), wb_cuda_block_fp32(), [&]() {
      wb_cuda_herk_h_fp32(W.data(), A32.data(), nullptr, hp);
    });
    launch_cta(wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma(), [&]() {
      wb_cuda_herk_h_wmma_f16(Wh.data(), A16.data(), nullptr, hp);
    });
    launch_cta(wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma(), [&]() {
      wb_cuda_herk_h_wmma_bf16(Wbf.data(), Abf.data(), nullptr, hp);
    });
    const double e32 = rel_l2(A32.data(), Aref.data(), nA);
    const double e16 = rel_l2(A16.data(), Aref.data(), nA);
    const double ebf = rel_l2(Abf.data(), Aref.data(), nA);
    const double asym_bf = max_herm_asym(4, Abf.data(), G);
    std::printf("  [PASS-CHK] CUDA HERK(shift=0.25, 18x24) | fp32=%.2e | f16=%.2e | bf16=%.2e | asym=%.1e\n",
                e32, e16, ebf, asym_bf);
    CHECK(e32 < 1e-6 && e16 < 2e-3 && ebf < 1.5e-2 && asym_bf == 0.0, "CUDA HERK shift failed");

    // 3b. Full F-PE5 (5 iters, no AOL) & AOL+PE4 (4 iters) in CUDA BF16 vs FP64 oracle!
    for (int cfg = 0; cfg < 2; ++cfg) {
      const bool aol = (cfg == 1);
      const int iters = aol ? 4 : 5;
      std::vector<double> Uref(nX, 0.0);
      wb_cpu::wb_polar_express_h_fp64(Wd.data(), Uref.data(), Ka, Na, 1, iters, aol, 1.01);

      float sum_sq = 0.0f;
      for (float v : W) sum_sq += v * v;
      std::vector<float> X0f(nX), X1f(nX), Af(nA), s_aol(G);
      std::vector<__nv_bfloat16> X0bf(nX), X1bf(nX), Abf_b(nA), Bbf(nA);

      launch_nobarrier(wb_cuda_grid_1d(uint32_t(nX)), wb_cuda_block_1d(), [&]() {
        wb_cuda_polar_init_h_f32_bf16(W.data(), &sum_sq, X0f.data(), X0bf.data(),
                                      {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, aol ? 1.0f : 1.01f, 0.0f});
      });
      bool have_A = false;
      if (aol) {
        launch_cta(wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma(), [&]() {
          wb_cuda_herk_h_wmma_bf16(X0bf.data(), Af.data(), Abf_b.data(), {G, G, K, tall, 0, 0, 0, 1.01f, 0.0f});
        });
        launch_cta(wb_cuda_grid_aol_scales(G), dim3(256U), [&]() {
          wb_cuda_polar_aol_scales_h_f32(Af.data(), s_aol.data(), {G, G, K, tall, 0, 0, 0, 1.01f, 0.0f});
        });
        launch_nobarrier(wb_cuda_grid_2d(G, G), wb_cuda_block_2d(), [&]() {
          wb_cuda_polar_aol_apply_a_h_f32_bf16(Af.data(), Abf_b.data(), s_aol.data(), {G, G, K, tall, 0, 0, 0, 1.01f, 0.0f});
        });
        launch_nobarrier(wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d(), [&]() {
          wb_cuda_polar_aol_apply_x_h_f32_bf16(X0f.data(), X0bf.data(), s_aol.data(), {Ka, Na, G, tall, 0, 0, 0, 1.01f, 0.0f});
        });
        have_A = true;
      }
      float* xfc = X0f.data(); __nv_bfloat16* xbc = X0bf.data();
      float* xfn = X1f.data(); __nv_bfloat16* xbn = X1bf.data();
      for (int it = 0; it < iters; ++it) {
        const WbPolarTriple tr = wb_get_polar_triple(1, it, iters, true);
        if (!have_A) {
          launch_cta(wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma(), [&]() {
            wb_cuda_herk_h_wmma_bf16(xbc, Af.data(), Abf_b.data(), {G, G, K, tall, 0, 0, 0, 1.01f, 0.0f});
          });
        }
        have_A = false;
        launch_cta(wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma(), [&]() {
          wb_cuda_polar_b_h_wmma_bf16(Abf_b.data(), Af.data(), nullptr, Bbf.data(),
                                      {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.01f, 0.0f});
        });
        launch_cta(wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma(), [&]() {
          wb_cuda_polar_x_h_wmma_bf16(Bbf.data(), xbc, xfc, xfn, xbn,
                                      {Ka, Na, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.01f, 0.0f});
        });
        std::swap(xfc, xfn); std::swap(xbc, xbn);
      }
      const double ep = rel_l2(xfc, Uref.data(), nX);
      std::printf("  [PASS-CHK] CUDA BF16 %-8s (18x24) vs FP64 | relL2=%.2e\n", aol ? "AOL+PE4" : "F-PE5", ep);
      CHECK(ep < 2.5e-2, "CUDA BF16 %s relL2=%.3e >= 2.5e-2", aol ? "AOL+PE4" : "F-PE5", ep);
    }
  }

  // 4. Diagnostic check for BF16 on CUDA sm_120a
  {
    WbSupportDiagnostic d = wb_diagnose_support("h", "cuda_sm120a", "bf16", "gemm", 64, 768, 768);
    CHECK(d.supported == 1U && d.code == WB_SUPPORT_OK, "wb_diagnose_support bf16 rejected: %s", d.reason);
    std::printf("  [PASS-CHK] wb_diagnose_support(h, cuda_sm120a, bf16): %s\n", d.reason);
  }

  if (g_failures == 0) {
    std::printf("\n=== PHASE 11 CUDA BF16 HOST-MOCK SUITE PASSED (0 FAILURES) ===\n");
    return 0;
  }
  std::fprintf(stderr, "\n=== PHASE 11 CUDA BF16 HOST-MOCK SUITE FAILED (%d FAILURES) ===\n", g_failures);
  return 1;
}
