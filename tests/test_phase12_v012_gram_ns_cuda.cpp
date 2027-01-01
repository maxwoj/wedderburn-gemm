// wedderburn-gemm — Phase 12 (v0.12) Portable CUDA/WMMA Gram-NS + SYRK + Nakatsukasa-Higham Host-Mock Suite
// Compiles exports/cirnomars_v0.12/wedderburn_cuda.cuh under -Wall -Wextra -Werror + UBSan/BoundsSan!
// Traces: P12-REQ-01, P12-REQ-02, P12-REQ-03, P12-REQ-04.

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

// ============================================================================
// Portable C++20 CUDA / WMMA Host-Mock (real std::barrier, IEEE-754 RNE FP16 & BF16)
// ============================================================================
#define WB_CUDA_HOST_MOCK 1
#define WB_CUDA_HOST_MOCK_HAS_BF16 1
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static

struct dim3 {
  uint32_t x, y, z;
  dim3(uint32_t x_ = 1, uint32_t y_ = 1, uint32_t z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint3 { uint32_t x, y, z; };
struct uint4 { uint32_t x, y, z, w; };

static thread_local uint3 blockIdx{0, 0, 0};
static thread_local uint3 threadIdx{0, 0, 0};
static thread_local dim3  blockDim{1, 1, 1};
static thread_local dim3  gridDim{1, 1, 1};
static std::barrier<>*    g_cta_barrier = nullptr;
static inline void __syncthreads() { if (g_cta_barrier) g_cta_barrier->arrive_and_wait(); }

// Exact IEEE-754 RNE FP16 & BF16 emulation
struct __half { uint16_t bits; };
struct __nv_bfloat16 { uint16_t bits; };

static inline __half __float2half(float f) {
  uint32_t u = 0; std::memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000U;
  int32_t e = int32_t((u >> 23) & 0xFFU) - 127;
  uint32_t m = u & 0x7FFFFFU;
  if (e == 128) return {uint16_t(s | 0x7C00U | (m ? 0x0200U : 0U))};
  if (e > 15) return {uint16_t(s | 0x7C00U)};  // Inf on overflow
  if (e < -14) {
    if (e < -24) return {uint16_t(s)};
    m |= 0x800000U;
    uint32_t sh = uint32_t(-14 - e + 13);
    uint32_t hm = (m + (1U << (sh - 1U))) >> sh;
    return {uint16_t(s | (hm & 0x3FFU))};
  }
  uint32_t he = uint32_t(e + 15) << 10;
  uint32_t hm = (m + 0x1000U) >> 13;
  return {uint16_t((hm >= 0x400U) ? (s | (he + 0x400U)) : (s | he | hm))};
}

static inline float __half2float(__half h) {
  uint32_t s = uint32_t(h.bits & 0x8000U) << 16;
  uint32_t e = (h.bits >> 10) & 0x1FU, m = h.bits & 0x3FFU;
  uint32_t u = 0;
  if (e == 0) {
    if (m == 0) u = s;
    else {
      int32_t ex = -14;
      while ((m & 0x400U) == 0) { m <<= 1; --ex; }
      m &= 0x3FFU;
      u = s | (uint32_t(ex + 127) << 23) | (m << 13);
    }
  } else if (e == 31) u = s | 0x7F800000U | (m << 13);
  else u = s | ((e + 112U) << 23) | (m << 13);
  float f = 0; std::memcpy(&f, &u, 4);
  return f;
}

static inline __nv_bfloat16 __float2bfloat16(float f) {
  uint32_t u = 0; std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFU) > 0x7F800000U) return {uint16_t((u >> 16) | 0x0040U)};
  uint32_t lsb = (u >> 16) & 1U;
  u += 0x7FFFU + lsb;
  return {uint16_t(u >> 16)};
}

static inline float __bfloat162float(__nv_bfloat16 b) {
  uint32_t u = uint32_t(b.bits) << 16;
  float f = 0; std::memcpy(&f, &u, 4);
  return f;
}

namespace nvcuda { namespace wmma {
struct matrix_a {}; struct matrix_b {}; struct accumulator {}; struct row_major {};
enum layout_t { mem_row_major = 0 };
template <typename Use, int M, int N, int K, typename T, typename Layout = void>
struct fragment { float data[M * N]; };
inline float to_f(float x) { return x; }
inline float to_f(__half x) { return __half2float(x); }
inline float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename Use, int M, int N, int K, typename T, typename L>
inline void fill_fragment(fragment<Use, M, N, K, T, L>& f, float v) {
  for (int i = 0; i < M * N; ++i) f.data[i] = v;
}
template <typename Use, int M, int N, int K, typename T, typename L>
inline void load_matrix_sync(fragment<Use, M, N, K, T, L>& f, const T* ptr, int ldm) {
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c) f.data[r * N + c] = to_f(ptr[r * ldm + c]);
}
template <int M, int N, int K, typename T, typename LA, typename LB>
inline void mma_sync(fragment<accumulator, M, N, K, float>& d,
                     const fragment<matrix_a, M, N, K, T, LA>& a,
                     const fragment<matrix_b, M, N, K, T, LB>& b,
                     const fragment<accumulator, M, N, K, float>& c) {
  for (int r = 0; r < M; ++r)
    for (int col = 0; col < N; ++col) {
      float acc = c.data[r * N + col];
      for (int k = 0; k < K; ++k) acc += a.data[r * K + k] * b.data[k * N + col];
      d.data[r * N + col] = acc;
    }
}
template <int M, int N, int K>
inline void store_matrix_sync(float* ptr, const fragment<accumulator, M, N, K, float>& c, int ldm, layout_t) {
  const uint32_t lane = threadIdx.x & 31U;
  if (lane == 0) {
    for (int r = 0; r < M; ++r)
      for (int col = 0; col < N; ++col) ptr[r * ldm + col] = c.data[r * N + col];
  }
}
}}  // namespace nvcuda::wmma

template <typename Fn>
static void launch_cu(dim3 grid, dim3 blk, Fn fn) {
  gridDim = grid;
  blockDim = blk;
  const uint32_t nt = blk.x * blk.y * blk.z;
  for (uint32_t bz = 0; bz < grid.z; ++bz)
    for (uint32_t by = 0; by < grid.y; ++by)
      for (uint32_t bx = 0; bx < grid.x; ++bx) {
        std::barrier<> bar(nt);
        g_cta_barrier = &bar;
        std::vector<std::thread> ths;
        ths.reserve(nt);
        for (uint32_t tz = 0; tz < blk.z; ++tz)
          for (uint32_t ty = 0; ty < blk.y; ++ty)
            for (uint32_t tx = 0; tx < blk.x; ++tx) {
              ths.emplace_back([&, bx, by, bz, tx, ty, tz]() {
                gridDim = grid; blockDim = blk;
                blockIdx = {bx, by, bz}; threadIdx = {tx, ty, tz};
                fn();
              });
            }
        for (auto& t : ths) t.join();
        g_cta_barrier = nullptr;
      }
}

#include "../exports/cirnomars_v0.12/wedderburn_cpu.h"
#include "../exports/cirnomars_v0.12/wedderburn_cuda.cuh"

static int g_fails = 0;
static void chk(bool ok, const char* msg) {
  if (!ok) { std::printf("  [FAIL] %s\n", msg); ++g_fails; }
}

static double rel_l2_fd(const float* got, const double* ref, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) return 1e30;
    double d = double(got[i]) - ref[i];
    num += d * d; den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

static double herm_asym(int d, const float* A, uint32_t G) {
  const size_t pl = size_t(G) * size_t(G);
  double mx = 0.0;
  for (int p = 0; p < d; ++p)
    for (uint32_t i = 0; i < G; ++i)
      for (uint32_t j = 0; j < G; ++j) {
        double u = A[size_t(p) * pl + size_t(i) * G + j];
        double l = A[size_t(p) * pl + size_t(j) * G + i];
        mx = std::max(mx, p == 0 ? std::abs(u - l) : std::abs(u + l));
      }
  return mx;
}

static std::vector<double> rand_ortho(uint32_t m, uint32_t r, std::mt19937& rng) {
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> Q(size_t(m) * r, 0.0);
  for (uint32_t j = 0; j < r; ++j) {
    for (uint32_t i = 0; i < m; ++i) Q[size_t(i) * r + j] = nd(rng);
    for (int pass = 0; pass < 2; ++pass)
      for (uint32_t k = 0; k < j; ++k) {
        double dot = 0.0;
        for (uint32_t i = 0; i < m; ++i) dot += Q[size_t(i) * r + k] * Q[size_t(i) * r + j];
        for (uint32_t i = 0; i < m; ++i) Q[size_t(i) * r + j] -= dot * Q[size_t(i) * r + k];
      }
    double n2 = 0.0;
    for (uint32_t i = 0; i < m; ++i) n2 += Q[size_t(i) * r + j] * Q[size_t(i) * r + j];
    double inv = 1.0 / std::sqrt(std::max(n2, 1e-30));
    for (uint32_t i = 0; i < m; ++i) Q[size_t(i) * r + j] *= inv;
  }
  return Q;
}

static std::vector<double> make_sv_mat(int d, uint32_t Ka, uint32_t Na, const std::vector<double>& sv, std::mt19937& rng) {
  const uint32_t G = std::min(Ka, Na);
  auto U = rand_ortho(Ka, G, rng), V = rand_ortho(Na, G, rng);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> ph(size_t(G) * d, 0.0);
  for (uint32_t s = 0; s < G; ++s) {
    double n2 = 0.0;
    for (int p = 0; p < d; ++p) { ph[size_t(s) * d + p] = nd(rng); n2 += ph[size_t(s) * d + p] * ph[size_t(s) * d + p]; }
    double inv = 1.0 / std::sqrt(std::max(n2, 1e-30));
    for (int p = 0; p < d; ++p) ph[size_t(s) * d + p] *= inv;
  }
  const size_t pl = size_t(Ka) * Na;
  std::vector<double> A(size_t(d) * pl, 0.0);
  for (uint32_t r = 0; r < Ka; ++r)
    for (uint32_t c = 0; c < Na; ++c)
      for (int p = 0; p < d; ++p) {
        double acc = 0.0;
        for (uint32_t s = 0; s < G; ++s)
          acc += U[size_t(r) * G + s] * (sv[s] * ph[size_t(s) * d + p]) * V[size_t(c) * G + s];
        A[size_t(p) * pl + size_t(r) * Na + c] = acc;
      }
  return A;
}

// Run full CUDA WMMA FP16 Gram Newton-Schulz on host mock (d in {1, 4})
static std::vector<float> run_cuda_gram_wmma_f16(int d, const std::vector<float>& W,
                                                 uint32_t Ka, uint32_t Na,
                                                 int polar_mode, int iters, bool aol,
                                                 uint32_t reset_mask, bool skip_norm = false,
                                                 bool apply_pe_safety = true) {
  const uint32_t tall = (Ka > Na) ? 1U : 0U;
  const uint32_t G = tall ? Na : Ka, K_g = tall ? Ka : Na;
  const size_t tot = size_t(d) * Ka * Na, totG = size_t(d) * G * G;
  std::vector<float> X0f(tot), X1f(tot), R0f(totG), R1f(totG), Zf(totG), Q0f(totG), Q1f(totG), sAol(G);
  std::vector<__half> X0h(tot), X1h(tot), R0h(totG), R1h(totG), Zh(totG), Q0h(totG), Q1h(totG);

  if (skip_norm) {
    X0f = W;
    for (size_t i = 0; i < tot; ++i) X0h[i] = __float2half(X0f[i]);
  } else {
    float ssq = 0.0f;
    for (float v : W) ssq += v * v;
    WbPolarStepParams pi = {Ka, Na, 0U, tall, 0, 0, 0, 1.0f, 0.0f};
    if (d == 1) {
      launch_cu(wb_cuda_grid_1d(uint32_t(tot)), wb_cuda_block_1d(),
                [&]() { wb_cuda_polar_init_r_f32_f16(W.data(), &ssq, X0f.data(), X0h.data(), pi); });
    } else {
      launch_cu(wb_cuda_grid_1d(uint32_t(tot)), wb_cuda_block_1d(),
                [&]() { wb_cuda_polar_init_h_f32_f16(W.data(), &ssq, X0f.data(), X0h.data(), pi); });
    }
  }

  float *xf_c = X0f.data(), *xf_n = X1f.data();
  __half *xh_c = X0h.data(), *xh_n = X1h.data();
  float *rf_c = R0f.data(), *rf_t = R1f.data();
  __half *rh_c = R0h.data(), *rh_t = R1h.data();
  float *qf_c = Q0f.data(), *qf_n = Q1f.data();
  __half *qh_c = Q0h.data(), *qh_n = Q1h.data();

  auto do_gram = [&]() {
    WbPolarStepParams p = {G, G, K_g, tall, 0, 0, 0, 1.0f, 0.0f};
    launch_cu(wb_cuda_grid_herk_wmma(G, uint32_t(d)), wb_cuda_block_wmma(), [&]() {
      if (d == 1) wb_cuda_syrk_r_wmma_f16(xh_c, rf_c, rh_c, p);
      else        wb_cuda_herk_h_wmma_f16(xh_c, rf_c, rh_c, p);
    });
  };
  auto do_sym = [&](const __half* P, const __half* Q, const float* C, float* Of, __half* Oh, float bt, float ct) {
    WbPolarStepParams p = {G, G, G, tall, 0, bt, ct, 1.0f, 0.0f};
    launch_cu(wb_cuda_grid_herk_wmma(G, uint32_t(d)), wb_cuda_block_wmma(), [&]() {
      if (d == 1) wb_cuda_polar_sym_mm_add_r_wmma_f16(P, Q, C, Of, Oh, p);
      else        wb_cuda_polar_sym_mm_add_h_wmma_f16(P, Q, C, Of, Oh, p);
    });
  };
  auto do_qx = [&]() {
    // Poison xf_n before write & pass a_t=0 to verify zero NaN leak!
    WbPolarStepParams p = {Ka, Na, G, tall, 0.0f, 0, 0, 1.0f, 0.0f};
    launch_cu(wb_cuda_grid_wmma(Ka, Na, uint32_t(d)), wb_cuda_block_wmma(), [&]() {
      if (d == 1) wb_cuda_polar_x_r_wmma_f16(qh_c, xh_c, xf_c, xf_n, xh_n, p);
      else        wb_cuda_polar_x_h_wmma_f16(qh_c, xh_c, xf_c, xf_n, xh_n, p);
    });
    std::swap(xf_c, xf_n); std::swap(xh_c, xh_n);
  };

  do_gram();
  if (aol) {
    WbPolarStepParams pa = {G, G, K_g, tall, 0, 0, 0, 1.01f, 0.0f};
    WbPolarStepParams px = {Ka, Na, G, tall, 0, 0, 0, 1.01f, 0.0f};
    launch_cu(wb_cuda_grid_aol_scales(G), dim3(256U), [&]() {
      if (d == 1) wb_cuda_polar_aol_scales_r_f32(rf_c, sAol.data(), pa);
      else        wb_cuda_polar_aol_scales_h_f32(rf_c, sAol.data(), pa);
    });
    launch_cu(wb_cuda_grid_2d(G, G), wb_cuda_block_2d(), [&]() {
      if (d == 1) wb_cuda_polar_aol_apply_a_r_f32_f16(rf_c, rh_c, sAol.data(), pa);
      else        wb_cuda_polar_aol_apply_a_h_f32_f16(rf_c, rh_c, sAol.data(), pa);
    });
    launch_cu(wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d(), [&]() {
      if (d == 1) wb_cuda_polar_aol_apply_x_r_f32_f16(xf_c, xh_c, sAol.data(), px);
      else        wb_cuda_polar_aol_apply_x_h_f32_f16(xf_c, xh_c, sAol.data(), px);
    });
  }

  bool q_eye = true;
  for (int it = 0; it < iters; ++it) {
    bool do_rst = (it > 0) && (it < 31) && ((reset_mask & (1U << it)) != 0U);
    if (do_rst && !q_eye) {
      do_qx();
      do_gram();
      q_eye = true;
    }
    WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, apply_pe_safety);
    do_sym(rh_c, rh_c, rf_c, Zf.data(), Zh.data(), float(tr.b), float(tr.c));
    if (q_eye) {
      WbPolarStepParams pe = {G, G, G, tall, float(tr.a), 0, 0, 1.0f, 0.0f};
      launch_cu(wb_cuda_grid_2d(G, G), wb_cuda_block_2d(), [&]() {
        if (d == 1) wb_cuda_polar_add_eye_r_f32_f16(Zf.data(), qf_c, qh_c, pe);
        else        wb_cuda_polar_add_eye_h_f32_f16(Zf.data(), qf_c, qh_c, pe);
      });
      q_eye = false;
    } else {
      do_sym(qh_c, Zh.data(), qf_c, qf_n, qh_n, float(tr.a), 1.0f);
      std::swap(qf_c, qf_n); std::swap(qh_c, qh_n);
    }
    bool next_rst = (it + 1 < iters) && ((it + 1) < 31) && ((reset_mask & (1U << (it + 1))) != 0U);
    if (it < iters - 1 && !next_rst) {
      do_sym(rh_c, Zh.data(), rf_c, rf_t, rh_t, float(tr.a), 1.0f);
      do_sym(Zh.data(), rh_t, rf_t, rf_c, rh_c, float(tr.a), 1.0f);
    }
  }
  if (!q_eye) do_qx();
  return std::vector<float>(xf_c, xf_c + tot);
}

int main() {
  std::printf("=== wedderburn-gemm Phase 12 (v0.12) CUDA/WMMA Gram-NS + SYRK + NH12 Host-Mock Suite ===\n");
  std::mt19937 rng(20270112);
  std::normal_distribution<float> ndf(0.0f, 1.0f);

  // 1. Real SYRK + NaN-poisoned a_t=0 polar_x check
  {
    const uint32_t M = 18, N = 26;
    std::vector<float> Xf(M * N); std::vector<double> Xd(M * N);
    std::vector<__half> Xh(M * N);
    for (size_t i = 0; i < M * N; ++i) { Xf[i] = ndf(rng) * 0.2f; Xd[i] = Xf[i]; Xh[i] = __float2half(Xf[i]); }
    std::vector<double> Aref(M * M, 0.0);
    wb_cpu::wb_herk_div_fp64(1, Xd.data(), Aref.data(), M, N, 0.25);
    std::vector<float> A32(M * M), A16(M * M); std::vector<__half> Ah(M * M);
    WbPolarStepParams p = {M, M, N, 0U, 0, 0, 0, 1.0f, 0.25f};
    launch_cu(wb_cuda_grid_herk_fp32(M, 1U), wb_cuda_block_fp32(), [&]() { wb_cuda_syrk_r_fp32(Xf.data(), A32.data(), nullptr, p); });
    launch_cu(wb_cuda_grid_herk_wmma(M, 1U), wb_cuda_block_wmma(), [&]() { wb_cuda_syrk_r_wmma_f16(Xh.data(), A16.data(), Ah.data(), p); });
    double e32 = rel_l2_fd(A32.data(), Aref.data(), Aref.size());
    double e16 = rel_l2_fd(A16.data(), Aref.data(), Aref.size());
    double sym = std::max(herm_asym(1, A32.data(), M), herm_asym(1, A16.data(), M));
    // Verify polar_x with a_t=0 & NaN-poisoned X_fi yields 0 NaNs
    std::vector<float> Xnan(M * N, std::numeric_limits<float>::quiet_NaN()), Xout(M * N, 0.0f);
    std::vector<__half> Xoh(M * N);
    WbPolarStepParams px = {M, N, M, 0U, 0.0f, 0, 0, 1.0f, 0.0f};
    launch_cu(wb_cuda_grid_wmma(M, N, 1U), wb_cuda_block_wmma(), [&]() { wb_cuda_polar_x_r_wmma_f16(Ah.data(), Xh.data(), Xnan.data(), Xout.data(), Xoh.data(), px); });
    bool nan_free = true;
    for (float v : Xout) if (!std::isfinite(v)) nan_free = false;
    bool ok = (e32 < 1e-6) && (e16 < 1e-3) && (sym == 0.0) && nan_free;
    std::printf("  [%s] CUDA SYRK(shift=0.25, 18x26) | fp32=%.2e | wmma_f16=%.2e | asym=%.1e | a_t=0_NaN_safe=%d\n",
                ok ? "PASS" : "FAIL", e32, e16, sym, nan_free ? 1 : 0);
    chk(ok, "CUDA SYRK & NaN-safe a_t=0");
  }

  // 2. CUDA WMMA FP16 Gram-NS (d=1 & d=4, with & without AOL R_0 reuse)
  {
    struct C { int d; uint32_t M, N; bool aol; int iters; const char* tag; };
    const C cs[] = {
        {1, 16, 32, false, 5, "CUDA Real  2:1 Gram-NS (T=5, s=1.05)"},
        {1, 16, 32, true,  4, "CUDA Real  2:1 Gram-NS +AOL4"},
        {4, 16, 32, false, 5, "CUDA QuatH 2:1 Gram-NS (T=5, s=1.05)"},
        {4, 16, 32, true,  4, "CUDA QuatH 2:1 Gram-NS +AOL4"},
    };
    for (const auto& c : cs) {
      const size_t tot = size_t(c.d) * c.M * c.N;
      std::vector<float> Wf(tot); std::vector<double> Wd(tot);
      for (size_t i = 0; i < tot; ++i) { Wf[i] = ndf(rng) * 0.25f; Wd[i] = Wf[i]; }
      std::vector<double> U64(tot);
      const double s_init = c.aol ? 1.01 : 1.0;
      wb_cpu::wb_polar_gram_div_fp64(c.d, Wd.data(), U64.data(), c.M, c.N, WB_POLAR_MODE_PE_FP16_SAFE, c.iters, c.aol, (1U << 2), s_init, (c.d == 1 ? 1e-7 : 1e-12));
      auto U16 = run_cuda_gram_wmma_f16(c.d, Wf, c.M, c.N, WB_POLAR_MODE_PE_FP16_SAFE, c.iters, c.aol, (1U << 2));
      double err = rel_l2_fd(U16.data(), U64.data(), tot);
      const double tol = c.aol ? 5e-3 : 2.5e-2;
      bool ok = (err < tol);
      std::printf("  [%s] %-36s | wmma_f16_vs_fp64=%.2e\n", ok ? "PASS" : "FAIL", c.tag, err);
      chk(ok, c.tag);
    }
  }

  // 3. CUDA WMMA Nakatsukasa-Higham (2012): kappa=100, rank-deficient, & boundary ||X0||_2=1.01
  {
    const uint32_t M = 16, N = 32;
    // Ill-conditioned kappa=100
    std::vector<double> sv_ic(M);
    for (uint32_t i = 0; i < M; ++i) sv_ic[i] = std::pow(10.0, -2.0 * double(i) / double(M - 1));
    auto Ad_ic = make_sv_mat(1, M, N, sv_ic, rng);
    std::vector<float> Af_ic(Ad_ic.begin(), Ad_ic.end());
    std::vector<double> U64_ic(Ad_ic.size());
    wb_cpu::wb_polar_gram_div_fp64(1, Ad_ic.data(), U64_ic.data(), M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2));
    auto U16_ic = run_cuda_gram_wmma_f16(1, Af_ic, M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2));
    double e_ic = rel_l2_fd(U16_ic.data(), U64_ic.data(), Ad_ic.size());
    chk(e_ic < 2.5e-2, "CUDA NH12 kappa=100");
    std::printf("  [%s] CUDA NH12 IllCond k=100 (16x32) | wmma_f16=%.2e\n", e_ic < 2.5e-2 ? "PASS" : "FAIL", e_ic);

    // Rank-deficient (rank 8/16): verify midpoint restart beats no-restart!
    std::vector<double> sv_rd(M, 0.0);
    for (uint32_t i = 0; i < M / 2; ++i) sv_rd[i] = 1.0 - 0.5 * double(i) / double(M / 2);
    auto Ad_rd = make_sv_mat(1, M, N, sv_rd, rng);
    std::vector<float> Af_rd(Ad_rd.begin(), Ad_rd.end());
    std::vector<double> U64_rd(Ad_rd.size());
    wb_cpu::wb_polar_gram_div_fp64(1, Ad_rd.data(), U64_rd.data(), M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2));
    auto U16_rd_no = run_cuda_gram_wmma_f16(1, Af_rd, M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, 0U);
    auto U16_rd    = run_cuda_gram_wmma_f16(1, Af_rd, M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2));
    double e_rd_no = rel_l2_fd(U16_rd_no.data(), U64_rd.data(), Ad_rd.size());
    double e_rd    = rel_l2_fd(U16_rd.data(),    U64_rd.data(), Ad_rd.size());
    std::vector<double> Urd_d(U16_rd.begin(), U16_rd.end());
    auto m_rd = wb_cpu::wb_nh12_polar_metrics_fp64(1, Ad_rd.data(), Urd_d.data(), M, N);
    bool ok_rd = (e_rd < e_rd_no) && (m_rd.bwd_res < 0.25);
    chk(ok_rd, "CUDA NH12 rank-deficient");
    std::printf("  [%s] CUDA NH12 RankDef 8/16  (16x32) | NoRst=%.2e -> Rst[2]=%.2e bwd=%.2e\n", ok_rd ? "PASS" : "FAIL", e_rd_no, e_rd, m_rd.bwd_res);

    // Boundary ||X0||_2 = 1.01 (s=1.0 explodes vs s=1.05 stable!)
    std::vector<double> sv_bd(M);
    for (uint32_t i = 0; i < M; ++i) sv_bd[i] = 1.01 * (1.0 - 0.8 * double(i) / double(M - 1));
    auto Ad_bd = make_sv_mat(1, M, N, sv_bd, rng);
    std::vector<float> Af_bd(Ad_bd.begin(), Ad_bd.end());
    std::vector<double> U64_bd(Ad_bd.size());
    wb_cpu::wb_polar_gram_div_fp64(1, Ad_bd.data(), U64_bd.data(), M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2), 1.0, 1e-7, true);
    auto U_un = run_cuda_gram_wmma_f16(1, Af_bd, M, N, WB_POLAR_MODE_PE, 5, false, (1U << 2), true, false);
    auto U_sf = run_cuda_gram_wmma_f16(1, Af_bd, M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2), true, true);
    bool un_bad = false;
    for (float v : U_un) if (!std::isfinite(v) || std::abs(v) > 10.0f) un_bad = true;
    double e_sf = rel_l2_fd(U_sf.data(), U64_bd.data(), Ad_bd.size());
    bool ok_bd = un_bad && (e_sf < 2.5e-2);
    chk(ok_bd, "CUDA NH12 boundary ||X0||_2=1.01");
    std::printf("  [%s] CUDA NH12 Boundary ||X0||_2=1.01 | s=1.0:%s | s=1.05:%.2e\n",
                ok_bd ? "PASS" : "FAIL", un_bad ? "DIVERGED(expected)" : "UNEXPECTED", e_sf);
  }

  std::printf("=== PHASE 12 CUDA/WMMA HOST-MOCK SUITE: %s (%d failures) ===\n",
              g_fails == 0 ? "PASSED" : "FAILED", g_fails);
  return g_fails == 0 ? 0 : 1;
}
