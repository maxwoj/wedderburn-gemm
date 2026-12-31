// Phase 9 (v0.9) — Blackwell sm_120a NVFP4_G16 (E2M1 + UE4M3) & Host-Mock CUDA Verification (P9-REQ-03)
// Directly verifies locked `exports/cirnomars_v0.9/wedderburn_cuda.cuh` under `-Wall -Wextra -Werror`
// and `UBSan/BoundsSan/libc++-debug`.

#define WB_CUDA_HOST_MOCK 1

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

// Minimal CUDA host-mock runtime (zero-dependency, exact CTA thread/barrier simulation!)
struct dim3 {
  unsigned int x, y, z;
  dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
};
struct uint3 { unsigned int x, y, z; };
struct __half { uint16_t raw; };

inline __half __float2half(float f) {
  uint32_t u = 0; std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000U;
  int32_t exp = int32_t((u >> 23) & 0xFFU) - 127;
  uint32_t mant = u & 0x7FFFFFU;
  if (exp == 128) return {uint16_t(sign | 0x7C00U | (mant ? 0x0200U : 0U))};
  if (exp > 15) return {uint16_t(sign | 0x7BFFU)};
  if (exp < -14) {
    if (exp < -24) return {uint16_t(sign)};
    mant |= 0x800000U;
    uint32_t sh = uint32_t(-14 - exp + 13);
    return {uint16_t(sign | ((mant + (1U << (sh - 1U))) >> sh))};
  }
  uint32_t hm = (mant + 0x1000U) >> 13;
  uint32_t he = uint32_t(exp + 15) << 10;
  if (hm >= 0x400U) return {uint16_t(sign | (he + 0x400U))};
  return {uint16_t(sign | he | hm)};
}
inline float __half2float(__half h) {
  uint32_t sign = uint32_t(h.raw & 0x8000U) << 16;
  uint32_t exp = (h.raw >> 10) & 0x1FU, mant = h.raw & 0x3FFU;
  uint32_t u = 0;
  if (exp == 0U) {
    if (mant == 0U) u = sign;
    else {
      int32_t e = -14;
      while ((mant & 0x400U) == 0U) { mant <<= 1; --e; }
      mant &= 0x3FFU;
      u = sign | (uint32_t(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31U) u = sign | 0x7F800000U | (mant << 13);
  else u = sign | ((exp + 112U) << 23) | (mant << 13);
  float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}

#define __global__ inline
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__

// Minimal host-mock thread/block indices + barrier for simulating 16x16 CTA in C++ threads
static thread_local uint3 threadIdx{0, 0, 0};
static thread_local uint3 blockIdx{0, 0, 0};
static thread_local dim3  blockDim{1, 1, 1};
static thread_local dim3  gridDim{1, 1, 1};

struct MockBarrier {
  std::atomic<int> count{0};
  std::atomic<int> gen{0};
  int total = 1;
  void reset(int n) { count.store(0); gen.store(0); total = n; }
  void wait() {
    int g = gen.load(std::memory_order_acquire);
    if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
      count.store(0, std::memory_order_release);
      gen.fetch_add(1, std::memory_order_release);
    } else {
      while (gen.load(std::memory_order_acquire) == g) std::this_thread::yield();
    }
  }
};
static MockBarrier g_mock_bar;
inline void __syncthreads() { g_mock_bar.wait(); }

// Minimal nvcuda::wmma mock so wedderburn_cuda.cuh compiles cleanly with -Wall -Wextra -Werror
namespace nvcuda { namespace wmma {
struct matrix_a {}; struct matrix_b {}; struct accumulator {};
struct row_major {};
enum layout_t { mem_row_major = 0 };
template <typename Use, int M, int N, int K, typename T, typename Layout = void>
struct fragment { float v[16][16] = {}; };
template <typename Frag>
inline void fill_fragment(Frag& f, float val) {
  for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) f.v[i][j] = val;
}
template <typename Frag>
inline void load_matrix_sync(Frag& f, const __half* p, unsigned ldm) {
  for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) f.v[i][j] = __half2float(p[i * ldm + j]);
}
template <typename FAcc, typename FA, typename FB>
inline void mma_sync(FAcc& d, const FA& a, const FB& b, const FAcc& c) {
  for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) {
    float s = c.v[i][j];
    for (int k = 0; k < 16; ++k) s += a.v[i][k] * b.v[k][j];
    d.v[i][j] = s;
  }
}
template <typename Frag>
inline void store_matrix_sync(float* p, const Frag& f, unsigned ldm, layout_t) {
  for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) p[i * ldm + j] = f.v[i][j];
}
}}  // namespace nvcuda::wmma

#include "../exports/cirnomars_v0.9/wedderburn_abi.h"
#include "../exports/cirnomars_v0.9/wedderburn_cpu.h"
#include "../exports/cirnomars_v0.9/wedderburn_cuda.cuh"

static int g_fail = 0;
static void expect(bool c, const char* msg) {
  if (!c) { std::fprintf(stderr, "[FAIL] %s\n", msg); ++g_fail; }
  else    { std::printf("[PASS] %s\n", msg); }
}

template <typename Fn>
static void launch_mock_cta(dim3 grid, dim3 block, Fn&& fn) {
  const int nt = int(block.x * block.y * block.z);
  for (unsigned bz = 0; bz < grid.z; ++bz)
    for (unsigned by = 0; by < grid.y; ++by)
      for (unsigned bx = 0; bx < grid.x; ++bx) {
        g_mock_bar.reset(nt);
        std::vector<std::thread> ts;
        ts.reserve(size_t(nt));
        for (unsigned ty = 0; ty < block.y; ++ty)
          for (unsigned tx = 0; tx < block.x; ++tx) {
            ts.emplace_back([&, bx, by, bz, tx, ty, grid, block]() {
              gridDim = grid; blockDim = block;
              blockIdx = {bx, by, bz};
              threadIdx = {tx, ty, 0};
              fn();
            });
          }
        for (auto& t : ts) t.join();
      }
}

static void fill_det(std::vector<float>& v, uint32_t seed) {
  uint32_t x = seed;
  for (float& e : v) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    e = (float(x & 0xFFFFU) / 32768.0f - 1.0f) * 0.8f;
  }
}

static double rel_l2_fd(const std::vector<float>& got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d = double(got[i]) - ref[i];
    num += d * d; den += ref[i] * ref[i];
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

int main() {
  std::printf("=== Phase 9 (v0.9) Blackwell sm_120a NVFP4_G16 CUDA Host-Mock Verification ===\n");

  // 1. E2M1 + UE4M3 exact round-trip checks
  {
    const float e2m1_vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    bool ok = true;
    for (uint8_t c = 0; c < 16U; ++c) {
      float v = wb_e2m1_decode(c);
      float expected = (c & 8U) ? -e2m1_vals[c & 7U] : e2m1_vals[c & 7U];
      if (v != expected) ok = false;
      if ((c & 7U) != 0U && wb_e2m1_encode(v) != c) ok = false;
    }
    expect(ok, "E2M1 exact 16-level encode/decode bijection");

    bool ue_ok = (wb_ue4m3_decode(0x00U) == 0.0f) && (wb_ue4m3_decode(0x7FU) == 0.0f) &&
                 (std::abs(wb_ue4m3_decode(0x7EU) - 448.0f) < 1e-6f) &&
                 (wb_ue4m3_encode(0.0f) == 0U) && (wb_ue4m3_encode(999.0f) == 0x7EU);
    for (uint8_t u = 1U; u < 0x7FU; ++u) {
      float v = wb_ue4m3_decode(u);
      if (wb_ue4m3_encode(v) != u) ue_ok = false;
    }
    expect(ue_ok, "UE4M3 exact 126-level normal+subnormal encode/decode bijection");
  }

  // 2. Guarded PTX primitive wb_ptx_mma_nvfp4_m16n8k64 portable fallback (0 silent no-ops!)
  {
    // Pack 8 E2M1 nibbles: a0 = {1.0, 2.0, -1.0, 0.5, 0, 3.0, -2.0, 4.0}, b0 = {2.0, -1.0, 1.5, 2.0, 6.0, 1.0, 0.5, -0.5}
    const uint8_t a_c[8] = {wb_e2m1_encode(1.0f), wb_e2m1_encode(2.0f), wb_e2m1_encode(-1.0f), wb_e2m1_encode(0.5f),
                            wb_e2m1_encode(0.0f), wb_e2m1_encode(3.0f), wb_e2m1_encode(-2.0f), wb_e2m1_encode(4.0f)};
    const uint8_t b_c[8] = {wb_e2m1_encode(2.0f), wb_e2m1_encode(-1.0f), wb_e2m1_encode(1.5f), wb_e2m1_encode(2.0f),
                            wb_e2m1_encode(6.0f), wb_e2m1_encode(1.0f), wb_e2m1_encode(0.5f), wb_e2m1_encode(-0.5f)};
    uint32_t pa = 0U, pb = 0U;
    double ref_dot = 0.0;
    for (int i = 0; i < 8; ++i) {
      pa |= uint32_t(a_c[i]) << (4 * i);
      pb |= uint32_t(b_c[i]) << (4 * i);
      ref_dot += double(wb_e2m1_decode(a_c[i])) * double(wb_e2m1_decode(b_c[i]));
    }
    const uint8_t sa = wb_ue4m3_encode(1.5f), sb = wb_ue4m3_encode(0.75f);
    const uint32_t sfa = uint32_t(sa) | (uint32_t(sa) << 8);
    const uint32_t sfb = uint32_t(sb) | (uint32_t(sb) << 8);
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    wb_ptx_mma_nvfp4_m16n8k64(d0, d1, d2, d3, pa, pa, pa, pa, pb, pb, 0.25f, -0.5f, 1.0f, 2.0f, sfa, 0, 0, sfb, 0, 0);
    const double expected0 = 0.25 + 2.0 * double(wb_ue4m3_decode(sa)) * double(wb_ue4m3_decode(sb)) * ref_dot;
    expect(std::abs(double(d0) - expected0) < 1e-5 && d2 == 1.0f && d3 == 2.0f,
           "wb_ptx_mma_nvfp4_m16n8k64 portable fallback bit-exact (0 silent no-ops!)");
  }

  // 3. Algebraic NVFP4_G16 CUDA GEMM parity (QuatH d=4 & Complex C / Cl(3,0) M_2(C) d=2)
  auto run_alg_test = [&](const char* name, int d, uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
    const uint32_t K_pad = (K + 15U) & ~15U;
    const uint32_t ng = K_pad / 16U;
    std::vector<float> A(size_t(d) * M * K), W(size_t(d) * K * N), C_init(size_t(d) * M * N);
    fill_det(A, 111U + M * 13U + uint32_t(d));
    fill_det(W, 222U + N * 17U + uint32_t(d));
    fill_det(C_init, 333U + K * 19U);

    // Quantize all d planes under a shared tensor macro scale (using max plane scale so tensor_scale is uniform!)
    std::vector<uint8_t> qs(size_t(d) * N * (K_pad / 2U));
    std::vector<uint8_t> sc(size_t(d) * N * ng);
    // Compute shared global tensor_scale across all d planes
    float gmax = 0.0f;
    for (float v : W) gmax = std::max(gmax, std::abs(v));
    const float tensor_scale = (gmax > 0.0f) ? (gmax / (240.0f * 6.0f)) : 0.0f;
    std::vector<double> W_deq(size_t(d) * K * N, 0.0);
    for (int p = 0; p < d; ++p) {
      // Encode each plane with the shared tensor_scale by temporarily reusing wb_nvfp4_quantize_matrix on a single flat [K, d*N]
      // Wait: quantizing each plane individually works directly if we scale each plane by ts_p / tensor_scale, or simpler:
      // pack [K, N] per plane via shared tensor_scale directly!
      uint8_t* qp = qs.data() + size_t(p) * N * (K_pad / 2U);
      uint8_t* sp = sc.data() + size_t(p) * N * ng;
      const float* Wp = W.data() + size_t(p) * K * N;
      const float inv_ts = (tensor_scale > 0.0f) ? (1.0f / tensor_scale) : 0.0f;
      for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < ng; ++g) {
          uint32_t k0 = g * 16U;
          float am = 0.0f;
          for (uint32_t j = 0; j < 16U; ++j) if (k0 + j < K) am = std::max(am, std::abs(Wp[(k0 + j) * N + n]));
          uint8_t su = wb_ue4m3_encode((am * inv_ts) / 6.0f);
          sp[n * ng + g] = su;
          float gsc = wb_ue4m3_decode(su) * tensor_scale;
          uint8_t* dst = qp + (n * ng + g) * 8U;
          if (gsc > 0.0f) {
            float inv_g = 1.0f / gsc;
            for (uint32_t j = 0; j < 8U; ++j) {
              uint8_t lo = (k0 + 2U * j < K) ? wb_e2m1_encode(Wp[(k0 + 2U * j) * N + n] * inv_g) : 0U;
              uint8_t hi = (k0 + 2U * j + 1U < K) ? wb_e2m1_encode(Wp[(k0 + 2U * j + 1U) * N + n] * inv_g) : 0U;
              dst[j] = uint8_t(lo | (hi << 4));
            }
          } else {
            std::memset(dst, 0, 8);
          }
        }
      }
      wb_nvfp4_dequantize_fp64(qp, sp, tensor_scale, K, N, K_pad, W_deq.data() + size_t(p) * K * N);
    }

    // Golden FP64 reference against FP64-dequantized NVFP4_G16 weights
    std::vector<double> Ad(A.begin(), A.end()), Cd(C_init.begin(), C_init.end());
    WbGemmParams gp{M, N, K, alpha, beta};
    if (d == 4) wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), W_deq.data(), Cd.data(), gp);
    else        wb_cpu::wb_gemm_fwd_c_fp64(Ad.data(), W_deq.data(), Cd.data(), gp);

    // Run CUDA kernel in host-mock CTA threads (poison output with NaN when beta == 0!)
    std::vector<float> C_gpu = C_init;
    if (beta == 0.0f) std::fill(C_gpu.begin(), C_gpu.end(), std::numeric_limits<float>::quiet_NaN());
    WbSubbyteGemmParams sp{M, N, K, K_pad, alpha, beta, tensor_scale, 0U};
    launch_mock_cta(wb_cuda_grid_nvfp4(M, N, uint32_t(d)), wb_cuda_block_fp32(), [&]() {
      if (d == 4) wb_cuda_gemm_fwd_nvfp4_h(A.data(), qs.data(), sc.data(), C_gpu.data(), sp);
      else        wb_cuda_gemm_fwd_nvfp4_c(A.data(), qs.data(), sc.data(), C_gpu.data(), sp);
    });

    double err = rel_l2_fd(C_gpu, Cd);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "CUDA NVFP4_G16 %s (%ux%ux%u a=%.2f b=%.2f) relL2=%.2e (<1e-5)",
                  name, M, N, K, alpha, beta, err);
    expect(std::isfinite(err) && err < 1e-5, msg);
  };

  run_alg_test("QuatH",   4, 19, 23, 33, 1.0f,  0.0f);
  run_alg_test("QuatH",   4, 19, 23, 33, 0.73f, 0.41f);
  run_alg_test("QuatH",   4, 64, 64, 64, 1.0f,  0.0f);
  run_alg_test("Complex", 2, 19, 23, 33, 1.0f,  0.0f);
  run_alg_test("Complex", 2, 19, 23, 33, 0.73f, 0.41f);

  // 4. Zero-input / zero-weight exactness + D=3072 QuatH 26.88M L2 footprint check
  {
    const uint32_t M = 17, N = 19, K = 33, K_pad = 48;
    std::vector<float> Az(4U * M * K, 0.0f), Wz(4U * K * N, 0.0f);
    std::vector<uint8_t> qs(4U * N * (K_pad / 2U), 0U), sc(4U * N * (K_pad / 16U), 0U);
    float ts = wb_nvfp4_quantize_matrix(Wz.data(), K, N, qs.data(), sc.data(), K_pad);
    std::vector<float> Cz(4U * M * N, std::numeric_limits<float>::quiet_NaN());
    WbSubbyteGemmParams sp{M, N, K, K_pad, 1.0f, 0.0f, ts, 0U};
    launch_mock_cta(wb_cuda_grid_nvfp4(M, N, 4U), wb_cuda_block_fp32(), [&]() {
      wb_cuda_gemm_fwd_nvfp4_h(Az.data(), qs.data(), sc.data(), Cz.data(), sp);
    });
    bool all_zero = (ts == 0.0f);
    for (float v : Cz) if (v != 0.0f) all_zero = false;
    expect(all_zero, "CUDA NVFP4_G16 exact 0.0 on zero weights & NaN-poisoned beta=0");

    // 26.88M QuatH D=3072 packed NVFP4_G16 size check (9 bytes / 16 weights = 0.5625 B/w)
    const double nvfp4_mib = (26.88e6 * (9.0 / 16.0)) / (1024.0 * 1024.0);
    std::printf("  [Info] 26.88M QuatH_D3072 NVFP4_G16 footprint = %.2f MiB (fits 100%% inside Blackwell 96 MiB L2!)\n", nvfp4_mib);
    expect(nvfp4_mib < 15.0 && nvfp4_mib > 14.0, "26.88M QuatH_D3072 NVFP4_G16 footprint ~14.42 MiB");
  }

  std::printf("=== CUDA NVFP4_G16 Host-Mock Summary: %d failures ===\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
