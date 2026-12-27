// wedderburn-gemm — Phase 5B C++20 CUDA Host-Mock Compiler & Functional Verifier
// Compiles the ACTUAL auto-generated `build/gen_cuda/wedderburn_cuda.cuh` with
// `clang++ -std=c++20 -Wall -Wextra -Werror` AND executes EVERY generated CUDA kernel
// (including real multi-threaded __shared__ + __syncthreads() + nvcuda::wmma 16x16x16 MMA!)
// on macOS CPU against our FP64 golden oracle to guarantee zero syntax, stride, transpose,
// or unaligned-edge bugs BEFORE running on NVIDIA cloud hardware!

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// Portable C++20 CUDA + WMMA Host-Mock Runtime (for macOS verification!)
// ============================================================================
#define WB_CUDA_HOST_MOCK 1
#define __global__ inline
#define __shared__ static
#define __restrict__

struct dim3 {
  uint32_t x, y, z;
  constexpr dim3(uint32_t xx = 1, uint32_t yy = 1, uint32_t zz = 1) : x(xx), y(yy), z(zz) {}
};
struct uint3_mock { uint32_t x, y, z; };

namespace wb_cu_mock {
inline thread_local uint3_mock tl_blockIdx{0, 0, 0};
inline thread_local uint3_mock tl_threadIdx{0, 0, 0};
inline thread_local uint3_mock tl_blockDim{1, 1, 1};
inline thread_local uint3_mock tl_gridDim{1, 1, 1};
inline std::unique_ptr<std::barrier<>> g_barrier;
}  // namespace wb_cu_mock

#define blockIdx  wb_cu_mock::tl_blockIdx
#define threadIdx wb_cu_mock::tl_threadIdx
#define blockDim  wb_cu_mock::tl_blockDim
#define gridDim   wb_cu_mock::tl_gridDim

inline void __syncthreads() {
  if (wb_cu_mock::g_barrier) wb_cu_mock::g_barrier->arrive_and_wait();
}

// IEEE-754 binary16 (__half) exact software conversion via __fp16 on ARM64/x86 clang
using __half = __fp16;
inline __half __float2half(float f) { return static_cast<__half>(f); }
inline float __half2float(__half h) { return static_cast<float>(h); }

// Exact nvcuda::wmma 16x16x16 FP16->FP32 software emulator (per-warp lane-cooperative!)
namespace nvcuda::wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
enum layout_t { mem_row_major = 0 };

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment {
  T data[M * N];
};

template <int M, int N, int K>
inline void fill_fragment(fragment<accumulator, M, N, K, float>& f, float v) {
  for (int i = 0; i < M * N; ++i) f.data[i] = v;
}

template <class Use, int M, int N, int K>
inline void load_matrix_sync(fragment<Use, M, N, K, __half, row_major>& f, const __half* ptr, int ldm) {
  if ((ldm & 7) != 0) { std::fprintf(stderr, "WMMA FATAL: half ldm=%d not 16B-aligned (%%8)\n", ldm); std::abort(); }
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c)
      f.data[r * N + c] = ptr[r * ldm + c];
}

template <int M, int N, int K>
inline void mma_sync(fragment<accumulator, M, N, K, float>& d,
                     const fragment<matrix_a, M, N, K, __half, row_major>& a,
                     const fragment<matrix_b, M, N, K, __half, row_major>& b,
                     const fragment<accumulator, M, N, K, float>& c) {
  float tmp[M * N];
  for (int r = 0; r < M; ++r) {
    for (int col = 0; col < N; ++col) {
      float acc = c.data[r * N + col];
      for (int k = 0; k < K; ++k) {
        acc += __half2float(a.data[r * K + k]) * __half2float(b.data[k * N + col]);
      }
      tmp[r * N + col] = acc;
    }
  }
  std::memcpy(d.data, tmp, sizeof(tmp));
}

template <int M, int N, int K>
inline void store_matrix_sync(float* ptr, const fragment<accumulator, M, N, K, float>& f, int ldm, layout_t) {
  if ((ldm & 3) != 0) { std::fprintf(stderr, "WMMA FATAL: float ldm=%d not 16B-aligned (%%4)\n", ldm); std::abort(); }
  // Only warp lane 0 writes to avoid benign duplicate stores across the 32 warp lanes
  if ((threadIdx.x & 31U) == 0U) {
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c)
        ptr[r * ldm + c] = f.data[r * N + c];
  }
}
}  // namespace nvcuda::wmma

// Include the ACTUAL generated CUDA header + ABI + FP64 CPU reference!
#include "../build/gen_cuda/wedderburn_abi.h"
#include "../build/gen_cuda/wedderburn_cpu.h"
#include "../build/gen_cuda/wedderburn_cuda.cuh"
#include "../src/linalg_fp64.hpp"

namespace {

int g_failures = 0;
void check_gate(bool ok, const std::string& msg) {
  if (!ok) { ++g_failures; std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str()); }
}

// Launch helper for barrier-free elementwise kernels (pack/unpack/bridges: fast sequential loop!)
template <class Fn>
void launch_elem(dim3 grid, dim3 block, Fn&& fn) {
  wb_cu_mock::g_barrier.reset();
  wb_cu_mock::tl_gridDim = {grid.x, grid.y, grid.z};
  wb_cu_mock::tl_blockDim = {block.x, block.y, block.z};
  for (uint32_t bz = 0; bz < grid.z; ++bz)
    for (uint32_t by = 0; by < grid.y; ++by)
      for (uint32_t bx = 0; bx < grid.x; ++bx) {
        wb_cu_mock::tl_blockIdx = {bx, by, bz};
        for (uint32_t ty = 0; ty < block.y; ++ty)
          for (uint32_t tx = 0; tx < block.x; ++tx) {
            wb_cu_mock::tl_threadIdx = {tx, ty, 0};
            fn();
          }
      }
}

// Launch helper for CTA kernels using __shared__ + __syncthreads() (real C++20 std::barrier!)
template <class Fn>
void launch_cta(dim3 grid, dim3 block, Fn&& fn) {
  const uint32_t nthreads = block.x * block.y * block.z;
  for (uint32_t bz = 0; bz < grid.z; ++bz)
    for (uint32_t by = 0; by < grid.y; ++by)
      for (uint32_t bx = 0; bx < grid.x; ++bx) {
        wb_cu_mock::g_barrier = std::make_unique<std::barrier<>>(ptrdiff_t(nthreads));
        std::vector<std::thread> ts;
        ts.reserve(nthreads);
        for (uint32_t ty = 0; ty < block.y; ++ty) {
          for (uint32_t tx = 0; tx < block.x; ++tx) {
            ts.emplace_back([=, &fn]() {
              wb_cu_mock::tl_gridDim = {grid.x, grid.y, grid.z};
              wb_cu_mock::tl_blockDim = {block.x, block.y, block.z};
              wb_cu_mock::tl_blockIdx = {bx, by, bz};
              wb_cu_mock::tl_threadIdx = {tx, ty, 0};
              fn();
            });
          }
        }
        for (auto& t : ts) t.join();
        wb_cu_mock::g_barrier.reset();
      }
}

double max_rel(const std::vector<float>& got, const std::vector<double>& ref) {
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

std::vector<float> soa_to_rm(const std::vector<float>& soa, int d, int R, int C) {
  std::vector<float> rm(size_t(d) * R * C);
  size_t pl = size_t(R) * C;
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < d; ++i)
      for (int c = 0; c < C; ++c)
        rm[(size_t(r) * d + i) * C + c] = soa[size_t(i) * pl + size_t(r) * C + c];
  return rm;
}
std::vector<double> soa_to_rm_d(const std::vector<double>& soa, int d, int R, int C) {
  std::vector<double> rm(size_t(d) * R * C);
  size_t pl = size_t(R) * C;
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < d; ++i)
      for (int c = 0; c < C; ++c)
        rm[(size_t(r) * d + i) * C + c] = soa[size_t(i) * pl + size_t(r) * C + c];
  return rm;
}

void exec_groups(const WbBlockGroupDesc* groups, uint32_t ng, int op, bool fp16,
                 const void* pA, const void* pB, float* pC, WbGemmParams par) {
  const size_t ein = fp16 ? 2 : 4;
  const size_t eA = size_t(par.M) * par.K, eB = size_t(par.K) * par.N, eC = size_t(par.M) * par.N;
  for (uint32_t g = 0; g < ng; ++g) {
    const auto& grp = groups[g];
    uint32_t n = grp.mat_n;
    WbGemmParams gp{par.M * n, par.N * n, par.K * n, par.alpha, par.beta};
    const char* a_ptr = static_cast<const char*>(pA) + size_t(grp.f_offset) * eA * ein;
    const char* b_ptr = static_cast<const char*>(pB) + size_t(grp.f_offset) * eB * ein;
    float* c_ptr = pC + size_t(grp.f_offset) * eC;
    if (grp.div_type == WbDivType::R) {
      if (fp16) launch_cta(wb_cuda_grid_wmma(gp.M, gp.N, grp.batch_count), wb_cuda_block_wmma(), [&]() {
        if (op == 0) wb_cuda_batch_gemm_nn_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_batch_gemm_nt_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else wb_cuda_batch_gemm_tn_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
      });
      else launch_cta(wb_cuda_grid_fp32(gp.M, gp.N, grp.batch_count), wb_cuda_block_fp32(), [&]() {
        if (op == 0) wb_cuda_batch_gemm_nn_f32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_batch_gemm_nt_f32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else wb_cuda_batch_gemm_tn_f32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
      });
    } else if (grp.div_type == WbDivType::C) {
      if (fp16) launch_cta(wb_cuda_grid_wmma(gp.M, gp.N, 2U), wb_cuda_block_wmma(), [&]() {
        if (op == 0) wb_cuda_gemm_fwd_c_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_gemm_bwd_dA_c_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else wb_cuda_gemm_bwd_dB_c_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
      });
      else launch_cta(wb_cuda_grid_fp32(gp.M, gp.N, 2U), wb_cuda_block_fp32(), [&]() {
        if (op == 0) wb_cuda_gemm_fwd_c_fp32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_gemm_bwd_dA_c_fp32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else wb_cuda_gemm_bwd_dB_c_fp32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
      });
    } else {
      if (fp16) launch_cta(wb_cuda_grid_wmma(gp.M, gp.N, 4U), wb_cuda_block_wmma(), [&]() {
        if (op == 0) wb_cuda_gemm_fwd_h_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_gemm_bwd_dA_h_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else wb_cuda_gemm_bwd_dB_h_wmma_f16((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
      });
      else launch_cta(wb_cuda_grid_fp32(gp.M, gp.N, 4U), wb_cuda_block_fp32(), [&]() {
        if (op == 0) wb_cuda_gemm_fwd_h_fp32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_gemm_bwd_dA_h_fp32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else wb_cuda_gemm_bwd_dB_h_fp32((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
      });
    }
  }
}

}  // namespace

int main() {
  std::printf("==================================================================================\n");
  std::printf("  wedderburn-gemm — Phase 5B CUDA Codegen C++20 Host-Mock Verification\n");
  std::printf("  Executes actual generated wedderburn_cuda.cuh with real __shared__ + WMMA MMA!\n");
  std::printf("==================================================================================\n\n");

  // Unaligned edge-tile dimensions crossing 32x32 and 64x64 tile boundaries!
  const uint32_t M = 37, N = 35, K = 19;
  wb::Rng rng(0x5B00C0DEULL);

  // [1] Quaternion H: STABLE (FP32 + WMMA FP16) AND Howell-Lafon 8M RM (WMMA FP16 + FP32)
  {
    std::vector<double> Ad(4*M*K), Bd(4*K*N), dCd(4*M*N);
    std::vector<float> Af(Ad.size()), Bf(Bd.size()), dCf(dCd.size());
    std::vector<__half> Ah(Ad.size()), Bh(Bd.size()), dCh(dCd.size());
    for (size_t i = 0; i < Ad.size(); ++i)  { Af[i]  = float(rng.uniform(-0.8, 0.8)); Ah[i]  = __float2half(Af[i]);  Ad[i]  = Af[i]; }
    for (size_t i = 0; i < Bd.size(); ++i)  { Bf[i]  = float(rng.uniform(-0.8, 0.8)); Bh[i]  = __float2half(Bf[i]);  Bd[i]  = Bf[i]; }
    for (size_t i = 0; i < dCd.size(); ++i) { dCf[i] = float(rng.uniform(-0.8, 0.8)); dCh[i] = __float2half(dCf[i]); dCd[i] = dCf[i]; }

    std::vector<double> C_ref(4*M*N), dA_ref(4*M*K), dB_ref(4*K*N);
    wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
    wb_cpu::wb_gemm_bwd_dA_h_fp64(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
    wb_cpu::wb_gemm_bwd_dB_h_fp64(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});

    // STABLE FP32 & WMMA FP16
    for (int prec = 0; prec < 2; ++prec) {
      bool fp16 = (prec == 1);
      std::vector<float> C(C_ref.size()), dA(dA_ref.size()), dB(dB_ref.size());
      exec_groups(WB_ALGEBRAS[1].groups, WB_ALGEBRAS[1].num_groups, 0, fp16, fp16 ? (const void*)Ah.data() : Af.data(), fp16 ? (const void*)Bh.data() : Bf.data(), C.data(), {M, N, K, 1.0f, 0.0f});
      exec_groups(WB_ALGEBRAS[1].groups, WB_ALGEBRAS[1].num_groups, 1, fp16, fp16 ? (const void*)dCh.data() : dCf.data(), fp16 ? (const void*)Bh.data() : Bf.data(), dA.data(), {M, K, N, 1.0f, 0.0f});
      exec_groups(WB_ALGEBRAS[1].groups, WB_ALGEBRAS[1].num_groups, 2, fp16, fp16 ? (const void*)Ah.data() : Af.data(), fp16 ? (const void*)dCh.data() : dCf.data(), dB.data(), {K, N, M, 1.0f, 0.0f});
      double ef = max_rel(C, C_ref), ea = max_rel(dA, dA_ref), eb = max_rel(dB, dB_ref);
      double tol = fp16 ? 2e-3 : 1e-6;
      bool ok = (ef < tol && ea < tol && eb < tol);
      std::printf("  H STABLE     %-9s | fwd=%.2e dA=%.2e dB=%.2e [%s]\n", fp16 ? "wmma_f16" : "fp32", ef, ea, eb, ok ? "PASS" : "FAIL");
      check_gate(ok, "CUDA mock H STABLE failed");
    }

    // Howell-Lafon 8M RM -> 8M -> RM (WMMA FP16)
    auto Arm = soa_to_rm(Af, 4, M, K), dCrm = soa_to_rm(dCf, 4, M, N);
    auto C_ref_rm = soa_to_rm_d(C_ref, 4, M, N), dA_ref_rm = soa_to_rm_d(dA_ref, 4, M, K);
    std::vector<__half> Uh(8*M*K), Vh(8*K*N), Wh(8*M*N);
    std::vector<float> Q(8*std::max({M*N, M*K, K*N})), Crm(C_ref.size()), dArm(dA_ref.size()), dB(dB_ref.size());
    launch_elem(wb_cuda_grid_2d(K, M), wb_cuda_block_2d(), [&]() { wb_cuda_rm_to_minmul_U_h_f16(Arm.data(), Uh.data(), {M, K, 4U, 1.0f, 0.0f}); });
    launch_elem(wb_cuda_grid_1d(K*N), wb_cuda_block_1d(), [&]() { wb_cuda_soa_to_minmul_V_h_f32_to_f16(Bf.data(), Vh.data(), K*N); });
    launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() { wb_cuda_rm_to_minmul_W_h_f16(dCrm.data(), Wh.data(), {M, N, 4U, 1.0f, 0.0f}); });
    launch_cta(wb_cuda_grid_wmma(M, N, 8U), wb_cuda_block_wmma(), [&]() { wb_cuda_batch_gemm_nn_wmma_f16(Uh.data(), Vh.data(), Q.data(), {M, N, K, 1.0f, 0.0f}); });
    launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() { wb_cuda_minmul_W_to_rm_h_f32(Q.data(), Crm.data(), {M, N, 4U, 1.0f, 0.0f}); });
    launch_cta(wb_cuda_grid_wmma(M, K, 8U), wb_cuda_block_wmma(), [&]() { wb_cuda_batch_gemm_nt_wmma_f16(Wh.data(), Vh.data(), Q.data(), {M, K, N, 1.0f, 0.0f}); });
    launch_elem(wb_cuda_grid_2d(K, M), wb_cuda_block_2d(), [&]() { wb_cuda_minmul_U_to_rm_h_f32(Q.data(), dArm.data(), {M, K, 4U, 1.0f, 0.0f}); });
    launch_cta(wb_cuda_grid_wmma(K, N, 8U), wb_cuda_block_wmma(), [&]() { wb_cuda_batch_gemm_tn_wmma_f16(Uh.data(), Wh.data(), Q.data(), {K, N, M, 1.0f, 0.0f}); });
    launch_elem(wb_cuda_grid_1d(K*N), wb_cuda_block_1d(), [&]() { wb_cuda_recombine_V_h_f32(Q.data(), dB.data(), {K, N, M, 1.0f, 0.0f}); });
    double ef = max_rel(Crm, C_ref_rm), ea = max_rel(dArm, dA_ref_rm), eb = max_rel(dB, dB_ref);
    bool ok = (ef < 2e-3 && ea < 2e-3 && eb < 2e-3);
    std::printf("  H 8M-RM      wmma_f16  | fwd=%.2e dA=%.2e dB=%.2e [%s]\n", ef, ea, eb, ok ? "PASS" : "FAIL");
    check_gate(ok, "CUDA mock H 8M-RM failed");
  }

  // [2] Cl(3,0) M_2(C) & R[D4] R^4+M_2(R) (WMMA FP16 + FP32)
  for (int idx : {2, 3}) {
    const WbAlgDesc& alg = WB_ALGEBRAS[idx];
    const uint32_t d = alg.dim;
    std::vector<double> Ad(size_t(d)*M*K), Bd(size_t(d)*K*N);
    std::vector<float> Af(Ad.size()), Bf(Bd.size());
    for (size_t i = 0; i < Ad.size(); ++i) { Af[i] = float(rng.uniform(-0.7, 0.7)); Ad[i] = Af[i]; }
    for (size_t i = 0; i < Bd.size(); ++i) { Bf[i] = float(rng.uniform(-0.7, 0.7)); Bd[i] = Bf[i]; }
    std::vector<double> C_ref(size_t(d)*M*N);
    if (idx == 2) wb_cpu::wb_gemm_fwd_cl30_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
    else          wb_cpu::wb_gemm_fwd_d4_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});

    std::vector<__half> pA(Af.size()), pB(Bf.size());
    std::vector<float> pC(C_ref.size()), C(C_ref.size());
    if (idx == 2) {
      launch_elem(wb_cuda_grid_2d(K, M), wb_cuda_block_2d(), [&]() { wb_cuda_wbpack_cl30_f32_to_f16(Af.data(), pA.data(), M, K); });
      launch_elem(wb_cuda_grid_2d(N, K), wb_cuda_block_2d(), [&]() { wb_cuda_wbpack_cl30_f32_to_f16(Bf.data(), pB.data(), K, N); });
      exec_groups(alg.groups, alg.num_groups, 0, true, pA.data(), pB.data(), pC.data(), {M, N, K, 1.0f, 0.0f});
      launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() { wb_cuda_wbunpack_cl30_f32(pC.data(), C.data(), {M, N, K, 1.0f, 0.0f}); });
    } else {
      launch_elem(wb_cuda_grid_2d(K, M), wb_cuda_block_2d(), [&]() { wb_cuda_wbpack_d4_f32_to_f16(Af.data(), pA.data(), M, K); });
      launch_elem(wb_cuda_grid_2d(N, K), wb_cuda_block_2d(), [&]() { wb_cuda_wbpack_d4_f32_to_f16(Bf.data(), pB.data(), K, N); });
      exec_groups(alg.groups, alg.num_groups, 0, true, pA.data(), pB.data(), pC.data(), {M, N, K, 1.0f, 0.0f});
      launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() { wb_cuda_wbunpack_d4_f32(pC.data(), C.data(), {M, N, K, 1.0f, 0.0f}); });
    }
    double ef = max_rel(C, C_ref);
    bool ok = (ef < 2e-3);
    std::printf("  %-12s wmma_f16  | fwd=%.2e [%s]\n", alg.name, ef, ok ? "PASS" : "FAIL");
    check_gate(ok, std::string("CUDA mock ") + alg.name + " failed");
  }

  // [3] Minimal Left Spinor Module Cl(3,0) -> C^2 (RM -> C^2 -> WMMA -> RM)
  {
    const uint32_t Ks = 19, Ns = 17;
    std::vector<double> Xc2(4*M*Ks), Wd(8*Ks*Ns), Yc2_ref(4*M*Ns);
    std::vector<float> Xrm(4*M*Ks), Wf(8*Ks*Ns);
    for (size_t i = 0; i < Xrm.size(); ++i) Xrm[i] = float(rng.uniform(-0.7, 0.7));
    for (size_t i = 0; i < Wf.size(); ++i)  { Wf[i] = float(rng.uniform(-0.7, 0.7)); Wd[i] = Wf[i]; }
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t k = 0; k < Ks; ++k) {
        size_t base = size_t(r)*(4*Ks) + k, pl = size_t(M)*(2*Ks), idx2 = (size_t(r)*Ks + k)*2;
        Xc2[idx2 + 0] = Xrm[base + 0*Ks]; Xc2[idx2 + 1] = Xrm[base + 2*Ks];
        Xc2[pl + idx2 + 0] = Xrm[base + 1*Ks]; Xc2[pl + idx2 + 1] = Xrm[base + 3*Ks];
      }
    wb_cpu::wb_spinor_fwd_cl30_fp64(Xc2.data(), Wd.data(), Yc2_ref.data(), {M, Ns, Ks, 1.0f, 0.0f});
    std::vector<double> Yrm_ref(4*M*Ns);
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t k = 0; k < Ns; ++k) {
        size_t base = size_t(r)*(4*Ns) + k, pl = size_t(M)*(2*Ns), idx2 = (size_t(r)*Ns + k)*2;
        Yrm_ref[base + 0*Ns] = Yc2_ref[idx2 + 0]; Yrm_ref[base + 1*Ns] = Yc2_ref[pl + idx2 + 0];
        Yrm_ref[base + 2*Ns] = Yc2_ref[idx2 + 1]; Yrm_ref[base + 3*Ns] = Yc2_ref[pl + idx2 + 1];
      }
    std::vector<__half> Xh(4*M*Ks), Wp(8*Ks*Ns);
    std::vector<float> Yc2(4*M*Ns), Yrm(4*M*Ns);
    launch_elem(wb_cuda_grid_2d(Ks, M), wb_cuda_block_2d(), [&]() { wb_cuda_spinor_rm_to_c2_f16(Xrm.data(), Xh.data(), {M, Ks, 4U, 1.0f, 0.0f}); });
    launch_elem(wb_cuda_grid_2d(Ns, Ks), wb_cuda_block_2d(), [&]() { wb_cuda_phi_pack_cl30_f32_to_f16(Wf.data(), Wp.data(), Ks, Ns); });
    launch_cta(wb_cuda_grid_wmma(M, Ns*2U, 2U), wb_cuda_block_wmma(), [&]() { wb_cuda_gemm_fwd_c_wmma_f16(Xh.data(), Wp.data(), Yc2.data(), {M, Ns*2U, Ks*2U, 1.0f, 0.0f}); });
    launch_elem(wb_cuda_grid_2d(Ns, M), wb_cuda_block_2d(), [&]() { wb_cuda_c2_to_spinor_rm_f32(Yc2.data(), Yrm.data(), {M, Ns, 4U, 1.0f, 0.0f}); });
    double ef = max_rel(Yrm, Yrm_ref);
    bool ok = (ef < 2e-3);
    std::printf("  Cl30->C^2    wmma_f16  | fwd=%.2e [%s]\n", ef, ok ? "PASS" : "FAIL");
    check_gate(ok, "CUDA mock Cl30->C^2 spinor failed");
  }

  // [4] Stage 1B Radical: 3D PGA Cl(3,0,1) (d=16, 16x wt cut!) on WMMA FP16
  {
    const uint32_t Mp = 17, Np = 19, Kp = 11;
    const WbRadicalAlgDesc& ra = WB_RADICAL_ALGEBRAS[2];  // pga3d
    std::vector<double> Ad(16*Mp*Kp), Bd(16*Kp*Np), C_ref(16*Mp*Np);
    std::vector<__half> Ah(Ad.size()), Bh(Bd.size());
    for (size_t i = 0; i < Ad.size(); ++i) { float v = float(rng.uniform(-0.5, 0.5)); Ah[i] = __float2half(v); Ad[i] = v; }
    for (size_t i = 0; i < Bd.size(); ++i) { float v = float(rng.uniform(-0.5, 0.5)); Bh[i] = __float2half(v); Bd[i] = v; }
    wb_cpu::wb_rad_fwd_pga3d_fp64(Ad.data(), Bd.data(), C_ref.data(), {Mp, Np, Kp, 1.0f, 0.0f});
    std::vector<__half> a0(8*Mp*Kp), a1(8*Mp*Kp), at(8*Mp*Kp), b0(8*Kp*Np), b1(8*Kp*Np);
    std::vector<float> c0(8*Mp*Np), c1(8*Mp*Np), C(16*Mp*Np);
    launch_elem(wb_cuda_grid_2d(Kp, Mp), wb_cuda_block_2d(), [&]() {
      wb_cuda_rad_pack0_pga3d_f16(Ah.data(), a0.data(), Mp, Kp);
      wb_cuda_rad_pack1_pga3d_f16(Ah.data(), a1.data(), Mp, Kp);
      wb_cuda_rad_packT_pga3d_f16(Ah.data(), at.data(), Mp, Kp);
    });
    launch_elem(wb_cuda_grid_2d(Np, Kp), wb_cuda_block_2d(), [&]() {
      wb_cuda_rad_pack0_pga3d_f16(Bh.data(), b0.data(), Kp, Np);
      wb_cuda_rad_pack1_pga3d_f16(Bh.data(), b1.data(), Kp, Np);
    });
    exec_groups(ra.groups, ra.num_groups, 0, true, a0.data(), b0.data(), c0.data(), {Mp, Np, Kp, 1.0f, 0.0f});
    exec_groups(ra.groups, ra.num_groups, 0, true, at.data(), b1.data(), c1.data(), {Mp, Np, Kp, 1.0f, 0.0f});
    exec_groups(ra.groups, ra.num_groups, 0, true, a1.data(), b0.data(), c1.data(), {Mp, Np, Kp, 1.0f, 1.0f});
    launch_elem(wb_cuda_grid_2d(Np, Mp), wb_cuda_block_2d(), [&]() {
      wb_cuda_rad_unpack_pga3d_f32(c0.data(), c1.data(), C.data(), {Mp, Np, Kp, 1.0f, 0.0f});
    });
    double ef = max_rel(C, C_ref);
    bool ok = (ef < 2e-3);
    std::printf("  Cl(3,0,1)    wmma_f16  | fwd=%.2e [%s]\n", ef, ok ? "PASS" : "FAIL");
    check_gate(ok, "CUDA mock 3D PGA Cl(3,0,1) failed");
  }

  std::printf("\n==================================================================================\n");
  if (g_failures == 0) std::printf("  ALL PHASE 5B CUDA HOST-MOCK GATES PASSED (0 warnings, 0 failures)\n");
  else                 std::printf("  FAILED: %d gate failure(s)\n", g_failures);
  std::printf("==================================================================================\n");
  return g_failures == 0 ? 0 : 1;
}
