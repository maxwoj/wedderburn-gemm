// wedderburn-gemm — Phase 5B C++20 CUDA + cuBLAS Host-Mock Compiler & Functional Verifier
// Compiles the ACTUAL auto-generated `build/gen_cuda/wedderburn_cuda.cuh` AND
// `build/gen_cuda/wedderburn_cuda_cublas.cuh` with `clang++ -std=c++20 -Wall -Wextra -Werror`
// AND executes EVERY generated CUDA kernel (real multi-threaded __shared__ + __syncthreads()
// + 2-stage double-buffered nvcuda::wmma 16x16x16 MMA + exact Column-Major cuBLAS mock
// + On-GPU C4-POLAR PolarNS5!) on macOS CPU against our FP64/FP32 golden oracles!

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
// Portable C++20 CUDA + WMMA + Column-Major cuBLAS Host-Mock Runtime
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

// Exact Column-Major cuBLAS types & cublasGemmStridedBatchedEx host mock
// (strictly Column-Major BLAS convention so our Row-Major transpose wrapper is genuinely tested!)
using cublasHandle_t = void*;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType_t { CUDA_R_16F = 0, CUDA_R_32F = 1 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 0 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT_TENSOR_OP = 0 };

inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda, long long strideA,
    const void* B, cudaDataType_t Btype, int ldb, long long strideB,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount, cublasComputeType_t, cublasGemmAlgo_t) {
  const float a_sc = *static_cast<const float*>(alpha);
  const float b_sc = *static_cast<const float*>(beta);
  auto read_el = [](const void* base, cudaDataType_t ty, size_t idx) -> float {
    if (ty == CUDA_R_16F) return __half2float(static_cast<const __half*>(base)[idx]);
    return static_cast<const float*>(base)[idx];
  };
  (void)Ctype;
  for (int b = 0; b < batchCount; ++b) {
    const size_t offA = size_t(b) * size_t(strideA);
    const size_t offB = size_t(b) * size_t(strideB);
    float* Cb = static_cast<float*>(C) + size_t(b) * size_t(strideC);
    for (int col = 0; col < n; ++col) {
      for (int row = 0; row < m; ++row) {
        double acc = 0.0;
        for (int p = 0; p < k; ++p) {
          size_t idxA = (transa == CUBLAS_OP_N) ? (size_t(p) * size_t(lda) + size_t(row))
                                                : (size_t(row) * size_t(lda) + size_t(p));
          size_t idxB = (transb == CUBLAS_OP_N) ? (size_t(col) * size_t(ldb) + size_t(p))
                                                : (size_t(p) * size_t(ldb) + size_t(col));
          acc += double(read_el(A, Atype, offA + idxA)) * double(read_el(B, Btype, offB + idxB));
        }
        size_t idxC = size_t(col) * size_t(ldc) + size_t(row);
        Cb[idxC] = (b_sc == 0.0f) ? float(a_sc * acc) : float(a_sc * acc + double(b_sc) * double(Cb[idxC]));
      }
    }
  }
  return CUBLAS_STATUS_SUCCESS;
}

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
  if ((threadIdx.x & 31U) == 0U) {
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c)
        ptr[r * ldm + c] = f.data[r * N + c];
  }
}
}  // namespace nvcuda::wmma

// Include the ACTUAL generated CUDA + cuBLAS headers + ABI + FP64 CPU reference!
#include "../build/gen_cuda/wedderburn_abi.h"
#include "../build/gen_cuda/wedderburn_cpu.h"
#include "../build/gen_cuda/wedderburn_cuda.cuh"
#include "../build/gen_cuda/wedderburn_cuda_cublas.cuh"
#include "../src/linalg_fp64.hpp"

namespace {

int g_failures = 0;
void check_gate(bool ok, const std::string& msg) {
  if (!ok) { ++g_failures; std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str()); }
}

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

double rel_l2_f32(const std::vector<float>& got, const std::vector<float>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d = double(got[i]) - double(ref[i]);
    num += d * d;
    den += double(ref[i]) * double(ref[i]);
  }
  return std::sqrt(num) / std::max(1e-12, std::sqrt(den));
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
  std::printf("  wedderburn-gemm — Phase 5B CUDA + cuBLAS C++20 Host-Mock Verification\n");
  std::printf("  Tests 2-stage double-buffered WMMA, cuBLAS plug-in, & On-GPU C4-POLAR PolarNS5!\n");
  std::printf("==================================================================================\n\n");

  const uint32_t M = 37, N = 35, K = 19;
  wb::Rng rng(0x5B00C0DEULL);
  cublasHandle_t fake_cublas = reinterpret_cast<cublasHandle_t>(0x1);

  std::printf("[1] Zero-Dep 2-Stage Double-Buffered WMMA & FP32 Tiled Kernels (wedderburn_cuda.cuh)\n");
  // [1a] Quaternion H: STABLE (FP32 + WMMA FP16) AND Howell-Lafon 8M RM (WMMA + cuBLAS FP32/FP16)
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

    for (int prec = 0; prec < 2; ++prec) {
      bool fp16 = (prec == 1);
      std::vector<float> C(C_ref.size()), dA(dA_ref.size()), dB(dB_ref.size());
      exec_groups(WB_ALGEBRAS[1].groups, WB_ALGEBRAS[1].num_groups, 0, fp16, fp16 ? (const void*)Ah.data() : Af.data(), fp16 ? (const void*)Bh.data() : Bf.data(), C.data(), {M, N, K, 1.0f, 0.0f});
      exec_groups(WB_ALGEBRAS[1].groups, WB_ALGEBRAS[1].num_groups, 1, fp16, fp16 ? (const void*)dCh.data() : dCf.data(), fp16 ? (const void*)Bh.data() : Bf.data(), dA.data(), {M, K, N, 1.0f, 0.0f});
      exec_groups(WB_ALGEBRAS[1].groups, WB_ALGEBRAS[1].num_groups, 2, fp16, fp16 ? (const void*)Ah.data() : Af.data(), fp16 ? (const void*)dCh.data() : dCf.data(), dB.data(), {K, N, M, 1.0f, 0.0f});
      double ef = max_rel(C, C_ref), ea = max_rel(dA, dA_ref), eb = max_rel(dB, dB_ref);
      double tol = fp16 ? 2e-3 : 1e-6;
      bool ok = (ef < tol && ea < tol && eb < tol);
      std::printf("  H STABLE     %-12s | fwd=%.2e dA=%.2e dB=%.2e [%s]\n", fp16 ? "wmma_f16" : "fp32", ef, ea, eb, ok ? "PASS" : "FAIL");
      check_gate(ok, "CUDA mock H STABLE failed");
    }

    // Howell-Lafon 8M RM -> 8M -> RM (2-stage double-buffered WMMA FP16)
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
    std::printf("  H 8M-RM      wmma_db_f16  | fwd=%.2e dA=%.2e dB=%.2e [%s]\n", ef, ea, eb, ok ? "PASS" : "FAIL");
    check_gate(ok, "CUDA mock H 8M-RM double-buffered WMMA failed");

    // Same Howell-Lafon 8M RM via cuBLAS Strided-Batched Plug-In (FP16 + FP32)
    wb_cuda::cublas_batch_gemm(fake_cublas, false, false, true, M, N, K, 1.0f, Uh.data(), Vh.data(), 0.0f, Q.data(), 8U);
    launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() { wb_cuda_minmul_W_to_rm_h_f32(Q.data(), Crm.data(), {M, N, 4U, 1.0f, 0.0f}); });
    wb_cuda::cublas_batch_gemm(fake_cublas, false, true, true, M, K, N, 1.0f, Wh.data(), Vh.data(), 0.0f, Q.data(), 8U);
    launch_elem(wb_cuda_grid_2d(K, M), wb_cuda_block_2d(), [&]() { wb_cuda_minmul_U_to_rm_h_f32(Q.data(), dArm.data(), {M, K, 4U, 1.0f, 0.0f}); });
    wb_cuda::cublas_batch_gemm(fake_cublas, true, false, true, K, N, M, 1.0f, Uh.data(), Wh.data(), 0.0f, Q.data(), 8U);
    launch_elem(wb_cuda_grid_1d(K*N), wb_cuda_block_1d(), [&]() { wb_cuda_recombine_V_h_f32(Q.data(), dB.data(), {K, N, M, 1.0f, 0.0f}); });
    ef = max_rel(Crm, C_ref_rm); ea = max_rel(dArm, dA_ref_rm); eb = max_rel(dB, dB_ref);
    ok = (ef < 2e-3 && ea < 2e-3 && eb < 2e-3);
    std::printf("  H 8M-RM      cublas_f16   | fwd=%.2e dA=%.2e dB=%.2e [%s]\n", ef, ea, eb, ok ? "PASS" : "FAIL");
    check_gate(ok, "cuBLAS mock H 8M-RM FP16 failed");
  }

  // [1b] Cl(3,0) & R[D4] (WMMA + cuBLAS plug-in fwd/dA/dB)
  for (int idx : {2, 3}) {
    const WbAlgDesc& alg = WB_ALGEBRAS[idx];
    const uint32_t d = alg.dim;
    std::vector<double> Ad(size_t(d)*M*K), Bd(size_t(d)*K*N), dCd(size_t(d)*M*N);
    std::vector<float> Af(Ad.size()), Bf(Bd.size()), dCf(dCd.size());
    for (size_t i = 0; i < Ad.size(); ++i)  { Af[i]  = float(rng.uniform(-0.7, 0.7)); Ad[i]  = Af[i]; }
    for (size_t i = 0; i < Bd.size(); ++i)  { Bf[i]  = float(rng.uniform(-0.7, 0.7)); Bd[i]  = Bf[i]; }
    for (size_t i = 0; i < dCd.size(); ++i) { dCf[i] = float(rng.uniform(-0.7, 0.7)); dCd[i] = dCf[i]; }
    std::vector<double> C_ref(size_t(d)*M*N), dA_ref(size_t(d)*M*K), dB_ref(size_t(d)*K*N);
    if (idx == 2) {
      wb_cpu::wb_gemm_fwd_cl30_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
      wb_cpu::wb_gemm_bwd_dA_cl30_fp64(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
      wb_cpu::wb_gemm_bwd_dB_cl30_fp64(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});
    } else {
      wb_cpu::wb_gemm_fwd_d4_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
      wb_cpu::wb_gemm_bwd_dA_d4_fp64(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
      wb_cpu::wb_gemm_bwd_dB_d4_fp64(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});
    }

    std::vector<__half> pA(Af.size()), pB(Bf.size()), pdC(dCf.size());
    std::vector<float> pC(C_ref.size()), pdA(dA_ref.size()), pdB(dB_ref.size());
    std::vector<float> C(C_ref.size()), dA(dA_ref.size()), dB(dB_ref.size());
    auto pack = [&](const float* s, __half* dst, uint32_t R, uint32_t Col) {
      launch_elem(wb_cuda_grid_2d(Col, R), wb_cuda_block_2d(), [&]() {
        if (idx == 2) wb_cuda_wbpack_cl30_f32_to_f16(s, dst, R, Col);
        else          wb_cuda_wbpack_d4_f32_to_f16(s, dst, R, Col);
      });
    };
    auto unpack = [&](const float* s, float* dst, WbGemmParams gp) {
      launch_elem(wb_cuda_grid_2d(gp.N, gp.M), wb_cuda_block_2d(), [&]() {
        if (idx == 2) wb_cuda_wbunpack_cl30_f32(s, dst, gp);
        else          wb_cuda_wbunpack_d4_f32(s, dst, gp);
      });
    };
    pack(Af.data(), pA.data(), M, K); pack(Bf.data(), pB.data(), K, N); pack(dCf.data(), pdC.data(), M, N);

    // WMMA fwd
    exec_groups(alg.groups, alg.num_groups, 0, true, pA.data(), pB.data(), pC.data(), {M, N, K, 1.0f, 0.0f});
    unpack(pC.data(), C.data(), {M, N, K, 1.0f, 0.0f});
    double ef = max_rel(C, C_ref);
    bool ok = (ef < 2e-3);
    std::printf("  %-12s wmma_db_f16  | fwd=%.2e [%s]\n", alg.name, ef, ok ? "PASS" : "FAIL");
    check_gate(ok, std::string("CUDA mock ") + alg.name + " WMMA failed");

    // cuBLAS groups plug-in fwd + bwd_dA + bwd_dB
    wb_cuda::cublas_groups_gemm(fake_cublas, alg.groups, alg.num_groups, 0, true, pA.data(), pB.data(), pC.data(), {M, N, K, 1.0f, 0.0f});
    wb_cuda::cublas_groups_gemm(fake_cublas, alg.groups, alg.num_groups, 1, true, pdC.data(), pB.data(), pdA.data(), {M, K, N, 1.0f, 0.0f});
    wb_cuda::cublas_groups_gemm(fake_cublas, alg.groups, alg.num_groups, 2, true, pA.data(), pdC.data(), pdB.data(), {K, N, M, 1.0f, 0.0f});
    unpack(pC.data(), C.data(), {M, N, K, 1.0f, 0.0f});
    unpack(pdA.data(), dA.data(), {M, K, N, 1.0f, 0.0f});
    unpack(pdB.data(), dB.data(), {K, N, M, 1.0f, 0.0f});
    ef = max_rel(C, C_ref); double ea = max_rel(dA, dA_ref), eb = max_rel(dB, dB_ref);
    ok = (ef < 2e-3 && ea < 2e-3 && eb < 2e-3);
    std::printf("  %-12s cublas_f16   | fwd=%.2e dA=%.2e dB=%.2e [%s]\n", alg.name, ef, ea, eb, ok ? "PASS" : "FAIL");
    check_gate(ok, std::string("cuBLAS mock ") + alg.name + " failed");
  }

  // [1c] Minimal Left Spinor Module Cl(3,0) -> C^2 (WMMA + cuBLAS plug-in)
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
    std::printf("  Cl30->C^2    wmma_f16     | fwd=%.2e [%s]\n", ef, ok ? "PASS" : "FAIL");
    check_gate(ok, "CUDA mock Cl30->C^2 WMMA failed");

    wb_cuda::cublas_complex_gemm(fake_cublas, 0, true, M, Ns*2U, Ks*2U, 1.0f, Xh.data(), Wp.data(), 0.0f, Yc2.data());
    launch_elem(wb_cuda_grid_2d(Ns, M), wb_cuda_block_2d(), [&]() { wb_cuda_c2_to_spinor_rm_f32(Yc2.data(), Yrm.data(), {M, Ns, 4U, 1.0f, 0.0f}); });
    ef = max_rel(Yrm, Yrm_ref); ok = (ef < 2e-3);
    std::printf("  Cl30->C^2    cublas_f16   | fwd=%.2e [%s]\n", ef, ok ? "PASS" : "FAIL");
    check_gate(ok, "cuBLAS mock Cl30->C^2 failed");

    // Phase 6B: CUDA Gauss 3M Spinor (25% fewer FLOPs via cublas_batch_gemm batch=3!)
    std::vector<__half> U3(3*M*(2*Ks)), V3(3*(2*Ks)*(2*Ns));
    std::vector<float> Q3(3*M*(2*Ns));
    launch_elem(wb_cuda_grid_2d(Ks, M), wb_cuda_block_2d(), [&]() { wb_cuda_spinor_rm_to_3m_U_f16(Xrm.data(), U3.data(), {M, Ks, 4U, 1.0f, 0.0f}); });
    launch_elem(wb_cuda_grid_2d(Ns, Ks), wb_cuda_block_2d(), [&]() { wb_cuda_phi_pack_3m_cl30_f32_to_f16(Wf.data(), V3.data(), Ks, Ns); });
    wb_cuda::cublas_batch_gemm(fake_cublas, false, false, true, M, Ns*2U, Ks*2U, 1.0f, U3.data(), V3.data(), 0.0f, Q3.data(), 3U);
    launch_elem(wb_cuda_grid_2d(Ns, M), wb_cuda_block_2d(), [&]() { wb_cuda_spinor_3m_W_to_rm_f32(Q3.data(), Yrm.data(), {M, Ns, 4U, 1.0f, 0.0f}); });
    ef = max_rel(Yrm, Yrm_ref); ok = (ef < 2e-3);
    std::printf("  Cl30->C^2 3M cublas_f16   | fwd=%.2e [%s]\n", ef, ok ? "PASS" : "FAIL");
    check_gate(ok, "cuBLAS mock Cl30->C^2 Gauss 3M failed");
  }

  // [1d] Stage 1B Radical: 3D PGA Cl(3,0,1) (WMMA + cuBLAS plug-in)
  {
    const uint32_t Mp = 17, Np = 19, Kp = 11;
    const WbRadicalAlgDesc& ra = WB_RADICAL_ALGEBRAS[2];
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
    wb_cuda::cublas_groups_gemm(fake_cublas, ra.groups, ra.num_groups, 0, true, a0.data(), b0.data(), c0.data(), {Mp, Np, Kp, 1.0f, 0.0f});
    wb_cuda::cublas_groups_gemm(fake_cublas, ra.groups, ra.num_groups, 0, true, at.data(), b1.data(), c1.data(), {Mp, Np, Kp, 1.0f, 0.0f});
    wb_cuda::cublas_groups_gemm(fake_cublas, ra.groups, ra.num_groups, 0, true, a1.data(), b0.data(), c1.data(), {Mp, Np, Kp, 1.0f, 1.0f});
    launch_elem(wb_cuda_grid_2d(Np, Mp), wb_cuda_block_2d(), [&]() {
      wb_cuda_rad_unpack_pga3d_f32(c0.data(), c1.data(), C.data(), {Mp, Np, Kp, 1.0f, 0.0f});
    });
    double ef = max_rel(C, C_ref);
    bool ok = (ef < 2e-3);
    std::printf("  Cl(3,0,1)    cublas_f16   | fwd=%.2e [%s]\n\n", ef, ok ? "PASS" : "FAIL");
    check_gate(ok, "cuBLAS mock 3D PGA Cl(3,0,1) failed");
  }

  // [2] On-GPU CUDA C4-POLAR PolarNS5 Verification (H 8M-cuBLAS, Cl(3,0), Cl(3,0)->C^2 Spinor!)
  std::printf("[2] On-GPU CUDA C4-POLAR PolarNS5 Verification (Wide Ka<Na AND Tall Ka>Na!)\n");
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const uint32_t shapes[2][2] = {{13, 19}, {19, 13}};
  for (int s = 0; s < 2; ++s) {
    const uint32_t Ka = shapes[s][0], Na = shapes[s][1];
    // [2a] Quaternion H via 8M cuBLAS PolarNS5
    {
      const uint32_t total = 4U * Ka * Na, r = std::min(Ka, Na), rr = 4U * r * r;
      std::vector<float> W(total), U_ref(total), U_got(total);
      for (float& v : W) v = float(rng.uniform(-0.8, 0.8));
      wb_cpu::wb_polar_ns5_h_f32(W.data(), U_ref.data(), Ka, Na);

      std::vector<float> part(256, 0.0f), sum(1, 0.0f);
      const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
      launch_cta(dim3(n_part), dim3(256U), [&]() { wb_cuda_sum_sq_part_f32(W.data(), part.data(), total); });
      launch_cta(dim3(1U), dim3(256U), [&]() { wb_cuda_sum_sq_final_f32(part.data(), sum.data(), n_part); });
      std::vector<float> X(total), Xn(total), A(rr), A2(rr), Mmat(rr);
      const size_t max_e = std::max(size_t(Ka) * Na, size_t(r) * r);
      std::vector<float> U8(8 * max_e), V8(8 * max_e), Q8(8 * max_e);
      launch_elem(wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d(), [&]() {
        wb_cuda_polar_pack_h_f32(W.data(), X.data(), sum.data(), {Ka, Na, 1e-7f});
      });
      auto run_h = [&](int op, const float* inA, const float* inB, float* outC, uint32_t m, uint32_t n, uint32_t k, float a, float b) {
        if (op == 0) {
          launch_elem(wb_cuda_grid_1d(m * k), wb_cuda_block_1d(), [&]() { wb_cuda_soa_to_minmul_U_h_f32(inA, U8.data(), m * k); });
          launch_elem(wb_cuda_grid_1d(k * n), wb_cuda_block_1d(), [&]() { wb_cuda_soa_to_minmul_V_h_f32(inB, V8.data(), k * n); });
          wb_cuda::cublas_batch_gemm(fake_cublas, false, false, false, m, n, k, 1.0f, U8.data(), V8.data(), 0.0f, Q8.data(), 8U);
          launch_elem(wb_cuda_grid_1d(m * n), wb_cuda_block_1d(), [&]() { wb_cuda_recombine_W_h_f32(Q8.data(), outC, {m, n, k, a, b}); });
        } else if (op == 1) {
          launch_elem(wb_cuda_grid_1d(m * k), wb_cuda_block_1d(), [&]() { wb_cuda_soa_to_minmul_W_h_f32(inA, U8.data(), m * k); });
          launch_elem(wb_cuda_grid_1d(n * k), wb_cuda_block_1d(), [&]() { wb_cuda_soa_to_minmul_V_h_f32(inB, V8.data(), n * k); });
          wb_cuda::cublas_batch_gemm(fake_cublas, false, true, false, m, n, k, 1.0f, U8.data(), V8.data(), 0.0f, Q8.data(), 8U);
          launch_elem(wb_cuda_grid_1d(m * n), wb_cuda_block_1d(), [&]() { wb_cuda_recombine_U_h_f32(Q8.data(), outC, {m, n, k, a, b}); });
        } else {
          launch_elem(wb_cuda_grid_1d(k * m), wb_cuda_block_1d(), [&]() { wb_cuda_soa_to_minmul_U_h_f32(inA, U8.data(), k * m); });
          launch_elem(wb_cuda_grid_1d(k * n), wb_cuda_block_1d(), [&]() { wb_cuda_soa_to_minmul_W_h_f32(inB, V8.data(), k * n); });
          wb_cuda::cublas_batch_gemm(fake_cublas, true, false, false, m, n, k, 1.0f, U8.data(), V8.data(), 0.0f, Q8.data(), 8U);
          launch_elem(wb_cuda_grid_1d(m * n), wb_cuda_block_1d(), [&]() { wb_cuda_recombine_V_h_f32(Q8.data(), outC, {m, n, k, a, b}); });
        }
      };
      for (int it = 0; it < 5; ++it) {
        if (Ka <= Na) {
          run_h(1, X.data(), X.data(), A.data(), Ka, Ka, Na, 1.0f, 0.0f);
          run_h(0, A.data(), A.data(), A2.data(), Ka, Ka, Ka, 1.0f, 0.0f);
          launch_elem(wb_cuda_grid_1d(rr), wb_cuda_block_1d(), [&]() { wb_cuda_axpby_f32(A.data(), A2.data(), Mmat.data(), {rr, kB, kC}); });
          Xn = X;
          run_h(0, Mmat.data(), X.data(), Xn.data(), Ka, Na, Ka, 1.0f, kA);
        } else {
          run_h(2, X.data(), X.data(), A.data(), Na, Na, Ka, 1.0f, 0.0f);
          run_h(0, A.data(), A.data(), A2.data(), Na, Na, Na, 1.0f, 0.0f);
          launch_elem(wb_cuda_grid_1d(rr), wb_cuda_block_1d(), [&]() { wb_cuda_axpby_f32(A.data(), A2.data(), Mmat.data(), {rr, kB, kC}); });
          Xn = X;
          run_h(0, X.data(), Mmat.data(), Xn.data(), Ka, Na, Na, 1.0f, kA);
        }
        X.swap(Xn);
      }
      launch_elem(wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d(), [&]() {
        wb_cuda_polar_unpack_h_f32(X.data(), U_got.data(), {Ka, Na, 0U, 1.0f, 0.0f});
      });
      double rl2 = rel_l2_f32(U_got, U_ref);
      bool ok = (rl2 < 1e-5);
      std::printf("  PolarNS5 H (8M)       %2ux%2u | relL2=%.2e [%s]\n", Ka, Na, rl2, ok ? "PASS" : "FAIL");
      check_gate(ok, "CUDA mock PolarNS5 H 8M failed");
    }

    // [2b] Cl(3,0) Regular AND Cl(3,0)->C^2 Spinor PolarNS5 via cuBLAS Complex GEMM
    for (int spinor = 0; spinor < 2; ++spinor) {
      const uint32_t total = 8U * Ka * Na, bK = 2U * Ka, bN = 2U * Na, br = std::min(bK, bN), brr = 2U * br * br;
      std::vector<float> W(total), U_ref(total), U_got(total);
      for (float& v : W) v = float(rng.uniform(-0.7, 0.7));
      if (spinor) wb_cpu::wb_spinor_polar_ns5_cl30_f32(W.data(), U_ref.data(), Ka, Na);
      else        wb_cpu::wb_polar_ns5_cl30_f32(W.data(), U_ref.data(), Ka, Na);

      std::vector<float> part(256, 0.0f), sum(1, 0.0f);
      const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
      launch_cta(dim3(n_part), dim3(256U), [&]() { wb_cuda_sum_sq_part_f32(W.data(), part.data(), total); });
      launch_cta(dim3(1U), dim3(256U), [&]() { wb_cuda_sum_sq_final_f32(part.data(), sum.data(), n_part); });
      std::vector<float> X(total), Xn(total), A(brr), A2(brr), Mmat(brr);
      launch_elem(wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d(), [&]() {
        if (spinor) wb_cuda_spinor_polar_pack_cl30_f32(W.data(), X.data(), sum.data(), {Ka, Na, 1e-7f});
        else        wb_cuda_polar_pack_cl30_f32(W.data(), X.data(), sum.data(), {Ka, Na, 1e-7f});
      });
      for (int it = 0; it < 5; ++it) {
        if (bK <= bN) {
          wb_cuda::cublas_complex_gemm(fake_cublas, 1, false, bK, bK, bN, 1.0f, X.data(), X.data(), 0.0f, A.data());
          wb_cuda::cublas_complex_gemm(fake_cublas, 0, false, bK, bK, bK, 1.0f, A.data(), A.data(), 0.0f, A2.data());
          launch_elem(wb_cuda_grid_1d(brr), wb_cuda_block_1d(), [&]() { wb_cuda_axpby_f32(A.data(), A2.data(), Mmat.data(), {brr, kB, kC}); });
          Xn = X;
          wb_cuda::cublas_complex_gemm(fake_cublas, 0, false, bK, bN, bK, 1.0f, Mmat.data(), X.data(), kA, Xn.data());
        } else {
          wb_cuda::cublas_complex_gemm(fake_cublas, 2, false, bN, bN, bK, 1.0f, X.data(), X.data(), 0.0f, A.data());
          wb_cuda::cublas_complex_gemm(fake_cublas, 0, false, bN, bN, bN, 1.0f, A.data(), A.data(), 0.0f, A2.data());
          launch_elem(wb_cuda_grid_1d(brr), wb_cuda_block_1d(), [&]() { wb_cuda_axpby_f32(A.data(), A2.data(), Mmat.data(), {brr, kB, kC}); });
          Xn = X;
          wb_cuda::cublas_complex_gemm(fake_cublas, 0, false, bK, bN, bN, 1.0f, X.data(), Mmat.data(), kA, Xn.data());
        }
        X.swap(Xn);
      }
      launch_elem(wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d(), [&]() {
        wb_cuda_polar_unpack_cl30_f32(X.data(), U_got.data(), {Ka, Na, 0U, 1.0f, 0.0f});
      });
      double rl2 = rel_l2_f32(U_got, U_ref);
      bool ok = (rl2 < 1e-5);
      std::printf("  PolarNS5 %-12s %2ux%2u | relL2=%.2e [%s]\n",
                  spinor ? "Cl30->C^2" : "Cl(3,0)", Ka, Na, rl2, ok ? "PASS" : "FAIL");
      check_gate(ok, "CUDA mock PolarNS5 Cl(3,0)/Spinor failed");
    }
  }

  std::printf("\n==================================================================================\n");
  if (g_failures == 0) std::printf("  ALL PHASE 5B CUDA + CUBLAS + POLARNS5 HOST-MOCK GATES PASSED (0 warnings, 0 failures)\n");
  else                 std::printf("  FAILED: %d gate failure(s)\n", g_failures);
  std::printf("==================================================================================\n");
  return g_failures == 0 ? 0 : 1;
}
