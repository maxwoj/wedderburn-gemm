// wedderburn-gemm — Phase 5B Real NVIDIA GPU Verification & Benchmark Suite
// Run on any NVIDIA GPU (sm_75 T4, sm_80 A100, sm_89 L4/4090, sm_90 H100, sm_120 B200):
//   ./tools/run_cuda_bench.sh
// (or manually:
//   g++ -std=c++20 -O3 -o build/wb_compile src/wb_compile.cpp
//   ./build/wb_compile build/gen_cuda --all --with-radical --cuda
//   nvcc -O3 -std=c++20 -arch=native tests/test_cuda_parity.cu -lcublas -o build/test_cuda_parity
//   ./build/test_cuda_parity)

#include "../build/gen_cuda/wedderburn_abi.h"
#include "../build/gen_cuda/wedderburn_cpu.h"
#include "../build/gen_cuda/wedderburn_cuda.cuh"
#include "../build/gen_cuda/wedderburn_cuda_cublas.cuh"
#include "../src/linalg_fp64.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CUDA_CHECK(expr) do { \
  cudaError_t _e = (expr); \
  if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    std::exit(1); \
  } \
} while (0)

namespace {

int g_failures = 0;
void check_gate(bool ok, const std::string& msg) {
  if (!ok) { ++g_failures; std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str()); }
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

template <class Fn>
double med_cuda_ms(int warm, int iters, Fn&& fn) {
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  for (int i = 0; i < warm; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> ts; ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(ev0));
    fn();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    ts.push_back(double(ms));
  }
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

void launch_groups_wmma(const WbBlockGroupDesc* groups, uint32_t ng, int op,
                        const void* pA, const void* pB, float* pC, WbGemmParams par) {
  const size_t eA = size_t(par.M) * par.K, eB = size_t(par.K) * par.N, eC = size_t(par.M) * par.N;
  for (uint32_t g = 0; g < ng; ++g) {
    const auto& grp = groups[g];
    uint32_t n = grp.mat_n;
    WbGemmParams gp{par.M * n, par.N * n, par.K * n, par.alpha, par.beta};
    const __half* a_ptr = static_cast<const __half*>(pA) + size_t(grp.f_offset) * eA;
    const __half* b_ptr = static_cast<const __half*>(pB) + size_t(grp.f_offset) * eB;
    float* c_ptr = pC + size_t(grp.f_offset) * eC;
    if (grp.div_type == WbDivType::R) {
      dim3 gr = wb_cuda_grid_wmma(gp.M, gp.N, grp.batch_count), bl = wb_cuda_block_wmma();
      if (op == 0) wb_cuda_batch_gemm_nn_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
      else if (op == 1) wb_cuda_batch_gemm_nt_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
      else wb_cuda_batch_gemm_tn_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
    } else if (grp.div_type == WbDivType::C) {
      dim3 gr = wb_cuda_grid_wmma(gp.M, gp.N, 2U), bl = wb_cuda_block_wmma();
      if (op == 0) wb_cuda_gemm_fwd_c_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
      else if (op == 1) wb_cuda_gemm_bwd_dA_c_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
      else wb_cuda_gemm_bwd_dB_c_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
    } else {
      dim3 gr = wb_cuda_grid_wmma(gp.M, gp.N, 4U), bl = wb_cuda_block_wmma();
      if (op == 0) wb_cuda_gemm_fwd_h_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
      else if (op == 1) wb_cuda_gemm_bwd_dA_h_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
      else wb_cuda_gemm_bwd_dB_h_wmma_f16<<<gr, bl>>>(a_ptr, b_ptr, c_ptr, gp);
    }
  }
}

// Baseline Dense FP32 PolarNS5 via cuBLAS (square D x D) for fair C4-POLAR speedup measurement
void dense_polar_ns5_cublas_f32(cublasHandle_t cublas, const float* d_W, float* d_X, float* d_Xn,
                                float* d_A, float* d_A2, float* d_M, uint32_t D) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const uint32_t n2 = D * D;
  CUDA_CHECK(cudaMemcpyAsync(d_X, d_W, size_t(n2) * 4, cudaMemcpyDeviceToDevice));
  for (int it = 0; it < 5; ++it) {
    wb_cuda::cublas_batch_gemm(cublas, false, true, false, D, D, D, 1.0f, d_X, d_X, 0.0f, d_A, 1U);
    wb_cuda::cublas_batch_gemm(cublas, false, false, false, D, D, D, 1.0f, d_A, d_A, 0.0f, d_A2, 1U);
    wb_cuda_axpby_f32<<<wb_cuda_grid_1d(n2), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {n2, kB, kC});
    CUDA_CHECK(cudaMemcpyAsync(d_Xn, d_X, size_t(n2) * 4, cudaMemcpyDeviceToDevice));
    wb_cuda::cublas_batch_gemm(cublas, false, false, false, D, D, D, 1.0f, d_M, d_X, kA, d_Xn, 1U);
    std::swap(d_X, d_Xn);
  }
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  cublasHandle_t cublas;
  cublasCreate(&cublas);

  std::printf("==================================================================================\n");
  std::printf("  wedderburn-gemm — Phase 5B NVIDIA CUDA + cuBLAS Verification & Benchmark Suite\n");
  std::printf("  GPU: %s (sm_%d%d, %.1f GB VRAM, %d SMs)\n",
              prop.name, prop.major, prop.minor, double(prop.totalGlobalMem) / 1e9, prop.multiProcessorCount);
  std::printf("==================================================================================\n\n");

  const uint32_t M = 103, N = 99, K = 19;
  wb::Rng rng(0x5B000001ULL);

  // ============================================================================
  // [1] Unaligned (103x99x19) Parity: WMMA Double-Buffered & cuBLAS Plug-In
  // ============================================================================
  std::printf("[1] Unaligned (103x99x19) Parity (Double-Buffered WMMA & cuBLAS Plug-In)\n");
  {
    // Quaternion H 8M-RM (fwd, dA, dB)
    std::vector<double> Ad(4*M*K), Bd(4*K*N), dCd(4*M*N);
    std::vector<float> Af(Ad.size()), Bf(Bd.size()), dCf(dCd.size());
    for (size_t i = 0; i < Ad.size(); ++i)  { Af[i]  = float(rng.uniform(-0.8, 0.8)); Ad[i]  = Af[i]; }
    for (size_t i = 0; i < Bd.size(); ++i)  { Bf[i]  = float(rng.uniform(-0.8, 0.8)); Bd[i]  = Bf[i]; }
    for (size_t i = 0; i < dCd.size(); ++i) { dCf[i] = float(rng.uniform(-0.8, 0.8)); dCd[i] = dCf[i]; }
    std::vector<double> C_ref(4*M*N), dA_ref(4*M*K), dB_ref(4*K*N);
    wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
    wb_cpu::wb_gemm_bwd_dA_h_fp64(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
    wb_cpu::wb_gemm_bwd_dB_h_fp64(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});

    auto Arm = soa_to_rm(Af, 4, M, K), dCrm = soa_to_rm(dCf, 4, M, N);
    auto C_ref_rm = soa_to_rm_d(C_ref, 4, M, N), dA_ref_rm = soa_to_rm_d(dA_ref, 4, M, K);
    float *dArm, *dB, *ddCrm, *dCrm, *ddArm, *ddB, *dQ;
    __half *dUh, *dVh, *dWh;
    CUDA_CHECK(cudaMalloc(&dArm, Arm.size()*4)); CUDA_CHECK(cudaMemcpy(dArm, Arm.data(), Arm.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dB, Bf.size()*4));    CUDA_CHECK(cudaMemcpy(dB, Bf.data(), Bf.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&ddCrm, dCrm.size()*4)); CUDA_CHECK(cudaMemcpy(ddCrm, dCrm.data(), dCrm.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dCrm, C_ref.size()*4)); CUDA_CHECK(cudaMalloc(&ddArm, dA_ref.size()*4)); CUDA_CHECK(cudaMalloc(&ddB, dB_ref.size()*4));
    CUDA_CHECK(cudaMalloc(&dUh, 8*M*K*2)); CUDA_CHECK(cudaMalloc(&dVh, 8*K*N*2)); CUDA_CHECK(cudaMalloc(&dWh, 8*M*N*2));
    CUDA_CHECK(cudaMalloc(&dQ, 8*std::max({M*N, M*K, K*N})*4));

    wb_cuda_rm_to_minmul_U_h_f16<<<wb_cuda_grid_2d(K, M), wb_cuda_block_2d()>>>(dArm, dUh, {M, K, 4U, 1.0f, 0.0f});
    wb_cuda_soa_to_minmul_V_h_f32_to_f16<<<wb_cuda_grid_1d(K*N), wb_cuda_block_1d()>>>(dB, dVh, K*N);
    wb_cuda_rm_to_minmul_W_h_f16<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(ddCrm, dWh, {M, N, 4U, 1.0f, 0.0f});

    for (int use_cublas = 0; use_cublas < 2; ++use_cublas) {
      if (!use_cublas) {
        wb_cuda_batch_gemm_nn_wmma_f16<<<wb_cuda_grid_wmma(M, N, 8U), wb_cuda_block_wmma()>>>(dUh, dVh, dQ, {M, N, K, 1.0f, 0.0f});
        wb_cuda_minmul_W_to_rm_h_f32<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(dQ, dCrm, {M, N, 4U, 1.0f, 0.0f});
        wb_cuda_batch_gemm_nt_wmma_f16<<<wb_cuda_grid_wmma(M, K, 8U), wb_cuda_block_wmma()>>>(dWh, dVh, dQ, {M, K, N, 1.0f, 0.0f});
        wb_cuda_minmul_U_to_rm_h_f32<<<wb_cuda_grid_2d(K, M), wb_cuda_block_2d()>>>(dQ, ddArm, {M, K, 4U, 1.0f, 0.0f});
        wb_cuda_batch_gemm_tn_wmma_f16<<<wb_cuda_grid_wmma(K, N, 8U), wb_cuda_block_wmma()>>>(dUh, dWh, dQ, {K, N, M, 1.0f, 0.0f});
        wb_cuda_recombine_V_h_f32<<<wb_cuda_grid_1d(K*N), wb_cuda_block_1d()>>>(dQ, ddB, {K, N, M, 1.0f, 0.0f});
      } else {
        wb_cuda::cublas_batch_gemm(cublas, false, false, true, M, N, K, 1.0f, dUh, dVh, 0.0f, dQ, 8U);
        wb_cuda_minmul_W_to_rm_h_f32<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(dQ, dCrm, {M, N, 4U, 1.0f, 0.0f});
        wb_cuda::cublas_batch_gemm(cublas, false, true, true, M, K, N, 1.0f, dWh, dVh, 0.0f, dQ, 8U);
        wb_cuda_minmul_U_to_rm_h_f32<<<wb_cuda_grid_2d(K, M), wb_cuda_block_2d()>>>(dQ, ddArm, {M, K, 4U, 1.0f, 0.0f});
        wb_cuda::cublas_batch_gemm(cublas, true, false, true, K, N, M, 1.0f, dUh, dWh, 0.0f, dQ, 8U);
        wb_cuda_recombine_V_h_f32<<<wb_cuda_grid_1d(K*N), wb_cuda_block_1d()>>>(dQ, ddB, {K, N, M, 1.0f, 0.0f});
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> hC(C_ref.size()), hdA(dA_ref.size()), hdB(dB_ref.size());
      CUDA_CHECK(cudaMemcpy(hC.data(), dCrm, hC.size()*4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hdA.data(), ddArm, hdA.size()*4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hdB.data(), ddB, hdB.size()*4, cudaMemcpyDeviceToHost));
      double ef = max_rel(hC, C_ref_rm), ea = max_rel(hdA, dA_ref_rm), eb = max_rel(hdB, dB_ref);
      bool ok = (ef < 2e-3 && ea < 2e-3 && eb < 2e-3);
      std::printf("  H 8M-RM   %-11s | fwd=%.2e dA=%.2e dB=%.2e [%s]\n",
                  use_cublas ? "(cuBLAS)" : "(WMMA-DB)", ef, ea, eb, ok ? "PASS" : "FAIL");
      check_gate(ok, "CUDA H 8M parity failed");
    }
    cudaFree(dArm); cudaFree(dB); cudaFree(ddCrm); cudaFree(dCrm); cudaFree(ddArm); cudaFree(ddB);
    cudaFree(dUh); cudaFree(dVh); cudaFree(dWh); cudaFree(dQ);
  }

  // Cl(3,0) & R[D4] (WMMA & cuBLAS)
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

    float *dA, *dB, *dC, *dpC; __half *dpA, *dpB;
    CUDA_CHECK(cudaMalloc(&dA, Af.size()*4)); CUDA_CHECK(cudaMemcpy(dA, Af.data(), Af.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dB, Bf.size()*4)); CUDA_CHECK(cudaMemcpy(dB, Bf.data(), Bf.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dC, C_ref.size()*4)); CUDA_CHECK(cudaMalloc(&dpC, C_ref.size()*4));
    CUDA_CHECK(cudaMalloc(&dpA, Af.size()*2)); CUDA_CHECK(cudaMalloc(&dpB, Bf.size()*2));
    if (idx == 2) {
      wb_cuda_wbpack_cl30_f32_to_f16<<<wb_cuda_grid_2d(K, M), wb_cuda_block_2d()>>>(dA, dpA, M, K);
      wb_cuda_wbpack_cl30_f32_to_f16<<<wb_cuda_grid_2d(N, K), wb_cuda_block_2d()>>>(dB, dpB, K, N);
    } else {
      wb_cuda_wbpack_d4_f32_to_f16<<<wb_cuda_grid_2d(K, M), wb_cuda_block_2d()>>>(dA, dpA, M, K);
      wb_cuda_wbpack_d4_f32_to_f16<<<wb_cuda_grid_2d(N, K), wb_cuda_block_2d()>>>(dB, dpB, K, N);
    }
    for (int use_cublas = 0; use_cublas < 2; ++use_cublas) {
      if (!use_cublas) launch_groups_wmma(alg.groups, alg.num_groups, 0, dpA, dpB, dpC, {M, N, K, 1.0f, 0.0f});
      else             wb_cuda::cublas_groups_gemm(cublas, alg.groups, alg.num_groups, 0, true, dpA, dpB, dpC, {M, N, K, 1.0f, 0.0f});
      if (idx == 2) wb_cuda_wbunpack_cl30_f32<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(dpC, dC, {M, N, K, 1.0f, 0.0f});
      else          wb_cuda_wbunpack_d4_f32<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(dpC, dC, {M, N, K, 1.0f, 0.0f});
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> hC(C_ref.size());
      CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size()*4, cudaMemcpyDeviceToHost));
      double ef = max_rel(hC, C_ref); bool ok = (ef < 2e-3);
      std::printf("  %-9s %-11s | fwd=%.2e [%s]\n", alg.name, use_cublas ? "(cuBLAS)" : "(WMMA-DB)", ef, ok ? "PASS" : "FAIL");
      check_gate(ok, std::string("CUDA ") + alg.name + " parity failed");
    }
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dpA); cudaFree(dpB); cudaFree(dpC);
  }
  std::printf("\n");

  // ============================================================================
  // [2] On-GPU CUDA C4-POLAR PolarNS5 Parity (H 8M, Cl(3,0), Cl(3,0)->C^2 Spinor)
  // ============================================================================
  std::printf("[2] On-GPU CUDA C4-POLAR PolarNS5 Parity (Wide 13x19 & Tall 19x13)\n");
  const uint32_t pshapes[2][2] = {{13, 19}, {19, 13}};
  for (int s = 0; s < 2; ++s) {
    const uint32_t Ka = pshapes[s][0], Na = pshapes[s][1], r = std::min(Ka, Na);
    // H 8M cuBLAS PolarNS5
    {
      const uint32_t total = 4U * Ka * Na, rr = 4U * r * r;
      const size_t max_e = std::max(size_t(Ka)*Na, size_t(r)*r);
      std::vector<float> hW(total), hRef(total), hGot(total);
      for (float& v : hW) v = float(rng.uniform(-0.8, 0.8));
      wb_cpu::wb_polar_ns5_h_f32(hW.data(), hRef.data(), Ka, Na);
      float *dW, *dU, *dX, *dXn, *dA, *dA2, *dM, *dU8, *dV8, *dQ8, *dPart, *dSum;
      CUDA_CHECK(cudaMalloc(&dW, total*4)); CUDA_CHECK(cudaMemcpy(dW, hW.data(), total*4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&dU, total*4)); CUDA_CHECK(cudaMalloc(&dX, total*4)); CUDA_CHECK(cudaMalloc(&dXn, total*4));
      CUDA_CHECK(cudaMalloc(&dA, rr*4)); CUDA_CHECK(cudaMalloc(&dA2, rr*4)); CUDA_CHECK(cudaMalloc(&dM, rr*4));
      CUDA_CHECK(cudaMalloc(&dU8, 8*max_e*4)); CUDA_CHECK(cudaMalloc(&dV8, 8*max_e*4)); CUDA_CHECK(cudaMalloc(&dQ8, 8*max_e*4));
      CUDA_CHECK(cudaMalloc(&dPart, 256*4)); CUDA_CHECK(cudaMalloc(&dSum, 4));
      wb_cuda::polar_ns5_h_cublas_f32(cublas, dW, dU, Ka, Na, dX, dXn, dA, dA2, dM, dU8, dV8, dQ8, dPart, dSum);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hGot.data(), dU, total*4, cudaMemcpyDeviceToHost));
      double rl2 = rel_l2_f32(hGot, hRef); bool ok = (rl2 < 1e-4);
      std::printf("  PolarNS5 H (8M cuBLAS)  %2ux%2u | relL2=%.2e [%s]\n", Ka, Na, rl2, ok ? "PASS" : "FAIL");
      check_gate(ok, "CUDA PolarNS5 H failed");
      cudaFree(dW); cudaFree(dU); cudaFree(dX); cudaFree(dXn); cudaFree(dA); cudaFree(dA2); cudaFree(dM);
      cudaFree(dU8); cudaFree(dV8); cudaFree(dQ8); cudaFree(dPart); cudaFree(dSum);
    }
    // Cl(3,0) Regular & Spinor C^2 PolarNS5
    for (int spinor = 0; spinor < 2; ++spinor) {
      const uint32_t total = 8U * Ka * Na, br = 2U * r, brr = 2U * br * br;
      std::vector<float> hW(total), hRef(total), hGot(total);
      for (float& v : hW) v = float(rng.uniform(-0.7, 0.7));
      if (spinor) wb_cpu::wb_spinor_polar_ns5_cl30_f32(hW.data(), hRef.data(), Ka, Na);
      else        wb_cpu::wb_polar_ns5_cl30_f32(hW.data(), hRef.data(), Ka, Na);
      float *dW, *dU, *dX, *dXn, *dA, *dA2, *dM, *dPart, *dSum;
      CUDA_CHECK(cudaMalloc(&dW, total*4)); CUDA_CHECK(cudaMemcpy(dW, hW.data(), total*4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&dU, total*4)); CUDA_CHECK(cudaMalloc(&dX, total*4)); CUDA_CHECK(cudaMalloc(&dXn, total*4));
      CUDA_CHECK(cudaMalloc(&dA, brr*4)); CUDA_CHECK(cudaMalloc(&dA2, brr*4)); CUDA_CHECK(cudaMalloc(&dM, brr*4));
      CUDA_CHECK(cudaMalloc(&dPart, 256*4)); CUDA_CHECK(cudaMalloc(&dSum, 4));
      wb_cuda::polar_ns5_cl30_cublas_f32(cublas, dW, dU, Ka, Na, spinor != 0, dX, dXn, dA, dA2, dM, dPart, dSum);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hGot.data(), dU, total*4, cudaMemcpyDeviceToHost));
      double rl2 = rel_l2_f32(hGot, hRef); bool ok = (rl2 < 1e-4);
      std::printf("  PolarNS5 %-14s %2ux%2u | relL2=%.2e [%s]\n",
                  spinor ? "Cl30->C^2" : "Cl(3,0)", Ka, Na, rl2, ok ? "PASS" : "FAIL");
      check_gate(ok, "CUDA PolarNS5 Cl(3,0)/Spinor failed");
      cudaFree(dW); cudaFree(dU); cudaFree(dX); cudaFree(dXn); cudaFree(dA); cudaFree(dA2); cudaFree(dM);
      cudaFree(dPart); cudaFree(dSum);
    }
  }
  std::printf("\n");

  // ============================================================================
  // [3] NVIDIA Tensor Core Roofline (BT=4096, D=2048): Dense vs WMMA-DB vs cuBLAS Plug-In
  // ============================================================================
  std::printf("[3] NVIDIA Tensor Core Roofline (BT=4096, D=2048, persistent weights)\n");
  {
    const uint32_t BT = 4096, D = 2048;
    const double eff_flops = 2.0 * double(BT) * double(D) * double(D);
    __half *dA_h, *dB_h; float *dC_f;
    CUDA_CHECK(cudaMalloc(&dA_h, size_t(BT)*D*2));
    CUDA_CHECK(cudaMalloc(&dB_h, size_t(D)*D*2));
    CUDA_CHECK(cudaMalloc(&dC_f, size_t(BT)*D*4));
    CUDA_CHECK(cudaMemset(dA_h, 0x38, size_t(BT)*D*2));
    CUDA_CHECK(cudaMemset(dB_h, 0x38, size_t(D)*D*2));

    double ms_dense = med_cuda_ms(3, 11, [&]() {
      wb_cuda::cublas_batch_gemm(cublas, false, false, true, BT, D, D, 1.0f, dA_h, dB_h, 0.0f, dC_f, 1U);
    });
    std::printf("  cuBLAS Dense FP16->32   : %7.3f ms | %7.2f TF/s     (1.00x baseline)\n",
                ms_dense, (eff_flops / 1e12) / (ms_dense / 1e3));

    // QuatH 8M (Ka=Na=D/4=512)
    const uint32_t Ha = D / 4;
    __half *dU8, *dV8; float *dQ8;
    CUDA_CHECK(cudaMalloc(&dU8, size_t(8)*BT*Ha*2));
    CUDA_CHECK(cudaMalloc(&dV8, size_t(8)*Ha*Ha*2));
    CUDA_CHECK(cudaMalloc(&dQ8, size_t(8)*BT*Ha*4));
    double ms_h_wmma = med_cuda_ms(3, 11, [&]() {
      wb_cuda_batch_gemm_nn_wmma_f16<<<wb_cuda_grid_wmma(BT, Ha, 8U), wb_cuda_block_wmma()>>>(dU8, dV8, dQ8, {BT, Ha, Ha, 1.0f, 0.0f});
    });
    double ms_h_cublas = med_cuda_ms(3, 11, [&]() {
      wb_cuda::cublas_batch_gemm(cublas, false, false, true, BT, Ha, Ha, 1.0f, dU8, dV8, 0.0f, dQ8, 8U);
    });
    std::printf("  QuatH 8M WMMA-DB (4xwt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs Dense)\n",
                ms_h_wmma, (eff_flops / 1e12) / (ms_h_wmma / 1e3), ms_dense / ms_h_wmma);
    std::printf("  QuatH 8M cuBLAS  (4xwt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs Dense)\n",
                ms_h_cublas, (eff_flops / 1e12) / (ms_h_cublas / 1e3), ms_dense / ms_h_cublas);

    // Cl(3,0) (Ka=Na=D/8=256)
    const uint32_t Ca = D / 8;
    double ms_cl_cublas = med_cuda_ms(3, 11, [&]() {
      wb_cuda::cublas_groups_gemm(cublas, WB_ALGEBRAS[2].groups, WB_ALGEBRAS[2].num_groups, 0, true, dA_h, dB_h, dC_f, {BT, Ca, Ca, 1.0f, 0.0f});
    });
    std::printf("  Cl(3,0)  cuBLAS  (8xwt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs Dense)\n",
                ms_cl_cublas, (eff_flops / 1e12) / (ms_cl_cublas / 1e3), ms_dense / ms_cl_cublas);

    // R[D4] (Ka=Na=D/8=256, 5.33x FLOP cut!)
    double ms_d4_cublas = med_cuda_ms(3, 11, [&]() {
      wb_cuda::cublas_groups_gemm(cublas, WB_ALGEBRAS[3].groups, WB_ALGEBRAS[3].num_groups, 0, true, dA_h, dB_h, dC_f, {BT, Ca, Ca, 1.0f, 0.0f});
    });
    std::printf("  R[D4]    cuBLAS  (8xwt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs Dense)\n",
                ms_d4_cublas, (eff_flops / 1e12) / (ms_d4_cublas / 1e3), ms_dense / ms_d4_cublas);

    // Cl(3,0) -> C^2 Minimal Spinor Module (D=2048 => Ks=Ns=512 => complex 4096x1024x1024, 2x wt cut)
    double ms_sp_cublas = med_cuda_ms(3, 11, [&]() {
      wb_cuda::cublas_complex_gemm(cublas, 0, true, BT, D/2, D/2, 1.0f, dA_h, dB_h, 0.0f, dC_f);
    });
    std::printf("  Cl30->C2 cuBLAS  (2xwt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs Dense)\n",
                ms_sp_cublas, (eff_flops / 1e12) / (ms_sp_cublas / 1e3), ms_dense / ms_sp_cublas);

    // 3D PGA Cl(3,0,1) (Ka=Na=D/16=128, 3 calls to M_2(C), 16x wt cut!)
    const uint32_t Pa = D / 16;
    const WbRadicalAlgDesc& pga = WB_RADICAL_ALGEBRAS[2];
    double ms_pga_cublas = med_cuda_ms(3, 11, [&]() {
      wb_cuda::cublas_groups_gemm(cublas, pga.groups, pga.num_groups, 0, true, dA_h, dB_h, dC_f, {BT, Pa, Pa, 1.0f, 0.0f});
      wb_cuda::cublas_groups_gemm(cublas, pga.groups, pga.num_groups, 0, true, dA_h, dB_h, dC_f, {BT, Pa, Pa, 1.0f, 0.0f});
      wb_cuda::cublas_groups_gemm(cublas, pga.groups, pga.num_groups, 0, true, dA_h, dB_h, dC_f, {BT, Pa, Pa, 1.0f, 1.0f});
    });
    std::printf("  3D PGA   cuBLAS (16xwt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs Dense)\n\n",
                ms_pga_cublas, (eff_flops / 1e12) / (ms_pga_cublas / 1e3), ms_dense / ms_pga_cublas);

    cudaFree(dU8); cudaFree(dV8); cudaFree(dQ8); cudaFree(dA_h); cudaFree(dB_h); cudaFree(dC_f);
  }

  // ============================================================================
  // [4] On-GPU C4-POLAR PolarNS5 Speedup (CirnoMars Wide Widths vs Dense PolarNS5)
  // ============================================================================
  std::printf("[4] On-GPU C4-POLAR PolarNS5 Speedup (Algebraic vs Dense FP32 cuBLAS)\n");
  {
    auto bench_polar_pair = [&](const char* label, uint32_t D, int mode) {
      float *dW, *dU, *dX, *dXn, *dA, *dA2, *dM, *dPart, *dSum;
      const size_t n2 = size_t(D) * D;
      CUDA_CHECK(cudaMalloc(&dW, n2*4)); CUDA_CHECK(cudaMalloc(&dU, n2*4));
      CUDA_CHECK(cudaMalloc(&dX, n2*4)); CUDA_CHECK(cudaMalloc(&dXn, n2*4));
      CUDA_CHECK(cudaMalloc(&dA, n2*4)); CUDA_CHECK(cudaMalloc(&dA2, n2*4)); CUDA_CHECK(cudaMalloc(&dM, n2*4));
      CUDA_CHECK(cudaMalloc(&dPart, 256*4)); CUDA_CHECK(cudaMalloc(&dSum, 4));
      CUDA_CHECK(cudaMemset(dW, 0x3c, n2*4));
      double ms_dense = med_cuda_ms(2, 7, [&]() {
        dense_polar_ns5_cublas_f32(cublas, dW, dX, dXn, dA, dA2, dM, D);
      });
      double ms_alg = 0.0;
      if (mode == 0) {  // H (Ka=Na=D/4)
        const uint32_t Ha = D / 4;
        float *dU8, *dV8, *dQ8;
        CUDA_CHECK(cudaMalloc(&dU8, size_t(8)*Ha*Ha*4));
        CUDA_CHECK(cudaMalloc(&dV8, size_t(8)*Ha*Ha*4));
        CUDA_CHECK(cudaMalloc(&dQ8, size_t(8)*Ha*Ha*4));
        ms_alg = med_cuda_ms(2, 7, [&]() {
          wb_cuda::polar_ns5_h_cublas_f32(cublas, dW, dU, Ha, Ha, dX, dXn, dA, dA2, dM, dU8, dV8, dQ8, dPart, dSum);
        });
        cudaFree(dU8); cudaFree(dV8); cudaFree(dQ8);
      } else {  // Cl(3,0) (mode==1: Ka=D/8) or Spinor C^2 (mode==2: Ks=D/4)
        const uint32_t Ka = (mode == 1) ? (D / 8) : (D / 4);
        ms_alg = med_cuda_ms(2, 7, [&]() {
          wb_cuda::polar_ns5_cl30_cublas_f32(cublas, dW, dU, Ka, Ka, mode == 2, dX, dXn, dA, dA2, dM, dPart, dSum);
        });
      }
      std::printf("  %-18s (D=%4u) | Dense=%7.3f ms vs Alg=%7.3f ms (%.2fx faster!)\n",
                  label, D, ms_dense, ms_alg, ms_dense / ms_alg);
      cudaFree(dW); cudaFree(dU); cudaFree(dX); cudaFree(dXn); cudaFree(dA); cudaFree(dA2); cudaFree(dM);
      cudaFree(dPart); cudaFree(dSum);
    };
    bench_polar_pair("QuatH_D2496 (4x)", 2496, 0);
    bench_polar_pair("Cl30_D2688  (8x)", 2688, 1);
    bench_polar_pair("Spinor_D1824(2x)", 1824, 2);
  }
  std::printf("\n");

  // ============================================================================
  // [5] CirnoMars V3_spinD1_haar K=4 Tick End-to-End F+B Benchmark (BT=4096, 8 projs)
  // ============================================================================
  std::printf("[5] CirnoMars K=4 Tick End-to-End F+B (BT=4096, 8 projs/tick, incl. RM bridges!)\n");
  {
    const uint32_t BT = 4096;
    // QuatH_D2496 (Ka=624) vs Dense_D2496
    {
      const uint32_t D = 2496, Ha = D / 4;
      float *dX, *dY, *dQ8, *ddW;
      __half *dX_h, *dW_h, *dU8, *dV8, *dW8;
      CUDA_CHECK(cudaMalloc(&dX, size_t(BT)*D*4)); CUDA_CHECK(cudaMalloc(&dY, size_t(BT)*D*4));
      CUDA_CHECK(cudaMalloc(&dX_h, size_t(BT)*D*2)); CUDA_CHECK(cudaMalloc(&dW_h, size_t(D)*D*2));
      CUDA_CHECK(cudaMalloc(&dU8, size_t(8)*BT*Ha*2)); CUDA_CHECK(cudaMalloc(&dV8, size_t(8)*Ha*Ha*2));
      CUDA_CHECK(cudaMalloc(&dW8, size_t(8)*BT*Ha*2)); CUDA_CHECK(cudaMalloc(&dQ8, size_t(8)*BT*Ha*4));
      CUDA_CHECK(cudaMalloc(&ddW, size_t(D)*D*4));
      double ms_dense = med_cuda_ms(2, 5, [&]() {
        for (int p = 0; p < 8 * 4; ++p) {
          wb_cuda_cast_f32_to_f16<<<wb_cuda_grid_1d(BT*D), wb_cuda_block_1d()>>>(dX, dX_h, BT*D);
          wb_cuda::cublas_batch_gemm(cublas, false, false, true, BT, D, D, 1.0f, dX_h, dW_h, 0.0f, dY, 1U);
          wb_cuda_cast_f32_to_f16<<<wb_cuda_grid_1d(BT*D), wb_cuda_block_1d()>>>(dY, dX_h, BT*D);
          wb_cuda::cublas_batch_gemm(cublas, false, true, true, BT, D, D, 1.0f, dX_h, dW_h, 0.0f, dX, 1U);
          wb_cuda::cublas_batch_gemm(cublas, true, false, true, D, D, BT, 1.0f, dX_h, dX_h, 1.0f, ddW, 1U);
        }
      });
      double ms_h8 = med_cuda_ms(2, 5, [&]() {
        for (int p = 0; p < 8; ++p)
          wb_cuda_soa_to_minmul_V_h_f32_to_f16<<<wb_cuda_grid_1d(Ha*Ha), wb_cuda_block_1d()>>>(ddW, dV8, Ha*Ha);
        for (int p = 0; p < 8 * 4; ++p) {
          wb_cuda_rm_to_minmul_U_h_f16<<<wb_cuda_grid_2d(Ha, BT), wb_cuda_block_2d()>>>(dX, dU8, {BT, Ha, 4U, 1.0f, 0.0f});
          wb_cuda::cublas_batch_gemm(cublas, false, false, true, BT, Ha, Ha, 1.0f, dU8, dV8, 0.0f, dQ8, 8U);
          wb_cuda_minmul_W_to_rm_h_f32<<<wb_cuda_grid_2d(Ha, BT), wb_cuda_block_2d()>>>(dQ8, dY, {BT, Ha, 4U, 1.0f, 0.0f});
          wb_cuda_rm_to_minmul_W_h_f16<<<wb_cuda_grid_2d(Ha, BT), wb_cuda_block_2d()>>>(dY, dW8, {BT, Ha, 4U, 1.0f, 0.0f});
          wb_cuda::cublas_batch_gemm(cublas, false, true, true, BT, Ha, Ha, 1.0f, dW8, dV8, 0.0f, dQ8, 8U);
          wb_cuda_minmul_U_to_rm_h_f32<<<wb_cuda_grid_2d(Ha, BT), wb_cuda_block_2d()>>>(dQ8, dX, {BT, Ha, 4U, 1.0f, 0.0f});
          wb_cuda::cublas_batch_gemm(cublas, true, false, true, Ha, Ha, BT, 1.0f, dU8, dW8, 0.0f, dQ8, 8U);
          wb_cuda_recombine_V_h_f32<<<wb_cuda_grid_1d(Ha*Ha), wb_cuda_block_1d()>>>(dQ8, ddW, {Ha, Ha, BT, 1.0f, 1.0f});
        }
      });
      std::printf("  QuatH_D2496  K=4 F+B | Dense=%7.2f ms vs Alg=%7.2f ms (%.2fx vs Dense, 4x wt cut)\n",
                  ms_dense, ms_h8, ms_dense / ms_h8);
      cudaFree(dX); cudaFree(dY); cudaFree(dX_h); cudaFree(dW_h); cudaFree(dU8); cudaFree(dV8);
      cudaFree(dW8); cudaFree(dQ8); cudaFree(ddW);
    }
    // Spinor_D1824 (Ks=456) vs Dense_D1824
    {
      const uint32_t D = 1824, Ks = D / 4;
      float *dX, *dY, *dYc2, *ddW, *ddWp;
      __half *dX_h, *dW_h, *dXc2, *dWp;
      CUDA_CHECK(cudaMalloc(&dX, size_t(BT)*D*4)); CUDA_CHECK(cudaMalloc(&dY, size_t(BT)*D*4));
      CUDA_CHECK(cudaMalloc(&dX_h, size_t(BT)*D*2)); CUDA_CHECK(cudaMalloc(&dW_h, size_t(D)*D*2));
      CUDA_CHECK(cudaMalloc(&dXc2, size_t(BT)*D*2)); CUDA_CHECK(cudaMalloc(&dWp, size_t(8)*Ks*Ks*2));
      CUDA_CHECK(cudaMalloc(&dYc2, size_t(BT)*D*4)); CUDA_CHECK(cudaMalloc(&ddW, size_t(D)*D*4));
      CUDA_CHECK(cudaMalloc(&ddWp, size_t(8)*Ks*Ks*4));
      double ms_dense = med_cuda_ms(2, 5, [&]() {
        for (int p = 0; p < 8 * 4; ++p) {
          wb_cuda_cast_f32_to_f16<<<wb_cuda_grid_1d(BT*D), wb_cuda_block_1d()>>>(dX, dX_h, BT*D);
          wb_cuda::cublas_batch_gemm(cublas, false, false, true, BT, D, D, 1.0f, dX_h, dW_h, 0.0f, dY, 1U);
          wb_cuda_cast_f32_to_f16<<<wb_cuda_grid_1d(BT*D), wb_cuda_block_1d()>>>(dY, dX_h, BT*D);
          wb_cuda::cublas_batch_gemm(cublas, false, true, true, BT, D, D, 1.0f, dX_h, dW_h, 0.0f, dX, 1U);
          wb_cuda::cublas_batch_gemm(cublas, true, false, true, D, D, BT, 1.0f, dX_h, dX_h, 1.0f, ddW, 1U);
        }
      });
      double ms_sp = med_cuda_ms(2, 5, [&]() {
        for (int p = 0; p < 8; ++p)
          wb_cuda_phi_pack_cl30_f32_to_f16<<<wb_cuda_grid_2d(Ks, Ks), wb_cuda_block_2d()>>>(ddW, dWp, Ks, Ks);
        for (int p = 0; p < 8 * 4; ++p) {
          wb_cuda_spinor_rm_to_c2_f16<<<wb_cuda_grid_2d(Ks, BT), wb_cuda_block_2d()>>>(dX, dXc2, {BT, Ks, 4U, 1.0f, 0.0f});
          wb_cuda::cublas_complex_gemm(cublas, 0, true, BT, 2*Ks, 2*Ks, 1.0f, dXc2, dWp, 0.0f, dYc2);
          wb_cuda_c2_to_spinor_rm_f32<<<wb_cuda_grid_2d(Ks, BT), wb_cuda_block_2d()>>>(dYc2, dY, {BT, Ks, 4U, 1.0f, 0.0f});
          wb_cuda_spinor_rm_to_c2_f16<<<wb_cuda_grid_2d(Ks, BT), wb_cuda_block_2d()>>>(dY, dX_h, {BT, Ks, 4U, 1.0f, 0.0f});
          wb_cuda::cublas_complex_gemm(cublas, 1, true, BT, 2*Ks, 2*Ks, 1.0f, dX_h, dWp, 0.0f, dYc2);
          wb_cuda_c2_to_spinor_rm_f32<<<wb_cuda_grid_2d(Ks, BT), wb_cuda_block_2d()>>>(dYc2, dX, {BT, Ks, 4U, 1.0f, 0.0f});
          wb_cuda::cublas_complex_gemm(cublas, 2, true, 2*Ks, 2*Ks, BT, 1.0f, dXc2, dX_h, 0.0f, ddWp);
          wb_cuda_wbunpack_cl30_f32<<<wb_cuda_grid_2d(Ks, Ks), wb_cuda_block_2d()>>>(ddWp, ddW, {Ks, Ks, BT, 1.0f, 1.0f});
        }
      });
      std::printf("  Spinor_D1824 K=4 F+B | Dense=%7.2f ms vs Alg=%7.2f ms (%.2fx vs Dense, 2x wt cut)\n",
                  ms_dense, ms_sp, ms_dense / ms_sp);
      cudaFree(dX); cudaFree(dY); cudaFree(dX_h); cudaFree(dW_h); cudaFree(dXc2); cudaFree(dWp);
      cudaFree(dYc2); cudaFree(ddW); cudaFree(ddWp);
    }
  }

  cublasDestroy(cublas);
  std::printf("\n==================================================================================\n");
  std::printf("  %s (%d failures)\n", g_failures == 0 ? "ALL NVIDIA CUDA GATES PASSED" : "FAILED", g_failures);
  std::printf("==================================================================================\n");
  return g_failures == 0 ? 0 : 1;
}
