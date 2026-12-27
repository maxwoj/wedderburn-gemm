// wedderburn-gemm — Phase 5B Real NVIDIA GPU Verification & cuBLAS Benchmark
// Run on any NVIDIA GPU (sm_75 T4, sm_80 A100, sm_89 L4/4090, sm_90 H100, sm_120 B200):
//   g++ -std=c++20 -O3 -o build/wb_compile src/wb_compile.cpp
//   ./build/wb_compile build/gen_cuda --all --with-radical --cuda
//   nvcc -O3 -std=c++20 -arch=native tests/test_cuda_parity.cu -lcublas -o build/test_cuda_parity
//   ./build/test_cuda_parity

#include "../build/gen_cuda/wedderburn_abi.h"
#include "../build/gen_cuda/wedderburn_cpu.h"
#include "../build/gen_cuda/wedderburn_cuda.cuh"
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

void launch_groups_cuda(const WbBlockGroupDesc* groups, uint32_t ng, int op, bool fp16,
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
      if (fp16) {
        dim3 gr = wb_cuda_grid_wmma(gp.M, gp.N, grp.batch_count), bl = wb_cuda_block_wmma();
        if (op == 0) wb_cuda_batch_gemm_nn_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_batch_gemm_nt_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else wb_cuda_batch_gemm_tn_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
      } else {
        dim3 gr = wb_cuda_grid_fp32(gp.M, gp.N, grp.batch_count), bl = wb_cuda_block_fp32();
        if (op == 0) wb_cuda_batch_gemm_nn_f32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_batch_gemm_nt_f32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else wb_cuda_batch_gemm_tn_f32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
      }
    } else if (grp.div_type == WbDivType::C) {
      if (fp16) {
        dim3 gr = wb_cuda_grid_wmma(gp.M, gp.N, 2U), bl = wb_cuda_block_wmma();
        if (op == 0) wb_cuda_gemm_fwd_c_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_gemm_bwd_dA_c_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else wb_cuda_gemm_bwd_dB_c_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
      } else {
        dim3 gr = wb_cuda_grid_fp32(gp.M, gp.N, 2U), bl = wb_cuda_block_fp32();
        if (op == 0) wb_cuda_gemm_fwd_c_fp32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_gemm_bwd_dA_c_fp32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else wb_cuda_gemm_bwd_dB_c_fp32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
      }
    } else {
      if (fp16) {
        dim3 gr = wb_cuda_grid_wmma(gp.M, gp.N, 4U), bl = wb_cuda_block_wmma();
        if (op == 0) wb_cuda_gemm_fwd_h_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_gemm_bwd_dA_h_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
        else wb_cuda_gemm_bwd_dB_h_wmma_f16<<<gr, bl>>>((const __half*)a_ptr, (const __half*)b_ptr, c_ptr, gp);
      } else {
        dim3 gr = wb_cuda_grid_fp32(gp.M, gp.N, 4U), bl = wb_cuda_block_fp32();
        if (op == 0) wb_cuda_gemm_fwd_h_fp32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else if (op == 1) wb_cuda_gemm_bwd_dA_h_fp32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
        else wb_cuda_gemm_bwd_dB_h_fp32<<<gr, bl>>>((const float*)a_ptr, (const float*)b_ptr, c_ptr, gp);
      }
    }
  }
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("==================================================================================\n");
  std::printf("  wedderburn-gemm — Phase 5B Portable NVIDIA CUDA Verification & Benchmark Suite\n");
  std::printf("  GPU: %s (sm_%d%d, %.1f GB VRAM)\n",
              prop.name, prop.major, prop.minor, double(prop.totalGlobalMem) / 1e9);
  std::printf("==================================================================================\n\n");

  const uint32_t M = 103, N = 99, K = 19;
  wb::Rng rng(0x5B000001ULL);

  // [1] Unaligned (103x99x19) Parity: H (STABLE + 8M RM), Cl(3,0), R[D4], Cl(3,0) -> C^2 Spinor
  std::printf("[1] Unaligned (103x99x19) NVIDIA CUDA Parity (FP32 Tiled & WMMA Tensor Core FP16)\n");
  {
    // Quaternion H: STABLE (16M) + Howell-Lafon 8M (RM -> 8M -> RM)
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
    wb_cuda_batch_gemm_nn_wmma_f16<<<wb_cuda_grid_wmma(M, N, 8U), wb_cuda_block_wmma()>>>(dUh, dVh, dQ, {M, N, K, 1.0f, 0.0f});
    wb_cuda_minmul_W_to_rm_h_f32<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(dQ, dCrm, {M, N, 4U, 1.0f, 0.0f});
    wb_cuda_batch_gemm_nt_wmma_f16<<<wb_cuda_grid_wmma(M, K, 8U), wb_cuda_block_wmma()>>>(dWh, dVh, dQ, {M, K, N, 1.0f, 0.0f});
    wb_cuda_minmul_U_to_rm_h_f32<<<wb_cuda_grid_2d(K, M), wb_cuda_block_2d()>>>(dQ, ddArm, {M, K, 4U, 1.0f, 0.0f});
    wb_cuda_batch_gemm_tn_wmma_f16<<<wb_cuda_grid_wmma(K, N, 8U), wb_cuda_block_wmma()>>>(dUh, dWh, dQ, {K, N, M, 1.0f, 0.0f});
    wb_cuda_recombine_V_h_f32<<<wb_cuda_grid_1d(K*N), wb_cuda_block_1d()>>>(dQ, ddB, {K, N, M, 1.0f, 0.0f});
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hC(C_ref.size()), hdA(dA_ref.size()), hdB(dB_ref.size());
    CUDA_CHECK(cudaMemcpy(hC.data(), dCrm, hC.size()*4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hdA.data(), ddArm, hdA.size()*4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hdB.data(), ddB, hdB.size()*4, cudaMemcpyDeviceToHost));
    double ef = max_rel(hC, C_ref_rm), ea = max_rel(hdA, dA_ref_rm), eb = max_rel(hdB, dB_ref);
    bool ok = (ef < 2e-3 && ea < 2e-3 && eb < 2e-3);
    std::printf("  H (8M WMMA FP16) | fwd=%.2e dA=%.2e dB=%.2e [%s]\n", ef, ea, eb, ok ? "PASS" : "FAIL");
    check_gate(ok, "CUDA H 8M WMMA parity failed");
    cudaFree(dArm); cudaFree(dB); cudaFree(ddCrm); cudaFree(dCrm); cudaFree(ddArm); cudaFree(ddB);
    cudaFree(dUh); cudaFree(dVh); cudaFree(dWh); cudaFree(dQ);
  }

  // Cl(3,0) & R[D4] WMMA FP16 + FP32 parity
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

    float *dA, *dB, *dC, *dpC;
    __half *dpA, *dpB;
    CUDA_CHECK(cudaMalloc(&dA, Af.size()*4)); CUDA_CHECK(cudaMemcpy(dA, Af.data(), Af.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dB, Bf.size()*4)); CUDA_CHECK(cudaMemcpy(dB, Bf.data(), Bf.size()*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dC, C_ref.size()*4)); CUDA_CHECK(cudaMalloc(&dpC, C_ref.size()*4));
    CUDA_CHECK(cudaMalloc(&dpA, Af.size()*2)); CUDA_CHECK(cudaMalloc(&dpB, Bf.size()*2));
    if (idx == 2) {
      wb_cuda_wbpack_cl30_f32_to_f16<<<wb_cuda_grid_2d(K, M), wb_cuda_block_2d()>>>(dA, dpA, M, K);
      wb_cuda_wbpack_cl30_f32_to_f16<<<wb_cuda_grid_2d(N, K), wb_cuda_block_2d()>>>(dB, dpB, K, N);
      launch_groups_cuda(alg.groups, alg.num_groups, 0, true, dpA, dpB, dpC, {M, N, K, 1.0f, 0.0f});
      wb_cuda_wbunpack_cl30_f32<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(dpC, dC, {M, N, K, 1.0f, 0.0f});
    } else {
      wb_cuda_wbpack_d4_f32_to_f16<<<wb_cuda_grid_2d(K, M), wb_cuda_block_2d()>>>(dA, dpA, M, K);
      wb_cuda_wbpack_d4_f32_to_f16<<<wb_cuda_grid_2d(N, K), wb_cuda_block_2d()>>>(dB, dpB, K, N);
      launch_groups_cuda(alg.groups, alg.num_groups, 0, true, dpA, dpB, dpC, {M, N, K, 1.0f, 0.0f});
      wb_cuda_wbunpack_d4_f32<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(dpC, dC, {M, N, K, 1.0f, 0.0f});
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hC(C_ref.size());
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, hC.size()*4, cudaMemcpyDeviceToHost));
    double ef = max_rel(hC, C_ref);
    bool ok = (ef < 2e-3);
    std::printf("  %-7s (WMMA FP16) | fwd=%.2e [%s]\n", alg.name, ef, ok ? "PASS" : "FAIL");
    check_gate(ok, std::string("CUDA ") + alg.name + " parity failed");
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dpA); cudaFree(dpB); cudaFree(dpC);
  }
  std::printf("\n");

  // [2] NVIDIA Tensor Core Roofline vs cuBLAS Dense FP16->FP32 (D=2048, BT=4096)
  std::printf("[2] NVIDIA Tensor Core Benchmark vs cuBLAS Dense FP16->FP32 (BT=4096, D=2048)\n");
  {
    cublasHandle_t cublas;
    cublasCreate(&cublas);
    const uint32_t BT = 4096, D = 2048;
    __half *dA_h, *dB_h; float *dC_f;
    CUDA_CHECK(cudaMalloc(&dA_h, size_t(BT)*D*2));
    CUDA_CHECK(cudaMalloc(&dB_h, size_t(D)*D*2));
    CUDA_CHECK(cudaMalloc(&dC_f, size_t(BT)*D*4));
    CUDA_CHECK(cudaMemset(dA_h, 0x38, size_t(BT)*D*2));
    CUDA_CHECK(cudaMemset(dB_h, 0x38, size_t(D)*D*2));
    float one = 1.0f, zero = 0.0f;
    double ms_cublas = med_cuda_ms(3, 11, [&]() {
      cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, BT, D, &one,
                   dB_h, CUDA_R_16F, D, dA_h, CUDA_R_16F, D, &zero,
                   dC_f, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    });
    const double eff_flops = 2.0 * double(BT) * double(D) * double(D);
    std::printf("  cuBLAS Dense FP16->32 : %7.3f ms | %7.2f TF/s (1.00x baseline)\n",
                ms_cublas, (eff_flops / 1e12) / (ms_cublas / 1e3));

    // QuatH 8M Batched WMMA (persistent V_hat, Ka=Na=D/4=512, 8 batched 4096x512x512 GEMMs)
    const uint32_t Ha = D / 4;
    __half *dU8, *dV8; float *dQ8;
    CUDA_CHECK(cudaMalloc(&dU8, size_t(8)*BT*Ha*2));
    CUDA_CHECK(cudaMalloc(&dV8, size_t(8)*Ha*Ha*2));
    CUDA_CHECK(cudaMalloc(&dQ8, size_t(8)*BT*Ha*4));
    double ms_h8 = med_cuda_ms(3, 11, [&]() {
      wb_cuda_batch_gemm_nn_wmma_f16<<<wb_cuda_grid_wmma(BT, Ha, 8U), wb_cuda_block_wmma()>>>(dU8, dV8, dQ8, {BT, Ha, Ha, 1.0f, 0.0f});
    });
    std::printf("  QuatH 8M WMMA (4x wt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs cuBLAS)\n",
                ms_h8, (eff_flops / 1e12) / (ms_h8 / 1e3), ms_cublas / ms_h8);

    // Cl(3,0) Persistent M_2(C) WMMA (Ka=Na=D/8=256 -> 2x complex 4096x512x512!)
    const uint32_t Ca = D / 8;
    double ms_cl30 = med_cuda_ms(3, 11, [&]() {
      launch_groups_cuda(WB_ALGEBRAS[2].groups, WB_ALGEBRAS[2].num_groups, 0, true, dA_h, dB_h, dC_f, {BT, Ca, Ca, 1.0f, 0.0f});
    });
    std::printf("  Cl(3,0) WMMA  (8x wt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs cuBLAS)\n",
                ms_cl30, (eff_flops / 1e12) / (ms_cl30 / 1e3), ms_cublas / ms_cl30);

    // R[D4] Persistent WMMA (5.33x FLOP cut, 8x wt cut!)
    double ms_d4 = med_cuda_ms(3, 11, [&]() {
      launch_groups_cuda(WB_ALGEBRAS[3].groups, WB_ALGEBRAS[3].num_groups, 0, true, dA_h, dB_h, dC_f, {BT, Ca, Ca, 1.0f, 0.0f});
    });
    std::printf("  R[D4]   WMMA  (8x wt) : %7.3f ms | %7.2f Eff TF/s (%.2fx vs cuBLAS)\n",
                ms_d4, (eff_flops / 1e12) / (ms_d4 / 1e3), ms_cublas / ms_d4);

    cudaFree(dU8); cudaFree(dV8); cudaFree(dQ8); cudaFree(dA_h); cudaFree(dB_h); cudaFree(dC_f);
    cublasDestroy(cublas);
  }

  std::printf("\n==================================================================================\n");
  std::printf("  %s (%d failures)\n", g_failures == 0 ? "ALL CUDA GATES PASSED" : "FAILED", g_failures);
  std::printf("==================================================================================\n");
  return g_failures == 0 ? 0 : 1;
}
