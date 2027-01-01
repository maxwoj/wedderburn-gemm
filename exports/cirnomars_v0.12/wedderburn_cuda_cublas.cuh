#pragma once
// ============================================================================
// wedderburn-gemm — Optional cuBLAS Strided-Batched Plug-In & GPU C4-POLAR
// Contract Version: v0.5-cuda (link with -lcublas on NVIDIA sm_70..sm_120)
// Plugs cublasGemmStridedBatchedEx directly behind wedderburn_cuda.cuh!
// ============================================================================

#include "wedderburn_cuda.cuh"
#if !defined(WB_CUDA_HOST_MOCK)
#include <cublas_v2.h>
#endif
#include <algorithm>

namespace wb_cuda {

// Row-Major Strided-Batched GEMM via cuBLAS Column-Major transpose trick:
//   C_rm[b, M, N] = alpha * opA(A_rm[b]) * opB(B_rm[b]) + beta * C_rm[b, M, N]
//   <=> C_cm^T[N, M] = alpha * opB(B_cm^T) * opA(A_cm^T) + beta * C_cm^T[N, M]
inline cublasStatus_t cublas_batch_gemm(
    cublasHandle_t handle, bool transA, bool transB, bool fp16,
    uint32_t M, uint32_t N, uint32_t K, float alpha,
    const void* A, const void* B, float beta, float* C, uint32_t batch) {
  const cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int ldA = transA ? int(M) : int(K);
  const int ldB = transB ? int(K) : int(N);
  const long long stA = (long long)M * (long long)K;
  const long long stB = (long long)K * (long long)N;
  const long long stC = (long long)M * (long long)N;
  const cudaDataType_t in_ty = fp16 ? CUDA_R_16F : CUDA_R_32F;
  return cublasGemmStridedBatchedEx(
      handle, opB, opA, int(N), int(M), int(K),
      &alpha, B, in_ty, ldB, stB, A, in_ty, ldA, stA,
      &beta, C, CUDA_R_32F, int(N), stC, int(batch),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// Phase 11 (v0.11): Native BF16 Strided-Batched GEMM via cuBLAS (sm_80..sm_120a B200, max 3.4e38!)
#if WB_HAS_CUDA_BF16
inline cublasStatus_t cublas_batch_gemm_bf16(
    cublasHandle_t handle, bool transA, bool transB,
    uint32_t M, uint32_t N, uint32_t K, float alpha,
    const __nv_bfloat16* A, const __nv_bfloat16* B, float beta, float* C, uint32_t batch) {
  const cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int ldA = transA ? int(M) : int(K);
  const int ldB = transB ? int(K) : int(N);
  const long long stA = (long long)M * (long long)K;
  const long long stB = (long long)K * (long long)N;
  const long long stC = (long long)M * (long long)N;
  return cublasGemmStridedBatchedEx(
      handle, opB, opA, int(N), int(M), int(K),
      &alpha, B, CUDA_R_16BF, ldB, stB, A, CUDA_R_16BF, ldA, stA,
      &beta, C, CUDA_R_32F, int(N), stC, int(batch),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
#endif

// Exact 4M Complex GEMM via cuBLAS (op: 0=fwd NN, 1=bwd_dA NT [conj B], 2=bwd_dB TN [conj A])
inline void cublas_complex_gemm(cublasHandle_t handle, int op, bool fp16,
                                uint32_t M, uint32_t N, uint32_t K,
                                float alpha, const void* A, const void* B, float beta, float* C) {
  const size_t ein = fp16 ? 2 : 4;
  const size_t sA = size_t(M) * K * ein, sB = size_t(K) * N * ein, sC = size_t(M) * N;
  const char* A0 = (const char*)A; const char* A1 = A0 + sA;
  const char* B0 = (const char*)B; const char* B1 = B0 + sB;
  float* C0 = C; float* C1 = C + sC;
  const bool tA = (op == 2), tB = (op == 1);
  if (op == 0) {
    // (A0 + i A1)(B0 + i B1) = (A0 B0 - A1 B1) + i(A0 B1 + A1 B0)
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B0, beta, C0, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K, -alpha, A1, B1, 1.0f, C0, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B1, beta, C1, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A1, B0, 1.0f, C1, 1U);
  } else if (op == 1) {
    // dC * B^H = (A0 B0^T + A1 B1^T) + i(A1 B0^T - A0 B1^T)
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B0, beta, C0, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A1, B1, 1.0f, C0, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A1, B0, beta, C1, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K, -alpha, A0, B1, 1.0f, C1, 1U);
  } else {
    // A^H * dC = (A0^T B0 + A1^T B1) + i(A0^T B1 - A1^T B0)
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B0, beta, C0, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A1, B1, 1.0f, C0, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B1, beta, C1, 1U);
    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K, -alpha, A1, B0, 1.0f, C1, 1U);
  }
}

// Generic Maehara-Murota Wedderburn Block-Group Dispatcher via cuBLAS Tensor Cores!
// Works for R[D4], Cl(3,0), Cl(3,0)->C^2, Dual, 2D/3D PGA, and any custom .wb algebra!
inline void cublas_groups_gemm(cublasHandle_t handle,
                               const WbBlockGroupDesc* groups, uint32_t ng,
                               int op, bool fp16, const void* pA, const void* pB,
                               float* pC, WbGemmParams par) {
  const size_t ein = fp16 ? 2 : 4;
  const size_t eA = size_t(par.M) * par.K, eB = size_t(par.K) * par.N, eC = size_t(par.M) * par.N;
  const bool tA = (op == 2), tB = (op == 1);
  for (uint32_t g = 0; g < ng; ++g) {
    const auto& grp = groups[g];
    const uint32_t n = grp.mat_n;
    const char* a_ptr = (const char*)pA + size_t(grp.f_offset) * eA * ein;
    const char* b_ptr = (const char*)pB + size_t(grp.f_offset) * eB * ein;
    float* c_ptr = pC + size_t(grp.f_offset) * eC;
    if (grp.div_type == WbDivType::R) {
      cublas_batch_gemm(handle, tA, tB, fp16, par.M * n, par.N * n, par.K * n,
                        par.alpha, a_ptr, b_ptr, par.beta, c_ptr, grp.batch_count);
    } else if (grp.div_type == WbDivType::C) {
      cublas_complex_gemm(handle, op, fp16, par.M * n, par.N * n, par.K * n,
                          par.alpha, a_ptr, b_ptr, par.beta, c_ptr);
    }
  }
}

#if !defined(WB_CUDA_HOST_MOCK)
// Zero-CPU-Sync On-GPU CUDA C4-POLAR PolarNS5 for Quaternion H (exact FP32 via cuBLAS 8M or FP16)
// Workspace sizes (floats): X/Xn [4*Ka*Na], A/A2/M [4*r*r], U8/V8 [8*max(Ka*Na, r*r)], Q8 [8*max(Ka*Na, r*r)],
//   tmp_part [256], tmp_sum [1] (where r = min(Ka, Na)).
inline void polar_ns5_h_cublas_f32(cublasHandle_t handle, const float* d_W, float* d_U,
                                   uint32_t Ka, uint32_t Na,
                                   float* d_X, float* d_Xn, float* d_A, float* d_A2, float* d_M,
                                   float* d_U8, float* d_V8, float* d_Q8,
                                   float* d_part, float* d_sum, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const uint32_t total = 4U * Ka * Na;
  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);
  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);
  wb_cuda_polar_pack_h_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_W, d_X, d_sum, {Ka, Na, eps_ns});
  const uint32_t r = std::min(Ka, Na), rr = 4U * r * r;
  auto run_h = [&](int op, const float* inA, const float* inB, float* outC, uint32_t m, uint32_t n, uint32_t k, float a, float b) {
    if (handle != nullptr && d_U8 != nullptr && d_V8 != nullptr && d_Q8 != nullptr) {
      // 2x fewer FLOPs via exact Howell-Lafon 8M FP32 on cuBLAS Strided-Batched!
      if (op == 0) {
        wb_cuda_soa_to_minmul_U_h_f32<<<wb_cuda_grid_1d(m * k), wb_cuda_block_1d()>>>(inA, d_U8, m * k);
        wb_cuda_soa_to_minmul_V_h_f32<<<wb_cuda_grid_1d(k * n), wb_cuda_block_1d()>>>(inB, d_V8, k * n);
        cublas_batch_gemm(handle, false, false, false, m, n, k, 1.0f, d_U8, d_V8, 0.0f, d_Q8, 8U);
        wb_cuda_recombine_W_h_f32<<<wb_cuda_grid_1d(m * n), wb_cuda_block_1d()>>>(d_Q8, outC, {m, n, k, a, b});
      } else if (op == 1) {
        wb_cuda_soa_to_minmul_W_h_f32<<<wb_cuda_grid_1d(m * k), wb_cuda_block_1d()>>>(inA, d_U8, m * k);
        wb_cuda_soa_to_minmul_V_h_f32<<<wb_cuda_grid_1d(n * k), wb_cuda_block_1d()>>>(inB, d_V8, n * k);
        cublas_batch_gemm(handle, false, true, false, m, n, k, 1.0f, d_U8, d_V8, 0.0f, d_Q8, 8U);
        wb_cuda_recombine_U_h_f32<<<wb_cuda_grid_1d(m * n), wb_cuda_block_1d()>>>(d_Q8, outC, {m, n, k, a, b});
      } else {
        wb_cuda_soa_to_minmul_U_h_f32<<<wb_cuda_grid_1d(k * m), wb_cuda_block_1d()>>>(inA, d_U8, k * m);
        wb_cuda_soa_to_minmul_W_h_f32<<<wb_cuda_grid_1d(k * n), wb_cuda_block_1d()>>>(inB, d_V8, k * n);
        cublas_batch_gemm(handle, true, false, false, m, n, k, 1.0f, d_U8, d_V8, 0.0f, d_Q8, 8U);
        wb_cuda_recombine_V_h_f32<<<wb_cuda_grid_1d(m * n), wb_cuda_block_1d()>>>(d_Q8, outC, {m, n, k, a, b});
      }
    } else if (op == 0) {
      wb_cuda_gemm_fwd_h_fp32<<<wb_cuda_grid_fp32(m, n, 4U), wb_cuda_block_fp32()>>>(inA, inB, outC, {m, n, k, a, b});
    } else if (op == 1) {
      wb_cuda_gemm_bwd_dA_h_fp32<<<wb_cuda_grid_fp32(m, n, 4U), wb_cuda_block_fp32()>>>(inA, inB, outC, {m, n, k, a, b});
    } else {
      wb_cuda_gemm_bwd_dB_h_fp32<<<wb_cuda_grid_fp32(m, n, 4U), wb_cuda_block_fp32()>>>(inA, inB, outC, {m, n, k, a, b});
    }
  };
  for (int it = 0; it < 5; ++it) {
    if (Ka <= Na) {
      run_h(1, d_X, d_X, d_A, Ka, Ka, Na, 1.0f, 0.0f);
      run_h(0, d_A, d_A, d_A2, Ka, Ka, Ka, 1.0f, 0.0f);
      wb_cuda_axpby_f32<<<wb_cuda_grid_1d(rr), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {rr, kB, kC});
      cudaMemcpyAsync(d_Xn, d_X, size_t(total) * 4, cudaMemcpyDeviceToDevice);
      run_h(0, d_M, d_X, d_Xn, Ka, Na, Ka, 1.0f, kA);
    } else {
      run_h(2, d_X, d_X, d_A, Na, Na, Ka, 1.0f, 0.0f);
      run_h(0, d_A, d_A, d_A2, Na, Na, Na, 1.0f, 0.0f);
      wb_cuda_axpby_f32<<<wb_cuda_grid_1d(rr), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {rr, kB, kC});
      cudaMemcpyAsync(d_Xn, d_X, size_t(total) * 4, cudaMemcpyDeviceToDevice);
      run_h(0, d_X, d_M, d_Xn, Ka, Na, Na, 1.0f, kA);
    }
    std::swap(d_X, d_Xn);
  }
  wb_cuda_polar_unpack_h_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_X, d_U, {Ka, Na, 0U, 1.0f, 0.0f});
}

// Zero-CPU-Sync On-GPU CUDA C4-POLAR PolarNS5 for Cl(3,0) (regular OR minimal spinor module!) via cuBLAS!
inline void polar_ns5_cl30_cublas_f32(cublasHandle_t handle, const float* d_W, float* d_U,
                                      uint32_t Ka, uint32_t Na, bool spinor_module,
                                      float* d_X, float* d_Xn, float* d_A, float* d_A2, float* d_M,
                                      float* d_part, float* d_sum, float eps_ns = 1e-7f) {
  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
  const uint32_t total = 8U * Ka * Na;
  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);
  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);
  if (spinor_module)
    wb_cuda_spinor_polar_pack_cl30_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_W, d_X, d_sum, {Ka, Na, eps_ns});
  else
    wb_cuda_polar_pack_cl30_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_W, d_X, d_sum, {Ka, Na, eps_ns});
  const uint32_t bK = 2U * Ka, bN = 2U * Na, br = std::min(bK, bN), brr = 2U * br * br;
  for (int it = 0; it < 5; ++it) {
    if (bK <= bN) {
      cublas_complex_gemm(handle, 1, false, bK, bK, bN, 1.0f, d_X, d_X, 0.0f, d_A);
      cublas_complex_gemm(handle, 0, false, bK, bK, bK, 1.0f, d_A, d_A, 0.0f, d_A2);
      wb_cuda_axpby_f32<<<wb_cuda_grid_1d(brr), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {brr, kB, kC});
      cudaMemcpyAsync(d_Xn, d_X, size_t(total) * 4, cudaMemcpyDeviceToDevice);
      cublas_complex_gemm(handle, 0, false, bK, bN, bK, 1.0f, d_M, d_X, kA, d_Xn);
    } else {
      cublas_complex_gemm(handle, 2, false, bN, bN, bK, 1.0f, d_X, d_X, 0.0f, d_A);
      cublas_complex_gemm(handle, 0, false, bN, bN, bN, 1.0f, d_A, d_A, 0.0f, d_A2);
      wb_cuda_axpby_f32<<<wb_cuda_grid_1d(brr), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {brr, kB, kC});
      cudaMemcpyAsync(d_Xn, d_X, size_t(total) * 4, cudaMemcpyDeviceToDevice);
      cublas_complex_gemm(handle, 0, false, bK, bN, bN, 1.0f, d_X, d_M, kA, d_Xn);
    }
    std::swap(d_X, d_Xn);
  }
  wb_cuda_polar_unpack_cl30_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_X, d_U, {Ka, Na, 0U, 1.0f, 0.0f});
}

// Phase 8 (v0.8) + Phase 11 (v0.11): Zero-CPU-Sync On-GPU CUDA Polar Express (F-PE5 / AOL+PE4) + diag_shift Driver
inline void polar_express_h_wmma_f16(const float* d_W, float* d_U, uint32_t Ka, uint32_t Na,
                                     int polar_mode, int iters, bool aol_precond,
                                     float* d_X0_f, __half* d_X0_h, float* d_X1_f, __half* d_X1_h,
                                     float* d_A_f, __half* d_A_h, __half* d_B_h,
                                     float* d_s_aol, float* d_part, float* d_sum,
                                     float safety = 1.01f, float diag_shift = 0.0f) {
  const uint32_t total = 4U * Ka * Na, tall = (Ka > Na) ? 1U : 0U, G = tall ? Na : Ka, K_g = tall ? Ka : Na;
  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);
  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);
  wb_cuda_polar_init_h_f32_f16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(
      d_W, d_sum, d_X0_f, d_X0_h, {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});
  bool have_A = false;
  if (aol_precond) {
    wb_cuda_herk_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
        d_X0_h, d_A_f, d_A_h, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, diag_shift});
    wb_cuda_polar_aol_scales_h_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(
        d_A_f, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});
    wb_cuda_polar_aol_apply_a_h_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(
        d_A_f, d_A_h, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});
    wb_cuda_polar_aol_apply_x_h_f32_f16<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(
        d_X0_f, d_X0_h, d_s_aol, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});
    have_A = true;
  }
  float* xf_cur = d_X0_f; __half* xh_cur = d_X0_h;
  float* xf_nxt = d_X1_f; __half* xh_nxt = d_X1_h;
  for (int it = 0; it < iters; ++it) {
    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);
    if (!have_A) {
      wb_cuda_herk_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
          xh_cur, d_A_f, d_A_h, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, (it == 0) ? diag_shift : 0.0f});
    }
    have_A = false;
    wb_cuda_polar_b_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
        d_A_h, d_A_f, nullptr, d_B_h, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});
    wb_cuda_polar_x_h_wmma_f16<<<wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma()>>>(
        d_B_h, xh_cur, xf_cur, xf_nxt, xh_nxt, {Ka, Na, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});
    std::swap(xf_cur, xf_nxt); std::swap(xh_cur, xh_nxt);
  }
  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);
}

// Phase 11 (v0.11): Native BF16 Zero-CPU-Sync On-GPU CUDA Polar Express (F-PE5 / AOL+PE4) + diag_shift Driver (sm_80..sm_120a)
inline void polar_express_h_wmma_bf16(const float* d_W, float* d_U, uint32_t Ka, uint32_t Na,
                                      int polar_mode, int iters, bool aol_precond,
                                      float* d_X0_f, __nv_bfloat16* d_X0_bf, float* d_X1_f, __nv_bfloat16* d_X1_bf,
                                      float* d_A_f, __nv_bfloat16* d_A_bf, __nv_bfloat16* d_B_bf,
                                      float* d_s_aol, float* d_part, float* d_sum,
                                      float safety = 1.01f, float diag_shift = 0.0f) {
  const uint32_t total = 4U * Ka * Na, tall = (Ka > Na) ? 1U : 0U, G = tall ? Na : Ka, K_g = tall ? Ka : Na;
  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);
  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);
  wb_cuda_polar_init_h_f32_bf16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(
      d_W, d_sum, d_X0_f, d_X0_bf, {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});
  bool have_A = false;
  if (aol_precond) {
    wb_cuda_herk_h_wmma_bf16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
        d_X0_bf, d_A_f, d_A_bf, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, diag_shift});
    wb_cuda_polar_aol_scales_h_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(
        d_A_f, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});
    wb_cuda_polar_aol_apply_a_h_f32_bf16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(
        d_A_f, d_A_bf, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});
    wb_cuda_polar_aol_apply_x_h_f32_bf16<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(
        d_X0_f, d_X0_bf, d_s_aol, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});
    have_A = true;
  }
  float* xf_cur = d_X0_f; __nv_bfloat16* xbf_cur = d_X0_bf;
  float* xf_nxt = d_X1_f; __nv_bfloat16* xbf_nxt = d_X1_bf;
  for (int it = 0; it < iters; ++it) {
    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);
    if (!have_A) {
      wb_cuda_herk_h_wmma_bf16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
          xbf_cur, d_A_f, d_A_bf, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, (it == 0) ? diag_shift : 0.0f});
    }
    have_A = false;
    wb_cuda_polar_b_h_wmma_bf16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
        d_A_bf, d_A_f, nullptr, d_B_bf, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});
    wb_cuda_polar_x_h_wmma_bf16<<<wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma()>>>(
        d_B_bf, xbf_cur, xf_cur, xf_nxt, xbf_nxt, {Ka, Na, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});
    std::swap(xf_cur, xf_nxt); std::swap(xbf_cur, xbf_nxt);
  }
  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);
}

// Phase 12 (v0.12): Zero-CPU-Sync On-GPU CUDA Real Dense SYRK Standard Polar Driver (Square m==n)
inline void polar_standard_r_wmma_f16(const float* d_W, float* d_U, uint32_t M, uint32_t N,
                                      int polar_mode, int iters, bool aol_precond,
                                      float* d_X0_f, __half* d_X0_h, float* d_X1_f, __half* d_X1_h,
                                      float* d_A_f, __half* d_A_h, __half* d_B_h,
                                      float* d_s_aol, float* d_part, float* d_sum,
                                      float safety = 1.0f, float diag_shift = 0.0f) {
  const uint32_t total = M * N, tall = (M > N) ? 1U : 0U, G = tall ? N : M, K_g = tall ? M : N;
  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);
  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);
  wb_cuda_polar_init_r_f32_f16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(
      d_W, d_sum, d_X0_f, d_X0_h, {M, N, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});
  bool have_A = false;
  if (aol_precond) {
    const float aol_s = (safety > 1.0f) ? safety : 1.01f;
    wb_cuda_syrk_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
        d_X0_h, d_A_f, d_A_h, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, diag_shift});
    wb_cuda_polar_aol_scales_r_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(
        d_A_f, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
    wb_cuda_polar_aol_apply_a_r_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(
        d_A_f, d_A_h, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
    wb_cuda_polar_aol_apply_x_r_f32_f16<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(
        d_X0_f, d_X0_h, d_s_aol, {M, N, G, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
    have_A = true;
  }
  float* xf_cur = d_X0_f; __half* xh_cur = d_X0_h;
  float* xf_nxt = d_X1_f; __half* xh_nxt = d_X1_h;
  for (int it = 0; it < iters; ++it) {
    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);
    if (!have_A) {
      wb_cuda_syrk_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
          xh_cur, d_A_f, d_A_h, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, (it == 0) ? diag_shift : 0.0f});
    }
    have_A = false;
    wb_cuda_polar_b_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
        d_A_h, d_A_f, nullptr, d_B_h, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});
    wb_cuda_polar_x_r_wmma_f16<<<wb_cuda_grid_wmma(M, N, 1U), wb_cuda_block_wmma()>>>(
        d_B_h, xh_cur, xf_cur, xf_nxt, xh_nxt, {M, N, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});
    std::swap(xf_cur, xf_nxt); std::swap(xh_cur, xh_nxt);
  }
  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);
}

// Phase 12 (v0.12): Zero-CPU-Sync On-GPU CUDA Gram Newton-Schulz Driver (Rectangular alpha > 1)
// Supports d=1 (Real SYRK) & d=4 (QuatH HERK), midpoint restart reset_mask=(1U<<2), and AOL R_0 reuse!
inline void polar_gram_h_wmma_f16(const float* d_W, float* d_U, uint32_t Ka, uint32_t Na,
                                  int polar_mode, int iters, bool aol_precond,
                                  uint32_t reset_mask,
                                  float* d_X0_f, __half* d_X0_h, float* d_X1_f, __half* d_X1_h,
                                  float* d_R0_f, __half* d_R0_h, float* d_R1_f, __half* d_R1_h,
                                  float* d_Z_f,  __half* d_Z_h,  float* d_Q0_f, __half* d_Q0_h,
                                  float* d_Q1_f, __half* d_Q1_h,
                                  float* d_s_aol, float* d_part, float* d_sum,
                                  float safety = 1.0f, float diag_shift = 0.0f) {
  const uint32_t total = 4U * Ka * Na, tall = (Ka > Na) ? 1U : 0U, G = tall ? Na : Ka, K_g = tall ? Ka : Na;
  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);
  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);
  wb_cuda_polar_init_h_f32_f16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(
      d_W, d_sum, d_X0_f, d_X0_h, {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});
  float* xf_cur = d_X0_f; __half* xh_cur = d_X0_h;
  float* xf_nxt = d_X1_f; __half* xh_nxt = d_X1_h;
  float* rf_cur = d_R0_f; __half* rh_cur = d_R0_h;
  float* rf_tmp = d_R1_f; __half* rh_tmp = d_R1_h;
  float* qf_cur = d_Q0_f; __half* qh_cur = d_Q0_h;
  float* qf_nxt = d_Q1_f; __half* qh_nxt = d_Q1_h;
  wb_cuda_herk_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
      xh_cur, rf_cur, rh_cur, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, diag_shift});
  if (aol_precond) {
    const float aol_s = (safety > 1.0f) ? safety : 1.01f;
    wb_cuda_polar_aol_scales_h_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(
        rf_cur, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
    wb_cuda_polar_aol_apply_a_h_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(
        rf_cur, rh_cur, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
    wb_cuda_polar_aol_apply_x_h_f32_f16<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(
        xf_cur, xh_cur, d_s_aol, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
  }
  bool q_is_eye = true;
  for (int it = 0; it < iters; ++it) {
    const bool do_reset = (it > 0) && (it < 31) && ((reset_mask & (1U << it)) != 0U);
    if (do_reset && !q_is_eye) {
      wb_cuda_polar_x_h_wmma_f16<<<wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma()>>>(
          qh_cur, xh_cur, xf_cur, xf_nxt, xh_nxt, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
      std::swap(xf_cur, xf_nxt); std::swap(xh_cur, xh_nxt);
      wb_cuda_herk_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
          xh_cur, rf_cur, rh_cur, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
      q_is_eye = true;
    }
    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);
    wb_cuda_polar_sym_mm_add_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
        rh_cur, rh_cur, rf_cur, d_Z_f, d_Z_h, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.0f, 0.0f});
    if (q_is_eye) {
      wb_cuda_polar_add_eye_h_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(
          d_Z_f, qf_cur, qh_cur, {G, G, G, tall, float(tr.a), 0.0f, 0.0f, 1.0f, 0.0f});
      q_is_eye = false;
    } else {
      wb_cuda_polar_sym_mm_add_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
          qh_cur, d_Z_h, qf_cur, qf_nxt, qh_nxt, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});
      std::swap(qf_cur, qf_nxt); std::swap(qh_cur, qh_nxt);
    }
    const bool next_is_reset = (it + 1 < iters) && ((it + 1) < 31) && ((reset_mask & (1U << (it + 1))) != 0U);
    if (it < iters - 1 && !next_is_reset) {
      wb_cuda_polar_sym_mm_add_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
          rh_cur, d_Z_h, rf_cur, rf_tmp, rh_tmp, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});
      wb_cuda_polar_sym_mm_add_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(
          d_Z_h, rh_tmp, rf_tmp, rf_cur, rh_cur, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});
    }
  }
  if (!q_is_eye) {
    wb_cuda_polar_x_h_wmma_f16<<<wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma()>>>(
        qh_cur, xh_cur, xf_cur, xf_nxt, xh_nxt, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
    std::swap(xf_cur, xf_nxt);
  }
  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);
}

inline void polar_gram_r_wmma_f16(const float* d_W, float* d_U, uint32_t M, uint32_t N,
                                  int polar_mode, int iters, bool aol_precond,
                                  uint32_t reset_mask,
                                  float* d_X0_f, __half* d_X0_h, float* d_X1_f, __half* d_X1_h,
                                  float* d_R0_f, __half* d_R0_h, float* d_R1_f, __half* d_R1_h,
                                  float* d_Z_f,  __half* d_Z_h,  float* d_Q0_f, __half* d_Q0_h,
                                  float* d_Q1_f, __half* d_Q1_h,
                                  float* d_s_aol, float* d_part, float* d_sum,
                                  float safety = 1.0f, float diag_shift = 0.0f) {
  const uint32_t total = M * N, tall = (M > N) ? 1U : 0U, G = tall ? N : M, K_g = tall ? M : N;
  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));
  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);
  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);
  wb_cuda_polar_init_r_f32_f16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(
      d_W, d_sum, d_X0_f, d_X0_h, {M, N, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});
  float* xf_cur = d_X0_f; __half* xh_cur = d_X0_h;
  float* xf_nxt = d_X1_f; __half* xh_nxt = d_X1_h;
  float* rf_cur = d_R0_f; __half* rh_cur = d_R0_h;
  float* rf_tmp = d_R1_f; __half* rh_tmp = d_R1_h;
  float* qf_cur = d_Q0_f; __half* qh_cur = d_Q0_h;
  float* qf_nxt = d_Q1_f; __half* qh_nxt = d_Q1_h;
  wb_cuda_syrk_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
      xh_cur, rf_cur, rh_cur, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, diag_shift});
  if (aol_precond) {
    const float aol_s = (safety > 1.0f) ? safety : 1.01f;
    wb_cuda_polar_aol_scales_r_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(
        rf_cur, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
    wb_cuda_polar_aol_apply_a_r_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(
        rf_cur, rh_cur, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
    wb_cuda_polar_aol_apply_x_r_f32_f16<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(
        xf_cur, xh_cur, d_s_aol, {M, N, G, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});
  }
  bool q_is_eye = true;
  for (int it = 0; it < iters; ++it) {
    const bool do_reset = (it > 0) && (it < 31) && ((reset_mask & (1U << it)) != 0U);
    if (do_reset && !q_is_eye) {
      wb_cuda_polar_x_r_wmma_f16<<<wb_cuda_grid_wmma(M, N, 1U), wb_cuda_block_wmma()>>>(
          qh_cur, xh_cur, xf_cur, xf_nxt, xh_nxt, {M, N, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
      std::swap(xf_cur, xf_nxt); std::swap(xh_cur, xh_nxt);
      wb_cuda_syrk_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
          xh_cur, rf_cur, rh_cur, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
      q_is_eye = true;
    }
    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);
    wb_cuda_polar_sym_mm_add_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
        rh_cur, rh_cur, rf_cur, d_Z_f, d_Z_h, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.0f, 0.0f});
    if (q_is_eye) {
      wb_cuda_polar_add_eye_r_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(
          d_Z_f, qf_cur, qh_cur, {G, G, G, tall, float(tr.a), 0.0f, 0.0f, 1.0f, 0.0f});
      q_is_eye = false;
    } else {
      wb_cuda_polar_sym_mm_add_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
          qh_cur, d_Z_h, qf_cur, qf_nxt, qh_nxt, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});
      std::swap(qf_cur, qf_nxt); std::swap(qh_cur, qh_nxt);
    }
    const bool next_is_reset = (it + 1 < iters) && ((it + 1) < 31) && ((reset_mask & (1U << (it + 1))) != 0U);
    if (it < iters - 1 && !next_is_reset) {
      wb_cuda_polar_sym_mm_add_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
          rh_cur, d_Z_h, rf_cur, rf_tmp, rh_tmp, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});
      wb_cuda_polar_sym_mm_add_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(
          d_Z_h, rh_tmp, rf_tmp, rf_cur, rh_cur, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});
    }
  }
  if (!q_is_eye) {
    wb_cuda_polar_x_r_wmma_f16<<<wb_cuda_grid_wmma(M, N, 1U), wb_cuda_block_wmma()>>>(
        qh_cur, xh_cur, xf_cur, xf_nxt, xh_nxt, {M, N, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});
    std::swap(xf_cur, xf_nxt);
  }
  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);
}
#endif  // !WB_CUDA_HOST_MOCK

}  // namespace wb_cuda
