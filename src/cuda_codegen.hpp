#pragma once
// wedderburn-gemm — Stage 4B: Portable Zero-Dependency NVIDIA CUDA / WMMA Tensor Core Codegen
// Origin: [OUR IDEA: wedderburn-gemm]
// Targets: NVIDIA Volta sm_70, Turing sm_75 (T4), Ampere sm_80/86 (A100/3090),
//          Ada sm_89 (L4/4090), Hopper sm_90 (H100), Blackwell sm_120 (B200/5090).
// Emits standalone header-only `wedderburn_cuda.cuh` with ZERO external dependencies
// (pure CUDA C++20: <cuda_runtime.h>, <cuda_fp16.h>, <mma.h>; no CUTLASS/cuBLAS required!).
//
// Features:
//   - Exact FP32 shared-memory tiled GEMMs (32x32 tile, bank-conflict-free +1 padding)
//   - Tensor Core nvcuda::wmma FP16->FP32 GEMMs (64x64 CTA, 4 warps = 128 threads, 16x16x16 MMA)
//   - Arbitrary unaligned (M, N, K) edge safety via bounds-checked shared staging
//   - All 4 algebras (C, H, Cl(3,0), R[D4]) + custom .wb semisimple + Stage 1B radical algebras
//   - Vectorized RM <-> Howell-Lafon 8M / Gauss 3M bridges + persistent V_hat weights
//   - Minimal left spinor-module Cl(3,0) -> C^2 bridges & On-GPU C4-POLAR PolarNS5 kernels

#include "codegen.hpp"
#include "radical_decomp.hpp"

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace wb::cuda_codegen {

namespace detail {

inline std::string emit_cu_lincomb(const Mat& M, int row, int cols, const char* var_prefix) {
  std::ostringstream ss;
  bool first = true;
  for (int j = 0; j < cols; ++j) {
    double v = M(row, j);
    if (std::abs(v) < 1e-11) continue;
    if (!first) ss << (v >= 0.0 ? " + " : " - ");
    else if (v < 0.0) ss << "-";
    double av = std::abs(v);
    if (std::abs(av - 1.0) < 1e-11) ss << var_prefix << j;
    else                            ss << codegen_detail::fmt_f(av) << " * " << var_prefix << j;
    first = false;
  }
  return first ? "0.0f" : ss.str();
}

// Emit exact FP32 shared-memory tiled batched real GEMM (32x32 tile, 16x16 = 256 threads, grid.z = batch)
inline void emit_cu_batch_gemm_fp32(std::ostringstream& out) {
  struct Variant { const char* name; bool ta; bool tb; };
  const Variant vars[3] = {
      {"wb_cuda_batch_gemm_nn_f32", false, false},
      {"wb_cuda_batch_gemm_nt_f32", false, true},
      {"wb_cuda_batch_gemm_tn_f32", true,  false},
  };
  for (const auto& v : vars) {
    out << "__global__ void " << v.name << "(\n"
        << "    const float* __restrict__ A,\n"
        << "    const float* __restrict__ B,\n"
        << "    float* __restrict__ C,\n"
        << "    WbGemmParams p) {\n"
        << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
        << "  const int row0 = int(blockIdx.y) * 32;\n"
        << "  const int col0 = int(blockIdx.x) * 32;\n"
        << "  if (row0 >= M || col0 >= N) return;\n"
        << "  const size_t b = size_t(blockIdx.z);\n"
        << "  const float* Ap = A + b * size_t(M) * size_t(K);\n"
        << "  const float* Bp = B + b * size_t(K) * size_t(N);\n"
        << "  float* Cp = C + b * size_t(M) * size_t(N);\n"
        << "  __shared__ float sA[32][33];\n"
        << "  __shared__ float sB[32][33];\n"
        << "  const int ty = int(threadIdx.y), tx = int(threadIdx.x);  // 16x16 = 256 threads\n"
        << "  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;\n"
        << "  for (int k0 = 0; k0 < K; k0 += 32) {\n"
        << "    for (int dy = 0; dy < 32; dy += 16) {\n"
        << "      for (int dx = 0; dx < 32; dx += 16) {\n"
        << "        const int lr = ty + dy, lc = tx + dx;\n"
        << "        const int grA = row0 + lr, gkA = k0 + lc;\n"
        << "        sA[lr][lc] = (grA < M && gkA < K) ? Ap["
        << (v.ta ? "size_t(gkA) * size_t(M) + size_t(grA)" : "size_t(grA) * size_t(K) + size_t(gkA)")
        << "] : 0.0f;\n"
        << "        const int gkB = k0 + lr, gcB = col0 + lc;\n"
        << "        sB[lr][lc] = (gkB < K && gcB < N) ? Bp["
        << (v.tb ? "size_t(gcB) * size_t(K) + size_t(gkB)" : "size_t(gkB) * size_t(N) + size_t(gcB)")
        << "] : 0.0f;\n"
        << "      }\n"
        << "    }\n"
        << "    __syncthreads();\n"
        << "    for (int kk = 0; kk < 32; ++kk) {\n"
        << "      const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];\n"
        << "      const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];\n"
        << "      acc00 += a0 * b0; acc01 += a0 * b1;\n"
        << "      acc10 += a1 * b0; acc11 += a1 * b1;\n"
        << "    }\n"
        << "    __syncthreads();\n"
        << "  }\n"
        << "  const int rs[2] = {row0 + ty, row0 + ty + 16};\n"
        << "  const int cs[2] = {col0 + tx, col0 + tx + 16};\n"
        << "  const float vs[4] = {acc00, acc01, acc10, acc11};\n"
        << "  for (int i = 0; i < 2; ++i) {\n"
        << "    for (int j = 0; j < 2; ++j) {\n"
        << "      if (rs[i] < M && cs[j] < N) {\n"
        << "        const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);\n"
        << "        const float v = vs[i * 2 + j];\n"
        << "        Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);\n"
        << "      }\n"
        << "    }\n"
        << "  }\n"
        << "}\n\n";
  }
}

// Emit Tensor Core nvcuda::wmma FP16->FP32 batched GEMM (64x64 CTA, 4 warps = 128 threads, grid.z = batch)
// Bank-conflict-free shared staging guarantees exact unaligned (M, N, K) edge safety on sm_70..sm_120!
inline void emit_cu_batch_gemm_wmma(std::ostringstream& out) {
  struct Variant { const char* name; bool ta; bool tb; };
  const Variant vars[3] = {
      {"wb_cuda_batch_gemm_nn_wmma_f16", false, false},
      {"wb_cuda_batch_gemm_nt_wmma_f16", false, true},
      {"wb_cuda_batch_gemm_tn_wmma_f16", true,  false},
  };
  for (const auto& v : vars) {
    out << "__global__ void " << v.name << "(\n"
        << "    const __half* __restrict__ A,\n"
        << "    const __half* __restrict__ B,\n"
        << "    float* __restrict__ C,\n"
        << "    WbGemmParams p) {\n"
        << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
        << "  const int row0 = int(blockIdx.y) * 64;\n"
        << "  const int col0 = int(blockIdx.x) * 64;\n"
        << "  if (row0 >= M || col0 >= N) return;\n"
        << "  const size_t b = size_t(blockIdx.z);\n"
        << "  const __half* Ap = A + b * size_t(M) * size_t(K);\n"
        << "  const __half* Bp = B + b * size_t(K) * size_t(N);\n"
        << "  float* Cp = C + b * size_t(M) * size_t(N);\n"
        << "  const int tid = int(threadIdx.x);  // 128 threads = 4 warps\n"
        << "  const int warp_id = tid >> 5;\n"
        << "  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;\n"
        << "  __shared__ __half sA[64][24];   // stride 24 halves (48B, 16B aligned)\n"
        << "  __shared__ __half sB[16][72];   // stride 72 halves (144B, 16B aligned)\n"
        << "  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;\n"
        << "  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);\n"
        << "  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);\n"
        << "  const __half hzero = __float2half(0.0f);\n"
        << "  for (int k0 = 0; k0 < K; k0 += 16) {\n"
        << "    // Load 64x16 sA (1024 elems / 128 threads = 8/thread) & 16x64 sB (8/thread)\n"
        << "    for (int step = 0; step < 8; ++step) {\n"
        << "      const int idx = tid + step * 128;\n"
        << "      const int ar = idx >> 4, ac = idx & 15;\n"
        << "      const int gr = row0 + ar, gk = k0 + ac;\n"
        << "      sA[ar][ac] = (gr < M && gk < K) ? Ap["
        << (v.ta ? "size_t(gk) * size_t(M) + size_t(gr)" : "size_t(gr) * size_t(K) + size_t(gk)")
        << "] : hzero;\n"
        << "      const int br = idx >> 6, bc = idx & 63;\n"
        << "      const int gkB = k0 + br, gcB = col0 + bc;\n"
        << "      sB[br][bc] = (gkB < K && gcB < N) ? Bp["
        << (v.tb ? "size_t(gcB) * size_t(K) + size_t(gkB)" : "size_t(gkB) * size_t(N) + size_t(gcB)")
        << "] : hzero;\n"
        << "    }\n"
        << "    __syncthreads();\n"
        << "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;\n"
        << "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;\n"
        << "    nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);\n"
        << "    nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);\n"
        << "    nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);\n"
        << "    nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);\n"
        << "    nvcuda::wmma::mma_sync(c00, a0, b0, c00);\n"
        << "    nvcuda::wmma::mma_sync(c01, a0, b1, c01);\n"
        << "    nvcuda::wmma::mma_sync(c10, a1, b0, c10);\n"
        << "    nvcuda::wmma::mma_sync(c11, a1, b1, c11);\n"
        << "    __syncthreads();\n"
        << "  }\n"
        << "  __shared__ float sC[64][68];\n"
        << "  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);\n"
        << "  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);\n"
        << "  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);\n"
        << "  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);\n"
        << "  __syncthreads();\n"
        << "  for (int step = 0; step < 32; ++step) {\n"
        << "    const int idx = tid + step * 128;\n"
        << "    const int lr = idx >> 6, lc = idx & 63;\n"
        << "    const int gr = row0 + lr, gc = col0 + lc;\n"
        << "    if (gr < M && gc < N) {\n"
        << "      const size_t off = size_t(gr) * size_t(N) + size_t(gc);\n"
        << "      const float v = sC[lr][lc];\n"
        << "      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);\n"
        << "    }\n"
        << "  }\n"
        << "}\n\n";
  }
}

// Emit fused STABLE division-leaf CUDA kernel (C: 4M, H: 16M) for BOTH FP32 and WMMA FP16!
inline void emit_cu_leaf_stable_kernel(std::ostringstream& out,
                                       const std::string& fn_name,
                                       bool wmma_fp16,
                                       int d, bool transA, bool transB,
                                       const Mat& U, const Mat& V, const Mat& W) {
  auto terms = codegen_detail::extract_stable_terms(U, V, W, d);
  if (!wmma_fp16) {
    out << "__global__ void " << fn_name << "(\n"
        << "    const float* __restrict__ A,\n"
        << "    const float* __restrict__ B,\n"
        << "    float* __restrict__ C,\n"
        << "    WbGemmParams p) {\n"
        << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
        << "  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;\n"
        << "  const int plane_out = int(blockIdx.z);\n"
        << "  if (row0 >= M || col0 >= N || plane_out >= " << d << ") return;\n"
        << "  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);\n"
        << "  __shared__ float sA[32][33], sB[32][33];\n"
        << "  const int ty = int(threadIdx.y), tx = int(threadIdx.x);\n"
        << "  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;\n"
        << "  auto run_pair = [&](int cA, int cB, float sgn) {\n"
        << "    const float* Ap = A + size_t(cA) * sA_p;\n"
        << "    const float* Bp = B + size_t(cB) * sB_p;\n"
        << "    for (int k0 = 0; k0 < K; k0 += 32) {\n"
        << "      for (int dy = 0; dy < 32; dy += 16) for (int dx = 0; dx < 32; dx += 16) {\n"
        << "        const int lr = ty + dy, lc = tx + dx;\n"
        << "        const int grA = row0 + lr, gkA = k0 + lc;\n"
        << "        sA[lr][lc] = (grA < M && gkA < K) ? (sgn * Ap["
        << (transA ? "size_t(gkA) * size_t(M) + size_t(grA)" : "size_t(grA) * size_t(K) + size_t(gkA)")
        << "]) : 0.0f;\n"
        << "        const int gkB = k0 + lr, gcB = col0 + lc;\n"
        << "        sB[lr][lc] = (gkB < K && gcB < N) ? Bp["
        << (transB ? "size_t(gcB) * size_t(K) + size_t(gkB)" : "size_t(gkB) * size_t(N) + size_t(gcB)")
        << "] : 0.0f;\n"
        << "      }\n"
        << "      __syncthreads();\n"
        << "      for (int kk = 0; kk < 32; ++kk) {\n"
        << "        const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];\n"
        << "        const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];\n"
        << "        acc00 += a0 * b0; acc01 += a0 * b1; acc10 += a1 * b0; acc11 += a1 * b1;\n"
        << "      }\n"
        << "      __syncthreads();\n"
        << "    }\n"
        << "  };\n"
        << "  switch (plane_out) {\n";
    for (int k = 0; k < d; ++k) {
      out << "    case " << k << ":\n";
      for (const auto& t : terms[k])
        out << "      run_pair(" << t.a_plane << ", " << t.b_plane << ", " << (t.coeff > 0.0 ? "1.0f" : "-1.0f") << ");\n";
      out << "      break;\n";
    }
    out << "  }\n"
        << "  float* Cp = C + size_t(plane_out) * sC_p;\n"
        << "  const int rs[2] = {row0 + ty, row0 + ty + 16}, cs[2] = {col0 + tx, col0 + tx + 16};\n"
        << "  const float vs[4] = {acc00, acc01, acc10, acc11};\n"
        << "  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) if (rs[i] < M && cs[j] < N) {\n"
        << "    const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);\n"
        << "    const float v = vs[i * 2 + j];\n"
        << "    Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);\n"
        << "  }\n}\n\n";
    return;
  }

  // WMMA FP16->FP32 STABLE Leaf Kernel (64x64 CTA, 4 warps = 128 threads, grid.z = d)
  out << "__global__ void " << fn_name << "(\n"
      << "    const __half* __restrict__ A,\n"
      << "    const __half* __restrict__ B,\n"
      << "    float* __restrict__ C,\n"
      << "    WbGemmParams p) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
      << "  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;\n"
      << "  const int plane_out = int(blockIdx.z);\n"
      << "  if (row0 >= M || col0 >= N || plane_out >= " << d << ") return;\n"
      << "  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);\n"
      << "  const int tid = int(threadIdx.x);\n"
      << "  const int warp_id = tid >> 5;\n"
      << "  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;\n"
      << "  __shared__ __half sA[64][24], sB[16][72];\n"
      << "  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;\n"
      << "  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);\n"
      << "  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);\n"
      << "  const __half hzero = __float2half(0.0f);\n"
      << "  auto run_pair = [&](int cA, int cB, bool neg) {\n"
      << "    const __half* Ap = A + size_t(cA) * sA_p;\n"
      << "    const __half* Bp = B + size_t(cB) * sB_p;\n"
      << "    for (int k0 = 0; k0 < K; k0 += 16) {\n"
      << "      for (int step = 0; step < 8; ++step) {\n"
      << "        const int idx = tid + step * 128;\n"
      << "        const int ar = idx >> 4, ac = idx & 15;\n"
      << "        const int gr = row0 + ar, gk = k0 + ac;\n"
      << "        __half va = (gr < M && gk < K) ? Ap["
      << (transA ? "size_t(gk) * size_t(M) + size_t(gr)" : "size_t(gr) * size_t(K) + size_t(gk)")
      << "] : hzero;\n"
      << "        sA[ar][ac] = neg ? __float2half(-__half2float(va)) : va;\n"
      << "        const int br = idx >> 6, bc = idx & 63;\n"
      << "        const int gkB = k0 + br, gcB = col0 + bc;\n"
      << "        sB[br][bc] = (gkB < K && gcB < N) ? Bp["
      << (transB ? "size_t(gcB) * size_t(K) + size_t(gkB)" : "size_t(gkB) * size_t(N) + size_t(gcB)")
      << "] : hzero;\n"
      << "      }\n"
      << "      __syncthreads();\n"
      << "      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;\n"
      << "      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;\n"
      << "      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);\n"
      << "      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);\n"
      << "      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);\n"
      << "      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);\n"
      << "      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);\n"
      << "      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);\n"
      << "      __syncthreads();\n"
      << "    }\n"
      << "  };\n"
      << "  switch (plane_out) {\n";
  for (int k = 0; k < d; ++k) {
    out << "    case " << k << ":\n";
    for (const auto& t : terms[k])
      out << "      run_pair(" << t.a_plane << ", " << t.b_plane << ", " << (t.coeff < 0.0 ? "true" : "false") << ");\n";
    out << "      break;\n";
  }
  out << "  }\n"
      << "  __shared__ float sC[64][68];\n"
      << "  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);\n"
      << "  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);\n"
      << "  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);\n"
      << "  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);\n"
      << "  __syncthreads();\n"
      << "  float* Cp = C + size_t(plane_out) * sC_p;\n"
      << "  for (int step = 0; step < 32; ++step) {\n"
      << "    const int idx = tid + step * 128;\n"
      << "    const int lr = idx >> 6, lc = idx & 63;\n"
      << "    const int gr = row0 + lr, gc = col0 + lc;\n"
      << "    if (gr < M && gc < N) {\n"
      << "      const size_t off = size_t(gr) * size_t(N) + size_t(gc);\n"
      << "      const float v = sC[lr][lc];\n"
      << "      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);\n"
      << "    }\n"
      << "  }\n}\n\n";
}

// Emit CUDA pack kernel (SoA / RM_Split / PolarNS5 Phi-pack) for any Wedderburn decomposition!
inline void emit_cu_wb_pack_kernel(std::ostringstream& out,
                                   const std::string& fn_name,
                                   bool src_fp16, bool dst_fp16,
                                   const WedderburnDecomposition& dec,
                                   bool rm_input,
                                   bool phi_scale,
                                   double polar_fnorm_sq_mul = 0.0) {
  const int d = dec.dim;
  const bool polar_mode = (polar_fnorm_sq_mul > 0.0);
  Mat M_pack = dec.F;
  if (phi_scale || polar_mode) {
    for (const auto& blk : dec.blocks)
      for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row)
        for (int i = 0; i < d; ++i) M_pack(row, i) *= blk.scale_alpha;
  }
  const char* sty = src_fp16 ? "__half" : "float";
  const char* dty = dst_fp16 ? "__half" : "float";

  out << "__global__ void " << fn_name << "(\n"
      << "    const " << sty << "* __restrict__ src,\n"
      << "    " << dty << "* __restrict__ dst,\n";
  if (polar_mode) {
    out << "    const float* __restrict__ sum_sq_buf,\n"
        << "    WbPolarPackParams p) {\n"
        << "  const uint32_t R = p.R, C = p.C;\n"
        << "  const float fnorm = sqrtf(" << codegen_detail::fmt_f(polar_fnorm_sq_mul) << " * sum_sq_buf[0]);\n"
        << "  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));\n";
  } else if (rm_input) {
    out << "    WbBridgeParams p) {\n"
        << "  const uint32_t R = p.M, C = p.K_a;\n";
  } else {
    out << "    uint32_t R, uint32_t C) {\n";
  }
  out << "  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= R || c >= C) return;\n"
      << "  const size_t plane = size_t(R) * size_t(C);\n";
  bool has_n1 = false;
  for (const auto& blk : dec.blocks) if (blk.mat_n == 1) has_n1 = true;
  if (!rm_input || has_n1) {
    out << "  const size_t pos = size_t(r) * size_t(C) + size_t(c);\n";
  }
  if (rm_input) {
    out << "  const size_t rm_base = size_t(r) * (size_t(C) * " << d << "ULL) + size_t(c);\n";
    for (int i = 0; i < d; ++i) {
      out << "  const float x" << i << " = " << (src_fp16 ? "__half2float(" : "")
          << "src[rm_base + " << i << "ULL * size_t(C)]" << (src_fp16 ? ")" : "") << ";\n";
    }
  } else {
    for (int i = 0; i < d; ++i) {
      out << "  const float x" << i << " = " << (polar_mode ? "inv_f * " : "")
          << (src_fp16 ? "__half2float(" : "")
          << "src[" << i << "ULL * plane + pos]" << (src_fp16 ? ")" : "") << ";\n";
    }
  }
  for (const auto& blk : dec.blocks) {
    const int n = blk.mat_n, n2 = n * n;
    for (int comp = 0; comp < blk.delta; ++comp) {
      for (int p = 0; p < n; ++p)
        for (int q = 0; q < n; ++q) {
          int row = blk.f_offset + comp * n2 + p * n + q;
          std::string expr = emit_cu_lincomb(M_pack, row, d, "x");
          if (n == 1) {
            out << "  dst[" << row << "ULL * plane + pos] = ";
          } else {
            out << "  dst[" << (blk.f_offset + comp * n2) << "ULL * plane + (size_t(r) * " << n
                << "ULL + " << p << "ULL) * (size_t(C) * " << n << "ULL) + (size_t(c) * " << n
                << "ULL + " << q << "ULL)] = ";
          }
          if (dst_fp16) out << "__float2half(" << expr << ");\n";
          else          out << expr << ";\n";
        }
    }
  }
  out << "}\n\n";
}

// Emit CUDA unpack kernel (SoA / RM_Split / PolarNS5 Phi^-1)
inline void emit_cu_wb_unpack_kernel(std::ostringstream& out,
                                     const std::string& fn_name,
                                     const WedderburnDecomposition& dec,
                                     bool rm_output,
                                     bool polar_phi_inv) {
  const int d = dec.dim;
  Mat M_out(d, d, 0.0);
  for (const auto& blk : dec.blocks) {
    const double sc = polar_phi_inv ? (1.0 / blk.scale_alpha) : blk.scale_alpha;
    for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row)
      for (int i = 0; i < d; ++i) M_out(i, row) = dec.F(row, i) * sc;
  }
  out << "__global__ void " << fn_name << "(\n"
      << "    const float* __restrict__ src,\n"
      << "    float* __restrict__ dst,\n";
  if (rm_output) {
    out << "    WbBridgeParams p) {\n"
        << "  const uint32_t R = p.M, C = p.K_a;\n";
  } else {
    out << "    WbGemmParams p) {\n"
        << "  const uint32_t R = p.M, C = p.N;\n";
  }
  out << "  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= R || c >= C) return;\n"
      << "  const size_t plane = size_t(R) * size_t(C);\n";
  bool has_n1_u = false;
  for (const auto& blk : dec.blocks) if (blk.mat_n == 1) has_n1_u = true;
  if (!rm_output || has_n1_u) {
    out << "  const size_t pos = size_t(r) * size_t(C) + size_t(c);\n";
  }
  for (const auto& blk : dec.blocks) {
    const int n = blk.mat_n, n2 = n * n;
    for (int comp = 0; comp < blk.delta; ++comp) {
      for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) {
          int row = blk.f_offset + comp * n2 + a * n + b;
          if (n == 1)
            out << "  const float y" << row << " = src[" << row << "ULL * plane + pos];\n";
          else
            out << "  const float y" << row << " = src[" << (blk.f_offset + comp * n2)
                << "ULL * plane + (size_t(r) * " << n << "ULL + " << a << "ULL) * (size_t(C) * "
                << n << "ULL) + (size_t(c) * " << n << "ULL + " << b << "ULL)];\n";
        }
    }
  }
  if (rm_output) {
    out << "  const size_t rm_base = size_t(r) * (size_t(C) * " << d << "ULL) + size_t(c);\n";
  }
  for (int i = 0; i < d; ++i) {
    std::string expr = emit_cu_lincomb(M_out, i, d, "y");
    out << "  {\n"
        << "    const size_t off = " << (rm_output ? ("rm_base + " + std::to_string(i) + "ULL * size_t(C)")
                                                   : (std::to_string(i) + "ULL * plane + pos")) << ";\n"
        << "    const float v = " << expr << ";\n";
    if (polar_phi_inv) {
      out << "    dst[off] = v;\n";
    } else {
      out << "    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);\n";
    }
    out << "  }\n";
  }
  out << "}\n\n";
}

// Emit CUDA MIN_MUL bridges (RM -> U/W, SoA -> V persistent, Q -> RM, Q -> SoA)
inline void emit_cu_minmul_bridges(std::ostringstream& out, const std::string& slug,
                                   int d, const BilinearPlan& mp) {
  auto emit_rm_prep = [&](const std::string& fn, bool dst_fp16, const Mat& M_lin) {
    const char* dty = dst_fp16 ? "__half" : "float";
    out << "__global__ void " << fn << "(const float* __restrict__ src, " << dty
        << "* __restrict__ dst, WbBridgeParams p) {\n"
        << "  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n"
        << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
        << "  if (r >= p.M || c >= p.K_a) return;\n"
        << "  const size_t plane = size_t(p.M) * size_t(p.K_a);\n"
        << "  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);\n"
        << "  const size_t rm_base = size_t(r) * (size_t(p.K_a) * " << d << "ULL) + size_t(c);\n";
    for (int i = 0; i < d; ++i)
      out << "  const float s" << i << " = src[rm_base + " << i << "ULL * size_t(p.K_a)];\n";
    for (int k = 0; k < mp.rank; ++k) {
      std::string expr = emit_cu_lincomb(M_lin, k, d, "s");
      out << "  dst[" << k << "ULL * plane + pos] = "
          << (dst_fp16 ? ("__float2half(" + expr + ")") : expr) << ";\n";
    }
    out << "}\n\n";
  };
  auto emit_soa_prep = [&](const std::string& fn, bool dst_fp16, const Mat& M_lin) {
    const char* dty = dst_fp16 ? "__half" : "float";
    out << "__global__ void " << fn << "(const float* __restrict__ src, " << dty
        << "* __restrict__ dst, uint32_t plane_elems) {\n"
        << "  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        << "  if (gid >= plane_elems) return;\n"
        << "  const size_t stride = size_t(plane_elems);\n";
    for (int i = 0; i < d; ++i)
      out << "  const float s" << i << " = src[" << i << "ULL * stride + size_t(gid)];\n";
    for (int k = 0; k < mp.rank; ++k) {
      std::string expr = emit_cu_lincomb(M_lin, k, d, "s");
      out << "  dst[" << k << "ULL * stride + size_t(gid)] = "
          << (dst_fp16 ? ("__float2half(" + expr + ")") : expr) << ";\n";
    }
    out << "}\n\n";
  };
  auto emit_recomb = [&](const std::string& fn, bool rm_out, const Mat& W_eff) {
    Mat W_T = W_eff.transpose();
    out << "__global__ void " << fn << "(const float* __restrict__ Q_hat, float* __restrict__ dst, "
        << (rm_out ? "WbBridgeParams" : "WbGemmParams") << " p) {\n";
    if (rm_out) {
      out << "  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n"
          << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
          << "  if (r >= p.M || c >= p.K_a) return;\n"
          << "  const size_t plane = size_t(p.M) * size_t(p.K_a);\n"
          << "  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);\n"
          << "  const size_t rm_base = size_t(r) * (size_t(p.K_a) * " << d << "ULL) + size_t(c);\n";
      for (int k = 0; k < mp.rank; ++k)
        out << "  const float q" << k << " = Q_hat[" << k << "ULL * plane + pos];\n";
      for (int i = 0; i < d; ++i) {
        std::string expr = emit_cu_lincomb(W_T, i, mp.rank, "q");
        out << "  { const size_t off = rm_base + " << i << "ULL * size_t(p.K_a); const float v = " << expr
            << "; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }\n";
      }
    } else {
      out << "  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;\n"
          << "  const size_t plane = size_t(p.M) * size_t(p.N);\n"
          << "  if (size_t(gid) >= plane) return;\n";
      for (int k = 0; k < mp.rank; ++k)
        out << "  const float q" << k << " = Q_hat[" << k << "ULL * plane + size_t(gid)];\n";
      for (int i = 0; i < d; ++i) {
        std::string expr = emit_cu_lincomb(W_T, i, mp.rank, "q");
        out << "  { const size_t off = " << i << "ULL * plane + size_t(gid); const float v = " << expr
            << "; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }\n";
      }
    }
    out << "}\n\n";
  };

  emit_rm_prep("wb_cuda_rm_to_minmul_U_" + slug + "_f16", true, mp.U);
  emit_rm_prep("wb_cuda_rm_to_minmul_W_" + slug + "_f16", true, mp.W);
  emit_rm_prep("wb_cuda_rm_to_minmul_U_" + slug + "_f32", false, mp.U);
  emit_rm_prep("wb_cuda_rm_to_minmul_W_" + slug + "_f32", false, mp.W);
  emit_soa_prep("wb_cuda_soa_to_minmul_V_" + slug + "_f32_to_f16", true, mp.V);
  emit_soa_prep("wb_cuda_soa_to_minmul_V_" + slug + "_f32", false, mp.V);
  emit_recomb("wb_cuda_minmul_W_to_rm_" + slug + "_f32", true, mp.W);
  emit_recomb("wb_cuda_minmul_U_to_rm_" + slug + "_f32", true, mp.U);
  emit_recomb("wb_cuda_recombine_W_" + slug + "_f32", false, mp.W);
  emit_recomb("wb_cuda_recombine_U_" + slug + "_f32", false, mp.U);
  emit_recomb("wb_cuda_recombine_V_" + slug + "_f32", false, mp.V);
}

// Emit CUDA radical pack/unpack kernels
inline void emit_cu_radical_kernels(std::ostringstream& out, const radical_codegen::RadicalCodegenTarget& rt) {
  const auto& rdec = rt.rdec;
  const int d = rdec.dim, s = rdec.s_dim;
  auto emit_rpack = [&](const std::string& fn, bool src_fp16, bool dst_fp16, const Mat& P) {
    const char* sty = src_fp16 ? "__half" : "float";
    const char* dty = dst_fp16 ? "__half" : "float";
    out << "__global__ void " << fn << "(const " << sty << "* __restrict__ src, " << dty
        << "* __restrict__ dst, uint32_t R, uint32_t C) {\n"
        << "  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n"
        << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
        << "  if (r >= R || c >= C) return;\n"
        << "  const size_t plane = size_t(R) * size_t(C);\n"
        << "  const size_t pos = size_t(r) * size_t(C) + size_t(c);\n";
    for (int i = 0; i < d; ++i) {
      bool used = false;
      for (int row = 0; row < P.rows; ++row) if (std::abs(P(row, i)) >= 1e-11) { used = true; break; }
      if (!used) continue;
      out << "  const float x" << i << " = " << (src_fp16 ? "__half2float(" : "")
          << "src[" << i << "ULL * plane + pos]" << (src_fp16 ? ")" : "") << ";\n";
    }
    for (const auto& blk : rdec.S_dec.blocks) {
      const int n = blk.mat_n, n2 = n * n;
      for (int comp = 0; comp < blk.delta; ++comp)
        for (int p = 0; p < n; ++p)
          for (int q = 0; q < n; ++q) {
            int row = blk.f_offset + comp * n2 + p * n + q;
            std::string expr = emit_cu_lincomb(P, row, d, "x");
            if (n == 1) out << "  dst[" << row << "ULL * plane + pos] = ";
            else out << "  dst[" << (blk.f_offset + comp * n2) << "ULL * plane + (size_t(r) * " << n
                     << "ULL + " << p << "ULL) * (size_t(C) * " << n << "ULL) + (size_t(c) * " << n
                     << "ULL + " << q << "ULL)] = ";
            if (dst_fp16) out << "__float2half(" << expr << ");\n";
            else          out << expr << ";\n";
          }
    }
    out << "}\n\n";
  };

  auto scale_PT = [&](const Mat& P) {
    Mat M(d, s, 0.0);
    for (const auto& blk : rdec.S_dec.blocks)
      for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row)
        for (int i = 0; i < d; ++i) M(i, row) = P(row, i) * blk.scale_alpha;
    return M;
  };
  Mat M0 = scale_PT(rdec.P0), M1 = scale_PT(rdec.P1), Mt = scale_PT(rdec.P0_tau);
  auto emit_runpack = [&](const std::string& fn, bool has_tau) {
    out << "__global__ void " << fn << "(const float* __restrict__ c0, const float* __restrict__ c1, ";
    if (has_tau) out << "const float* __restrict__ ct, ";
    out << "float* __restrict__ dst, WbGemmParams p) {\n"
        << "  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;\n"
        << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
        << "  if (r >= p.M || c >= p.N) return;\n"
        << "  const size_t plane = size_t(p.M) * size_t(p.N), pos = size_t(r) * size_t(p.N) + size_t(c);\n";
    auto gather = [&](const char* nm, const char* vp) {
      for (const auto& blk : rdec.S_dec.blocks) {
        const int n = blk.mat_n, n2 = n * n;
        for (int comp = 0; comp < blk.delta; ++comp)
          for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
              int row = blk.f_offset + comp * n2 + a * n + b;
              if (n == 1) out << "  const float " << vp << row << " = " << nm << "[" << row << "ULL * plane + pos];\n";
              else out << "  const float " << vp << row << " = " << nm << "[" << (blk.f_offset + comp * n2)
                       << "ULL * plane + (size_t(r) * " << n << "ULL + " << a << "ULL) * (size_t(p.N) * "
                       << n << "ULL) + (size_t(c) * " << n << "ULL + " << b << "ULL)];\n";
            }
      }
    };
    gather("c0", "a"); gather("c1", "b");
    if (has_tau) gather("ct", "t");
    for (int i = 0; i < d; ++i) {
      std::string expr = "(" + emit_cu_lincomb(M0, i, s, "a") + ") + (" + emit_cu_lincomb(M1, i, s, "b") + ")";
      if (has_tau) expr += " + (" + emit_cu_lincomb(Mt, i, s, "t") + ")";
      out << "  { const size_t off = " << i << "ULL * plane + pos; const float v = " << expr
          << "; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }\n";
    }
    out << "}\n\n";
  };

  emit_rpack("wb_cuda_rad_pack0_" + rt.slug + "_f16", true, true, rdec.P0);
  emit_rpack("wb_cuda_rad_pack1_" + rt.slug + "_f16", true, true, rdec.P1);
  emit_rpack("wb_cuda_rad_pack0_" + rt.slug + "_f32", false, false, rdec.P0);
  emit_rpack("wb_cuda_rad_pack1_" + rt.slug + "_f32", false, false, rdec.P1);
  if (!rdec.tau_is_identity) {
    emit_rpack("wb_cuda_rad_packT_" + rt.slug + "_f16", true, true, rdec.P0_tau);
    emit_rpack("wb_cuda_rad_packT_" + rt.slug + "_f32", false, false, rdec.P0_tau);
    emit_runpack("wb_cuda_rad_unpack_dA_" + rt.slug + "_f32", true);
  }
  emit_runpack("wb_cuda_rad_unpack_" + rt.slug + "_f32", false);
}

}  // namespace detail

inline std::string emit_wedderburn_cuda_cuh(
    const std::vector<CodegenTarget>& targets,
    const std::vector<radical_codegen::RadicalCodegenTarget>& rtargets = {}) {
  std::ostringstream out;
  out << "#pragma once\n"
      << "// ============================================================================\n"
      << "// wedderburn-gemm — Generated Zero-Dependency Portable NVIDIA CUDA Kernels\n"
      << "// Contract Version: v0.5-cuda (sm_70..sm_120: T4 / A100 / L4 / 4090 / H100 / B200)\n"
      << "// Zero external libraries (pure CUDA C++20: <cuda_runtime.h>, <cuda_fp16.h>, <mma.h>)\n"
      << "// ============================================================================\n\n"
      << "#include \"wedderburn_abi.h\"\n"
      << "#if !defined(WB_CUDA_HOST_MOCK)\n"
      << "#include <cuda_runtime.h>\n"
      << "#include <cuda_fp16.h>\n"
      << "#include <mma.h>\n"
      << "#endif\n"
      << "#include <cmath>\n"
      << "#include <cstddef>\n"
      << "#include <cstdint>\n\n"
      << "// CUDA Launch-Grid Helpers (prevents CTA/warp mismatch)\n"
      << "inline dim3 wb_cuda_grid_wmma(uint32_t M, uint32_t N, uint32_t z = 1U) {\n"
      << "  return dim3(wb_ceil_div(N, 64U), wb_ceil_div(M, 64U), z);\n"
      << "}\n"
      << "inline dim3 wb_cuda_block_wmma() { return dim3(128U, 1U, 1U); }  // 4 warps\n"
      << "inline dim3 wb_cuda_grid_fp32(uint32_t M, uint32_t N, uint32_t z = 1U) {\n"
      << "  return dim3(wb_ceil_div(N, 32U), wb_ceil_div(M, 32U), z);\n"
      << "}\n"
      << "inline dim3 wb_cuda_block_fp32() { return dim3(16U, 16U, 1U); }  // 256 threads\n"
      << "inline dim3 wb_cuda_grid_2d(uint32_t cols, uint32_t rows) {\n"
      << "  return dim3(wb_ceil_div(cols, 32U), wb_ceil_div(rows, 8U), 1U);\n"
      << "}\n"
      << "inline dim3 wb_cuda_block_2d() { return dim3(32U, 8U, 1U); }\n"
      << "inline dim3 wb_cuda_grid_1d(uint32_t count) {\n"
      << "  return dim3(wb_ceil_div(count, 256U), 1U, 1U);\n"
      << "}\n"
      << "inline dim3 wb_cuda_block_1d() { return dim3(256U, 1U, 1U); }\n\n"

      // Utility kernels: cast, axpby, sum_sq, generic RM<->SoA, Spinor C^2 bridges
      << "__global__ void wb_cuda_cast_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, uint32_t count) {\n"
      << "  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  if (i < count) dst[i] = __float2half(src[i]);\n"
      << "}\n\n"
      << "__global__ void wb_cuda_axpby_f32(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ dst, WbAxpbyParams p) {\n"
      << "  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  if (i < p.count) dst[i] = p.a * x[i] + p.b * y[i];\n"
      << "}\n\n"
      << "__global__ void wb_cuda_sum_sq_part_f32(const float* __restrict__ src, float* __restrict__ partial, uint32_t count) {\n"
      << "  __shared__ float sdata[256];\n"
      << "  const uint32_t tid = threadIdx.x;\n"
      << "  const uint32_t stride = gridDim.x * blockDim.x;\n"
      << "  float acc = 0.0f;\n"
      << "  for (uint32_t i = blockIdx.x * blockDim.x + tid; i < count; i += stride) {\n"
      << "    const float v = src[i]; acc += v * v;\n"
      << "  }\n"
      << "  sdata[tid] = acc;\n"
      << "  __syncthreads();\n"
      << "  for (uint32_t s = 128U; s > 0U; s >>= 1U) {\n"
      << "    if (tid < s) sdata[tid] += sdata[tid + s];\n"
      << "    __syncthreads();\n"
      << "  }\n"
      << "  if (tid == 0U) partial[blockIdx.x] = sdata[0];\n"
      << "}\n\n"
      << "__global__ void wb_cuda_sum_sq_final_f32(const float* __restrict__ partial, float* __restrict__ out_sum, uint32_t num_parts) {\n"
      << "  __shared__ float sdata[256];\n"
      << "  const uint32_t tid = threadIdx.x;\n"
      << "  sdata[tid] = (tid < num_parts) ? partial[tid] : 0.0f;\n"
      << "  __syncthreads();\n"
      << "  for (uint32_t s = 128U; s > 0U; s >>= 1U) {\n"
      << "    if (tid < s) sdata[tid] += sdata[tid + s];\n"
      << "    __syncthreads();\n"
      << "  }\n"
      << "  if (tid == 0U) out_sum[0] = sdata[0];\n"
      << "}\n\n"
      << "__global__ void wb_cuda_rm_to_soa_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  const uint32_t D = p.n * p.K_a;\n"
      << "  if (r >= p.M || col >= D) return;\n"
      << "  const uint32_t comp = col / p.K_a, k = col - comp * p.K_a;\n"
      << "  dst[size_t(comp) * size_t(p.M) * size_t(p.K_a) + size_t(r) * size_t(p.K_a) + size_t(k)] = __float2half(src[size_t(r) * size_t(D) + size_t(col)]);\n"
      << "}\n\n"
      << "__global__ void wb_cuda_rm_to_soa_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  const uint32_t D = p.n * p.K_a;\n"
      << "  if (r >= p.M || col >= D) return;\n"
      << "  const uint32_t comp = col / p.K_a, k = col - comp * p.K_a;\n"
      << "  dst[size_t(comp) * size_t(p.M) * size_t(p.K_a) + size_t(r) * size_t(p.K_a) + size_t(k)] = src[size_t(r) * size_t(D) + size_t(col)];\n"
      << "}\n\n"
      << "__global__ void wb_cuda_soa_to_rm_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  const uint32_t D = p.n * p.K_a;\n"
      << "  if (r >= p.M || col >= D) return;\n"
      << "  const uint32_t comp = col / p.K_a, k = col - comp * p.K_a;\n"
      << "  const float v = src[size_t(comp) * size_t(p.M) * size_t(p.K_a) + size_t(r) * size_t(p.K_a) + size_t(k)];\n"
      << "  const size_t off = size_t(r) * size_t(D) + size_t(col);\n"
      << "  dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);\n"
      << "}\n\n"
      // Minimal Left Spinor Module C^2 bridges (RM [M, 4*K_s] <-> Complex SoA [2, M, 2*K_s])
      << "__global__ void wb_cuda_spinor_rm_to_c2_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;\n"
      << "  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;\n"
      << "  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);\n"
      << "  dst[idx2 + 0] = __float2half(src[base + 0ULL * p.K_a]);\n"
      << "  dst[idx2 + 1] = __float2half(src[base + 2ULL * p.K_a]);\n"
      << "  dst[plane + idx2 + 0] = __float2half(src[base + 1ULL * p.K_a]);\n"
      << "  dst[plane + idx2 + 1] = __float2half(src[base + 3ULL * p.K_a]);\n"
      << "}\n\n"
      << "__global__ void wb_cuda_spinor_rm_to_c2_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;\n"
      << "  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;\n"
      << "  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);\n"
      << "  dst[idx2 + 0] = src[base + 0ULL * p.K_a];\n"
      << "  dst[idx2 + 1] = src[base + 2ULL * p.K_a];\n"
      << "  dst[plane + idx2 + 0] = src[base + 1ULL * p.K_a];\n"
      << "  dst[plane + idx2 + 1] = src[base + 3ULL * p.K_a];\n"
      << "}\n\n"
      << "__global__ void wb_cuda_c2_to_spinor_rm_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;\n"
      << "  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;\n"
      << "  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);\n"
      << "  const float vals[4] = {src[idx2 + 0], src[plane + idx2 + 0], src[idx2 + 1], src[plane + idx2 + 1]};\n"
      << "  for (uint32_t c = 0; c < 4U; ++c) {\n"
      << "    const size_t off = base + size_t(c) * size_t(p.K_a);\n"
      << "    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);\n"
      << "  }\n"
      << "}\n\n";

  // Batched real GEMMs (FP32 + WMMA Tensor Core FP16->FP32)
  detail::emit_cu_batch_gemm_fp32(out);
  detail::emit_cu_batch_gemm_wmma(out);

  // Per-algebra kernels
  for (const auto& t : targets) {
    const int d = t.spec.dim;
    const std::string& s = t.slug;
    out << "// ----------------------------------------------------------------------------\n"
        << "// CUDA Algebra: " << t.spec.name << " (dim=" << d << ", sig=" << t.dec.signature() << ")\n"
        << "// ----------------------------------------------------------------------------\n\n";
    if (is_direct_division_leaf(t.dec)) {
      const auto& sp = t.stable_plan;
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_fwd_" + s + "_fp32", false, d, false, false, sp.U, sp.V, sp.W);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dA_" + s + "_fp32", false, d, false, true, sp.W, sp.V, sp.U);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dB_" + s + "_fp32", false, d, true, false, sp.U, sp.W, sp.V);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_fwd_" + s + "_wmma_f16", true, d, false, false, sp.U, sp.V, sp.W);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dA_" + s + "_wmma_f16", true, d, false, true, sp.W, sp.V, sp.U);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dB_" + s + "_wmma_f16", true, d, true, false, sp.U, sp.W, sp.V);
      detail::emit_cu_minmul_bridges(out, s, d, t.minmul_plan);
    }
    detail::emit_cu_wb_pack_kernel(out, "wb_cuda_wbpack_" + s + "_f16", true, true, t.dec, false, false);
    detail::emit_cu_wb_pack_kernel(out, "wb_cuda_wbpack_" + s + "_f32", false, false, t.dec, false, false);
    detail::emit_cu_wb_pack_kernel(out, "wb_cuda_wbpack_" + s + "_f32_to_f16", false, true, t.dec, false, false);
    detail::emit_cu_wb_pack_kernel(out, "wb_cuda_rm_to_wb_" + s + "_f16", false, true, t.dec, true, false);
    detail::emit_cu_wb_pack_kernel(out, "wb_cuda_rm_to_wb_" + s + "_f32", false, false, t.dec, true, false);
    detail::emit_cu_wb_unpack_kernel(out, "wb_cuda_wbunpack_" + s + "_f32", t.dec, false, false);
    detail::emit_cu_wb_unpack_kernel(out, "wb_cuda_wb_to_rm_" + s + "_f32", t.dec, true, false);
    detail::emit_cu_wb_pack_kernel(out, "wb_cuda_polar_pack_" + s + "_f32", false, false, t.dec, false, true, double(d));
    detail::emit_cu_wb_unpack_kernel(out, "wb_cuda_polar_unpack_" + s + "_f32", t.dec, false, true);
    if (has_minimal_spinor_module(t.dec)) {
      const auto& blk = t.dec.blocks[0];
      const double fmul = double(blk.delta) * blk.scale_alpha * blk.scale_alpha;
      detail::emit_cu_wb_pack_kernel(out, "wb_cuda_phi_pack_" + s + "_f32", false, false, t.dec, false, true, 0.0);
      detail::emit_cu_wb_pack_kernel(out, "wb_cuda_phi_pack_" + s + "_f32_to_f16", false, true, t.dec, false, true, 0.0);
      detail::emit_cu_wb_pack_kernel(out, "wb_cuda_spinor_polar_pack_" + s + "_f32", false, false, t.dec, false, true, fmul);
    }
  }

  for (const auto& rt : rtargets) {
    detail::emit_cu_radical_kernels(out, rt);
  }
  return out.str();
}

}  // namespace wb::cuda_codegen
