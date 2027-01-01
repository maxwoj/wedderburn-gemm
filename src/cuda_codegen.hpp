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
#include "polar_v08_codegen.hpp"
#include "gram_ns_v012_codegen.hpp"
#include "radical_decomp.hpp"
#include "subbyte_v09_codegen.hpp"
#include "v011_ext_codegen.hpp"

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

// Emit 2-Stage Double-Buffered Tensor Core nvcuda::wmma (FP16 or BF16)->FP32 batched GEMM
// (64x64 CTA, 4 warps = 128 threads, grid.z = batch; overlaps LDG prefetch with WMMA MMA,
// 1 __syncthreads() per K-tile, 16-byte aligned bank-conflict-free sA/sB/sC, exact unaligned edges!)
inline void emit_cu_batch_gemm_wmma(std::ostringstream& out, bool is_bf16 = false) {
  struct Variant { const char* name; bool ta; bool tb; };
  const Variant vars_f16[3] = {
      {"wb_cuda_batch_gemm_nn_wmma_f16", false, false},
      {"wb_cuda_batch_gemm_nt_wmma_f16", false, true},
      {"wb_cuda_batch_gemm_tn_wmma_f16", true,  false},
  };
  const Variant vars_bf16[3] = {
      {"wb_cuda_batch_gemm_nn_wmma_bf16", false, false},
      {"wb_cuda_batch_gemm_nt_wmma_bf16", false, true},
      {"wb_cuda_batch_gemm_tn_wmma_bf16", true,  false},
  };
  const Variant* vars = is_bf16 ? vars_bf16 : vars_f16;
  const char* ty = is_bf16 ? "__nv_bfloat16" : "__half";
  const char* cvt = is_bf16 ? "__float2bfloat16" : "__float2half";
  if (is_bf16) {
    out << "#if WB_HAS_CUDA_BF16\n";
  }
  for (int vi = 0; vi < 3; ++vi) {
    const auto& v = vars[vi];
    out << "__global__ void " << v.name << "(\n"
        << "    const " << ty << "* __restrict__ A,\n"
        << "    const " << ty << "* __restrict__ B,\n"
        << "    float* __restrict__ C,\n"
        << "    WbGemmParams p) {\n"
        << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
        << "  const int row0 = int(blockIdx.y) * 64;\n"
        << "  const int col0 = int(blockIdx.x) * 64;\n"
        << "  if (row0 >= M || col0 >= N) return;\n"
        << "  const size_t b = size_t(blockIdx.z);\n"
        << "  const " << ty << "* Ap = A + b * size_t(M) * size_t(K);\n"
        << "  const " << ty << "* Bp = B + b * size_t(K) * size_t(N);\n"
        << "  float* Cp = C + b * size_t(M) * size_t(N);\n"
        << "  const int tid = int(threadIdx.x);  // 128 threads = 4 warps\n"
        << "  const int warp_id = tid >> 5;\n"
        << "  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;\n"
        << "  alignas(16) __shared__ " << ty << " sA[2][64][24];  // 16B aligned (stride 48B)\n"
        << "  alignas(16) __shared__ " << ty << " sB[2][16][72];  // 16B aligned (stride 144B)\n"
        << "  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;\n"
        << "  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);\n"
        << "  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);\n"
        << "  const " << ty << " hzero = " << cvt << "(0.0f);\n";
    if (!v.ta && !v.tb) {
      out << "  const bool fast_vec = (row0 + 64 <= M) && (col0 + 64 <= N) && ((K & 7) == 0) && ((N & 7) == 0) &&\n"
          << "                        ((reinterpret_cast<uintptr_t>(Ap) & 15U) == 0U) && ((reinterpret_cast<uintptr_t>(Bp) & 15U) == 0U);\n";
    } else if (!v.ta && v.tb) {
      out << "  const bool fast_vec = (row0 + 64 <= M) && (col0 + 64 <= N) && ((K & 7) == 0) &&\n"
          << "                        ((reinterpret_cast<uintptr_t>(Ap) & 15U) == 0U) && ((reinterpret_cast<uintptr_t>(Bp) & 15U) == 0U);\n";
    } else {
      out << "  const bool fast_vec = false;\n";
    }
    out << "  auto load_tile = [&](int stage, int k0) {\n"
        << "    if (fast_vec && (k0 + 16 <= K)) {\n"
        << "      const int ar = tid >> 1, ac = (tid & 1) << 3;\n"
        << "      wb_cu_ld128(&sA[stage][ar][ac], Ap + size_t(row0 + ar) * size_t(K) + size_t(k0 + ac));\n";
    if (!v.tb) {
      out << "      const int br = tid >> 3, bc = (tid & 7) << 3;\n"
          << "      wb_cu_ld128(&sB[stage][br][bc], Bp + size_t(k0 + br) * size_t(N) + size_t(col0 + bc));\n";
    } else {
      out << "      // NT: load 8 contiguous K-elements from Bp[col0+gc, k0..k0+15] via LDG.128 into registers then transpose to sB\n"
          << "      alignas(16) " << ty << " tmpB[8];\n"
          << "      const int gc = tid >> 1, gk8 = (tid & 1) << 3;\n"
          << "      wb_cu_ld128(tmpB, Bp + size_t(col0 + gc) * size_t(K) + size_t(k0 + gk8));\n"
          << "      for (int q = 0; q < 8; ++q) sB[stage][gk8 + q][gc] = tmpB[q];\n";
    }
    out << "      return;\n"
        << "    }\n"
        << "    for (int step = 0; step < 8; ++step) {\n"
        << "      const int idx = tid + step * 128;\n"
        << "      const int ar = idx >> 4, ac = idx & 15;\n"
        << "      const int gr = row0 + ar, gk = k0 + ac;\n"
        << "      sA[stage][ar][ac] = (gr < M && gk < K) ? Ap["
        << (v.ta ? "size_t(gk) * size_t(M) + size_t(gr)" : "size_t(gr) * size_t(K) + size_t(gk)")
        << "] : hzero;\n"
        << "      const int br = idx >> 6, bc = idx & 63;\n"
        << "      const int gkB = k0 + br, gcB = col0 + bc;\n"
        << "      sB[stage][br][bc] = (gkB < K && gcB < N) ? Bp["
        << (v.tb ? "size_t(gcB) * size_t(K) + size_t(gkB)" : "size_t(gkB) * size_t(N) + size_t(gcB)")
        << "] : hzero;\n"
        << "    }\n"
        << "  };\n"
        << "  if (K > 0) load_tile(0, 0);\n"
        << "  __syncthreads();\n"
        << "  int cur = 0;\n"
        << "  for (int k0 = 0; k0 < K; k0 += 16) {\n"
        << "    const int nxt = cur ^ 1;\n"
        << "    alignas(16) " << ty << " regA[8], regB[8];\n"
        << "    const int kn = k0 + 16;\n"
        << "    const bool vec_nxt = fast_vec && (kn + 16 <= K);\n"
        << "    if (kn < K) {\n"
        << "      if (vec_nxt) {\n"
        << "        const int ar = tid >> 1, ac = (tid & 1) << 3;\n"
        << "        wb_cu_ld128(regA, Ap + size_t(row0 + ar) * size_t(K) + size_t(kn + ac));\n";
    if (!v.tb) {
      out << "        const int br = tid >> 3, bc = (tid & 7) << 3;\n"
          << "        wb_cu_ld128(regB, Bp + size_t(kn + br) * size_t(N) + size_t(col0 + bc));\n";
    } else {
      out << "        const int gc = tid >> 1, gk8 = (tid & 1) << 3;\n"
          << "        wb_cu_ld128(regB, Bp + size_t(col0 + gc) * size_t(K) + size_t(kn + gk8));\n";
    }
    out << "      } else {\n"
        << "        for (int step = 0; step < 8; ++step) {\n"
        << "          const int idx = tid + step * 128;\n"
        << "          const int ar = idx >> 4, ac = idx & 15;\n"
        << "          const int gr = row0 + ar, gk = kn + ac;\n"
        << "          regA[step] = (gr < M && gk < K) ? Ap["
        << (v.ta ? "size_t(gk) * size_t(M) + size_t(gr)" : "size_t(gr) * size_t(K) + size_t(gk)")
        << "] : hzero;\n"
        << "          const int br = idx >> 6, bc = idx & 63;\n"
        << "          const int gkB = kn + br, gcB = col0 + bc;\n"
        << "          regB[step] = (gkB < K && gcB < N) ? Bp["
        << (v.tb ? "size_t(gcB) * size_t(K) + size_t(gkB)" : "size_t(gkB) * size_t(N) + size_t(gcB)")
        << "] : hzero;\n"
        << "        }\n"
        << "      }\n"
        << "    }\n"
        << "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, " << ty << ", nvcuda::wmma::row_major> a0, a1;\n"
        << "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, " << ty << ", nvcuda::wmma::row_major> b0, b1;\n"
        << "    nvcuda::wmma::load_matrix_sync(a0, &sA[cur][wy +  0][0], 24);\n"
        << "    nvcuda::wmma::load_matrix_sync(a1, &sA[cur][wy + 16][0], 24);\n"
        << "    nvcuda::wmma::load_matrix_sync(b0, &sB[cur][0][wx +  0], 72);\n"
        << "    nvcuda::wmma::load_matrix_sync(b1, &sB[cur][0][wx + 16], 72);\n"
        << "    nvcuda::wmma::mma_sync(c00, a0, b0, c00);\n"
        << "    nvcuda::wmma::mma_sync(c01, a0, b1, c01);\n"
        << "    nvcuda::wmma::mma_sync(c10, a1, b0, c10);\n"
        << "    nvcuda::wmma::mma_sync(c11, a1, b1, c11);\n"
        << "    if (kn < K) {\n"
        << "      if (vec_nxt) {\n"
        << "        const int ar = tid >> 1, ac = (tid & 1) << 3;\n"
        << "        wb_cu_ld128(&sA[nxt][ar][ac], regA);\n";
    if (!v.tb) {
      out << "        const int br = tid >> 3, bc = (tid & 7) << 3;\n"
          << "        wb_cu_ld128(&sB[nxt][br][bc], regB);\n";
    } else {
      out << "        const int gc = tid >> 1, gk8 = (tid & 1) << 3;\n"
          << "        for (int q = 0; q < 8; ++q) sB[nxt][gk8 + q][gc] = regB[q];\n";
    }
    out << "      } else {\n"
        << "        for (int step = 0; step < 8; ++step) {\n"
        << "          const int idx = tid + step * 128;\n"
        << "          sA[nxt][idx >> 4][idx & 15] = regA[step];\n"
        << "          sB[nxt][idx >> 6][idx & 63] = regB[step];\n"
        << "        }\n"
        << "      }\n"
        << "    }\n"
        << "    __syncthreads();\n"
        << "    cur = nxt;\n"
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
  if (is_bf16) {
    out << "#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800\n\n";
  }
}

// Emit fused STABLE division-leaf CUDA kernel (C: 4M, H: 16M) for FP32, WMMA FP16, and WMMA BF16!
inline void emit_cu_leaf_stable_kernel(std::ostringstream& out,
                                       const std::string& fn_name,
                                       int prec_mode,  // 0=fp32, 1=wmma_f16, 2=wmma_bf16
                                       int d, bool transA, bool transB,
                                       const Mat& U, const Mat& V, const Mat& W) {
  auto terms = codegen_detail::extract_stable_terms(U, V, W, d);
  if (prec_mode == 0) {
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

  // WMMA (FP16 or BF16)->FP32 STABLE Leaf Kernel (64x64 CTA, 4 warps = 128 threads, grid.z = d)
  const bool is_bf16 = (prec_mode == 2);
  const char* ty = is_bf16 ? "__nv_bfloat16" : "__half";
  const char* cvt = is_bf16 ? "__float2bfloat16" : "__float2half";
  const char* to_f32 = is_bf16 ? "__bfloat162float" : "__half2float";
  if (is_bf16) {
    out << "#if WB_HAS_CUDA_BF16\n";
  }
  out << "__global__ void " << fn_name << "(\n"
      << "    const " << ty << "* __restrict__ A,\n"
      << "    const " << ty << "* __restrict__ B,\n"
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
      << "  __shared__ " << ty << " sA[64][24], sB[16][72];\n"
      << "  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;\n"
      << "  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);\n"
      << "  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);\n"
      << "  const " << ty << " hzero = " << cvt << "(0.0f);\n"
      << "  auto run_pair = [&](int cA, int cB, bool neg) {\n"
      << "    const " << ty << "* Ap = A + size_t(cA) * sA_p;\n"
      << "    const " << ty << "* Bp = B + size_t(cB) * sB_p;\n"
      << "    for (int k0 = 0; k0 < K; k0 += 16) {\n"
      << "      for (int step = 0; step < 8; ++step) {\n"
      << "        const int idx = tid + step * 128;\n"
      << "        const int ar = idx >> 4, ac = idx & 15;\n"
      << "        const int gr = row0 + ar, gk = k0 + ac;\n"
      << "        " << ty << " va = (gr < M && gk < K) ? Ap["
      << (transA ? "size_t(gk) * size_t(M) + size_t(gr)" : "size_t(gr) * size_t(K) + size_t(gk)")
      << "] : hzero;\n"
      << "        sA[ar][ac] = neg ? " << cvt << "(-" << to_f32 << "(va)) : va;\n"
      << "        const int br = idx >> 6, bc = idx & 63;\n"
      << "        const int gkB = k0 + br, gcB = col0 + bc;\n"
      << "        sB[br][bc] = (gkB < K && gcB < N) ? Bp["
      << (transB ? "size_t(gcB) * size_t(K) + size_t(gkB)" : "size_t(gkB) * size_t(N) + size_t(gcB)")
      << "] : hzero;\n"
      << "      }\n"
      << "      __syncthreads();\n"
      << "      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, " << ty << ", nvcuda::wmma::row_major> a0, a1;\n"
      << "      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, " << ty << ", nvcuda::wmma::row_major> b0, b1;\n"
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
  if (is_bf16) {
    out << "#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800\n\n";
  }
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
  const auto cse_p = codegen_detail::emit_lincomb_block_cse(M_pack, "x", "float", "  ");
  out << cse_p.decls;
  for (const auto& blk : dec.blocks) {
    const int n = blk.mat_n, n2 = n * n;
    for (int comp = 0; comp < blk.delta; ++comp) {
      for (int p = 0; p < n; ++p)
        for (int q = 0; q < n; ++q) {
          int row = blk.f_offset + comp * n2 + p * n + q;
          if (n == 1) {
            out << "  dst[" << row << "ULL * plane + pos] = ";
          } else {
            out << "  dst[" << (blk.f_offset + comp * n2) << "ULL * plane + (size_t(r) * " << n
                << "ULL + " << p << "ULL) * (size_t(C) * " << n << "ULL) + (size_t(c) * " << n
                << "ULL + " << q << "ULL)] = ";
          }
          if (dst_fp16) out << "__float2half(" << cse_p.exprs[row] << ");\n";
          else          out << cse_p.exprs[row] << ";\n";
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
  const auto cse_u = codegen_detail::emit_lincomb_block_cse(M_out, "y", "float", "  ");
  out << cse_u.decls;
  if (rm_output) {
    out << "  const size_t rm_base = size_t(r) * (size_t(C) * " << d << "ULL) + size_t(c);\n";
  }
  for (int i = 0; i < d; ++i) {
    out << "  {\n"
        << "    const size_t off = " << (rm_output ? ("rm_base + " + std::to_string(i) + "ULL * size_t(C)")
                                                   : (std::to_string(i) + "ULL * plane + pos")) << ";\n"
        << "    const float v = " << cse_u.exprs[i] << ";\n";
    if (polar_phi_inv) {
      out << "    dst[off] = v;\n";
    } else {
      out << "    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);\n";
    }
    out << "  }\n";
  }
  out << "}\n\n";
}

// Emit CUDA MIN_MUL bridges (RM -> U/W, SoA -> V persistent, Q -> RM, Q -> SoA; FP32, FP16, & BF16)
inline void emit_cu_minmul_bridges(std::ostringstream& out, const std::string& slug,
                                   int d, const BilinearPlan& mp) {
  auto emit_rm_prep = [&](const std::string& fn, int dst_mode, const Mat& M_lin) {
    const char* dty = (dst_mode == 2) ? "__nv_bfloat16" : (dst_mode == 1 ? "__half" : "float");
    const char* cvt = (dst_mode == 2) ? "__float2bfloat16" : (dst_mode == 1 ? "__float2half" : "");
    if (dst_mode == 2) out << "#if WB_HAS_CUDA_BF16\n";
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
          << (cvt[0] ? (std::string(cvt) + "(" + expr + ")") : expr) << ";\n";
    }
    out << "}\n";
    if (dst_mode == 2) out << "#endif\n";
    out << "\n";
  };
  auto emit_soa_prep = [&](const std::string& fn, int dst_mode, const Mat& M_lin) {
    const char* dty = (dst_mode == 2) ? "__nv_bfloat16" : (dst_mode == 1 ? "__half" : "float");
    const char* cvt = (dst_mode == 2) ? "__float2bfloat16" : (dst_mode == 1 ? "__float2half" : "");
    if (dst_mode == 2) out << "#if WB_HAS_CUDA_BF16\n";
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
          << (cvt[0] ? (std::string(cvt) + "(" + expr + ")") : expr) << ";\n";
    }
    out << "}\n";
    if (dst_mode == 2) out << "#endif\n";
    out << "\n";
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

  emit_rm_prep("wb_cuda_rm_to_minmul_U_" + slug + "_f16", 1, mp.U);
  emit_rm_prep("wb_cuda_rm_to_minmul_W_" + slug + "_f16", 1, mp.W);
  emit_rm_prep("wb_cuda_rm_to_minmul_U_" + slug + "_bf16", 2, mp.U);
  emit_rm_prep("wb_cuda_rm_to_minmul_W_" + slug + "_bf16", 2, mp.W);
  emit_rm_prep("wb_cuda_rm_to_minmul_U_" + slug + "_f32", 0, mp.U);
  emit_rm_prep("wb_cuda_rm_to_minmul_W_" + slug + "_f32", 0, mp.W);
  emit_soa_prep("wb_cuda_soa_to_minmul_U_" + slug + "_f32", 0, mp.U);
  emit_soa_prep("wb_cuda_soa_to_minmul_V_" + slug + "_f32_to_f16", 1, mp.V);
  emit_soa_prep("wb_cuda_soa_to_minmul_V_" + slug + "_f32_to_bf16", 2, mp.V);
  emit_soa_prep("wb_cuda_soa_to_minmul_V_" + slug + "_f32", 0, mp.V);
  emit_soa_prep("wb_cuda_soa_to_minmul_W_" + slug + "_f32", 0, mp.W);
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
      << "#include <cuda_bf16.h>\n"
      << "#include <mma.h>\n"
      << "#endif\n"
      << "#include <cmath>\n"
      << "#include <cstddef>\n"
      << "#include <cstdint>\n"
      << "#include <cstring>\n\n"
      << "#if defined(WB_CUDA_HOST_MOCK)\n"
      << "#if defined(WB_CUDA_HOST_MOCK_HAS_BF16)\n"
      << "#define WB_HAS_CUDA_BF16 1\n"
      << "#else\n"
      << "#define WB_HAS_CUDA_BF16 0\n"
      << "#endif\n"
      << "#elif !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)\n"
      << "#define WB_HAS_CUDA_BF16 1\n"
      << "#else\n"
      << "#define WB_HAS_CUDA_BF16 0\n"
      << "#endif\n\n"
      << "// 128-bit aligned vector load/store (compiles to LDG.E.128 / STS.128 on nvcc; UB-free on host mock!)\n"
      << "#if defined(__CUDA_ARCH__)\n"
      << "__device__ __forceinline__ void wb_cu_ld128(__half* dst8, const __half* src8) {\n"
      << "  *reinterpret_cast<uint4*>(dst8) = *reinterpret_cast<const uint4*>(src8);\n"
      << "}\n"
      << "#if WB_HAS_CUDA_BF16\n"
      << "__device__ __forceinline__ void wb_cu_ld128(__nv_bfloat16* dst8, const __nv_bfloat16* src8) {\n"
      << "  *reinterpret_cast<uint4*>(dst8) = *reinterpret_cast<const uint4*>(src8);\n"
      << "}\n"
      << "#endif\n"
      << "#else\n"
      << "inline void wb_cu_ld128(__half* dst8, const __half* src8) {\n"
      << "  std::memcpy(dst8, src8, 16);\n"
      << "}\n"
      << "#if WB_HAS_CUDA_BF16\n"
      << "inline void wb_cu_ld128(__nv_bfloat16* dst8, const __nv_bfloat16* src8) {\n"
      << "  std::memcpy(dst8, src8, 16);\n"
      << "}\n"
      << "#endif\n"
      << "#endif\n\n"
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
      << "inline dim3 wb_cuda_block_1d() { return dim3(256U, 1U, 1U); }\n"
      << "inline dim3 wb_cuda_grid_herk_wmma(uint32_t G, uint32_t planes) {\n"
      << "  return dim3(wb_herk_tri_tiles(G, 64U), 1U, planes);\n"
      << "}\n"
      << "inline dim3 wb_cuda_grid_herk_fp32(uint32_t G, uint32_t planes) {\n"
      << "  return dim3(wb_herk_tri_tiles(G, 32U), 1U, planes);\n"
      << "}\n"
      << "inline dim3 wb_cuda_grid_aol_scales(uint32_t G) {\n"
      << "  return dim3(G, 1U, 1U);\n"
      << "}\n"
      << "inline dim3 wb_cuda_grid_nvfp4(uint32_t M, uint32_t N, uint32_t planes) {\n"
      << "  return wb_cuda_grid_fp32(M, N, planes);\n"
      << "}\n\n"
      << subbyte_v09::emit_v09_cuda_nvfp4_runtime() << "\n"

      // Utility kernels: cast, axpby, sum_sq, generic RM<->SoA, Spinor C^2 bridges
      << "__global__ void wb_cuda_cast_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, uint32_t count) {\n"
      << "  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  if (i < count) dst[i] = __float2half(src[i]);\n"
      << "}\n\n"
      << "#if WB_HAS_CUDA_BF16\n"
      << "__global__ void wb_cuda_cast_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, uint32_t count) {\n"
      << "  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  if (i < count) dst[i] = __float2bfloat16(src[i]);\n"
      << "}\n\n"
      << "__global__ void wb_cuda_rm_to_soa_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  const uint32_t D = p.n * p.K_a;\n"
      << "  if (r >= p.M || col >= D) return;\n"
      << "  const uint32_t comp = col / p.K_a, k = col - comp * p.K_a;\n"
      << "  dst[size_t(comp) * size_t(p.M) * size_t(p.K_a) + size_t(r) * size_t(p.K_a) + size_t(k)] = __float2bfloat16(src[size_t(r) * size_t(D) + size_t(col)]);\n"
      << "}\n"
      << "#endif\n\n"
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
      << "}\n\n"
      << "// Phase 6B: CUDA Gauss 3M Spinor Bridges (RM [M, 4*K_s] <-> 3M [3, M, 2*K_s])\n"
      << "__global__ void wb_cuda_spinor_rm_to_3m_U_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;\n"
      << "  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;\n"
      << "  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);\n"
      << "  const float r0 = src[base + 0ULL * p.K_a], i0 = src[base + 1ULL * p.K_a];\n"
      << "  const float r1 = src[base + 2ULL * p.K_a], i1 = src[base + 3ULL * p.K_a];\n"
      << "  dst[0ULL * plane + idx2 + 0] = __float2half(r0); dst[0ULL * plane + idx2 + 1] = __float2half(r1);\n"
      << "  dst[1ULL * plane + idx2 + 0] = __float2half(i0); dst[1ULL * plane + idx2 + 1] = __float2half(i1);\n"
      << "  dst[2ULL * plane + idx2 + 0] = __float2half(r0 + i0); dst[2ULL * plane + idx2 + 1] = __float2half(r1 + i1);\n"
      << "}\n\n"
      << "__global__ void wb_cuda_spinor_rm_to_3m_W_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;\n"
      << "  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;\n"
      << "  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);\n"
      << "  const float r0 = src[base + 0ULL * p.K_a], i0 = src[base + 1ULL * p.K_a];\n"
      << "  const float r1 = src[base + 2ULL * p.K_a], i1 = src[base + 3ULL * p.K_a];\n"
      << "  dst[0ULL * plane + idx2 + 0] = __float2half(r0 - i0); dst[0ULL * plane + idx2 + 1] = __float2half(r1 - i1);\n"
      << "  dst[1ULL * plane + idx2 + 0] = __float2half(-r0 - i0); dst[1ULL * plane + idx2 + 1] = __float2half(-r1 - i1);\n"
      << "  dst[2ULL * plane + idx2 + 0] = __float2half(i0); dst[2ULL * plane + idx2 + 1] = __float2half(i1);\n"
      << "}\n\n"
      << "__global__ void wb_cuda_spinor_3m_W_to_rm_f32(const float* __restrict__ Q3, float* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;\n"
      << "  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;\n"
      << "  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);\n"
      << "  const float q0a = Q3[0ULL*plane + idx2 + 0], q0b = Q3[0ULL*plane + idx2 + 1];\n"
      << "  const float q1a = Q3[1ULL*plane + idx2 + 0], q1b = Q3[1ULL*plane + idx2 + 1];\n"
      << "  const float q2a = Q3[2ULL*plane + idx2 + 0], q2b = Q3[2ULL*plane + idx2 + 1];\n"
      << "  const float vals[4] = {q0a - q1a, q2a - q0a - q1a, q0b - q1b, q2b - q0b - q1b};\n"
      << "  for (uint32_t c = 0; c < 4U; ++c) {\n"
      << "    const size_t off = base + size_t(c) * size_t(p.K_a);\n"
      << "    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);\n"
      << "  }\n"
      << "}\n\n"
      << "__global__ void wb_cuda_spinor_3m_U_to_rm_f32(const float* __restrict__ Q3, float* __restrict__ dst, WbBridgeParams p) {\n"
      << "  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;\n"
      << "  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;\n"
      << "  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;\n"
      << "  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);\n"
      << "  const float q0a = Q3[0ULL*plane + idx2 + 0], q0b = Q3[0ULL*plane + idx2 + 1];\n"
      << "  const float q1a = Q3[1ULL*plane + idx2 + 0], q1b = Q3[1ULL*plane + idx2 + 1];\n"
      << "  const float q2a = Q3[2ULL*plane + idx2 + 0], q2b = Q3[2ULL*plane + idx2 + 1];\n"
      << "  const float vals[4] = {q0a + q2a, q1a + q2a, q0b + q2b, q1b + q2b};\n"
      << "  for (uint32_t c = 0; c < 4U; ++c) {\n"
      << "    const size_t off = base + size_t(c) * size_t(p.K_a);\n"
      << "    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);\n"
      << "  }\n"
      << "}\n\n";

  // Batched real GEMMs (FP32 + WMMA Tensor Core FP16->FP32 + Native BF16->FP32)
  detail::emit_cu_batch_gemm_fp32(out);
  detail::emit_cu_batch_gemm_wmma(out, false);
  detail::emit_cu_batch_gemm_wmma(out, true);

  // Per-algebra kernels
  for (const auto& t : targets) {
    const int d = t.spec.dim;
    const std::string& s = t.slug;
    out << "// ----------------------------------------------------------------------------\n"
        << "// CUDA Algebra: " << t.spec.name << " (dim=" << d << ", sig=" << t.dec.signature() << ")\n"
        << "// ----------------------------------------------------------------------------\n\n";
    if (is_direct_division_leaf(t.dec)) {
      const auto& sp = t.stable_plan;
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_fwd_" + s + "_fp32", 0, d, false, false, sp.U, sp.V, sp.W);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dA_" + s + "_fp32", 0, d, false, true, sp.W, sp.V, sp.U);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dB_" + s + "_fp32", 0, d, true, false, sp.U, sp.W, sp.V);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_fwd_" + s + "_wmma_f16", 1, d, false, false, sp.U, sp.V, sp.W);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dA_" + s + "_wmma_f16", 1, d, false, true, sp.W, sp.V, sp.U);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dB_" + s + "_wmma_f16", 1, d, true, false, sp.U, sp.W, sp.V);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_fwd_" + s + "_wmma_bf16", 2, d, false, false, sp.U, sp.V, sp.W);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dA_" + s + "_wmma_bf16", 2, d, false, true, sp.W, sp.V, sp.U);
      detail::emit_cu_leaf_stable_kernel(out, "wb_cuda_gemm_bwd_dB_" + s + "_wmma_bf16", 2, d, true, false, sp.U, sp.W, sp.V);
      detail::emit_cu_minmul_bridges(out, s, d, t.minmul_plan);
      if (s == "h") {
        v011_ext::emit_v11_cuda_qat_pack_h(out, t.minmul_plan);
      }
      polar_v08::emit_polar_v08_cuda_leaf(out, s, d, sp);
      gram_ns_v12::emit_gram_ns_v12_cuda_leaf(out, s, d, sp);
      subbyte_v09::emit_v09_cuda_nvfp4_leaf(out, s, d, sp);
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

      if (blk.div_alg == DivAlg::C && blk.mat_n == 2) {
        Mat M_phi = t.dec.F;
        for (int r = 0; r < d; ++r) for (int c = 0; c < d; ++c) M_phi(r, c) *= blk.scale_alpha;
        const auto cse_phi = codegen_detail::emit_lincomb_block_cse(M_phi, "x", "float", "  ");
        out << "__global__ void wb_cuda_phi_pack_3m_" << s << "_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {\n"
            << "  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;\n"
            << "  if (r >= R || c >= C) return;\n"
            << "  const size_t plane = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c), cplane = 4ULL * plane;\n";
        for (int i = 0; i < d; ++i) out << "  const float x" << i << " = src[" << i << "ULL * plane + pos];\n";
        out << cse_phi.decls;
        for (int k = 0; k < 8; ++k) out << "  const float m" << k << " = " << cse_phi.exprs[k] << ";\n";
        for (int p = 0; p < 2; ++p) for (int q = 0; q < 2; ++q) {
          int re = p * 2 + q, im = 4 + p * 2 + q;
          std::string idx = "(size_t(r) * 2ULL + " + std::to_string(p) + "ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + " + std::to_string(q) + "ULL)";
          out << "  dst[0ULL * cplane + " << idx << "] = __float2half(m" << re << ");\n"
              << "  dst[1ULL * cplane + " << idx << "] = __float2half(m" << im << ");\n"
              << "  dst[2ULL * cplane + " << idx << "] = __float2half(m" << re << " + m" << im << ");\n";
        }
        out << "}\n\n";

        Mat M_out(d, d, 0.0);
        for (int row = 0; row < d; ++row)
          for (int i = 0; i < d; ++i) M_out(i, row) = t.dec.F(row, i) * blk.scale_alpha;
        const auto cse_o = codegen_detail::emit_lincomb_block_cse(M_out, "y", "float", "  ");
        out << "__global__ void wb_cuda_wbunpack_3m_UV_" << s << "_f32(const float* __restrict__ Q3, float* __restrict__ dst, WbGemmParams p) {\n"
            << "  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;\n"
            << "  if (r >= p.M || c >= p.N) return;\n"
            << "  const size_t plane = size_t(p.M) * size_t(p.N), pos = size_t(r) * size_t(p.N) + size_t(c), cplane = 4ULL * plane;\n";
        for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) {
          std::string idx = "(size_t(r) * 2ULL + " + std::to_string(a) + "ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + " + std::to_string(b) + "ULL)";
          out << "  const float y" << (a * 2 + b) << " = Q3[0ULL*cplane + " << idx << "] + Q3[2ULL*cplane + " << idx << "];\n"
              << "  const float y" << (4 + a * 2 + b) << " = Q3[1ULL*cplane + " << idx << "] + Q3[2ULL*cplane + " << idx << "];\n";
        }
        out << cse_o.decls;
        for (int i = 0; i < d; ++i) {
          out << "  { const size_t off = " << i << "ULL * plane + pos; const float v = " << cse_o.exprs[i]
              << "; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }\n";
        }
        out << "}\n\n";
      }
    }
  }

  // Phase 12 (v0.12): Real Dense (d=1, slug "r") SYRK Upper-Triangle Halving + Fused mm_add + Gram Newton-Schulz
  {
    const BilinearPlan r_plan = gram_ns_v12::make_real_scalar_plan();
    polar_v08::emit_polar_v08_cuda_leaf(out, "r", 1, r_plan);
    gram_ns_v12::emit_gram_ns_v12_cuda_leaf(out, "r", 1, r_plan);
  }

  for (const auto& rt : rtargets) {
    detail::emit_cu_radical_kernels(out, rt);
  }
  return out.str();
}

// ============================================================================
// Optional cuBLAS Strided-Batched Plug-In + Zero-Sync On-GPU C4-POLAR PolarNS5
// Captures 100% of NVIDIA cuBLAS SASS/WGMMA efficiency behind our exact
// Maehara-Murota / Howell-Lafon / Bremner algebraic pack & bridge kernels!
// ============================================================================
inline std::string emit_wedderburn_cuda_cublas_cuh() {
  std::ostringstream out;
  out << "#pragma once\n"
      << "// ============================================================================\n"
      << "// wedderburn-gemm — Optional cuBLAS Strided-Batched Plug-In & GPU C4-POLAR\n"
      << "// Contract Version: v0.5-cuda (link with -lcublas on NVIDIA sm_70..sm_120)\n"
      << "// Plugs cublasGemmStridedBatchedEx directly behind wedderburn_cuda.cuh!\n"
      << "// ============================================================================\n\n"
      << "#include \"wedderburn_cuda.cuh\"\n"
      << "#if !defined(WB_CUDA_HOST_MOCK)\n"
      << "#include <cublas_v2.h>\n"
      << "#endif\n"
      << "#include <algorithm>\n\n"
      << "namespace wb_cuda {\n\n"
      << "// Row-Major Strided-Batched GEMM via cuBLAS Column-Major transpose trick:\n"
      << "//   C_rm[b, M, N] = alpha * opA(A_rm[b]) * opB(B_rm[b]) + beta * C_rm[b, M, N]\n"
      << "//   <=> C_cm^T[N, M] = alpha * opB(B_cm^T) * opA(A_cm^T) + beta * C_cm^T[N, M]\n"
      << "inline cublasStatus_t cublas_batch_gemm(\n"
      << "    cublasHandle_t handle, bool transA, bool transB, bool fp16,\n"
      << "    uint32_t M, uint32_t N, uint32_t K, float alpha,\n"
      << "    const void* A, const void* B, float beta, float* C, uint32_t batch) {\n"
      << "  const cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;\n"
      << "  const cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;\n"
      << "  const int ldA = transA ? int(M) : int(K);\n"
      << "  const int ldB = transB ? int(K) : int(N);\n"
      << "  const long long stA = (long long)M * (long long)K;\n"
      << "  const long long stB = (long long)K * (long long)N;\n"
      << "  const long long stC = (long long)M * (long long)N;\n"
      << "  const cudaDataType_t in_ty = fp16 ? CUDA_R_16F : CUDA_R_32F;\n"
      << "  return cublasGemmStridedBatchedEx(\n"
      << "      handle, opB, opA, int(N), int(M), int(K),\n"
      << "      &alpha, B, in_ty, ldB, stB, A, in_ty, ldA, stA,\n"
      << "      &beta, C, CUDA_R_32F, int(N), stC, int(batch),\n"
      << "      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);\n"
      << "}\n\n"
      << "// Phase 11 (v0.11): Native BF16 Strided-Batched GEMM via cuBLAS (sm_80..sm_120a B200, max 3.4e38!)\n"
      << "#if WB_HAS_CUDA_BF16\n"
      << "inline cublasStatus_t cublas_batch_gemm_bf16(\n"
      << "    cublasHandle_t handle, bool transA, bool transB,\n"
      << "    uint32_t M, uint32_t N, uint32_t K, float alpha,\n"
      << "    const __nv_bfloat16* A, const __nv_bfloat16* B, float beta, float* C, uint32_t batch) {\n"
      << "  const cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;\n"
      << "  const cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;\n"
      << "  const int ldA = transA ? int(M) : int(K);\n"
      << "  const int ldB = transB ? int(K) : int(N);\n"
      << "  const long long stA = (long long)M * (long long)K;\n"
      << "  const long long stB = (long long)K * (long long)N;\n"
      << "  const long long stC = (long long)M * (long long)N;\n"
      << "  return cublasGemmStridedBatchedEx(\n"
      << "      handle, opB, opA, int(N), int(M), int(K),\n"
      << "      &alpha, B, CUDA_R_16BF, ldB, stB, A, CUDA_R_16BF, ldA, stA,\n"
      << "      &beta, C, CUDA_R_32F, int(N), stC, int(batch),\n"
      << "      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);\n"
      << "}\n"
      << "#endif\n\n"
      << "// Exact 4M Complex GEMM via cuBLAS (op: 0=fwd NN, 1=bwd_dA NT [conj B], 2=bwd_dB TN [conj A])\n"
      << "inline void cublas_complex_gemm(cublasHandle_t handle, int op, bool fp16,\n"
      << "                                uint32_t M, uint32_t N, uint32_t K,\n"
      << "                                float alpha, const void* A, const void* B, float beta, float* C) {\n"
      << "  const size_t ein = fp16 ? 2 : 4;\n"
      << "  const size_t sA = size_t(M) * K * ein, sB = size_t(K) * N * ein, sC = size_t(M) * N;\n"
      << "  const char* A0 = (const char*)A; const char* A1 = A0 + sA;\n"
      << "  const char* B0 = (const char*)B; const char* B1 = B0 + sB;\n"
      << "  float* C0 = C; float* C1 = C + sC;\n"
      << "  const bool tA = (op == 2), tB = (op == 1);\n"
      << "  if (op == 0) {\n"
      << "    // (A0 + i A1)(B0 + i B1) = (A0 B0 - A1 B1) + i(A0 B1 + A1 B0)\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B0, beta, C0, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K, -alpha, A1, B1, 1.0f, C0, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B1, beta, C1, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A1, B0, 1.0f, C1, 1U);\n"
      << "  } else if (op == 1) {\n"
      << "    // dC * B^H = (A0 B0^T + A1 B1^T) + i(A1 B0^T - A0 B1^T)\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B0, beta, C0, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A1, B1, 1.0f, C0, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A1, B0, beta, C1, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K, -alpha, A0, B1, 1.0f, C1, 1U);\n"
      << "  } else {\n"
      << "    // A^H * dC = (A0^T B0 + A1^T B1) + i(A0^T B1 - A1^T B0)\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B0, beta, C0, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A1, B1, 1.0f, C0, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K,  alpha, A0, B1, beta, C1, 1U);\n"
      << "    cublas_batch_gemm(handle, tA, tB, fp16, M, N, K, -alpha, A1, B0, 1.0f, C1, 1U);\n"
      << "  }\n"
      << "}\n\n"
      << "// Generic Maehara-Murota Wedderburn Block-Group Dispatcher via cuBLAS Tensor Cores!\n"
      << "// Works for R[D4], Cl(3,0), Cl(3,0)->C^2, Dual, 2D/3D PGA, and any custom .wb algebra!\n"
      << "inline void cublas_groups_gemm(cublasHandle_t handle,\n"
      << "                               const WbBlockGroupDesc* groups, uint32_t ng,\n"
      << "                               int op, bool fp16, const void* pA, const void* pB,\n"
      << "                               float* pC, WbGemmParams par) {\n"
      << "  const size_t ein = fp16 ? 2 : 4;\n"
      << "  const size_t eA = size_t(par.M) * par.K, eB = size_t(par.K) * par.N, eC = size_t(par.M) * par.N;\n"
      << "  const bool tA = (op == 2), tB = (op == 1);\n"
      << "  for (uint32_t g = 0; g < ng; ++g) {\n"
      << "    const auto& grp = groups[g];\n"
      << "    const uint32_t n = grp.mat_n;\n"
      << "    const char* a_ptr = (const char*)pA + size_t(grp.f_offset) * eA * ein;\n"
      << "    const char* b_ptr = (const char*)pB + size_t(grp.f_offset) * eB * ein;\n"
      << "    float* c_ptr = pC + size_t(grp.f_offset) * eC;\n"
      << "    if (grp.div_type == WbDivType::R) {\n"
      << "      cublas_batch_gemm(handle, tA, tB, fp16, par.M * n, par.N * n, par.K * n,\n"
      << "                        par.alpha, a_ptr, b_ptr, par.beta, c_ptr, grp.batch_count);\n"
      << "    } else if (grp.div_type == WbDivType::C) {\n"
      << "      cublas_complex_gemm(handle, op, fp16, par.M * n, par.N * n, par.K * n,\n"
      << "                          par.alpha, a_ptr, b_ptr, par.beta, c_ptr);\n"
      << "    }\n"
      << "  }\n"
      << "}\n\n"
      << "#if !defined(WB_CUDA_HOST_MOCK)\n"
      << "// Zero-CPU-Sync On-GPU CUDA C4-POLAR PolarNS5 for Quaternion H (exact FP32 via cuBLAS 8M or FP16)\n"
      << "// Workspace sizes (floats): X/Xn [4*Ka*Na], A/A2/M [4*r*r], U8/V8 [8*max(Ka*Na, r*r)], Q8 [8*max(Ka*Na, r*r)],\n"
      << "//   tmp_part [256], tmp_sum [1] (where r = min(Ka, Na)).\n"
      << "inline void polar_ns5_h_cublas_f32(cublasHandle_t handle, const float* d_W, float* d_U,\n"
      << "                                   uint32_t Ka, uint32_t Na,\n"
      << "                                   float* d_X, float* d_Xn, float* d_A, float* d_A2, float* d_M,\n"
      << "                                   float* d_U8, float* d_V8, float* d_Q8,\n"
      << "                                   float* d_part, float* d_sum, float eps_ns = 1e-7f) {\n"
      << "  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;\n"
      << "  const uint32_t total = 4U * Ka * Na;\n"
      << "  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));\n"
      << "  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);\n"
      << "  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);\n"
      << "  wb_cuda_polar_pack_h_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_W, d_X, d_sum, {Ka, Na, eps_ns});\n"
      << "  const uint32_t r = std::min(Ka, Na), rr = 4U * r * r;\n"
      << "  auto run_h = [&](int op, const float* inA, const float* inB, float* outC, uint32_t m, uint32_t n, uint32_t k, float a, float b) {\n"
      << "    if (handle != nullptr && d_U8 != nullptr && d_V8 != nullptr && d_Q8 != nullptr) {\n"
      << "      // 2x fewer FLOPs via exact Howell-Lafon 8M FP32 on cuBLAS Strided-Batched!\n"
      << "      if (op == 0) {\n"
      << "        wb_cuda_soa_to_minmul_U_h_f32<<<wb_cuda_grid_1d(m * k), wb_cuda_block_1d()>>>(inA, d_U8, m * k);\n"
      << "        wb_cuda_soa_to_minmul_V_h_f32<<<wb_cuda_grid_1d(k * n), wb_cuda_block_1d()>>>(inB, d_V8, k * n);\n"
      << "        cublas_batch_gemm(handle, false, false, false, m, n, k, 1.0f, d_U8, d_V8, 0.0f, d_Q8, 8U);\n"
      << "        wb_cuda_recombine_W_h_f32<<<wb_cuda_grid_1d(m * n), wb_cuda_block_1d()>>>(d_Q8, outC, {m, n, k, a, b});\n"
      << "      } else if (op == 1) {\n"
      << "        wb_cuda_soa_to_minmul_W_h_f32<<<wb_cuda_grid_1d(m * k), wb_cuda_block_1d()>>>(inA, d_U8, m * k);\n"
      << "        wb_cuda_soa_to_minmul_V_h_f32<<<wb_cuda_grid_1d(n * k), wb_cuda_block_1d()>>>(inB, d_V8, n * k);\n"
      << "        cublas_batch_gemm(handle, false, true, false, m, n, k, 1.0f, d_U8, d_V8, 0.0f, d_Q8, 8U);\n"
      << "        wb_cuda_recombine_U_h_f32<<<wb_cuda_grid_1d(m * n), wb_cuda_block_1d()>>>(d_Q8, outC, {m, n, k, a, b});\n"
      << "      } else {\n"
      << "        wb_cuda_soa_to_minmul_U_h_f32<<<wb_cuda_grid_1d(k * m), wb_cuda_block_1d()>>>(inA, d_U8, k * m);\n"
      << "        wb_cuda_soa_to_minmul_W_h_f32<<<wb_cuda_grid_1d(k * n), wb_cuda_block_1d()>>>(inB, d_V8, k * n);\n"
      << "        cublas_batch_gemm(handle, true, false, false, m, n, k, 1.0f, d_U8, d_V8, 0.0f, d_Q8, 8U);\n"
      << "        wb_cuda_recombine_V_h_f32<<<wb_cuda_grid_1d(m * n), wb_cuda_block_1d()>>>(d_Q8, outC, {m, n, k, a, b});\n"
      << "      }\n"
      << "    } else if (op == 0) {\n"
      << "      wb_cuda_gemm_fwd_h_fp32<<<wb_cuda_grid_fp32(m, n, 4U), wb_cuda_block_fp32()>>>(inA, inB, outC, {m, n, k, a, b});\n"
      << "    } else if (op == 1) {\n"
      << "      wb_cuda_gemm_bwd_dA_h_fp32<<<wb_cuda_grid_fp32(m, n, 4U), wb_cuda_block_fp32()>>>(inA, inB, outC, {m, n, k, a, b});\n"
      << "    } else {\n"
      << "      wb_cuda_gemm_bwd_dB_h_fp32<<<wb_cuda_grid_fp32(m, n, 4U), wb_cuda_block_fp32()>>>(inA, inB, outC, {m, n, k, a, b});\n"
      << "    }\n"
      << "  };\n"
      << "  for (int it = 0; it < 5; ++it) {\n"
      << "    if (Ka <= Na) {\n"
      << "      run_h(1, d_X, d_X, d_A, Ka, Ka, Na, 1.0f, 0.0f);\n"
      << "      run_h(0, d_A, d_A, d_A2, Ka, Ka, Ka, 1.0f, 0.0f);\n"
      << "      wb_cuda_axpby_f32<<<wb_cuda_grid_1d(rr), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {rr, kB, kC});\n"
      << "      cudaMemcpyAsync(d_Xn, d_X, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "      run_h(0, d_M, d_X, d_Xn, Ka, Na, Ka, 1.0f, kA);\n"
      << "    } else {\n"
      << "      run_h(2, d_X, d_X, d_A, Na, Na, Ka, 1.0f, 0.0f);\n"
      << "      run_h(0, d_A, d_A, d_A2, Na, Na, Na, 1.0f, 0.0f);\n"
      << "      wb_cuda_axpby_f32<<<wb_cuda_grid_1d(rr), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {rr, kB, kC});\n"
      << "      cudaMemcpyAsync(d_Xn, d_X, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "      run_h(0, d_X, d_M, d_Xn, Ka, Na, Na, 1.0f, kA);\n"
      << "    }\n"
      << "    std::swap(d_X, d_Xn);\n"
      << "  }\n"
      << "  wb_cuda_polar_unpack_h_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_X, d_U, {Ka, Na, 0U, 1.0f, 0.0f});\n"
      << "}\n\n"
      << "// Zero-CPU-Sync On-GPU CUDA C4-POLAR PolarNS5 for Cl(3,0) (regular OR minimal spinor module!) via cuBLAS!\n"
      << "inline void polar_ns5_cl30_cublas_f32(cublasHandle_t handle, const float* d_W, float* d_U,\n"
      << "                                      uint32_t Ka, uint32_t Na, bool spinor_module,\n"
      << "                                      float* d_X, float* d_Xn, float* d_A, float* d_A2, float* d_M,\n"
      << "                                      float* d_part, float* d_sum, float eps_ns = 1e-7f) {\n"
      << "  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;\n"
      << "  const uint32_t total = 8U * Ka * Na;\n"
      << "  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));\n"
      << "  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);\n"
      << "  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);\n"
      << "  if (spinor_module)\n"
      << "    wb_cuda_spinor_polar_pack_cl30_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_W, d_X, d_sum, {Ka, Na, eps_ns});\n"
      << "  else\n"
      << "    wb_cuda_polar_pack_cl30_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_W, d_X, d_sum, {Ka, Na, eps_ns});\n"
      << "  const uint32_t bK = 2U * Ka, bN = 2U * Na, br = std::min(bK, bN), brr = 2U * br * br;\n"
      << "  for (int it = 0; it < 5; ++it) {\n"
      << "    if (bK <= bN) {\n"
      << "      cublas_complex_gemm(handle, 1, false, bK, bK, bN, 1.0f, d_X, d_X, 0.0f, d_A);\n"
      << "      cublas_complex_gemm(handle, 0, false, bK, bK, bK, 1.0f, d_A, d_A, 0.0f, d_A2);\n"
      << "      wb_cuda_axpby_f32<<<wb_cuda_grid_1d(brr), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {brr, kB, kC});\n"
      << "      cudaMemcpyAsync(d_Xn, d_X, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "      cublas_complex_gemm(handle, 0, false, bK, bN, bK, 1.0f, d_M, d_X, kA, d_Xn);\n"
      << "    } else {\n"
      << "      cublas_complex_gemm(handle, 2, false, bN, bN, bK, 1.0f, d_X, d_X, 0.0f, d_A);\n"
      << "      cublas_complex_gemm(handle, 0, false, bN, bN, bN, 1.0f, d_A, d_A, 0.0f, d_A2);\n"
      << "      wb_cuda_axpby_f32<<<wb_cuda_grid_1d(brr), wb_cuda_block_1d()>>>(d_A, d_A2, d_M, {brr, kB, kC});\n"
      << "      cudaMemcpyAsync(d_Xn, d_X, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "      cublas_complex_gemm(handle, 0, false, bK, bN, bN, 1.0f, d_X, d_M, kA, d_Xn);\n"
      << "    }\n"
      << "    std::swap(d_X, d_Xn);\n"
      << "  }\n"
      << "  wb_cuda_polar_unpack_cl30_f32<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(d_X, d_U, {Ka, Na, 0U, 1.0f, 0.0f});\n"
      << "}\n\n"
      << "// Phase 8 (v0.8) + Phase 11 (v0.11): Zero-CPU-Sync On-GPU CUDA Polar Express (F-PE5 / AOL+PE4) + diag_shift Driver\n"
      << "inline void polar_express_h_wmma_f16(const float* d_W, float* d_U, uint32_t Ka, uint32_t Na,\n"
      << "                                     int polar_mode, int iters, bool aol_precond,\n"
      << "                                     float* d_X0_f, __half* d_X0_h, float* d_X1_f, __half* d_X1_h,\n"
      << "                                     float* d_A_f, __half* d_A_h, __half* d_B_h,\n"
      << "                                     float* d_s_aol, float* d_part, float* d_sum,\n"
      << "                                     float safety = 1.01f, float diag_shift = 0.0f) {\n"
      << "  const uint32_t total = 4U * Ka * Na, tall = (Ka > Na) ? 1U : 0U, G = tall ? Na : Ka, K_g = tall ? Ka : Na;\n"
      << "  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));\n"
      << "  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);\n"
      << "  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);\n"
      << "  wb_cuda_polar_init_h_f32_f16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(\n"
      << "      d_W, d_sum, d_X0_f, d_X0_h, {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});\n"
      << "  bool have_A = false;\n"
      << "  if (aol_precond) {\n"
      << "    wb_cuda_herk_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "        d_X0_h, d_A_f, d_A_h, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, diag_shift});\n"
      << "    wb_cuda_polar_aol_scales_h_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(\n"
      << "        d_A_f, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_a_h_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(\n"
      << "        d_A_f, d_A_h, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_x_h_f32_f16<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(\n"
      << "        d_X0_f, d_X0_h, d_s_aol, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});\n"
      << "    have_A = true;\n"
      << "  }\n"
      << "  float* xf_cur = d_X0_f; __half* xh_cur = d_X0_h;\n"
      << "  float* xf_nxt = d_X1_f; __half* xh_nxt = d_X1_h;\n"
      << "  for (int it = 0; it < iters; ++it) {\n"
      << "    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);\n"
      << "    if (!have_A) {\n"
      << "      wb_cuda_herk_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "          xh_cur, d_A_f, d_A_h, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, (it == 0) ? diag_shift : 0.0f});\n"
      << "    }\n"
      << "    have_A = false;\n"
      << "    wb_cuda_polar_b_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "        d_A_h, d_A_f, nullptr, d_B_h, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});\n"
      << "    wb_cuda_polar_x_h_wmma_f16<<<wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma()>>>(\n"
      << "        d_B_h, xh_cur, xf_cur, xf_nxt, xh_nxt, {Ka, Na, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});\n"
      << "    std::swap(xf_cur, xf_nxt); std::swap(xh_cur, xh_nxt);\n"
      << "  }\n"
      << "  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "}\n\n"
      << "// Phase 11 (v0.11): Native BF16 Zero-CPU-Sync On-GPU CUDA Polar Express (F-PE5 / AOL+PE4) + diag_shift Driver (sm_80..sm_120a)\n"
      << "inline void polar_express_h_wmma_bf16(const float* d_W, float* d_U, uint32_t Ka, uint32_t Na,\n"
      << "                                      int polar_mode, int iters, bool aol_precond,\n"
      << "                                      float* d_X0_f, __nv_bfloat16* d_X0_bf, float* d_X1_f, __nv_bfloat16* d_X1_bf,\n"
      << "                                      float* d_A_f, __nv_bfloat16* d_A_bf, __nv_bfloat16* d_B_bf,\n"
      << "                                      float* d_s_aol, float* d_part, float* d_sum,\n"
      << "                                      float safety = 1.01f, float diag_shift = 0.0f) {\n"
      << "  const uint32_t total = 4U * Ka * Na, tall = (Ka > Na) ? 1U : 0U, G = tall ? Na : Ka, K_g = tall ? Ka : Na;\n"
      << "  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));\n"
      << "  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);\n"
      << "  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);\n"
      << "  wb_cuda_polar_init_h_f32_bf16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(\n"
      << "      d_W, d_sum, d_X0_f, d_X0_bf, {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});\n"
      << "  bool have_A = false;\n"
      << "  if (aol_precond) {\n"
      << "    wb_cuda_herk_h_wmma_bf16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "        d_X0_bf, d_A_f, d_A_bf, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, diag_shift});\n"
      << "    wb_cuda_polar_aol_scales_h_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(\n"
      << "        d_A_f, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_a_h_f32_bf16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(\n"
      << "        d_A_f, d_A_bf, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_x_h_f32_bf16<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(\n"
      << "        d_X0_f, d_X0_bf, d_s_aol, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, safety, 0.0f});\n"
      << "    have_A = true;\n"
      << "  }\n"
      << "  float* xf_cur = d_X0_f; __nv_bfloat16* xbf_cur = d_X0_bf;\n"
      << "  float* xf_nxt = d_X1_f; __nv_bfloat16* xbf_nxt = d_X1_bf;\n"
      << "  for (int it = 0; it < iters; ++it) {\n"
      << "    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);\n"
      << "    if (!have_A) {\n"
      << "      wb_cuda_herk_h_wmma_bf16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "          xbf_cur, d_A_f, d_A_bf, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, (it == 0) ? diag_shift : 0.0f});\n"
      << "    }\n"
      << "    have_A = false;\n"
      << "    wb_cuda_polar_b_h_wmma_bf16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "        d_A_bf, d_A_f, nullptr, d_B_bf, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});\n"
      << "    wb_cuda_polar_x_h_wmma_bf16<<<wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma()>>>(\n"
      << "        d_B_bf, xbf_cur, xf_cur, xf_nxt, xbf_nxt, {Ka, Na, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});\n"
      << "    std::swap(xf_cur, xf_nxt); std::swap(xbf_cur, xbf_nxt);\n"
      << "  }\n"
      << "  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "}\n\n"
      << "// Phase 12 (v0.12): Zero-CPU-Sync On-GPU CUDA Real Dense SYRK Standard Polar Driver (Square m==n)\n"
      << "inline void polar_standard_r_wmma_f16(const float* d_W, float* d_U, uint32_t M, uint32_t N,\n"
      << "                                      int polar_mode, int iters, bool aol_precond,\n"
      << "                                      float* d_X0_f, __half* d_X0_h, float* d_X1_f, __half* d_X1_h,\n"
      << "                                      float* d_A_f, __half* d_A_h, __half* d_B_h,\n"
      << "                                      float* d_s_aol, float* d_part, float* d_sum,\n"
      << "                                      float safety = 1.0f, float diag_shift = 0.0f) {\n"
      << "  const uint32_t total = M * N, tall = (M > N) ? 1U : 0U, G = tall ? N : M, K_g = tall ? M : N;\n"
      << "  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));\n"
      << "  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);\n"
      << "  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);\n"
      << "  wb_cuda_polar_init_r_f32_f16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(\n"
      << "      d_W, d_sum, d_X0_f, d_X0_h, {M, N, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});\n"
      << "  bool have_A = false;\n"
      << "  if (aol_precond) {\n"
      << "    const float aol_s = (safety > 1.0f) ? safety : 1.01f;\n"
      << "    wb_cuda_syrk_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "        d_X0_h, d_A_f, d_A_h, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, diag_shift});\n"
      << "    wb_cuda_polar_aol_scales_r_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(\n"
      << "        d_A_f, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_a_r_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(\n"
      << "        d_A_f, d_A_h, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_x_r_f32_f16<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(\n"
      << "        d_X0_f, d_X0_h, d_s_aol, {M, N, G, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "    have_A = true;\n"
      << "  }\n"
      << "  float* xf_cur = d_X0_f; __half* xh_cur = d_X0_h;\n"
      << "  float* xf_nxt = d_X1_f; __half* xh_nxt = d_X1_h;\n"
      << "  for (int it = 0; it < iters; ++it) {\n"
      << "    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);\n"
      << "    if (!have_A) {\n"
      << "      wb_cuda_syrk_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "          xh_cur, d_A_f, d_A_h, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, (it == 0) ? diag_shift : 0.0f});\n"
      << "    }\n"
      << "    have_A = false;\n"
      << "    wb_cuda_polar_b_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "        d_A_h, d_A_f, nullptr, d_B_h, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});\n"
      << "    wb_cuda_polar_x_r_wmma_f16<<<wb_cuda_grid_wmma(M, N, 1U), wb_cuda_block_wmma()>>>(\n"
      << "        d_B_h, xh_cur, xf_cur, xf_nxt, xh_nxt, {M, N, G, tall, float(tr.a), float(tr.b), float(tr.c), safety, 0.0f});\n"
      << "    std::swap(xf_cur, xf_nxt); std::swap(xh_cur, xh_nxt);\n"
      << "  }\n"
      << "  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "}\n\n"
      << "// Phase 12 (v0.12): Zero-CPU-Sync On-GPU CUDA Gram Newton-Schulz Driver (Rectangular alpha > 1)\n"
      << "// Supports d=1 (Real SYRK) & d=4 (QuatH HERK), midpoint restart reset_mask=(1U<<2), and AOL R_0 reuse!\n"
      << "inline void polar_gram_h_wmma_f16(const float* d_W, float* d_U, uint32_t Ka, uint32_t Na,\n"
      << "                                  int polar_mode, int iters, bool aol_precond,\n"
      << "                                  uint32_t reset_mask,\n"
      << "                                  float* d_X0_f, __half* d_X0_h, float* d_X1_f, __half* d_X1_h,\n"
      << "                                  float* d_R0_f, __half* d_R0_h, float* d_R1_f, __half* d_R1_h,\n"
      << "                                  float* d_Z_f,  __half* d_Z_h,  float* d_Q0_f, __half* d_Q0_h,\n"
      << "                                  float* d_Q1_f, __half* d_Q1_h,\n"
      << "                                  float* d_s_aol, float* d_part, float* d_sum,\n"
      << "                                  float safety = 1.0f, float diag_shift = 0.0f) {\n"
      << "  const uint32_t total = 4U * Ka * Na, tall = (Ka > Na) ? 1U : 0U, G = tall ? Na : Ka, K_g = tall ? Ka : Na;\n"
      << "  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));\n"
      << "  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);\n"
      << "  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);\n"
      << "  wb_cuda_polar_init_h_f32_f16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(\n"
      << "      d_W, d_sum, d_X0_f, d_X0_h, {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});\n"
      << "  float* xf_cur = d_X0_f; __half* xh_cur = d_X0_h;\n"
      << "  float* xf_nxt = d_X1_f; __half* xh_nxt = d_X1_h;\n"
      << "  float* rf_cur = d_R0_f; __half* rh_cur = d_R0_h;\n"
      << "  float* rf_tmp = d_R1_f; __half* rh_tmp = d_R1_h;\n"
      << "  float* qf_cur = d_Q0_f; __half* qh_cur = d_Q0_h;\n"
      << "  float* qf_nxt = d_Q1_f; __half* qh_nxt = d_Q1_h;\n"
      << "  wb_cuda_herk_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "      xh_cur, rf_cur, rh_cur, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, diag_shift});\n"
      << "  if (aol_precond) {\n"
      << "    const float aol_s = (safety > 1.0f) ? safety : 1.01f;\n"
      << "    wb_cuda_polar_aol_scales_h_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(\n"
      << "        rf_cur, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_a_h_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(\n"
      << "        rf_cur, rh_cur, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_x_h_f32_f16<<<wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d()>>>(\n"
      << "        xf_cur, xh_cur, d_s_aol, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "  }\n"
      << "  bool q_is_eye = true;\n"
      << "  for (int it = 0; it < iters; ++it) {\n"
      << "    const bool do_reset = (it > 0) && (it < 31) && ((reset_mask & (1U << it)) != 0U);\n"
      << "    if (do_reset && !q_is_eye) {\n"
      << "      wb_cuda_polar_x_h_wmma_f16<<<wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma()>>>(\n"
      << "          qh_cur, xh_cur, xf_cur, xf_nxt, xh_nxt, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});\n"
      << "      std::swap(xf_cur, xf_nxt); std::swap(xh_cur, xh_nxt);\n"
      << "      wb_cuda_herk_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "          xh_cur, rf_cur, rh_cur, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});\n"
      << "      q_is_eye = true;\n"
      << "    }\n"
      << "    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);\n"
      << "    wb_cuda_polar_sym_mm_add_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "        rh_cur, rh_cur, rf_cur, d_Z_f, d_Z_h, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.0f, 0.0f});\n"
      << "    if (q_is_eye) {\n"
      << "      wb_cuda_polar_add_eye_h_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(\n"
      << "          d_Z_f, qf_cur, qh_cur, {G, G, G, tall, float(tr.a), 0.0f, 0.0f, 1.0f, 0.0f});\n"
      << "      q_is_eye = false;\n"
      << "    } else {\n"
      << "      wb_cuda_polar_sym_mm_add_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "          qh_cur, d_Z_h, qf_cur, qf_nxt, qh_nxt, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});\n"
      << "      std::swap(qf_cur, qf_nxt); std::swap(qh_cur, qh_nxt);\n"
      << "    }\n"
      << "    const bool next_is_reset = (it + 1 < iters) && ((it + 1) < 31) && ((reset_mask & (1U << (it + 1))) != 0U);\n"
      << "    if (it < iters - 1 && !next_is_reset) {\n"
      << "      wb_cuda_polar_sym_mm_add_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "          rh_cur, d_Z_h, rf_cur, rf_tmp, rh_tmp, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});\n"
      << "      wb_cuda_polar_sym_mm_add_h_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 4U), wb_cuda_block_wmma()>>>(\n"
      << "          d_Z_h, rh_tmp, rf_tmp, rf_cur, rh_cur, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});\n"
      << "    }\n"
      << "  }\n"
      << "  if (!q_is_eye) {\n"
      << "    wb_cuda_polar_x_h_wmma_f16<<<wb_cuda_grid_wmma(Ka, Na, 4U), wb_cuda_block_wmma()>>>(\n"
      << "        qh_cur, xh_cur, xf_cur, xf_nxt, xh_nxt, {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});\n"
      << "    std::swap(xf_cur, xf_nxt);\n"
      << "  }\n"
      << "  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "}\n\n"
      << "inline void polar_gram_r_wmma_f16(const float* d_W, float* d_U, uint32_t M, uint32_t N,\n"
      << "                                  int polar_mode, int iters, bool aol_precond,\n"
      << "                                  uint32_t reset_mask,\n"
      << "                                  float* d_X0_f, __half* d_X0_h, float* d_X1_f, __half* d_X1_h,\n"
      << "                                  float* d_R0_f, __half* d_R0_h, float* d_R1_f, __half* d_R1_h,\n"
      << "                                  float* d_Z_f,  __half* d_Z_h,  float* d_Q0_f, __half* d_Q0_h,\n"
      << "                                  float* d_Q1_f, __half* d_Q1_h,\n"
      << "                                  float* d_s_aol, float* d_part, float* d_sum,\n"
      << "                                  float safety = 1.0f, float diag_shift = 0.0f) {\n"
      << "  const uint32_t total = M * N, tall = (M > N) ? 1U : 0U, G = tall ? N : M, K_g = tall ? M : N;\n"
      << "  const uint32_t n_part = std::min(256U, std::max(1U, wb_ceil_div(total, 256U)));\n"
      << "  wb_cuda_sum_sq_part_f32<<<dim3(n_part), dim3(256U)>>>(d_W, d_part, total);\n"
      << "  wb_cuda_sum_sq_final_f32<<<dim3(1U), dim3(256U)>>>(d_part, d_sum, n_part);\n"
      << "  wb_cuda_polar_init_r_f32_f16<<<wb_cuda_grid_1d(total), wb_cuda_block_1d()>>>(\n"
      << "      d_W, d_sum, d_X0_f, d_X0_h, {M, N, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety, 0.0f});\n"
      << "  float* xf_cur = d_X0_f; __half* xh_cur = d_X0_h;\n"
      << "  float* xf_nxt = d_X1_f; __half* xh_nxt = d_X1_h;\n"
      << "  float* rf_cur = d_R0_f; __half* rh_cur = d_R0_h;\n"
      << "  float* rf_tmp = d_R1_f; __half* rh_tmp = d_R1_h;\n"
      << "  float* qf_cur = d_Q0_f; __half* qh_cur = d_Q0_h;\n"
      << "  float* qf_nxt = d_Q1_f; __half* qh_nxt = d_Q1_h;\n"
      << "  wb_cuda_syrk_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "      xh_cur, rf_cur, rh_cur, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety, diag_shift});\n"
      << "  if (aol_precond) {\n"
      << "    const float aol_s = (safety > 1.0f) ? safety : 1.01f;\n"
      << "    wb_cuda_polar_aol_scales_r_f32<<<wb_cuda_grid_aol_scales(G), dim3(256U)>>>(\n"
      << "        rf_cur, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_a_r_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(\n"
      << "        rf_cur, rh_cur, d_s_aol, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "    wb_cuda_polar_aol_apply_x_r_f32_f16<<<wb_cuda_grid_2d(N, M), wb_cuda_block_2d()>>>(\n"
      << "        xf_cur, xh_cur, d_s_aol, {M, N, G, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f});\n"
      << "  }\n"
      << "  bool q_is_eye = true;\n"
      << "  for (int it = 0; it < iters; ++it) {\n"
      << "    const bool do_reset = (it > 0) && (it < 31) && ((reset_mask & (1U << it)) != 0U);\n"
      << "    if (do_reset && !q_is_eye) {\n"
      << "      wb_cuda_polar_x_r_wmma_f16<<<wb_cuda_grid_wmma(M, N, 1U), wb_cuda_block_wmma()>>>(\n"
      << "          qh_cur, xh_cur, xf_cur, xf_nxt, xh_nxt, {M, N, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});\n"
      << "      std::swap(xf_cur, xf_nxt); std::swap(xh_cur, xh_nxt);\n"
      << "      wb_cuda_syrk_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "          xh_cur, rf_cur, rh_cur, {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});\n"
      << "      q_is_eye = true;\n"
      << "    }\n"
      << "    const WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);\n"
      << "    wb_cuda_polar_sym_mm_add_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "        rh_cur, rh_cur, rf_cur, d_Z_f, d_Z_h, {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.0f, 0.0f});\n"
      << "    if (q_is_eye) {\n"
      << "      wb_cuda_polar_add_eye_r_f32_f16<<<wb_cuda_grid_2d(G, G), wb_cuda_block_2d()>>>(\n"
      << "          d_Z_f, qf_cur, qh_cur, {G, G, G, tall, float(tr.a), 0.0f, 0.0f, 1.0f, 0.0f});\n"
      << "      q_is_eye = false;\n"
      << "    } else {\n"
      << "      wb_cuda_polar_sym_mm_add_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "          qh_cur, d_Z_h, qf_cur, qf_nxt, qh_nxt, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});\n"
      << "      std::swap(qf_cur, qf_nxt); std::swap(qh_cur, qh_nxt);\n"
      << "    }\n"
      << "    const bool next_is_reset = (it + 1 < iters) && ((it + 1) < 31) && ((reset_mask & (1U << (it + 1))) != 0U);\n"
      << "    if (it < iters - 1 && !next_is_reset) {\n"
      << "      wb_cuda_polar_sym_mm_add_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "          rh_cur, d_Z_h, rf_cur, rf_tmp, rh_tmp, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});\n"
      << "      wb_cuda_polar_sym_mm_add_r_wmma_f16<<<wb_cuda_grid_herk_wmma(G, 1U), wb_cuda_block_wmma()>>>(\n"
      << "          d_Z_h, rh_tmp, rf_tmp, rf_cur, rh_cur, {G, G, G, tall, 0.0f, float(tr.a), 1.0f, 1.0f, 0.0f});\n"
      << "    }\n"
      << "  }\n"
      << "  if (!q_is_eye) {\n"
      << "    wb_cuda_polar_x_r_wmma_f16<<<wb_cuda_grid_wmma(M, N, 1U), wb_cuda_block_wmma()>>>(\n"
      << "        qh_cur, xh_cur, xf_cur, xf_nxt, xh_nxt, {M, N, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f});\n"
      << "    std::swap(xf_cur, xf_nxt);\n"
      << "  }\n"
      << "  cudaMemcpyAsync(d_U, xf_cur, size_t(total) * 4, cudaMemcpyDeviceToDevice);\n"
      << "}\n"
      << "#endif  // !WB_CUDA_HOST_MOCK\n\n"
      << "}  // namespace wb_cuda\n";
  return out.str();
}

}  // namespace wb::cuda_codegen
