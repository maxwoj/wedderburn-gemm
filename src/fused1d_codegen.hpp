#pragma once
// wedderburn-gemm — Phase 7: 1-Dispatch Tile-Fused Metal Kernels (Zero Intermediate Scratch Buffers)
// Origin: [OUR IDEA: wedderburn-gemm]
// Provenance:
//   - Inspired by @ElliotHaisee (Dec 29, 2026) demonstrating that multi-dispatch MPS-Factored
//     suffers CPU command-encoding overhead at training widths (D=256), while 1-dispatch fused
//     kernels eliminate both CPU dispatch tax and intermediate scratch buffers.
//   - General compiler codegen emitting 1-dispatch tile-fused simdgroup_matrix kernels
//     (portable across Metal 3 & Metal 4, M1-M5, both strict FP32 and mixed FP16->FP32)
//     for:
//       1) M_4(R)        e.g. Spacetime Cl(3,1) (d=16, 16x16 alg = 64x64 real tile, 0 B scratch)
//       2) M_2(C)        e.g. Cl(3,0)           (d=8,  16x16 alg = 32x32 complex tile, 0 B scratch)
//       3) R^4 (+) M_2(R) e.g. R[D4]            (d=8,  16x16 alg = 4x(16x16)+32x32, 0 B scratch)
//       4) Rank-R Bilinear (d=8, R=32)          e.g. Non-Associative Octonions O (32x32 alg tile, 0 B scratch)
//   - Every kernel supports fwd (NN), bwd_dA (NT), bwd_dB (TN), arbitrary unaligned (M, N, K),
//     NaN-poisoned beta=0, and beta != 0 accumulation.

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"
#include "codegen.hpp"
#include "maehara_murota.hpp"
#include "octonion_plan.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {
namespace fused1d {

using codegen_detail::CseBlock;
using codegen_detail::emit_lincomb_block_cse;
using codegen_detail::fmt_f;

inline Mat build_scaled_ft(const WedderburnDecomposition& dec) {
  const int d = dec.dim;
  Mat M_out(d, d, 0.0);
  for (const auto& blk : dec.blocks) {
    for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row) {
      for (int k = 0; k < d; ++k) {
        M_out(k, row) = blk.scale_alpha * dec.F(row, k);
      }
    }
  }
  return M_out;
}

// ============================================================================
// 1. 1-Dispatch Tile-Fused M_4(R) Kernel (e.g. Spacetime Cl(3,1), d=16)
//    Algebraic tile: BM_alg=16, BN_alg=16, BK_alg=8 (or 4 for FP32 M4)
//    Real tile:      64 x 64 output
//    Threads:        128 (4 simdgroups)
//    Scratch DRAM:   0 bytes!
//    On Metal 4 (>=400), uses hardware matmul2d<64,64,BK,execution_simdgroups<4>>
//    on threadgroup tensors to engage Apple M5 Neural Accelerators directly!
// ============================================================================
inline void emit_fused1d_m4r_kernel(std::ostringstream& out,
                                    const std::string& fn_name,
                                    const std::string& in_type,
                                    const WedderburnDecomposition& dec,
                                    bool transA, bool transB,
                                    const std::string& mma_type_override = "") {
  const int d = dec.dim;
  if (d != 16 || dec.blocks.size() != 1 || dec.blocks[0].div_alg != DivAlg::R || dec.blocks[0].mat_n != 4) {
    throw std::runtime_error("emit_fused1d_m4r_kernel requires M_4(R) decomposition (d=16)");
  }
  const std::string mma_type = mma_type_override.empty() ? in_type : mma_type_override;
  const bool is_f16 = (mma_type == "half");
  const int PAD_A = is_f16 ? 8 : 4;
  const int PAD_B = is_f16 ? 8 : 4;
  const std::string sg_in = is_f16 ? "simdgroup_half8x8" : "simdgroup_float8x8";
  const std::string zero_lit = is_f16 ? "half(0.0h)" : "0.0f";

  CseBlock cse_a = emit_lincomb_block_cse(dec.F, "a", "float", "      ");
  CseBlock cse_b = emit_lincomb_block_cse(dec.F, "b", "float", "      ");
  Mat M_out = build_scaled_ft(dec);
  CseBlock cse_out = emit_lincomb_block_cse(M_out, "y", "float", "        ");

  // Metal 4 fast path (when mma_type == half, uses 64x64x32 matmul2d on M5 Neural Accelerators!)
  out << "kernel void " << fn_name << "(\n"
      << "    device const " << in_type << "* A [[buffer(0)]],\n"
      << "    device const " << in_type << "* B [[buffer(1)]],\n"
      << "    device float* C [[buffer(2)]],\n"
      << "    constant WbGemmParams& p [[buffer(3)]],\n"
      << "    uint2 tgid [[threadgroup_position_in_grid]],\n"
      << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
      << "    uint lane [[thread_index_in_simdgroup]]) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
      << "  const int row0 = int(tgid.y) * 16;\n"
      << "  const int col0 = int(tgid.x) * 16;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const ulong strideA = ulong(M) * ulong(K);\n"
      << "  const ulong strideB = ulong(K) * ulong(N);\n"
      << "  const ulong strideC = ulong(M) * ulong(N);\n"
      << "  const int tid = int(sg_id) * 32 + int(lane);\n"
      << "  const int am = tid >> 3, ak = tid & 7;\n"
      << "  const int bk = tid >> 4, bn = tid & 15;\n";

  if (is_f16) {
    out << "#if __METAL_VERSION__ >= 400\n"
        << "  threadgroup half sA[64 * 32];\n"
        << "  threadgroup half sB[32 * 64];\n"
        << "  threadgroup float sC[64 * 64];\n"
        << "  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sA, dextents<int32_t, 2>(32, 64));\n"
        << "  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(64, 32));\n"
        << "  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sC, dextents<int32_t, 2>(64, 64));\n"
        << "  constexpr auto desc_mul = matmul2d_descriptor(64, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply);\n"
        << "  constexpr auto desc_acc = matmul2d_descriptor(64, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
        << "  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
        << "  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n"
        << "  auto c_acc = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
        << "  for (int k0 = 0; k0 < K; k0 += 8) {\n"
        << "    {\n"
        << "      const int gm = row0 + am, gk = k0 + ak;\n"
        << "      if (gm < M && gk < K) {\n"
        << "        const ulong off = " << (transA ? "ulong(gk) * ulong(M) + ulong(gm)" : "ulong(gm) * ulong(K) + ulong(gk)") << ";\n";
    for (int i = 0; i < d; ++i) {
      out << "        const float a" << i << " = float(A[" << i << "UL * strideA + off]);\n";
    }
    out << cse_a.decls;
    for (int p = 0; p < 4; ++p) {
      for (int s = 0; s < 4; ++s) {
        int idx = p * 4 + s;
        int rp = transA ? s : p;
        int cs = transA ? p : s;
        out << "        sA[(am * 4 + " << rp << ") * 32 + (ak * 4 + " << cs << ")] = half(" << cse_a.exprs[idx] << ");\n";
      }
    }
    out << "      } else {\n"
        << "        #pragma clang loop unroll(full)\n"
        << "        for (int p = 0; p < 4; ++p)\n"
        << "          #pragma clang loop unroll(full)\n"
        << "          for (int s = 0; s < 4; ++s)\n"
        << "            sA[(am * 4 + p) * 32 + (ak * 4 + s)] = half(0.0h);\n"
        << "      }\n"
        << "    }\n"
        << "    {\n"
        << "      const int gk = k0 + bk, gn = col0 + bn;\n"
        << "      if (gk < K && gn < N) {\n"
        << "        const ulong off = " << (transB ? "ulong(gn) * ulong(K) + ulong(gk)" : "ulong(gk) * ulong(N) + ulong(gn)") << ";\n";
    for (int i = 0; i < d; ++i) {
      out << "        const float b" << i << " = float(B[" << i << "UL * strideB + off]);\n";
    }
    out << cse_b.decls;
    for (int s = 0; s < 4; ++s) {
      for (int q = 0; q < 4; ++q) {
        int idx = s * 4 + q;
        int rs = transB ? q : s;
        int cq = transB ? s : q;
        out << "        sB[(bk * 4 + " << rs << ") * 64 + (bn * 4 + " << cq << ")] = half(" << cse_b.exprs[idx] << ");\n";
      }
    }
    out << "      } else {\n"
        << "        #pragma clang loop unroll(full)\n"
        << "        for (int s = 0; s < 4; ++s)\n"
        << "          #pragma clang loop unroll(full)\n"
        << "          for (int q = 0; q < 4; ++q)\n"
        << "            sB[(bk * 4 + s) * 64 + (bn * 4 + q)] = half(0.0h);\n"
        << "      }\n"
        << "    }\n"
        << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "    if (k0 == 0) op_mul.run(tA, tB, c_acc);\n"
        << "    else         op_acc.run(tA, tB, c_acc);\n"
        << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  }\n"
        << "  c_acc.store(tC);\n"
        << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  #pragma clang loop unroll(full)\n"
        << "  for (int step = 0; step < 2; ++step) {\n"
        << "    const int idx = tid + step * 128;\n"
        << "    const int cm_loc = idx >> 4, cn_loc = idx & 15;\n"
        << "    const int gm = row0 + cm_loc, gn = col0 + cn_loc;\n"
        << "    if (gm < M && gn < N) {\n"
        << "      const ulong off = ulong(gm) * ulong(N) + ulong(gn);\n";
    for (int p = 0; p < 4; ++p) {
      for (int q = 0; q < 4; ++q) {
        int idx = p * 4 + q;
        out << "      const float y" << idx << " = sC[(cm_loc * 4 + " << p << ") * 64 + (cn_loc * 4 + " << q << ")];\n";
      }
    }
    out << cse_out.decls;
    for (int k = 0; k < d; ++k) {
      out << "      {\n"
          << "        const ulong coff = " << k << "UL * strideC + off;\n"
          << "        const float v = " << cse_out.exprs[k] << ";\n"
          << "        C[coff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[coff]);\n"
          << "      }\n";
    }
    out << "    }\n"
        << "  }\n"
        << "#else\n";
  }

  out << "  const int sg_r = int(sg_id >> 1) * 32;\n"
      << "  const int sg_c = int(sg_id & 1) * 32;\n"
      << "  constexpr int STR_A = 32 + " << PAD_A << ";\n"
      << "  constexpr int STR_B = 64 + " << PAD_B << ";\n"
      << "  threadgroup " << mma_type << " sA[64][STR_A];\n"
      << "  threadgroup " << mma_type << " sB[32][STR_B];\n"
      << "  threadgroup float sC[32][64];\n"
      << "  simdgroup_float8x8 acc[4][4];\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int i = 0; i < 4; ++i)\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int j = 0; j < 4; ++j)\n"
      << "      acc[i][j] = simdgroup_float8x8(0.0f);\n\n"
      << "  for (int k0 = 0; k0 < K; k0 += 8) {\n"
      << "    {\n"
      << "      const int gm = row0 + am, gk = k0 + ak;\n"
      << "      if (gm < M && gk < K) {\n"
      << "        const ulong off = " << (transA ? "ulong(gk) * ulong(M) + ulong(gm)" : "ulong(gm) * ulong(K) + ulong(gk)") << ";\n";
  for (int i = 0; i < d; ++i) {
    out << "        const float a" << i << " = float(A[" << i << "UL * strideA + off]);\n";
  }
  out << cse_a.decls;
  for (int p = 0; p < 4; ++p) {
    for (int s = 0; s < 4; ++s) {
      int idx = p * 4 + s;
      int rp = transA ? s : p;
      int cs = transA ? p : s;
      out << "        sA[am * 4 + " << rp << "][ak * 4 + " << cs << "] = " << mma_type << "(" << cse_a.exprs[idx] << ");\n";
    }
  }
  out << "      } else {\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int p = 0; p < 4; ++p)\n"
      << "          #pragma clang loop unroll(full)\n"
      << "          for (int s = 0; s < 4; ++s)\n"
      << "            sA[am * 4 + p][ak * 4 + s] = " << zero_lit << ";\n"
      << "      }\n"
      << "    }\n"
      << "    {\n"
      << "      const int gk = k0 + bk, gn = col0 + bn;\n"
      << "      if (gk < K && gn < N) {\n"
      << "        const ulong off = " << (transB ? "ulong(gn) * ulong(K) + ulong(gk)" : "ulong(gk) * ulong(N) + ulong(gn)") << ";\n";
  for (int i = 0; i < d; ++i) {
    out << "        const float b" << i << " = float(B[" << i << "UL * strideB + off]);\n";
  }
  out << cse_b.decls;
  for (int s = 0; s < 4; ++s) {
    for (int q = 0; q < 4; ++q) {
      int idx = s * 4 + q;
      int rs = transB ? q : s;
      int cq = transB ? s : q;
      out << "        sB[bk * 4 + " << rs << "][bn * 4 + " << cq << "] = " << mma_type << "(" << cse_b.exprs[idx] << ");\n";
    }
  }
  out << "      } else {\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int s = 0; s < 4; ++s)\n"
      << "          #pragma clang loop unroll(full)\n"
      << "          for (int q = 0; q < 4; ++q)\n"
      << "            sB[bk * 4 + s][bn * 4 + q] = " << zero_lit << ";\n"
      << "      }\n"
      << "    }\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int kk = 0; kk < 32; kk += 8) {\n"
      << "      " << sg_in << " ma[4], mb[4];\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], &sA[sg_r + i * 8][kk], STR_A);\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], &sB[kk][sg_c + j * 8], STR_B);\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int i = 0; i < 4; ++i)\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int j = 0; j < 4; ++j)\n"
      << "          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);\n"
      << "    }\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  }\n\n"
      << "  const int cm_loc = tid >> 4, cn_loc = tid & 15;\n"
      << "  for (int half_idx = 0; half_idx < 2; ++half_idx) {\n"
      << "    if (int(sg_id >> 1) == half_idx) {\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int i = 0; i < 4; ++i)\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int j = 0; j < 4; ++j)\n"
      << "          simdgroup_store(acc[i][j], &sC[i * 8][sg_c + j * 8], 64);\n"
      << "    }\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "    {\n"
      << "      const int gm = row0 + half_idx * 8 + cm_loc;\n"
      << "      const int gn = col0 + cn_loc;\n"
      << "      if (gm < M && gn < N) {\n"
      << "        const ulong off = ulong(gm) * ulong(N) + ulong(gn);\n";
  for (int p = 0; p < 4; ++p) {
    for (int q = 0; q < 4; ++q) {
      int idx = p * 4 + q;
      out << "        const float y" << idx << " = sC[cm_loc * 4 + " << p << "][cn_loc * 4 + " << q << "];\n";
    }
  }
  out << cse_out.decls;
  for (int k = 0; k < d; ++k) {
    out << "        {\n"
        << "          const ulong coff = " << k << "UL * strideC + off;\n"
        << "          const float v = " << cse_out.exprs[k] << ";\n"
        << "          C[coff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[coff]);\n"
        << "        }\n";
  }
  out << "      }\n"
      << "    }\n"
      << "    if (half_idx == 0) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  }\n";
  if (is_f16) out << "#endif\n";
  out << "}\n\n";
}

// ============================================================================
// 2. 1-Dispatch Tile-Fused M_2(C) Kernel (e.g. Cl(3,0), d=8)
//    Algebraic tile: BM_alg=16, BN_alg=16, BK_alg=16
//    Complex tile:   32 x 32 complex (Re + Im), BK_real = 32
//    Threads:        128 (4 simdgroups = 2x2, each owns 16x16 complex)
//    Scratch DRAM:   0 bytes!
// ============================================================================
inline void emit_fused1d_m2c_kernel(std::ostringstream& out,
                                    const std::string& fn_name,
                                    const std::string& in_type,
                                    const WedderburnDecomposition& dec,
                                    bool transA, bool transB) {
  const int d = dec.dim;
  if (d != 8 || dec.blocks.size() != 1 || dec.blocks[0].div_alg != DivAlg::C || dec.blocks[0].mat_n != 2) {
    throw std::runtime_error("emit_fused1d_m2c_kernel requires M_2(C) decomposition (d=8)");
  }
  const bool is_f16 = (in_type == "half");
  const int PAD = is_f16 ? 8 : 4;  // 32+8=40 half or 32+4=36 float
  const std::string sg_in = is_f16 ? "simdgroup_half8x8" : "simdgroup_float8x8";
  const std::string zero_lit = is_f16 ? "half(0.0h)" : "0.0f";

  CseBlock cse_a = emit_lincomb_block_cse(dec.F, "a", "float", "        ");
  CseBlock cse_b = emit_lincomb_block_cse(dec.F, "b", "float", "        ");
  Mat M_out = build_scaled_ft(dec);
  CseBlock cse_out = emit_lincomb_block_cse(M_out, "y", "float", "      ");

  // Complex adjoint signs:
  //   fwd    (!transA && !transB): Re = Ar*Br - Ai*Bi, Im = Ar*Bi + Ai*Br
  //   bwd_dA (!transA &&  transB): Re = Ar*Br^T + Ai*Bi^T, Im = Ai*Br^T - Ar*Bi^T  (dC * B*)
  //   bwd_dB ( transA && !transB): Re = Ar^T*Br + Ai^T*Bi, Im = Ar^T*Bi - Ai^T*Br  (A* * dC)
  out << "kernel void " << fn_name << "(\n"
      << "    device const " << in_type << "* A [[buffer(0)]],\n"
      << "    device const " << in_type << "* B [[buffer(1)]],\n"
      << "    device float* C [[buffer(2)]],\n"
      << "    constant WbGemmParams& p [[buffer(3)]],\n"
      << "    uint2 tgid [[threadgroup_position_in_grid]],\n"
      << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
      << "    uint lane [[thread_index_in_simdgroup]]) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
      << "  const int row0 = int(tgid.y) * 16;\n"
      << "  const int col0 = int(tgid.x) * 16;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const ulong strideA = ulong(M) * ulong(K);\n"
      << "  const ulong strideB = ulong(K) * ulong(N);\n"
      << "  const ulong strideC = ulong(M) * ulong(N);\n"
      << "  const int tid = int(sg_id) * 32 + int(lane);\n"
      << "  const int sg_r = int(sg_id >> 1) * 16;\n"
      << "  const int sg_c = int(sg_id & 1) * 16;\n"
      << "  constexpr int STR = 32 + " << PAD << ";\n"
      << "  threadgroup " << in_type << " sAr[32][STR], sAi[32][STR];\n"
      << "  threadgroup " << in_type << " sBr[32][STR], sBi[32][STR];\n"
      << "  threadgroup float sCr[32][32], sCi[32][32];\n"
      << "  simdgroup_float8x8 accRp[2][2], accRn[2][2], accIp[2][2], accIn[2][2];\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int i = 0; i < 2; ++i)\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int j = 0; j < 2; ++j) {\n"
      << "      accRp[i][j] = simdgroup_float8x8(0.0f);\n"
      << "      accRn[i][j] = simdgroup_float8x8(0.0f);\n"
      << "      accIp[i][j] = simdgroup_float8x8(0.0f);\n"
      << "      accIn[i][j] = simdgroup_float8x8(0.0f);\n"
      << "    }\n\n"
      << "  for (int k0 = 0; k0 < K; k0 += 16) {\n"
      << "    // 16x16 = 256 alg elements -> 2 per thread\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int step = 0; step < 2; ++step) {\n"
      << "      const int idx = tid + step * 128;\n"
      << "      const int r_loc = idx >> 4, c_loc = idx & 15;\n"
      << "      // A tile (row0+r_loc, k0+c_loc)\n"
      << "      {\n"
      << "        const int gm = row0 + r_loc, gk = k0 + c_loc;\n"
      << "        if (gm < M && gk < K) {\n"
      << "          const ulong off = " << (transA ? "ulong(gk) * ulong(M) + ulong(gm)" : "ulong(gm) * ulong(K) + ulong(gk)") << ";\n";
  for (int i = 0; i < d; ++i) {
    out << "          const float a" << i << " = float(A[" << i << "UL * strideA + off]);\n";
  }
  out << cse_a.decls;
  for (int p = 0; p < 2; ++p) {
    for (int s = 0; s < 2; ++s) {
      int rp = transA ? s : p;
      int cs = transA ? p : s;
      int idx_re = p * 2 + s;
      int idx_im = 4 + p * 2 + s;
      out << "          sAr[r_loc * 2 + " << rp << "][c_loc * 2 + " << cs << "] = " << in_type << "(" << cse_a.exprs[idx_re] << ");\n";
      out << "          sAi[r_loc * 2 + " << rp << "][c_loc * 2 + " << cs << "] = " << in_type << "(" << cse_a.exprs[idx_im] << ");\n";
    }
  }
  out << "        } else {\n"
      << "          for (int p = 0; p < 2; ++p) for (int s = 0; s < 2; ++s) {\n"
      << "            sAr[r_loc * 2 + p][c_loc * 2 + s] = " << zero_lit << ";\n"
      << "            sAi[r_loc * 2 + p][c_loc * 2 + s] = " << zero_lit << ";\n"
      << "          }\n"
      << "        }\n"
      << "      }\n"
      << "      // B tile (k0+r_loc, col0+c_loc)\n"
      << "      {\n"
      << "        const int gk = k0 + r_loc, gn = col0 + c_loc;\n"
      << "        if (gk < K && gn < N) {\n"
      << "          const ulong off = " << (transB ? "ulong(gn) * ulong(K) + ulong(gk)" : "ulong(gk) * ulong(N) + ulong(gn)") << ";\n";
  for (int i = 0; i < d; ++i) {
    out << "          const float b" << i << " = float(B[" << i << "UL * strideB + off]);\n";
  }
  out << cse_b.decls;
  for (int s = 0; s < 2; ++s) {
    for (int q = 0; q < 2; ++q) {
      int rs = transB ? q : s;
      int cq = transB ? s : q;
      int idx_re = s * 2 + q;
      int idx_im = 4 + s * 2 + q;
      out << "          sBr[r_loc * 2 + " << rs << "][c_loc * 2 + " << cq << "] = " << in_type << "(" << cse_b.exprs[idx_re] << ");\n";
      out << "          sBi[r_loc * 2 + " << rs << "][c_loc * 2 + " << cq << "] = " << in_type << "(" << cse_b.exprs[idx_im] << ");\n";
    }
  }
  out << "        } else {\n"
      << "          for (int s = 0; s < 2; ++s) for (int q = 0; q < 2; ++q) {\n"
      << "            sBr[r_loc * 2 + s][c_loc * 2 + q] = " << zero_lit << ";\n"
      << "            sBi[r_loc * 2 + s][c_loc * 2 + q] = " << zero_lit << ";\n"
      << "          }\n"
      << "        }\n"
      << "      }\n"
      << "    }\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int kk = 0; kk < 32; kk += 8) {\n"
      << "      " << sg_in << " ar[2], ai[2], br[2], bi[2];\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int i = 0; i < 2; ++i) {\n"
      << "        simdgroup_load(ar[i], &sAr[sg_r + i * 8][kk], STR);\n"
      << "        simdgroup_load(ai[i], &sAi[sg_r + i * 8][kk], STR);\n"
      << "        simdgroup_load(br[i], &sBr[kk][sg_c + i * 8], STR);\n"
      << "        simdgroup_load(bi[i], &sBi[kk][sg_c + i * 8], STR);\n"
      << "      }\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int i = 0; i < 2; ++i)\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int j = 0; j < 2; ++j) {\n";
  if (!transA && !transB) {
    out << "          simdgroup_multiply_accumulate(accRp[i][j], ar[i], br[j], accRp[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accRn[i][j], ai[i], bi[j], accRn[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accIp[i][j], ar[i], bi[j], accIp[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accIp[i][j], ai[i], br[j], accIp[i][j]);\n";
  } else if (!transA && transB) {
    out << "          simdgroup_multiply_accumulate(accRp[i][j], ar[i], br[j], accRp[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accRp[i][j], ai[i], bi[j], accRp[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accIp[i][j], ai[i], br[j], accIp[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accIn[i][j], ar[i], bi[j], accIn[i][j]);\n";
  } else {
    out << "          simdgroup_multiply_accumulate(accRp[i][j], ar[i], br[j], accRp[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accRp[i][j], ai[i], bi[j], accRp[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accIp[i][j], ar[i], bi[j], accIp[i][j]);\n"
        << "          simdgroup_multiply_accumulate(accIn[i][j], ai[i], br[j], accIn[i][j]);\n";
  }
  out << "        }\n"
      << "    }\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  }\n\n"
      << "  // Store positive terms to sCr/sCi, subtract negative terms cleanly using sAr/sAi temp or 2-step\n";
  // Use sCr/sCi for positive, and subtract negative using second store pass into sCr/sCi?
  // Wait: even simpler! Store accRp -> sCr, accIp -> sCi; read into registers for each thread (2 alg elems = 8 floats);
  // barrier; store accRn -> sCr, accIn -> sCi; barrier; subtract! ZERO extra threadgroup memory!
  out << "  #pragma clang loop unroll(full)\n"
      << "  for (int i = 0; i < 2; ++i)\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int j = 0; j < 2; ++j) {\n"
      << "      simdgroup_store(accRp[i][j], &sCr[sg_r + i * 8][sg_c + j * 8], 32);\n"
      << "      simdgroup_store(accIp[i][j], &sCi[sg_r + i * 8][sg_c + j * 8], 32);\n"
      << "    }\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  float pos_vals[2][8];\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int step = 0; step < 2; ++step) {\n"
      << "    const int idx = tid + step * 128;\n"
      << "    const int r_loc = idx >> 4, c_loc = idx & 15;\n"
      << "    pos_vals[step][0] = sCr[r_loc * 2 + 0][c_loc * 2 + 0];\n"
      << "    pos_vals[step][1] = sCr[r_loc * 2 + 0][c_loc * 2 + 1];\n"
      << "    pos_vals[step][2] = sCr[r_loc * 2 + 1][c_loc * 2 + 0];\n"
      << "    pos_vals[step][3] = sCr[r_loc * 2 + 1][c_loc * 2 + 1];\n"
      << "    pos_vals[step][4] = sCi[r_loc * 2 + 0][c_loc * 2 + 0];\n"
      << "    pos_vals[step][5] = sCi[r_loc * 2 + 0][c_loc * 2 + 1];\n"
      << "    pos_vals[step][6] = sCi[r_loc * 2 + 1][c_loc * 2 + 0];\n"
      << "    pos_vals[step][7] = sCi[r_loc * 2 + 1][c_loc * 2 + 1];\n"
      << "  }\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int i = 0; i < 2; ++i)\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int j = 0; j < 2; ++j) {\n"
      << "      simdgroup_store(accRn[i][j], &sCr[sg_r + i * 8][sg_c + j * 8], 32);\n"
      << "      simdgroup_store(accIn[i][j], &sCi[sg_r + i * 8][sg_c + j * 8], 32);\n"
      << "    }\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int step = 0; step < 2; ++step) {\n"
      << "    const int idx = tid + step * 128;\n"
      << "    const int r_loc = idx >> 4, c_loc = idx & 15;\n"
      << "    const int gm = row0 + r_loc, gn = col0 + c_loc;\n"
      << "    if (gm < M && gn < N) {\n"
      << "      const ulong off = ulong(gm) * ulong(N) + ulong(gn);\n"
      << "      const float y0 = pos_vals[step][0] - sCr[r_loc * 2 + 0][c_loc * 2 + 0];\n"
      << "      const float y1 = pos_vals[step][1] - sCr[r_loc * 2 + 0][c_loc * 2 + 1];\n"
      << "      const float y2 = pos_vals[step][2] - sCr[r_loc * 2 + 1][c_loc * 2 + 0];\n"
      << "      const float y3 = pos_vals[step][3] - sCr[r_loc * 2 + 1][c_loc * 2 + 1];\n"
      << "      const float y4 = pos_vals[step][4] - sCi[r_loc * 2 + 0][c_loc * 2 + 0];\n"
      << "      const float y5 = pos_vals[step][5] - sCi[r_loc * 2 + 0][c_loc * 2 + 1];\n"
      << "      const float y6 = pos_vals[step][6] - sCi[r_loc * 2 + 1][c_loc * 2 + 0];\n"
      << "      const float y7 = pos_vals[step][7] - sCi[r_loc * 2 + 1][c_loc * 2 + 1];\n"
      << cse_out.decls;
  for (int k = 0; k < d; ++k) {
    out << "      {\n"
        << "        const ulong coff = " << k << "UL * strideC + off;\n"
        << "        const float v = " << cse_out.exprs[k] << ";\n"
        << "        C[coff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[coff]);\n"
        << "      }\n";
  }
  out << "    }\n"
      << "  }\n"
      << "}\n\n";
}

// ============================================================================
// 3. 1-Dispatch Tile-Fused R^4 (+) M_2(R) Kernel (e.g. R[D4], d=8)
//    Algebraic tile: BM_alg=16, BN_alg=16, BK_alg=16
//    Blocks:         4 real 16x16 + 1 real 32x32 fused into 1 dispatch!
//    Threads:        128 (4 simdgroups = 2x2)
//    Scratch DRAM:   0 bytes!
// ============================================================================
inline void emit_fused1d_r4_m2r_kernel(std::ostringstream& out,
                                       const std::string& fn_name,
                                       const std::string& in_type,
                                       const WedderburnDecomposition& dec,
                                       bool transA, bool transB) {
  const int d = dec.dim;
  std::vector<int> sc_offs;
  int m2_off = -1;
  for (const auto& blk : dec.blocks) {
    if (blk.div_alg == DivAlg::R && blk.mat_n == 1) sc_offs.push_back(blk.f_offset);
    else if (blk.div_alg == DivAlg::R && blk.mat_n == 2) m2_off = blk.f_offset;
  }
  if (d != 8 || sc_offs.size() != 4 || m2_off < 0) {
    throw std::runtime_error("emit_fused1d_r4_m2r_kernel requires R^4 (+) M_2(R) decomposition (d=8)");
  }
  const bool is_f16 = (in_type == "half");
  const int PAD_SC = is_f16 ? 8 : 4;   // 16+8=24 half or 16+4=20 float
  const int PAD_M2 = is_f16 ? 8 : 4;   // 32+8=40 half or 32+4=36 float
  const std::string sg_in = is_f16 ? "simdgroup_half8x8" : "simdgroup_float8x8";
  const std::string zero_lit = is_f16 ? "half(0.0h)" : "0.0f";

  CseBlock cse_a = emit_lincomb_block_cse(dec.F, "a", "float", "        ");
  CseBlock cse_b = emit_lincomb_block_cse(dec.F, "b", "float", "        ");
  Mat M_out = build_scaled_ft(dec);
  CseBlock cse_out = emit_lincomb_block_cse(M_out, "y", "float", "      ");

  out << "kernel void " << fn_name << "(\n"
      << "    device const " << in_type << "* A [[buffer(0)]],\n"
      << "    device const " << in_type << "* B [[buffer(1)]],\n"
      << "    device float* C [[buffer(2)]],\n"
      << "    constant WbGemmParams& p [[buffer(3)]],\n"
      << "    uint2 tgid [[threadgroup_position_in_grid]],\n"
      << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
      << "    uint lane [[thread_index_in_simdgroup]]) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
      << "  const int row0 = int(tgid.y) * 16;\n"
      << "  const int col0 = int(tgid.x) * 16;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const ulong strideA = ulong(M) * ulong(K);\n"
      << "  const ulong strideB = ulong(K) * ulong(N);\n"
      << "  const ulong strideC = ulong(M) * ulong(N);\n"
      << "  const int tid = int(sg_id) * 32 + int(lane);\n"
      << "  const int sg_r8 = int(sg_id >> 1) * 8;\n"
      << "  const int sg_c8 = int(sg_id & 1) * 8;\n"
      << "  const int sg_r16 = int(sg_id >> 1) * 16;\n"
      << "  const int sg_c16 = int(sg_id & 1) * 16;\n"
      << "  constexpr int STR_SC = 16 + " << PAD_SC << ";\n"
      << "  constexpr int STR_M2 = 32 + " << PAD_M2 << ";\n"
      << "  threadgroup " << in_type << " sAsc[4][16][STR_SC], sBsc[4][16][STR_SC];\n"
      << "  threadgroup " << in_type << " sAm2[32][STR_M2], sBm2[32][STR_M2];\n"
      << "  threadgroup float sCsc[4][16][16], sCm2[32][32];\n"
      << "  simdgroup_float8x8 acc_sc[4];\n"
      << "  simdgroup_float8x8 acc_m2[2][2];\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int b = 0; b < 4; ++b) acc_sc[b] = simdgroup_float8x8(0.0f);\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int i = 0; i < 2; ++i)\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int j = 0; j < 2; ++j)\n"
      << "      acc_m2[i][j] = simdgroup_float8x8(0.0f);\n\n"
      << "  for (int k0 = 0; k0 < K; k0 += 16) {\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int step = 0; step < 2; ++step) {\n"
      << "      const int idx = tid + step * 128;\n"
      << "      const int r_loc = idx >> 4, c_loc = idx & 15;\n"
      << "      // Load A (row0+r_loc, k0+c_loc)\n"
      << "      {\n"
      << "        const int gm = row0 + r_loc, gk = k0 + c_loc;\n"
      << "        if (gm < M && gk < K) {\n"
      << "          const ulong off = " << (transA ? "ulong(gk) * ulong(M) + ulong(gm)" : "ulong(gm) * ulong(K) + ulong(gk)") << ";\n";
  for (int i = 0; i < d; ++i) {
    out << "          const float a" << i << " = float(A[" << i << "UL * strideA + off]);\n";
  }
  out << cse_a.decls;
  for (int b = 0; b < 4; ++b) {
    out << "          sAsc[" << b << "][r_loc][c_loc] = " << in_type << "(" << cse_a.exprs[sc_offs[b]] << ");\n";
  }
  for (int p = 0; p < 2; ++p) {
    for (int s = 0; s < 2; ++s) {
      int rp = transA ? s : p;
      int cs = transA ? p : s;
      out << "          sAm2[r_loc * 2 + " << rp << "][c_loc * 2 + " << cs << "] = " << in_type << "(" << cse_a.exprs[m2_off + p * 2 + s] << ");\n";
    }
  }
  out << "        } else {\n"
      << "          for (int b = 0; b < 4; ++b) sAsc[b][r_loc][c_loc] = " << zero_lit << ";\n"
      << "          for (int p = 0; p < 2; ++p) for (int s = 0; s < 2; ++s) sAm2[r_loc * 2 + p][c_loc * 2 + s] = " << zero_lit << ";\n"
      << "        }\n"
      << "      }\n"
      << "      // Load B (k0+r_loc, col0+c_loc)\n"
      << "      {\n"
      << "        const int gk = k0 + r_loc, gn = col0 + c_loc;\n"
      << "        if (gk < K && gn < N) {\n"
      << "          const ulong off = " << (transB ? "ulong(gn) * ulong(K) + ulong(gk)" : "ulong(gk) * ulong(N) + ulong(gn)") << ";\n";
  for (int i = 0; i < d; ++i) {
    out << "          const float b" << i << " = float(B[" << i << "UL * strideB + off]);\n";
  }
  out << cse_b.decls;
  for (int b = 0; b < 4; ++b) {
    out << "          sBsc[" << b << "][r_loc][c_loc] = " << in_type << "(" << cse_b.exprs[sc_offs[b]] << ");\n";
  }
  for (int s = 0; s < 2; ++s) {
    for (int q = 0; q < 2; ++q) {
      int rs = transB ? q : s;
      int cq = transB ? s : q;
      out << "          sBm2[r_loc * 2 + " << rs << "][c_loc * 2 + " << cq << "] = " << in_type << "(" << cse_b.exprs[m2_off + s * 2 + q] << ");\n";
    }
  }
  out << "        } else {\n"
      << "          for (int b = 0; b < 4; ++b) sBsc[b][r_loc][c_loc] = " << zero_lit << ";\n"
      << "          for (int s = 0; s < 2; ++s) for (int q = 0; q < 2; ++q) sBm2[r_loc * 2 + s][c_loc * 2 + q] = " << zero_lit << ";\n"
      << "        }\n"
      << "      }\n"
      << "    }\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "    // 4 scalar blocks (16x16, K=16)\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int b = 0; b < 4; ++b) {\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int kk = 0; kk < 16; kk += 8) {\n"
      << "        " << sg_in << " ma, mb;\n"
      << "        simdgroup_load(ma, &sAsc[b][sg_r8][kk], STR_SC);\n"
      << "        simdgroup_load(mb, &sBsc[b][kk][sg_c8], STR_SC);\n"
      << "        simdgroup_multiply_accumulate(acc_sc[b], ma, mb, acc_sc[b]);\n"
      << "      }\n"
      << "    }\n"
      << "    // M_2(R) block (32x32, K=32)\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int kk = 0; kk < 32; kk += 8) {\n"
      << "      " << sg_in << " ma[2], mb[2];\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int i = 0; i < 2; ++i) {\n"
      << "        simdgroup_load(ma[i], &sAm2[sg_r16 + i * 8][kk], STR_M2);\n"
      << "        simdgroup_load(mb[i], &sBm2[kk][sg_c16 + i * 8], STR_M2);\n"
      << "      }\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (int i = 0; i < 2; ++i)\n"
      << "        #pragma clang loop unroll(full)\n"
      << "        for (int j = 0; j < 2; ++j)\n"
      << "          simdgroup_multiply_accumulate(acc_m2[i][j], ma[i], mb[j], acc_m2[i][j]);\n"
      << "    }\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  }\n\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int b = 0; b < 4; ++b) simdgroup_store(acc_sc[b], &sCsc[b][sg_r8][sg_c8], 16);\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int i = 0; i < 2; ++i)\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (int j = 0; j < 2; ++j)\n"
      << "      simdgroup_store(acc_m2[i][j], &sCm2[sg_r16 + i * 8][sg_c16 + j * 8], 32);\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int step = 0; step < 2; ++step) {\n"
      << "    const int idx = tid + step * 128;\n"
      << "    const int r_loc = idx >> 4, c_loc = idx & 15;\n"
      << "    const int gm = row0 + r_loc, gn = col0 + c_loc;\n"
      << "    if (gm < M && gn < N) {\n"
      << "      const ulong off = ulong(gm) * ulong(N) + ulong(gn);\n";
  for (int b = 0; b < 4; ++b) {
    out << "      const float y" << sc_offs[b] << " = sCsc[" << b << "][r_loc][c_loc];\n";
  }
  for (int p = 0; p < 2; ++p) {
    for (int q = 0; q < 2; ++q) {
      out << "      const float y" << (m2_off + p * 2 + q) << " = sCm2[r_loc * 2 + " << p << "][c_loc * 2 + " << q << "];\n";
    }
  }
  out << cse_out.decls;
  for (int k = 0; k < d; ++k) {
    out << "      {\n"
        << "        const ulong coff = " << k << "UL * strideC + off;\n"
        << "        const float v = " << cse_out.exprs[k] << ";\n"
        << "        C[coff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[coff]);\n"
        << "      }\n";
  }
  out << "    }\n"
      << "  }\n"
      << "}\n\n";
}

// ============================================================================
// 4. 1-Dispatch Bilinear Rank-R Fused Kernel (Octonions O, d=8, R=32/64)
//    Splits outputs into two 4-plane passes (0..3, 4..7) -> only 16 KB sC!
//    Tile: 32x32 alg, BK=32, 4 simdgroups (128 threads), 0 bytes scratch DRAM!
//    Supports fwd (U,V,W), bwd_dA (W,V,U, transB), bwd_dB (U,W,V, transA).
// ============================================================================
inline void emit_fused1d_bilinear_d8_kernel(std::ostringstream& out,
                                            const std::string& fn_name,
                                            const std::string& in_type,
                                            const Mat& U_eff, const Mat& V_eff, const Mat& W_eff,
                                            bool transA, bool transB) {
  const int d = U_eff.cols;
  const int R = U_eff.rows;
  if (d != 8) throw std::runtime_error("emit_fused1d_bilinear_d8_kernel requires d == 8");
  const bool is_f16 = (in_type == "half");
  const int PAD = is_f16 ? 8 : 4;  // 32+8=40 half or 32+4=36 float
  const std::string sg_in = is_f16 ? "simdgroup_half8x8" : "simdgroup_float8x8";
  const std::string zero_lit = is_f16 ? "half(0.0h)" : "0.0f";

  // Helper to emit a sparse linear combination of plane loads from A or B
  auto emit_sparse_load = [&](const Mat& M_lin, int r, const char* buf, const char* stride_var,
                              const char* off_var) -> std::string {
    std::ostringstream oss;
    bool first = true;
    for (int i = 0; i < d; ++i) {
      double w = M_lin(r, i);
      if (std::abs(w) < 1e-11) continue;
      std::string term = std::string("float(") + buf + "[" + std::to_string(i) + "UL * " + stride_var + " + " + off_var + "])";
      if (std::abs(w - 1.0) < 1e-11)      oss << (first ? "" : " + ") << term;
      else if (std::abs(w + 1.0) < 1e-11) oss << (first ? "-" : " - ") << term;
      else if (w > 0.0)                   oss << (first ? "" : " + ") << fmt_f(w) << " * " << term;
      else                                oss << (first ? "-" : " - ") << fmt_f(-w) << " * " << term;
      first = false;
    }
    return first ? "0.0f" : oss.str();
  };

  out << "kernel void " << fn_name << "(\n"
      << "    device const " << in_type << "* A [[buffer(0)]],\n"
      << "    device const " << in_type << "* B [[buffer(1)]],\n"
      << "    device float* C [[buffer(2)]],\n"
      << "    constant WbGemmParams& p [[buffer(3)]],\n"
      << "    uint2 tgid [[threadgroup_position_in_grid]],\n"
      << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
      << "    uint lane [[thread_index_in_simdgroup]]) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
      << "  const int row0 = int(tgid.y) * 32;\n"
      << "  const int col0 = int(tgid.x) * 32;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const ulong strideA = ulong(M) * ulong(K);\n"
      << "  const ulong strideB = ulong(K) * ulong(N);\n"
      << "  const ulong strideC = ulong(M) * ulong(N);\n"
      << "  const int tid = int(sg_id) * 32 + int(lane);\n"
      << "  const int sg_r = int(sg_id >> 1) * 16;\n"
      << "  const int sg_c = int(sg_id & 1) * 16;\n"
      << "  constexpr int STR = 32 + " << PAD << ";\n"
      << "  threadgroup " << in_type << " sU[32][STR], sV[32][STR];\n"
      << "  threadgroup float sQ[32][32];\n"
      << "  threadgroup float sC[4][32][32];\n\n";

  // Two 4-plane output passes: pass 0 -> planes 0..3, pass 1 -> planes 4..7
  for (int pass = 0; pass < 2; ++pass) {
    const int k_base = pass * 4;
    std::vector<int> active_ranks;
    for (int r = 0; r < R; ++r) {
      bool touches = false;
      for (int kk = 0; kk < 4; ++kk) {
        if (std::abs(W_eff(r, k_base + kk)) > 1e-11) { touches = true; break; }
      }
      if (touches) active_ranks.push_back(r);
    }

    out << "  // Output Pass " << pass << " (planes " << k_base << ".." << (k_base + 3) << ", "
        << active_ranks.size() << " active ranks)\n"
        << "  {\n"
        << "    #pragma clang loop unroll(full)\n"
        << "    for (int step = 0; step < 8; ++step) {\n"
        << "      const int idx = tid + step * 128;\n"
        << "      const int rr = idx >> 5, cc = idx & 31;\n"
        << "      sC[0][rr][cc] = 0.0f; sC[1][rr][cc] = 0.0f;\n"
        << "      sC[2][rr][cc] = 0.0f; sC[3][rr][cc] = 0.0f;\n"
        << "    }\n"
        << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";

    for (int r : active_ranks) {
      std::string exprU = emit_sparse_load(U_eff, r, "A", "strideA", "offA");
      std::string exprV = emit_sparse_load(V_eff, r, "B", "strideB", "offB");
      out << "    // Rank r=" << r << "\n"
          << "    {\n"
          << "      simdgroup_float8x8 q00(0.0f), q01(0.0f), q10(0.0f), q11(0.0f);\n"
          << "      for (int k0 = 0; k0 < K; k0 += 32) {\n"
          << "        #pragma clang loop unroll(full)\n"
          << "        for (int step = 0; step < 8; ++step) {\n"
          << "          const int idx = tid + step * 128;\n"
          << "          const int rr = idx >> 5, cc = idx & 31;\n"
          << "          const int gm = row0 + rr, gkA = k0 + cc;\n"
          << "          if (gm < M && gkA < K) {\n"
          << "            const ulong offA = " << (transA ? "ulong(gkA) * ulong(M) + ulong(gm)" : "ulong(gm) * ulong(K) + ulong(gkA)") << ";\n"
          << "            sU[rr][cc] = " << in_type << "(" << exprU << ");\n"
          << "          } else sU[rr][cc] = " << zero_lit << ";\n"
          << "          const int gkB = k0 + rr, gn = col0 + cc;\n"
          << "          if (gkB < K && gn < N) {\n"
          << "            const ulong offB = " << (transB ? "ulong(gn) * ulong(K) + ulong(gkB)" : "ulong(gkB) * ulong(N) + ulong(gn)") << ";\n"
          << "            sV[rr][cc] = " << in_type << "(" << exprV << ");\n"
          << "          } else sV[rr][cc] = " << zero_lit << ";\n"
          << "        }\n"
          << "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
          << "        #pragma clang loop unroll(full)\n"
          << "        for (int kk = 0; kk < 32; kk += 8) {\n"
          << "          " << sg_in << " a0, a1, b0, b1;\n"
          << "          simdgroup_load(a0, &sU[sg_r + 0][kk], STR);\n"
          << "          simdgroup_load(a1, &sU[sg_r + 8][kk], STR);\n"
          << "          simdgroup_load(b0, &sV[kk][sg_c + 0], STR);\n"
          << "          simdgroup_load(b1, &sV[kk][sg_c + 8], STR);\n"
          << "          simdgroup_multiply_accumulate(q00, a0, b0, q00);\n"
          << "          simdgroup_multiply_accumulate(q01, a0, b1, q01);\n"
          << "          simdgroup_multiply_accumulate(q10, a1, b0, q10);\n"
          << "          simdgroup_multiply_accumulate(q11, a1, b1, q11);\n"
          << "        }\n"
          << "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
          << "      }\n"
          << "      simdgroup_store(q00, &sQ[sg_r + 0][sg_c + 0], 32);\n"
          << "      simdgroup_store(q01, &sQ[sg_r + 0][sg_c + 8], 32);\n"
          << "      simdgroup_store(q10, &sQ[sg_r + 8][sg_c + 0], 32);\n"
          << "      simdgroup_store(q11, &sQ[sg_r + 8][sg_c + 8], 32);\n"
          << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
          << "      #pragma clang loop unroll(full)\n"
          << "      for (int step = 0; step < 8; ++step) {\n"
          << "        const int idx = tid + step * 128;\n"
          << "        const int rr = idx >> 5, cc = idx & 31;\n"
          << "        const float qv = sQ[rr][cc];\n";
      for (int kk = 0; kk < 4; ++kk) {
        double w = W_eff(r, k_base + kk);
        if (std::abs(w) < 1e-11) continue;
        if (std::abs(w - 1.0) < 1e-11)       out << "        sC[" << kk << "][rr][cc] += qv;\n";
        else if (std::abs(w + 1.0) < 1e-11)  out << "        sC[" << kk << "][rr][cc] -= qv;\n";
        else                                 out << "        sC[" << kk << "][rr][cc] += " << fmt_f(w) << " * qv;\n";
      }
      out << "      }\n"
          << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
          << "    }\n";
    }

    out << "    // Write planes " << k_base << ".." << (k_base + 3) << "\n"
        << "    #pragma clang loop unroll(full)\n"
        << "    for (int step = 0; step < 8; ++step) {\n"
        << "      const int idx = tid + step * 128;\n"
        << "      const int rr = idx >> 5, cc = idx & 31;\n"
        << "      const int gm = row0 + rr, gn = col0 + cc;\n"
        << "      if (gm < M && gn < N) {\n"
        << "        const ulong off = ulong(gm) * ulong(N) + ulong(gn);\n";
    for (int kk = 0; kk < 4; ++kk) {
      out << "        {\n"
          << "          const ulong coff = " << (k_base + kk) << "UL * strideC + off;\n"
          << "          const float v = sC[" << kk << "][rr][cc];\n"
          << "          C[coff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[coff]);\n"
          << "        }\n";
    }
    out << "      }\n"
        << "    }\n"
        << "  }\n";
    if (pass == 0) out << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  }
  out << "}\n\n";
}

// Convenience helper: emit complete standalone MSL source containing all Phase 7 1-dispatch
// fused kernels (Cl(3,1), Cl(3,0), R[D4], Octonions O) + standard pack/unpack & batch kernels
// for Cl(3,1) and Octonions so tests can compile them in a single MTLLibrary.
inline std::string emit_phase7_fused1d_metal_source(const WedderburnDecomposition& dec_cl31,
                                                    const WedderburnDecomposition& dec_cl30,
                                                    const WedderburnDecomposition& dec_d4,
                                                    const BilinearPlan& oct_plan) {
  std::ostringstream out;
  out << "#include <metal_stdlib>\n"
      << "#include <metal_simdgroup_matrix>\n"
      << "#if __METAL_VERSION__ >= 400\n"
      << "#include <metal_tensor>\n"
      << "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
      << "using namespace mpp::tensor_ops;\n"
      << "#endif\n"
      << "using namespace metal;\n\n"
      << "#define WB_M4_BM 64\n"
      << "#define WB_M4_BN 64\n"
      << "#define WB_SG_BM 32\n"
      << "#define WB_SG_BN 32\n\n"
      << "struct WbGemmParams {\n"
      << "  uint32_t M, N, K;\n"
      << "  float alpha, beta;\n"
      << "};\n\n";

  // 1-Dispatch Fused Kernels for Cl(3,1), Cl(3,0), R[D4], Octonions O (fp32 + fp16, fwd + bwd_dA + bwd_dB)
  struct Mode { const char* tag; bool ta; bool tb; };
  const Mode modes[3] = {
      {"fwd",    false, false},
      {"bwd_dA", false, true},
      {"bwd_dB", true,  false},
  };
  const char* precs[2][2] = {{"fp32", "float"}, {"fp16", "half"}};

  for (int pi = 0; pi < 2; ++pi) {
    for (const auto& m : modes) {
      emit_fused1d_m4r_kernel(out, std::string("wb_gemm_") + m.tag + "_cl31_fused1d_" + precs[pi][0],
                              precs[pi][1], dec_cl31, m.ta, m.tb);
      emit_fused1d_m2c_kernel(out, std::string("wb_gemm_") + m.tag + "_cl30_fused1d_" + precs[pi][0],
                              precs[pi][1], dec_cl30, m.ta, m.tb);
      emit_fused1d_r4_m2r_kernel(out, std::string("wb_gemm_") + m.tag + "_d4_fused1d_" + precs[pi][0],
                                 precs[pi][1], dec_d4, m.ta, m.tb);
      // Cyclic transpose (U,V,W) for Octonions: fwd=(U,V,W), dA=(W,V,U), dB=(U,W,V)
      const Mat& Ue = (!m.ta && !m.tb) ? oct_plan.U : ((!m.ta && m.tb) ? oct_plan.W : oct_plan.U);
      const Mat& Ve = (!m.ta && !m.tb) ? oct_plan.V : ((!m.ta && m.tb) ? oct_plan.V : oct_plan.W);
      const Mat& We = (!m.ta && !m.tb) ? oct_plan.W : ((!m.ta && m.tb) ? oct_plan.U : oct_plan.V);
      emit_fused1d_bilinear_d8_kernel(out, std::string("wb_gemm_") + m.tag + "_o_fused1d_" + precs[pi][0],
                                      precs[pi][1], Ue, Ve, We, m.ta, m.tb);
    }
  }
  // Mixed-precision 1-dispatch Cl(3,1): reads FP32 master weights/activations directly, packs F to FP16
  // in threadgroup memory, runs Metal 4 matmul2d FP16->FP32 -> 1 dispatch, 0 B scratch!
  for (const auto& m : modes) {
    emit_fused1d_m4r_kernel(out, std::string("wb_gemm_") + m.tag + "_cl31_fused1d_f32_to_f16",
                            "float", dec_cl31, m.ta, m.tb, "half");
  }

  // Also emit Wedderburn pack/unpack kernels for Cl(3,1), Cl(3,0), R[D4] and prep/recombine for C, H, O
  // so both Metal 4 Packed and MPS-Factored can share the exact same transform kernels!
  codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_pack_cl31_f32", "float", "float", dec_cl31, codegen_detail::PackLayout::SoA, false);
  codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_pack_cl31_f16", "half",  "half",  dec_cl31, codegen_detail::PackLayout::SoA, false);
  codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_pack_cl31_f32_to_f16", "float", "half", dec_cl31, codegen_detail::PackLayout::SoA, false);
  codegen_detail::emit_wedderburn_unpack_kernel_ex(out, "wb_unpack_cl31_f32", dec_cl31, codegen_detail::PackLayout::SoA, false);

  codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_pack_cl30_f32", "float", "float", dec_cl30, codegen_detail::PackLayout::SoA, false);
  codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_pack_cl30_f16", "half",  "half",  dec_cl30, codegen_detail::PackLayout::SoA, false);
  codegen_detail::emit_wedderburn_unpack_kernel_ex(out, "wb_unpack_cl30_f32", dec_cl30, codegen_detail::PackLayout::SoA, false);

  codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_pack_d4_f32", "float", "float", dec_d4, codegen_detail::PackLayout::SoA, false);
  codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_pack_d4_f16", "half",  "half",  dec_d4, codegen_detail::PackLayout::SoA, false);
  codegen_detail::emit_wedderburn_unpack_kernel_ex(out, "wb_unpack_d4_f32", dec_d4, codegen_detail::PackLayout::SoA, false);

  // Prep & recombine for C (3M), H (8M), O (32M) for MPS-Factored & Metal 4 Packed comparisons
  auto leaf_c3 = detail::make_leaf_scheme(DivAlg::C, LoweringMode::MIN_MUL);
  auto leaf_h8 = detail::make_leaf_scheme(DivAlg::H, LoweringMode::MIN_MUL);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_c3_u_f32", "float", 2, 3, leaf_c3.U);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_c3_v_f32", "float", 2, 3, leaf_c3.V);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_c3_u_f16", "half",  2, 3, leaf_c3.U);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_c3_v_f16", "half",  2, 3, leaf_c3.V);
  codegen_detail::emit_m4_recombine_kernel(out, "wb_recombine_c3_f32", 2, 3, leaf_c3.W);

  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_h8_u_f32", "float", 4, 8, leaf_h8.U);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_h8_v_f32", "float", 4, 8, leaf_h8.V);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_h8_u_f16", "half",  4, 8, leaf_h8.U);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_h8_v_f16", "half",  4, 8, leaf_h8.V);
  codegen_detail::emit_m4_recombine_kernel(out, "wb_recombine_h8_f32", 4, 8, leaf_h8.W);

  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_o32_u_f32", "float", 8, 32, oct_plan.U);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_o32_v_f32", "float", 8, 32, oct_plan.V);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_o32_w_f32", "float", 8, 32, oct_plan.W);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_o32_u_f16", "half",  8, 32, oct_plan.U);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_o32_v_f16", "half",  8, 32, oct_plan.V);
  codegen_detail::emit_m4_prep_kernel(out, "wb_prep_o32_w_f16", "half",  8, 32, oct_plan.W);
  codegen_detail::emit_m4_recombine_kernel(out, "wb_recombine_o32_w_f32", 8, 32, oct_plan.W);
  codegen_detail::emit_m4_recombine_kernel(out, "wb_recombine_o32_u_f32", 8, 32, oct_plan.U);
  codegen_detail::emit_m4_recombine_kernel(out, "wb_recombine_o32_v_f32", 8, 32, oct_plan.V);

  // Float <-> Half conversion helper + elementwise training helpers (tanh, tanh_bwd, adam, mse)
  out << "kernel void wb_f32_to_f16(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]],\n"
      << "                          constant uint32_t& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {\n"
      << "  if (gid < n) dst[gid] = half(src[gid]);\n"
      << "}\n\n"
      << "kernel void wb_add_bias_tanh(device const float* z [[buffer(0)]], device const float* b [[buffer(1)]],\n"
      << "                             device float* act [[buffer(2)]], constant uint2& dims [[buffer(3)]],\n"
      << "                             uint2 gid [[thread_position_in_grid]]) {\n"
      << "  // dims = (M, total_cols = d * N_a); z/act in SoA [d, M, N_a], b in [d, N_a]\n"
      << "  const uint M = dims.x, N_a = dims.y;\n"
      << "  const uint c = gid.y / M, m = gid.y % M, n = gid.x;\n"
      << "  if (n >= N_a) return;\n"
      << "  const ulong idx = (ulong(c) * ulong(M) + ulong(m)) * ulong(N_a) + ulong(n);\n"
      << "  act[idx] = tanh(z[idx] + b[ulong(c) * ulong(N_a) + ulong(n)]);\n"
      << "}\n\n"
      << "kernel void wb_mse_grad(device const float* pred [[buffer(0)]], device const float* target [[buffer(1)]],\n"
      << "                        device float* dpred [[buffer(2)]], constant uint32_t& n [[buffer(3)]],\n"
      << "                        constant float& scale [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
      << "  if (gid < n) dpred[gid] = scale * (pred[gid] - target[gid]);\n"
      << "}\n\n"
      << "kernel void wb_tanh_bwd(device const float* dact [[buffer(0)]], device const float* act [[buffer(1)]],\n"
      << "                        device float* dz [[buffer(2)]], constant uint32_t& n [[buffer(3)]],\n"
      << "                        uint gid [[thread_position_in_grid]]) {\n"
      << "  if (gid < n) { const float a = act[gid]; dz[gid] = dact[gid] * (1.0f - a * a); }\n"
      << "}\n\n"
      << "struct WbAdamParams { uint32_t n; float lr, beta1, beta2, eps, bc1, bc2; };\n"
      << "kernel void wb_adam_step(device float* w [[buffer(0)]], device const float* g [[buffer(1)]],\n"
      << "                         device float* m [[buffer(2)]], device float* v [[buffer(3)]],\n"
      << "                         constant WbAdamParams& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
      << "  if (gid >= p.n) return;\n"
      << "  const float gi = g[gid];\n"
      << "  const float mi = p.beta1 * m[gid] + (1.0f - p.beta1) * gi;\n"
      << "  const float vi = p.beta2 * v[gid] + (1.0f - p.beta2) * gi * gi;\n"
      << "  m[gid] = mi; v[gid] = vi;\n"
      << "  w[gid] -= p.lr * (mi / p.bc1) / (sqrt(vi / p.bc2) + p.eps);\n"
      << "}\n\n"
      << "kernel void wb_bias_grad(device const float* dz [[buffer(0)]], device float* db [[buffer(1)]],\n"
      << "                         constant uint2& dims [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint M = dims.x, N_a = dims.y;\n"
      << "  const uint c = gid.y, n = gid.x;\n"
      << "  if (n >= N_a) return;\n"
      << "  float s = 0.0f;\n"
      << "  const ulong base = ulong(c) * ulong(M) * ulong(N_a) + ulong(n);\n"
      << "  for (uint m = 0; m < M; ++m) s += dz[base + ulong(m) * ulong(N_a)];\n"
      << "  db[ulong(c) * ulong(N_a) + ulong(n)] = s;\n"
      << "}\n\n";

  // Metal 4 batched GEMM kernels + C/H/Cl30/D4/Cl31 packed GEMM kernels
  out << "#if __METAL_VERSION__ >= 400\n";
  codegen_detail::emit_m4_batch_gemm_kernels(out);
  // Complex 4M on M_2(C) packed (2 planes: Re, Im) for Cl(3,0) Metal 4 Packed
  auto leaf_c4 = detail::make_leaf_scheme(DivAlg::C, LoweringMode::STABLE);
  codegen_detail::emit_m4_stable_kernel(out, "wb_m4_c_fwd_f32", "float", 2, false, false, leaf_c4.U, leaf_c4.V, leaf_c4.W);
  codegen_detail::emit_m4_stable_kernel(out, "wb_m4_c_fwd_f16", "half",  2, false, false, leaf_c4.U, leaf_c4.V, leaf_c4.W);
  out << "#endif\n";

  return out.str();
}

// Emit standalone zero-dependency wedderburn_octonion.h (Stage 1C Cayley-Dickson R=32/64)
inline std::string emit_standalone_octonion_h(const NonAssociativePlan& oct) {
  std::ostringstream out;
  out << "#pragma once\n"
      << "// ============================================================================\n"
      << "// wedderburn-gemm — Standalone Stage 1C Non-Associative Octonions O (R=32/64)\n"
      << "// Origin: [OUR IDEA: wedderburn-gemm] (AUTO-GENERATED)\n"
      << "// Cayley-Dickson doubling O = H (+) l*H + 4x Howell-Lafon 8M (-50.0% FLOP cut)\n"
      << "// Automatic Burgisser-Clausen-Shokrollahi cyclic-transpose fwd / bwd_dA / bwd_dB\n"
      << "// ============================================================================\n\n"
      << "#include \"wedderburn_abi.h\"\n"
      << "#include <cmath>\n"
      << "#include <cstddef>\n"
      << "#include <vector>\n\n"
      << "#define WB_OCT_DIM 8\n"
      << "#define WB_OCT_RANK 32\n"
      << "#define WB_OCT_IS_ASSOCIATIVE 0\n"
      << "#define WB_OCT_SUPPORTS_C4_POLAR 0\n\n"
      << "namespace wb_oct {\n\n"
      << "static constexpr double U[32][8] = {\n";
  for (int r = 0; r < 32; ++r) {
    out << "  {";
    for (int i = 0; i < 8; ++i) out << (i ? ", " : "") << codegen_detail::fmt_d(oct.plan.U(r, i));
    out << "}" << (r < 31 ? "," : "") << "\n";
  }
  out << "};\nstatic constexpr double V[32][8] = {\n";
  for (int r = 0; r < 32; ++r) {
    out << "  {";
    for (int i = 0; i < 8; ++i) out << (i ? ", " : "") << codegen_detail::fmt_d(oct.plan.V(r, i));
    out << "}" << (r < 31 ? "," : "") << "\n";
  }
  out << "};\nstatic constexpr double W[32][8] = {\n";
  for (int r = 0; r < 32; ++r) {
    out << "  {";
    for (int i = 0; i < 8; ++i) out << (i ? ", " : "") << codegen_detail::fmt_d(oct.plan.W(r, i));
    out << "}" << (r < 31 ? "," : "") << "\n";
  }
  out << "};\n\n"
      << "inline void gemm_bilinear_fp64(const double* A, const double* B, double* C,\n"
      << "                               const WbGemmParams& p, bool transA, bool transB,\n"
      << "                               const double (&Um)[32][8], const double (&Vm)[32][8], const double (&Wm)[32][8]) {\n"
      << "  const size_t M = p.M, N = p.N, K = p.K;\n"
      << "  const size_t sA = M * K, sB = K * N, sC = M * N;\n"
      << "  const double alpha = double(p.alpha), beta = double(p.beta);\n"
      << "  for (size_t idx = 0; idx < 8 * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);\n"
      << "  std::vector<double> Ah(sA), Bh(sB), Ph(sC);\n"
      << "  for (int r = 0; r < 32; ++r) {\n"
      << "    std::fill(Ah.begin(), Ah.end(), 0.0);\n"
      << "    std::fill(Bh.begin(), Bh.end(), 0.0);\n"
      << "    for (int i = 0; i < 8; ++i) {\n"
      << "      if (Um[r][i] != 0.0) { const double* ap = A + size_t(i) * sA; for (size_t t = 0; t < sA; ++t) Ah[t] += Um[r][i] * ap[t]; }\n"
      << "      if (Vm[r][i] != 0.0) { const double* bp = B + size_t(i) * sB; for (size_t t = 0; t < sB; ++t) Bh[t] += Vm[r][i] * bp[t]; }\n"
      << "    }\n"
      << "    for (size_t m = 0; m < M; ++m) {\n"
      << "      for (size_t n = 0; n < N; ++n) {\n"
      << "        double acc = 0.0;\n"
      << "        for (size_t k = 0; k < K; ++k) {\n"
      << "          double av = transA ? Ah[k * M + m] : Ah[m * K + k];\n"
      << "          double bv = transB ? Bh[n * K + k] : Bh[k * N + n];\n"
      << "          acc += av * bv;\n"
      << "        }\n"
      << "        Ph[m * N + n] = acc;\n"
      << "      }\n"
      << "    }\n"
      << "    for (int k = 0; k < 8; ++k) {\n"
      << "      const double w = alpha * Wm[r][k];\n"
      << "      if (w == 0.0) continue;\n"
      << "      double* cp = C + size_t(k) * sC;\n"
      << "      for (size_t t = 0; t < sC; ++t) cp[t] += w * Ph[t];\n"
      << "    }\n"
      << "  }\n"
      << "}\n\n"
      << "inline void wb_gemm_fwd_o_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {\n"
      << "  gemm_bilinear_fp64(A, B, C, p, false, false, U, V, W);\n"
      << "}\n"
      << "inline void wb_gemm_bwd_dA_o_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {\n"
      << "  gemm_bilinear_fp64(dC, B, dA, p, false, true, W, V, U);\n"
      << "}\n"
      << "inline void wb_gemm_bwd_dB_o_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {\n"
      << "  gemm_bilinear_fp64(A, dC, dB, p, true, false, U, W, V);\n"
      << "}\n\n"
      << "}  // namespace wb_oct\n";
  return out.str();
}

// Emit standalone optional Apple MPS-Factored plug-in (depends ONLY on wedderburn_abi.h + Apple MPS!)
inline std::string emit_standalone_mps_h() {
  return R"MPSH(#pragma once
// ============================================================================
// wedderburn-gemm — Optional Standalone Apple MPS-Factored Plug-In (v0.7)
// Origin: [OUR IDEA: wedderburn-gemm] (AUTO-GENERATED)
// Depends ONLY on wedderburn_abi.h and Apple Metal / MetalPerformanceShaders.
// Mirrors wedderburn_cuda_cublas.cuh for portable Apple Silicon (M1-M5) Macs.
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "wedderburn_abi.h"

#include <cstdint>
#include <map>
#include <tuple>

namespace wb_mps {

struct GemmKey {
  uint32_t M, N, K;
  bool transA, transB;
  double alpha, beta;
  bool operator<(const GemmKey& o) const {
    return std::tie(M, N, K, transA, transB, alpha, beta) <
           std::tie(o.M, o.N, o.K, o.transA, o.transB, o.alpha, o.beta);
  }
};

struct Context {
  id<MTLDevice> device = nil;
  std::map<GemmKey, MPSMatrixMultiplication*> cache;

  explicit Context(id<MTLDevice> dev) : device(dev) {}

  MPSMatrixMultiplication* get_gemm(uint32_t M, uint32_t N, uint32_t K,
                                    bool transA, bool transB,
                                    double alpha = 1.0, double beta = 0.0) {
    GemmKey key{M, N, K, transA, transB, alpha, beta};
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:device
         transposeLeft:transA
        transposeRight:transB
            resultRows:M
         resultColumns:N
       interiorColumns:K
                 alpha:alpha
                  beta:beta];
    cache[key] = mm;
    return mm;
  }

  void encode_real_gemm(id<MTLCommandBuffer> cmd,
                        id<MTLBuffer> bufA, NSUInteger offA,
                        id<MTLBuffer> bufB, NSUInteger offB,
                        id<MTLBuffer> bufC, NSUInteger offC,
                        uint32_t M, uint32_t N, uint32_t K,
                        bool transA, bool transB, bool in_fp16,
                        double alpha = 1.0, double beta = 0.0) {
    const MPSDataType dt_in = in_fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const uint32_t a_rows = transA ? K : M, a_cols = transA ? M : K;
    const uint32_t b_rows = transB ? N : K, b_cols = transB ? K : N;
    MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols rowBytes:NSUInteger(a_cols) * elem_in dataType:dt_in];
    MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols rowBytes:NSUInteger(b_cols) * elem_in dataType:dt_in];
    MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:NSUInteger(N) * 4 dataType:MPSDataTypeFloat32];
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:dA];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:dB];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:dC];
    [get_gemm(M, N, K, transA, transB, alpha, beta) encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
  }

  // Batched rank-R real GEMMs (for C 3M, H 8M, Octonions O 32M)
  void encode_batched_gemm(id<MTLCommandBuffer> cmd,
                           id<MTLBuffer> bufA, id<MTLBuffer> bufB, id<MTLBuffer> bufQ,
                           uint32_t R, uint32_t M, uint32_t N, uint32_t K,
                           bool transA, bool transB, bool in_fp16) {
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const NSUInteger planeA = NSUInteger(M) * NSUInteger(K) * elem_in;
    const NSUInteger planeB = NSUInteger(K) * NSUInteger(N) * elem_in;
    const NSUInteger planeQ = NSUInteger(M) * NSUInteger(N) * 4;
    for (uint32_t r = 0; r < R; ++r) {
      encode_real_gemm(cmd, bufA, r * planeA, bufB, r * planeB, bufQ, r * planeQ,
                       M, N, K, transA, transB, in_fp16, 1.0, 0.0);
    }
  }

  // Generic Wedderburn-Packed block dispatch driven directly by WB_ALGEBRAS[idx]!
  void encode_wedderburn_groups(id<MTLCommandBuffer> cmd,
                                const WbAlgDesc& desc,
                                id<MTLBuffer> bufPA, id<MTLBuffer> bufPB, id<MTLBuffer> bufPC,
                                uint32_t M, uint32_t N, uint32_t K,
                                bool transA, bool transB, bool in_fp16) {
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const NSUInteger planeA = NSUInteger(M) * NSUInteger(K);
    const NSUInteger planeB = NSUInteger(K) * NSUInteger(N);
    const NSUInteger planeC = NSUInteger(M) * NSUInteger(N);
    for (uint32_t gi = 0; gi < desc.num_groups; ++gi) {
      const WbBlockGroupDesc& g = desc.groups[gi];
      const uint32_t n = g.mat_n, n2 = n * n;
      const uint32_t Mn = M * n, Nn = N * n, Kn = K * n;
      if (g.div_type == WbDivType::R) {
        for (uint32_t b = 0; b < g.batch_count; ++b) {
          const NSUInteger off = NSUInteger(g.f_offset + b * n2);
          encode_real_gemm(cmd, bufPA, off * planeA * elem_in, bufPB, off * planeB * elem_in,
                           bufPC, off * planeC * 4, Mn, Nn, Kn, transA, transB, in_fp16, 1.0, 0.0);
        }
      } else if (g.div_type == WbDivType::C) {
        const NSUInteger offAr = NSUInteger(g.f_offset) * planeA * elem_in;
        const NSUInteger offAi = NSUInteger(g.f_offset + n2) * planeA * elem_in;
        const NSUInteger offBr = NSUInteger(g.f_offset) * planeB * elem_in;
        const NSUInteger offBi = NSUInteger(g.f_offset + n2) * planeB * elem_in;
        const NSUInteger offCr = NSUInteger(g.f_offset) * planeC * 4;
        const NSUInteger offCi = NSUInteger(g.f_offset + n2) * planeC * 4;
        if (!transA && !transB) {
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, false, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, false, false, in_fp16, -1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, false, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, false, false, in_fp16,  1.0, 1.0);
        } else if (!transA && transB) {
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, false, true, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, false, true, in_fp16,  1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, false, true, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, false, true, in_fp16, -1.0, 1.0);
        } else {
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, true, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, true, false, in_fp16,  1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, true, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, true, false, in_fp16, -1.0, 1.0);
        }
      }
    }
  }
};

}  // namespace wb_mps
)MPSH";
}

}  // namespace fused1d
}  // namespace wb
