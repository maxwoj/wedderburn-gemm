#pragma once
// wedderburn-gemm — Stage 4: General Multi-Backend Packed Block-Wedderburn Codegen
// Origin: [OUR IDEA: wedderburn-gemm]
// Zero hand-coded algebra cases! Given ANY Maehara-Murota WedderburnDecomposition
// (C, H, Cl(3,0) ~= M_2(C), R[D4] ~= R^4 + M_2(R), or arbitrary custom *-algebra),
// emits self-contained, zero-dependency standalone artifacts:
//   1. wedderburn_abi.h           — Shared C++20 / MSL WbGemmParams & block schedule metadata
//   2. wedderburn_cpu.h           — Golden FP64 oracle + multi-core ARM64 NEON (M=1 FP32/INT8 & GEMM)
//   3. wedderburn_kernels.metal   — Standalone MSL 3.1/4.0 shaders:
//        * Division leaves (R batched, C 4M/3M, H 16M/8M) in fp32, sg_fp16, m4_fp16
//        * General orthogonal Wedderburn pack/unpack kernels (F -> packed blocks -> F^T)
//        * Automatic Burgisser-Clausen-Shokrollahi cyclic-transpose & orthogonal adjoints (dA, dB)

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"
#include "maehara_murota.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {

struct CodegenTarget {
  std::string slug;  // "c", "h", "cl30", "d4", ...
  AlgebraSpec spec;
  WedderburnDecomposition dec;
  BilinearPlan stable_plan;
  BilinearPlan minmul_plan;
};

// Group consecutive Wedderburn blocks that share (div_alg, mat_n) for batched GPU dispatch
struct BlockGroup {
  DivAlg div_alg = DivAlg::R;
  int mat_n = 1;
  int f_offset = 0;
  int batch_count = 1;
};

inline std::vector<BlockGroup> group_wedderburn_blocks(const WedderburnDecomposition& dec) {
  std::vector<BlockGroup> groups;
  for (const auto& blk : dec.blocks) {
    if (!groups.empty() &&
        groups.back().div_alg == blk.div_alg &&
        groups.back().mat_n == blk.mat_n &&
        blk.div_alg == DivAlg::R && blk.mat_n == 1) {
      groups.back().batch_count += 1;
    } else {
      groups.push_back({blk.div_alg, blk.mat_n, blk.f_offset, 1});
    }
  }
  return groups;
}

inline bool is_direct_division_leaf(const WedderburnDecomposition& dec) {
  if (dec.blocks.size() != 1) return false;
  const auto& b = dec.blocks[0];
  if (b.mat_n != 1) return false;
  if (b.div_alg != DivAlg::C && b.div_alg != DivAlg::H) return false;
  // Direct leaf when F is identity (canonical C or H basis)
  return mat_max_abs_diff(dec.F, Mat::eye(dec.dim)) < 1e-12;
}

// Simple matrix algebra M_n(D) with n > 1 (e.g. Cl(3,0) ~= M_2(C) -> minimal left spinor ideal C^2!)
inline bool has_minimal_spinor_module(const WedderburnDecomposition& dec) {
  return dec.blocks.size() == 1 && dec.blocks[0].mat_n > 1;
}

namespace codegen_detail {

inline std::string fmt_f(double v) {
  if (std::abs(v) < 1e-12) return "0.0f";
  if (std::abs(v - 1.0) < 1e-12) return "1.0f";
  if (std::abs(v + 1.0) < 1e-12) return "-1.0f";
  if (std::abs(v - 0.5) < 1e-12) return "0.5f";
  if (std::abs(v + 0.5) < 1e-12) return "-0.5f";
  std::ostringstream oss;
  oss << std::setprecision(9) << v;
  std::string s = oss.str();
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
    s += ".0";
  }
  return s + "f";
}

inline std::string fmt_d(double v) {
  if (std::abs(v) < 1e-14) return "0.0";
  if (std::abs(v - 1.0) < 1e-14) return "1.0";
  if (std::abs(v + 1.0) < 1e-14) return "-1.0";
  if (std::abs(v - 0.5) < 1e-14) return "0.5";
  if (std::abs(v + 0.5) < 1e-14) return "-0.5";
  std::ostringstream oss;
  oss << std::setprecision(17) << v;
  return oss.str();
}

inline std::string emit_lincomb_expr(const Mat& M, int row, int d,
                                     const std::string& prefix,
                                     const std::string& suffix,
                                     const std::string& cast_type = "") {
  std::ostringstream oss;
  bool first = true;
  for (int c = 0; c < d; ++c) {
    double w = M(row, c);
    if (std::abs(w) < 1e-11) continue;
    std::string term = prefix + std::to_string(c) + suffix;
    if (std::abs(w - 1.0) < 1e-11) {
      oss << (first ? "" : " + ") << term;
    } else if (std::abs(w + 1.0) < 1e-11) {
      oss << (first ? "-" : " - ") << term;
    } else {
      std::string lit = fmt_f(std::abs(w));
      if (!cast_type.empty()) lit = cast_type + "(" + lit + ")";
      if (w > 0.0) oss << (first ? "" : " + ") << lit << " * " << term;
      else         oss << (first ? "-" : " - ") << lit << " * " << term;
    }
    first = false;
  }
  if (first) return cast_type.empty() ? "0.0f" : (cast_type + "(0.0f)");
  return oss.str();
}

struct StableTerm {
  int a_plane;
  int b_plane;
  double coeff;
};

inline std::vector<std::vector<StableTerm>> extract_stable_terms(
    const Mat& U, const Mat& V, const Mat& W, int d) {
  std::vector<std::vector<StableTerm>> per_out(d);
  const int R = U.rows;
  for (int r = 0; r < R; ++r) {
    int ai = -1, bj = -1;
    double ua = 0.0, vb = 0.0;
    for (int i = 0; i < d; ++i) {
      if (std::abs(U(r, i)) > 1e-12) {
        if (ai != -1) throw std::runtime_error("Non-monomial U in STABLE single-term extractor");
        ai = i; ua = U(r, i);
      }
      if (std::abs(V(r, i)) > 1e-12) {
        if (bj != -1) throw std::runtime_error("Non-monomial V in STABLE single-term extractor");
        bj = i; vb = V(r, i);
      }
    }
    for (int k = 0; k < d; ++k) {
      double wk = W(r, k);
      if (std::abs(wk) > 1e-12) {
        per_out[k].push_back({ai, bj, ua * vb * wk});
      }
    }
  }
  return per_out;
}

// Metal 4 STABLE kernel (64x64, dynamic K, grid.z = d)
inline void emit_m4_stable_kernel(std::ostringstream& out,
                                  const std::string& fn_name,
                                  const std::string& in_type,
                                  int d,
                                  bool transA, bool transB,
                                  const Mat& U_eff, const Mat& V_eff, const Mat& W_eff) {
  auto terms = extract_stable_terms(U_eff, V_eff, W_eff, d);

  out << "kernel void " << fn_name << "(\n"
      << "    device " << in_type << "* A [[buffer(0)]],\n"
      << "    device " << in_type << "* B [[buffer(1)]],\n"
      << "    device float* C [[buffer(2)]],\n"
      << "    constant WbGemmParams& p [[buffer(3)]],\n"
      << "    uint3 tgid [[threadgroup_position_in_grid]]) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
      << "  const int plane_out = int(tgid.z);\n"
      << "  if (plane_out >= " << d << ") return;\n"
      << "  const int row0 = int(tgid.y) * WB_M4_BM;\n"
      << "  const int col0 = int(tgid.x) * WB_M4_BN;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const ulong strideA = ulong(M) * ulong(K);\n"
      << "  const ulong strideB = ulong(K) * ulong(N);\n"
      << "  const ulong strideC = ulong(M) * ulong(N);\n\n"
      << "  constexpr auto desc_mul = matmul2d_descriptor(\n"
      << "      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), "
      << (transA ? "true" : "false") << ", " << (transB ? "true" : "false")
      << ", false, matmul2d_descriptor::mode::multiply);\n"
      << "  constexpr auto desc_acc = matmul2d_descriptor(\n"
      << "      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), "
      << (transA ? "true" : "false") << ", " << (transB ? "true" : "false")
      << ", false, matmul2d_descriptor::mode::multiply_accumulate);\n"
      << "  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
      << "  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n\n"
      << "  auto mkA = [&](int comp) {\n"
      << "    auto t = tensor<device " << in_type << ", dextents<int32_t, 2>, tensor_inline>(\n"
      << "        A + ulong(comp) * strideA, dextents<int32_t, 2>("
      << (transA ? "M, K" : "K, M") << "));\n"
      << "    return " << (transA ? "t.slice(row0, 0)" : "t.slice(0, row0)") << ";\n"
      << "  };\n"
      << "  auto mkB = [&](int comp) {\n"
      << "    auto t = tensor<device " << in_type << ", dextents<int32_t, 2>, tensor_inline>(\n"
      << "        B + ulong(comp) * strideB, dextents<int32_t, 2>("
      << (transB ? "K, N" : "N, K") << "));\n"
      << "    return " << (transB ? "t.slice(0, col0)" : "t.slice(col0, 0)") << ";\n"
      << "  };\n"
      << "  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(\n"
      << "      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));\n"
      << "  auto sC = tC.slice(col0, row0);\n\n"
      << "  auto sA_probe = mkA(0);\n"
      << "  auto sB_probe = mkB(0);\n"
      << "  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();\n"
      << "  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();\n"
      << "  bool has_neg = false;\n\n"
      << "  switch (plane_out) {\n";

  for (int k = 0; k < d; ++k) {
    std::vector<StableTerm> pos, neg;
    for (const auto& t : terms[k]) {
      if (t.coeff > 0.0) pos.push_back(t);
      else               neg.push_back(t);
    }
    out << "    case " << k << ": {\n";
    if (!pos.empty()) {
      for (size_t idx = 0; idx < pos.size(); ++idx) {
        out << "      { auto sA = mkA(" << pos[idx].a_plane << "); auto sB = mkB("
            << pos[idx].b_plane << "); " << (idx == 0 ? "op_mul" : "op_acc")
            << ".run(sA, sB, c_pos); }\n";
      }
    } else {
      out << "      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) if (c_pos.is_valid_element(i)) c_pos[i] = 0.0f;\n";
    }
    if (!neg.empty()) {
      out << "      has_neg = true;\n";
      for (size_t idx = 0; idx < neg.size(); ++idx) {
        out << "      { auto sA = mkA(" << neg[idx].a_plane << "); auto sB = mkB("
            << neg[idx].b_plane << "); " << (idx == 0 ? "op_mul" : "op_acc")
            << ".run(sA, sB, c_neg); }\n";
      }
    }
    out << "      break;\n"
        << "    }\n";
  }

  out << "  }\n\n"
      << "  if (p.beta == 0.0f) {\n"
      << "    if (has_neg || p.alpha != 1.0f) {\n"
      << "      #pragma clang loop unroll(full)\n"
      << "      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {\n"
      << "        if (c_pos.is_valid_element(i)) {\n"
      << "          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];\n"
      << "          c_pos[i] = p.alpha * v;\n"
      << "        }\n"
      << "      }\n"
      << "    }\n"
      << "  } else {\n"
      << "    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();\n"
      << "    c_old.load(sC);\n"
      << "    #pragma clang loop unroll(full)\n"
      << "    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {\n"
      << "      if (c_pos.is_valid_element(i)) {\n"
      << "        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];\n"
      << "        c_pos[i] = p.alpha * v + p.beta * c_old[i];\n"
      << "      }\n"
      << "    }\n"
      << "  }\n"
      << "  c_pos.store(sC);\n"
      << "}\n\n";
}

inline void emit_m4_prep_kernel(std::ostringstream& out,
                                const std::string& fn_name,
                                const std::string& in_type,
                                int d, int rank,
                                const Mat& M_lin) {
  out << "kernel void " << fn_name << "(\n"
      << "    device const " << in_type << "* src [[buffer(0)]],\n"
      << "    device " << in_type << "* dst [[buffer(1)]],\n"
      << "    constant uint32_t& plane_elems [[buffer(2)]],\n"
      << "    uint gid [[thread_position_in_grid]]) {\n"
      << "  if (gid >= plane_elems) return;\n"
      << "  const ulong stride = ulong(plane_elems);\n";
  for (int i = 0; i < d; ++i) {
    out << "  const float s" << i << " = float(src[" << i << "UL * stride + ulong(gid)]);\n";
  }
  for (int r = 0; r < rank; ++r) {
    std::string expr = emit_lincomb_expr(M_lin, r, d, "s", "");
    out << "  dst[" << r << "UL * stride + ulong(gid)] = " << in_type << "(" << expr << ");\n";
  }
  out << "}\n\n";
}

inline void emit_m4_recombine_kernel(std::ostringstream& out,
                                     const std::string& fn_name,
                                     int d, int rank,
                                     const Mat& W_eff) {
  Mat W_T = W_eff.transpose();
  out << "kernel void " << fn_name << "(\n"
      << "    device const float* Q_hat [[buffer(0)]],\n"
      << "    device float* C [[buffer(1)]],\n"
      << "    constant WbGemmParams& p [[buffer(2)]],\n"
      << "    uint gid [[thread_position_in_grid]]) {\n"
      << "  const ulong plane_elems = ulong(p.M) * ulong(p.N);\n"
      << "  if (ulong(gid) >= plane_elems) return;\n";
  for (int r = 0; r < rank; ++r) {
    out << "  const float q" << r << " = Q_hat[" << r << "UL * plane_elems + ulong(gid)];\n";
  }
  for (int k = 0; k < d; ++k) {
    std::string expr = emit_lincomb_expr(W_T, k, rank, "q", "");
    out << "  {\n"
        << "    const ulong off = " << k << "UL * plane_elems + ulong(gid);\n"
        << "    const float v = " << expr << ";\n"
        << "    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);\n"
        << "  }\n";
  }
  out << "}\n\n";
}

// v0.5 Single-Pass Vectorized (float4 -> half4/float4) Fused Row-Major [M, d*K_a] -> MIN_MUL [rank, M, K_a]
inline void emit_m4_rm_to_minmul_kernel(std::ostringstream& out,
                                       const std::string& fn_name,
                                       const std::string& dst_type,
                                       int d, int rank,
                                       const Mat& M_lin) {
  const std::string dst4 = dst_type + "4";
  out << "kernel void " << fn_name << "(\n"
      << "    device const float* src [[buffer(0)]],\n"
      << "    device " << dst_type << "* dst [[buffer(1)]],\n"
      << "    constant WbBridgeParams& p [[buffer(2)]],\n"
      << "    uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint c0 = gid.x * 4u, r = gid.y;\n"
      << "  if (r >= p.M || c0 >= p.K_a) return;\n"
      << "  const ulong plane = ulong(p.M) * ulong(p.K_a);\n"
      << "  if ((p.K_a & 3u) == 0u) {\n"
      << "    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;\n"
      << "    const ulong vplane = plane >> 2;\n"
      << "    const ulong vKa = ulong(p.K_a) >> 2;\n"
      << "    const ulong vrm = ulong(r) * (vKa * " << d << "UL) + ulong(gid.x);\n"
      << "    device const float4* src4 = (device const float4*)src;\n"
      << "    device " << dst4 << "* dst4 = (device " << dst4 << "*)dst;\n";
  for (int i = 0; i < d; ++i) {
    out << "    const float4 s" << i << " = src4[vrm + " << i << "UL * vKa];\n";
  }
  for (int k = 0; k < rank; ++k) {
    std::string expr = emit_lincomb_expr(M_lin, k, d, "s", "");
    out << "    dst4[" << k << "UL * vplane + vpos] = " << dst4 << "(" << expr << ");\n";
  }
  out << "    return;\n"
      << "  }\n"
      << "  for (uint j = 0; j < 4u; ++j) {\n"
      << "    const uint c = c0 + j;\n"
      << "    if (c >= p.K_a) break;\n"
      << "    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);\n"
      << "    const ulong rm_base = ulong(r) * (ulong(p.K_a) * " << d << "UL) + ulong(c);\n";
  for (int i = 0; i < d; ++i) {
    out << "    const float s" << i << " = src[rm_base + " << i << "UL * ulong(p.K_a)];\n";
  }
  for (int k = 0; k < rank; ++k) {
    std::string expr = emit_lincomb_expr(M_lin, k, d, "s", "");
    out << "    dst[" << k << "UL * plane + pos] = " << dst_type << "(" << expr << ");\n";
  }
  out << "  }\n"
      << "}\n\n";
}

// v0.5 Single-Pass SoA FP32 [d, K_a, N_a] -> MIN_MUL FP16 [rank, K_a, N_a] (Persistent Weight Cache!)
inline void emit_m4_soa_to_minmul_f32_to_f16_kernel(std::ostringstream& out,
                                                    const std::string& fn_name,
                                                    int d, int rank,
                                                    const Mat& M_lin) {
  out << "kernel void " << fn_name << "(\n"
      << "    device const float* src [[buffer(0)]],\n"
      << "    device half* dst [[buffer(1)]],\n"
      << "    constant uint32_t& plane_elems [[buffer(2)]],\n"
      << "    uint gid [[thread_position_in_grid]]) {\n"
      << "  if (gid >= plane_elems) return;\n"
      << "  const ulong stride = ulong(plane_elems);\n";
  for (int i = 0; i < d; ++i) {
    out << "  const float s" << i << " = src[" << i << "UL * stride + ulong(gid)];\n";
  }
  for (int k = 0; k < rank; ++k) {
    std::string expr = emit_lincomb_expr(M_lin, k, d, "s", "");
    out << "  dst[" << k << "UL * stride + ulong(gid)] = half(" << expr << ");\n";
  }
  out << "}\n\n";
}

// v0.5 Single-Pass Vectorized (float4) Fused MIN_MUL Planes [rank, M, N_a] -> Row-Major [M, d*N_a]
inline void emit_m4_minmul_to_rm_kernel(std::ostringstream& out,
                                        const std::string& fn_name,
                                        int d, int rank,
                                        const Mat& W_eff) {
  Mat W_T = W_eff.transpose();
  out << "kernel void " << fn_name << "(\n"
      << "    device const float* Q_hat [[buffer(0)]],\n"
      << "    device float* dst [[buffer(1)]],\n"
      << "    constant WbBridgeParams& p [[buffer(2)]],\n"
      << "    uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint c0 = gid.x * 4u, r = gid.y;\n"
      << "  if (r >= p.M || c0 >= p.K_a) return;\n"
      << "  const ulong plane = ulong(p.M) * ulong(p.K_a);\n"
      << "  if ((p.K_a & 3u) == 0u) {\n"
      << "    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;\n"
      << "    const ulong vplane = plane >> 2;\n"
      << "    const ulong vKa = ulong(p.K_a) >> 2;\n"
      << "    const ulong vrm = ulong(r) * (vKa * " << d << "UL) + ulong(gid.x);\n"
      << "    device const float4* qp4 = (device const float4*)Q_hat;\n"
      << "    device float4* dst4 = (device float4*)dst;\n";
  for (int k = 0; k < rank; ++k) {
    out << "    const float4 q" << k << " = qp4[" << k << "UL * vplane + vpos];\n";
  }
  for (int i = 0; i < d; ++i) {
    std::string expr = emit_lincomb_expr(W_T, i, rank, "q", "");
    out << "    {\n"
        << "      const ulong off = vrm + " << i << "UL * vKa;\n"
        << "      const float4 v = " << expr << ";\n"
        << "      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);\n"
        << "    }\n";
  }
  out << "    return;\n"
      << "  }\n"
      << "  for (uint j = 0; j < 4u; ++j) {\n"
      << "    const uint c = c0 + j;\n"
      << "    if (c >= p.K_a) break;\n"
      << "    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);\n"
      << "    const ulong rm_base = ulong(r) * (ulong(p.K_a) * " << d << "UL) + ulong(c);\n";
  for (int k = 0; k < rank; ++k) {
    out << "    const float q" << k << " = Q_hat[" << k << "UL * plane + pos];\n";
  }
  for (int i = 0; i < d; ++i) {
    std::string expr = emit_lincomb_expr(W_T, i, rank, "q", "");
    out << "    {\n"
        << "      const ulong off = rm_base + " << i << "UL * ulong(p.K_a);\n"
        << "      const float v = " << expr << ";\n"
        << "      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);\n"
        << "    }\n";
  }
  out << "  }\n"
      << "}\n\n";
}

// v0.5 ZERO-Q_hat Epilogue-Fused Metal 4 MIN_MUL Kernel (32x64 tile, 4 simdgroups = 128 threads):
// Loops r=0..rank-1 computing ONLY rank matmuls (8M for H, 3M for C), accumulates into d in-register
// cooperative tensors c_0..c_{d-1}, and stores directly to SoA [d, M, N] OR Row-Major [M, d*N]!
inline void emit_m4_minmul_fused_kernel(std::ostringstream& out,
                                        const std::string& fn_name,
                                        const std::string& in_type,
                                        int d, int rank,
                                        bool transA, bool transB,
                                        const Mat& W_eff,
                                        bool rm_output) {
  out << "kernel void " << fn_name << "(\n"
      << "    device " << in_type << "* A_hat [[buffer(0)]],\n"
      << "    device " << in_type << "* B_hat [[buffer(1)]],\n"
      << "    device float* C [[buffer(2)]],\n"
      << "    constant WbGemmParams& p [[buffer(3)]],\n"
      << "    uint2 tgid [[threadgroup_position_in_grid]]";
  if (rm_output) {
    out << ",\n    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        << "    uint lane [[thread_index_in_simdgroup]]";
  }
  out << ") {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
      << "  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;\n"
      << "  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const ulong strideA = ulong(M) * ulong(K);\n"
      << "  const ulong strideB = ulong(K) * ulong(N);\n";
  if (!rm_output) {
    out << "  const ulong strideC = ulong(M) * ulong(N);\n";
  }
  out << "  constexpr auto desc = matmul2d_descriptor(\n"
      << "      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), "
      << (transA ? "true" : "false") << ", " << (transB ? "true" : "false")
      << ", false, matmul2d_descriptor::mode::multiply);\n"
      << "  matmul2d<desc, execution_simdgroups<4>> op;\n"
      << "  auto mkA = [&](int comp) {\n"
      << "    auto t = tensor<device " << in_type << ", dextents<int32_t, 2>, tensor_inline>(\n"
      << "        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(" << (transA ? "M, K" : "K, M") << "));\n"
      << "    return " << (transA ? "t.slice(row0, 0)" : "t.slice(0, row0)") << ";\n"
      << "  };\n"
      << "  auto mkB = [&](int comp) {\n"
      << "    auto t = tensor<device " << in_type << ", dextents<int32_t, 2>, tensor_inline>(\n"
      << "        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(" << (transB ? "K, N" : "N, K") << "));\n"
      << "    return " << (transB ? "t.slice(0, col0)" : "t.slice(col0, 0)") << ";\n"
      << "  };\n"
      << "  auto sA0 = mkA(0);\n"
      << "  auto sB0 = mkB(0);\n"
      << "  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n";
  for (int k = 0; k < d; ++k) {
    out << "  auto c" << k << " = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n";
  }
  std::vector<bool> initialized(d, false);
  for (int r = 0; r < rank; ++r) {
    out << "  {\n"
        << "    auto sA = mkA(" << r << "); auto sB = mkB(" << r << ");\n"
        << "    op.run(sA, sB, q);\n"
        << "    #pragma clang loop unroll(full)\n"
        << "    for (uint16_t i = 0; i < q.get_capacity(); ++i) {\n"
        << "      if (q.is_valid_element(i)) {\n"
        << "        const float qv = q[i];\n";
    for (int k = 0; k < d; ++k) {
      double w = W_eff(r, k);
      if (std::abs(w) < 1e-12) continue;
      std::string term;
      if (std::abs(w - 1.0) < 1e-12)       term = "qv";
      else if (std::abs(w + 1.0) < 1e-12)  term = "-qv";
      else                                 term = fmt_f(w) + " * qv";
      if (!initialized[k]) {
        out << "        c" << k << "[i] = " << term << ";\n";
        initialized[k] = true;
      } else if (std::abs(w + 1.0) < 1e-12) {
        out << "        c" << k << "[i] -= qv;\n";
      } else {
        out << "        c" << k << "[i] += " << term << ";\n";
      }
    }
    out << "      }\n"
        << "    }\n"
        << "  }\n";
  }
  if (rm_output) {
    out << "  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];\n"
        << "  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(\n"
        << "      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));\n"
        << "  const int tid = int(sg_id) * 32 + int(lane);\n";
    for (int k = 0; k < d; ++k) {
      out << "  c" << k << ".store(tTile);\n"
          << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
          << "  #pragma unroll\n"
          << "  for (int step = 0; step < 16; ++step) {\n"
          << "    const int idx = tid + step * 128;\n"
          << "    const int lr = idx >> 6, lc = idx & 63;\n"
          << "    const int gr = row0 + lr, gc = col0 + lc;\n"
          << "    if (gr < M && gc < N) {\n"
          << "      const ulong off = ulong(gr) * (ulong(N) * " << d << "UL) + " << k << "UL * ulong(N) + ulong(gc);\n"
          << "      const float v = sTile[idx];\n"
          << "      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);\n"
          << "    }\n"
          << "  }\n";
      if (k + 1 < d) out << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    }
  } else {
    for (int k = 0; k < d; ++k) {
      out << "  {\n"
          << "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(\n"
          << "        C + " << k << "UL * strideC, dextents<int32_t, 2>(N, M));\n"
          << "    auto sC = tC.slice(col0, row0);\n"
          << "    if (p.beta == 0.0f) {\n"
          << "      if (p.alpha != 1.0f) {\n"
          << "        #pragma clang loop unroll(full)\n"
          << "        for (uint16_t i = 0; i < c" << k << ".get_capacity(); ++i)\n"
          << "          if (c" << k << ".is_valid_element(i)) c" << k << "[i] *= p.alpha;\n"
          << "      }\n"
          << "    } else {\n"
          << "      q.load(sC);\n"
          << "      #pragma clang loop unroll(full)\n"
          << "      for (uint16_t i = 0; i < c" << k << ".get_capacity(); ++i)\n"
          << "        if (c" << k << ".is_valid_element(i)) c" << k << "[i] = p.alpha * c" << k << "[i] + p.beta * q[i];\n"
          << "    }\n"
          << "    c" << k << ".store(sC);\n"
          << "  }\n";
    }
  }
  out << "}\n\n";
}

// Emit general Metal 4 batched 64x64 real GEMM kernels (grid.z = batch_count)
inline void emit_m4_batch_gemm_kernels(std::ostringstream& out) {
  struct Variant { const char* name; const char* ty; bool ta; bool tb; };
  const Variant vars[6] = {
      {"wb_batch_gemm_nn_f16", "half",  false, false},
      {"wb_batch_gemm_nt_f16", "half",  false, true},
      {"wb_batch_gemm_tn_f16", "half",  true,  false},
      {"wb_batch_gemm_nn_f32", "float", false, false},
      {"wb_batch_gemm_nt_f32", "float", false, true},
      {"wb_batch_gemm_tn_f32", "float", true,  false},
  };
  for (const auto& v : vars) {
    out << "kernel void " << v.name << "(\n"
        << "    device " << v.ty << "* A_hat [[buffer(0)]],\n"
        << "    device " << v.ty << "* B_hat [[buffer(1)]],\n"
        << "    device float* Q_hat [[buffer(2)]],\n"
        << "    constant WbGemmParams& p [[buffer(3)]],\n"
        << "    uint3 tgid [[threadgroup_position_in_grid]]) {\n"
        << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
        << "  const int row0 = int(tgid.y) * WB_M4_BM;\n"
        << "  const int col0 = int(tgid.x) * WB_M4_BN;\n"
        << "  if (row0 >= M || col0 >= N) return;\n"
        << "  const ulong r = ulong(tgid.z);\n"
        << "  constexpr auto desc = matmul2d_descriptor(\n"
        << "      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), "
        << (v.ta ? "true" : "false") << ", " << (v.tb ? "true" : "false")
        << ", false, matmul2d_descriptor::mode::multiply);\n"
        << "  matmul2d<desc, execution_simdgroups<4>> op;\n"
        << "  auto tA = tensor<device " << v.ty << ", dextents<int32_t, 2>, tensor_inline>(\n"
        << "      A_hat + r * ulong(M) * ulong(K), dextents<int32_t, 2>(" << (v.ta ? "M, K" : "K, M") << "));\n"
        << "  auto tB = tensor<device " << v.ty << ", dextents<int32_t, 2>, tensor_inline>(\n"
        << "      B_hat + r * ulong(K) * ulong(N), dextents<int32_t, 2>(" << (v.tb ? "K, N" : "N, K") << "));\n"
        << "  auto tQ = tensor<device float, dextents<int32_t, 2>, tensor_inline>(\n"
        << "      Q_hat + r * ulong(M) * ulong(N), dextents<int32_t, 2>(N, M));\n"
        << "  auto sA = " << (v.ta ? "tA.slice(row0, 0)" : "tA.slice(0, row0)") << ";\n"
        << "  auto sB = " << (v.tb ? "tB.slice(0, col0)" : "tB.slice(col0, 0)") << ";\n"
        << "  auto sQ = tQ.slice(col0, row0);\n"
        << "  if (p.beta == 0.0f && p.alpha == 1.0f) {\n"
        << "    op.run(sA, sB, sQ);\n"
        << "  } else {\n"
        << "    auto c_acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();\n"
        << "    op.run(sA, sB, c_acc);\n"
        << "    if (p.beta == 0.0f) {\n"
        << "      #pragma clang loop unroll(full)\n"
        << "      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)\n"
        << "        if (c_acc.is_valid_element(i)) c_acc[i] *= p.alpha;\n"
        << "    } else {\n"
        << "      auto c_old = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();\n"
        << "      c_old.load(sQ);\n"
        << "      #pragma clang loop unroll(full)\n"
        << "      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)\n"
        << "        if (c_acc.is_valid_element(i)) c_acc[i] = p.alpha * c_acc[i] + p.beta * c_old[i];\n"
        << "    }\n"
        << "    c_acc.store(sQ);\n"
        << "  }\n"
        << "}\n\n";
  }
}

// Emit portable Metal 3 simdgroup_matrix batched real GEMM kernels (grid.z = batch_count)
inline void emit_sg_batch_gemm_kernels(std::ostringstream& out) {
  struct Variant { const char* name; bool ta; bool tb; };
  const Variant vars[3] = {
      {"wb_sg_batch_gemm_nn_f16", false, false},
      {"wb_sg_batch_gemm_nt_f16", false, true},
      {"wb_sg_batch_gemm_tn_f16", true,  false},
  };
  for (const auto& v : vars) {
    out << "kernel void " << v.name << "(\n"
        << "    device const half* A [[buffer(0)]],\n"
        << "    device const half* B [[buffer(1)]],\n"
        << "    device float* C [[buffer(2)]],\n"
        << "    constant WbGemmParams& p [[buffer(3)]],\n"
        << "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        << "    uint lane [[thread_index_in_simdgroup]]) {\n"
        << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
        << "  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;\n"
        << "  const int row0 = int(tgid.y) * BM;\n"
        << "  const int col0 = int(tgid.x) * BN;\n"
        << "  if (row0 >= M || col0 >= N) return;\n"
        << "  const ulong r_idx = ulong(tgid.z);\n"
        << "  device const half* Ap = A + r_idx * ulong(M) * ulong(K);\n"
        << "  device const half* Bp = B + r_idx * ulong(K) * ulong(N);\n"
        << "  device float* Cp = C + r_idx * ulong(M) * ulong(N);\n"
        << "  const int sg_r = int(sg_id >> 1) * 16;\n"
        << "  const int sg_c = int(sg_id & 1) * 16;\n"
        << "  const int tid = int(sg_id) * 32 + int(lane);\n"
        << "  threadgroup half sA[BM][BK + 8];\n"
        << "  threadgroup half sB[BK][BN + 8];\n"
        << "  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);\n"
        << "  for (int k0 = 0; k0 < K; k0 += BK) {\n"
        << "    #pragma unroll\n"
        << "    for (int step = 0; step < 8; ++step) {\n"
        << "      int idx = tid + step * 128;\n"
        << "      int r = idx >> 5, c = idx & 31;\n"
        << "      int gr = row0 + r, gk = k0 + c;\n"
        << "      sA[r][c] = (gr < M && gk < K) ? Ap[" << (v.ta ? "ulong(gk) * ulong(M) + ulong(gr)" : "ulong(gr) * ulong(K) + ulong(gk)") << "] : half(0.0h);\n"
        << "      int br = k0 + r, bc = col0 + c;\n"
        << "      sB[r][c] = (br < K && bc < N) ? Bp[" << (v.tb ? "ulong(bc) * ulong(K) + ulong(br)" : "ulong(br) * ulong(N) + ulong(bc)") << "] : half(0.0h);\n"
        << "    }\n"
        << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "    #pragma unroll\n"
        << "    for (int kk = 0; kk < BK; kk += 8) {\n"
        << "      simdgroup_half8x8 a0, a1, b0, b1;\n"
        << "      simdgroup_load(a0, &sA[sg_r + 0][kk], BK + 8);\n"
        << "      simdgroup_load(a1, &sA[sg_r + 8][kk], BK + 8);\n"
        << "      simdgroup_load(b0, &sB[kk][sg_c + 0], BN + 8);\n"
        << "      simdgroup_load(b1, &sB[kk][sg_c + 8], BN + 8);\n"
        << "      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
        << "      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
        << "      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
        << "      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
        << "    }\n"
        << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  }\n"
        << "  threadgroup float sC[BM][BN];\n"
        << "  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);\n"
        << "  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);\n"
        << "  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);\n"
        << "  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);\n"
        << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        << "  #pragma unroll\n"
        << "  for (int step = 0; step < 8; ++step) {\n"
        << "    int idx = tid + step * 128;\n"
        << "    int r = idx >> 5, c = idx & 31;\n"
        << "    int gr = row0 + r, gc = col0 + c;\n"
        << "    if (gr < M && gc < N) {\n"
        << "      ulong off = ulong(gr) * ulong(N) + ulong(gc);\n"
        << "      float v = sC[r][c];\n"
        << "      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);\n"
        << "    }\n"
        << "  }\n"
        << "}\n\n";
  }
}

enum class PackLayout { SoA, RM_Split, AoS_Interleaved };

// Emit generalized orthogonal Wedderburn PACK kernel (exact 1:1 size d*R*C!):
// Supports:
//   - SoA [d, R, C] -> Wedderburn-packed (half->half, float->float, OR single-pass float->half!)
//   - RM_Split [R, d*C] -> Wedderburn-packed (block-concatenated per row, exact Exp 020 layout)
//   - AoS_Interleaved [R, C, d] -> Wedderburn-packed (native interleaved spinor S^3/SU(2) [BT, H, 4] layout!)
//   - PolarNS5 Phi-scaled pack: SoA [d, R, C] -> (alpha_lambda / (sqrt(d * sum_sq) + eps)) * (F * X)
// Works uniformly for BOTH direct leaves (C, H where F=I, n=1) AND packed Wedderburn (Cl(3,0), R[D4], scrambled)!
inline void emit_wedderburn_pack_kernel_ex(std::ostringstream& out,
                                           const std::string& fn_name,
                                           const std::string& src_type,
                                           const std::string& dst_type,
                                           const WedderburnDecomposition& dec,
                                           PackLayout layout,
                                           bool phi_hom_scale,
                                           double polar_fnorm_sq_mul = 0.0) {
  const int d = dec.dim;
  const std::string vec2_type = dst_type + "2";
  const bool is_bridge = (layout != PackLayout::SoA);
  const bool polar_mode = (polar_fnorm_sq_mul > 0.0);
  Mat M_pack = dec.F;
  if (phi_hom_scale || polar_mode) {
    for (const auto& blk : dec.blocks)
      for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row)
        for (int i = 0; i < d; ++i) M_pack(row, i) *= blk.scale_alpha;
  }

  out << "kernel void " << fn_name << "(\n"
      << "    device const " << src_type << "* src [[buffer(0)]],\n"
      << "    device " << dst_type << "* dst [[buffer(1)]],\n";
  if (polar_mode) {
    out << "    device const float* sum_sq_buf [[buffer(2)]],\n"
        << "    constant WbPolarPackParams& p [[buffer(3)]],\n"
        << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint R = p.R, C = p.C;\n"
        << "  const uint r = gid.y, c = gid.x;\n"
        << "  if (r >= R || c >= C) return;\n"
        << "  const float fnorm = sqrt(" << fmt_f(polar_fnorm_sq_mul) << " * max(sum_sq_buf[0], 0.0f));\n"
        << "  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));\n";
  } else if (is_bridge) {
    out << "    constant WbBridgeParams& p [[buffer(2)]],\n"
        << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint R = p.M, C = p.K_a;\n"
        << "  const uint r = gid.y, c = gid.x;\n"
        << "  if (r >= R || c >= C) return;\n";
  } else {
    out << "    constant uint2& dims [[buffer(2)]],  // (rows, cols)\n"
        << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint R = dims.x, C = dims.y;\n"
        << "  const uint r = gid.y, c = gid.x;\n"
        << "  if (r >= R || c >= C) return;\n";
  }
  out << "  const ulong plane = ulong(R) * ulong(C);\n";
  bool has_n1 = false;
  for (const auto& blk : dec.blocks) if (blk.mat_n == 1) has_n1 = true;
  if (!is_bridge || has_n1 || layout == PackLayout::AoS_Interleaved) {
    out << "  const ulong pos = ulong(r) * ulong(C) + ulong(c);\n";
  }
  if (layout == PackLayout::RM_Split) {
    out << "  const ulong rm_base = ulong(r) * (ulong(C) * " << d << "UL) + ulong(c);\n";
    for (int i = 0; i < d; ++i) {
      out << "  const float x" << i << " = float(src[rm_base + " << i << "UL * ulong(C)]);\n";
    }
  } else if (layout == PackLayout::AoS_Interleaved) {
    out << "  const ulong aos_base = pos * " << d << "UL;\n";
    for (int i = 0; i < d; ++i) {
      out << "  const float x" << i << " = float(src[aos_base + " << i << "UL]);\n";
    }
  } else {
    for (int i = 0; i < d; ++i) {
      out << "  const float x" << i << " = " << (polar_mode ? "inv_f * " : "")
          << "float(src[" << i << "UL * plane + pos]);\n";
    }
  }
  for (const auto& blk : dec.blocks) {
    const int n = blk.mat_n;
    const int n2 = n * n;
    for (int comp = 0; comp < blk.delta; ++comp) {
      if (n == 1) {
        int row = blk.f_offset + comp;
        std::string expr = emit_lincomb_expr(M_pack, row, d, "x", "");
        out << "  dst[" << row << "UL * plane + pos] = " << dst_type << "(" << expr << ");\n";
      } else if (n == 2 && (blk.f_offset % 2 == 0)) {
        for (int p = 0; p < 2; ++p) {
          int r0 = blk.f_offset + comp * 4 + p * 2 + 0;
          int r1 = blk.f_offset + comp * 4 + p * 2 + 1;
          std::string e0 = emit_lincomb_expr(M_pack, r0, d, "x", "");
          std::string e1 = emit_lincomb_expr(M_pack, r1, d, "x", "");
          out << "  ((device " << vec2_type << "*)(dst + " << (blk.f_offset + comp * 4)
              << "UL * plane + (ulong(r) * 2UL + " << p << "UL) * (ulong(C) * 2UL)))[c] = "
              << vec2_type << "(" << dst_type << "(" << e0 << "), " << dst_type << "(" << e1 << "));\n";
        }
      } else {
        for (int p = 0; p < n; ++p) {
          for (int q = 0; q < n; ++q) {
            int row = blk.f_offset + comp * n2 + p * n + q;
            std::string expr = emit_lincomb_expr(M_pack, row, d, "x", "");
            out << "  dst[" << (blk.f_offset + comp * n2) << "UL * plane + "
                << "(ulong(r) * " << n << "UL + " << p << "UL) * (ulong(C) * " << n
                << "UL) + (ulong(c) * " << n << "UL + " << q << "UL)] = "
                << dst_type << "(" << expr << ");\n";
          }
        }
      }
    }
  }
  out << "}\n\n";
}

// Emit generalized orthogonal Wedderburn UNPACK kernel:
//   - SoA unpack (GEMM output: M_out = F^T * diag(alpha_lambda), alpha/beta)
//   - RM_Split unpack (single-pass fused bridge to [M, d*N_a], alpha/beta)
//   - AoS_Interleaved unpack (single-pass fused bridge to [M, N_a, d], alpha/beta)
//   - PolarNS5 Phi^-1 unpack (M_out = F^T * diag(1 / alpha_lambda), overwrite)
inline void emit_wedderburn_unpack_kernel_ex(std::ostringstream& out,
                                             const std::string& fn_name,
                                             const WedderburnDecomposition& dec,
                                             PackLayout layout,
                                             bool polar_phi_inv) {
  const int d = dec.dim;
  const bool is_bridge = (layout != PackLayout::SoA);
  Mat M_out(d, d, 0.0);
  for (const auto& blk : dec.blocks) {
    const double sc = polar_phi_inv ? (1.0 / blk.scale_alpha) : blk.scale_alpha;
    for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row)
      for (int i = 0; i < d; ++i) M_out(i, row) = dec.F(row, i) * sc;
  }

  out << "kernel void " << fn_name << "(\n"
      << "    device const float* src [[buffer(0)]],\n"
      << "    device float* dst [[buffer(1)]],\n";
  if (is_bridge) {
    out << "    constant WbBridgeParams& p [[buffer(2)]],\n"
        << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint R = p.M, C = p.K_a;\n";
  } else {
    out << "    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta\n"
        << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint R = p.M, C = p.N;\n";
  }
  out << "  const uint r = gid.y, c = gid.x;\n"
      << "  if (r >= R || c >= C) return;\n"
      << "  const ulong plane = ulong(R) * ulong(C);\n";
  bool has_n1_u = false;
  for (const auto& blk : dec.blocks) if (blk.mat_n == 1) has_n1_u = true;
  if (!is_bridge || has_n1_u || layout == PackLayout::AoS_Interleaved) {
    out << "  const ulong pos = ulong(r) * ulong(C) + ulong(c);\n";
  }
  for (const auto& blk : dec.blocks) {
    const int n = blk.mat_n;
    const int n2 = n * n;
    for (int comp = 0; comp < blk.delta; ++comp) {
      if (n == 1) {
        int row = blk.f_offset + comp;
        out << "  const float y" << row << " = src[" << row << "UL * plane + pos];\n";
      } else if (n == 2 && (blk.f_offset % 2 == 0)) {
        for (int a = 0; a < 2; ++a) {
          int r0 = blk.f_offset + comp * 4 + a * 2 + 0;
          int r1 = blk.f_offset + comp * 4 + a * 2 + 1;
          out << "  const float2 v_" << r0 << " = ((device const float2*)(src + " << (blk.f_offset + comp * 4)
              << "UL * plane + (ulong(r) * 2UL + " << a << "UL) * (ulong(C) * 2UL)))[c];\n"
              << "  const float y" << r0 << " = v_" << r0 << ".x, y" << r1 << " = v_" << r0 << ".y;\n";
        }
      } else {
        for (int a = 0; a < n; ++a) {
          for (int b = 0; b < n; ++b) {
            int row = blk.f_offset + comp * n2 + a * n + b;
            out << "  const float y" << row << " = src[" << (blk.f_offset + comp * n2)
                << "UL * plane + (ulong(r) * " << n << "UL + " << a
                << "UL) * (ulong(C) * " << n << "UL) + (ulong(c) * " << n << "UL + " << b << "UL)];\n";
          }
        }
      }
    }
  }
  if (layout == PackLayout::RM_Split) {
    out << "  const ulong rm_base = ulong(r) * (ulong(C) * " << d << "UL) + ulong(c);\n";
  } else if (layout == PackLayout::AoS_Interleaved) {
    out << "  const ulong aos_base = pos * " << d << "UL;\n";
  }
  for (int i = 0; i < d; ++i) {
    std::string expr = emit_lincomb_expr(M_out, i, d, "y", "");
    out << "  {\n";
    if (layout == PackLayout::RM_Split) {
      out << "    const ulong off = rm_base + " << i << "UL * ulong(C);\n";
    } else if (layout == PackLayout::AoS_Interleaved) {
      out << "    const ulong off = aos_base + " << i << "UL;\n";
    } else {
      out << "    const ulong off = " << i << "UL * plane + pos;\n";
    }
    out << "    const float v = " << expr << ";\n";
    if (polar_phi_inv) {
      out << "    dst[off] = v;\n";
    } else {
      out << "    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);\n";
    }
    out << "  }\n";
  }
  out << "}\n\n";
}

// Portable Metal 3 simdgroup_matrix FP16->FP32 STABLE leaf kernel (grid.z = d, 32x32 tile)
inline void emit_sg_fp16_stable_kernel(std::ostringstream& out,
                                       const std::string& fn_name,
                                       int d,
                                       bool transA, bool transB,
                                       const Mat& U_eff, const Mat& V_eff, const Mat& W_eff) {
  auto terms = extract_stable_terms(U_eff, V_eff, W_eff, d);

  out << "kernel void " << fn_name << "(\n"
      << "    device const half* A [[buffer(0)]],\n"
      << "    device const half* B [[buffer(1)]],\n"
      << "    device float* C [[buffer(2)]],\n"
      << "    constant WbGemmParams& p [[buffer(3)]],\n"
      << "    uint3 tgid [[threadgroup_position_in_grid]],\n"
      << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
      << "    uint lane [[thread_index_in_simdgroup]]) {\n"
      << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
      << "  const int plane_out = int(tgid.z);\n"
      << "  if (plane_out >= " << d << ") return;\n"
      << "  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;\n"
      << "  const int row0 = int(tgid.y) * BM;\n"
      << "  const int col0 = int(tgid.x) * BN;\n"
      << "  if (row0 >= M || col0 >= N) return;\n"
      << "  const ulong strideA = ulong(M) * ulong(K);\n"
      << "  const ulong strideB = ulong(K) * ulong(N);\n"
      << "  const ulong strideC = ulong(M) * ulong(N);\n"
      << "  const int sg_r = int(sg_id >> 1) * 16;\n"
      << "  const int sg_c = int(sg_id & 1) * 16;\n"
      << "  const int tid = int(sg_id) * 32 + int(lane);\n\n"
      << "  threadgroup half sA[BM][BK + 8];\n"
      << "  threadgroup half sB[BK][BN + 8];\n"
      << "  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);\n\n"
      << "  auto run_pair = [&](int compA, int compB, float sign_f) {\n"
      << "    device const half* Ap = A + ulong(compA) * strideA;\n"
      << "    device const half* Bp = B + ulong(compB) * strideB;\n"
      << "    const half h_sign = half(sign_f);\n"
      << "    for (int k0 = 0; k0 < K; k0 += BK) {\n"
      << "      #pragma unroll\n"
      << "      for (int step = 0; step < 8; ++step) {\n"
      << "        int idx = tid + step * 128;\n"
      << "        int r = idx >> 5, c = idx & 31;\n"
      << "        int gr = row0 + r, gk = k0 + c;\n"
      << "        half va = (gr < M && gk < K) ? Ap[" << (transA ? "ulong(gk) * ulong(M) + ulong(gr)" : "ulong(gr) * ulong(K) + ulong(gk)") << "] : half(0.0h);\n"
      << "        sA[r][c] = va * h_sign;\n"
      << "        int br = k0 + r, bc = col0 + c;\n"
      << "        sB[r][c] = (br < K && bc < N) ? Bp[" << (transB ? "ulong(bc) * ulong(K) + ulong(br)" : "ulong(br) * ulong(N) + ulong(bc)") << "] : half(0.0h);\n"
      << "      }\n"
      << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "      #pragma unroll\n"
      << "      for (int kk = 0; kk < BK; kk += 8) {\n"
      << "        simdgroup_half8x8 a0, a1, b0, b1;\n"
      << "        simdgroup_load(a0, &sA[sg_r + 0][kk], BK + 8);\n"
      << "        simdgroup_load(a1, &sA[sg_r + 8][kk], BK + 8);\n"
      << "        simdgroup_load(b0, &sB[kk][sg_c + 0], BN + 8);\n"
      << "        simdgroup_load(b1, &sB[kk][sg_c + 8], BN + 8);\n"
      << "        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
      << "        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
      << "        simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
      << "        simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
      << "      }\n"
      << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "    }\n"
      << "  };\n\n"
      << "  switch (plane_out) {\n";

  for (int k = 0; k < d; ++k) {
    out << "    case " << k << ":\n";
    for (const auto& t : terms[k]) {
      out << "      run_pair(" << t.a_plane << ", " << t.b_plane << ", "
          << (t.coeff > 0.0 ? "1.0f" : "-1.0f") << ");\n";
    }
    out << "      break;\n";
  }

  out << "  }\n\n"
      << "  threadgroup float sC[BM][BN];\n"
      << "  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);\n"
      << "  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);\n"
      << "  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);\n"
      << "  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n\n"
      << "  device float* Cp = C + ulong(plane_out) * strideC;\n"
      << "  #pragma unroll\n"
      << "  for (int step = 0; step < 8; ++step) {\n"
      << "    int idx = tid + step * 128;\n"
      << "    int r = idx >> 5, c = idx & 31;\n"
      << "    int gr = row0 + r, gc = col0 + c;\n"
      << "    if (gr < M && gc < N) {\n"
      << "      ulong off = ulong(gr) * ulong(N) + ulong(gc);\n"
      << "      float v = sC[r][c];\n"
      << "      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);\n"
      << "    }\n"
      << "  }\n"
      << "}\n\n";
}

}  // namespace codegen_detail

// ============================================================================
// 1. Emit wedderburn_abi.h (Shared C++20 / MSL Contract v0.3)
// ============================================================================
inline std::string emit_wedderburn_abi_h(const std::vector<CodegenTarget>& targets) {
  std::ostringstream out;
  out << "#pragma once\n"
      << "// ============================================================================\n"
      << "// wedderburn-gemm — Generated Shared C++20 / MSL ABI (AUTO-GENERATED)\n"
      << "// Contract Version: v0.5 (All 4 Algebras + Bridges + GPU C4-POLAR + Spinor Modules + Fused 8M/3M)\n"
      << "// Memory Layout (C3): Component-Major SoA Planes [n][R * C]\n"
      << "// ============================================================================\n\n"
      << "#define WB_CONTRACT_VERSION \"v0.5\"\n"
      << "#define WB_M4_BM 64\n"
      << "#define WB_M4_BN 64\n"
      << "#define WB_M4_FUSED_BM 32\n"
      << "#define WB_M4_FUSED_BN 64\n"
      << "#define WB_SG_BM 32\n"
      << "#define WB_SG_BN 32\n\n"
      << "#if defined(__METAL_VERSION__)\n"
      << "#include <metal_stdlib>\n"
      << "#else\n"
      << "#include <cstdint>\n"
      << "#endif\n\n"
      << "struct WbGemmParams {\n"
      << "  uint32_t M;\n"
      << "  uint32_t N;\n"
      << "  uint32_t K;\n"
      << "  float    alpha;\n"
      << "  float    beta;\n"
      << "};\n\n"
      << "struct WbBridgeParams {\n"
      << "  uint32_t M;      // rows (e.g. BT)\n"
      << "  uint32_t K_a;    // cols in algebra elements (D / d)\n"
      << "  uint32_t n;      // algebra dimension d (2, 4, 8, ...)\n"
      << "  float    alpha;\n"
      << "  float    beta;\n"
      << "};\n\n"
      << "struct WbAxpbyParams {\n"
      << "  uint32_t count;\n"
      << "  float    a;\n"
      << "  float    b;\n"
      << "};\n\n"
      << "struct WbPolarPackParams {\n"
      << "  uint32_t R;\n"
      << "  uint32_t C;\n"
      << "  float    eps_ns;\n"
      << "};\n\n"
      << "#if !defined(__METAL_VERSION__)\n"
      << "inline uint32_t wb_ceil_div(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }\n\n"
      << "// Compiler-generated Wedderburn block-schedule descriptors for generic host dispatch\n"
      << "enum class WbDivType : uint8_t { R = 1, C = 2, H = 4 };\n"
      << "struct WbBlockGroupDesc {\n"
      << "  WbDivType div_type;\n"
      << "  uint32_t  mat_n;\n"
      << "  uint32_t  f_offset;\n"
      << "  uint32_t  batch_count;\n"
      << "};\n"
      << "struct WbSpinorDesc {\n"
      << "  bool      supported;       // true for simple M_n(D) algebras (e.g. Cl(3,0) ~= M_2(C) on C^2!)\n"
      << "  WbDivType div_type;        // division algebra D in {R, C, H}\n"
      << "  uint32_t  mat_n;           // n (e.g. 2 for M_2(C))\n"
      << "  uint32_t  spinor_real_dim; // n * delta (e.g. 4 for C^2 Pauli / S^3 spinor!)\n"
      << "  float     phi_scale;       // alpha_lambda (e.g. sqrt(2) for Cl(3,0))\n"
      << "  float     polar_fnorm_mul; // sqrt(delta) * alpha_lambda (e.g. 2.0f for Cl(3,0) on C^2!)\n"
      << "};\n"
      << "struct WbAlgDesc {\n"
      << "  const char* slug;\n"
      << "  const char* name;\n"
      << "  const char* signature;\n"
      << "  uint32_t    dim;\n"
      << "  uint32_t    stable_rank;\n"
      << "  uint32_t    minmul_rank;\n"
      << "  bool        direct_leaf;\n"
      << "  uint32_t    num_groups;\n"
      << "  WbBlockGroupDesc groups[8];\n"
      << "  WbSpinorDesc spinor;\n"
      << "};\n\n"
      << "static constexpr uint32_t WB_NUM_ALGEBRAS = " << targets.size() << "U;\n"
      << "static constexpr WbAlgDesc WB_ALGEBRAS[" << targets.size() << "] = {\n";
  for (const auto& t : targets) {
    auto groups = group_wedderburn_blocks(t.dec);
    out << "  {\"" << t.slug << "\", \"" << t.spec.name << "\", \"" << t.dec.signature() << "\", "
        << t.spec.dim << "U, " << t.dec.stable_real_gemms() << "U, " << t.dec.min_mul_real_gemms()
        << "U, " << (is_direct_division_leaf(t.dec) ? "true" : "false") << ", "
        << groups.size() << "U, {";
    for (size_t g = 0; g < groups.size(); ++g) {
      const char* dstr = (groups[g].div_alg == DivAlg::R) ? "WbDivType::R"
                       : (groups[g].div_alg == DivAlg::C) ? "WbDivType::C" : "WbDivType::H";
      out << (g ? ", " : "") << "{" << dstr << ", " << groups[g].mat_n << "U, "
          << groups[g].f_offset << "U, " << groups[g].batch_count << "U}";
    }
    if (has_minimal_spinor_module(t.dec)) {
      const auto& blk = t.dec.blocks[0];
      const char* dstr = (blk.div_alg == DivAlg::R) ? "WbDivType::R"
                       : (blk.div_alg == DivAlg::C) ? "WbDivType::C" : "WbDivType::H";
      const double fmul = std::sqrt(double(blk.delta)) * blk.scale_alpha;
      out << "}, {true, " << dstr << ", " << blk.mat_n << "U, " << (blk.mat_n * blk.delta) << "U, "
          << codegen_detail::fmt_f(blk.scale_alpha) << ", " << codegen_detail::fmt_f(fmul) << "}},\n";
    } else {
      out << "}, {false, WbDivType::R, 1U, 0U, 1.0f, 1.0f}},\n";
    }
  }
  out << "};\n\n"
      << "// ============================================================================\n"
      << "// Inline Dispatch-Grid & Threadgroup Helpers (Prevents tile/simdgroup bugs!)\n"
      << "// Contract v0.3 Wishlist #2: ALL wb_gemm_*_fp32, wb_gemm_*_m4_fp16, and\n"
      << "// wb_batch_gemm_* kernels use Metal 4 matmul2d<execution_simdgroups<4>>\n"
      << "// (64x64 tile, STRICTLY 128x1x1 threads = 4 simdgroups)!\n"
      << "// ============================================================================\n"
      << "struct WbDim3 { uint32_t x, y, z; };\n"
      << "struct WbDispatchSpec {\n"
      << "  WbDim3 grid;           // threadgroupsPerGrid (false) OR threadsPerGrid (true)\n"
      << "  WbDim3 tg;             // threadsPerThreadgroup\n"
      << "  bool   is_thread_grid; // false => dispatchThreadgroups, true => dispatchThreads\n"
      << "};\n\n"
      << "inline WbDispatchSpec wb_dispatch_m4(uint32_t M, uint32_t N, uint32_t z_slices) {\n"
      << "  return {{wb_ceil_div(N, WB_M4_BN), wb_ceil_div(M, WB_M4_BM), z_slices}, {128U, 1U, 1U}, false};\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_sg(uint32_t M, uint32_t N, uint32_t z_slices) {\n"
      << "  return {{wb_ceil_div(N, WB_SG_BN), wb_ceil_div(M, WB_SG_BM), z_slices}, {128U, 1U, 1U}, false};\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_group_m4(const WbAlgDesc& alg, uint32_t g, uint32_t M_a, uint32_t N_a) {\n"
      << "  const auto& grp = alg.groups[g];\n"
      << "  const uint32_t z = (grp.div_type == WbDivType::R) ? grp.batch_count : uint32_t(grp.div_type);\n"
      << "  return wb_dispatch_m4(M_a * grp.mat_n, N_a * grp.mat_n, z);\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_group_sg(const WbAlgDesc& alg, uint32_t g, uint32_t M_a, uint32_t N_a) {\n"
      << "  const auto& grp = alg.groups[g];\n"
      << "  const uint32_t z = (grp.div_type == WbDivType::R) ? grp.batch_count : uint32_t(grp.div_type);\n"
      << "  return wb_dispatch_sg(M_a * grp.mat_n, N_a * grp.mat_n, z);\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_2d(uint32_t cols, uint32_t rows) {\n"
      << "  return {{cols, rows, 1U}, {32U, 8U, 1U}, true};\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_1d(uint32_t count) {\n"
      << "  return {{count, 1U, 1U}, {256U, 1U, 1U}, true};\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_sum_sq_part(uint32_t count) {\n"
      << "  uint32_t n_part = wb_ceil_div(count, 256U);\n"
      << "  if (n_part > 256U) n_part = 256U;\n"
      << "  if (n_part == 0U) n_part = 1U;\n"
      << "  return {{n_part, 1U, 1U}, {256U, 1U, 1U}, false};\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_sum_sq_final() {\n"
      << "  return {{1U, 1U, 1U}, {256U, 1U, 1U}, false};\n"
      << "}\n"
      << "// Minimal left spinor-module dispatch (e.g. Cl(3,0) ~= M_2(C) acting on C^2 spinors!)\n"
      << "inline WbDispatchSpec wb_dispatch_spinor_m4(const WbAlgDesc& alg, uint32_t M, uint32_t N_s) {\n"
      << "  return wb_dispatch_m4(M, N_s * alg.spinor.mat_n, uint32_t(alg.spinor.div_type));\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_spinor_dW_m4(const WbAlgDesc& alg, uint32_t K_s, uint32_t N_s) {\n"
      << "  return wb_dispatch_m4(K_s * alg.spinor.mat_n, N_s * alg.spinor.mat_n, uint32_t(alg.spinor.div_type));\n"
      << "}\n"
      << "// v0.5 Fused MIN_MUL (Howell-Lafon 8M / Gauss 3M) dispatch helpers\n"
      << "inline WbDispatchSpec wb_dispatch_minmul_fused_m4(uint32_t M, uint32_t N) {\n"
      << "  return {{wb_ceil_div(N, WB_M4_FUSED_BN), wb_ceil_div(M, WB_M4_FUSED_BM), 1U}, {128U, 1U, 1U}, false};\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_minmul_batch_m4(const WbAlgDesc& alg, uint32_t M, uint32_t N) {\n"
      << "  return wb_dispatch_m4(M, N, alg.minmul_rank);\n"
      << "}\n"
      << "inline WbDispatchSpec wb_dispatch_rm_minmul(uint32_t cols_a, uint32_t rows) {\n"
      << "  return wb_dispatch_2d(wb_ceil_div(cols_a, 4U), rows);\n"
      << "}\n"
      << "#endif\n";
  return out.str();
}

// ============================================================================
// 2. Emit wedderburn_cpu.h (FP64 Oracle + Multi-Core ARM64 NEON for ALL Algebras!)
// ============================================================================
inline std::string emit_wedderburn_cpu_h(const std::vector<CodegenTarget>& targets) {
  std::ostringstream out;
  out << "#pragma once\n"
      << "// ============================================================================\n"
      << "// wedderburn-gemm — Generated Zero-Dependency CPU Reference & Multi-Core NEON\n"
      << "// Contract Version: v0.2 — AUTO-GENERATED for C, H, Cl(3,0), R[D4]\n"
      << "// ============================================================================\n\n"
      << "#include \"wedderburn_abi.h\"\n"
      << "#include <algorithm>\n"
      << "#include <cmath>\n"
      << "#include <cstddef>\n"
      << "#include <cstdint>\n"
      << "#include <cstring>\n"
      << "#include <vector>\n"
      << "#if defined(__ARM_NEON) || defined(__aarch64__)\n"
      << "#include <arm_neon.h>\n"
      << "#define WB_HAS_NEON 1\n"
      << "#else\n"
      << "#define WB_HAS_NEON 0\n"
      << "#endif\n"
      << "#if defined(__APPLE__)\n"
      << "#include <dispatch/dispatch.h>\n"
      << "#define WB_HAS_GCD 1\n"
      << "#else\n"
      << "#define WB_HAS_GCD 0\n"
      << "#endif\n\n"
      << "namespace wb_cpu {\n\n";

  // High-throughput multi-core tiled ARM64 NEON real GEMM kernel: C = alpha * op(A) * op(B) + beta * C
  // Used by BOTH direct 3M/8M leaves AND packed Block-Wedderburn Cl(3,0) / R[D4]!
  out << "namespace detail {\n\n"
      << "inline void real_gemm_neon_tile(const float* A, const float* B, float* C,\n"
      << "                                size_t M, size_t N, size_t K,\n"
      << "                                bool transA, bool transB,\n"
      << "                                float alpha, float beta,\n"
      << "                                size_t m0, size_t m1) {\n"
      << "  // Block K and N for L1 cache residency; 4x16 NEON FMA micro-kernel for NN fast path\n"
      << "  for (size_t m = m0; m < m1; ++m) {\n"
      << "    float* cr = C + m * N;\n"
      << "    if (beta == 0.0f) std::memset(cr, 0, N * sizeof(float));\n"
      << "    else if (beta != 1.0f) for (size_t n = 0; n < N; ++n) cr[n] *= beta;\n"
      << "  }\n"
      << "  if (!transB) {\n"
      << "    constexpr size_t BK = 64;\n"
      << "    for (size_t k0 = 0; k0 < K; k0 += BK) {\n"
      << "      const size_t k1 = std::min(K, k0 + BK);\n"
      << "      for (size_t m = m0; m < m1; ++m) {\n"
      << "        float* cr = C + m * N;\n"
      << "        for (size_t k = k0; k < k1; ++k) {\n"
      << "          const float av = alpha * (transA ? A[k * M + m] : A[m * K + k]);\n"
      << "          const float* br = B + k * N;\n"
      << "#if WB_HAS_NEON\n"
      << "          const float32x4_t va = vdupq_n_f32(av);\n"
      << "          size_t n = 0;\n"
      << "          for (; n + 16 <= N; n += 16) {\n"
      << "            vst1q_f32(cr + n + 0,  vfmaq_f32(vld1q_f32(cr + n + 0),  vld1q_f32(br + n + 0),  va));\n"
      << "            vst1q_f32(cr + n + 4,  vfmaq_f32(vld1q_f32(cr + n + 4),  vld1q_f32(br + n + 4),  va));\n"
      << "            vst1q_f32(cr + n + 8,  vfmaq_f32(vld1q_f32(cr + n + 8),  vld1q_f32(br + n + 8),  va));\n"
      << "            vst1q_f32(cr + n + 12, vfmaq_f32(vld1q_f32(cr + n + 12), vld1q_f32(br + n + 12), va));\n"
      << "          }\n"
      << "          for (; n + 4 <= N; n += 4) {\n"
      << "            vst1q_f32(cr + n, vfmaq_f32(vld1q_f32(cr + n), vld1q_f32(br + n), va));\n"
      << "          }\n"
      << "          for (; n < N; ++n) cr[n] += av * br[n];\n"
      << "#else\n"
      << "          for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];\n"
      << "#endif\n"
      << "        }\n"
      << "      }\n"
      << "    }\n"
      << "  } else {\n"
      << "    // NT path (B is N x K row-major): dot products over K with NEON\n"
      << "    for (size_t m = m0; m < m1; ++m) {\n"
      << "      const float* ar = A + m * K;\n"
      << "      float* cr = C + m * N;\n"
      << "      for (size_t n = 0; n < N; ++n) {\n"
      << "        const float* br = B + n * K;\n"
      << "#if WB_HAS_NEON\n"
      << "        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);\n"
      << "        size_t k = 0;\n"
      << "        for (; k + 8 <= K; k += 8) {\n"
      << "          acc0 = vfmaq_f32(acc0, vld1q_f32(ar + k),     vld1q_f32(br + k));\n"
      << "          acc1 = vfmaq_f32(acc1, vld1q_f32(ar + k + 4), vld1q_f32(br + k + 4));\n"
      << "        }\n"
      << "        float s = vaddvq_f32(vaddq_f32(acc0, acc1));\n"
      << "        for (; k < K; ++k) s += ar[k] * br[k];\n"
      << "#else\n"
      << "        float s = 0.0f;\n"
      << "        for (size_t k = 0; k < K; ++k) s += ar[k] * br[k];\n"
      << "#endif\n"
      << "        cr[n] += alpha * s;\n"
      << "      }\n"
      << "    }\n"
      << "  }\n"
      << "}\n\n"
      << "inline void real_gemm_neon(const float* A, const float* B, float* C,\n"
      << "                           size_t M, size_t N, size_t K,\n"
      << "                           bool transA, bool transB, float alpha, float beta) {\n"
      << "#if WB_HAS_GCD\n"
      << "  if (M >= 32 && M * N * K >= 131072) {\n"
      << "    const size_t chunk = std::max<size_t>(16, (M + 11) / 12);\n"
      << "    const size_t n_tasks = (M + chunk - 1) / chunk;\n"
      << "    struct Ctx { const float* A; const float* B; float* C; size_t M, N, K, chunk; bool tA, tB; float a, b; };\n"
      << "    Ctx ctx{A, B, C, M, N, K, chunk, transA, transB, alpha, beta};\n"
      << "    dispatch_apply_f(n_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx,\n"
      << "                     [](void* raw, size_t tid) {\n"
      << "                       const Ctx* c = static_cast<const Ctx*>(raw);\n"
      << "                       size_t m0 = tid * c->chunk;\n"
      << "                       size_t m1 = std::min(c->M, m0 + c->chunk);\n"
      << "                       real_gemm_neon_tile(c->A, c->B, c->C, c->M, c->N, c->K, c->tA, c->tB, c->a, c->b, m0, m1);\n"
      << "                     });\n"
      << "    return;\n"
      << "  }\n"
      << "#endif\n"
      << "  real_gemm_neon_tile(A, B, C, M, N, K, transA, transB, alpha, beta, 0, M);\n"
      << "}\n\n"
      << "}  // namespace detail\n\n";

  // Emit FP64 golden oracle + multi-core NEON (fwd, bwd_dA, bwd_dB) for EVERY target algebra
  for (const auto& t : targets) {
    const int d = t.spec.dim;
    const std::string& s = t.slug;
    const bool direct_leaf = is_direct_division_leaf(t.dec);

    struct Nz { int i, j, k; double val; };
    std::vector<Nz> nz;
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k)
          if (std::abs(t.spec.at(i, j, k)) > 1e-15) nz.push_back({i, j, k, t.spec.at(i, j, k)});

    out << "// ----------------------------------------------------------------------------\n"
        << "// Algebra: " << t.spec.name << " (dim=" << d << ", sig=" << t.dec.signature() << ")\n"
        << "// ----------------------------------------------------------------------------\n\n";

    // FP64 FWD / BWD_dA / BWD_dB
    auto emit_fp64_table = [&]() {
      out << "  static constexpr int nz_i[" << nz.size() << "] = {";
      for (size_t q = 0; q < nz.size(); ++q) out << (q ? "," : "") << nz[q].i;
      out << "};\n  static constexpr int nz_j[" << nz.size() << "] = {";
      for (size_t q = 0; q < nz.size(); ++q) out << (q ? "," : "") << nz[q].j;
      out << "};\n  static constexpr int nz_k[" << nz.size() << "] = {";
      for (size_t q = 0; q < nz.size(); ++q) out << (q ? "," : "") << nz[q].k;
      out << "};\n  static constexpr double nz_v[" << nz.size() << "] = {";
      for (size_t q = 0; q < nz.size(); ++q) out << (q ? "," : "") << codegen_detail::fmt_d(nz[q].val);
      out << "};\n";
    };

    out << "inline void wb_gemm_fwd_" << s << "_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {\n"
        << "  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;\n"
        << "  const double alpha = double(p.alpha), beta = double(p.beta);\n"
        << "  for (size_t idx = 0; idx < " << d << " * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);\n";
    emit_fp64_table();
    out << "  for (size_t e = 0; e < " << nz.size() << "; ++e) {\n"
        << "    const double sc = alpha * nz_v[e];\n"
        << "    const double* Ap = A + size_t(nz_i[e]) * sA;\n"
        << "    const double* Bp = B + size_t(nz_j[e]) * sB;\n"
        << "    double* Cp = C + size_t(nz_k[e]) * sC;\n"
        << "    for (size_t m = 0; m < M; ++m)\n"
        << "      for (size_t k = 0; k < K; ++k) {\n"
        << "        const double av = sc * Ap[m * K + k];\n"
        << "        const double* br = Bp + k * N;\n"
        << "        double* cr = Cp + m * N;\n"
        << "        for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];\n"
        << "      }\n"
        << "  }\n}\n\n";

    out << "inline void wb_gemm_bwd_dA_" << s << "_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {\n"
        << "  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;\n"
        << "  const double alpha = double(p.alpha), beta = double(p.beta);\n"
        << "  for (size_t idx = 0; idx < " << d << " * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);\n";
    emit_fp64_table();
    out << "  for (size_t e = 0; e < " << nz.size() << "; ++e) {\n"
        << "    const double sc = alpha * nz_v[e];\n"
        << "    const double* dCp = dC + size_t(nz_k[e]) * sDC;\n"
        << "    const double* Bp  = B  + size_t(nz_j[e]) * sB;\n"
        << "    double* dAp       = dA + size_t(nz_i[e]) * sDA;\n"
        << "    for (size_t m = 0; m < M; ++m) {\n"
        << "      const double* dcr = dCp + m * N; double* dar = dAp + m * K;\n"
        << "      for (size_t k = 0; k < K; ++k) {\n"
        << "        const double* br = Bp + k * N; double acc = 0.0;\n"
        << "        for (size_t n = 0; n < N; ++n) acc += dcr[n] * br[n];\n"
        << "        dar[k] += sc * acc;\n"
        << "      }\n"
        << "    }\n"
        << "  }\n}\n\n";

    out << "inline void wb_gemm_bwd_dB_" << s << "_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {\n"
        << "  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;\n"
        << "  const double alpha = double(p.alpha), beta = double(p.beta);\n"
        << "  for (size_t idx = 0; idx < " << d << " * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);\n";
    emit_fp64_table();
    out << "  for (size_t e = 0; e < " << nz.size() << "; ++e) {\n"
        << "    const double sc = alpha * nz_v[e];\n"
        << "    const double* Ap  = A  + size_t(nz_i[e]) * sA;\n"
        << "    const double* dCp = dC + size_t(nz_k[e]) * sDC;\n"
        << "    double* dBp       = dB + size_t(nz_j[e]) * sDB;\n"
        << "    for (size_t m = 0; m < M; ++m) {\n"
        << "      const double* ar = Ap + m * K; const double* dcr = dCp + m * N;\n"
        << "      for (size_t k = 0; k < K; ++k) {\n"
        << "        const double av = sc * ar[k]; double* dbr = dBp + k * N;\n"
        << "        for (size_t n = 0; n < N; ++n) dbr[n] += av * dcr[n];\n"
        << "      }\n"
        << "    }\n"
        << "  }\n}\n\n";

    if (direct_leaf) {
      // Emit M=1 streaming NEON (FP32 & INT8) + multi-core MIN_MUL NEON GEMM (fwd, bwd_dA, bwd_dB)
      const auto& sp = t.stable_plan;
      const auto& mp = t.minmul_plan;
      auto terms_by_b = std::vector<std::vector<std::pair<int, std::pair<int, double>>>>(d);
      auto st = codegen_detail::extract_stable_terms(sp.U, sp.V, sp.W, d);
      for (int k_out = 0; k_out < d; ++k_out)
        for (const auto& tm : st[k_out])
          terms_by_b[tm.b_plane].push_back({tm.a_plane, {k_out, tm.coeff}});

      // M=1 FP32 streaming NEON
      out << "inline void wb_gemv_fwd_" << s << "_neon_range(const float* x, const float* B, float* y, const WbGemmParams& p, size_t n_begin, size_t n_end) {\n"
          << "  const size_t N = p.N, K = p.K, sB = K * N;\n"
          << "  const float alpha = p.alpha, beta = p.beta;\n"
          << "  size_t n0 = n_begin;\n#if WB_HAS_NEON\n  for (; n0 + 16 <= n_end; n0 += 16) {\n";
      for (int ko = 0; ko < d; ++ko)
        out << "    float32x4_t acc_" << ko << "_0 = vdupq_n_f32(0.0f), acc_" << ko << "_1 = vdupq_n_f32(0.0f), acc_" << ko << "_2 = vdupq_n_f32(0.0f), acc_" << ko << "_3 = vdupq_n_f32(0.0f);\n";
      for (int bj = 0; bj < d; ++bj) {
        out << "    {\n";
        for (int ko = 0; ko < d; ++ko)
          out << "      float32x4_t p_" << ko << "_0 = vdupq_n_f32(0.0f), p_" << ko << "_1 = vdupq_n_f32(0.0f), p_" << ko << "_2 = vdupq_n_f32(0.0f), p_" << ko << "_3 = vdupq_n_f32(0.0f);\n";
        out << "      const float* Bp = B + " << bj << " * sB + n0;\n"
            << "      for (size_t k = 0; k < K; ++k) {\n"
            << "        const float* br = Bp + k * N;\n"
            << "        const float32x4_t b0 = vld1q_f32(br + 0), b1 = vld1q_f32(br + 4), b2 = vld1q_f32(br + 8), b3 = vld1q_f32(br + 12);\n";
        for (const auto& entry : terms_by_b[bj]) {
          out << "        { const float32x4_t vc = vdupq_n_f32(" << (entry.second.second > 0.0 ? "" : "-") << "x[" << entry.first << " * K + k]);\n"
              << "          p_" << entry.second.first << "_0 = vfmaq_f32(p_" << entry.second.first << "_0, b0, vc); p_" << entry.second.first << "_1 = vfmaq_f32(p_" << entry.second.first << "_1, b1, vc);\n"
              << "          p_" << entry.second.first << "_2 = vfmaq_f32(p_" << entry.second.first << "_2, b2, vc); p_" << entry.second.first << "_3 = vfmaq_f32(p_" << entry.second.first << "_3, b3, vc); }\n";
        }
        out << "      }\n";
        for (int ko = 0; ko < d; ++ko)
          out << "      acc_" << ko << "_0 = vaddq_f32(acc_" << ko << "_0, p_" << ko << "_0); acc_" << ko << "_1 = vaddq_f32(acc_" << ko << "_1, p_" << ko << "_1);\n"
              << "      acc_" << ko << "_2 = vaddq_f32(acc_" << ko << "_2, p_" << ko << "_2); acc_" << ko << "_3 = vaddq_f32(acc_" << ko << "_3, p_" << ko << "_3);\n";
        out << "    }\n";
      }
      out << "    const float32x4_t va = vdupq_n_f32(alpha), vb = vdupq_n_f32(beta);\n    if (beta == 0.0f) {\n";
      for (int ko = 0; ko < d; ++ko)
        out << "      { float* yp = y + " << ko << " * N + n0; vst1q_f32(yp+0, vmulq_f32(acc_" << ko << "_0, va)); vst1q_f32(yp+4, vmulq_f32(acc_" << ko << "_1, va)); vst1q_f32(yp+8, vmulq_f32(acc_" << ko << "_2, va)); vst1q_f32(yp+12, vmulq_f32(acc_" << ko << "_3, va)); }\n";
      out << "    } else {\n";
      for (int ko = 0; ko < d; ++ko)
        out << "      { float* yp = y + " << ko << " * N + n0; vst1q_f32(yp+0, vfmaq_f32(vmulq_f32(vld1q_f32(yp+0), vb), acc_" << ko << "_0, va)); vst1q_f32(yp+4, vfmaq_f32(vmulq_f32(vld1q_f32(yp+4), vb), acc_" << ko << "_1, va)); vst1q_f32(yp+8, vfmaq_f32(vmulq_f32(vld1q_f32(yp+8), vb), acc_" << ko << "_2, va)); vst1q_f32(yp+12, vfmaq_f32(vmulq_f32(vld1q_f32(yp+12), vb), acc_" << ko << "_3, va)); }\n";
      out << "    }\n  }\n#endif\n  for (size_t n = n0; n < n_end; ++n) {\n    float acc[" << d << "] = {0.0f};\n";
      for (int bj = 0; bj < d; ++bj) {
        out << "    { float p_acc[" << d << "] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = B[" << bj << " * sB + k * N + n];\n";
        for (const auto& entry : terms_by_b[bj])
          out << "      p_acc[" << entry.second.first << "] " << (entry.second.second > 0.0 ? "+=" : "-=") << " bv * x[" << entry.first << " * K + k];\n";
        out << "    } for (int ko = 0; ko < " << d << "; ++ko) acc[ko] += p_acc[ko]; }\n";
      }
      out << "    for (int ko = 0; ko < " << d << "; ++ko) { float& dst = y[size_t(ko) * N + n]; dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst); }\n  }\n}\n\n"
          << "inline void wb_gemv_fwd_" << s << "_neon(const float* x, const float* B, float* y, const WbGemmParams& p) {\n"
          << "#if WB_HAS_GCD\n  if (size_t(p.K) * size_t(p.N) >= 160000) {\n    constexpr size_t kChunk = 80; const size_t nt = (p.N + kChunk - 1) / kChunk;\n"
          << "    struct Ctx { const float* x; const float* B; float* y; WbGemmParams p; size_t c; }; Ctx ctx{x, B, y, p, kChunk};\n"
          << "    dispatch_apply_f(nt, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, [](void* raw, size_t tid) { const Ctx* c = static_cast<const Ctx*>(raw); size_t b = tid * c->c; wb_gemv_fwd_" << s << "_neon_range(c->x, c->B, c->y, c->p, b, std::min(size_t(c->p.N), b + c->c)); }); return;\n  }\n#endif\n"
          << "  wb_gemv_fwd_" << s << "_neon_range(x, B, y, p, 0, p.N);\n}\n\n";

      // M=1 INT8 streaming NEON
      out << "inline void wb_gemv_fwd_" << s << "_neon_i8(const float* x, const int8_t* B_q8, const float* B_scale, float* y, const WbGemmParams& p) {\n"
          << "  const size_t N = p.N, K = p.K, sB = K * N; const float alpha = p.alpha, beta = p.beta;\n"
          << "  for (size_t n = 0; n < N; ++n) {\n    float acc[" << d << "] = {0.0f};\n";
      for (int bj = 0; bj < d; ++bj) {
        out << "    { const float sc = B_scale[" << bj << "]; float p_acc[" << d << "] = {0.0f}; for (size_t k = 0; k < K; ++k) { const float bv = float(B_q8[" << bj << " * sB + k * N + n]) * sc;\n";
        for (const auto& entry : terms_by_b[bj])
          out << "      p_acc[" << entry.second.first << "] " << (entry.second.second > 0.0 ? "+=" : "-=") << " bv * x[" << entry.first << " * K + k];\n";
        out << "    } for (int ko = 0; ko < " << d << "; ++ko) acc[ko] += p_acc[ko]; }\n";
      }
      out << "    for (int ko = 0; ko < " << d << "; ++ko) { float& dst = y[size_t(ko) * N + n]; dst = (beta == 0.0f) ? (alpha * acc[ko]) : (alpha * acc[ko] + beta * dst); }\n  }\n}\n\n";

      // Multi-core MIN_MUL NEON GEMM (fwd, bwd_dA, bwd_dB) for direct division leaves (C 3M, H 8M)
      auto emit_leaf_neon_op = [&](const std::string& op_name, bool transA, bool transB,
                                   const Mat& U_e, const Mat& V_e, const Mat& W_e) {
        out << "inline void wb_gemm_" << op_name << "_" << s << "_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {\n";
        if (op_name == "fwd") out << "  if (p.M == 1) { wb_gemv_fwd_" << s << "_neon(A, B, C, p); return; }\n";
        out << "  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;\n"
            << "  const float alpha = p.alpha, beta = p.beta;\n"
            << "  for (size_t idx = 0; idx < " << d << " * sC; ++idx) C[idx] = (beta == 0.0f) ? 0.0f : (beta * C[idx]);\n"
            << "  std::vector<float> Ah(sA), Bh(sB), Ph(sC);\n"
            << "  static constexpr float U[" << mp.rank << "][" << d << "] = {\n";
        for (int r = 0; r < mp.rank; ++r) {
          out << "    {";
          for (int i = 0; i < d; ++i) out << (i ? ", " : "") << codegen_detail::fmt_f(U_e(r, i));
          out << "}" << (r + 1 < mp.rank ? "," : "") << "\n";
        }
        out << "  };\n  static constexpr float V[" << mp.rank << "][" << d << "] = {\n";
        for (int r = 0; r < mp.rank; ++r) {
          out << "    {";
          for (int j = 0; j < d; ++j) out << (j ? ", " : "") << codegen_detail::fmt_f(V_e(r, j));
          out << "}" << (r + 1 < mp.rank ? "," : "") << "\n";
        }
        out << "  };\n  static constexpr float W[" << mp.rank << "][" << d << "] = {\n";
        for (int r = 0; r < mp.rank; ++r) {
          out << "    {";
          for (int k = 0; k < d; ++k) out << (k ? ", " : "") << codegen_detail::fmt_f(W_e(r, k));
          out << "}" << (r + 1 < mp.rank ? "," : "") << "\n";
        }
        out << "  };\n"
            << "  for (int r = 0; r < " << mp.rank << "; ++r) {\n"
            << "    std::fill(Ah.begin(), Ah.end(), 0.0f);\n"
            << "    for (int i = 0; i < " << d << "; ++i) { const float u = U[r][i]; if (u == 0.0f) continue; const float* Ap = A + size_t(i) * sA; for (size_t idx = 0; idx < sA; ++idx) Ah[idx] += u * Ap[idx]; }\n"
            << "    std::fill(Bh.begin(), Bh.end(), 0.0f);\n"
            << "    for (int j = 0; j < " << d << "; ++j) { const float v = V[r][j]; if (v == 0.0f) continue; const float* Bp = B + size_t(j) * sB; for (size_t idx = 0; idx < sB; ++idx) Bh[idx] += v * Bp[idx]; }\n"
            << "    detail::real_gemm_neon(Ah.data(), Bh.data(), Ph.data(), M, N, K, "
            << (transA ? "true" : "false") << ", " << (transB ? "true" : "false") << ", 1.0f, 0.0f);\n"
            << "    for (int k = 0; k < " << d << "; ++k) { const float w = alpha * W[r][k]; if (w == 0.0f) continue; float* Cp = C + size_t(k) * sC; for (size_t idx = 0; idx < sC; ++idx) Cp[idx] += w * Ph[idx]; }\n"
            << "  }\n}\n\n";
      };

      emit_leaf_neon_op("fwd", false, false, mp.U, mp.V, mp.W);
      emit_leaf_neon_op("bwd_dA", false, true, mp.W, mp.V, mp.U);
      emit_leaf_neon_op("bwd_dB", true, false, mp.U, mp.W, mp.V);

      // Exact C4-POLAR Multi-Core NEON PolarNS5 for direct division leaf (zero transpose!)
      out << "inline void wb_polar_ns5_" << s << "_f32(const float* B_in, float* U_out, size_t Ka, size_t Na, float eps_ns = 1e-7f) {\n"
          << "  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;\n"
          << "  const size_t total = size_t(" << d << ") * Ka * Na;\n"
          << "  double sum_sq = 0.0;\n"
          << "  for (size_t i = 0; i < total; ++i) sum_sq += double(B_in[i]) * double(B_in[i]);\n"
          << "  const double fnorm = std::sqrt(double(" << d << ") * sum_sq);\n"
          << "  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }\n"
          << "  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));\n"
          << "  std::vector<float> X(total), X_next(total);\n"
          << "  for (size_t i = 0; i < total; ++i) X[i] = B_in[i] * inv_f;\n"
          << "  const size_t r = std::min(Ka, Na);\n"
          << "  const size_t rr = size_t(" << d << ") * r * r;\n"
          << "  std::vector<float> A(rr), A2(rr), M(rr);\n"
          << "  for (int it = 0; it < 5; ++it) {\n"
          << "    if (Ka <= Na) {\n"
          << "      wb_gemm_bwd_dA_" << s << "_neon(X.data(), X.data(), A.data(), {uint32_t(Ka), uint32_t(Ka), uint32_t(Na), 1.0f, 0.0f});\n"
          << "      wb_gemm_fwd_" << s << "_neon(A.data(), A.data(), A2.data(), {uint32_t(Ka), uint32_t(Ka), uint32_t(Ka), 1.0f, 0.0f});\n"
          << "      for (size_t i = 0; i < rr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
          << "      X_next = X;\n"
          << "      wb_gemm_fwd_" << s << "_neon(M.data(), X.data(), X_next.data(), {uint32_t(Ka), uint32_t(Na), uint32_t(Ka), 1.0f, kA});\n"
          << "    } else {\n"
          << "      wb_gemm_bwd_dB_" << s << "_neon(X.data(), X.data(), A.data(), {uint32_t(Na), uint32_t(Na), uint32_t(Ka), 1.0f, 0.0f});\n"
          << "      wb_gemm_fwd_" << s << "_neon(A.data(), A.data(), A2.data(), {uint32_t(Na), uint32_t(Na), uint32_t(Na), 1.0f, 0.0f});\n"
          << "      for (size_t i = 0; i < rr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
          << "      X_next = X;\n"
          << "      wb_gemm_fwd_" << s << "_neon(X.data(), M.data(), X_next.data(), {uint32_t(Ka), uint32_t(Na), uint32_t(Na), 1.0f, kA});\n"
          << "    }\n"
          << "    X.swap(X_next);\n"
          << "  }\n"
          << "  std::memcpy(U_out, X.data(), total * sizeof(float));\n"
          << "}\n\n";
    } else {
      // General Packed Block-Wedderburn Multi-Core NEON GEMM (fwd, bwd_dA, bwd_dB)
      // Works for Cl(3,0) ~= M_2(C), R[D4] ~= R^4 + M_2(R), or ANY Maehara-Murota algebra!
      Mat M_out(d, d, 0.0);
      for (const auto& blk : t.dec.blocks)
        for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row)
          for (int i = 0; i < d; ++i) M_out(i, row) = t.dec.F(row, i) * blk.scale_alpha;

      out << "inline void wb_pack_" << s << "_f32(const float* src, float* dst, size_t R, size_t C) {\n"
          << "  const size_t plane = R * C;\n"
          << "  for (size_t r = 0; r < R; ++r) {\n"
          << "    for (size_t c = 0; c < C; ++c) {\n"
          << "      const size_t pos = r * C + c;\n";
      for (int i = 0; i < d; ++i)
        out << "      const float x" << i << " = src[" << i << " * plane + pos];\n";
      for (const auto& blk : t.dec.blocks) {
        const int n = blk.mat_n, n2 = n * n;
        for (int comp = 0; comp < blk.delta; ++comp)
          for (int p = 0; p < n; ++p)
            for (int q = 0; q < n; ++q) {
              int row = blk.f_offset + comp * n2 + p * n + q;
              std::string expr = codegen_detail::emit_lincomb_expr(t.dec.F, row, d, "x", "");
              if (n == 1)
                out << "      dst[" << (blk.f_offset + comp) << " * plane + pos] = " << expr << ";\n";
              else
                out << "      dst[" << (blk.f_offset + comp * n2) << " * plane + (r * " << n << " + " << p << ") * (C * " << n << ") + (c * " << n << " + " << q << ")] = " << expr << ";\n";
            }
      }
      out << "    }\n  }\n}\n\n";

      out << "inline void wb_unpack_" << s << "_f32(const float* src, float* dst, size_t R, size_t C, float alpha, float beta) {\n"
          << "  const size_t plane = R * C;\n"
          << "  for (size_t r = 0; r < R; ++r) {\n"
          << "    for (size_t c = 0; c < C; ++c) {\n"
          << "      const size_t pos = r * C + c;\n";
      for (const auto& blk : t.dec.blocks) {
        const int n = blk.mat_n, n2 = n * n;
        for (int comp = 0; comp < blk.delta; ++comp)
          for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
              int row = blk.f_offset + comp * n2 + a * n + b;
              if (n == 1)
                out << "      const float y" << row << " = src[" << (blk.f_offset + comp) << " * plane + pos];\n";
              else
                out << "      const float y" << row << " = src[" << (blk.f_offset + comp * n2) << " * plane + (r * " << n << " + " << a << ") * (C * " << n << ") + (c * " << n << " + " << b << ")];\n";
            }
      }
      for (int i = 0; i < d; ++i) {
        std::string expr = codegen_detail::emit_lincomb_expr(M_out, i, d, "y", "");
        out << "      { float& out_v = dst[" << i << " * plane + pos]; const float v = " << expr << "; out_v = (beta == 0.0f) ? (alpha * v) : (alpha * v + beta * out_v); }\n";
      }
      out << "    }\n  }\n}\n\n";

      auto emit_packed_neon_op = [&](const std::string& op_name, bool transA, bool transB) {
        out << "inline void wb_gemm_" << op_name << "_" << s << "_neon(const float* A, const float* B, float* C, const WbGemmParams& p) {\n"
            << "  const size_t M = p.M, N = p.N, K = p.K;\n"
            << "  const size_t rowsA = " << (transA ? "K" : "M") << ", colsA = " << (transA ? "M" : "K") << ";\n"
            << "  const size_t rowsB = " << (transB ? "N" : "K") << ", colsB = " << (transB ? "K" : "N") << ";\n"
            << "  std::vector<float> Ap(" << d << " * M * K), Bp(" << d << " * K * N), Cp(" << d << " * M * N, 0.0f);\n"
            << "  wb_pack_" << s << "_f32(A, Ap.data(), rowsA, colsA);\n"
            << "  wb_pack_" << s << "_f32(B, Bp.data(), rowsB, colsB);\n"
            << "  const size_t pA = M * K, pB = K * N, pC = M * N;\n";
        for (const auto& blk : t.dec.blocks) {
          const int n = blk.mat_n;
          out << "  {\n"
              << "    const float* blkA = Ap.data() + " << blk.f_offset << " * pA;\n"
              << "    const float* blkB = Bp.data() + " << blk.f_offset << " * pB;\n"
              << "    float* blkC = Cp.data() + " << blk.f_offset << " * pC;\n";
          if (blk.div_alg == DivAlg::R) {
            out << "    detail::real_gemm_neon(blkA, blkB, blkC, M * " << n << ", N * " << n << ", K * " << n
                << ", " << (transA ? "true" : "false") << ", " << (transB ? "true" : "false") << ", 1.0f, 0.0f);\n";
          } else if (blk.div_alg == DivAlg::C) {
            out << "    WbGemmParams bp{uint32_t(M * " << n << "), uint32_t(N * " << n << "), uint32_t(K * " << n << "), 1.0f, 0.0f};\n"
                << "    wb_gemm_" << op_name << "_c_neon(blkA, blkB, blkC, bp);\n";
          } else {
            out << "    WbGemmParams bp{uint32_t(M * " << n << "), uint32_t(N * " << n << "), uint32_t(K * " << n << "), 1.0f, 0.0f};\n"
                << "    wb_gemm_" << op_name << "_h_neon(blkA, blkB, blkC, bp);\n";
          }
          out << "  }\n";
        }
        out << "  wb_unpack_" << s << "_f32(Cp.data(), C, M, N, p.alpha, p.beta);\n"
            << "}\n\n";
      };

      emit_packed_neon_op("fwd", false, false);
      emit_packed_neon_op("bwd_dA", false, true);
      emit_packed_neon_op("bwd_dB", true, false);

      // Exact C4-POLAR Multi-Core NEON PolarNS5 in Wedderburn Phi-blocks (4x-42.7x fewer FLOPs!)
      Mat M_phi = t.dec.F;
      Mat M_phi_inv(d, d, 0.0);
      for (const auto& blk : t.dec.blocks) {
        for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row) {
          for (int i = 0; i < d; ++i) {
            M_phi(row, i) *= blk.scale_alpha;
            M_phi_inv(i, row) = t.dec.F(row, i) / blk.scale_alpha;
          }
        }
      }
      out << "inline void wb_polar_ns5_" << s << "_f32(const float* B_in, float* U_out, size_t Ka, size_t Na, float eps_ns = 1e-7f) {\n"
          << "  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;\n"
          << "  const size_t plane = Ka * Na, total = size_t(" << d << ") * plane;\n"
          << "  double sum_sq = 0.0;\n"
          << "  for (size_t i = 0; i < total; ++i) sum_sq += double(B_in[i]) * double(B_in[i]);\n"
          << "  const double fnorm = std::sqrt(double(" << d << ") * sum_sq);\n"
          << "  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }\n"
          << "  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));\n"
          << "  std::vector<float> Xp(total, 0.0f);\n"
          << "  for (size_t r = 0; r < Ka; ++r) {\n"
          << "    for (size_t c = 0; c < Na; ++c) {\n"
          << "      const size_t pos = r * Na + c;\n";
      for (int i = 0; i < d; ++i)
        out << "      const float x" << i << " = inv_f * B_in[" << i << " * plane + pos];\n";
      for (const auto& blk : t.dec.blocks) {
        const int n = blk.mat_n, n2 = n * n;
        for (int comp = 0; comp < blk.delta; ++comp)
          for (int p = 0; p < n; ++p)
            for (int q = 0; q < n; ++q) {
              int row = blk.f_offset + comp * n2 + p * n + q;
              std::string expr = codegen_detail::emit_lincomb_expr(M_phi, row, d, "x", "");
              if (n == 1)
                out << "      Xp[" << (blk.f_offset + comp) << " * plane + pos] = " << expr << ";\n";
              else
                out << "      Xp[" << (blk.f_offset + comp * n2) << " * plane + (r * " << n << " + " << p << ") * (Na * " << n << ") + (c * " << n << " + " << q << ")] = " << expr << ";\n";
            }
      }
      out << "    }\n  }\n";
      for (const auto& blk : t.dec.blocks) {
        const int n = blk.mat_n;
        const int delta = blk.delta;
        out << "  {\n"
            << "    const size_t bK = Ka * " << n << ", bN = Na * " << n << ", br = std::min(bK, bN);\n"
            << "    const size_t bsz = size_t(" << delta << ") * bK * bN, brr = size_t(" << delta << ") * br * br;\n"
            << "    float* blkX = Xp.data() + " << blk.f_offset << " * plane;\n"
            << "    std::vector<float> Xn(bsz), A(brr), A2(brr), M(brr);\n"
            << "    for (int it = 0; it < 5; ++it) {\n"
            << "      if (bK <= bN) {\n";
        if (blk.div_alg == DivAlg::R) {
          out << "        detail::real_gemm_neon(blkX, blkX, A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);\n"
              << "        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);\n"
              << "        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));\n"
              << "        detail::real_gemm_neon(M.data(), blkX, Xn.data(), bK, bN, bK, false, false, 1.0f, kA);\n";
        } else if (blk.div_alg == DivAlg::C) {
          out << "        wb_gemm_bwd_dA_c_neon(blkX, blkX, A.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bN), 1.0f, 0.0f});\n"
              << "        wb_gemm_fwd_c_neon(A.data(), A.data(), A2.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bK), 1.0f, 0.0f});\n"
              << "        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));\n"
              << "        wb_gemm_fwd_c_neon(M.data(), blkX, Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bK), 1.0f, kA});\n";
        } else {
          out << "        wb_gemm_bwd_dA_h_neon(blkX, blkX, A.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bN), 1.0f, 0.0f});\n"
              << "        wb_gemm_fwd_h_neon(A.data(), A.data(), A2.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bK), 1.0f, 0.0f});\n"
              << "        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));\n"
              << "        wb_gemm_fwd_h_neon(M.data(), blkX, Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bK), 1.0f, kA});\n";
        }
        out << "      } else {\n";
        if (blk.div_alg == DivAlg::R) {
          out << "        detail::real_gemm_neon(blkX, blkX, A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);\n"
              << "        detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);\n"
              << "        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));\n"
              << "        detail::real_gemm_neon(blkX, M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);\n";
        } else if (blk.div_alg == DivAlg::C) {
          out << "        wb_gemm_bwd_dB_c_neon(blkX, blkX, A.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bK), 1.0f, 0.0f});\n"
              << "        wb_gemm_fwd_c_neon(A.data(), A.data(), A2.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bN), 1.0f, 0.0f});\n"
              << "        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));\n"
              << "        wb_gemm_fwd_c_neon(blkX, M.data(), Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bN), 1.0f, kA});\n";
        } else {
          out << "        wb_gemm_bwd_dB_h_neon(blkX, blkX, A.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bK), 1.0f, 0.0f});\n"
              << "        wb_gemm_fwd_h_neon(A.data(), A.data(), A2.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bN), 1.0f, 0.0f});\n"
              << "        for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "        std::memcpy(Xn.data(), blkX, bsz * sizeof(float));\n"
              << "        wb_gemm_fwd_h_neon(blkX, M.data(), Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bN), 1.0f, kA});\n";
        }
        out << "      }\n"
            << "      std::memcpy(blkX, Xn.data(), bsz * sizeof(float));\n"
            << "    }\n"
            << "  }\n";
      }
      out << "  for (size_t r = 0; r < Ka; ++r) {\n"
          << "    for (size_t c = 0; c < Na; ++c) {\n"
          << "      const size_t pos = r * Na + c;\n";
      for (const auto& blk : t.dec.blocks) {
        const int n = blk.mat_n, n2 = n * n;
        for (int comp = 0; comp < blk.delta; ++comp)
          for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
              int row = blk.f_offset + comp * n2 + a * n + b;
              if (n == 1)
                out << "      const float y" << row << " = Xp[" << (blk.f_offset + comp) << " * plane + pos];\n";
              else
                out << "      const float y" << row << " = Xp[" << (blk.f_offset + comp * n2) << " * plane + (r * " << n << " + " << a << ") * (Na * " << n << ") + (c * " << n << " + " << b << ")];\n";
            }
      }
      for (int i = 0; i < d; ++i) {
        std::string expr = codegen_detail::emit_lincomb_expr(M_phi_inv, i, d, "y", "");
        out << "      U_out[" << i << " * plane + pos] = " << expr << ";\n";
      }
      out << "    }\n  }\n}\n\n";

      // Minimal Left Spinor-Module Action (e.g. Cl(3,0) ~= M_2(C) acting on C^2 ~= R^4 spinors!)
      if (has_minimal_spinor_module(t.dec)) {
        const auto& blk = t.dec.blocks[0];
        const int n = blk.mat_n, n2 = n * n, delta = blk.delta;
        const std::string lslug = (blk.div_alg == DivAlg::C) ? "c" : (blk.div_alg == DivAlg::H ? "h" : "r");
        const double fnorm_sq_mul = double(delta) * blk.scale_alpha * blk.scale_alpha;

        // FP64 Phi-pack helper: W_alg[d, Ks, Ns] -> W_phi[delta, n*Ks, n*Ns]
        out << "inline void wb_spinor_pack_phi_" << s << "_fp64(const double* W, double* Wp, size_t Ks, size_t Ns) {\n"
            << "  const size_t plane = Ks * Ns;\n"
            << "  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {\n"
            << "    const size_t pos = r * Ns + c;\n";
        for (int i = 0; i < d; ++i) out << "    const double x" << i << " = W[" << i << " * plane + pos];\n";
        for (int comp = 0; comp < delta; ++comp)
          for (int p = 0; p < n; ++p)
            for (int q = 0; q < n; ++q) {
              int row = comp * n2 + p * n + q;
              std::ostringstream ex; bool first = true;
              for (int i = 0; i < d; ++i) {
                double w = M_phi(row, i);
                if (std::abs(w) < 1e-13) continue;
                ex << (first ? "" : (w > 0 ? " + " : " - "))
                   << (first && w < 0 ? "-" : "") << codegen_detail::fmt_d(std::abs(w)) << " * x" << i;
                first = false;
              }
              out << "    Wp[" << (comp * n2) << " * plane + (r * " << n << " + " << p << ") * (Ns * " << n
                  << ") + (c * " << n << " + " << q << ")] = " << (first ? "0.0" : ex.str()) << ";\n";
            }
        out << "  }\n}\n\n";

        // FP64 Spinor Fwd: Y_spin[delta, M, n*Ns] = alpha * X_spin[delta, M, n*Ks] * Phi(W) + beta * Y_spin
        out << "inline void wb_spinor_fwd_" << s << "_fp64(const double* X, const double* W, double* Y, const WbGemmParams& p) {\n"
            << "  std::vector<double> Wp(" << d << " * size_t(p.K) * p.N);\n"
            << "  wb_spinor_pack_phi_" << s << "_fp64(W, Wp.data(), p.K, p.N);\n"
            << "  WbGemmParams gp{p.M, p.N * " << n << "U, p.K * " << n << "U, p.alpha, p.beta};\n";
        if (blk.div_alg == DivAlg::C || blk.div_alg == DivAlg::H) {
          out << "  wb_gemm_fwd_" << lslug << "_fp64(X, Wp.data(), Y, gp);\n";
        } else {
          out << "  for (size_t m = 0; m < gp.M; ++m) for (size_t c = 0; c < gp.N; ++c) {\n"
              << "    double acc = 0.0; for (size_t k = 0; k < gp.K; ++k) acc += X[m * gp.K + k] * Wp[k * gp.N + c];\n"
              << "    double& dst = Y[m * gp.N + c]; dst = (gp.beta == 0.0f) ? (double(gp.alpha) * acc) : (double(gp.alpha) * acc + double(gp.beta) * dst);\n"
              << "  }\n";
        }
        out << "}\n\n";

        // FP64 Spinor Bwd dX: dX[delta, M, n*Ks] = alpha * dY[delta, M, n*Ns] * Phi(W)^† + beta * dX
        // Note: p = {M, Ns, Ks, alpha, beta} (matches wb_gemm_bwd_dA_*_fp64 convention!)
        out << "inline void wb_spinor_bwd_dX_" << s << "_fp64(const double* dY, const double* W, double* dX, const WbGemmParams& p) {\n"
            << "  std::vector<double> Wp(" << d << " * size_t(p.K) * p.N);\n"
            << "  wb_spinor_pack_phi_" << s << "_fp64(W, Wp.data(), p.K, p.N);\n"
            << "  WbGemmParams gp{p.M, p.N * " << n << "U, p.K * " << n << "U, p.alpha, p.beta};\n";
        if (blk.div_alg == DivAlg::C || blk.div_alg == DivAlg::H) {
          out << "  wb_gemm_bwd_dA_" << lslug << "_fp64(dY, Wp.data(), dX, gp);\n";
        } else {
          out << "  for (size_t m = 0; m < gp.M; ++m) for (size_t k = 0; k < gp.K; ++k) {\n"
              << "    double acc = 0.0; for (size_t c = 0; c < gp.N; ++c) acc += dY[m * gp.N + c] * Wp[k * gp.N + c];\n"
              << "    double& dst = dX[m * gp.K + k]; dst = (gp.beta == 0.0f) ? (double(gp.alpha) * acc) : (double(gp.alpha) * acc + double(gp.beta) * dst);\n"
              << "  }\n";
        }
        out << "}\n\n";

        // FP64 Spinor Bwd dW: dW[d, Ks, Ns] = alpha * Phi^T(X^† * dY) + beta * dW
        // Note: p = {M, Ns, Ks, alpha, beta} (matches wb_gemm_bwd_dB_*_fp64 convention!)
        out << "inline void wb_spinor_bwd_dW_" << s << "_fp64(const double* X, const double* dY, double* dW, const WbGemmParams& p) {\n"
            << "  const size_t Ks = p.K, Ns = p.N, plane = Ks * Ns;\n"
            << "  std::vector<double> Gp(" << d << " * plane, 0.0);\n"
            << "  WbGemmParams gp{p.M, p.N * " << n << "U, p.K * " << n << "U, 1.0f, 0.0f};\n";
        if (blk.div_alg == DivAlg::C || blk.div_alg == DivAlg::H) {
          out << "  wb_gemm_bwd_dB_" << lslug << "_fp64(X, dY, Gp.data(), gp);\n";
        } else {
          out << "  for (size_t k = 0; k < gp.K; ++k) for (size_t c = 0; c < gp.N; ++c) {\n"
              << "    double acc = 0.0; for (size_t m = 0; m < gp.M; ++m) acc += X[m * gp.K + k] * dY[m * gp.N + c];\n"
              << "    Gp[k * gp.N + c] = acc;\n"
              << "  }\n";
        }
        out << "  const double alpha = double(p.alpha), beta = double(p.beta);\n"
            << "  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {\n"
            << "    const size_t pos = r * Ns + c;\n";
        for (int comp = 0; comp < delta; ++comp)
          for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
              int row = comp * n2 + a * n + b;
              out << "    const double y" << row << " = Gp[" << (comp * n2) << " * plane + (r * " << n
                  << " + " << a << ") * (Ns * " << n << ") + (c * " << n << " + " << b << ")];\n";
            }
        for (int i = 0; i < d; ++i) {
          std::ostringstream ex; bool first = true;
          for (int row = 0; row < d; ++row) {
            double w = M_out(i, row);  // alpha_lambda * F^T
            if (std::abs(w) < 1e-13) continue;
            ex << (first ? "" : (w > 0 ? " + " : " - "))
               << (first && w < 0 ? "-" : "") << codegen_detail::fmt_d(std::abs(w)) << " * y" << row;
            first = false;
          }
          out << "    { double& dst = dW[" << i << " * plane + pos]; const double v = "
              << (first ? "0.0" : ex.str()) << "; dst = (beta == 0.0) ? (alpha * v) : (alpha * v + beta * dst); }\n";
        }
        out << "  }\n}\n\n";

        // Multi-Core NEON Spinor Fwd / Bwd dX / Bwd dW / PolarNS5
        out << "inline void wb_spinor_fwd_" << s << "_neon(const float* X, const float* W, float* Y, const WbGemmParams& p) {\n"
            << "  std::vector<float> Wp(" << d << " * size_t(p.K) * p.N);\n"
            << "  wb_pack_" << s << "_f32(W, Wp.data(), p.K, p.N);\n"
            << "  WbGemmParams gp{p.M, p.N * " << n << "U, p.K * " << n << "U, p.alpha * "
            << codegen_detail::fmt_f(blk.scale_alpha) << ", p.beta};\n";
        if (blk.div_alg == DivAlg::C || blk.div_alg == DivAlg::H) {
          out << "  wb_gemm_fwd_" << lslug << "_neon(X, Wp.data(), Y, gp);\n";
        } else {
          out << "  detail::real_gemm_neon(X, Wp.data(), Y, gp.M, gp.N, gp.K, false, false, gp.alpha, gp.beta);\n";
        }
        out << "}\n\n";

        // NEON Bwd dX: p = {M, Ks, Ns, alpha, beta} (output rows=M, output cols=Ks, inner=Ns)
        out << "inline void wb_spinor_bwd_dX_" << s << "_neon(const float* dY, const float* W, float* dX, const WbGemmParams& p) {\n"
            << "  std::vector<float> Wp(" << d << " * size_t(p.N) * p.K);\n"
            << "  wb_pack_" << s << "_f32(W, Wp.data(), p.N, p.K);\n"
            << "  WbGemmParams gp{p.M, p.N * " << n << "U, p.K * " << n << "U, p.alpha * "
            << codegen_detail::fmt_f(blk.scale_alpha) << ", p.beta};\n";
        if (blk.div_alg == DivAlg::C || blk.div_alg == DivAlg::H) {
          out << "  wb_gemm_bwd_dA_" << lslug << "_neon(dY, Wp.data(), dX, gp);\n";
        } else {
          out << "  detail::real_gemm_neon(dY, Wp.data(), dX, gp.M, gp.N, gp.K, false, true, gp.alpha, gp.beta);\n";
        }
        out << "}\n\n";

        // NEON Bwd dW: p = {Ks, Ns, M, alpha, beta} (output rows=Ks, output cols=Ns, inner=M)
        out << "inline void wb_spinor_bwd_dW_" << s << "_neon(const float* X, const float* dY, float* dW, const WbGemmParams& p) {\n"
            << "  std::vector<float> Gp(" << d << " * size_t(p.M) * p.N, 0.0f);\n"
            << "  WbGemmParams gp{p.M * " << n << "U, p.N * " << n << "U, p.K, 1.0f, 0.0f};\n";
        if (blk.div_alg == DivAlg::C || blk.div_alg == DivAlg::H) {
          out << "  wb_gemm_bwd_dB_" << lslug << "_neon(X, dY, Gp.data(), gp);\n";
        } else {
          out << "  detail::real_gemm_neon(X, dY, Gp.data(), gp.M, gp.N, gp.K, true, false, 1.0f, 0.0f);\n";
        }
        out << "  wb_unpack_" << s << "_f32(Gp.data(), dW, p.M, p.N, p.alpha, p.beta);\n"
            << "}\n\n";

        // Multi-Core NEON C4-POLAR-SPINOR PolarNS5 (fnorm = sqrt(delta) * alpha_lambda * ||W||_F!)
        out << "inline void wb_spinor_polar_ns5_" << s << "_f32(const float* W_in, float* U_out, size_t Ks, size_t Ns, float eps_ns = 1e-7f) {\n"
            << "  constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;\n"
            << "  const size_t plane = Ks * Ns, total = size_t(" << d << ") * plane;\n"
            << "  double sum_sq = 0.0;\n"
            << "  for (size_t i = 0; i < total; ++i) sum_sq += double(W_in[i]) * double(W_in[i]);\n"
            << "  const double fnorm = std::sqrt(" << codegen_detail::fmt_d(fnorm_sq_mul) << " * sum_sq);\n"
            << "  if (fnorm < double(eps_ns)) { std::memset(U_out, 0, total * sizeof(float)); return; }\n"
            << "  const float inv_f = float(1.0 / (fnorm + double(eps_ns)));\n"
            << "  std::vector<float> Xp(total, 0.0f);\n"
            << "  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {\n"
            << "    const size_t pos = r * Ns + c;\n";
        for (int i = 0; i < d; ++i) out << "    const float x" << i << " = inv_f * W_in[" << i << " * plane + pos];\n";
        for (int comp = 0; comp < delta; ++comp)
          for (int p = 0; p < n; ++p)
            for (int q = 0; q < n; ++q) {
              int row = comp * n2 + p * n + q;
              out << "    Xp[" << (comp * n2) << " * plane + (r * " << n << " + " << p << ") * (Ns * " << n
                  << ") + (c * " << n << " + " << q << ")] = "
                  << codegen_detail::emit_lincomb_expr(M_phi, row, d, "x", "") << ";\n";
            }
        out << "  }\n"
            << "  const size_t bK = Ks * " << n << ", bN = Ns * " << n << ", br = std::min(bK, bN);\n"
            << "  const size_t brr = size_t(" << delta << ") * br * br;\n"
            << "  std::vector<float> Xn(total), A(brr), A2(brr), M(brr);\n"
            << "  for (int it = 0; it < 5; ++it) {\n"
            << "    if (bK <= bN) {\n";
        if (blk.div_alg == DivAlg::R) {
          out << "      detail::real_gemm_neon(Xp.data(), Xp.data(), A.data(), bK, bK, bN, false, true, 1.0f, 0.0f);\n"
              << "      detail::real_gemm_neon(A.data(), A.data(), A2.data(), bK, bK, bK, false, false, 1.0f, 0.0f);\n"
              << "      for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "      Xn = Xp;\n"
              << "      detail::real_gemm_neon(M.data(), Xp.data(), Xn.data(), bK, bN, bK, false, false, 1.0f, kA);\n";
        } else {
          out << "      wb_gemm_bwd_dA_" << lslug << "_neon(Xp.data(), Xp.data(), A.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bN), 1.0f, 0.0f});\n"
              << "      wb_gemm_fwd_" << lslug << "_neon(A.data(), A.data(), A2.data(), {uint32_t(bK), uint32_t(bK), uint32_t(bK), 1.0f, 0.0f});\n"
              << "      for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "      Xn = Xp;\n"
              << "      wb_gemm_fwd_" << lslug << "_neon(M.data(), Xp.data(), Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bK), 1.0f, kA});\n";
        }
        out << "    } else {\n";
        if (blk.div_alg == DivAlg::R) {
          out << "      detail::real_gemm_neon(Xp.data(), Xp.data(), A.data(), bN, bN, bK, true, false, 1.0f, 0.0f);\n"
              << "      detail::real_gemm_neon(A.data(), A.data(), A2.data(), bN, bN, bN, false, false, 1.0f, 0.0f);\n"
              << "      for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "      Xn = Xp;\n"
              << "      detail::real_gemm_neon(Xp.data(), M.data(), Xn.data(), bK, bN, bN, false, false, 1.0f, kA);\n";
        } else {
          out << "      wb_gemm_bwd_dB_" << lslug << "_neon(Xp.data(), Xp.data(), A.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bK), 1.0f, 0.0f});\n"
              << "      wb_gemm_fwd_" << lslug << "_neon(A.data(), A.data(), A2.data(), {uint32_t(bN), uint32_t(bN), uint32_t(bN), 1.0f, 0.0f});\n"
              << "      for (size_t i = 0; i < brr; ++i) M[i] = kB * A[i] + kC * A2[i];\n"
              << "      Xn = Xp;\n"
              << "      wb_gemm_fwd_" << lslug << "_neon(Xp.data(), M.data(), Xn.data(), {uint32_t(bK), uint32_t(bN), uint32_t(bN), 1.0f, kA});\n";
        }
        out << "    }\n"
            << "    Xp.swap(Xn);\n"
            << "  }\n"
            << "  for (size_t r = 0; r < Ks; ++r) for (size_t c = 0; c < Ns; ++c) {\n"
            << "    const size_t pos = r * Ns + c;\n";
        for (int comp = 0; comp < delta; ++comp)
          for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
              int row = comp * n2 + a * n + b;
              out << "    const float y" << row << " = Xp[" << (comp * n2) << " * plane + (r * " << n
                  << " + " << a << ") * (Ns * " << n << ") + (c * " << n << " + " << b << ")];\n";
            }
        for (int i = 0; i < d; ++i) {
          out << "    U_out[" << i << " * plane + pos] = "
              << codegen_detail::emit_lincomb_expr(M_phi_inv, i, d, "y", "") << ";\n";
        }
        out << "  }\n}\n\n";
      }
    }
  }

  out << "}  // namespace wb_cpu\n";
  return out.str();
}

// ============================================================================
// 3. Emit wedderburn_kernels.metal (Standalone MSL 3.1/4.0 for ALL 4 Algebras!)
// ============================================================================
inline std::string emit_wedderburn_kernels_metal(const std::vector<CodegenTarget>& targets) {
  std::ostringstream out;
  out << "// ============================================================================\n"
      << "// wedderburn-gemm — Generated Standalone Apple Metal Kernels (MSL 3.1 / 4.0)\n"
      << "// Contract Version: v0.3 — AUTO-GENERATED for C, H, Cl(3,0), R[D4]\n"
      << "// Zero external dependencies. Supports:\n"
      << "//   - Direct division leaves (C, H): fp32, fp32_minmul, sg_fp16, m4_fp16, m4_fp16_minmul\n"
      << "//   - Packed Block-Wedderburn (Cl(3,0), R[D4], or any *-alg): coalesced pack/unpack\n"
      << "//   - Auto-generated fused Row-Major <-> Wedderburn & f32->f16 single-pass bridges\n"
      << "//   - On-GPU C4-POLAR PolarNS5 Phi-pack/unpack, Frobenius norm reduction & axpby\n"
      << "// ============================================================================\n\n"
      << "#include <metal_stdlib>\n"
      << "#include <metal_simdgroup_matrix>\n"
      << "#if __METAL_VERSION__ >= 400\n"
      << "#include <metal_tensor>\n"
      << "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
      << "using namespace mpp::tensor_ops;\n"
      << "#endif\n"
      << "using namespace metal;\n\n"
      << "#define WB_M4_BM 64\n"
      << "#define WB_M4_BN 64\n"
      << "#define WB_M4_FUSED_BM 32\n"
      << "#define WB_M4_FUSED_BN 64\n"
      << "#define WB_SG_BM 32\n"
      << "#define WB_SG_BN 32\n\n"
      << "struct WbGemmParams {\n"
      << "  uint32_t M;\n"
      << "  uint32_t N;\n"
      << "  uint32_t K;\n"
      << "  float    alpha;\n"
      << "  float    beta;\n"
      << "};\n\n"
      << "struct WbBridgeParams {\n"
      << "  uint32_t M;\n"
      << "  uint32_t K_a;\n"
      << "  uint32_t n;\n"
      << "  float    alpha;\n"
      << "  float    beta;\n"
      << "};\n\n"
      << "struct WbAxpbyParams {\n"
      << "  uint32_t count;\n"
      << "  float    a;\n"
      << "  float    b;\n"
      << "};\n\n"
      << "struct WbPolarPackParams {\n"
      << "  uint32_t R;\n"
      << "  uint32_t C;\n"
      << "  float    eps_ns;\n"
      << "};\n\n"
      << "kernel void wb_cast_f32_to_f16(device const float* src [[buffer(0)]],\n"
      << "                               device half* dst [[buffer(1)]],\n"
      << "                               constant uint32_t& count [[buffer(2)]],\n"
      << "                               uint gid [[thread_position_in_grid]]) {\n"
      << "  if (gid < count) dst[gid] = half(src[gid]);\n"
      << "}\n\n"
      << "kernel void wb_axpby_f32(device const float* x [[buffer(0)]],\n"
      << "                         device const float* y [[buffer(1)]],\n"
      << "                         device float* dst [[buffer(2)]],\n"
      << "                         constant WbAxpbyParams& p [[buffer(3)]],\n"
      << "                         uint gid [[thread_position_in_grid]]) {\n"
      << "  if (gid < p.count) dst[gid] = p.a * x[gid] + p.b * y[gid];\n"
      << "}\n\n"
      << "kernel void wb_sum_sq_part_f32(device const float* src [[buffer(0)]],\n"
      << "                               device float* partials [[buffer(1)]],\n"
      << "                               constant uint32_t& count [[buffer(2)]],\n"
      << "                               uint tid [[thread_index_in_threadgroup]],\n"
      << "                               uint tgid [[threadgroup_position_in_grid]],\n"
      << "                               uint ntg [[threadgroups_per_grid]]) {\n"
      << "  threadgroup float smem[256];\n"
      << "  float acc = 0.0f;\n"
      << "  const uint stride = ntg * 256u;\n"
      << "  for (uint i = tgid * 256u + tid; i < count; i += stride) { float v = src[i]; acc += v * v; }\n"
      << "  smem[tid] = acc;\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  for (uint s = 128u; s > 0u; s >>= 1u) {\n"
      << "    if (tid < s) smem[tid] += smem[tid + s];\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  }\n"
      << "  if (tid == 0u) partials[tgid] = smem[0];\n"
      << "}\n\n"
      << "kernel void wb_sum_sq_final_f32(device const float* partials [[buffer(0)]],\n"
      << "                                device float* out_sum_sq [[buffer(1)]],\n"
      << "                                constant uint32_t& n_part [[buffer(2)]],\n"
      << "                                uint tid [[thread_index_in_threadgroup]]) {\n"
      << "  threadgroup float smem[256];\n"
      << "  float acc = 0.0f;\n"
      << "  for (uint i = tid; i < n_part; i += 256u) acc += partials[i];\n"
      << "  smem[tid] = acc;\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  for (uint s = 128u; s > 0u; s >>= 1u) {\n"
      << "    if (tid < s) smem[tid] += smem[tid + s];\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  }\n"
      << "  if (tid == 0u) out_sum_sq[0] = smem[0];\n"
      << "}\n\n"
      << "kernel void wb_rm_to_soa_f16(device const float* src [[buffer(0)]],\n"
      << "                             device half* dst [[buffer(1)]],\n"
      << "                             constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                             uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint col = gid.x, row = gid.y, D = p.n * p.K_a;\n"
      << "  if (row >= p.M || col >= D) return;\n"
      << "  const uint c = col / p.K_a, k = col - c * p.K_a;\n"
      << "  dst[ulong(c) * ulong(p.M) * ulong(p.K_a) + ulong(row) * ulong(p.K_a) + ulong(k)] =\n"
      << "      half(src[ulong(row) * ulong(D) + ulong(col)]);\n"
      << "}\n\n"
      << "kernel void wb_rm_to_soa_f32(device const float* src [[buffer(0)]],\n"
      << "                             device float* dst [[buffer(1)]],\n"
      << "                             constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                             uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint col = gid.x, row = gid.y, D = p.n * p.K_a;\n"
      << "  if (row >= p.M || col >= D) return;\n"
      << "  const uint c = col / p.K_a, k = col - c * p.K_a;\n"
      << "  dst[ulong(c) * ulong(p.M) * ulong(p.K_a) + ulong(row) * ulong(p.K_a) + ulong(k)] =\n"
      << "      src[ulong(row) * ulong(D) + ulong(col)];\n"
      << "}\n\n"
      << "kernel void wb_soa_to_rm_f32(device const float* src [[buffer(0)]],\n"
      << "                             device float* dst [[buffer(1)]],\n"
      << "                             constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                             uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint col = gid.x, row = gid.y, D = p.n * p.K_a;\n"
      << "  if (row >= p.M || col >= D) return;\n"
      << "  const uint c = col / p.K_a, k = col - c * p.K_a;\n"
      << "  const float v = src[ulong(c) * ulong(p.M) * ulong(p.K_a) + ulong(row) * ulong(p.K_a) + ulong(k)];\n"
      << "  const ulong out_idx = ulong(row) * ulong(D) + ulong(col);\n"
      << "  dst[out_idx] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[out_idx]);\n"
      << "}\n\n"
      << "// Coalesced float4/half2 S^3 ~= C^2 Minimal Spinor-Module Bridges (Zero F-multiply on activations!)\n"
      << "// Interleaved AoS [M, K_s, 4] (re0, im0, re1, im1) <-> Complex SoA [2, M, 2*K_s]\n"
      << "kernel void wb_spinor_aos_to_c2_f16(device const float4* src [[buffer(0)]],\n"
      << "                                    device half2* dst [[buffer(1)]],\n"
      << "                                    constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                                    uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint k = gid.x, r = gid.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const ulong plane2 = ulong(p.M) * ulong(p.K_a);\n"
      << "  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);\n"
      << "  const float4 v = src[idx];\n"
      << "  dst[idx]          = half2(half(v.x), half(v.z));\n"
      << "  dst[plane2 + idx] = half2(half(v.y), half(v.w));\n"
      << "}\n\n"
      << "kernel void wb_spinor_aos_to_c2_f32(device const float4* src [[buffer(0)]],\n"
      << "                                    device float2* dst [[buffer(1)]],\n"
      << "                                    constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                                    uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint k = gid.x, r = gid.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const ulong plane2 = ulong(p.M) * ulong(p.K_a);\n"
      << "  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);\n"
      << "  const float4 v = src[idx];\n"
      << "  dst[idx]          = float2(v.x, v.z);\n"
      << "  dst[plane2 + idx] = float2(v.y, v.w);\n"
      << "}\n\n"
      << "kernel void wb_c2_to_spinor_aos_f32(device const float2* src [[buffer(0)]],\n"
      << "                                    device float4* dst [[buffer(1)]],\n"
      << "                                    constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                                    uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint k = gid.x, r = gid.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const ulong plane2 = ulong(p.M) * ulong(p.K_a);\n"
      << "  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);\n"
      << "  const float2 re = src[idx];\n"
      << "  const float2 im = src[plane2 + idx];\n"
      << "  const float4 v = float4(re.x, im.x, re.y, im.y);\n"
      << "  dst[idx] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[idx]);\n"
      << "}\n\n"
      << "// Block-concatenated RM [M, 4*K_s] ([re0|im0|re1|im1]) <-> Complex SoA [2, M, 2*K_s]\n"
      << "kernel void wb_spinor_rm_to_c2_f16(device const float* src [[buffer(0)]],\n"
      << "                                   device half2* dst [[buffer(1)]],\n"
      << "                                   constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                                   uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint k = gid.x, r = gid.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const ulong plane2 = ulong(p.M) * ulong(p.K_a);\n"
      << "  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);\n"
      << "  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);\n"
      << "  dst[idx]          = half2(half(src[base + 0UL * p.K_a]), half(src[base + 2UL * p.K_a]));\n"
      << "  dst[plane2 + idx] = half2(half(src[base + 1UL * p.K_a]), half(src[base + 3UL * p.K_a]));\n"
      << "}\n\n"
      << "kernel void wb_spinor_rm_to_c2_f32(device const float* src [[buffer(0)]],\n"
      << "                                   device float2* dst [[buffer(1)]],\n"
      << "                                   constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                                   uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint k = gid.x, r = gid.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const ulong plane2 = ulong(p.M) * ulong(p.K_a);\n"
      << "  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);\n"
      << "  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);\n"
      << "  dst[idx]          = float2(src[base + 0UL * p.K_a], src[base + 2UL * p.K_a]);\n"
      << "  dst[plane2 + idx] = float2(src[base + 1UL * p.K_a], src[base + 3UL * p.K_a]);\n"
      << "}\n\n"
      << "kernel void wb_c2_to_spinor_rm_f32(device const float2* src [[buffer(0)]],\n"
      << "                                   device float* dst [[buffer(1)]],\n"
      << "                                   constant WbBridgeParams& p [[buffer(2)]],\n"
      << "                                   uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint k = gid.x, r = gid.y;\n"
      << "  if (r >= p.M || k >= p.K_a) return;\n"
      << "  const ulong plane2 = ulong(p.M) * ulong(p.K_a);\n"
      << "  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);\n"
      << "  const float2 re = src[idx], im = src[plane2 + idx];\n"
      << "  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);\n"
      << "  const float vals[4] = {re.x, im.x, re.y, im.y};\n"
      << "  for (uint c = 0; c < 4u; ++c) {\n"
      << "    const ulong off = base + ulong(c) * ulong(p.K_a);\n"
      << "    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);\n"
      << "  }\n"
      << "}\n\n"
      << "// Portable Metal 3 simdgroup_matrix batched real GEMMs (for R blocks & R[D4])\n";
  codegen_detail::emit_sg_batch_gemm_kernels(out);

  out << "#if __METAL_VERSION__ >= 400\n"
      << "// Native Metal 4 batched 64x64 real GEMMs (for MIN_MUL and R[D4] R^4 + M_2(R))\n";
  codegen_detail::emit_m4_batch_gemm_kernels(out);
  out << "#endif\n\n";

  for (const auto& t : targets) {
    const int d = t.spec.dim;
    const std::string& s = t.slug;
    out << "// ============================================================================\n"
        << "// Algebra: " << t.spec.name << " (dim=" << d << ", sig=" << t.dec.signature()
        << ", STABLE=" << t.dec.stable_real_gemms() << "M, MIN_MUL=" << t.dec.min_mul_real_gemms() << "M)\n"
        << "// ============================================================================\n\n";

    if (is_direct_division_leaf(t.dec)) {
      const auto& sp = t.stable_plan;
      const auto& mp = t.minmul_plan;

      // Portable Metal 3 simdgroup_matrix FP16->FP32 (STABLE)
      codegen_detail::emit_sg_fp16_stable_kernel(
          out, "wb_gemm_fwd_" + s + "_sg_fp16", d, false, false, sp.U, sp.V, sp.W);
      codegen_detail::emit_sg_fp16_stable_kernel(
          out, "wb_gemm_bwd_dA_" + s + "_sg_fp16", d, false, true, sp.W, sp.V, sp.U);
      codegen_detail::emit_sg_fp16_stable_kernel(
          out, "wb_gemm_bwd_dB_" + s + "_sg_fp16", d, true, false, sp.U, sp.W, sp.V);

      out << "#if __METAL_VERSION__ >= 400\n\n";
      // Metal 4 STABLE (64x64)
      codegen_detail::emit_m4_stable_kernel(
          out, "wb_gemm_fwd_" + s + "_m4_fp16", "half", d, false, false, sp.U, sp.V, sp.W);
      codegen_detail::emit_m4_stable_kernel(
          out, "wb_gemm_bwd_dA_" + s + "_m4_fp16", "half", d, false, true, sp.W, sp.V, sp.U);
      codegen_detail::emit_m4_stable_kernel(
          out, "wb_gemm_bwd_dB_" + s + "_m4_fp16", "half", d, true, false, sp.U, sp.W, sp.V);

      // Metal 4 FP32 STABLE (64x64)
      codegen_detail::emit_m4_stable_kernel(
          out, "wb_gemm_fwd_" + s + "_fp32", "float", d, false, false, sp.U, sp.V, sp.W);
      codegen_detail::emit_m4_stable_kernel(
          out, "wb_gemm_bwd_dA_" + s + "_fp32", "float", d, false, true, sp.W, sp.V, sp.U);
      codegen_detail::emit_m4_stable_kernel(
          out, "wb_gemm_bwd_dB_" + s + "_fp32", "float", d, true, false, sp.U, sp.W, sp.V);

      // 3-stage MIN_MUL prep & recombine kernels
      codegen_detail::emit_m4_prep_kernel(out, "wb_prep_U_" + s + "_f16", "half", d, mp.rank, mp.U);
      codegen_detail::emit_m4_prep_kernel(out, "wb_prep_V_" + s + "_f16", "half", d, mp.rank, mp.V);
      codegen_detail::emit_m4_prep_kernel(out, "wb_prep_W_" + s + "_f16", "half", d, mp.rank, mp.W);
      codegen_detail::emit_m4_prep_kernel(out, "wb_prep_U_" + s + "_f32", "float", d, mp.rank, mp.U);
      codegen_detail::emit_m4_prep_kernel(out, "wb_prep_V_" + s + "_f32", "float", d, mp.rank, mp.V);
      codegen_detail::emit_m4_prep_kernel(out, "wb_prep_W_" + s + "_f32", "float", d, mp.rank, mp.W);
      codegen_detail::emit_m4_recombine_kernel(out, "wb_recombine_W_" + s + "_f32", d, mp.rank, mp.W);
      codegen_detail::emit_m4_recombine_kernel(out, "wb_recombine_U_" + s + "_f32", d, mp.rank, mp.U);
      codegen_detail::emit_m4_recombine_kernel(out, "wb_recombine_V_" + s + "_f32", d, mp.rank, mp.V);

      // v0.5 Fused RM <-> MIN_MUL bridges + single-pass f32->f16 persistent V weight cache
      codegen_detail::emit_m4_rm_to_minmul_kernel(out, "wb_rm_to_minmul_U_" + s + "_f16", "half", d, mp.rank, mp.U);
      codegen_detail::emit_m4_rm_to_minmul_kernel(out, "wb_rm_to_minmul_W_" + s + "_f16", "half", d, mp.rank, mp.W);
      codegen_detail::emit_m4_rm_to_minmul_kernel(out, "wb_rm_to_minmul_U_" + s + "_f32", "float", d, mp.rank, mp.U);
      codegen_detail::emit_m4_rm_to_minmul_kernel(out, "wb_rm_to_minmul_W_" + s + "_f32", "float", d, mp.rank, mp.W);
      codegen_detail::emit_m4_soa_to_minmul_f32_to_f16_kernel(out, "wb_soa_to_minmul_V_" + s + "_f32_to_f16", d, mp.rank, mp.V);
      codegen_detail::emit_m4_minmul_to_rm_kernel(out, "wb_minmul_W_to_rm_" + s + "_f32", d, mp.rank, mp.W);
      codegen_detail::emit_m4_minmul_to_rm_kernel(out, "wb_minmul_U_to_rm_" + s + "_f32", d, mp.rank, mp.U);

      // v0.5 ZERO-Q_hat Epilogue-Fused Metal 4 MIN_MUL GEMMs (SoA + Direct Row-Major!)
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_fwd_" + s + "_minmul_m4_fp16", "half", d, mp.rank, false, false, mp.W, false);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_bwd_dA_" + s + "_minmul_m4_fp16", "half", d, mp.rank, false, true, mp.U, false);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_bwd_dB_" + s + "_minmul_m4_fp16", "half", d, mp.rank, true, false, mp.V, false);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_fwd_" + s + "_minmul_rm_m4_fp16", "half", d, mp.rank, false, false, mp.W, true);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_bwd_dA_" + s + "_minmul_rm_m4_fp16", "half", d, mp.rank, false, true, mp.U, true);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_fwd_" + s + "_minmul_fp32", "float", d, mp.rank, false, false, mp.W, false);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_bwd_dA_" + s + "_minmul_fp32", "float", d, mp.rank, false, true, mp.U, false);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_bwd_dB_" + s + "_minmul_fp32", "float", d, mp.rank, true, false, mp.V, false);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_fwd_" + s + "_minmul_rm_fp32", "float", d, mp.rank, false, false, mp.W, true);
      codegen_detail::emit_m4_minmul_fused_kernel(out, "wb_gemm_bwd_dA_" + s + "_minmul_rm_fp32", "float", d, mp.rank, false, true, mp.U, true);
      out << "#endif  // __METAL_VERSION__ >= 400\n\n";
    }
    // Emit uniform single-pass Wedderburn pack/unpack, Row-Major & AoS-Interleaved spinor bridges,
    // f32->f16 single-pass pack, and C4-POLAR Phi-pack/unpack for EVERY algebra!
    using PL = codegen_detail::PackLayout;
    codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_wbpack_" + s + "_f16", "half", "half", t.dec, PL::SoA, false);
    codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_wbpack_" + s + "_f32", "float", "float", t.dec, PL::SoA, false);
    codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_wbpack_" + s + "_f32_to_f16", "float", "half", t.dec, PL::SoA, false);
    codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_rm_to_wb_" + s + "_f16", "float", "half", t.dec, PL::RM_Split, false);
    codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_rm_to_wb_" + s + "_f32", "float", "float", t.dec, PL::RM_Split, false);
    codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_aos_to_wb_" + s + "_f16", "float", "half", t.dec, PL::AoS_Interleaved, false);
    codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_aos_to_wb_" + s + "_f32", "float", "float", t.dec, PL::AoS_Interleaved, false);
    codegen_detail::emit_wedderburn_unpack_kernel_ex(out, "wb_wbunpack_" + s + "_f32", t.dec, PL::SoA, false);
    codegen_detail::emit_wedderburn_unpack_kernel_ex(out, "wb_wb_to_rm_" + s + "_f32", t.dec, PL::RM_Split, false);
    codegen_detail::emit_wedderburn_unpack_kernel_ex(out, "wb_wb_to_aos_" + s + "_f32", t.dec, PL::AoS_Interleaved, false);
    codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_polar_pack_" + s + "_f32", "float", "float", t.dec, PL::SoA, true, double(d));
    codegen_detail::emit_wedderburn_unpack_kernel_ex(out, "wb_polar_unpack_" + s + "_f32", t.dec, PL::SoA, true);
    if (has_minimal_spinor_module(t.dec)) {
      const auto& blk = t.dec.blocks[0];
      const double fnorm_sq_mul = double(blk.delta) * blk.scale_alpha * blk.scale_alpha;
      codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_phi_pack_" + s + "_f32", "float", "float", t.dec, PL::SoA, true, 0.0);
      codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_phi_pack_" + s + "_f32_to_f16", "float", "half", t.dec, PL::SoA, true, 0.0);
      codegen_detail::emit_wedderburn_pack_kernel_ex(out, "wb_spinor_polar_pack_" + s + "_f32", "float", "float", t.dec, PL::SoA, true, fnorm_sq_mul);
    }
  }

  return out.str();
}

}  // namespace wb
