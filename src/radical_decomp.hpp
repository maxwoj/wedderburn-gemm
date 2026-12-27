#pragma once
// wedderburn-gemm — Phase 4B: Bremner (arXiv:1008.2006) Non-Semisimple Radical Quotient
// & Orthogonal Skew-Dual Decomposer (Zero Hand-Coding!)
// Origin: [THIRD-PARTY -> ADAPTED: wedderburn-gemm]
//   - Dickson-Cartan trace form Rad(A) = ker(G), G_{ij} = Tr(L_i L_j) (Bremner arXiv:1008.2006)
//   - Orthogonal polar-generator solver u_orth = u_0 * (J^T J)^{-1/2}(1_S) giving exact
//     kappa_2(J) = 1.0 & orthogonal skew automorphism tau in O(s) (e.g. automatic grade
//     involution on 3D PGA Cl(3,0,1), even under dense O(16) basis scrambling!)
//   - Compiles Dual Numbers (d=2, 3M), Dual Quaternions DH (d=8, 48M/24M), 3D PGA Cl(3,0,1)
//     (d=16, 96M/72M, 2.67x-3.56x cut, 16x weight compression!) to FP64, NEON & Metal 4!

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"
#include "codegen.hpp"
#include "linalg_fp64.hpp"
#include "maehara_murota.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {

struct RadicalDecomposition {
  std::string alg_name;
  int dim = 0;          // total dim d
  int s_dim = 0;        // semisimple quotient dim s
  int rad_dim = 0;      // Jacobson radical dim r = d - s

  Mat V_S;              // d x s orthonormal basis of semisimple subalgebra S
  Mat V_N;              // d x r orthonormal basis of Jacobson radical N = ker(G)
  Mat J;                // s x s orthogonal isomorphism S -> N via x |-> V_N^T (u_orth * V_S x)
  Mat tau;              // s x s orthogonal skew automorphism x |-> J^T V_N^T (V_S x * u_orth)
  bool tau_is_identity = false;

  // Combined orthogonal pack maps (rows map input a in R^d -> Wedderburn-packed S-coordinates in R^s)
  Mat P0;               // s x d: F_S * V_S^T
  Mat P1;               // s x d: F_S * J^T * V_N^T
  Mat P0_tau;           // s x d: F_S * tau * V_S^T

  AlgebraSpec S_spec;
  WedderburnDecomposition S_dec;

  // Diagnostic invariants
  double rad_sq_err = 0.0;        // ||N * N||_max (must be ~0 for square-zero radical)
  double subalg_leak_err = 0.0;   // ||V_N^T (S * S)||_max
  double j_orth_err = 0.0;        // ||J^T J - I_s||_F
  double tau_orth_err = 0.0;      // ||tau^T tau - I_s||_F
  double recon_err = 0.0;         // max |T_recon - T_orig| across all d^3 entries!

  std::string signature() const {
    if (rad_dim == 0) return S_dec.signature();
    return S_dec.signature() + (tau_is_identity ? " (+) eps*" : " (+) e0_skew*") + S_dec.signature();
  }
  int stable_real_gemms() const { return (rad_dim == 0) ? S_dec.stable_real_gemms() : 3 * S_dec.stable_real_gemms(); }
  int min_mul_real_gemms() const { return (rad_dim == 0) ? S_dec.min_mul_real_gemms() : 3 * S_dec.min_mul_real_gemms(); }
};

inline RadicalDecomposition decompose_radical_skew_dual(const AlgebraSpec& alg, uint64_t seed = 0xB8E1008ULL) {
  const int d = alg.dim;
  RadicalDecomposition out;
  out.alg_name = alg.name;
  out.dim = d;

  // 1. Verify associativity and unitality (Stage 0)
  auto ax = verify_axioms(alg);
  if (!ax.associative || !ax.unital) {
    throw std::runtime_error("Non-associative or non-unital algebra rejected: " + alg.name);
  }

  // 2. Compute Dickson-Cartan symmetric trace form G_{ij} = Tr(L_i L_j)
  Mat G(d, d, 0.0);
  std::vector<Mat> Ls(d);
  for (int i = 0; i < d; ++i) Ls[i] = alg.left_matrix(i);
  for (int i = 0; i < d; ++i) {
    for (int j = i; j < d; ++j) {
      double tr = 0.0;
      for (int a = 0; a < d; ++a)
        for (int b = 0; b < d; ++b)
          tr += Ls[i](a, b) * Ls[j](b, a);
      G(i, j) = tr;
      G(j, i) = tr;
    }
  }

  // 3. Eigendecompose G = V * diag(evals) * V^T to split S (nonzero) vs Rad(A) = ker(G)
  auto eig = jacobi_symmetric_eigen(G);
  double max_ev = 0.0;
  for (double ev : eig.evals) max_ev = std::max(max_ev, std::abs(ev));
  const double tol = 1e-9 * std::max(1.0, max_ev);

  std::vector<int> s_cols, n_cols;
  for (int k = 0; k < d; ++k) {
    if (std::abs(eig.evals[k]) < tol) n_cols.push_back(k);
    else                              s_cols.push_back(k);
  }
  const int s = int(s_cols.size());
  const int r = int(n_cols.size());
  out.s_dim = s;
  out.rad_dim = r;

  if (r == 0) {
    // Already semisimple!
    out.V_S = Mat::eye(d);
    out.V_N = Mat(d, 0, 0.0);
    out.S_spec = alg;
    out.S_dec = decompose_wedderburn_orthogonal(alg, seed);
    out.P0 = out.S_dec.F;
    return out;
  }

  out.V_S = Mat(d, s, 0.0);
  out.V_N = Mat(d, r, 0.0);
  for (int j = 0; j < s; ++j)
    for (int i = 0; i < d; ++i) out.V_S(i, j) = eig.V(i, s_cols[j]);
  for (int j = 0; j < r; ++j)
    for (int i = 0; i < d; ++i) out.V_N(i, j) = eig.V(i, n_cols[j]);

  // 4. Verify square-zero radical N^2 = 0 and subalgebra closure V_N^T (S * S) = 0
  auto col_vec = [](const Mat& M, int col) {
    std::vector<double> v(M.rows);
    for (int i = 0; i < M.rows; ++i) v[i] = M(i, col);
    return v;
  };

  for (int p = 0; p < r; ++p) {
    auto vp = col_vec(out.V_N, p);
    for (int q = 0; q < r; ++q) {
      auto prod = alg.mul(vp, col_vec(out.V_N, q));
      for (double x : prod) out.rad_sq_err = std::max(out.rad_sq_err, std::abs(x));
    }
  }
  if (out.rad_sq_err > 1e-8) {
    throw std::runtime_error("Radical is not square-zero (N^2 != 0) for " + alg.name);
  }

  // Extract quotient/subalgebra structure constants T^S in basis V_S
  AlgebraSpec S_sp;
  S_sp.name = alg.name + "/Rad";
  S_sp.dim = s;
  S_sp.basis_names.resize(s);
  for (int i = 0; i < s; ++i) S_sp.basis_names[i] = "s" + std::to_string(i);
  S_sp.T.assign(size_t(s) * s * s, 0.0);

  for (int a = 0; a < s; ++a) {
    auto ua = col_vec(out.V_S, a);
    for (int b = 0; b < s; ++b) {
      auto prod = alg.mul(ua, col_vec(out.V_S, b));
      // Project onto V_S and check leak into V_N
      for (int c = 0; c < s; ++c) {
        double v = 0.0;
        for (int i = 0; i < d; ++i) v += out.V_S(i, c) * prod[i];
        S_sp.at(a, b, c) = v;
      }
      for (int c = 0; c < r; ++c) {
        double leak = 0.0;
        for (int i = 0; i < d; ++i) leak += out.V_N(i, c) * prod[i];
        out.subalg_leak_err = std::max(out.subalg_leak_err, std::abs(leak));
      }
    }
  }
  if (out.subalg_leak_err > 1e-8) {
    throw std::runtime_error("Non-orthogonal Levi complement detected (subalg_leak > 1e-8) for " + alg.name);
  }

  // 5. Decompose semisimple quotient S via Maehara-Murota!
  out.S_spec = S_sp;
  out.S_dec = decompose_wedderburn_orthogonal(S_sp, seed ^ 0x517CC1B7ULL);
  auto s_ax = verify_axioms(S_sp);
  if (!s_ax.unital) throw std::runtime_error("Quotient algebra S is not unital");

  if (r != s) {
    throw std::runtime_error("Skew-dual free-module lowering requires dim(Rad) == dim(S)");
  }

  // 6. Automatically find orthogonal free-module generator u_orth in N such that
  //    J(x) = V_N^T (u_orth * V_S x) is strictly orthogonal (J in O(s), kappa_2 = 1.0)!
  auto build_J = [&](const std::vector<double>& u_in_A) {
    Mat Jm(s, s, 0.0);
    for (int a = 0; a < s; ++a) {
      auto prod = alg.mul(u_in_A, col_vec(out.V_S, a));
      for (int c = 0; c < s; ++c) {
        double v = 0.0;
        for (int i = 0; i < d; ++i) v += out.V_N(i, c) * prod[i];
        Jm(c, a) = v;
      }
    }
    return Jm;
  };

  // First try canonical columns of V_N (fast path for sparse/canonical bases), then random vectors in N
  std::vector<double> u_best;
  Mat J_best;
  double best_orth = 1e9;
  Rng rng(seed ^ 0xD0A10001ULL);

  auto try_candidate = [&](const std::vector<double>& u0) {
    Mat J0 = build_J(u0);
    Mat G_j = matmul_tn(J0, J0);  // J0^T * J0 = L_{g^* g}
    auto ge = jacobi_symmetric_eigen(G_j);
    double min_ev = 1e9;
    for (double ev : ge.evals) min_ev = std::min(min_ev, ev);
    if (min_ev < 1e-6) return;  // zero divisor in N, skip!

    // Compute exact polar-orthogonalizer h = (J0^T J0)^{-1/2} * 1_S in S!
    Mat G_inv_sqrt(s, s, 0.0);
    for (int k = 0; k < s; ++k) {
      double w = 1.0 / std::sqrt(ge.evals[k]);
      for (int i = 0; i < s; ++i)
        for (int j = 0; j < s; ++j)
          G_inv_sqrt(i, j) += w * ge.V(i, k) * ge.V(j, k);
    }
    std::vector<double> h_S(s, 0.0);
    for (int i = 0; i < s; ++i)
      for (int j = 0; j < s; ++j)
        h_S[i] += G_inv_sqrt(i, j) * s_ax.unit_vec[j];

    // Lift h_S into A via V_S and form u_orth = u0 * (V_S h_S)
    std::vector<double> h_A(d, 0.0);
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < s; ++j) h_A[i] += out.V_S(i, j) * h_S[j];
    std::vector<double> u_orth = alg.mul(u0, h_A);

    Mat Jo = build_J(u_orth);
    double oerr = mat_frobenius_diff(matmul_tn(Jo, Jo), Mat::eye(s));
    if (oerr < best_orth) {
      best_orth = oerr;
      u_best = u_orth;
      J_best = Jo;
    }
  };

  for (int k = 0; k < r && best_orth > 1e-12; ++k) try_candidate(col_vec(out.V_N, k));
  for (int trial = 0; trial < 32 && best_orth > 1e-12; ++trial) {
    std::vector<double> u0(d, 0.0);
    for (int k = 0; k < r; ++k) {
      double w = rng.uniform(-1.0, 1.0);
      for (int i = 0; i < d; ++i) u0[i] += w * out.V_N(i, k);
    }
    try_candidate(u0);
  }
  if (best_orth > 1e-10) {
    throw std::runtime_error("Failed to find orthogonal free-module generator in Rad(" + alg.name + ")");
  }

  out.J = J_best;
  out.j_orth_err = best_orth;

  // 7. Compute exact orthogonal skew automorphism tau(x) = J^T V_N^T (V_S x * u_orth)
  out.tau = Mat(s, s, 0.0);
  Mat J_T = out.J.transpose();
  for (int a = 0; a < s; ++a) {
    auto prod = alg.mul(col_vec(out.V_S, a), u_best);
    std::vector<double> in_N(s, 0.0);
    for (int c = 0; c < s; ++c)
      for (int i = 0; i < d; ++i) in_N[c] += out.V_N(i, c) * prod[i];
    for (int b = 0; b < s; ++b) {
      double v = 0.0;
      for (int c = 0; c < s; ++c) v += J_T(b, c) * in_N[c];
      out.tau(b, a) = v;
    }
  }
  out.tau_orth_err = mat_frobenius_diff(matmul_tn(out.tau, out.tau), Mat::eye(s));
  out.tau_is_identity = (mat_max_abs_diff(out.tau, Mat::eye(s)) < 1e-11);

  // 8. Build combined orthogonal pack matrices P0, P1, P0_tau (s x d)
  out.P0 = matmul(out.S_dec.F, out.V_S.transpose());
  out.P1 = matmul(out.S_dec.F, matmul(J_T, out.V_N.transpose()));
  out.P0_tau = matmul(out.S_dec.F, matmul(out.tau, out.V_S.transpose()));

  // 9. Verify exact structure-constant reconstruction across all d^3 entries!
  //    a * b = V_S (a0 *_S b0) + V_N J (tau(a0) *_S b1 + a1 *_S b0)
  Mat M_to_0 = out.V_S.transpose();
  Mat M_to_1 = matmul(J_T, out.V_N.transpose());
  Mat M_from_1 = matmul(out.V_N, out.J);

  double max_err = 0.0;
  for (int i = 0; i < d; ++i) {
    std::vector<double> a0(s, 0.0), a1(s, 0.0), at(s, 0.0);
    for (int p = 0; p < s; ++p) { a0[p] = M_to_0(p, i); a1[p] = M_to_1(p, i); }
    for (int p = 0; p < s; ++p)
      for (int q = 0; q < s; ++q) at[p] += out.tau(p, q) * a0[q];

    for (int j = 0; j < d; ++j) {
      std::vector<double> b0(s, 0.0), b1(s, 0.0);
      for (int p = 0; p < s; ++p) { b0[p] = M_to_0(p, j); b1[p] = M_to_1(p, j); }
      auto c0 = out.S_spec.mul(a0, b0);
      auto c1a = out.S_spec.mul(at, b1);
      auto c1b = out.S_spec.mul(a1, b0);
      for (int k = 0; k < d; ++k) {
        double v = 0.0;
        for (int p = 0; p < s; ++p) {
          v += out.V_S(k, p) * c0[p] + M_from_1(k, p) * (c1a[p] + c1b[p]);
        }
        max_err = std::max(max_err, std::abs(v - alg.at(i, j, k)));
      }
    }
  }
  out.recon_err = max_err;
  return out;
}

// Compile exact 3*R_S bilinear plan (U, V, W) for any radical-decomposed algebra!
// Enables exact FP64 verification, 10,000 random products, and cyclic-transpose adjoints!
inline BilinearPlan compile_radical_bilinear_plan(const AlgebraSpec& alg,
                                                  const RadicalDecomposition& rdec,
                                                  LoweringMode mode) {
  if (rdec.rad_dim == 0) return compile_bilinear_plan(alg, rdec.S_dec, mode);

  const int d = rdec.dim;
  BilinearPlan sp = compile_bilinear_plan(rdec.S_spec, rdec.S_dec, mode);
  const int Rs = sp.rank;

  BilinearPlan plan;
  plan.algebra_name = alg.name;
  plan.dim = d;
  plan.rank = 3 * Rs;
  plan.mode = mode;
  plan.U = Mat(3 * Rs, d, 0.0);
  plan.V = Mat(3 * Rs, d, 0.0);
  plan.W = Mat(3 * Rs, d, 0.0);

  // Maps from A (dim d) <-> (S0, S1) (dim s each)
  Mat M0 = rdec.V_S.transpose();                       // s x d
  Mat M1 = matmul(rdec.J.transpose(), rdec.V_N.transpose()); // s x d
  Mat M0t = matmul(rdec.tau, M0);                      // s x d
  Mat W_from_0 = rdec.V_S.transpose();                 // s x d (row p dotted with e_k = V_S(k, p))
  Mat W_from_1 = M1;                                   // s x d (since V_N * J has (k, p) = (J^T V_N^T)(p, k))

  // Term 0: a0 * b0 -> c0
  Mat U0 = matmul(sp.U, M0), V0 = matmul(sp.V, M0), W0 = matmul(sp.W, W_from_0);
  // Term 1: tau(a0) * b1 -> c1
  Mat U1 = matmul(sp.U, M0t), V1 = matmul(sp.V, M1), W1 = matmul(sp.W, W_from_1);
  // Term 2: a1 * b0 -> c1
  Mat U2 = matmul(sp.U, M1), V2 = matmul(sp.V, M0), W2 = matmul(sp.W, W_from_1);

  for (int r = 0; r < Rs; ++r) {
    for (int c = 0; c < d; ++c) {
      plan.U(r, c) = U0(r, c);          plan.V(r, c) = V0(r, c);          plan.W(r, c) = W0(r, c);
      plan.U(Rs + r, c) = U1(r, c);     plan.V(Rs + r, c) = V1(r, c);     plan.W(Rs + r, c) = W1(r, c);
      plan.U(2 * Rs + r, c) = U2(r, c); plan.V(2 * Rs + r, c) = V2(r, c); plan.W(2 * Rs + r, c) = W2(r, c);
    }
  }

  // Verify exact structure-constant tensor match
  double max_err = 0.0;
  for (int i = 0; i < d; ++i)
    for (int j = 0; j < d; ++j)
      for (int k = 0; k < d; ++k) {
        double v = 0.0;
        for (int r = 0; r < plan.rank; ++r) v += plan.U(r, i) * plan.V(r, j) * plan.W(r, k);
        max_err = std::max(max_err, std::abs(v - alg.at(i, j, k)));
      }
  plan.tensor_max_err = max_err;
  return plan;
}

// ============================================================================
// Stage 4 Codegen for Non-Semisimple Radical Algebras (Metal 4 MSL)
// Emits orthogonal pack/unpack kernels mapping A[d, R, C] <-> (S0, S1, [S_tau])
// directly into S_dec's packed Wedderburn layout (so ALL 3 products run on
// existing Metal 4 R / C / H / M_2(C) leaf kernels at full Neural Accelerator speed!)
// ============================================================================
namespace radical_codegen {

inline void emit_mat_pack_kernel(std::ostringstream& out,
                                 const std::string& fn_name,
                                 const std::string& src_type,
                                 const std::string& dst_type,
                                 int d,
                                 const Mat& P_mat,
                                 const WedderburnDecomposition& S_dec) {
  const std::string vec2_type = dst_type + "2";
  out << "kernel void " << fn_name << "(\n"
      << "    device const " << src_type << "* src [[buffer(0)]],\n"
      << "    device " << dst_type << "* dst [[buffer(1)]],\n"
      << "    constant uint2& dims [[buffer(2)]],\n"
      << "    uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint R = dims.x, C = dims.y;\n"
      << "  const uint r = gid.y, c = gid.x;\n"
      << "  if (r >= R || c >= C) return;\n"
      << "  const ulong plane = ulong(R) * ulong(C);\n"
      << "  const ulong pos = ulong(r) * ulong(C) + ulong(c);\n";
  for (int i = 0; i < d; ++i) {
    out << "  const float x" << i << " = float(src[" << i << "UL * plane + pos]);\n";
  }
  for (const auto& blk : S_dec.blocks) {
    const int n = blk.mat_n, n2 = n * n;
    for (int comp = 0; comp < blk.delta; ++comp) {
      if (n == 1) {
        int row = blk.f_offset + comp;
        out << "  dst[" << row << "UL * plane + pos] = " << dst_type << "("
            << codegen_detail::emit_lincomb_expr(P_mat, row, d, "x", "") << ");\n";
      } else if (n == 2 && (blk.f_offset % 2 == 0)) {
        for (int p = 0; p < 2; ++p) {
          int r0 = blk.f_offset + comp * 4 + p * 2 + 0;
          int r1 = blk.f_offset + comp * 4 + p * 2 + 1;
          out << "  ((device " << vec2_type << "*)(dst + " << (blk.f_offset + comp * 4)
              << "UL * plane + (ulong(r) * 2UL + " << p << "UL) * (ulong(C) * 2UL)))[c] = "
              << vec2_type << "(" << dst_type << "("
              << codegen_detail::emit_lincomb_expr(P_mat, r0, d, "x", "") << "), "
              << dst_type << "("
              << codegen_detail::emit_lincomb_expr(P_mat, r1, d, "x", "") << "));\n";
        }
      } else {
        for (int p = 0; p < n; ++p)
          for (int q = 0; q < n; ++q) {
            int row = blk.f_offset + comp * n2 + p * n + q;
            out << "  dst[" << (blk.f_offset + comp * n2) << "UL * plane + (ulong(r) * " << n
                << "UL + " << p << "UL) * (ulong(C) * " << n << "UL) + (ulong(c) * " << n
                << "UL + " << q << "UL)] = " << dst_type << "("
                << codegen_detail::emit_lincomb_expr(P_mat, row, d, "x", "") << ");\n";
          }
      }
    }
  }
  out << "}\n\n";
}

// Emit fused unpack from (C0_wb, C1_wb) -> C[d, R, C] (plus optional 3rd C_tau_wb for skew bwd_dA!)
inline void emit_radical_unpack_kernel(std::ostringstream& out,
                                       const std::string& fn_name,
                                       const RadicalDecomposition& rdec,
                                       bool include_tau_buf) {
  const int d = rdec.dim, s = rdec.s_dim;
  // Scale columns of P0^T, P1^T, P0_tau^T by S_dec block scale_alpha!
  auto scale_PT = [&](const Mat& P) {
    Mat M(d, s, 0.0);
    for (const auto& blk : rdec.S_dec.blocks)
      for (int row = blk.f_offset; row < blk.f_offset + blk.param_dim; ++row)
        for (int i = 0; i < d; ++i) M(i, row) = P(row, i) * blk.scale_alpha;
    return M;
  };
  Mat M0 = scale_PT(rdec.P0);
  Mat M1 = scale_PT(rdec.P1);
  Mat Mt = scale_PT(rdec.P0_tau);

  out << "kernel void " << fn_name << "(\n"
      << "    device const float* c0 [[buffer(0)]],\n"
      << "    device const float* c1 [[buffer(1)]],\n";
  if (include_tau_buf) {
    out << "    device const float* ct [[buffer(2)]],\n"
        << "    device float* dst [[buffer(3)]],\n"
        << "    constant WbGemmParams& p [[buffer(4)]],\n";
  } else {
    out << "    device float* dst [[buffer(2)]],\n"
        << "    constant WbGemmParams& p [[buffer(3)]],\n";
  }
  out << "    uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint R = p.M, C = p.N;\n"
      << "  const uint r = gid.y, c = gid.x;\n"
      << "  if (r >= R || c >= C) return;\n"
      << "  const ulong plane = ulong(R) * ulong(C);\n"
      << "  const ulong pos = ulong(r) * ulong(C) + ulong(c);\n";

  auto emit_gather = [&](const char* src_nm, const char* var_pref) {
    for (const auto& blk : rdec.S_dec.blocks) {
      const int n = blk.mat_n, n2 = n * n;
      for (int comp = 0; comp < blk.delta; ++comp) {
        if (n == 1) {
          int row = blk.f_offset + comp;
          out << "  const float " << var_pref << row << " = " << src_nm << "[" << row << "UL * plane + pos];\n";
        } else if (n == 2 && (blk.f_offset % 2 == 0)) {
          for (int a = 0; a < 2; ++a) {
            int r0 = blk.f_offset + comp * 4 + a * 2 + 0;
            int r1 = blk.f_offset + comp * 4 + a * 2 + 1;
            out << "  const float2 v" << var_pref << r0 << " = ((device const float2*)(" << src_nm << " + "
                << (blk.f_offset + comp * 4) << "UL * plane + (ulong(r) * 2UL + " << a
                << "UL) * (ulong(C) * 2UL)))[c];\n"
                << "  const float " << var_pref << r0 << " = v" << var_pref << r0 << ".x, "
                << var_pref << r1 << " = v" << var_pref << r0 << ".y;\n";
          }
        } else {
          for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b) {
              int row = blk.f_offset + comp * n2 + a * n + b;
              out << "  const float " << var_pref << row << " = " << src_nm << "["
                  << (blk.f_offset + comp * n2) << "UL * plane + (ulong(r) * " << n << "UL + " << a
                  << "UL) * (ulong(C) * " << n << "UL) + (ulong(c) * " << n << "UL + " << b << "UL)];\n";
            }
        }
      }
    }
  };

  emit_gather("c0", "a");
  emit_gather("c1", "b");
  if (include_tau_buf) emit_gather("ct", "t");

  for (int i = 0; i < d; ++i) {
    std::string e0 = codegen_detail::emit_lincomb_expr(M0, i, s, "a", "");
    std::string e1 = codegen_detail::emit_lincomb_expr(M1, i, s, "b", "");
    std::string expr = "(" + e0 + ") + (" + e1 + ")";
    if (include_tau_buf) {
      std::string et = codegen_detail::emit_lincomb_expr(Mt, i, s, "t", "");
      expr += " + (" + et + ")";
    }
    out << "  {\n"
        << "    const ulong off = " << i << "UL * plane + pos;\n"
        << "    const float v = " << expr << ";\n"
        << "    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);\n"
        << "  }\n";
  }
  out << "}\n\n";
}

// Emit single-pass fused Radical + MIN_MUL pack: A[d, R, C] -> M_lin * P * A in [rank, R, C]
// Eliminates separate wb_prep_U / wb_prep_V DRAM passes for DH(SE3) 8M & C-dual 3M!
inline void emit_rad_minmul_pack_kernel(std::ostringstream& out,
                                        const std::string& fn_name,
                                        const std::string& src_type,
                                        const std::string& dst_type,
                                        int d,
                                        const Mat& fused_MP) {
  const int rank = fused_MP.rows;
  out << "kernel void " << fn_name << "(\n"
      << "    device const " << src_type << "* src [[buffer(0)]],\n"
      << "    device " << dst_type << "* dst [[buffer(1)]],\n"
      << "    constant uint2& dims [[buffer(2)]],\n"
      << "    uint2 gid [[thread_position_in_grid]]) {\n"
      << "  const uint R = dims.x, C = dims.y;\n"
      << "  const uint r = gid.y, c = gid.x;\n"
      << "  if (r >= R || c >= C) return;\n"
      << "  const ulong plane = ulong(R) * ulong(C);\n"
      << "  const ulong pos = ulong(r) * ulong(C) + ulong(c);\n";
  for (int i = 0; i < d; ++i) {
    out << "  const float x" << i << " = float(src[" << i << "UL * plane + pos]);\n";
  }
  for (int k = 0; k < rank; ++k) {
    out << "  dst[" << k << "UL * plane + pos] = " << dst_type << "("
        << codegen_detail::emit_lincomb_expr(fused_MP, k, d, "x", "") << ");\n";
  }
  out << "}\n\n";
}

struct RadicalCodegenTarget {
  std::string slug;
  AlgebraSpec spec;
  RadicalDecomposition rdec;
};

inline void emit_radical_algebra_kernels_metal(std::ostringstream& out,
                                               const std::string& slug,
                                               const RadicalDecomposition& rdec) {
  out << "// ============================================================================\n"
      << "// Non-Semisimple Radical Algebra: " << rdec.alg_name
      << " (dim=" << rdec.dim << ", S=" << rdec.S_dec.signature()
      << ", rad=" << rdec.rad_dim << ", tau=" << (rdec.tau_is_identity ? "I" : "skew") << ")\n"
      << "// ============================================================================\n\n";
  emit_mat_pack_kernel(out, "wb_rad_pack0_" + slug + "_f16", "half", "half", rdec.dim, rdec.P0, rdec.S_dec);
  emit_mat_pack_kernel(out, "wb_rad_pack1_" + slug + "_f16", "half", "half", rdec.dim, rdec.P1, rdec.S_dec);
  emit_mat_pack_kernel(out, "wb_rad_pack0_" + slug + "_f32_to_f16", "float", "half", rdec.dim, rdec.P0, rdec.S_dec);
  emit_mat_pack_kernel(out, "wb_rad_pack1_" + slug + "_f32_to_f16", "float", "half", rdec.dim, rdec.P1, rdec.S_dec);
  emit_mat_pack_kernel(out, "wb_rad_pack0_" + slug + "_f32", "float", "float", rdec.dim, rdec.P0, rdec.S_dec);
  emit_mat_pack_kernel(out, "wb_rad_pack1_" + slug + "_f32", "float", "float", rdec.dim, rdec.P1, rdec.S_dec);
  if (!rdec.tau_is_identity) {
    emit_mat_pack_kernel(out, "wb_rad_packT_" + slug + "_f16", "half", "half", rdec.dim, rdec.P0_tau, rdec.S_dec);
    emit_mat_pack_kernel(out, "wb_rad_packT_" + slug + "_f32", "float", "float", rdec.dim, rdec.P0_tau, rdec.S_dec);
    emit_radical_unpack_kernel(out, "wb_rad_unpack_dA_" + slug + "_f32", rdec, true);
  }
  emit_radical_unpack_kernel(out, "wb_rad_unpack_" + slug + "_f32", rdec, false);

  // If quotient S is a single division-algebra block (C or H, n=1), emit single-pass fused Radical + MIN_MUL pack kernels!
  if (rdec.S_dec.blocks.size() == 1 && rdec.S_dec.blocks[0].mat_n == 1 &&
      rdec.S_dec.min_mul_real_gemms() < rdec.S_dec.stable_real_gemms()) {
    BilinearPlan smp = compile_bilinear_plan(rdec.S_spec, rdec.S_dec, LoweringMode::MIN_MUL);
    // Note: S_dec.F is orthogonal, and P0 = F * V_S^T maps A -> S_leaf directly;
    // smp.U / smp.V map S_spec -> rank, so U_leaf = smp.U * F^T maps S_leaf -> rank!
    Mat U_leaf = matmul(smp.U, rdec.S_dec.F.transpose());
    Mat V_leaf = matmul(smp.V, rdec.S_dec.F.transpose());
    emit_rad_minmul_pack_kernel(out, "wb_rad_pack0_minmul_U_" + slug + "_f16", "half", "half", rdec.dim, matmul(U_leaf, rdec.P0));
    emit_rad_minmul_pack_kernel(out, "wb_rad_pack1_minmul_U_" + slug + "_f16", "half", "half", rdec.dim, matmul(U_leaf, rdec.P1));
    emit_rad_minmul_pack_kernel(out, "wb_rad_pack0_minmul_V_" + slug + "_f16", "half", "half", rdec.dim, matmul(V_leaf, rdec.P0));
    emit_rad_minmul_pack_kernel(out, "wb_rad_pack1_minmul_V_" + slug + "_f16", "half", "half", rdec.dim, matmul(V_leaf, rdec.P1));
    emit_rad_minmul_pack_kernel(out, "wb_rad_pack0_minmul_V_" + slug + "_f32_to_f16", "float", "half", rdec.dim, matmul(V_leaf, rdec.P0));
    emit_rad_minmul_pack_kernel(out, "wb_rad_pack1_minmul_V_" + slug + "_f32_to_f16", "float", "half", rdec.dim, matmul(V_leaf, rdec.P1));
    if (!rdec.tau_is_identity) {
      emit_rad_minmul_pack_kernel(out, "wb_rad_packT_minmul_U_" + slug + "_f16", "half", "half", rdec.dim, matmul(U_leaf, rdec.P0_tau));
    }
  }
}

inline std::string emit_radical_abi_ext(const std::vector<RadicalCodegenTarget>& rtargets) {
  if (rtargets.empty()) return "";
  std::ostringstream out;
  out << "\n#if !defined(__METAL_VERSION__)\n"
      << "// ============================================================================\n"
      << "// Stage 1B Non-Semisimple Radical Algebra Descriptors (Bremner Quotient)\n"
      << "// ============================================================================\n"
      << "struct WbRadicalAlgDesc {\n"
      << "  const char* slug;\n"
      << "  const char* name;\n"
      << "  const char* signature;\n"
      << "  uint32_t    dim;\n"
      << "  uint32_t    s_dim;\n"
      << "  uint32_t    rad_dim;\n"
      << "  bool        tau_is_identity;\n"
      << "  uint32_t    stable_rank;\n"
      << "  uint32_t    minmul_rank;\n"
      << "  uint32_t    num_groups;\n"
      << "  WbBlockGroupDesc groups[8];\n"
      << "};\n\n"
      << "static constexpr uint32_t WB_NUM_RADICAL_ALGEBRAS = " << rtargets.size() << "U;\n"
      << "static constexpr WbRadicalAlgDesc WB_RADICAL_ALGEBRAS[" << rtargets.size() << "] = {\n";
  for (const auto& rt : rtargets) {
    auto groups = group_wedderburn_blocks(rt.rdec.S_dec);
    out << "  {\"" << rt.slug << "\", \"" << rt.spec.name << "\", \"" << rt.rdec.signature() << "\", "
        << rt.rdec.dim << "U, " << rt.rdec.s_dim << "U, " << rt.rdec.rad_dim << "U, "
        << (rt.rdec.tau_is_identity ? "true" : "false") << ", "
        << rt.rdec.stable_real_gemms() << "U, " << rt.rdec.min_mul_real_gemms() << "U, "
        << groups.size() << "U, {";
    for (size_t g = 0; g < groups.size(); ++g) {
      const char* dstr = (groups[g].div_alg == DivAlg::R) ? "WbDivType::R"
                       : (groups[g].div_alg == DivAlg::C) ? "WbDivType::C" : "WbDivType::H";
      out << (g ? ", " : "") << "{" << dstr << ", " << groups[g].mat_n << "U, "
          << groups[g].f_offset << "U, " << groups[g].batch_count << "U}";
    }
    out << "}},\n";
  }
  out << "};\n#endif\n";
  return out.str();
}

inline std::string emit_radical_cpu_ext(const std::vector<RadicalCodegenTarget>& rtargets) {
  if (rtargets.empty()) return "";
  std::ostringstream out;
  out << "\nnamespace wb_cpu {\n\n";
  for (const auto& rt : rtargets) {
    const int d = rt.spec.dim;
    const std::string& s = rt.slug;
    struct Nz { int i, j, k; double val; };
    std::vector<Nz> nz;
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k)
          if (std::abs(rt.spec.at(i, j, k)) > 1e-15) nz.push_back({i, j, k, rt.spec.at(i, j, k)});

    auto emit_tbl = [&]() {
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

    out << "// Radical Algebra FP64 Oracle: " << rt.spec.name << " (" << rt.rdec.signature() << ")\n";
    out << "inline void wb_rad_fwd_" << s << "_fp64(const double* A, const double* B, double* C, const WbGemmParams& p) {\n"
        << "  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sB = K * N, sC = M * N;\n"
        << "  const double alpha = double(p.alpha), beta = double(p.beta);\n"
        << "  for (size_t idx = 0; idx < " << d << " * sC; ++idx) C[idx] = (beta == 0.0) ? 0.0 : (beta * C[idx]);\n";
    emit_tbl();
    out << "  for (size_t e = 0; e < " << nz.size() << "; ++e) {\n"
        << "    const double sc = alpha * nz_v[e];\n"
        << "    const double* Ap = A + size_t(nz_i[e]) * sA;\n"
        << "    const double* Bp = B + size_t(nz_j[e]) * sB;\n"
        << "    double* Cp = C + size_t(nz_k[e]) * sC;\n"
        << "    for (size_t m = 0; m < M; ++m) for (size_t k = 0; k < K; ++k) {\n"
        << "      const double av = sc * Ap[m * K + k]; const double* br = Bp + k * N; double* cr = Cp + m * N;\n"
        << "      for (size_t n = 0; n < N; ++n) cr[n] += av * br[n];\n"
        << "    }\n  }\n}\n\n";
    out << "inline void wb_rad_bwd_dA_" << s << "_fp64(const double* dC, const double* B, double* dA, const WbGemmParams& p) {\n"
        << "  const size_t M = p.M, N = p.N, K = p.K, sDC = M * N, sB = K * N, sDA = M * K;\n"
        << "  const double alpha = double(p.alpha), beta = double(p.beta);\n"
        << "  for (size_t idx = 0; idx < " << d << " * sDA; ++idx) dA[idx] = (beta == 0.0) ? 0.0 : (beta * dA[idx]);\n";
    emit_tbl();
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
        << "      }\n    }\n  }\n}\n\n";
    out << "inline void wb_rad_bwd_dB_" << s << "_fp64(const double* A, const double* dC, double* dB, const WbGemmParams& p) {\n"
        << "  const size_t M = p.M, N = p.N, K = p.K, sA = M * K, sDC = M * N, sDB = K * N;\n"
        << "  const double alpha = double(p.alpha), beta = double(p.beta);\n"
        << "  for (size_t idx = 0; idx < " << d << " * sDB; ++idx) dB[idx] = (beta == 0.0) ? 0.0 : (beta * dB[idx]);\n";
    emit_tbl();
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
        << "      }\n    }\n  }\n}\n\n";
  }
  out << "}  // namespace wb_cpu\n";
  return out.str();
}

}  // namespace radical_codegen

}  // namespace wb
