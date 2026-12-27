#pragma once
// wedderburn-gemm — Contract C4-POLAR: Exact Orthogonal Wedderburn Block-Diagonalization of PolarNS5
// Origin: [OUR IDEA: wedderburn-gemm]
// Verifies the algebraic theorem that for any matrix B in A^{K_a x N_a} over a matrix *-algebra A
// with orthogonal Wedderburn splitting Q in O(d):
//   1. U_K^T L(B) U_N = \bigoplus_\lambda (I_{\mu_\lambda} \otimes \hat{B}_\lambda)
//      with U_K in O(d K_a), U_N in O(d N_a).
//   2. Running CirnoMars's exact 5-step quintic PolarNS5 (a=3.4445, b=-4.7750, c=2.0315)
//      on the unique irreducible blocks \hat{B}_\lambda with shared global Frobenius scale
//      s_0 = ||L(B)||_F = sqrt(d) * ||B||_F produces a result BIT-FOR-BIT / FP64-IDENTICAL
//      (< 1e-13) to running PolarNS5 on the full dense (d*K_a x d*N_a) matrix L(B),
//      WITHOUT ever materializing L(B)!
//   3. Algebraic Closure: PolarNS5(L(B)) remains EXACTLY inside L(A^{K_a x N_a}) for both
//      square and rectangular (K_a != N_a) matrices!

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"
#include "linalg_fp64.hpp"
#include "maehara_murota.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace wb {

// Exact CirnoMars MP-2S PolarNS5 (matches ../MARS/prototypes/phase4/mp2s_fast.h:105)
// Supports an optional externally supplied global scale (if global_fnorm > 0, uses 1/(global_fnorm + eps_ns)).
inline Mat polar_ns5_dense(const Mat& M_in, double eps_ns = 1e-7, double global_fnorm = -1.0) {
  static constexpr double a = 3.4445, b = -4.7750, c = 2.0315;
  const int m = M_in.rows;
  const int n = M_in.cols;

  double fnorm = (global_fnorm > 0.0) ? global_fnorm : M_in.frobenius_norm();
  if (fnorm < eps_ns) return Mat(m, n, 0.0);
  const double inv_f = 1.0 / (fnorm + eps_ns);

  const bool tall = (m > n);
  Mat X = tall ? mat_scale(M_in.transpose(), inv_f) : mat_scale(M_in, inv_f);

  for (int it = 0; it < 5; ++it) {
    Mat A = matmul_nt(X, X);      // r x r
    Mat A2 = matmul(A, A);        // r x r
    Mat B = mat_add(A, A2, b, c); // b*A + c*A^2
    Mat Xn = matmul(B, X);        // r x col
    X = mat_add(X, Xn, a, 1.0);   // a*X + B*X
  }

  return tall ? X.transpose() : X;
}

// Build full dense real left-multiplication block matrix L(B) in R^{(d*K_a) x (d*N_a)}
// Block (p, q) is L(B_{p, q}) in R^{d x d}.
inline Mat materialize_left_block_matrix(const AlgebraSpec& alg, const AlgTensorFP64& B) {
  const int d = alg.dim;
  const int Ka = B.rows;
  const int Na = B.cols;
  Mat L_B(d * Ka, d * Na, 0.0);

  std::vector<double> elem(d);
  for (int p = 0; p < Ka; ++p) {
    for (int q = 0; q < Na; ++q) {
      for (int c = 0; c < d; ++c) elem[c] = B.at(c, p, q);
      Mat L_pq = alg.left_matrix(elem);
      L_B.set_submatrix(p * d, q * d, L_pq);
    }
  }
  return L_B;
}

// Project a dense matrix M in R^{(d*K_a) x (d*N_a)} back onto L(A^{K_a x N_a}) using exact
// trace isometry: b_{c, p, q} = (1 / d) * <L_c, M_{p, q}>_F, and measure orthogonal residual outside L(A).
inline std::pair<AlgTensorFP64, double> project_onto_algebra_matrix(const AlgebraSpec& alg,
                                                                    const Mat& M,
                                                                    int Ka, int Na) {
  const int d = alg.dim;
  std::vector<Mat> Ls(d);
  for (int c = 0; c < d; ++c) Ls[c] = alg.left_matrix(c);

  AlgTensorFP64 B_proj(d, Ka, Na, 0.0);
  for (int p = 0; p < Ka; ++p) {
    for (int q = 0; q < Na; ++q) {
      Mat blk = M.submatrix(p * d, q * d, d, d);
      for (int c = 0; c < d; ++c) {
        B_proj.at(c, p, q) = mat_dot(Ls[c], blk) / static_cast<double>(d);
      }
    }
  }
  Mat L_proj = materialize_left_block_matrix(alg, B_proj);
  double outside_residual = mat_max_abs_diff(M, L_proj);
  return {B_proj, outside_residual};
}

// Extract unique real irreducible block matrix \hat{B}_\lambda in R^{(r_\lambda*Ka) x (r_\lambda*Na)}
// directly from SoA algebra tensor B (NEVER builds dense L(B)!).
inline Mat extract_wedderburn_real_block(const WedderburnDecomposition& dec,
                                         const AlgTensorFP64& B,
                                         int blk_idx) {
  const auto& blk = dec.blocks[blk_idx];
  const int d = dec.dim;
  const int Ka = B.rows;
  const int Na = B.cols;
  const int r = blk.real_dim;

  Mat B_hat(r * Ka, r * Na, 0.0);
  for (int p = 0; p < Ka; ++p) {
    for (int q = 0; q < Na; ++q) {
      // \hat{L}_\lambda(B_{p,q}) = sum_c B_{c, p, q} * blk.L_hat[c]
      for (int c = 0; c < d; ++c) {
        double v = B.at(c, p, q);
        if (v == 0.0) continue;
        const Mat& Lc = blk.L_hat[c];
        for (int i = 0; i < r; ++i)
          for (int j = 0; j < r; ++j)
            B_hat(p * r + i, q * r + j) += v * Lc(i, j);
      }
    }
  }
  return B_hat;
}

// Reconstruct algebra tensor B_out in A^{Ka x Na} directly from transformed unique blocks \hat{Y}_\lambda
// using exact orthogonal inverse F^T (NEVER builds dense L(B_out)!).
inline AlgTensorFP64 reconstruct_from_wedderburn_real_blocks(const WedderburnDecomposition& dec,
                                                             const std::vector<Mat>& Y_blocks,
                                                             int Ka, int Na) {
  const int d = dec.dim;
  AlgTensorFP64 B_out(d, Ka, Na, 0.0);

  // For each (p, q), read the canonical block coordinates from column-0 blocks of Y_blocks[blk_idx]
  // and map back via Phi_inv = F^T * diag(1 / alpha_lambda)!
  std::vector<double> phi_vec(d, 0.0);
  for (int p = 0; p < Ka; ++p) {
    for (int q = 0; q < Na; ++q) {
      std::fill(phi_vec.begin(), phi_vec.end(), 0.0);
      for (size_t b_idx = 0; b_idx < dec.blocks.size(); ++b_idx) {
        const auto& blk = dec.blocks[b_idx];
        const int r = blk.real_dim;
        const int n = blk.mat_n;
        const int n2 = n * n;
        const Mat& Y = Y_blocks[b_idx];
        for (int c = 0; c < blk.delta; ++c) {
          for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
              phi_vec[blk.f_offset + c * n2 + a * n + b] = Y(p * r + c * n + a, q * r + b);
            }
          }
        }
      }
      for (int i = 0; i < d; ++i) {
        double s = 0.0;
        for (int row = 0; row < d; ++row) s += dec.Phi_inv(i, row) * phi_vec[row];
        B_out.at(i, p, q) = s;
      }
    }
  }
  return B_out;
}

// Run Wedderburn-block PolarNS5 directly on SoA tensor B (shared global scale vs per-block scale)
inline AlgTensorFP64 polar_ns5_wedderburn(const WedderburnDecomposition& dec,
                                          const AlgTensorFP64& B,
                                          bool shared_global_scale = true,
                                          double eps_ns = 1e-7) {
  const int d = dec.dim;
  const int Ka = B.rows;
  const int Na = B.cols;

  // Global ||L(B)||_F = sqrt(d) * ||B||_F (exact by trace isometry!)
  const double global_fnorm = shared_global_scale
                                  ? (std::sqrt(static_cast<double>(d)) * B.frobenius_norm())
                                  : -1.0;

  std::vector<Mat> Y_blocks(dec.blocks.size());
  for (size_t b_idx = 0; b_idx < dec.blocks.size(); ++b_idx) {
    Mat B_hat = extract_wedderburn_real_block(dec, B, static_cast<int>(b_idx));
    Y_blocks[b_idx] = polar_ns5_dense(B_hat, eps_ns, global_fnorm);
  }
  return reconstruct_from_wedderburn_real_blocks(dec, Y_blocks, Ka, Na);
}

// Compute algebraic conjugate transpose B^dagger in SoA layout:
// (B^dagger)_{c, q, p} = sum_i S_inv(c, i) * B_{i, p, q}, satisfying L(B^dagger) = L(B)^T.
inline AlgTensorFP64 alg_tensor_dagger(const AxiomReport& ax, const AlgTensorFP64& B) {
  const int d = B.d;
  const int Ka = B.rows;
  const int Na = B.cols;
  AlgTensorFP64 Bd(d, Na, Ka, 0.0);
  for (int c = 0; c < d; ++c) {
    for (int i = 0; i < d; ++i) {
      double s = ax.star_matrix(c, i);
      if (std::abs(s) <= 1e-16) continue;
      for (int p = 0; p < Ka; ++p) {
        for (int q = 0; q < Na; ++q) {
          Bd.at(c, q, p) += s * B.at(i, p, q);
        }
      }
    }
  }
  return Bd;
}

// Run PolarNS5 ENTIRELY inside the algebra SoA layout using compiled BilinearPlan GEMMs!
// Zero dense L(B) materialization; uses the exact same wb_gemm_fwd kernel as forward/backward!
inline AlgTensorFP64 polar_ns5_algebraic(const AxiomReport& ax,
                                         const BilinearPlan& plan,
                                         const AlgTensorFP64& B,
                                         double eps_ns = 1e-7) {
  static constexpr double a = 3.4445, b = -4.7750, c = 2.0315;
  const int d = plan.dim;
  const int Ka = B.rows;
  const int Na = B.cols;

  const double fnorm = std::sqrt(static_cast<double>(d)) * B.frobenius_norm();
  if (fnorm < eps_ns) return AlgTensorFP64(d, Ka, Na, 0.0);
  const double inv_f = 1.0 / (fnorm + eps_ns);

  const bool tall = (Ka > Na);
  AlgTensorFP64 X = tall ? alg_tensor_dagger(ax, B) : B;
  for (double& v : X.data) v *= inv_f;

  const int r = X.rows;
  const int col = X.cols;
  AlgTensorFP64 A(d, r, r), A2(d, r, r), G(d, r, r), Xn(d, r, col);

  for (int it = 0; it < 5; ++it) {
    AlgTensorFP64 Xt = alg_tensor_dagger(ax, X);
    bilinear_gemm_fwd(plan, X, Xt, A, 1.0, 0.0);     // A = X * X^dagger
    bilinear_gemm_fwd(plan, A, A, A2, 1.0, 0.0);     // A2 = A * A
    for (size_t i = 0; i < G.data.size(); ++i) {
      G.data[i] = b * A.data[i] + c * A2.data[i];
    }
    bilinear_gemm_fwd(plan, G, X, Xn, 1.0, 0.0);     // Xn = G * X
    for (size_t i = 0; i < X.data.size(); ++i) {
      X.data[i] = a * X.data[i] + Xn.data[i];
    }
  }

  return tall ? alg_tensor_dagger(ax, X) : X;
}

struct PolarVerificationReport {
  double fnorm_rel_err = 0.0;            // | ||L(B)||_F - sqrt(d)*||B||_F | / ||L(B)||_F
  double shared_scale_max_err = 0.0;     // max | L(polar_wb_shared(B)) - polar_dense(L(B)) |
  double alg_gemm_polar_max_err = 0.0;   // max | L(polar_alg_gemm(B)) - polar_dense(L(B)) |
  double closure_residual = 0.0;         // residual of polar_dense(L(B)) outside L(A^{Ka x Na})
  double svd_polar_orth_err_dense = 0.0; // ||Y_dense^T Y_dense - I||_F (or Y Y^T) after PolarNS5
  double svd_polar_orth_err_perblk = 0.0;// ||Y_perblk^T Y_perblk - I||_F after per-block PolarNS5
  double exact_polar_diff_shared = 0.0;  // ||Y_dense - U V^T||_F / ||U V^T||_F
  double exact_polar_diff_perblk = 0.0;  // ||Y_perblk - U V^T||_F / ||U V^T||_F
  double flop_speedup_real_blocks = 1.0; // d^3 / sum_lambda r_lambda^3
  double flop_speedup_stable_alg = 1.0;  // d^3 / (sum_lambda leaf_stable * n_lambda^3)
  double flop_speedup_minmul_alg = 1.0;  // d^3 / (sum_lambda leaf_minmul * n_lambda^3)
};

inline PolarVerificationReport verify_polar_ns5_theorem(const AlgebraSpec& alg,
                                                        const AxiomReport& ax,
                                                        const WedderburnDecomposition& dec,
                                                        const BilinearPlan& plan,
                                                        const AlgTensorFP64& B,
                                                        double eps_ns = 1e-7) {
  PolarVerificationReport rep;
  const int d = alg.dim;
  const int Ka = B.rows;
  const int Na = B.cols;

  Mat L_B = materialize_left_block_matrix(alg, B);
  double fnorm_L = L_B.frobenius_norm();
  double fnorm_formula = std::sqrt(static_cast<double>(d)) * B.frobenius_norm();
  rep.fnorm_rel_err = std::abs(fnorm_L - fnorm_formula) / std::max(1.0, fnorm_L);

  // 1. Reference dense PolarNS5 on full (d*Ka) x (d*Na) matrix L(B)
  Mat Y_dense = polar_ns5_dense(L_B, eps_ns, -1.0);

  // 2. Algebraic closure check: does Y_dense stay strictly inside L(A^{Ka x Na})?
  auto [B_proj, outside_res] = project_onto_algebra_matrix(alg, Y_dense, Ka, Na);
  rep.closure_residual = outside_res;

  // 3. Wedderburn block-diagonal PolarNS5 with shared global scale -> exact parity!
  AlgTensorFP64 B_wb_shared = polar_ns5_wedderburn(dec, B, true, eps_ns);
  Mat L_wb_shared = materialize_left_block_matrix(alg, B_wb_shared);
  rep.shared_scale_max_err = mat_max_abs_diff(Y_dense, L_wb_shared);

  // 3b. Pure in-algebra SoA PolarNS5 via compiled BilinearPlan GEMM -> exact parity!
  AlgTensorFP64 B_alg = polar_ns5_algebraic(ax, plan, B, eps_ns);
  Mat L_alg = materialize_left_block_matrix(alg, B_alg);
  rep.alg_gemm_polar_max_err = mat_max_abs_diff(Y_dense, L_alg);

  // 4. Wedderburn block-diagonal PolarNS5 with per-block independent scale
  AlgTensorFP64 B_wb_perblk = polar_ns5_wedderburn(dec, B, false, eps_ns);
  Mat L_wb_perblk = materialize_left_block_matrix(alg, B_wb_perblk);

  // 5. Compare both against exact SVD polar factor U V^T
  SvdResult svd = svd_one_sided_jacobi(L_B);
  const int r = std::min(L_B.rows, L_B.cols);
  Mat V_thin = svd.V.submatrix(0, 0, L_B.cols, r);
  Mat P_exact = matmul_nt(svd.U, V_thin);  // exact orthogonal polar factor U * V^T

  auto semi_orth_err = [](const Mat& Y) {
    if (Y.rows <= Y.cols) {
      return mat_frobenius_diff(matmul_nt(Y, Y), Mat::eye(Y.rows));
    }
    return mat_frobenius_diff(matmul_tn(Y, Y), Mat::eye(Y.cols));
  };
  rep.svd_polar_orth_err_dense = semi_orth_err(Y_dense);
  rep.svd_polar_orth_err_perblk = semi_orth_err(L_wb_perblk);
  double p_norm = std::max(1e-15, P_exact.frobenius_norm());
  rep.exact_polar_diff_shared = mat_frobenius_diff(Y_dense, P_exact) / p_norm;
  rep.exact_polar_diff_perblk = mat_frobenius_diff(L_wb_perblk, P_exact) / p_norm;

  // 6. Exact cubic FLOP speedup ratios for PolarNS5 Gram products vs dense (d*N_a)^3
  double d3 = static_cast<double>(d) * d * d;
  double sum_r3 = 0.0;
  for (const auto& blk : dec.blocks) {
    double rr = static_cast<double>(blk.real_dim);
    sum_r3 += rr * rr * rr;
  }
  rep.flop_speedup_real_blocks = d3 / sum_r3;
  rep.flop_speedup_stable_alg = d3 / static_cast<double>(dec.stable_real_gemms());
  rep.flop_speedup_minmul_alg = d3 / static_cast<double>(dec.min_mul_real_gemms());

  return rep;
}

}  // namespace wb
