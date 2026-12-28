#pragma once
// wedderburn-gemm — Stage 1: Orthogonal Wedderburn-Artin Splitting (Maehara & Murota 2010/2011)
// Origin: [THIRD-PARTY -> ADAPTED: wedderburn-gemm]
// Reference: T. Maehara & K. Murota, Jpn. J. Ind. Appl. Math. 27(2):263-293 (2010);
//            SIAM J. Matrix Anal. Appl. 32(2):605-620 (2011).
//
// Zero hand-coded algebra cases! Given ONLY raw structure constants T_{ijk} of a real
// matrix *-algebra, discovers Q in O(d) (kappa_2 = 1) such that:
//   Q^T L(x) Q = \bigoplus_{\lambda} (I_{\mu_\lambda} \otimes \hat{L}_\lambda(x))
// where each \hat{L}_\lambda(x) is in canonical real representation of M_{n_\lambda}(D_\lambda),
// D_\lambda in {R, C, H}, together with the exact orthogonal isomorphism F in O(d).

#include "algebra_spec.hpp"
#include "linalg_fp64.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {

enum class DivAlg : int { R = 1, C = 2, H = 4 };

inline std::string div_alg_name(DivAlg d) {
  switch (d) {
    case DivAlg::R: return "R";
    case DivAlg::C: return "C";
    case DivAlg::H: return "H";
  }
  return "?";
}

struct WedderburnBlock {
  DivAlg div_alg = DivAlg::R;
  int delta = 1;         // dim_R(D_lambda) in {1, 2, 4}
  int mat_n = 1;         // n_lambda in M_{n_lambda}(D_lambda)
  int real_dim = 1;      // r_lambda = mat_n * delta (size of real irrep block)
  int multiplicity = 1;  // mu_lambda (copies in regular representation; == mat_n for regular rep)
  int q_offset = 0;      // starting row/col in Q^T L(x) Q (spans multiplicity * real_dim)
  int f_offset = 0;      // starting coordinate in orthogonal F*x (spans delta * mat_n * mat_n)
  int param_dim = 1;     // delta * mat_n * mat_n (real degrees of freedom of this simple factor)
  double scale_alpha = 1.0;  // sqrt(d / (multiplicity * delta)): \hat{X}_lambda = alpha * \tilde{X}_lambda

  // Canonical basis matrices of this simple block: L_hat[i] is (real_dim x real_dim) for e_i
  std::vector<Mat> L_hat;
};

struct WedderburnDecomposition {
  std::string algebra_name;
  int dim = 0;
  std::vector<WedderburnBlock> blocks;

  // Q in O(d): Q^T L(x) Q is block-diagonal with aligned identical copies I_{mu} \otimes L_hat_lambda(x)
  Mat Q;

  // F in O(d): exact orthogonal isomorphism mapping x in R^d <-> stacked scaled blocks \tilde{x}
  // Specifically, \hat{X}_lambda = alpha_lambda * (F x)[f_offset .. f_offset + param_dim)
  // Layout inside block lambda: [c][p * mat_n + q], c in [0, delta), p,q in [0, mat_n)
  Mat F;

  // Unscaled forward/inverse algebra isomorphism maps:
  // Phi(x) = stacked \hat{X}_lambda (satisfies Phi(x*y) = Phi(x) * Phi(y) directly!)
  // Phi_inv(Phi(x)) = x. Note Phi = diag(alpha_lambda) * F and Phi_inv = F^T * diag(1 / alpha_lambda).
  Mat Phi;
  Mat Phi_inv;

  // Verified numerical quality metrics
  double q_orth_err = 0.0;          // ||Q^T Q - I||_F
  double f_orth_err = 0.0;          // ||F^T F - I||_F
  double f_cond2 = 1.0;             // kappa_2(F)
  double off_block_err = 0.0;       // max_i ||(Q^T L_i Q)_{off-block}||_F
  double copy_mismatch_err = 0.0;   // max_{i,lambda,m} ||L_{lambda,m} - L_{lambda,0}||_F
  double div_struct_err = 0.0;      // max deviation from canonical R/C/H block form
  double iso_hom_err = 0.0;         // max_{i,j} ||Phi(e_i e_j) - Phi(e_i) Phi(e_j)||_2

  std::string signature() const {
    std::ostringstream oss;
    for (size_t idx = 0; idx < blocks.size(); ++idx) {
      if (idx > 0) oss << " + ";
      const auto& b = blocks[idx];
      if (b.mat_n == 1) {
        oss << div_alg_name(b.div_alg);
      } else {
        oss << "M_" << b.mat_n << "(" << div_alg_name(b.div_alg) << ")";
      }
    }
    return oss.str();
  }

  // Exact real GEMM tile-equivalent counts per algebra element product
  int stable_real_gemms() const {
    int total = 0;
    for (const auto& b : blocks) {
      int n3 = b.mat_n * b.mat_n * b.mat_n;
      int leaf = (b.div_alg == DivAlg::R) ? 1 : (b.div_alg == DivAlg::C ? 4 : 16);
      total += leaf * n3;
    }
    return total;
  }

  int min_mul_real_gemms() const {
    int total = 0;
    for (const auto& b : blocks) {
      int n3 = b.mat_n * b.mat_n * b.mat_n;
      int leaf = (b.div_alg == DivAlg::R) ? 1 : (b.div_alg == DivAlg::C ? 3 : 8);
      total += leaf * n3;
    }
    return total;
  }
};

namespace detail {

// Compute orthonormal basis (in Frobenius norm) of symmetric commutant:
// S' = { X in R^{r x r} : X = X^T and X A_i = A_i X for all i }
inline std::vector<Mat> symmetric_commutant_basis(const std::vector<Mat>& As, double rel_tol = 1e-10) {
  const int r = As[0].rows;
  const int m = static_cast<int>(As.size());
  const int n_sym = r * (r + 1) / 2;

  // Orthonormal symmetric basis E_0 .. E_{n_sym - 1}
  std::vector<Mat> E(n_sym, Mat(r, r, 0.0));
  int idx = 0;
  const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
  for (int p = 0; p < r; ++p) {
    E[idx](p, p) = 1.0;
    ++idx;
    for (int q = p + 1; q < r; ++q) {
      E[idx](p, q) = inv_sqrt2;
      E[idx](q, p) = inv_sqrt2;
      ++idx;
    }
  }

  Mat C(m * r * r, n_sym, 0.0);
  for (int a = 0; a < m; ++a) {
    const Mat& A = As[a];
    for (int c = 0; c < n_sym; ++c) {
      Mat comm = mat_add(matmul(E[c], A), matmul(A, E[c]), 1.0, -1.0);
      int row_base = a * r * r;
      for (int i = 0; i < r; ++i)
        for (int j = 0; j < r; ++j)
          C(row_base + i * r + j, c) = comm(i, j);
    }
  }

  Mat N = nullspace_orthonormal(C, rel_tol);
  std::vector<Mat> basis;
  basis.reserve(N.cols);
  for (int k = 0; k < N.cols; ++k) {
    Mat B(r, r, 0.0);
    for (int c = 0; c < n_sym; ++c) {
      double w = N(c, k);
      if (std::abs(w) < 1e-16) continue;
      for (size_t t = 0; t < B.data.size(); ++t) B.data[t] += w * E[c].data[t];
    }
    basis.push_back(std::move(B));
  }
  return basis;
}

// Compute orthonormal basis (in Frobenius norm) of full commutant:
// C = { Y in R^{r x r} : Y A_i = A_i Y for all i }
inline std::vector<Mat> full_commutant_basis(const std::vector<Mat>& As, double rel_tol = 1e-10) {
  const int r = As[0].rows;
  const int m = static_cast<int>(As.size());
  const int n_var = r * r;

  Mat C(m * r * r, n_var, 0.0);
  for (int a = 0; a < m; ++a) {
    const Mat& A = As[a];
    int row_base = a * r * r;
    for (int p = 0; p < r; ++p) {
      for (int q = 0; q < r; ++q) {
        int col = p * r + q;
        // (E_{pq} A)_{i,j} = delta_{i,p} A(q, j)
        for (int j = 0; j < r; ++j) C(row_base + p * r + j, col) += A(q, j);
        // -(A E_{pq})_{i,j} = -A(i, p) delta_{q, j}
        for (int i = 0; i < r; ++i) C(row_base + i * r + q, col) -= A(i, p);
      }
    }
  }

  Mat N = nullspace_orthonormal(C, rel_tol);
  std::vector<Mat> basis;
  basis.reserve(N.cols);
  for (int k = 0; k < N.cols; ++k) {
    Mat Y(r, r, 0.0);
    for (int i = 0; i < r; ++i)
      for (int j = 0; j < r; ++j)
        Y(i, j) = N(i * r + j, k);
    basis.push_back(std::move(Y));
  }
  return basis;
}

// Find an orthogonal intertwiner W in O(r) such that W^T B_i W = A_i for all i, or return empty Mat.
inline Mat find_orthogonal_intertwiner(const std::vector<Mat>& As, const std::vector<Mat>& Bs,
                                       double rel_tol = 1e-10) {
  const int r = As[0].rows;
  const int m = static_cast<int>(As.size());
  const int n_var = r * r;

  // Solve B_i X - X A_i = 0
  Mat C(m * r * r, n_var, 0.0);
  for (int a = 0; a < m; ++a) {
    const Mat& A = As[a];
    const Mat& B = Bs[a];
    int row_base = a * r * r;
    for (int p = 0; p < r; ++p) {
      for (int q = 0; q < r; ++q) {
        int col = p * r + q;
        // (B E_{pq})_{i,j} = B(i, p) delta_{q, j}
        for (int i = 0; i < r; ++i) C(row_base + i * r + q, col) += B(i, p);
        // -(E_{pq} A)_{i,j} = -delta_{i, p} A(q, j)
        for (int j = 0; j < r; ++j) C(row_base + p * r + j, col) -= A(q, j);
      }
    }
  }

  Mat N = nullspace_orthonormal(C, rel_tol);
  if (N.cols == 0) return Mat{};

  // Take first nonzero intertwiner X; by Schur's Lemma on *-irreps, X^T X = alpha * I_r
  Mat X(r, r, 0.0);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < r; ++j)
      X(i, j) = N(i * r + j, 0);

  double fn = X.frobenius_norm();
  if (fn < 1e-14) return Mat{};
  Mat W = mat_scale(X, std::sqrt(static_cast<double>(r)) / fn);

  // Verify exact orthogonality (fallback polar cleanup only if numerical drift > 1e-12)
  if (orthogonality_error(W) > 1e-10) {
    SvdResult svd = svd_one_sided_jacobi(W);
    W = matmul_nt(svd.U, svd.V);
  }
  return W;
}

// Pick unit vector in R^r orthogonal to existing columns of cols_so_far with maximum residual
inline std::vector<double> pick_orthogonal_unit_vec(int r, const std::vector<std::vector<double>>& basis) {
  std::vector<double> best(r, 0.0);
  double best_norm = -1.0;

  for (int e = 0; e < r; ++e) {
    std::vector<double> v(r, 0.0);
    v[e] = 1.0;
    // Two-pass Modified Gram-Schmidt for machine-precision orthogonality
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& b : basis) {
        double dot = 0.0;
        for (int i = 0; i < r; ++i) dot += b[i] * v[i];
        for (int i = 0; i < r; ++i) v[i] -= dot * b[i];
      }
    }
    double n2 = 0.0;
    for (double x : v) n2 += x * x;
    double nrm = std::sqrt(n2);
    if (nrm > best_norm) {
      best_norm = nrm;
      best = std::move(v);
    }
  }
  if (best_norm < 1e-12) {
    throw std::runtime_error("pick_orthogonal_unit_vec: no orthogonal direction left");
  }
  for (double& x : best) x /= best_norm;
  return best;
}

inline std::vector<double> mat_vec(const Mat& M, const std::vector<double>& v) {
  std::vector<double> out(M.rows, 0.0);
  for (int i = 0; i < M.rows; ++i) {
    double s = 0.0;
    for (int j = 0; j < M.cols; ++j) s += M(i, j) * v[j];
    out[i] = s;
  }
  return out;
}

// Build canonical orthogonal frame P in O(r) inside an irreducible block of type D in {R, C, H}.
// Stage 1.5 Butterfly Gauge Alignment: when mat_n >= 2, seed the Darboux/real basis from a
// non-scalar symmetric input generator A_i (e.g. e_a in Cl(3,0), s in R[D4]) so F automatically
// snaps to sparse {0, +-1/sqrt(k)} butterfly structure whenever the input basis admits sparsity!
inline Mat canonicalize_division_frame(DivAlg div_alg, int r,
                                       const std::vector<Mat>& comm_basis,
                                       const std::vector<Mat>& L_rep) {
  if (div_alg == DivAlg::R) {
    if (r >= 2) {
      // Look for a non-scalar symmetric generator S = (A_i + A_i^T)/2 to align the gauge cleanly
      for (const auto& A : L_rep) {
        Mat S = mat_add(A, A.transpose(), 0.5, 0.5);
        double tr_avg = S.trace() / static_cast<double>(r);
        Mat S0 = mat_add(S, Mat::eye(r), 1.0, -tr_avg);
        if (S0.frobenius_norm() > 1e-6) {
          SymEigen eig = jacobi_symmetric_eigen(S);
          return eig.V;
        }
      }
    }
    return Mat::eye(r);
  }

  // Extract orthonormal basis of skew-symmetric part of commutant: K = (Y - Y^T)/2
  std::vector<Mat> skews;
  for (const auto& Y : comm_basis) {
    Mat K = mat_add(Y, Y.transpose(), 0.5, -0.5);
    // Orthogonalize against previously found skews in Frobenius inner product
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& S : skews) {
        double dot = mat_dot(S, K) / static_cast<double>(r);
        K = mat_add(K, S, 1.0, -dot);
      }
    }
    double fn = K.frobenius_norm();
    if (fn > 1e-8) {
      // Scale so ||K||_F = sqrt(r), which implies K^2 = -I_r for unit imaginary in C or H
      skews.push_back(mat_scale(K, std::sqrt(static_cast<double>(r)) / fn));
    }
  }

  if (div_alg == DivAlg::C) {
    if (skews.size() != 1) {
      throw std::runtime_error("Expected 1D skew commutant for C-type block");
    }
    const Mat& J = skews[0];
    // Verify J^2 = -I_r
    Mat J2_plus_I = mat_add(matmul(J, J), Mat::eye(r), 1.0, 1.0);
    if (J2_plus_I.frobenius_norm() > 1e-8) {
      throw std::runtime_error("C-type skew commutant does not satisfy J^2 = -I");
    }

    const int n = r / 2;
    // Candidate seed vectors: prefer eigenvectors of a non-scalar symmetric generator A_i
    // (commutes with J => each eigenspace is J-invariant and gives sparse Pauli-like butterfly!)
    std::vector<std::vector<double>> cand_seeds;
    if (n >= 2) {
      for (const auto& A : L_rep) {
        Mat S = mat_add(A, A.transpose(), 0.5, 0.5);
        double tr_avg = S.trace() / static_cast<double>(r);
        Mat S0 = mat_add(S, Mat::eye(r), 1.0, -tr_avg);
        if (S0.frobenius_norm() > 1e-6) {
          SymEigen eig = jacobi_symmetric_eigen(S);
          for (int col = 0; col < r; ++col) {
            std::vector<double> v(r);
            for (int i = 0; i < r; ++i) v[i] = eig.V(i, col);
            cand_seeds.push_back(std::move(v));
          }
          break;
        }
      }
    }

    std::vector<std::vector<double>> us, vs, all_vecs;
    for (int p = 0; p < n; ++p) {
      std::vector<double> u;
      bool picked = false;
      double best_norm = -1.0;
      for (const auto& seed_v : cand_seeds) {
        std::vector<double> v = seed_v;
        for (int pass = 0; pass < 2; ++pass) {
          for (const auto& b : all_vecs) {
            double dot = 0.0;
            for (int i = 0; i < r; ++i) dot += b[i] * v[i];
            for (int i = 0; i < r; ++i) v[i] -= dot * b[i];
          }
        }
        double n2 = 0.0;
        for (double x : v) n2 += x * x;
        double nrm = std::sqrt(n2);
        if (nrm > 0.5 && nrm > best_norm) {
          best_norm = nrm;
          for (double& x : v) x /= nrm;
          u = std::move(v);
          picked = true;
          break;
        }
      }
      if (!picked) u = pick_orthogonal_unit_vec(r, all_vecs);
      auto v = mat_vec(J, u);
      us.push_back(u);
      vs.push_back(v);
      all_vecs.push_back(u);
      all_vecs.push_back(v);
    }
    // P = [u_0 .. u_{n-1}, v_0 .. v_{n-1}] => P^T J P = [0, -I_n; I_n, 0]
    Mat P(r, r, 0.0);
    for (int p = 0; p < n; ++p) {
      for (int i = 0; i < r; ++i) {
        P(i, p) = us[p][i];
        P(i, n + p) = vs[p][i];
      }
    }
    return P;
  }

  // DivAlg::H: 3D skew commutant isomorphic to Im(H^op)
  if (skews.size() != 3) {
    throw std::runtime_error("Expected 3D skew commutant for H-type block");
  }
  const Mat J1 = skews[0];
  const Mat J2 = skews[1];
  // For right-multiplication R_i, R_j, R_k on H: R_i R_j = -R_k  =>  J3 = -J1 * J2
  const Mat J3 = mat_scale(matmul(J1, J2), -1.0);

  // Verify quaternion relations J_a^2 = -I
  if (mat_add(matmul(J1, J1), Mat::eye(r), 1.0, 1.0).frobenius_norm() > 1e-8 ||
      mat_add(matmul(J2, J2), Mat::eye(r), 1.0, 1.0).frobenius_norm() > 1e-8 ||
      mat_add(matmul(J3, J3), Mat::eye(r), 1.0, 1.0).frobenius_norm() > 1e-8) {
    throw std::runtime_error("H-type skew commutant does not satisfy quaternion relations");
  }

  const int n = r / 4;
  std::vector<std::vector<double>> u0s, u1s, u2s, u3s, all_vecs;
  for (int p = 0; p < n; ++p) {
    auto u0 = pick_orthogonal_unit_vec(r, all_vecs);
    auto u1 = mat_vec(J1, u0);
    auto u2 = mat_vec(J2, u0);
    auto u3 = mat_vec(J3, u0);
    u0s.push_back(u0);
    u1s.push_back(u1);
    u2s.push_back(u2);
    u3s.push_back(u3);
    all_vecs.push_back(u0);
    all_vecs.push_back(u1);
    all_vecs.push_back(u2);
    all_vecs.push_back(u3);
  }
  // P = [u0..., u1..., u2..., u3...] puts all commuting L_i into exact left-quaternion M_n(H) form!
  Mat P(r, r, 0.0);
  for (int p = 0; p < n; ++p) {
    for (int i = 0; i < r; ++i) {
      P(i, 0 * n + p) = u0s[p][i];
      P(i, 1 * n + p) = u1s[p][i];
      P(i, 2 * n + p) = u2s[p][i];
      P(i, 3 * n + p) = u3s[p][i];
    }
  }
  return P;
}

// Verify that a real (r x r) matrix M has canonical M_n(D) block structure, return max residual
inline double check_canonical_div_structure(const Mat& M, DivAlg div_alg, int n) {
  if (div_alg == DivAlg::R) return 0.0;
  double err = 0.0;
  if (div_alg == DivAlg::C) {
    // M = [ Re, -Im; Im, Re ]
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        double re = M(i, j);
        double im = M(n + i, j);
        err = std::max(err, std::abs(M(i, n + j) - (-im)));
        err = std::max(err, std::abs(M(n + i, n + j) - re));
      }
    }
    return err;
  }
  // DivAlg::H: M = [ Q0, -Q1, -Q2, -Q3; Q1, Q0, -Q3, Q2; Q2, Q3, Q0, -Q1; Q3, -Q2, Q1, Q0 ]
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      double q0 = M(0 * n + i, j);
      double q1 = M(1 * n + i, j);
      double q2 = M(2 * n + i, j);
      double q3 = M(3 * n + i, j);
      // Col block 1: [-q1, q0, q3, -q2]
      err = std::max(err, std::abs(M(0 * n + i, 1 * n + j) - (-q1)));
      err = std::max(err, std::abs(M(1 * n + i, 1 * n + j) - ( q0)));
      err = std::max(err, std::abs(M(2 * n + i, 1 * n + j) - ( q3)));
      err = std::max(err, std::abs(M(3 * n + i, 1 * n + j) - (-q2)));
      // Col block 2: [-q2, -q3, q0, q1]
      err = std::max(err, std::abs(M(0 * n + i, 2 * n + j) - (-q2)));
      err = std::max(err, std::abs(M(1 * n + i, 2 * n + j) - (-q3)));
      err = std::max(err, std::abs(M(2 * n + i, 2 * n + j) - ( q0)));
      err = std::max(err, std::abs(M(3 * n + i, 2 * n + j) - ( q1)));
      // Col block 3: [-q3, q2, -q1, q0]
      err = std::max(err, std::abs(M(0 * n + i, 3 * n + j) - (-q3)));
      err = std::max(err, std::abs(M(1 * n + i, 3 * n + j) - ( q2)));
      err = std::max(err, std::abs(M(2 * n + i, 3 * n + j) - (-q1)));
      err = std::max(err, std::abs(M(3 * n + i, 3 * n + j) - ( q0)));
    }
  }
  return err;
}

// Multiply two elements in stacked unscaled Wedderburn space Phi(A) * Phi(B)
inline std::vector<double> wedderburn_block_mul(const std::vector<WedderburnBlock>& blocks,
                                                const std::vector<double>& a_hat,
                                                const std::vector<double>& b_hat) {
  int total_dim = 0;
  for (const auto& b : blocks) total_dim += b.param_dim;
  std::vector<double> c_hat(total_dim, 0.0);

  for (const auto& b : blocks) {
    const int n = b.mat_n;
    const int n2 = n * n;
    const int off = b.f_offset;

    if (b.div_alg == DivAlg::R) {
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
          double s = 0.0;
          for (int k = 0; k < n; ++k) s += a_hat[off + i * n + k] * b_hat[off + k * n + j];
          c_hat[off + i * n + j] = s;
        }
    } else if (b.div_alg == DivAlg::C) {
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
          double re = 0.0, im = 0.0;
          for (int k = 0; k < n; ++k) {
            double ar = a_hat[off + i * n + k], ai = a_hat[off + n2 + i * n + k];
            double br = b_hat[off + k * n + j], bi = b_hat[off + n2 + k * n + j];
            re += ar * br - ai * bi;
            im += ar * bi + ai * br;
          }
          c_hat[off + i * n + j] = re;
          c_hat[off + n2 + i * n + j] = im;
        }
    } else {  // DivAlg::H
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
          double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
          for (int k = 0; k < n; ++k) {
            double a0 = a_hat[off + 0 * n2 + i * n + k];
            double a1 = a_hat[off + 1 * n2 + i * n + k];
            double a2 = a_hat[off + 2 * n2 + i * n + k];
            double a3 = a_hat[off + 3 * n2 + i * n + k];
            double b0 = b_hat[off + 0 * n2 + k * n + j];
            double b1 = b_hat[off + 1 * n2 + k * n + j];
            double b2 = b_hat[off + 2 * n2 + k * n + j];
            double b3 = b_hat[off + 3 * n2 + k * n + j];
            c0 += a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3;
            c1 += a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2;
            c2 += a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1;
            c3 += a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0;
          }
          c_hat[off + 0 * n2 + i * n + j] = c0;
          c_hat[off + 1 * n2 + i * n + j] = c1;
          c_hat[off + 2 * n2 + i * n + j] = c2;
          c_hat[off + 3 * n2 + i * n + j] = c3;
        }
    }
  }
  return c_hat;
}

}  // namespace detail

// ============================================================================
// Main Entry Point: Maehara-Murota Orthogonal Wedderburn-Artin Decomposer
// ============================================================================
inline WedderburnDecomposition decompose_wedderburn_orthogonal(const AlgebraSpec& alg,
                                                               uint64_t seed = 0x20261227ULL) {
  AxiomReport ax = verify_axioms(alg);
  if (!ax.valid_star_algebra()) {
    throw std::runtime_error("Algebra '" + alg.name +
                             "' failed Stage 0 *-algebra axioms (assoc=" +
                             std::to_string(ax.assoc_max_err) + ", star=" +
                             std::to_string(ax.star_closure_err) + ")");
  }

  const int d = alg.dim;
  std::vector<Mat> Ls(d);
  for (int i = 0; i < d; ++i) Ls[i] = alg.left_matrix(i);

  Rng rng(seed);

  // Step 1: Recursively split R^d into mutually orthogonal irreducible invariant subspaces
  std::vector<Mat> pending;
  pending.push_back(Mat::eye(d));
  std::vector<Mat> irred_bases;

  while (!pending.empty()) {
    Mat U = std::move(pending.back());
    pending.pop_back();
    const int r = U.cols;

    std::vector<Mat> sub_L(d);
    for (int i = 0; i < d; ++i) sub_L[i] = matmul(matmul_tn(U, Ls[i]), U);

    auto sym_basis = detail::symmetric_commutant_basis(sub_L);
    if (sym_basis.size() <= 1) {
      // dim(S') == 1 => by Schur's Lemma, this subspace is provably irreducible!
      irred_bases.push_back(std::move(U));
      continue;
    }

    // Draw generic symmetric element S in S' and eigendecompose via cyclic Jacobi
    bool did_split = false;
    for (int attempt = 0; attempt < 16; ++attempt) {
      Mat S(r, r, 0.0);
      for (const auto& B : sym_basis) {
        double w = rng.normal();
        for (size_t t = 0; t < S.data.size(); ++t) S.data[t] += w * B.data[t];
      }
      SymEigen eig = jacobi_symmetric_eigen(S);
      double scale = std::max(1.0, S.frobenius_norm());
      double gap_tol = 1e-7 * scale;

      std::vector<std::pair<int, int>> clusters;
      int start = 0;
      for (int j = 1; j < r; ++j) {
        if (eig.evals[j] - eig.evals[j - 1] > gap_tol) {
          clusters.emplace_back(start, j);
          start = j;
        }
      }
      clusters.emplace_back(start, r);

      if (clusters.size() >= 2) {
        for (auto [c0, c1] : clusters) {
          Mat V_sub = eig.V.submatrix(0, c0, r, c1 - c0);
          pending.push_back(matmul(U, V_sub));
        }
        did_split = true;
        break;
      }
    }
    if (!did_split) {
      throw std::runtime_error("Failed to split reducible subspace in Maehara-Murota");
    }
  }

  // Step 2: Classify each irreducible subspace by Schur's Lemma (full commutant dim in {1,2,4})
  struct IrredInfo {
    Mat U;
    int real_dim = 0;
    DivAlg div_alg = DivAlg::R;
    std::vector<Mat> L_sub;
    std::vector<Mat> comm_basis;
  };

  std::vector<IrredInfo> irreps;
  irreps.reserve(irred_bases.size());
  for (auto& U : irred_bases) {
    IrredInfo info;
    info.real_dim = U.cols;
    info.L_sub.resize(d);
    for (int i = 0; i < d; ++i) info.L_sub[i] = matmul(matmul_tn(U, Ls[i]), U);
    info.comm_basis = detail::full_commutant_basis(info.L_sub);
    int cdim = static_cast<int>(info.comm_basis.size());
    if (cdim == 1) info.div_alg = DivAlg::R;
    else if (cdim == 2) info.div_alg = DivAlg::C;
    else if (cdim == 4) info.div_alg = DivAlg::H;
    else {
      throw std::runtime_error("Unexpected full commutant dim " + std::to_string(cdim) +
                               " on irreducible block");
    }
    info.U = std::move(U);
    irreps.push_back(std::move(info));
  }

  // Step 3: Group isomorphic irreps via orthogonal intertwining maps W in O(r)
  struct IsoGroup {
    DivAlg div_alg = DivAlg::R;
    int real_dim = 0;
    std::vector<Mat> Us;  // aligned orthonormal bases for each isomorphic copy
    std::vector<Mat> L_rep;
    std::vector<Mat> comm_basis;
  };

  std::vector<IsoGroup> groups;
  for (auto& ir : irreps) {
    bool matched = false;
    for (auto& g : groups) {
      if (g.real_dim != ir.real_dim || g.div_alg != ir.div_alg) continue;
      Mat W = detail::find_orthogonal_intertwiner(g.L_rep, ir.L_sub);
      if (W.rows > 0) {
        // Align copy: U_new = U * W => U_new^T L_i U_new = W^T L_sub W == L_rep!
        g.Us.push_back(matmul(ir.U, W));
        matched = true;
        break;
      }
    }
    if (!matched) {
      IsoGroup g;
      g.div_alg = ir.div_alg;
      g.real_dim = ir.real_dim;
      g.Us.push_back(std::move(ir.U));
      g.L_rep = std::move(ir.L_sub);
      g.comm_basis = std::move(ir.comm_basis);
      groups.push_back(std::move(g));
    }
  }

  // Sort groups deterministically by (real_dim, delta, multiplicity) so output is clean & stable
  std::sort(groups.begin(), groups.end(), [](const IsoGroup& a, const IsoGroup& b) {
    if (a.real_dim != b.real_dim) return a.real_dim < b.real_dim;
    if (static_cast<int>(a.div_alg) != static_cast<int>(b.div_alg))
      return static_cast<int>(a.div_alg) < static_cast<int>(b.div_alg);
    return a.Us.size() < b.Us.size();
  });

  // Step 4: Canonicalize internal C/H frame inside each group & assemble Q in O(d)
  WedderburnDecomposition dec;
  dec.algebra_name = alg.name;
  dec.dim = d;
  dec.Q = Mat(d, d, 0.0);

  int q_col = 0;
  int f_row = 0;
  for (auto& g : groups) {
    // General canonical-frame preservation: if the restricted generators L_rep[i] ALREADY satisfy
    // exact canonical M_n(D) block structure (e.g., canonical C or H basis), keep P = I_r so
    // downstream codegen preserves exact {0, +-1} sparsity without arbitrary SO(2)/SO(3) gauge drift.
    const int delta_g = static_cast<int>(g.div_alg);
    const int mat_n_g = g.real_dim / delta_g;
    double pre_struct_err = 0.0;
    for (int i = 0; i < d; ++i) {
      pre_struct_err = std::max(pre_struct_err,
                                detail::check_canonical_div_structure(g.L_rep[i], g.div_alg, mat_n_g));
    }
    Mat P = (pre_struct_err < 1e-12)
                ? Mat::eye(g.real_dim)
                : detail::canonicalize_division_frame(g.div_alg, g.real_dim, g.comm_basis, g.L_rep);

    WedderburnBlock blk;
    blk.div_alg = g.div_alg;
    blk.delta = static_cast<int>(g.div_alg);
    blk.real_dim = g.real_dim;
    blk.mat_n = g.real_dim / blk.delta;
    blk.multiplicity = static_cast<int>(g.Us.size());
    blk.q_offset = q_col;
    blk.f_offset = f_row;
    blk.param_dim = blk.delta * blk.mat_n * blk.mat_n;

    // Apply P to ALL aligned copies so they remain identical AND in canonical M_n(D) form
    for (auto& U_copy : g.Us) {
      Mat U_canon = matmul(U_copy, P);
      dec.Q.set_submatrix(0, q_col, U_canon);
      q_col += blk.real_dim;
    }

    // Store canonical L_hat[i] from the first copy
    Mat U0 = dec.Q.submatrix(0, blk.q_offset, d, blk.real_dim);
    blk.L_hat.resize(d);
    for (int i = 0; i < d; ++i) {
      blk.L_hat[i] = matmul(matmul_tn(U0, Ls[i]), U0);
    }

    // Compute exact O(d)-invariant block scale alpha_lambda = sqrt(||Phi_lambda||_F^2 / param_dim).
    // Equals sqrt(d / (multiplicity * delta)) for trace-isometric algebras (C, H, Cl(p,q), R[G])
    // AND stays exact (F^T F = I, kappa_2 = 1) for non-uniform direct sums like R + C + H!
    double phi_sq = 0.0;
    const int n = blk.mat_n;
    for (int i = 0; i < d; ++i) {
      const Mat& M = blk.L_hat[i];
      for (int c = 0; c < blk.delta; ++c)
        for (int p = 0; p < n; ++p)
          for (int q = 0; q < n; ++q) {
            double val = M(c * n + p, q);
            phi_sq += val * val;
          }
    }
    blk.scale_alpha = std::sqrt(phi_sq / static_cast<double>(blk.param_dim));

    f_row += blk.param_dim;
    dec.blocks.push_back(std::move(blk));
  }

  if (q_col != d || f_row != d) {
    throw std::runtime_error("Wedderburn dimension mismatch: q_col=" + std::to_string(q_col) +
                             ", f_row=" + std::to_string(f_row) + ", d=" + std::to_string(d));
  }

  // Step 5: Build exact algebra isomorphism Phi and orthogonal transform F in O(d)
  dec.Phi = Mat(d, d, 0.0);
  dec.F = Mat(d, d, 0.0);
  dec.Phi_inv = Mat(d, d, 0.0);

  for (const auto& blk : dec.blocks) {
    const int n = blk.mat_n;
    const int n2 = n * n;
    for (int i = 0; i < d; ++i) {
      const Mat& M = blk.L_hat[i];
      for (int c = 0; c < blk.delta; ++c) {
        for (int p = 0; p < n; ++p) {
          for (int q = 0; q < n; ++q) {
            int row = blk.f_offset + c * n2 + p * n + q;
            double val = M(c * n + p, q);
            dec.Phi(row, i) = val;
            dec.F(row, i) = val / blk.scale_alpha;
          }
        }
      }
    }
  }

  // Because F in O(d), Phi_inv = F^T * diag(1 / alpha_lambda)
  for (const auto& blk : dec.blocks) {
    for (int r = blk.f_offset; r < blk.f_offset + blk.param_dim; ++r) {
      for (int i = 0; i < d; ++i) {
        dec.Phi_inv(i, r) = dec.F(r, i) / blk.scale_alpha;
      }
    }
  }

  // Step 6: Self-verify ALL invariants!
  dec.q_orth_err = orthogonality_error(dec.Q);
  dec.f_orth_err = orthogonality_error(dec.F);
  dec.f_cond2 = condition_number_2(dec.F);

  dec.off_block_err = 0.0;
  dec.copy_mismatch_err = 0.0;
  dec.div_struct_err = 0.0;

  for (int i = 0; i < d; ++i) {
    Mat B = matmul(matmul_tn(dec.Q, Ls[i]), dec.Q);
    Mat B_masked = B;

    for (const auto& blk : dec.blocks) {
      for (int m = 0; m < blk.multiplicity; ++m) {
        int r0 = blk.q_offset + m * blk.real_dim;
        Mat sub = B.submatrix(r0, r0, blk.real_dim, blk.real_dim);
        dec.copy_mismatch_err = std::max(dec.copy_mismatch_err,
                                         mat_frobenius_diff(sub, blk.L_hat[i]));
        dec.div_struct_err = std::max(dec.div_struct_err,
                                      detail::check_canonical_div_structure(sub, blk.div_alg, blk.mat_n));
        // Zero out diagonal block in B_masked to measure pure off-block leakage
        for (int a = 0; a < blk.real_dim; ++a)
          for (int b = 0; b < blk.real_dim; ++b)
            B_masked(r0 + a, r0 + b) = 0.0;
      }
    }
    dec.off_block_err = std::max(dec.off_block_err, B_masked.frobenius_norm());
  }

  // Verify algebra homomorphism: Phi(e_i * e_j) == Phi(e_i) * Phi(e_j) for all i, j
  dec.iso_hom_err = 0.0;
  for (int i = 0; i < d; ++i) {
    std::vector<double> phi_i(d);
    for (int r = 0; r < d; ++r) phi_i[r] = dec.Phi(r, i);
    for (int j = 0; j < d; ++j) {
      std::vector<double> phi_j(d);
      for (int r = 0; r < d; ++r) phi_j[r] = dec.Phi(r, j);

      std::vector<double> prod_hat = detail::wedderburn_block_mul(dec.blocks, phi_i, phi_j);
      // Compare against Phi(e_i * e_j)
      for (int r = 0; r < d; ++r) {
        double lhs = 0.0;
        for (int k = 0; k < d; ++k) lhs += dec.Phi(r, k) * alg.at(i, j, k);
        dec.iso_hom_err = std::max(dec.iso_hom_err, std::abs(lhs - prod_hat[r]));
      }
    }
  }

  return dec;
}

}  // namespace wb
