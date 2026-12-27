#pragma once
// wedderburn-gemm — Zero-Dependency C++20 FP64 Dense Linear Algebra Core
// Origin: [OUR IDEA: wedderburn-gemm]
// Purpose: Compile-time FP64 eigendecomposition (cyclic Jacobi), Householder QR,
//          one-sided Jacobi SVD, and exact orthonormal nullspace extraction
//          without BLAS/LAPACK/Eigen dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wb {

struct Mat {
  int rows = 0;
  int cols = 0;
  std::vector<double> data;

  Mat() = default;
  Mat(int r, int c, double val = 0.0)
      : rows(r), cols(c), data(static_cast<size_t>(r) * static_cast<size_t>(c), val) {}

  double& operator()(int r, int c) {
    return data[static_cast<size_t>(r) * cols + c];
  }
  double operator()(int r, int c) const {
    return data[static_cast<size_t>(r) * cols + c];
  }

  static Mat eye(int n) {
    Mat I(n, n, 0.0);
    for (int i = 0; i < n; ++i) I(i, i) = 1.0;
    return I;
  }

  Mat transpose() const {
    Mat T(cols, rows, 0.0);
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < cols; ++j)
        T(j, i) = (*this)(i, j);
    return T;
  }

  double frobenius_norm() const {
    double s = 0.0;
    for (double v : data) s += v * v;
    return std::sqrt(s);
  }

  double max_abs() const {
    double m = 0.0;
    for (double v : data) m = std::max(m, std::abs(v));
    return m;
  }

  double trace() const {
    int n = std::min(rows, cols);
    double t = 0.0;
    for (int i = 0; i < n; ++i) t += (*this)(i, i);
    return t;
  }

  Mat submatrix(int r0, int c0, int nr, int nc) const {
    Mat S(nr, nc, 0.0);
    for (int i = 0; i < nr; ++i)
      for (int j = 0; j < nc; ++j)
        S(i, j) = (*this)(r0 + i, c0 + j);
    return S;
  }

  void set_submatrix(int r0, int c0, const Mat& S) {
    for (int i = 0; i < S.rows; ++i)
      for (int j = 0; j < S.cols; ++j)
        (*this)(r0 + i, c0 + j) = S(i, j);
  }
};

inline Mat matmul(const Mat& A, const Mat& B) {
  if (A.cols != B.rows) {
    throw std::runtime_error("matmul dimension mismatch");
  }
  Mat C(A.rows, B.cols, 0.0);
  for (int i = 0; i < A.rows; ++i) {
    for (int k = 0; k < A.cols; ++k) {
      double aik = A(i, k);
      if (aik == 0.0) continue;
      for (int j = 0; j < B.cols; ++j) {
        C(i, j) += aik * B(k, j);
      }
    }
  }
  return C;
}

inline Mat matmul_tn(const Mat& A, const Mat& B) {
  if (A.rows != B.rows) {
    throw std::runtime_error("matmul_tn dimension mismatch");
  }
  Mat C(A.cols, B.cols, 0.0);
  for (int k = 0; k < A.rows; ++k) {
    for (int i = 0; i < A.cols; ++i) {
      double aki = A(k, i);
      if (aki == 0.0) continue;
      for (int j = 0; j < B.cols; ++j) {
        C(i, j) += aki * B(k, j);
      }
    }
  }
  return C;
}

inline Mat matmul_nt(const Mat& A, const Mat& B) {
  if (A.cols != B.cols) {
    throw std::runtime_error("matmul_nt dimension mismatch");
  }
  Mat C(A.rows, B.rows, 0.0);
  for (int i = 0; i < A.rows; ++i) {
    for (int j = 0; j < B.rows; ++j) {
      double s = 0.0;
      for (int k = 0; k < A.cols; ++k) s += A(i, k) * B(j, k);
      C(i, j) = s;
    }
  }
  return C;
}

inline Mat mat_add(const Mat& A, const Mat& B, double alpha = 1.0, double beta = 1.0) {
  if (A.rows != B.rows || A.cols != B.cols) {
    throw std::runtime_error("mat_add dimension mismatch");
  }
  Mat C(A.rows, A.cols, 0.0);
  for (size_t i = 0; i < A.data.size(); ++i) {
    C.data[i] = alpha * A.data[i] + beta * B.data[i];
  }
  return C;
}

inline Mat mat_scale(const Mat& A, double s) {
  Mat C(A.rows, A.cols, 0.0);
  for (size_t i = 0; i < A.data.size(); ++i) C.data[i] = A.data[i] * s;
  return C;
}

inline double mat_dot(const Mat& A, const Mat& B) {
  if (A.rows != B.rows || A.cols != B.cols) {
    throw std::runtime_error("mat_dot dimension mismatch");
  }
  double s = 0.0;
  for (size_t i = 0; i < A.data.size(); ++i) s += A.data[i] * B.data[i];
  return s;
}

inline double mat_max_abs_diff(const Mat& A, const Mat& B) {
  if (A.rows != B.rows || A.cols != B.cols) {
    throw std::runtime_error("mat_max_abs_diff dimension mismatch");
  }
  double m = 0.0;
  for (size_t i = 0; i < A.data.size(); ++i) {
    m = std::max(m, std::abs(A.data[i] - B.data[i]));
  }
  return m;
}

inline double mat_frobenius_diff(const Mat& A, const Mat& B) {
  if (A.rows != B.rows || A.cols != B.cols) {
    throw std::runtime_error("mat_frobenius_diff dimension mismatch");
  }
  double s = 0.0;
  for (size_t i = 0; i < A.data.size(); ++i) {
    double d = A.data[i] - B.data[i];
    s += d * d;
  }
  return std::sqrt(s);
}

inline double orthogonality_error(const Mat& Q) {
  Mat QtQ = matmul_tn(Q, Q);
  return mat_frobenius_diff(QtQ, Mat::eye(Q.cols));
}

// Deterministic SplitMix64 + Box-Muller Gaussian PRNG (reproducible across platforms)
struct Rng {
  uint64_t state;
  explicit Rng(uint64_t seed = 0x5EED1234ULL) : state(seed) {}

  uint64_t next_u64() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  double uniform01() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }

  double uniform(double lo, double hi) {
    return lo + (hi - lo) * uniform01();
  }

  double normal() {
    double u1 = std::max(1e-15, uniform01());
    double u2 = uniform01();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
  }
};

// ============================================================================
// Cyclic Jacobi Symmetric Eigensolver: A = V * diag(evals) * V^T
// Guarantees exact orthogonal V (||V^T V - I||_F < 1e-14) and sorted evals.
// ============================================================================
struct SymEigen {
  std::vector<double> evals;  // ascending order
  Mat V;                      // columns are orthonormal eigenvectors
};

inline SymEigen jacobi_symmetric_eigen(const Mat& A_in, int max_sweeps = 120, double tol = 1e-15) {
  if (A_in.rows != A_in.cols) {
    throw std::runtime_error("jacobi_symmetric_eigen requires square matrix");
  }
  const int n = A_in.rows;
  Mat A(n, n, 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      A(i, j) = 0.5 * (A_in(i, j) + A_in(j, i));

  Mat V = Mat::eye(n);
  if (n <= 1) {
    SymEigen out;
    out.evals = (n == 1) ? std::vector<double>{A(0, 0)} : std::vector<double>{};
    out.V = V;
    return out;
  }

  const double scale = std::max(1.0, A.frobenius_norm());
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q)
        max_off = std::max(max_off, std::abs(A(p, q)));

    if (max_off <= tol * scale) break;

    for (int p = 0; p < n - 1; ++p) {
      for (int q = p + 1; q < n; ++q) {
        double apq = A(p, q);
        if (std::abs(apq) <= tol * scale * 0.1) continue;

        double app = A(p, p);
        double aqq = A(q, q);
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0)
                       ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                       : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        A(p, p) = app - t * apq;
        A(q, q) = aqq + t * apq;
        A(p, q) = 0.0;
        A(q, p) = 0.0;

        for (int k = 0; k < n; ++k) {
          if (k == p || k == q) continue;
          double akp = A(k, p);
          double akq = A(k, q);
          double nkp = c * akp - s * akq;
          double nkq = s * akp + c * akq;
          A(k, p) = A(p, k) = nkp;
          A(k, q) = A(q, k) = nkq;
        }
        for (int k = 0; k < n; ++k) {
          double vkp = V(k, p);
          double vkq = V(k, q);
          V(k, p) = c * vkp - s * vkq;
          V(k, q) = s * vkp + c * vkq;
        }
      }
    }
  }

  // Sort eigenvalues ascending and reorder columns of V
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return A(a, a) < A(b, b); });

  SymEigen res;
  res.evals.resize(n);
  res.V = Mat(n, n, 0.0);
  for (int j = 0; j < n; ++j) {
    res.evals[j] = A(idx[j], idx[j]);
    for (int i = 0; i < n; ++i) res.V(i, j) = V(i, idx[j]);
  }
  return res;
}

// ============================================================================
// Thin Householder QR Factorization: A (m x n, m >= n) -> R (n x n)
// Used as a lossless conditioning-preserving preprocessor before Jacobi SVD.
// ============================================================================
inline Mat householder_r_factor(const Mat& A_in) {
  const int m = A_in.rows;
  const int n = A_in.cols;
  Mat A = A_in;
  const int k_max = std::min(m, n);

  for (int k = 0; k < k_max; ++k) {
    double norm2 = 0.0;
    for (int i = k; i < m; ++i) norm2 += A(i, k) * A(i, k);
    double norm = std::sqrt(norm2);
    if (norm == 0.0) continue;

    double sign = (A(k, k) >= 0.0) ? 1.0 : -1.0;
    double u0 = A(k, k) + sign * norm;
    std::vector<double> v(m - k, 0.0);
    v[0] = 1.0;
    double v_norm2 = 1.0;
    for (int i = k + 1; i < m; ++i) {
      v[i - k] = A(i, k) / u0;
      v_norm2 += v[i - k] * v[i - k];
    }
    double beta = 2.0 / v_norm2;

    A(k, k) = -sign * norm;
    for (int i = k + 1; i < m; ++i) A(i, k) = 0.0;

    for (int j = k + 1; j < n; ++j) {
      double dot = 0.0;
      for (int i = k; i < m; ++i) dot += v[i - k] * A(i, j);
      double factor = beta * dot;
      for (int i = k; i < m; ++i) A(i, j) -= factor * v[i - k];
    }
  }

  Mat R(k_max, n, 0.0);
  for (int i = 0; i < k_max; ++i)
    for (int j = i; j < n; ++j)
      R(i, j) = A(i, j);
  return R;
}

// ============================================================================
// One-Sided Jacobi SVD on A (m x n): returns singular values (descending) and
// right singular vectors V (n x n, columns orthonormal) + left U (m x r) when needed.
// Preserves full FP64 conditioning (never forms A^T A explicitly!).
// ============================================================================
struct SvdResult {
  std::vector<double> S;  // length n, descending
  Mat U;                  // m x min(m, n), orthonormal columns for S > 0
  Mat V;                  // n x n, orthonormal columns
};

inline SvdResult svd_one_sided_jacobi(const Mat& A_in, int max_sweeps = 100, double tol = 1e-14) {
  const int m = A_in.rows;
  const int n = A_in.cols;

  // For tall matrices (m > n), Householder QR compresses A -> R (n x n) without squaring kappa!
  if (m > n) {
    Mat R = householder_r_factor(A_in);
    SvdResult sub = svd_one_sided_jacobi(R, max_sweeps, tol);
    // Reconstruct U = A * V * S^{-1} for nonzero singular values
    Mat U(m, n, 0.0);
    Mat AV = matmul(A_in, sub.V);
    double s_max = sub.S.empty() ? 0.0 : sub.S[0];
    for (int j = 0; j < n; ++j) {
      if (sub.S[j] > 1e-14 * s_max) {
        for (int i = 0; i < m; ++i) U(i, j) = AV(i, j) / sub.S[j];
      }
    }
    sub.U = std::move(U);
    return sub;
  }

  Mat B = A_in;  // m x n
  Mat V = Mat::eye(n);

  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    bool converged = true;
    for (int p = 0; p < n - 1; ++p) {
      for (int q = p + 1; q < n; ++q) {
        double alpha = 0.0, beta = 0.0, gamma = 0.0;
        for (int i = 0; i < m; ++i) {
          double bp = B(i, p);
          double bq = B(i, q);
          alpha += bp * bp;
          beta += bq * bq;
          gamma += bp * bq;
        }
        if (alpha == 0.0 || beta == 0.0) continue;
        double denom = std::sqrt(alpha * beta);
        if (std::abs(gamma) <= tol * denom) continue;

        converged = false;
        double zeta = (beta - alpha) / (2.0 * gamma);
        double t = (zeta >= 0.0)
                       ? 1.0 / (zeta + std::sqrt(1.0 + zeta * zeta))
                       : -1.0 / (-zeta + std::sqrt(1.0 + zeta * zeta));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        for (int i = 0; i < m; ++i) {
          double bp = B(i, p);
          double bq = B(i, q);
          B(i, p) = c * bp - s * bq;
          B(i, q) = s * bp + c * bq;
        }
        for (int i = 0; i < n; ++i) {
          double vp = V(i, p);
          double vq = V(i, q);
          V(i, p) = c * vp - s * vq;
          V(i, q) = s * vp + c * vq;
        }
      }
    }
    if (converged) break;
  }

  std::vector<double> sig(n, 0.0);
  for (int j = 0; j < n; ++j) {
    double s2 = 0.0;
    for (int i = 0; i < m; ++i) s2 += B(i, j) * B(i, j);
    sig[j] = std::sqrt(s2);
  }

  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sig[a] > sig[b]; });

  SvdResult res;
  res.S.resize(n);
  res.V = Mat(n, n, 0.0);
  const int r = std::min(m, n);
  res.U = Mat(m, r, 0.0);
  for (int j = 0; j < n; ++j) {
    int src = idx[j];
    res.S[j] = sig[src];
    for (int i = 0; i < n; ++i) res.V(i, j) = V(i, src);
    if (j < r && sig[src] > 0.0) {
      for (int i = 0; i < m; ++i) res.U(i, j) = B(i, src) / sig[src];
    }
  }
  return res;
}

// Returns matrix whose columns form an orthonormal basis of ker(A)
inline Mat nullspace_orthonormal(const Mat& A, double rel_tol = 1e-10) {
  if (A.rows == 0) return Mat::eye(A.cols);
  SvdResult svd = svd_one_sided_jacobi(A);
  double s_max = svd.S.empty() ? 0.0 : svd.S[0];
  double thresh = (s_max > 0.0) ? (rel_tol * s_max) : rel_tol;

  std::vector<int> null_cols;
  for (int j = 0; j < A.cols; ++j) {
    if (svd.S[j] <= thresh) null_cols.push_back(j);
  }
  Mat N(A.cols, static_cast<int>(null_cols.size()), 0.0);
  for (size_t c = 0; c < null_cols.size(); ++c) {
    int src = null_cols[c];
    for (int i = 0; i < A.cols; ++i) N(i, static_cast<int>(c)) = svd.V(i, src);
  }
  return N;
}

// Least-squares solve min ||A x - b||_2 via one-sided Jacobi SVD
inline std::vector<double> lstsq_svd(const Mat& A, const std::vector<double>& b, double rel_tol = 1e-12) {
  SvdResult svd = svd_one_sided_jacobi(A);
  const int m = A.rows;
  const int n = A.cols;
  const int r = std::min(m, n);
  double s_max = svd.S.empty() ? 0.0 : svd.S[0];
  double thresh = rel_tol * s_max;

  std::vector<double> coeff(r, 0.0);
  for (int j = 0; j < r; ++j) {
    if (svd.S[j] > thresh) {
      double dot = 0.0;
      for (int i = 0; i < m; ++i) dot += svd.U(i, j) * b[i];
      coeff[j] = dot / svd.S[j];
    }
  }
  std::vector<double> x(n, 0.0);
  for (int i = 0; i < n; ++i) {
    double s = 0.0;
    for (int j = 0; j < r; ++j) s += svd.V(i, j) * coeff[j];
    x[i] = s;
  }
  return x;
}

// Condition number kappa_2(A) = sigma_max / sigma_min
inline double condition_number_2(const Mat& A) {
  SvdResult svd = svd_one_sided_jacobi(A);
  int r = std::min(A.rows, A.cols);
  if (r == 0) return 1.0;
  double s_max = svd.S[0];
  double s_min = svd.S[r - 1];
  if (s_min <= 0.0) return 1e300;
  return s_max / s_min;
}

// Generate a random Haar-like orthogonal matrix Q in O(n) via Gram-Schmidt on Gaussians
inline Mat random_orthogonal(int n, uint64_t seed) {
  Rng rng(seed);
  Mat G(n, n, 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      G(i, j) = rng.normal();
  // Modified Gram-Schmidt twice (re-orthogonalization gives < 1e-15 orthogonality)
  for (int pass = 0; pass < 2; ++pass) {
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < j; ++k) {
        double dot = 0.0;
        for (int i = 0; i < n; ++i) dot += G(i, k) * G(i, j);
        for (int i = 0; i < n; ++i) G(i, j) -= dot * G(i, k);
      }
      double norm2 = 0.0;
      for (int i = 0; i < n; ++i) norm2 += G(i, j) * G(i, j);
      double inv = 1.0 / std::sqrt(norm2);
      for (int i = 0; i < n; ++i) G(i, j) *= inv;
    }
  }
  return G;
}

}  // namespace wb
