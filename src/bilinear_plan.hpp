#pragma once
// wedderburn-gemm — Stages 2 & 3: Bilinear (U, V, W) Lowering & Cyclic-Transpose Adjoints
// Origin: [THIRD-PARTY -> ADAPTED: wedderburn-gemm]
// References:
//   - Van Zee & Smith (2017) / Higham (1992): Stable 4M/16M vs min_mul 3M
//   - Howell & Lafon (1975) / de Groote (1975): Exact non-commutative rank R(H) = 8
//   - Burgisser, Clausen & Shokrollahi (1997, Ch. 14): Bilinear cyclic transpose duality
//
// Memory layout (Contract C3): Component-Major SoA Planes [d][R * C],
//   offset(c, i, j) = c * (R * C) + i * C + j.

#include "algebra_spec.hpp"
#include "maehara_murota.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {

enum class LoweringMode {
  STABLE,   // Higham-safe: 1M (R), 4M (C), 16M (H)
  MIN_MUL   // Minimum non-commutative bilinear rank: 1M (R), 3M (C), Howell-Lafon 8M (H)
};

inline std::string lowering_mode_name(LoweringMode m) {
  return (m == LoweringMode::STABLE) ? "STABLE" : "MIN_MUL";
}

// Bilinear tensor factorization: T_{i, j, k} = sum_{r=0}^{R-1} U(r, i) * V(r, j) * W(r, k)
struct BilinearPlan {
  std::string algebra_name;
  LoweringMode mode = LoweringMode::STABLE;
  int dim = 0;
  int rank = 0;
  Mat U;  // rank x dim
  Mat V;  // rank x dim
  Mat W;  // rank x dim
  double tensor_max_err = 0.0;
};

namespace detail {

struct LeafScheme {
  int delta = 1;
  int rank = 1;
  Mat U;  // rank x delta
  Mat V;  // rank x delta
  Mat W;  // rank x delta
};

inline LeafScheme make_leaf_scheme(DivAlg div_alg, LoweringMode mode) {
  LeafScheme s;
  s.delta = static_cast<int>(div_alg);

  if (div_alg == DivAlg::R) {
    s.rank = 1;
    s.U = Mat(1, 1, 1.0);
    s.V = Mat(1, 1, 1.0);
    s.W = Mat(1, 1, 1.0);
    return s;
  }

  if (div_alg == DivAlg::C) {
    if (mode == LoweringMode::STABLE) {
      // 4M Higham-safe complex multiplication
      s.rank = 4;
      s.U = Mat(4, 2, 0.0);
      s.V = Mat(4, 2, 0.0);
      s.W = Mat(4, 2, 0.0);
      // r=0: a0*b0 -> +c0
      s.U(0, 0) = 1.0; s.V(0, 0) = 1.0; s.W(0, 0) =  1.0;
      // r=1: a1*b1 -> -c0
      s.U(1, 1) = 1.0; s.V(1, 1) = 1.0; s.W(1, 0) = -1.0;
      // r=2: a0*b1 -> +c1
      s.U(2, 0) = 1.0; s.V(2, 1) = 1.0; s.W(2, 1) =  1.0;
      // r=3: a1*b0 -> +c1
      s.U(3, 1) = 1.0; s.V(3, 0) = 1.0; s.W(3, 1) =  1.0;
    } else {
      // 3M Karatsuba / Gauss complex multiplication (rank 3)
      s.rank = 3;
      s.U = Mat(3, 2, 0.0);
      s.V = Mat(3, 2, 0.0);
      s.W = Mat(3, 2, 0.0);
      // r=0: a0*b0 -> +c0 - c1
      s.U(0, 0) = 1.0; s.V(0, 0) = 1.0; s.W(0, 0) =  1.0; s.W(0, 1) = -1.0;
      // r=1: a1*b1 -> -c0 - c1
      s.U(1, 1) = 1.0; s.V(1, 1) = 1.0; s.W(1, 0) = -1.0; s.W(1, 1) = -1.0;
      // r=2: (a0+a1)*(b0+b1) -> +c1
      s.U(2, 0) = 1.0; s.U(2, 1) = 1.0;
      s.V(2, 0) = 1.0; s.V(2, 1) = 1.0;
      s.W(2, 1) = 1.0;
    }
    return s;
  }

  // DivAlg::H
  if (mode == LoweringMode::STABLE) {
    // 16M Higham-safe quaternion multiplication
    AlgebraSpec H = make_quaternion();
    s.rank = 16;
    s.U = Mat(16, 4, 0.0);
    s.V = Mat(16, 4, 0.0);
    s.W = Mat(16, 4, 0.0);
    int r = 0;
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        s.U(r, i) = 1.0;
        s.V(r, j) = 1.0;
        for (int k = 0; k < 4; ++k) s.W(r, k) = H.at(i, j, k);
        ++r;
      }
    }
    return s;
  }

  // Howell & Lafon (1975) / de Groote (1975): Exact non-commutative rank R(H) = 8
  // All U, V entries in {0, +-1}; all W entries in {0, +-1, +-0.5} (exact binary dyadics!)
  s.rank = 8;
  s.U = Mat(8, 4, 0.0);
  s.V = Mat(8, 4, 0.0);
  s.W = Mat(8, 4, 0.0);

  // Q0 = (a0 + a1)(b0 + b1)
  s.U(0, 0) =  1.0; s.U(0, 1) =  1.0;
  s.V(0, 0) =  1.0; s.V(0, 1) =  1.0;
  s.W(0, 1) =  1.0;

  // Q1 = (a3 - a2)(b2 - b3)
  s.U(1, 2) = -1.0; s.U(1, 3) =  1.0;
  s.V(1, 2) =  1.0; s.V(1, 3) = -1.0;
  s.W(1, 0) =  1.0;

  // Q2 = (a1 - a0)(b2 + b3)
  s.U(2, 0) = -1.0; s.U(2, 1) =  1.0;
  s.V(2, 2) =  1.0; s.V(2, 3) =  1.0;
  s.W(2, 2) = -1.0;

  // Q3 = (a2 + a3)(b1 - b0)
  s.U(3, 2) =  1.0; s.U(3, 3) =  1.0;
  s.V(3, 0) = -1.0; s.V(3, 1) =  1.0;
  s.W(3, 3) = -1.0;

  // Q4 = (a1 + a3)(b1 + b2)
  s.U(4, 1) =  1.0; s.U(4, 3) =  1.0;
  s.V(4, 1) =  1.0; s.V(4, 2) =  1.0;
  s.W(4, 0) = -0.5; s.W(4, 1) = -0.5; s.W(4, 2) =  0.5; s.W(4, 3) =  0.5;

  // Q5 = (a1 - a3)(b1 - b2)
  s.U(5, 1) =  1.0; s.U(5, 3) = -1.0;
  s.V(5, 1) =  1.0; s.V(5, 2) = -1.0;
  s.W(5, 0) = -0.5; s.W(5, 1) = -0.5; s.W(5, 2) = -0.5; s.W(5, 3) = -0.5;

  // Q6 = (a0 + a2)(b0 - b3)
  s.U(6, 0) =  1.0; s.U(6, 2) =  1.0;
  s.V(6, 0) =  1.0; s.V(6, 3) = -1.0;
  s.W(6, 0) =  0.5; s.W(6, 1) = -0.5; s.W(6, 2) =  0.5; s.W(6, 3) = -0.5;

  // Q7 = (a0 - a2)(b0 + b3)
  s.U(7, 0) =  1.0; s.U(7, 2) = -1.0;
  s.V(7, 0) =  1.0; s.V(7, 3) =  1.0;
  s.W(7, 0) =  0.5; s.W(7, 1) = -0.5; s.W(7, 2) = -0.5; s.W(7, 3) =  0.5;

  return s;
}

}  // namespace detail

// Compile a WedderburnDecomposition into an exact bilinear (U, V, W) plan and verify against T_{ijk}
inline BilinearPlan compile_bilinear_plan(const AlgebraSpec& alg,
                                          const WedderburnDecomposition& dec,
                                          LoweringMode mode) {
  const int d = alg.dim;
  int total_rank = 0;
  for (const auto& blk : dec.blocks) {
    auto leaf = detail::make_leaf_scheme(blk.div_alg, mode);
    total_rank += blk.mat_n * blk.mat_n * blk.mat_n * leaf.rank;
  }

  BilinearPlan plan;
  plan.algebra_name = alg.name;
  plan.mode = mode;
  plan.dim = d;
  plan.rank = total_rank;
  plan.U = Mat(total_rank, d, 0.0);
  plan.V = Mat(total_rank, d, 0.0);
  plan.W = Mat(total_rank, d, 0.0);

  int row = 0;
  for (const auto& blk : dec.blocks) {
    auto leaf = detail::make_leaf_scheme(blk.div_alg, mode);
    const int n = blk.mat_n;
    const int n2 = n * n;
    const int off = blk.f_offset;
    const double alpha = blk.scale_alpha;

    // Using orthogonal F (kappa_2 = 1) on U and V, and alpha * F^T on W
    for (int p = 0; p < n; ++p) {
      for (int s = 0; s < n; ++s) {
        for (int q = 0; q < n; ++q) {
          for (int l = 0; l < leaf.rank; ++l) {
            for (int c = 0; c < blk.delta; ++c) {
              double u_lc = leaf.U(l, c);
              double v_lc = leaf.V(l, c);
              double w_lc = leaf.W(l, c);
              int r_a = off + c * n2 + p * n + s;
              int r_b = off + c * n2 + s * n + q;
              int r_c = off + c * n2 + p * n + q;
              if (u_lc != 0.0) {
                for (int i = 0; i < d; ++i) plan.U(row, i) += u_lc * dec.F(r_a, i);
              }
              if (v_lc != 0.0) {
                for (int j = 0; j < d; ++j) plan.V(row, j) += v_lc * dec.F(r_b, j);
              }
              if (w_lc != 0.0) {
                for (int k = 0; k < d; ++k) plan.W(row, k) += alpha * w_lc * dec.F(r_c, k);
              }
            }
            ++row;
          }
        }
      }
    }
  }

  // Exact tensor verification: max_{i,j,k} |T_{ijk} - sum_r U(r,i) V(r,j) W(r,k)|
  double max_err = 0.0;
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      for (int k = 0; k < d; ++k) {
        double recon = 0.0;
        for (int r = 0; r < plan.rank; ++r) {
          recon += plan.U(r, i) * plan.V(r, j) * plan.W(r, k);
        }
        max_err = std::max(max_err, std::abs(recon - alg.at(i, j, k)));
      }
    }
  }
  plan.tensor_max_err = max_err;
  return plan;
}

// ============================================================================
// SoA-Component Layout (Contract C3): [d][R * C]
//   offset(c, i, j) = c * (R * C) + i * C + j
// ============================================================================
struct AlgTensorFP64 {
  int d = 0;
  int rows = 0;
  int cols = 0;
  std::vector<double> data;

  AlgTensorFP64() = default;
  AlgTensorFP64(int dim, int r, int c, double val = 0.0)
      : d(dim), rows(r), cols(c),
        data(static_cast<size_t>(dim) * r * c, val) {}

  double& at(int comp, int r, int c) {
    return data[(static_cast<size_t>(comp) * rows + r) * cols + c];
  }
  double at(int comp, int r, int c) const {
    return data[(static_cast<size_t>(comp) * rows + r) * cols + c];
  }

  double* plane(int comp) {
    return data.data() + static_cast<size_t>(comp) * rows * cols;
  }
  const double* plane(int comp) const {
    return data.data() + static_cast<size_t>(comp) * rows * cols;
  }

  double frobenius_norm() const {
    double s = 0.0;
    for (double v : data) s += v * v;
    return std::sqrt(s);
  }
};

inline double alg_tensor_dot(const AlgTensorFP64& X, const AlgTensorFP64& Y) {
  if (X.data.size() != Y.data.size()) throw std::runtime_error("alg_tensor_dot size mismatch");
  double s = 0.0;
  for (size_t i = 0; i < X.data.size(); ++i) s += X.data[i] * Y.data[i];
  return s;
}

inline double alg_tensor_max_abs_diff(const AlgTensorFP64& X, const AlgTensorFP64& Y) {
  if (X.data.size() != Y.data.size()) throw std::runtime_error("alg_tensor_max_abs_diff mismatch");
  double m = 0.0;
  for (size_t i = 0; i < X.data.size(); ++i) m = std::max(m, std::abs(X.data[i] - Y.data[i]));
  return m;
}

inline double alg_tensor_max_rel_diff(const AlgTensorFP64& X, const AlgTensorFP64& Ref) {
  double max_abs = alg_tensor_max_abs_diff(X, Ref);
  double ref_scale = 0.0;
  for (double v : Ref.data) ref_scale = std::max(ref_scale, std::abs(v));
  return max_abs / std::max(1.0, ref_scale);
}

// ============================================================================
// Naive O(d^2) Structure-Constant FP64 Oracle (Forward + Exact Analytical Adjoints)
// ============================================================================

// C <- alpha * (A * B) + beta * C
inline void naive_alg_gemm_fwd(const AlgebraSpec& alg,
                               const AlgTensorFP64& A, const AlgTensorFP64& B,
                               AlgTensorFP64& C,
                               double alpha = 1.0, double beta = 0.0) {
  const int d = alg.dim;
  const int M = A.rows, K = A.cols, N = B.cols;
  if (B.rows != K || C.rows != M || C.cols != N) {
    throw std::runtime_error("naive_alg_gemm_fwd dimension mismatch");
  }

  for (size_t idx = 0; idx < C.data.size(); ++idx) {
    C.data[idx] = (beta == 0.0) ? 0.0 : (beta * C.data[idx]);
  }

  // Only iterate over nonzero structure constants T_{i,j,k}
  struct NzEntry { int i, j, k; double t; };
  std::vector<NzEntry> nz;
  for (int i = 0; i < d; ++i)
    for (int j = 0; j < d; ++j)
      for (int k = 0; k < d; ++k)
        if (std::abs(alg.at(i, j, k)) > 1e-16) nz.push_back({i, j, k, alg.at(i, j, k)});

  for (const auto& e : nz) {
    const double scale = alpha * e.t;
    const double* Ap = A.plane(e.i);
    const double* Bp = B.plane(e.j);
    double* Cp = C.plane(e.k);
    for (int m = 0; m < M; ++m) {
      for (int p = 0; p < K; ++p) {
        double a_val = scale * Ap[static_cast<size_t>(m) * K + p];
        if (a_val == 0.0) continue;
        const double* b_row = Bp + static_cast<size_t>(p) * N;
        double* c_row = Cp + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) c_row[n] += a_val * b_row[n];
      }
    }
  }
}

// Exact analytical adjoint wrt A: dA <- alpha * T_A(dC, B) + beta * dA
// Since <dC, A*B> = sum_{m,p,n,i,j,k} T_{ijk} dC_{k,m,n} A_{i,m,p} B_{j,p,n},
// dA_{i,m,p} = sum_{j,k} T_{ijk} sum_n dC_{k,m,n} B_{j,p,n}  (i.e. dC_k * B_j^T)
inline void naive_alg_gemm_bwd_dA(const AlgebraSpec& alg,
                                  const AlgTensorFP64& dC, const AlgTensorFP64& B,
                                  AlgTensorFP64& dA,
                                  double alpha = 1.0, double beta = 0.0) {
  const int d = alg.dim;
  const int M = dC.rows, N = dC.cols, K = B.rows;
  if (B.cols != N || dA.rows != M || dA.cols != K) {
    throw std::runtime_error("naive_alg_gemm_bwd_dA dimension mismatch");
  }

  for (size_t idx = 0; idx < dA.data.size(); ++idx) {
    dA.data[idx] = (beta == 0.0) ? 0.0 : (beta * dA.data[idx]);
  }

  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      for (int k = 0; k < d; ++k) {
        double t = alg.at(i, j, k);
        if (std::abs(t) <= 1e-16) continue;
        const double scale = alpha * t;
        const double* dCp = dC.plane(k);
        const double* Bp = B.plane(j);
        double* dAp = dA.plane(i);
        for (int m = 0; m < M; ++m) {
          const double* dc_row = dCp + static_cast<size_t>(m) * N;
          double* da_row = dAp + static_cast<size_t>(m) * K;
          for (int p = 0; p < K; ++p) {
            const double* b_row = Bp + static_cast<size_t>(p) * N;
            double s = 0.0;
            for (int n = 0; n < N; ++n) s += dc_row[n] * b_row[n];
            da_row[p] += scale * s;
          }
        }
      }
    }
  }
}

// Exact analytical adjoint wrt B: dB <- alpha * T_B(A, dC) + beta * dB
// dB_{j,p,n} = sum_{i,k} T_{ijk} sum_m A_{i,m,p} dC_{k,m,n}  (i.e. A_i^T * dC_k)
inline void naive_alg_gemm_bwd_dB(const AlgebraSpec& alg,
                                  const AlgTensorFP64& A, const AlgTensorFP64& dC,
                                  AlgTensorFP64& dB,
                                  double alpha = 1.0, double beta = 0.0) {
  const int d = alg.dim;
  const int M = A.rows, K = A.cols, N = dC.cols;
  if (dC.rows != M || dB.rows != K || dB.cols != N) {
    throw std::runtime_error("naive_alg_gemm_bwd_dB dimension mismatch");
  }

  for (size_t idx = 0; idx < dB.data.size(); ++idx) {
    dB.data[idx] = (beta == 0.0) ? 0.0 : (beta * dB.data[idx]);
  }

  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      for (int k = 0; k < d; ++k) {
        double t = alg.at(i, j, k);
        if (std::abs(t) <= 1e-16) continue;
        const double scale = alpha * t;
        const double* Ap = A.plane(i);
        const double* dCp = dC.plane(k);
        double* dBp = dB.plane(j);
        for (int m = 0; m < M; ++m) {
          const double* a_row = Ap + static_cast<size_t>(m) * K;
          const double* dc_row = dCp + static_cast<size_t>(m) * N;
          for (int p = 0; p < K; ++p) {
            double a_val = scale * a_row[p];
            if (a_val == 0.0) continue;
            double* db_row = dBp + static_cast<size_t>(p) * N;
            for (int n = 0; n < N; ++n) db_row[n] += a_val * dc_row[n];
          }
        }
      }
    }
  }
}

// ============================================================================
// Bilinear (U, V, W) Forward & Automatic Cyclic-Transpose Backward GEMMs (FP64)
// (Burgisser-Clausen-Shokrollahi 1997: ZERO hand-derived backward formulas!)
// ============================================================================

inline void bilinear_gemm_fwd(const BilinearPlan& plan,
                              const AlgTensorFP64& A, const AlgTensorFP64& B,
                              AlgTensorFP64& C,
                              double alpha = 1.0, double beta = 0.0) {
  const int d = plan.dim;
  const int M = A.rows, K = A.cols, N = B.cols;

  for (size_t idx = 0; idx < C.data.size(); ++idx) {
    C.data[idx] = (beta == 0.0) ? 0.0 : (beta * C.data[idx]);
  }

  std::vector<double> A_hat(static_cast<size_t>(M) * K);
  std::vector<double> B_hat(static_cast<size_t>(K) * N);
  std::vector<double> P_hat(static_cast<size_t>(M) * N);

  for (int r = 0; r < plan.rank; ++r) {
    // A_hat = sum_i U(r, i) * A_i
    std::fill(A_hat.begin(), A_hat.end(), 0.0);
    for (int i = 0; i < d; ++i) {
      double u = plan.U(r, i);
      if (std::abs(u) <= 1e-16) continue;
      const double* Ap = A.plane(i);
      for (size_t idx = 0; idx < A_hat.size(); ++idx) A_hat[idx] += u * Ap[idx];
    }

    // B_hat = sum_j V(r, j) * B_j
    std::fill(B_hat.begin(), B_hat.end(), 0.0);
    for (int j = 0; j < d; ++j) {
      double v = plan.V(r, j);
      if (std::abs(v) <= 1e-16) continue;
      const double* Bp = B.plane(j);
      for (size_t idx = 0; idx < B_hat.size(); ++idx) B_hat[idx] += v * Bp[idx];
    }

    // P_hat = A_hat * B_hat
    std::fill(P_hat.begin(), P_hat.end(), 0.0);
    for (int m = 0; m < M; ++m) {
      for (int p = 0; p < K; ++p) {
        double a_val = A_hat[static_cast<size_t>(m) * K + p];
        if (a_val == 0.0) continue;
        const double* b_row = B_hat.data() + static_cast<size_t>(p) * N;
        double* p_row = P_hat.data() + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) p_row[n] += a_val * b_row[n];
      }
    }

    // C_k += alpha * W(r, k) * P_hat
    for (int k = 0; k < d; ++k) {
      double w = alpha * plan.W(r, k);
      if (std::abs(w) <= 1e-16) continue;
      double* Cp = C.plane(k);
      for (size_t idx = 0; idx < P_hat.size(); ++idx) Cp[idx] += w * P_hat[idx];
    }
  }
}

// Automatic cyclic-transpose adjoint wrt A: (U, V, W) -> (W, V, U) with B_hat^T
inline void bilinear_gemm_bwd_dA(const BilinearPlan& plan,
                                 const AlgTensorFP64& dC, const AlgTensorFP64& B,
                                 AlgTensorFP64& dA,
                                 double alpha = 1.0, double beta = 0.0) {
  const int d = plan.dim;
  const int M = dC.rows, N = dC.cols, K = B.rows;

  for (size_t idx = 0; idx < dA.data.size(); ++idx) {
    dA.data[idx] = (beta == 0.0) ? 0.0 : (beta * dA.data[idx]);
  }

  std::vector<double> dC_hat(static_cast<size_t>(M) * N);
  std::vector<double> B_hat(static_cast<size_t>(K) * N);
  std::vector<double> P_hat(static_cast<size_t>(M) * K);

  for (int r = 0; r < plan.rank; ++r) {
    // dC_hat = sum_k W(r, k) * dC_k
    std::fill(dC_hat.begin(), dC_hat.end(), 0.0);
    for (int k = 0; k < d; ++k) {
      double w = plan.W(r, k);
      if (std::abs(w) <= 1e-16) continue;
      const double* dCp = dC.plane(k);
      for (size_t idx = 0; idx < dC_hat.size(); ++idx) dC_hat[idx] += w * dCp[idx];
    }

    // B_hat = sum_j V(r, j) * B_j
    std::fill(B_hat.begin(), B_hat.end(), 0.0);
    for (int j = 0; j < d; ++j) {
      double v = plan.V(r, j);
      if (std::abs(v) <= 1e-16) continue;
      const double* Bp = B.plane(j);
      for (size_t idx = 0; idx < B_hat.size(); ++idx) B_hat[idx] += v * Bp[idx];
    }

    // P_hat = dC_hat * B_hat^T
    for (int m = 0; m < M; ++m) {
      const double* dc_row = dC_hat.data() + static_cast<size_t>(m) * N;
      double* p_row = P_hat.data() + static_cast<size_t>(m) * K;
      for (int p = 0; p < K; ++p) {
        const double* b_row = B_hat.data() + static_cast<size_t>(p) * N;
        double s = 0.0;
        for (int n = 0; n < N; ++n) s += dc_row[n] * b_row[n];
        p_row[p] = s;
      }
    }

    // dA_i += alpha * U(r, i) * P_hat
    for (int i = 0; i < d; ++i) {
      double u = alpha * plan.U(r, i);
      if (std::abs(u) <= 1e-16) continue;
      double* dAp = dA.plane(i);
      for (size_t idx = 0; idx < P_hat.size(); ++idx) dAp[idx] += u * P_hat[idx];
    }
  }
}

// Automatic cyclic-transpose adjoint wrt B: (U, V, W) -> (U, W, V) with A_hat^T
inline void bilinear_gemm_bwd_dB(const BilinearPlan& plan,
                                 const AlgTensorFP64& A, const AlgTensorFP64& dC,
                                 AlgTensorFP64& dB,
                                 double alpha = 1.0, double beta = 0.0) {
  const int d = plan.dim;
  const int M = A.rows, K = A.cols, N = dC.cols;

  for (size_t idx = 0; idx < dB.data.size(); ++idx) {
    dB.data[idx] = (beta == 0.0) ? 0.0 : (beta * dB.data[idx]);
  }

  std::vector<double> A_hat(static_cast<size_t>(M) * K);
  std::vector<double> dC_hat(static_cast<size_t>(M) * N);
  std::vector<double> P_hat(static_cast<size_t>(K) * N);

  for (int r = 0; r < plan.rank; ++r) {
    // A_hat = sum_i U(r, i) * A_i
    std::fill(A_hat.begin(), A_hat.end(), 0.0);
    for (int i = 0; i < d; ++i) {
      double u = plan.U(r, i);
      if (std::abs(u) <= 1e-16) continue;
      const double* Ap = A.plane(i);
      for (size_t idx = 0; idx < A_hat.size(); ++idx) A_hat[idx] += u * Ap[idx];
    }

    // dC_hat = sum_k W(r, k) * dC_k
    std::fill(dC_hat.begin(), dC_hat.end(), 0.0);
    for (int k = 0; k < d; ++k) {
      double w = plan.W(r, k);
      if (std::abs(w) <= 1e-16) continue;
      const double* dCp = dC.plane(k);
      for (size_t idx = 0; idx < dC_hat.size(); ++idx) dC_hat[idx] += w * dCp[idx];
    }

    // P_hat = A_hat^T * dC_hat
    std::fill(P_hat.begin(), P_hat.end(), 0.0);
    for (int m = 0; m < M; ++m) {
      const double* a_row = A_hat.data() + static_cast<size_t>(m) * K;
      const double* dc_row = dC_hat.data() + static_cast<size_t>(m) * N;
      for (int p = 0; p < K; ++p) {
        double a_val = a_row[p];
        if (a_val == 0.0) continue;
        double* p_row = P_hat.data() + static_cast<size_t>(p) * N;
        for (int n = 0; n < N; ++n) p_row[n] += a_val * dc_row[n];
      }
    }

    // dB_j += alpha * V(r, j) * P_hat
    for (int j = 0; j < d; ++j) {
      double v = alpha * plan.V(r, j);
      if (std::abs(v) <= 1e-16) continue;
      double* dBp = dB.plane(j);
      for (size_t idx = 0; idx < P_hat.size(); ++idx) dBp[idx] += v * P_hat[idx];
    }
  }
}

}  // namespace wb
