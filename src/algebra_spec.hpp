#pragma once
// wedderburn-gemm — Stage 0: Algebraic IR & Axiom / *-Involution Verifier (FP64)
// Origin: [OUR IDEA: wedderburn-gemm]
// Defines finite-dimensional real associative algebras purely by their structure-constant
// tensor T_{ijk} (e_i e_j = sum_k T_{ijk} e_k) and verifies associativity, unitality,
// *-involution closure (L_x^T in L(A)), and trace metric before any compiler pass runs.

#include "linalg_fp64.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {

struct AlgebraSpec {
  std::string name;
  int dim = 0;
  std::vector<std::string> basis_names;
  // Row-major T[(i * dim + j) * dim + k] = T_{i,j,k}, where e_i * e_j = sum_k T_{i,j,k} e_k
  std::vector<double> T;

  double& at(int i, int j, int k) {
    return T[(static_cast<size_t>(i) * dim + j) * dim + k];
  }
  double at(int i, int j, int k) const {
    return T[(static_cast<size_t>(i) * dim + j) * dim + k];
  }

  // Regular left-multiplication matrix L_i: (L_i)_{k, j} = T_{i, j, k}
  // Satisfies (x * y)_k = sum_i x_i (L_i y)_k = (L(x) y)_k and L(x*y) = L(x) L(y).
  Mat left_matrix(int i) const {
    Mat L(dim, dim, 0.0);
    for (int j = 0; j < dim; ++j)
      for (int k = 0; k < dim; ++k)
        L(k, j) = at(i, j, k);
    return L;
  }

  Mat left_matrix(const std::vector<double>& x) const {
    Mat L(dim, dim, 0.0);
    for (int i = 0; i < dim; ++i) {
      double xi = x[i];
      if (xi == 0.0) continue;
      for (int j = 0; j < dim; ++j)
        for (int k = 0; k < dim; ++k)
          L(k, j) += xi * at(i, j, k);
    }
    return L;
  }

  // Regular right-multiplication matrix R_j: (R_j)_{k, i} = T_{i, j, k}
  // Satisfies (x * y)_k = (R(y) x)_k and R(x*y) = R(y) R(x).
  Mat right_matrix(int j) const {
    Mat R(dim, dim, 0.0);
    for (int i = 0; i < dim; ++i)
      for (int k = 0; k < dim; ++k)
        R(k, i) = at(i, j, k);
    return R;
  }

  // Naive single algebra product c = a * b
  std::vector<double> mul(const std::vector<double>& a, const std::vector<double>& b) const {
    std::vector<double> c(dim, 0.0);
    for (int i = 0; i < dim; ++i) {
      double ai = a[i];
      if (ai == 0.0) continue;
      for (int j = 0; j < dim; ++j) {
        double ab = ai * b[j];
        if (ab == 0.0) continue;
        for (int k = 0; k < dim; ++k) {
          c[k] += ab * at(i, j, k);
        }
      }
    }
    return c;
  }
};

struct AxiomReport {
  bool associative = false;
  bool unital = false;
  bool star_closed = false;       // L_i^T in span{L_0, ..., L_{d-1}} for all i
  bool star_involution = false;   // (x^*)^* = x and (xy)^* = y^* x^*
  bool trace_isometric = false;   // tr(L_i^T L_j) = d * delta_{ij}

  double assoc_max_err = 0.0;
  double unit_max_err = 0.0;
  double star_closure_err = 0.0;
  double star_involution_err = 0.0;
  double star_antihom_err = 0.0;
  double trace_metric_err = 0.0;

  std::vector<double> unit_vec;  // 1 in A
  Mat star_matrix;               // S_inv: (x^*)_p = sum_i S_inv(p, i) x_i

  bool valid_star_algebra() const {
    return associative && unital && star_closed && star_involution;
  }
};

inline AxiomReport verify_axioms(const AlgebraSpec& alg, double tol = 1e-12) {
  const int d = alg.dim;
  AxiomReport rep;

  // 1. Associativity: (e_i e_j) e_k == e_i (e_j e_k)
  double assoc_err = 0.0;
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      for (int k = 0; k < d; ++k) {
        for (int m = 0; m < d; ++m) {
          double lhs = 0.0, rhs = 0.0;
          for (int p = 0; p < d; ++p) {
            lhs += alg.at(i, j, p) * alg.at(p, k, m);
            rhs += alg.at(j, k, p) * alg.at(i, p, m);
          }
          assoc_err = std::max(assoc_err, std::abs(lhs - rhs));
        }
      }
    }
  }
  rep.assoc_max_err = assoc_err;
  rep.associative = (assoc_err < tol);

  // Build basis matrix M_L (d^2 x d) whose column i is vec(L_i)
  std::vector<Mat> Ls(d);
  Mat M_L(d * d, d, 0.0);
  for (int i = 0; i < d; ++i) {
    Ls[i] = alg.left_matrix(i);
    for (int r = 0; r < d; ++r)
      for (int c = 0; c < d; ++c)
        M_L(r * d + c, i) = Ls[i](r, c);
  }

  // 2. Discover unit element u: L(u) = I_d and R(u) = I_d
  std::vector<double> vec_I(d * d, 0.0);
  for (int i = 0; i < d; ++i) vec_I[i * d + i] = 1.0;
  rep.unit_vec = lstsq_svd(M_L, vec_I);
  Mat L_unit = alg.left_matrix(rep.unit_vec);
  Mat R_unit(d, d, 0.0);
  for (int j = 0; j < d; ++j) {
    Mat Rj = alg.right_matrix(j);
    for (int r = 0; r < d; ++r)
      for (int c = 0; c < d; ++c)
        R_unit(r, c) += rep.unit_vec[j] * Rj(r, c);
  }
  rep.unit_max_err = std::max(mat_max_abs_diff(L_unit, Mat::eye(d)),
                              mat_max_abs_diff(R_unit, Mat::eye(d)));
  rep.unital = (rep.unit_max_err < tol);

  // 3. *-Involution closure: for each i, solve L_i^T = sum_p S(p, i) L_p
  rep.star_matrix = Mat(d, d, 0.0);
  double star_err = 0.0;
  for (int i = 0; i < d; ++i) {
    Mat Lt = Ls[i].transpose();
    std::vector<double> vec_Lt(d * d, 0.0);
    for (int r = 0; r < d; ++r)
      for (int c = 0; c < d; ++c)
        vec_Lt[r * d + c] = Lt(r, c);

    std::vector<double> coeff = lstsq_svd(M_L, vec_Lt);
    for (int p = 0; p < d; ++p) rep.star_matrix(p, i) = coeff[p];

    Mat recon = alg.left_matrix(coeff);
    star_err = std::max(star_err, mat_frobenius_diff(Lt, recon));
  }
  rep.star_closure_err = star_err;
  rep.star_closed = (star_err < tol);

  // Verify S^2 = I (involution) and (e_i e_j)^* = e_j^* e_i^* (anti-homomorphism)
  Mat S2 = matmul(rep.star_matrix, rep.star_matrix);
  rep.star_involution_err = mat_frobenius_diff(S2, Mat::eye(d));

  double antihom_err = 0.0;
  for (int i = 0; i < d; ++i) {
    std::vector<double> ei_star(d, 0.0);
    for (int p = 0; p < d; ++p) ei_star[p] = rep.star_matrix(p, i);
    for (int j = 0; j < d; ++j) {
      std::vector<double> ej_star(d, 0.0);
      for (int p = 0; p < d; ++p) ej_star[p] = rep.star_matrix(p, j);

      // lhs = (e_i e_j)^*
      std::vector<double> lhs(d, 0.0);
      for (int k = 0; k < d; ++k)
        for (int p = 0; p < d; ++p)
          lhs[p] += rep.star_matrix(p, k) * alg.at(i, j, k);

      // rhs = e_j^* e_i^*
      std::vector<double> rhs = alg.mul(ej_star, ei_star);
      for (int p = 0; p < d; ++p) {
        antihom_err = std::max(antihom_err, std::abs(lhs[p] - rhs[p]));
      }
    }
  }
  rep.star_antihom_err = antihom_err;
  rep.star_involution = (rep.star_involution_err < tol && rep.star_antihom_err < tol);

  // 4. Trace metric: check tr(L_i^T L_j) == d * delta_{ij}
  double metric_err = 0.0;
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      double tr = mat_dot(Ls[i], Ls[j]);
      double expected = (i == j) ? static_cast<double>(d) : 0.0;
      metric_err = std::max(metric_err, std::abs(tr - expected));
    }
  }
  rep.trace_metric_err = metric_err;
  rep.trace_isometric = (metric_err < tol);

  return rep;
}

// ============================================================================
// Built-in Target Algebras (Contract C1: C, H, Cl(3,0), R[D4])
// ============================================================================

inline AlgebraSpec make_complex() {
  AlgebraSpec a;
  a.name = "C";
  a.dim = 2;
  a.basis_names = {"1", "i"};
  a.T.assign(8, 0.0);
  // 1*1=1, 1*i=i, i*1=i, i*i=-1
  a.at(0, 0, 0) = 1.0;
  a.at(0, 1, 1) = 1.0;
  a.at(1, 0, 1) = 1.0;
  a.at(1, 1, 0) = -1.0;
  return a;
}

inline AlgebraSpec make_quaternion() {
  AlgebraSpec a;
  a.name = "H";
  a.dim = 4;
  a.basis_names = {"1", "i", "j", "k"};
  a.T.assign(64, 0.0);
  // Table: (idx, sign) for e_i * e_j
  const int idx[4][4] = {
      {0, 1, 2, 3},
      {1, 0, 3, 2},
      {2, 3, 0, 1},
      {3, 2, 1, 0},
  };
  const double sgn[4][4] = {
      { 1,  1,  1,  1},
      { 1, -1,  1, -1},
      { 1, -1, -1,  1},
      { 1,  1, -1, -1},
  };
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      a.at(i, j, idx[i][j]) = sgn[i][j];
  return a;
}

// Clifford Algebra Cl(3,0): generated algorithmically from e_1^2=e_2^2=e_3^2=+1, e_a e_b = -e_b e_a
// Basis ordering by bitmask 0..7: {1, e1, e2, e12, e3, e13, e23, e123}
inline AlgebraSpec make_cl30() {
  AlgebraSpec a;
  a.name = "Cl(3,0)";
  a.dim = 8;
  a.basis_names = {"1", "e1", "e2", "e12", "e3", "e13", "e23", "e123"};
  a.T.assign(512, 0.0);

  for (int maskA = 0; maskA < 8; ++maskA) {
    for (int maskB = 0; maskB < 8; ++maskB) {
      // Count transpositions to sort concatenated bit vectors into canonical ascending order
      int swaps = 0;
      for (int bitB = 0; bitB < 3; ++bitB) {
        if ((maskB >> bitB) & 1) {
          for (int bitA = bitB + 1; bitA < 3; ++bitA) {
            if ((maskA >> bitA) & 1) ++swaps;
          }
        }
      }
      // Metric signature (+, +, +) -> e_a^2 = +1 contributes no extra sign
      double sign = (swaps % 2 == 0) ? 1.0 : -1.0;
      int out_mask = maskA ^ maskB;
      a.at(maskA, maskB, out_mask) = sign;
    }
  }
  return a;
}

// Dihedral Group Algebra R[D_4]: D_4 = <r, s | r^4 = 1, s^2 = 1, s r s = r^{-1}>
// Basis: idx = 4*f + k representing s^f r^k for f in {0,1}, k in {0,1,2,3}
inline AlgebraSpec make_dihedral_d4() {
  AlgebraSpec a;
  a.name = "R[D4]";
  a.dim = 8;
  a.basis_names = {"1", "r", "r2", "r3", "s", "sr", "sr2", "sr3"};
  a.T.assign(512, 0.0);

  for (int f1 = 0; f1 < 2; ++f1) {
    for (int k1 = 0; k1 < 4; ++k1) {
      int i = 4 * f1 + k1;
      for (int f2 = 0; f2 < 2; ++f2) {
        for (int k2 = 0; k2 < 4; ++k2) {
          int j = 4 * f2 + k2;
          // (s^f1 r^k1)(s^f2 r^k2):
          // if f2 == 0: s^f1 r^{(k1 + k2) mod 4}
          // if f2 == 1: s^f1 r^k1 s r^k2 = s^{f1 xor 1} r^{(-k1 + k2) mod 4}
          int f_out = f1 ^ f2;
          int k_out = (f2 == 0) ? ((k1 + k2) & 3) : (((-k1 + k2) % 4 + 4) & 3);
          int k_idx = 4 * f_out + k_out;
          a.at(i, j, k_idx) = 1.0;
        }
      }
    }
  }
  return a;
}

// Negative-test algebras (to prove Stage 0 rejects non-associative / non-*-closed algebras!)
inline AlgebraSpec make_dual_numbers() {
  // R[eps]/(eps^2 = 0): associative & unital, Rad(A) = span{eps} (dim 1), N^2 = 0
  AlgebraSpec a;
  a.name = "Dual(eps^2=0)";
  a.dim = 2;
  a.basis_names = {"1", "eps"};
  a.T.assign(8, 0.0);
  a.at(0, 0, 0) = 1.0;
  a.at(0, 1, 1) = 1.0;
  a.at(1, 0, 1) = 1.0;
  return a;
}

// Dual Quaternions DH = H[eps]/(eps^2 = 0) (SE(3) 3D rigid-body motions, dim = 8)
// Basis: idx = 4*e + q for dual grade e in {0, 1}, quaternion component q in {0..3}
inline AlgebraSpec make_dual_quaternions() {
  AlgebraSpec h = make_quaternion();
  AlgebraSpec a;
  a.name = "DH(SE3)";
  a.dim = 8;
  a.basis_names = {"1", "i", "j", "k", "e", "ei", "ej", "ek"};
  a.T.assign(512, 0.0);
  for (int e1 = 0; e1 < 2; ++e1) {
    for (int e2 = 0; e2 < 2; ++e2) {
      if (e1 + e2 >= 2) continue;  // eps^2 = 0
      int eo = e1 + e2;
      for (int q1 = 0; q1 < 4; ++q1)
        for (int q2 = 0; q2 < 4; ++q2)
          for (int qo = 0; qo < 4; ++qo)
            a.at(4 * e1 + q1, 4 * e2 + q2, 4 * eo + qo) = h.at(q1, q2, qo);
    }
  }
  return a;
}

// 3D Projective Geometric Algebra Cl(3,0,1) (dim = 16):
// Generators e_1^2 = e_2^2 = e_3^2 = +1 (bits 0..2), degenerate e_0^2 = 0 (bit 3), anticommuting.
// Non-semisimple: Cl(3,0,1) = Cl(3,0) (+) e_0*Cl(3,0), Rad = e_0*Cl(3,0) (dim 8, Rad^2 = 0)!
inline AlgebraSpec make_pga3d() {
  AlgebraSpec a;
  a.name = "Cl(3,0,1)";
  a.dim = 16;
  a.basis_names.resize(16);
  for (int m = 0; m < 16; ++m) a.basis_names[m] = "b" + std::to_string(m);
  a.T.assign(16UL * 16 * 16, 0.0);
  for (int maskA = 0; maskA < 16; ++maskA) {
    for (int maskB = 0; maskB < 16; ++maskB) {
      // Degenerate generator e_0 is bit 3: e_0^2 = 0!
      if (((maskA & maskB) >> 3) & 1) continue;
      int swaps = 0;
      for (int bitB = 0; bitB < 4; ++bitB) {
        if ((maskB >> bitB) & 1) {
          for (int bitA = bitB + 1; bitA < 4; ++bitA) {
            if ((maskA >> bitA) & 1) ++swaps;
          }
        }
      }
      double sign = (swaps % 2 == 0) ? 1.0 : -1.0;
      a.at(maskA, maskB, maskA ^ maskB) = sign;
    }
  }
  return a;
}

// Clifford Algebra Cl(3,1) (Spacetime Algebra, dim = 16): Cl(3,1) ~= M_4(R)
// Generators: e_0^2 = e_1^2 = e_2^2 = +1 (bits 0..2), e_3^2 = -1 (bit 3), anticommuting.
// Exact Wedderburn-Artin rank: 4^3 = 64 vs 16^2 = 256 (-75.0% FLOPs, 4.00x cut, 16x wt cut).
inline AlgebraSpec make_spacetime_cl31() {
  AlgebraSpec a;
  a.name = "Cl(3,1)";
  a.dim = 16;
  a.basis_names.resize(16);
  for (int m = 0; m < 16; ++m) {
    if (m == 0) { a.basis_names[m] = "1"; continue; }
    std::string bn = "e";
    for (int bit = 0; bit < 4; ++bit) if (m & (1 << bit)) bn += std::to_string(bit);
    a.basis_names[m] = bn;
  }
  a.T.assign(16UL * 16 * 16, 0.0);
  const double sig[4] = {1.0, 1.0, 1.0, -1.0};
  for (int maskA = 0; maskA < 16; ++maskA) {
    for (int maskB = 0; maskB < 16; ++maskB) {
      int swaps = 0;
      for (int bitB = 0; bitB < 4; ++bitB) {
        if ((maskB >> bitB) & 1) {
          for (int bitA = bitB + 1; bitA < 4; ++bitA) {
            if ((maskA >> bitA) & 1) ++swaps;
          }
        }
      }
      double coeff = (swaps % 2 == 0) ? 1.0 : -1.0;
      int overlap = maskA & maskB;
      for (int bit = 0; bit < 4; ++bit) {
        if ((overlap >> bit) & 1) coeff *= sig[bit];
      }
      a.at(maskA, maskB, maskA ^ maskB) = coeff;
    }
  }
  return a;
}

// Non-Associative Octonions O = H (+) l*H (dim = 8) via Cayley-Dickson doubling:
//   (a, b) * (c, d) = (a*c - conj(d)*b, d*a + b*conj(c))
// Alternative norm-multiplicative composition algebra; strictly non-associative (assoc_err = 2.0).
// Basis: {1, i, j, k, l, il, jl, kl} where lower 0..3 = H and upper 4..7 = l*H.
inline AlgebraSpec make_octonion() {
  AlgebraSpec H = make_quaternion();
  AlgebraSpec a;
  a.name = "O";
  a.dim = 8;
  a.basis_names = {"1", "i", "j", "k", "l", "il", "jl", "kl"};
  a.T.assign(512, 0.0);
  const double conj_sgn[4] = {1.0, -1.0, -1.0, -1.0};

  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 4; ++k) {
        double h_ijk = H.at(i, j, k);
        if (h_ijk == 0.0) continue;
        // 1. (a, 0) * (c, 0) = (a*c, 0)
        a.at(i, j, k) += h_ijk;
        // 2. (0, b) * (0, d) = (-conj(d)*b, 0): d is index i in H(i,j,k), b is index j
        a.at(4 + j, 4 + i, k) += -conj_sgn[i] * h_ijk;
        // 3. (a, 0) * (0, d) = (0, d*a): d is index i in H(i,j,k), a is index j
        a.at(j, 4 + i, 4 + k) += h_ijk;
        // 4. (0, b) * (c, 0) = (0, b*conj(c)): b is index i, c is index j
        a.at(4 + i, j, 4 + k) += conj_sgn[j] * h_ijk;
      }
    }
  }
  return a;
}

inline AlgebraSpec make_broken_nonassociative() {
  // Start from H and flip one sign to break associativity
  AlgebraSpec a = make_quaternion();
  a.name = "BrokenH(non-assoc)";
  a.at(1, 2, 3) = -1.0;  // i*j = -k instead of +k while j*i = -k
  return a;
}

// Conjugate structure constants by an orthogonal basis change R in O(d):
// New basis e'_a = sum_i R(i, a) e_i  =>  T'_{a, b, c} = sum_{i,j,k} R(i, a) R(j, b) R(k, c) T_{i, j, k}
inline AlgebraSpec rotate_basis(const AlgebraSpec& alg, const Mat& R, const std::string& suffix = "_rot") {
  const int d = alg.dim;
  AlgebraSpec out;
  out.name = alg.name + suffix;
  out.dim = d;
  out.basis_names.resize(d);
  for (int i = 0; i < d; ++i) out.basis_names[i] = "e'" + std::to_string(i);
  out.T.assign(static_cast<size_t>(d) * d * d, 0.0);

  // Contraction in 3 O(d^4) stages
  std::vector<double> t1(static_cast<size_t>(d) * d * d, 0.0);
  for (int a = 0; a < d; ++a)
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k)
          t1[(a * d + j) * d + k] += R(i, a) * alg.at(i, j, k);

  std::vector<double> t2(static_cast<size_t>(d) * d * d, 0.0);
  for (int a = 0; a < d; ++a)
    for (int b = 0; b < d; ++b)
      for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k)
          t2[(a * d + b) * d + k] += R(j, b) * t1[(a * d + j) * d + k];

  for (int a = 0; a < d; ++a)
    for (int b = 0; b < d; ++b)
      for (int c = 0; c < d; ++c)
        for (int k = 0; k < d; ++k)
          out.at(a, b, c) += R(k, c) * t2[(a * d + b) * d + k];

  return out;
}

}  // namespace wb
