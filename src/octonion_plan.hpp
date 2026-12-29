#pragma once
// wedderburn-gemm — Stage 1C: Non-Associative Cayley-Dickson Compiler (Octonions O, R=32/64)
// Origin: [OUR IDEA: wedderburn-gemm]
// Provenance:
//   - Cayley-Dickson doubling O = H (+) l*H: (a,b)(c,d) = (ac - conj(d)b, da + b*conj(c))
//   - Leaf rank-8 quaternion multiplication: Howell & Lafon (1975) / de Groote (1975)
//   - Cyclic-transpose exact adjoints: Burgisser, Clausen & Shokrollahi (1997, Ch. 14)
//     (holds for ANY bilinear tensor, associative or non-associative!)
//
// Epistemic & Safety Contract (P7-REQ-01):
//   - Strictly beats R=40/64 (-37.5%) with exact R=32/64 (-50.0%, 2.00x FLOP cut)!
//   - Every U, V entry is in {-1, 0, +1} (exact integers, 2 nonzeros per row).
//   - Every W entry is in {-1, -0.5, 0, +0.5, +1} (exact dyadic floats).
//   - Sets is_associative = false and supports_c4_polar = false so non-associative algebras
//     NEVER silently enter Maehara-Murota Wedderburn-Artin or C4-POLAR PolarNS5!

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {

struct NonAssociativePlan {
  BilinearPlan plan;
  bool is_associative = false;
  bool supports_c4_polar = false;
  bool is_alternative = false;
  bool is_composition = false;
  double assoc_max_err = 0.0;
  double alt_max_err = 0.0;
  double norm_mul_err = 0.0;
  std::string method;
};

// Verify octonion alternativity x(xy) = (xx)y, (yx)x = y(xx) and Hurwitz norm multiplicativity
// ||x*y||^2 = ||x||^2 ||y||^2 on deterministic pseudo-random samples.
inline void verify_octonion_identities(const AlgebraSpec& alg,
                                       double& alt_max_err,
                                       double& norm_mul_err,
                                       int num_samples = 256) {
  const int d = alg.dim;
  std::mt19937_64 rng(0x0C701041ULL);
  std::uniform_real_distribution<double> dist(-1.5, 1.5);
  alt_max_err = 0.0;
  norm_mul_err = 0.0;
  std::vector<double> x(d), y(d);
  for (int s = 0; s < num_samples; ++s) {
    double nx2 = 0.0, ny2 = 0.0;
    for (int i = 0; i < d; ++i) {
      x[i] = dist(rng);
      y[i] = dist(rng);
      nx2 += x[i] * x[i];
      ny2 += y[i] * y[i];
    }
    auto xy = alg.mul(x, y);
    auto xx = alg.mul(x, x);
    auto x_xy = alg.mul(x, xy);
    auto xx_y = alg.mul(xx, y);
    auto yx = alg.mul(y, x);
    auto yx_x = alg.mul(yx, x);
    auto y_xx = alg.mul(y, xx);

    double nxy2 = 0.0;
    for (int i = 0; i < d; ++i) {
      alt_max_err = std::max(alt_max_err, std::abs(x_xy[i] - xx_y[i]));
      alt_max_err = std::max(alt_max_err, std::abs(yx_x[i] - y_xx[i]));
      nxy2 += xy[i] * xy[i];
    }
    norm_mul_err = std::max(norm_mul_err, std::abs(nxy2 - nx2 * ny2) / std::max(1.0, nx2 * ny2));
  }
}

// Compile Stage 1C Cayley-Dickson doubling (O = H (+) l*H) to exact rank-32 bilinear (U, V, W).
// Fails closed if alg is not an exact Cayley-Dickson octonion algebra.
inline NonAssociativePlan compile_cayley_dickson_octonion(const AlgebraSpec& alg,
                                                          LoweringMode mode = LoweringMode::MIN_MUL) {
  if (alg.dim != 8) {
    throw std::runtime_error("Stage 1C Cayley-Dickson Octonion compiler requires dim == 8");
  }
  AxiomReport ax = verify_axioms(alg);
  if (ax.associative) {
    throw std::runtime_error("Stage 1C is for non-associative Cayley-Dickson algebras; use Stage 1 for associative algebras");
  }

  auto leaf = detail::make_leaf_scheme(DivAlg::H, mode);  // rank 8 (MIN_MUL) or 16 (STABLE)
  const int lr = leaf.rank;
  const int total_rank = 4 * lr;  // 32 (MIN_MUL) or 64 (STABLE)
  const double conj_sgn[4] = {1.0, -1.0, -1.0, -1.0};

  BilinearPlan plan;
  plan.algebra_name = alg.name;
  plan.mode = mode;
  plan.dim = 8;
  plan.rank = total_rank;
  plan.U = Mat(total_rank, 8, 0.0);
  plan.V = Mat(total_rank, 8, 0.0);
  plan.W = Mat(total_rank, 8, 0.0);

  // Try standard Cayley-Dickson doubling: (a,b)(c,d) = (ac - conj(d)b, da + b*conj(c))
  for (int r = 0; r < lr; ++r) {
    for (int i = 0; i < 4; ++i) {
      // Block 0 (0..lr-1): + a * c -> lower 0..3
      plan.U(0 * lr + r, i) = leaf.U(r, i);
      plan.V(0 * lr + r, i) = leaf.V(r, i);
      plan.W(0 * lr + r, i) = leaf.W(r, i);

      // Block 1 (lr..2*lr-1): - conj(d) * b -> lower 0..3
      // Note: b is from x (4..7, right factor -> leaf.V), conj(d) is from y (4..7, left factor -> leaf.U * conj_sgn)
      plan.U(1 * lr + r, 4 + i) = leaf.V(r, i);
      plan.V(1 * lr + r, 4 + i) = leaf.U(r, i) * conj_sgn[i];
      plan.W(1 * lr + r, i)     = -leaf.W(r, i);

      // Block 2 (2*lr..3*lr-1): + d * a -> upper 4..7
      // a is from x (0..3, right factor -> leaf.V), d is from y (4..7, left factor -> leaf.U)
      plan.U(2 * lr + r, i)     = leaf.V(r, i);
      plan.V(2 * lr + r, 4 + i) = leaf.U(r, i);
      plan.W(2 * lr + r, 4 + i) = leaf.W(r, i);

      // Block 3 (3*lr..4*lr-1): + b * conj(c) -> upper 4..7
      // b is from x (4..7, left factor -> leaf.U), conj(c) is from y (0..3, right factor -> leaf.V * conj_sgn)
      plan.U(3 * lr + r, 4 + i) = leaf.U(r, i);
      plan.V(3 * lr + r, i)     = leaf.V(r, i) * conj_sgn[i];
      plan.W(3 * lr + r, 4 + i) = leaf.W(r, i);
    }
  }

  // Exact tensor verification against alg.T_{i,j,k}
  double max_err = 0.0;
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      for (int k = 0; k < 8; ++k) {
        double recon = 0.0;
        for (int r = 0; r < total_rank; ++r) {
          recon += plan.U(r, i) * plan.V(r, j) * plan.W(r, k);
        }
        max_err = std::max(max_err, std::abs(recon - alg.at(i, j, k)));
      }
    }
  }
  plan.tensor_max_err = max_err;
  if (max_err > 1e-12) {
    throw std::runtime_error("Stage 1C fail-closed: algebra does not match Cayley-Dickson O = H (+) l*H (err=" +
                             std::to_string(max_err) + ")");
  }

  NonAssociativePlan out;
  out.plan = std::move(plan);
  out.is_associative = false;
  out.supports_c4_polar = false;
  out.assoc_max_err = ax.assoc_max_err;
  verify_octonion_identities(alg, out.alt_max_err, out.norm_mul_err);
  out.is_alternative = (out.alt_max_err < 1e-12);
  out.is_composition = (out.norm_mul_err < 1e-12);
  out.method = (mode == LoweringMode::MIN_MUL)
                   ? "Cayley-Dickson + 4x Howell-Lafon 8M (R=32/64, -50.0%)"
                   : "Cayley-Dickson + 4x Naive 16M (R=64/64)";
  return out;
}

}  // namespace wb
