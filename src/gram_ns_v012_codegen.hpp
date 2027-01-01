#pragma once
// wedderburn-gemm — Phase 12 (v0.12): Gram Newton-Schulz (MIT), Real SYRK Upper-Triangle
// Halving, FP16 Safety (s = 1.05), & Nakatsukasa-Higham (2012) Polar Stability Helpers
// Origin:
//   - [THIRD-PARTY -> ADAPTED: wedderburn-gemm]: Dao-AILab/gram-newton-schulz (MIT, Mar 2026)
//     (midpoint restart reset_indices=[2], FP16 s=1.05 Polar Express, rectangular vs square dispatch)
//   - [THIRD-PARTY]: Nakatsukasa & Higham (2012, SIMAX 33(2):460-479) polar backward stability
//   - [OUR IDEA: wedderburn-gemm]: Division-algebra Gram-NS closure over D in {R, C, H}
//     (real-polynomial center commutativity -> all GxG products strictly Hermitian -> ~50% FLOPs),
//     unified wb_polar_sym_mm_add_{r,c,h} with strict FP32 accumulation of +a_t Q / +a_t R / +a_t X.

#include "polar_v08_codegen.hpp"

#include <sstream>
#include <string>
#include <vector>

namespace wb {
namespace gram_ns_v12 {

// Build trivial d=1 real BilinearPlan (U=V=W=[1]) for unified d in {1, 2, 4} emission
inline BilinearPlan make_real_scalar_plan() {
  BilinearPlan p;
  p.algebra_name = "R";
  p.dim = 1;
  p.rank = 1;
  p.U = Mat(1, 1, 1.0);
  p.V = Mat(1, 1, 1.0);
  p.W = Mat(1, 1, 1.0);
  return p;
}

// ============================================================================
// 1. Shared ABI Host Helpers (wedderburn_abi.h) — -fno-exceptions -fno-rtti safe
// ============================================================================
inline std::string emit_v12_abi_host_helpers() {
  return R"ABI12(
// Phase 12 (v0.12): Gram Newton-Schulz, SYRK, & FP16 Safety (s = 1.05) Helpers
enum WbPolarMode : int {
  WB_POLAR_MODE_JORDAN       = 0,  // Legacy Jordan fixed (3.4445, -4.7750, 2.0315)
  WB_POLAR_MODE_PE           = 1,  // Polar Express (v0.8..v0.11 default: s = 1.01 on it < T-1)
  WB_POLAR_MODE_PE_FP16_SAFE = 2,  // Polar Express FP16-safe (Dao-AILab MIT: s = 1.05 on all iters)
  WB_POLAR_MODE_YOU          = 3   // YouJiacheng 5-step Muon polynomial
};

static constexpr double WB_POLAR_SAFETY_FP32 = 1.01;
static constexpr double WB_POLAR_SAFETY_FP16 = 1.05;
static constexpr float  WB_POLAR_EPS_DEFAULT = 1e-7f;

// Custom-safety coefficient lookup (scales (a/s, b/s^3, c/s^5) so FP16 sigma_max > 1 stays stable!)
inline WbPolarTriple wb_get_polar_triple_s(int polar_mode, int it, int total_iters,
                                           double safety_factor = WB_POLAR_SAFETY_FP16,
                                           bool apply_on_last = true) {
  static constexpr WbPolarTriple kJordan = {3.4445, -4.7750, 2.0315};
  static constexpr WbPolarTriple kYou[5] = {
      {4.0848, -6.8946, 2.9270},
      {3.9505, -6.3029, 2.6377},
      {3.7418, -5.5913, 2.3037},
      {2.8769, -3.1427, 1.2046},
      {2.8366, -3.0525, 1.2012},
  };
  static constexpr WbPolarTriple kPE[7] = {
      {8.28721201814563,   -23.595886519098837, 17.300387312530933},
      {4.107059111542203,   -2.9478499167379106, 0.5448431082926601},
      {3.9486908534822946,  -2.908902115962949,  0.5518191394370137},
      {3.3184196573706015,  -2.488488024314874,  0.51004894012372},
      {2.300652019954817,   -1.6689039845747493, 0.4188073119525673},
      {1.891301407787398,   -1.2679958271945868, 0.37680408948524835},
      {1.875,               -1.25,               0.375},
  };
  if (polar_mode <= WB_POLAR_MODE_JORDAN) return kJordan;
  if (polar_mode == WB_POLAR_MODE_YOU) {
    const int idx = (it < 0) ? 0 : (it > 4 ? 4 : it);
    return kYou[idx];
  }
  const int start = (total_iters < 5) ? (5 - total_iters) : 0;
  int idx = start + it;
  if (idx < 0) idx = 0;
  if (idx > 6) idx = 6;
  WbPolarTriple t = kPE[idx];
  if (safety_factor > 1.0 && (apply_on_last || it < total_iters - 1)) {
    const double s1 = safety_factor;
    const double s3 = s1 * s1 * s1;
    const double s5 = s3 * s1 * s1;
    t.a /= s1;
    t.b /= s3;
    t.c /= s5;
  }
  return t;
}

// Rectangular (alpha = max(M,N)/min(M,N) > 1) -> Gram Newton-Schulz; Square (M == N) -> SYRK/HERK Standard NS
inline bool wb_polar_should_use_gram(uint32_t M, uint32_t N) {
  return (M != N);
}

// Default midpoint restart bitmask for Gram Newton-Schulz (reset_indices = [2], i.e. 1-based t = 3)
inline uint32_t wb_polar_default_reset_mask(int total_iters) {
  return (total_iters >= 4) ? (1U << 2) : 0U;
}

// Metal 4 dispatch helpers for Phase 12 SYRK & Gram-NS kernels
inline WbDispatchSpec wb_dispatch_syrk_m4(uint32_t G) {
  return {{wb_herk_tri_tiles(G, WB_M4_BM), 1U, 1U}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_sym_mm_add_m4(uint32_t G, uint32_t planes) {
  return {{wb_herk_tri_tiles(G, WB_M4_BM), 1U, planes}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_add_eye(uint32_t G) {
  return {{wb_ceil_div(G, 16U), wb_ceil_div(G, 16U), 1U}, {16U, 16U, 1U}, false};
}
)ABI12";
}

// ============================================================================
// 2. Exact FP64 Reference for wedderburn_cpu.h (Gram-NS + NH12 Diagnostics)
//    Strictly -fno-exceptions -fno-rtti safe!
// ============================================================================
inline std::string emit_v12_cpu_ref() {
  return R"CPU12(
// ============================================================================
// Phase 12 (v0.12): Exact FP64 Gram Newton-Schulz (d in {1, 2, 4}) with
// Midpoint Restart + AOL R_0 Reuse + Nakatsukasa-Higham (2012) Stability Audit
// ============================================================================
namespace wb_cpu {

struct WbNH12PolarMetrics {
  double orth_err;     // ||U^* U - I_G||_F / sqrt(d * G) (or U U^* for wide)
  double bwd_res;      // ||A - U H||_F / ||A||_F  (Nakatsukasa & Higham 2012 Eq. 2.1a)
  double herm_asym;    // ||H - H^*||_max
  double min_h_diag;   // min real diagonal entry of H (quick PSD sanity check)
};

// Exact FP64 Gram Newton-Schulz over division algebra D (d=1: R, d=2: C, d=4: H).
// Reuses R_0 directly when aol_precond == true. Never folds +a_t I into Z_t.
inline void wb_polar_gram_div_fp64(int d, const double* M, double* U, uint32_t Ka, uint32_t Na,
                                   int polar_mode, int iters, bool aol_precond,
                                   uint32_t reset_mask = (1U << 2),
                                   double safety_init = 1.0,
                                   double ns_eps = 1e-7,
                                   bool skip_norm = false) {
  const size_t pl = size_t(Ka) * size_t(Na);
  std::vector<double> X(size_t(d) * pl, 0.0);
  if (skip_norm) {
    std::copy(M, M + size_t(d) * pl, X.begin());
  } else {
    double sum_sq = 0.0;
    for (size_t i = 0; i < size_t(d) * pl; ++i) sum_sq += M[i] * M[i];
    const double fn = std::sqrt(double(d) * sum_sq);
    if (fn < 1e-30) {
      std::fill(U, U + size_t(d) * pl, 0.0);
      return;
    }
    const double inv_f = 1.0 / (fn * (aol_precond ? 1.0 : safety_init) + ns_eps);
    for (size_t i = 0; i < size_t(d) * pl; ++i) X[i] = M[i] * inv_f;
  }

  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const size_t plG = size_t(G) * size_t(G);
  std::vector<double> R(size_t(d) * plG, 0.0), R2(size_t(d) * plG, 0.0),
                      Z(size_t(d) * plG, 0.0), Q(size_t(d) * plG, 0.0),
                      Qn(size_t(d) * plG, 0.0), RZ(size_t(d) * plG, 0.0),
                      Rn(size_t(d) * plG, 0.0), Xn(size_t(d) * pl, 0.0);

  auto mul_elem = [&](const double* a, const double* b, double* out) {
    if (d == 1) {
      out[0] = a[0] * b[0];
    } else if (d == 2) {
      out[0] = a[0] * b[0] - a[1] * b[1];
      out[1] = a[0] * b[1] + a[1] * b[0];
    } else {
      out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
      out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
      out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
      out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
    }
  };

  auto compute_gram = [&]() {
    std::fill(R.begin(), R.end(), 0.0);
    for (uint32_t i = 0; i < G; ++i) {
      for (uint32_t j = i; j < G; ++j) {
        double acc[4] = {0, 0, 0, 0};
        const uint32_t Klen = wide ? Na : Ka;
        for (uint32_t k = 0; k < Klen; ++k) {
          double xa[4], xb[4], pr[4];
          const size_t pi = wide ? (size_t(i) * Na + k) : (size_t(k) * Na + i);
          const size_t pj = wide ? (size_t(j) * Na + k) : (size_t(k) * Na + j);
          for (int p = 0; p < d; ++p) {
            if (wide) {
              xa[p] = X[size_t(p) * pl + pi];
              xb[p] = (p == 0) ? X[pj] : -X[size_t(p) * pl + pj];
            } else {
              xa[p] = (p == 0) ? X[pi] : -X[size_t(p) * pl + pi];
              xb[p] = X[size_t(p) * pl + pj];
            }
          }
          mul_elem(xa, xb, pr);
          for (int p = 0; p < d; ++p) acc[p] += pr[p];
        }
        const size_t pu = size_t(i) * G + j, pl_i = size_t(j) * G + i;
        if (i == j) {
          R[pu] = acc[0];
          for (int p = 1; p < d; ++p) R[size_t(p) * plG + pu] = 0.0;
        } else {
          for (int p = 0; p < d; ++p) {
            R[size_t(p) * plG + pu] = acc[p];
            R[size_t(p) * plG + pl_i] = (p == 0) ? acc[p] : -acc[p];
          }
        }
      }
    }
  };

  auto alg_matmul = [&](const std::vector<double>& P, const std::vector<double>& B,
                        std::vector<double>& Out, uint32_t m, uint32_t n, uint32_t k) {
    const size_t plP = size_t(m) * k, plB = size_t(k) * n, plO = size_t(m) * n;
    std::fill(Out.begin(), Out.end(), 0.0);
    for (uint32_t i = 0; i < m; ++i) {
      for (uint32_t l = 0; l < k; ++l) {
        double a[4];
        const size_t pp = size_t(i) * k + l;
        for (int p = 0; p < d; ++p) a[p] = P[size_t(p) * plP + pp];
        for (uint32_t j = 0; j < n; ++j) {
          double b[4], pr[4];
          const size_t pb = size_t(l) * n + j, po = size_t(i) * n + j;
          for (int p = 0; p < d; ++p) b[p] = B[size_t(p) * plB + pb];
          mul_elem(a, b, pr);
          for (int p = 0; p < d; ++p) Out[size_t(p) * plO + po] += pr[p];
        }
      }
    }
  };

  compute_gram();
  if (aol_precond) {
    const double aol_safe = (safety_init > 0.0) ? safety_init : 1.01;
    std::vector<double> s_aol(G, 0.0);
    for (uint32_t i = 0; i < G; ++i) {
      double rs = 0.0;
      for (uint32_t j = 0; j < G; ++j) {
        double n2 = 0.0;
        const size_t pa = size_t(i) * G + j;
        for (int p = 0; p < d; ++p) { double v = R[size_t(p) * plG + pa]; n2 += v * v; }
        rs += std::sqrt(n2);
      }
      s_aol[i] = (rs > 1e-12) ? (1.0 / (std::sqrt(rs) * aol_safe)) : 0.0;
    }
    for (int p = 0; p < d; ++p) {
      for (uint32_t i = 0; i < G; ++i)
        for (uint32_t j = 0; j < G; ++j)
          R[size_t(p) * plG + size_t(i) * G + j] *= s_aol[i] * s_aol[j];
      for (uint32_t r = 0; r < Ka; ++r)
        for (uint32_t c = 0; c < Na; ++c)
          X[size_t(p) * pl + size_t(r) * Na + c] *= s_aol[wide ? r : c];
    }
  }

  bool q_is_eye = true;
  for (int it = 0; it < iters; ++it) {
    const bool do_reset = (it > 0) && (it < 31) && ((reset_mask & (1U << it)) != 0U);
    if (do_reset && !q_is_eye) {
      if (wide) alg_matmul(Q, X, Xn, Ka, Na, Ka);
      else      alg_matmul(X, Q, Xn, Ka, Na, Na);
      X.swap(Xn);
      compute_gram();
      q_is_eye = true;
    }

    const WbPolarTriple c = wb_get_polar_triple(polar_mode, it, iters, true);
    // Z = b_t * R + c_t * R^2  (never fold +a_t I into Z!)
    alg_matmul(R, R, R2, G, G, G);
    for (size_t i = 0; i < R.size(); ++i) Z[i] = c.b * R[i] + c.c * R2[i];

    // Q = Q * Z + a_t * Q (or Z + a_t * I when Q == I)
    if (q_is_eye) {
      Q = Z;
      for (uint32_t i = 0; i < G; ++i) Q[size_t(i) * G + i] += c.a;
      q_is_eye = false;
    } else {
      alg_matmul(Q, Z, Qn, G, G, G);
      for (size_t i = 0; i < Q.size(); ++i) Q[i] = c.a * Q[i] + Qn[i];
    }

    // Update R only if another step remains without an immediate reset
    const bool next_is_reset = (it + 1 < iters) && ((it + 1) < 31) && ((reset_mask & (1U << (it + 1))) != 0U);
    if (it < iters - 1 && !next_is_reset) {
      alg_matmul(R, Z, RZ, G, G, G);
      for (size_t i = 0; i < R.size(); ++i) RZ[i] = c.a * R[i] + RZ[i];
      alg_matmul(Z, RZ, Rn, G, G, G);
      for (size_t i = 0; i < R.size(); ++i) R[i] = c.a * RZ[i] + Rn[i];
    }
  }

  if (!q_is_eye) {
    if (wide) alg_matmul(Q, X, Xn, Ka, Na, Ka);
    else      alg_matmul(X, Q, Xn, Ka, Na, Na);
    std::copy(Xn.begin(), Xn.end(), U);
  } else {
    std::copy(X.begin(), X.end(), U);
  }
}

inline void wb_polar_gram_r_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                 int polar_mode, int iters, bool aol_precond,
                                 uint32_t reset_mask = (1U << 2), double safety_init = 1.0,
                                 double ns_eps = 1e-7, bool skip_norm = false) {
  wb_polar_gram_div_fp64(1, M, U, Ka, Na, polar_mode, iters, aol_precond, reset_mask, safety_init, ns_eps, skip_norm);
}
inline void wb_polar_gram_c_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                 int polar_mode, int iters, bool aol_precond,
                                 uint32_t reset_mask = (1U << 2), double safety_init = 1.0,
                                 double ns_eps = 1e-7, bool skip_norm = false) {
  wb_polar_gram_div_fp64(2, M, U, Ka, Na, polar_mode, iters, aol_precond, reset_mask, safety_init, ns_eps, skip_norm);
}
inline void wb_polar_gram_h_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                 int polar_mode, int iters, bool aol_precond,
                                 uint32_t reset_mask = (1U << 2), double safety_init = 1.0,
                                 double ns_eps = 1e-7, bool skip_norm = false) {
  wb_polar_gram_div_fp64(4, M, U, Ka, Na, polar_mode, iters, aol_precond, reset_mask, safety_init, ns_eps, skip_norm);
}

// Compute Nakatsukasa & Higham (2012) orthogonality & polar backward stability metrics in FP64
inline WbNH12PolarMetrics wb_nh12_polar_metrics_fp64(int d, const double* A, const double* U,
                                                     uint32_t Ka, uint32_t Na) {
  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const uint32_t Klen = wide ? Na : Ka;
  const size_t pl = size_t(Ka) * size_t(Na), plG = size_t(G) * size_t(G);

  auto mul_elem = [&](const double* a, const double* b, double* out) {
    if (d == 1) {
      out[0] = a[0] * b[0];
    } else if (d == 2) {
      out[0] = a[0] * b[0] - a[1] * b[1];
      out[1] = a[0] * b[1] + a[1] * b[0];
    } else {
      out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
      out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
      out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
      out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
    }
  };

  // 1. Orthogonality error: ||U U^* - I||_F / sqrt(G) (algebraic Frobenius = real-embedded / sqrt(d))
  double orth_sq = 0.0;
  std::vector<double> Hraw(size_t(d) * plG, 0.0);
  for (uint32_t i = 0; i < G; ++i) {
    for (uint32_t j = 0; j < G; ++j) {
      double acc_u[4] = {0, 0, 0, 0}, acc_h[4] = {0, 0, 0, 0};
      for (uint32_t k = 0; k < Klen; ++k) {
        double ua[4], ub[4], aa[4], pr[4];
        const size_t pi = wide ? (size_t(i) * Na + k) : (size_t(k) * Na + i);
        const size_t pj = wide ? (size_t(j) * Na + k) : (size_t(k) * Na + j);
        for (int p = 0; p < d; ++p) {
          if (wide) {
            ua[p] = U[size_t(p) * pl + pi];
            aa[p] = A[size_t(p) * pl + pi];
            ub[p] = (p == 0) ? U[pj] : -U[size_t(p) * pl + pj];
          } else {
            ua[p] = (p == 0) ? U[pi] : -U[size_t(p) * pl + pi];
            ub[p] = U[size_t(p) * pl + pj];
            aa[p] = A[size_t(p) * pl + pj];
          }
        }
        mul_elem(ua, ub, pr);
        for (int p = 0; p < d; ++p) acc_u[p] += pr[p];
        if (wide) mul_elem(aa, ub, pr);
        else      mul_elem(ua, aa, pr);
        for (int p = 0; p < d; ++p) acc_h[p] += pr[p];
      }
      if (i == j) acc_u[0] -= 1.0;
      for (int p = 0; p < d; ++p) orth_sq += acc_u[p] * acc_u[p];
      for (int p = 0; p < d; ++p) Hraw[size_t(p) * plG + size_t(i) * G + j] = acc_h[p];
    }
  }

  // Symmetrize H = 0.5 * (Hraw + Hraw^*) per Nakatsukasa & Higham (2012) Sec. 2
  std::vector<double> H(size_t(d) * plG, 0.0);
  double herm_asym = 0.0, min_h_diag = 1e300;
  for (uint32_t i = 0; i < G; ++i) {
    for (uint32_t j = 0; j < G; ++j) {
      for (int p = 0; p < d; ++p) {
        const double hij = Hraw[size_t(p) * plG + size_t(i) * G + j];
        const double hji = Hraw[size_t(p) * plG + size_t(j) * G + i];
        const double conj_ji = (p == 0) ? hji : -hji;
        const double diff = std::abs(hij - conj_ji);
        if (diff > herm_asym) herm_asym = diff;
        H[size_t(p) * plG + size_t(i) * G + j] = 0.5 * (hij + conj_ji);
      }
      if (i == j) {
        const double hd = H[size_t(i) * G + i];
        if (hd < min_h_diag) min_h_diag = hd;
      }
    }
  }

  // Backward residual: ||A - H U||_F / ||A||_F (wide) or ||A - U H||_F / ||A||_F (tall)
  double res_sq = 0.0, a_sq = 0.0;
  for (uint32_t r = 0; r < Ka; ++r) {
    for (uint32_t c = 0; c < Na; ++c) {
      double acc[4] = {0, 0, 0, 0};
      for (uint32_t k = 0; k < G; ++k) {
        double lhs[4], rhs[4], pr[4];
        if (wide) {
          for (int p = 0; p < d; ++p) {
            lhs[p] = H[size_t(p) * plG + size_t(r) * G + k];
            rhs[p] = U[size_t(p) * pl + size_t(k) * Na + c];
          }
        } else {
          for (int p = 0; p < d; ++p) {
            lhs[p] = U[size_t(p) * pl + size_t(r) * Na + k];
            rhs[p] = H[size_t(p) * plG + size_t(k) * G + c];
          }
        }
        mul_elem(lhs, rhs, pr);
        for (int p = 0; p < d; ++p) acc[p] += pr[p];
      }
      for (int p = 0; p < d; ++p) {
        const double av = A[size_t(p) * pl + size_t(r) * Na + c];
        const double dv = av - acc[p];
        res_sq += dv * dv;
        a_sq += av * av;
      }
    }
  }

  WbNH12PolarMetrics m;
  m.orth_err = std::sqrt(orth_sq / double(G));
  m.bwd_res = (a_sq > 1e-30) ? std::sqrt(res_sq / a_sq) : 0.0;
  m.herm_asym = herm_asym;
  m.min_h_diag = (G > 0) ? min_h_diag : 0.0;
  return m;
}

}  // namespace wb_cpu
)CPU12";
}

// ============================================================================
// 3. Apple Metal 4 Gram-NS Kernels (d in {1, 2, 4}: r, c, h)
//    - wb_polar_add_eye_{r,c,h}_{f32_f16,f32}: Q = Z + a_t * I in FP32 (never modifies Z!)
//    - wb_polar_sym_mm_add_{r,c,h}_{m4_fp16,fp32}: upper-triangle Out = b_t*C_f + c_t*(P*Q)
//      with FP32 accumulation + exact conjugate lower-triangle mirror + dual FP32/FP16 write!
// ============================================================================
inline void emit_gram_ns_v12_metal_leaf(std::ostringstream& out,
                                        const std::string& slug,
                                        int d,
                                        const BilinearPlan& sp) {
  auto terms_fwd = polar_v08::extract_stable_terms(sp.U, sp.V, sp.W, d);

  out << "// ============================================================================\n"
      << "// Phase 12 (v0.12): Gram Newton-Schulz Kernels for `" << slug << "` (d=" << d << ")\n"
      << "// ============================================================================\n\n";

  // 1. Q = Z + a_t * I in FP32 (keeps Z untouched; never folds +a_t I into FP16 Z!)
  for (int with_h = 0; with_h < 2; ++with_h) {
    out << "kernel void wb_polar_add_eye_" << slug << (with_h ? "_f32_f16" : "_f32") << "(\n"
        << "    device const float* Z_f [[buffer(0)]],\n"
        << "    device float* Q_f [[buffer(1)]],\n";
    if (with_h) {
      out << "    device half* Q_h [[buffer(2)]],\n"
          << "    constant WbPolarStepParams& p [[buffer(3)]],\n";
    } else {
      out << "    constant WbPolarStepParams& p [[buffer(2)]],\n";
    }
    out << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint G = p.M, r = gid.y, c = gid.x;\n"
        << "  if (r >= G || c >= G) return;\n"
        << "  const ulong strideG = ulong(G) * ulong(G);\n"
        << "  const ulong pos = ulong(r) * ulong(G) + ulong(c);\n"
        << "  const float add_d = (r == c) ? p.a_t : 0.0f;\n";
    for (int pl = 0; pl < d; ++pl) {
      out << "  { const ulong off = " << pl << "UL * strideG + pos; const float v = Z_f[off]"
          << (pl == 0 ? " + add_d" : "") << "; Q_f[off] = v;";
      if (with_h) out << " Q_h[off] = half(v);";
      out << " }\n";
    }
    out << "}\n\n";
  }

  // 2. Upper-triangle Hermitian/Symmetric Out = b_t * C_f + c_t * (P * Q) -> (Out_f, Out_h)
  //    Drives Z = b_t R + c_t R^2, Q = a_t Q + Q Z, RZ = a_t R + R Z, R = a_t RZ + Z (RZ)!
  //    Note: Out_f / Out_h must NOT alias P, Q, or C_f (use ping-pong GxG buffers).
  out << "#if __METAL_VERSION__ >= 400\n\n";
  for (int fp16 = 0; fp16 < 2; ++fp16) {
    const std::string ty = fp16 ? "half" : "float";
    const std::string sfx = fp16 ? "_m4_fp16" : "_fp32";
    out << "kernel void wb_polar_sym_mm_add_" << slug << sfx << "(\n"
        << "    device " << ty << "* P_in [[buffer(0)]],\n"
        << "    device " << ty << "* Q_in [[buffer(1)]],\n"
        << "    device float* C_f [[buffer(2)]],\n"
        << "    device float* Out_f [[buffer(3)]],\n";
    if (fp16) {
      out << "    device half* Out_h [[buffer(4)]],\n"
          << "    constant WbPolarStepParams& p [[buffer(5)]],\n";
    } else {
      out << "    constant WbPolarStepParams& p [[buffer(4)]],\n";
    }
    out << "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        << "    uint lane [[thread_index_in_simdgroup]]) {\n"
        << "  const int G = int(p.M);\n"
        << "  const int plane_out = int(tgid.z);\n"
        << "  if (plane_out >= " << d << ") return;\n";
    polar_v08::detail::emit_m4_tri_decode(out);
    out << "  const ulong strideA = ulong(G) * ulong(G);\n"
        << "  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);\n"
        << "  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
        << "  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
        << "  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n"
        << "  auto mkA = [&](int comp) {\n"
        << "    auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(P_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));\n"
        << "    return t.slice(0, row0);\n"
        << "  };\n"
        << "  auto mkB = [&](int comp) {\n"
        << "    auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(Q_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));\n"
        << "    return t.slice(col0, 0);\n"
        << "  };\n"
        << "  auto sA0 = mkA(0), sB0 = mkB(0);\n"
        << "  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  bool has_neg = false;\n";
    polar_v08::detail::emit_m4_terms_switch(out, terms_fwd, d, "  ");
    out << "  const float b_t = p.b_t, c_t = p.c_t;\n"
        << "  auto cC = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  if (b_t != 0.0f) {\n"
        << "    auto tCf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));\n"
        << "    cC.load(tCf.slice(col0, row0));\n"
        << "  }\n"
        << "  #pragma clang loop unroll(full)\n"
        << "  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {\n"
        << "    if (c_pos.is_valid_element(i)) {\n"
        << "      const float pq = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];\n"
        << "      c_pos[i] = (b_t == 0.0f) ? (c_t * pq) : (b_t * cC[i] + c_t * pq);\n"
        << "    }\n"
        << "  }\n";
    polar_v08::detail::emit_m4_herm_mirror_store(out, true, "Out_f", fp16 != 0, "Out_h", true);
    out << "}\n\n";
  }
  out << "#endif  // __METAL_VERSION__ >= 400\n\n";
}

// ============================================================================
// 4. Portable CUDA/WMMA Gram-NS Kernels (d in {1, 2, 4}: r, c, h)
// ============================================================================
inline void emit_gram_ns_v12_cuda_leaf(std::ostringstream& out,
                                       const std::string& slug,
                                       int d,
                                       const BilinearPlan& sp) {
  auto terms_fwd = polar_v08::extract_stable_terms(sp.U, sp.V, sp.W, d);

  out << "// ----------------------------------------------------------------------------\n"
      << "// Phase 12 (v0.12) CUDA: Gram Newton-Schulz Kernels for `" << slug << "` (d=" << d << ")\n"
      << "// ----------------------------------------------------------------------------\n\n";

  // 1. Q = Z + a_t * I in FP32
  out << "__global__ void wb_cuda_polar_add_eye_" << slug << "_f32_f16(\n"
      << "    const float* __restrict__ Z_f, float* __restrict__ Q_f, __half* __restrict__ Q_h, WbPolarStepParams p) {\n"
      << "  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= G || c >= G) return;\n"
      << "  const size_t strideG = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);\n"
      << "  const float add_d = (r == c) ? p.a_t : 0.0f;\n";
  for (int pl = 0; pl < d; ++pl) {
    out << "  { const size_t off = " << pl << "ULL * strideG + pos; const float v = Z_f[off]"
        << (pl == 0 ? " + add_d" : "") << "; Q_f[off] = v; if (Q_h) Q_h[off] = __float2half(v); }\n";
  }
  out << "}\n\n";

  // 2. Upper-triangle Hermitian/Symmetric Out = b_t * C_f + c_t * (P * Q) -> (Out_f, Out_h)
  for (int wmma_mode = 0; wmma_mode < 2; ++wmma_mode) {
    const bool wmma = (wmma_mode > 0);
    const std::string ty = wmma ? "__half" : "float";
    const std::string sfx = wmma ? "_wmma_f16" : "_fp32";
    const int TILE = wmma ? 64 : 32;

    out << "__global__ void wb_cuda_polar_sym_mm_add_" << slug << sfx << "(\n"
        << "    const " << ty << "* __restrict__ P_in, const " << ty << "* __restrict__ Q_in,\n"
        << "    const float* __restrict__ C_f, float* __restrict__ Out_f, __half* __restrict__ Out_h, WbPolarStepParams p) {\n"
        << "  const uint32_t G = p.M;\n"
        << "  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);\n"
        << "  if (plane_out >= " << d << ") return;\n";
    polar_v08::cu_detail::emit_cu_tri_decode(out, TILE);
    out << "  const size_t strideA = size_t(G) * size_t(G);\n"
        << "  const " << ty << "* L_buf = P_in; const " << ty << "* R_buf = Q_in;\n"
        << "  const size_t strideL = strideA, strideR = strideA;\n"
        << "  const bool tA = false, tB = false;\n";
    if (!wmma) {
      out << "  __shared__ float sA[32][17];\n"
          << "  __shared__ float sB[16][33];\n"
          << "  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;\n";
    } else {
      out << "  const int tid = int(threadIdx.x);\n"
          << "  const int wid = tid >> 5;\n"
          << "  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;\n"
          << "  __shared__ __half sA[64][24];\n"
          << "  __shared__ __half sB[16][72];\n"
          << "  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;\n"
          << "  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);\n"
          << "  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);\n"
          << "  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);\n"
          << "  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);\n"
          << "  bool has_neg = false;\n";
    }
    polar_v08::cu_detail::emit_cu_gemm_plane_loop(out, terms_fwd, d, wmma_mode, "  ");
    if (!wmma) {
      out << "  const size_t base_p = size_t(plane_out) * strideA;\n"
          << "  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};\n"
          << "  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {\n"
          << "    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;\n"
          << "    if (gr < int(G) && gc < int(G)) {\n"
          << "      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);\n"
          << "      const float raw_v = (p.b_t == 0.0f) ? (p.c_t * vals[dr][dc]) : (p.b_t * C_f[off_u] + p.c_t * vals[dr][dc]);\n"
          << "      if (tx > ty || gr < gc) {\n"
          << "        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);\n"
          << "        const float mv = (plane_out == 0) ? raw_v : -raw_v;\n"
          << "        if (Out_f) { Out_f[off_u] = raw_v; Out_f[off_l] = mv; }\n"
          << "        if (Out_h) { Out_h[off_u] = __float2half(raw_v); Out_h[off_l] = __float2half(mv); }\n"
          << "      } else if (gr == gc) {\n"
          << "        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;\n"
          << "        if (Out_f) Out_f[off_u] = dv;\n"
          << "        if (Out_h) Out_h[off_u] = __float2half(dv);\n"
          << "      }\n"
          << "    }\n"
          << "  }\n";
    } else {
      out << "  __shared__ float sC[64][64];\n"
          << "  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);\n"
          << "  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);\n"
          << "  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);\n"
          << "  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);\n"
          << "  __syncthreads();\n"
          << "  float pos_reg[32];\n"
          << "  for (int step = 0; step < 32; ++step) {\n"
          << "    const int idx = tid + step * 128;\n"
          << "    pos_reg[step] = sC[idx >> 6][idx & 63];\n"
          << "  }\n"
          << "  if (has_neg) {\n"
          << "    __syncthreads();\n"
          << "    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);\n"
          << "    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);\n"
          << "    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);\n"
          << "    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);\n"
          << "    __syncthreads();\n"
          << "    for (int step = 0; step < 32; ++step) {\n"
          << "      const int idx = tid + step * 128;\n"
          << "      pos_reg[step] -= sC[idx >> 6][idx & 63];\n"
          << "    }\n"
          << "  }\n"
          << "  const size_t base_p = size_t(plane_out) * strideA;\n"
          << "  for (int step = 0; step < 32; ++step) {\n"
          << "    const int idx = tid + step * 128;\n"
          << "    const int lr = idx >> 6, lc = idx & 63;\n"
          << "    const int gr = row0 + lr, gc = col0 + lc;\n"
          << "    if (gr < int(G) && gc < int(G)) {\n"
          << "      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);\n"
          << "      const float raw_v = (p.b_t == 0.0f) ? (p.c_t * pos_reg[step]) : (p.b_t * C_f[off_u] + p.c_t * pos_reg[step]);\n"
          << "      if (tx > ty || gr < gc) {\n"
          << "        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);\n"
          << "        const float mv = (plane_out == 0) ? raw_v : -raw_v;\n"
          << "        if (Out_f) { Out_f[off_u] = raw_v; Out_f[off_l] = mv; }\n"
          << "        if (Out_h) { Out_h[off_u] = __float2half(raw_v); Out_h[off_l] = __float2half(mv); }\n"
          << "      } else if (gr == gc) {\n"
          << "        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;\n"
          << "        if (Out_f) Out_f[off_u] = dv;\n"
          << "        if (Out_h) Out_h[off_u] = __float2half(dv);\n"
          << "      }\n"
          << "    }\n"
          << "  }\n";
    }
    out << "}\n\n";
  }
}

}  // namespace gram_ns_v12
}  // namespace wb
