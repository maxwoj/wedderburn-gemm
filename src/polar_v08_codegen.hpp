#pragma once
// wedderburn-gemm — Phase 8 (v0.8): Native Hermitian HERK/HERSQ, Fused AOL_QuatH/AOL_C,
// and Fused In-Register Parameterized Polar Express Codegen (Apple Metal 4 + Portable CUDA)
// Origin: [OUR IDEA: wedderburn-gemm]
// Provenance:
//   - Polar Express minimax quintics (Amsel et al., arXiv:2505.16932, ICLR 2026) +
//     CirnoMars Exp 046 T<5 tail-alignment & 1.01 low-precision safety scaling.
//   - Turbo-Muon AOL (arXiv:2512.04632) + CirnoMars Exp 046 exact division-algebra
//     quaternion/complex Gershgorin row scaling AOL_QuatH / AOL_C.
//   - Exact 1D triangular-tile (tx >= ty) HERK/HERSQ/polar_b kernels with in-kernel
//     conjugate lower-triangle mirror (||A - A^*||_max == 0.0, ~46%-48% FLOP cut).

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {
namespace polar_v08 {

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
        if (ai != -1) throw std::runtime_error("Non-monomial U in polar_v08");
        ai = i; ua = U(r, i);
      }
      if (std::abs(V(r, i)) > 1e-12) {
        if (bj != -1) throw std::runtime_error("Non-monomial V in polar_v08");
        bj = i; vb = V(r, i);
      }
    }
    for (int k = 0; k < d; ++k) {
      double wk = W(r, k);
      if (std::abs(wk) > 1e-12) per_out[k].push_back({ai, bj, ua * vb * wk});
    }
  }
  return per_out;
}

// ============================================================================
// 1. Shared ABI Additions for wedderburn_abi.h (C++20 / MSL / CUDA)
// ============================================================================
inline std::string emit_polar_v08_abi_structs() {
  return R"ABI(
// Phase 8 (v0.8) + Phase 11 (v0.11): Parameterized Polar Express / HERK / AOL / Soft Musec ABI
struct WbPolarStepParams {
  uint32_t M;      // output rows (G for HERK/HERSQ/polar_b; Ka for polar_x)
  uint32_t N;      // output cols (G for HERK/HERSQ/polar_b; Na for polar_x)
  uint32_t K;      // reduction dim (Na for wide HERK, Ka for tall HERK; G for HERSQ/polar_b/polar_x)
  uint32_t tall;   // 0 = wide (Ka <= Na, A=X*X*, Xn=aX+BX); 1 = tall (Ka > Na, A=X^*X, Xn=aX+XB)
  float    a_t;    // linear coeff a_t
  float    b_t;    // quadratic coeff b_t
  float    c_t;    // quartic coeff c_t
  float    safety; // AOL safety divisor (default 1.01f) or init safety
#if defined(__METAL_VERSION__)
  float    diag_shift;        // Phase 11 (v0.11): Soft Musec diagonal shift (+d^2 I) in HERK
#else
  float    diag_shift = 0.0f; // Phase 11 (v0.11): Soft Musec diagonal shift (+d^2 I) in HERK (0 = v0.10 bit-exact)
#endif
};
)ABI";
}

inline std::string emit_polar_v08_abi_host_helpers() {
  return R"HOST(
// Phase 8 (v0.8): Polar Express (arXiv:2505.16932) & Jordan Coefficient Helper + Dispatch Grids
struct WbPolarTriple {
  double a, b, c;
};

// polar_mode:
//   0 = Jordan fixed (3.4445, -4.7750, 2.0315)
//   1 = Polar Express (v0.8..v0.11: l=1e-3, tail-aligned for T<5, s=1.01 on it < T-1)
//   2 = Polar Express FP16-safe (v0.12 Dao-AILab MIT: s=1.05 on ALL iters -> (a/s, b/s^3, c/s^5))
//   3 = YouJiacheng 5-step Muon coefficients
inline WbPolarTriple wb_get_polar_triple(int polar_mode, int it, int total_iters, bool apply_safety = true) {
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
  if (polar_mode <= 0) return kJordan;
  if (polar_mode == 3) {
    const int idx = (it < 0) ? 0 : (it > 4 ? 4 : it);
    return kYou[idx];
  }
  const int start = (total_iters < 5) ? (5 - total_iters) : 0;
  int idx = start + it;
  if (idx < 0) idx = 0;
  if (idx > 6) idx = 6;
  WbPolarTriple t = kPE[idx];
  if (polar_mode == 2) {
    if (apply_safety) {
      constexpr double s1 = 1.05;
      constexpr double s3 = s1 * s1 * s1;
      constexpr double s5 = s3 * s1 * s1;
      t.a /= s1;
      t.b /= s3;
      t.c /= s5;
    }
    return t;
  }
  if (apply_safety && it < total_iters - 1) {
    constexpr double s1 = 1.01;
    constexpr double s3 = s1 * s1 * s1;
    constexpr double s5 = s3 * s1 * s1;
    t.a /= s1;
    t.b /= s3;
    t.c /= s5;
  }
  return t;
}

// 1D upper-triangle tile count for G x G Hermitian kernels (tile_x >= tile_y)
inline uint32_t wb_herk_tri_tiles(uint32_t G, uint32_t tile = WB_M4_BM) {
  const uint32_t nt = wb_ceil_div(G, tile);
  return (nt * (nt + 1U)) / 2U;
}
inline WbDispatchSpec wb_dispatch_herk_m4(uint32_t G, uint32_t planes) {
  return {{wb_herk_tri_tiles(G, WB_M4_BM), 1U, planes}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_b_m4(uint32_t G, uint32_t planes) {
  return {{wb_herk_tri_tiles(G, WB_M4_BM), 1U, planes}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_x_m4(uint32_t M, uint32_t N, uint32_t planes) {
  return {{wb_ceil_div(N, WB_M4_BN), wb_ceil_div(M, WB_M4_BM), planes}, {128U, 1U, 1U}, false};
}
inline WbDispatchSpec wb_dispatch_polar_aol_scales(uint32_t G) {
  return {{G, 1U, 1U}, {256U, 1U, 1U}, false};
}
)HOST";
}

// ============================================================================
// 2. Exact FP64 Reference Helpers for wedderburn_cpu.h (H & C Polar Express + AOL)
// ============================================================================
inline std::string emit_polar_v08_cpu_ref() {
  return R"CPU(
// ============================================================================
// Phase 8 (v0.8): Exact FP64 Reference — Polar Express + AOL_QuatH / AOL_C
// Matches CirnoMars Exp 046 PolarIterQuatHFP64 bit-for-bit (< 1e-14).
// ============================================================================
namespace wb_cpu {

inline void wb_polar_iter_div_fp64(int d, const double* M, double* U, uint32_t Ka, uint32_t Na,
                                   int polar_mode, int iters, bool aol_precond,
                                   double safety_init = 1.01,
                                   double* out_post_aol_spec = nullptr,
                                   double* out_lemma1_tr = nullptr) {
  const size_t pl = size_t(Ka) * size_t(Na);
  double sum_sq = 0.0;
  for (size_t i = 0; i < size_t(d) * pl; ++i) sum_sq += M[i] * M[i];
  const double fn = std::sqrt(double(d) * sum_sq);
  if (fn < 1e-12) {
    std::fill(U, U + size_t(d) * pl, 0.0);
    if (out_post_aol_spec) *out_post_aol_spec = 0.0;
    if (out_lemma1_tr) *out_lemma1_tr = 0.0;
    return;
  }
  const double inv_f = 1.0 / (fn * (aol_precond ? 1.0 : safety_init) + 1e-12);
  std::vector<double> X(size_t(d) * pl, 0.0);
  for (size_t i = 0; i < size_t(d) * pl; ++i) X[i] = M[i] * inv_f;

  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const size_t plA = size_t(G) * size_t(G);
  std::vector<double> A(size_t(d) * plA, 0.0), A2(size_t(d) * plA, 0.0),
                      B(size_t(d) * plA, 0.0), Xn(size_t(d) * pl, 0.0);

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
    std::fill(A.begin(), A.end(), 0.0);
    if (wide) {
      for (uint32_t i = 0; i < G; ++i) {
        for (uint32_t j = i; j < G; ++j) {
          double acc[4] = {0, 0, 0, 0};
          for (uint32_t k = 0; k < Na; ++k) {
            double xa[4], xb[4], pr[4];
            size_t pi = size_t(i) * Na + k, pj = size_t(j) * Na + k;
            for (int p = 0; p < d; ++p) {
              xa[p] = X[size_t(p) * pl + pi];
              xb[p] = (p == 0) ? X[pj] : -X[size_t(p) * pl + pj];
            }
            mul_elem(xa, xb, pr);
            for (int p = 0; p < d; ++p) acc[p] += pr[p];
          }
          size_t pu = size_t(i) * G + j, pl_idx = size_t(j) * G + i;
          if (i == j) {
            A[pu] = acc[0];
            for (int p = 1; p < d; ++p) A[size_t(p) * plA + pu] = 0.0;
          } else {
            for (int p = 0; p < d; ++p) {
              A[size_t(p) * plA + pu] = acc[p];
              A[size_t(p) * plA + pl_idx] = (p == 0) ? acc[p] : -acc[p];
            }
          }
        }
      }
    } else {
      for (uint32_t i = 0; i < G; ++i) {
        for (uint32_t j = i; j < G; ++j) {
          double acc[4] = {0, 0, 0, 0};
          for (uint32_t k = 0; k < Ka; ++k) {
            double xa[4], xb[4], pr[4];
            size_t pi = size_t(k) * Na + i, pj = size_t(k) * Na + j;
            for (int p = 0; p < d; ++p) {
              xa[p] = (p == 0) ? X[pi] : -X[size_t(p) * pl + pi];
              xb[p] = X[size_t(p) * pl + pj];
            }
            mul_elem(xa, xb, pr);
            for (int p = 0; p < d; ++p) acc[p] += pr[p];
          }
          size_t pu = size_t(i) * G + j, pl_idx = size_t(j) * G + i;
          if (i == j) {
            A[pu] = acc[0];
            for (int p = 1; p < d; ++p) A[size_t(p) * plA + pu] = 0.0;
          } else {
            for (int p = 0; p < d; ++p) {
              A[size_t(p) * plA + pu] = acc[p];
              A[size_t(p) * plA + pl_idx] = (p == 0) ? acc[p] : -acc[p];
            }
          }
        }
      }
    }
  };

  auto alg_matmul = [&](const std::vector<double>& P, const std::vector<double>& Q,
                        std::vector<double>& R, uint32_t m, uint32_t n, uint32_t k) {
    const size_t plP = size_t(m) * k, plQ = size_t(k) * n, plR = size_t(m) * n;
    std::fill(R.begin(), R.end(), 0.0);
    for (uint32_t i = 0; i < m; ++i) {
      for (uint32_t l = 0; l < k; ++l) {
        double a[4];
        size_t pp = size_t(i) * k + l;
        for (int p = 0; p < d; ++p) a[p] = P[size_t(p) * plP + pp];
        for (uint32_t j = 0; j < n; ++j) {
          double b[4], pr[4];
          size_t pq = size_t(l) * n + j, p_out = size_t(i) * n + j;
          for (int p = 0; p < d; ++p) b[p] = Q[size_t(p) * plQ + pq];
          mul_elem(a, b, pr);
          for (int p = 0; p < d; ++p) R[size_t(p) * plR + p_out] += pr[p];
        }
      }
    }
  };

  bool have_A = false;
  if (aol_precond) {
    compute_gram();
    std::vector<double> s_aol(G, 0.0);
    for (uint32_t i = 0; i < G; ++i) {
      double rs = 0.0;
      for (uint32_t j = 0; j < G; ++j) {
        double n2 = 0.0;
        size_t pa = size_t(i) * G + j;
        for (int p = 0; p < d; ++p) { double v = A[size_t(p) * plA + pa]; n2 += v * v; }
        rs += std::sqrt(n2);
      }
      s_aol[i] = (rs > 1e-12) ? (1.0 / (std::sqrt(rs) * safety_init)) : 0.0;
    }
    for (int p = 0; p < d; ++p) {
      for (uint32_t i = 0; i < G; ++i)
        for (uint32_t j = 0; j < G; ++j)
          A[size_t(p) * plA + size_t(i) * G + j] *= s_aol[i] * s_aol[j];
      for (uint32_t r = 0; r < Ka; ++r)
        for (uint32_t c = 0; c < Na; ++c)
          X[size_t(p) * pl + size_t(r) * Na + c] *= s_aol[wide ? r : c];
    }
    if (out_post_aol_spec) {
      std::vector<double> v(size_t(d) * G, 0.0), w(size_t(d) * G, 0.0);
      for (uint32_t i = 0; i < G; ++i) {
        v[i] = 1.0;
        if (d >= 2) v[G + i] = 0.1 * double((i % 5) - 2);
        if (d == 4) { v[2*G + i] = -0.2 * double((i % 3) - 1); v[3*G + i] = 0.15; }
      }
      auto nrm = [&](const std::vector<double>& z) {
        double s = 0.0; for (double x : z) s += x * x; return std::sqrt(s);
      };
      double n0 = std::max(1e-30, nrm(v));
      for (double& x : v) x /= n0;
      double lam = 0.0;
      for (int it = 0; it < 60; ++it) {
        std::fill(w.begin(), w.end(), 0.0);
        for (uint32_t i = 0; i < G; ++i) {
          for (uint32_t j = 0; j < G; ++j) {
            double a[4], vj[4], pr[4];
            size_t pa = size_t(i) * G + j;
            for (int p = 0; p < d; ++p) { a[p] = A[size_t(p) * plA + pa]; vj[p] = v[size_t(p) * G + j]; }
            mul_elem(a, vj, pr);
            for (int p = 0; p < d; ++p) w[size_t(p) * G + i] += pr[p];
          }
        }
        lam = nrm(w);
        if (lam < 1e-30) break;
        for (size_t i = 0; i < v.size(); ++i) v[i] = w[i] / lam;
      }
      *out_post_aol_spec = std::sqrt(std::max(0.0, lam));
    }
    have_A = true;
  }

  for (int it = 0; it < iters; ++it) {
    const WbPolarTriple c = wb_get_polar_triple(polar_mode, it, iters, true);
    if (!have_A) compute_gram();
    have_A = false;
    alg_matmul(A, A, A2, G, G, G);
    for (size_t i = 0; i < A.size(); ++i) B[i] = c.b * A[i] + c.c * A2[i];
    if (wide) alg_matmul(B, X, Xn, Ka, Na, Ka);
    else      alg_matmul(X, B, Xn, Ka, Na, Na);
    for (size_t i = 0; i < X.size(); ++i) X[i] = c.a * X[i] + Xn[i];
  }

  std::copy(X.begin(), X.end(), U);
  if (out_lemma1_tr) {
    double tr = 0.0;
    for (size_t i = 0; i < size_t(d) * pl; ++i) tr += U[i] * M[i];
    *out_lemma1_tr = tr;
  }
}

inline void wb_polar_express_h_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                    int polar_mode, int iters, bool aol_precond,
                                    double safety_init = 1.01,
                                    double* out_post_aol_spec = nullptr,
                                    double* out_lemma1_tr = nullptr) {
  wb_polar_iter_div_fp64(4, M, U, Ka, Na, polar_mode, iters, aol_precond, safety_init,
                         out_post_aol_spec, out_lemma1_tr);
}

inline void wb_polar_express_r_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                    int polar_mode, int iters, bool aol_precond,
                                    double safety_init = 1.0,
                                    double* out_post_aol_spec = nullptr,
                                    double* out_lemma1_tr = nullptr) {
  wb_polar_iter_div_fp64(1, M, U, Ka, Na, polar_mode, iters, aol_precond, safety_init,
                         out_post_aol_spec, out_lemma1_tr);
}

inline void wb_polar_express_c_fp64(const double* M, double* U, uint32_t Ka, uint32_t Na,
                                    int polar_mode, int iters, bool aol_precond,
                                    double safety_init = 1.01,
                                    double* out_post_aol_spec = nullptr,
                                    double* out_lemma1_tr = nullptr) {
  wb_polar_iter_div_fp64(2, M, U, Ka, Na, polar_mode, iters, aol_precond, safety_init,
                         out_post_aol_spec, out_lemma1_tr);
}

}  // namespace wb_cpu
)CPU";
}

// ============================================================================
// 3. Apple Metal 4 Codegen (HERK, HERSQ, AOL, Fused In-Register Polar Express)
// ============================================================================
namespace detail {

inline void emit_m4_terms_switch(std::ostringstream& out,
                                 const std::vector<std::vector<StableTerm>>& terms,
                                 int d, const char* indent) {
  out << indent << "switch (plane_out) {\n";
  for (int k = 0; k < d; ++k) {
    std::vector<StableTerm> pos, neg;
    for (const auto& t : terms[k]) {
      if (t.coeff > 0.0) pos.push_back(t);
      else               neg.push_back(t);
    }
    out << indent << "  case " << k << ": {\n";
    if (!pos.empty()) {
      for (size_t idx = 0; idx < pos.size(); ++idx) {
        out << indent << "    { auto sA = mkA(" << pos[idx].a_plane << "); auto sB = mkB("
            << pos[idx].b_plane << "); " << (idx == 0 ? "op_mul" : "op_acc")
            << ".run(sA, sB, c_pos); }\n";
      }
    } else {
      out << indent << "    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) if (c_pos.is_valid_element(i)) c_pos[i] = 0.0f;\n";
    }
    if (!neg.empty()) {
      out << indent << "    has_neg = true;\n";
      for (size_t idx = 0; idx < neg.size(); ++idx) {
        out << indent << "    { auto sA = mkA(" << neg[idx].a_plane << "); auto sB = mkB("
            << neg[idx].b_plane << "); " << (idx == 0 ? "op_mul" : "op_acc")
            << ".run(sA, sB, c_neg); }\n";
      }
    }
    out << indent << "    break;\n"
        << indent << "  }\n";
  }
  out << indent << "}\n";
}

inline void emit_m4_tri_decode(std::ostringstream& out) {
  out << "  const uint nt = uint((G + 63) / 64);\n"
      << "  uint ty = 0u, rem = tgid.x, row_len = nt;\n"
      << "  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }\n"
      << "  const uint tx = ty + rem;\n"
      << "  const int row0 = int(ty) * 64, col0 = int(tx) * 64;\n"
      << "  if (row0 >= G || col0 >= G) return;\n";
}

inline void emit_m4_herm_mirror_store(std::ostringstream& out,
                                      bool write_f32, const char* dst_f32,
                                      bool write_f16, const char* dst_f16,
                                      bool add_diag_shift = false) {
  out << "  threadgroup float sTile[64 * 64];\n"
      << "  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(\n"
      << "      sTile, dextents<int32_t, 2>(64, 64));\n"
      << "  c_pos.store(tTile);\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  const int tid = int(sg_id) * 32 + int(lane);\n"
      << "  const ulong base_p = ulong(plane_out) * strideA;\n"
      << "  #pragma clang loop unroll(full)\n"
      << "  for (int step = 0; step < 32; ++step) {\n"
      << "    const int idx = tid + step * 128;\n"
      << "    const int lr = idx >> 6, lc = idx & 63;\n"
      << "    const int gr = row0 + lr, gc = col0 + lc;\n"
      << "    if (gr < G && gc < G) {\n"
      << "      if (tx > ty || gr < gc) {\n"
      << "        const float v = sTile[idx];\n"
      << "        const float mv = (plane_out == 0) ? v : -v;\n"
      << "        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);\n"
      << "        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);\n";
  if (write_f32) {
    out << "        " << dst_f32 << "[off_u] = v;\n"
        << "        " << dst_f32 << "[off_l] = mv;\n";
  }
  if (write_f16) {
    out << "        " << dst_f16 << "[off_u] = half(v);\n"
        << "        " << dst_f16 << "[off_l] = half(mv);\n";
  }
  out << "      } else if (gr == gc) {\n"
      << "        const float v = (plane_out == 0) ? (sTile[idx]" << (add_diag_shift ? " + p.diag_shift" : "") << ") : 0.0f;\n"
      << "        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);\n";
  if (write_f32) out << "        " << dst_f32 << "[off_d] = v;\n";
  if (write_f16) out << "        " << dst_f16 << "[off_d] = half(v);\n";
  out << "      }\n"
      << "    }\n"
      << "  }\n";
}

}  // namespace detail

// Emit all Phase 8 (v0.8) Metal kernels for a direct division leaf (H: d=4, C: d=2)
inline void emit_polar_v08_metal_leaf(std::ostringstream& out,
                                      const std::string& slug,
                                      int d,
                                      const BilinearPlan& sp) {
  auto terms_fwd = extract_stable_terms(sp.U, sp.V, sp.W, d);
  auto terms_dA  = extract_stable_terms(sp.W, sp.V, sp.U, d);  // A = X * X^* (wide, transB=true)
  auto terms_dB  = extract_stable_terms(sp.U, sp.W, sp.V, d);  // A = X^* * X (tall, transA=true)

  out << "// ============================================================================\n"
      << "// Phase 8 (v0.8): HERK / HERSQ / AOL / Fused Polar Express for `" << slug << "` (d=" << d << ")\n"
      << "// ============================================================================\n\n";

  // 1. Single-pass Frobenius Polar Init: W (FP32) -> X_f (FP32) + X_h (FP16)
  const char* eps_lit = (d == 1) ? "1e-7f" : "1e-12f";
  out << "kernel void wb_polar_init_" << slug << "_f32_f16(\n"
      << "    device const float* W [[buffer(0)]],\n"
      << "    device const float* sum_sq_buf [[buffer(1)]],\n"
      << "    device float* X_f [[buffer(2)]],\n"
      << "    device half* X_h [[buffer(3)]],\n"
      << "    constant WbPolarStepParams& p [[buffer(4)]],\n"
      << "    uint gid [[thread_position_in_grid]]) {\n"
      << "  const ulong total = " << d << "UL * ulong(p.M) * ulong(p.N);\n"
      << "  if (ulong(gid) >= total) return;\n"
      << "  const float fnorm = sqrt(" << d << ".0f * max(sum_sq_buf[0], 0.0f));\n"
      << "  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + " << eps_lit << "));\n"
      << "  const float v = W[gid] * inv_f;\n"
      << "  X_f[gid] = v;\n"
      << "  X_h[gid] = half(v);\n"
      << "}\n\n"
      << "kernel void wb_polar_init_" << slug << "_f32(\n"
      << "    device const float* W [[buffer(0)]],\n"
      << "    device const float* sum_sq_buf [[buffer(1)]],\n"
      << "    device float* X_f [[buffer(2)]],\n"
      << "    constant WbPolarStepParams& p [[buffer(3)]],\n"
      << "    uint gid [[thread_position_in_grid]]) {\n"
      << "  const ulong total = " << d << "UL * ulong(p.M) * ulong(p.N);\n"
      << "  if (ulong(gid) >= total) return;\n"
      << "  const float fnorm = sqrt(" << d << ".0f * max(sum_sq_buf[0], 0.0f));\n"
      << "  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + " << eps_lit << "));\n"
      << "  X_f[gid] = W[gid] * inv_f;\n"
      << "}\n\n";

  // 2. Fused AOL Preconditioner: scales + apply_a + apply_x (FP32 and FP32+FP16)
  out << "kernel void wb_polar_aol_scales_" << slug << "_f32(\n"
      << "    device const float* A0 [[buffer(0)]],\n"
      << "    device float* s_out [[buffer(1)]],\n"
      << "    constant WbPolarStepParams& p [[buffer(2)]],\n"
      << "    uint tgid [[threadgroup_position_in_grid]],\n"
      << "    uint tid [[thread_index_in_threadgroup]]) {\n"
      << "  const uint G = p.M;\n"
      << "  const uint row = tgid;\n"
      << "  if (row >= G) return;\n"
      << "  const ulong strideA = ulong(G) * ulong(G);\n"
      << "  const ulong row_base = ulong(row) * ulong(G);\n"
      << "  float acc = 0.0f;\n"
      << "  for (uint j = tid; j < G; j += 256u) {\n"
      << "    const ulong off = row_base + ulong(j);\n"
      << "    float n2 = 0.0f;\n";
  for (int c = 0; c < d; ++c) {
    out << "    { const float v = A0[" << c << "UL * strideA + off]; n2 += v * v; }\n";
  }
  out << "    acc += sqrt(n2);\n"
      << "  }\n"
      << "  threadgroup float sh[256];\n"
      << "  sh[tid] = acc;\n"
      << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  for (uint stride = 128u; stride > 0u; stride >>= 1u) {\n"
      << "    if (tid < stride) sh[tid] += sh[tid + stride];\n"
      << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
      << "  }\n"
      << "  if (tid == 0u) {\n"
      << "    const float r_i = sh[0];\n"
      << "    s_out[row] = (r_i > 1e-12f) ? (rsqrt(r_i) / p.safety) : 0.0f;\n"
      << "  }\n"
      << "}\n\n";

  for (int with_h = 0; with_h < 2; ++with_h) {
    out << "kernel void wb_polar_aol_apply_a_" << slug << (with_h ? "_f32_f16" : "_f32") << "(\n"
        << "    device float* A_f [[buffer(0)]],\n";
    if (with_h) out << "    device half* A_h [[buffer(1)]],\n";
    out << "    device const float* s [[buffer(" << (with_h ? 2 : 1) << ")]],\n"
        << "    constant WbPolarStepParams& p [[buffer(" << (with_h ? 3 : 2) << ")]],\n"
        << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint G = p.M, r = gid.y, c = gid.x;\n"
        << "  if (r >= G || c >= G) return;\n"
        << "  const float sc = s[r] * s[c];\n"
        << "  const ulong strideA = ulong(G) * ulong(G);\n"
        << "  const ulong pos = ulong(r) * ulong(G) + ulong(c);\n";
    for (int p = 0; p < d; ++p) {
      out << "  { const ulong off = " << p << "UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v;";
      if (with_h) out << " A_h[off] = half(v);";
      out << " }\n";
    }
    out << "}\n\n";

    out << "kernel void wb_polar_aol_apply_x_" << slug << (with_h ? "_f32_f16" : "_f32") << "(\n"
        << "    device float* X_f [[buffer(0)]],\n";
    if (with_h) out << "    device half* X_h [[buffer(1)]],\n";
    out << "    device const float* s [[buffer(" << (with_h ? 2 : 1) << ")]],\n"
        << "    constant WbPolarStepParams& p [[buffer(" << (with_h ? 3 : 2) << ")]],\n"
        << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;\n"
        << "  if (r >= R || c >= C) return;\n"
        << "  const float sc = (p.tall == 0u) ? s[r] : s[c];\n"
        << "  const ulong strideX = ulong(R) * ulong(C);\n"
        << "  const ulong pos = ulong(r) * ulong(C) + ulong(c);\n";
    for (int p = 0; p < d; ++p) {
      out << "  { const ulong off = " << p << "UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v;";
      if (with_h) out << " X_h[off] = half(v);";
      out << " }\n";
    }
    out << "}\n\n";
  }

  // 3. Metal 4 Upper-Triangle HERK, HERSQ, Fused Polar B, and Fused Polar X
  out << "#if __METAL_VERSION__ >= 400\n\n";

  for (int fp16 = 0; fp16 < 2; ++fp16) {
    const std::string ty = fp16 ? "half" : "float";
    const std::string sfx = fp16 ? "_m4_fp16" : "_fp32";

    // 3a. wb_herk_{h,c}_{m4_fp16,fp32} (or wb_syrk_r_{m4_fp16,fp32} for d==1): Upper-triangle A = X*X^* or X^*X + exact mirror
    const char* herk_pfx = (d == 1) ? "wb_syrk_" : "wb_herk_";
    out << "kernel void " << herk_pfx << slug << sfx << "(\n"
        << "    device " << ty << "* X [[buffer(0)]],\n"
        << "    device float* A_f [[buffer(1)]],\n";
    if (fp16) {
      out << "    device half* A_h [[buffer(2)]],\n"
          << "    constant WbPolarStepParams& p [[buffer(3)]],\n";
    } else {
      out << "    constant WbPolarStepParams& p [[buffer(2)]],\n";
    }
    out << "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        << "    uint lane [[thread_index_in_simdgroup]]) {\n"
        << "  const int G = int(p.M), K = int(p.K);\n"
        << "  const int plane_out = int(tgid.z);\n"
        << "  if (plane_out >= " << d << ") return;\n";
    detail::emit_m4_tri_decode(out);
    out << "  const ulong strideX = ulong(G) * ulong(K);\n"
        << "  const ulong strideA = ulong(G) * ulong(G);\n"
        << "  if (p.tall == 0u) {\n"
        << "    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);\n"
        << "    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
        << "    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
        << "    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n"
        << "    auto mkA = [&](int comp) {\n"
        << "      auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));\n"
        << "      return t.slice(0, row0);\n"
        << "    };\n"
        << "    auto mkB = [&](int comp) {\n"
        << "      auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));\n"
        << "      return t.slice(0, col0);\n"
        << "    };\n"
        << "    auto sA0 = mkA(0), sB0 = mkB(0);\n"
        << "    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "    bool has_neg = false;\n";
    detail::emit_m4_terms_switch(out, terms_dA, d, "    ");
    out << "    if (has_neg) {\n"
        << "      #pragma clang loop unroll(full)\n"
        << "      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)\n"
        << "        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];\n"
        << "    }\n";
    detail::emit_m4_herm_mirror_store(out, true, "A_f", fp16 != 0, "A_h", true);
    out << "  } else {\n"
        << "    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);\n"
        << "    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
        << "    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
        << "    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n"
        << "    auto mkA = [&](int comp) {\n"
        << "      auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));\n"
        << "      return t.slice(row0, 0);\n"
        << "    };\n"
        << "    auto mkB = [&](int comp) {\n"
        << "      auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));\n"
        << "      return t.slice(col0, 0);\n"
        << "    };\n"
        << "    auto sA0 = mkA(0), sB0 = mkB(0);\n"
        << "    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "    bool has_neg = false;\n";
    detail::emit_m4_terms_switch(out, terms_dB, d, "    ");
    out << "    if (has_neg) {\n"
        << "      #pragma clang loop unroll(full)\n"
        << "      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)\n"
        << "        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];\n"
        << "    }\n";
    detail::emit_m4_herm_mirror_store(out, true, "A_f", fp16 != 0, "A_h", true);
    out << "  }\n"
        << "}\n\n";

    // 3b. wb_hersq_{h,c}_{m4_fp16,fp32}: Upper-triangle Hermitian square A^2 = A * A + exact mirror
    out << "kernel void wb_hersq_" << slug << sfx << "(\n"
        << "    device " << ty << "* A [[buffer(0)]],\n"
        << "    device float* A2_f [[buffer(1)]],\n"
        << "    constant WbPolarStepParams& p [[buffer(2)]],\n"
        << "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        << "    uint lane [[thread_index_in_simdgroup]]) {\n"
        << "  const int G = int(p.M);\n"
        << "  const int plane_out = int(tgid.z);\n"
        << "  if (plane_out >= " << d << ") return;\n";
    detail::emit_m4_tri_decode(out);
    out << "  const ulong strideA = ulong(G) * ulong(G);\n"
        << "  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);\n"
        << "  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
        << "  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
        << "  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n"
        << "  auto mkA = [&](int comp) {\n"
        << "    auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));\n"
        << "    return t.slice(0, row0);\n"
        << "  };\n"
        << "  auto mkB = [&](int comp) {\n"
        << "    auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));\n"
        << "    return t.slice(col0, 0);\n"
        << "  };\n"
        << "  auto sA0 = mkA(0), sB0 = mkB(0);\n"
        << "  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  bool has_neg = false;\n";
    detail::emit_m4_terms_switch(out, terms_fwd, d, "  ");
    out << "  if (has_neg) {\n"
        << "    #pragma clang loop unroll(full)\n"
        << "    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)\n"
        << "      if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];\n"
        << "  }\n";
    detail::emit_m4_herm_mirror_store(out, true, "A2_f", false, "");
    out << "}\n\n";

    // 3c. wb_polar_b_{h,c}_{m4_fp16,fp32}: Upper-triangle fused B = b_t * A + c_t * A^2 (+ conjugate mirror!)
    out << "kernel void wb_polar_b_" << slug << sfx << "(\n";
    if (fp16) {
      out << "    device half* A_h [[buffer(0)]],\n"
          << "    device float* A_f [[buffer(1)]],\n"
          << "    device half* B_h [[buffer(2)]],\n"
          << "    constant WbPolarStepParams& p [[buffer(3)]],\n";
    } else {
      out << "    device float* A_f [[buffer(0)]],\n"
          << "    device float* B_f [[buffer(1)]],\n"
          << "    constant WbPolarStepParams& p [[buffer(2)]],\n";
    }
    out << "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        << "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        << "    uint lane [[thread_index_in_simdgroup]]) {\n"
        << "  const int G = int(p.M);\n"
        << "  const int plane_out = int(tgid.z);\n"
        << "  if (plane_out >= " << d << ") return;\n";
    detail::emit_m4_tri_decode(out);
    out << "  const ulong strideA = ulong(G) * ulong(G);\n"
        << "  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);\n"
        << "  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
        << "  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
        << "  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n"
        << "  auto mkA = [&](int comp) {\n"
        << "    auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>("
        << (fp16 ? "A_h" : "A_f") << " + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));\n"
        << "    return t.slice(0, row0);\n"
        << "  };\n"
        << "  auto mkB = [&](int comp) {\n"
        << "    auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>("
        << (fp16 ? "A_h" : "A_f") << " + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));\n"
        << "    return t.slice(col0, 0);\n"
        << "  };\n"
        << "  auto sA0 = mkA(0), sB0 = mkB(0);\n"
        << "  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  bool has_neg = false;\n";
    detail::emit_m4_terms_switch(out, terms_fwd, d, "  ");
    out << "  auto tAf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));\n"
        << "  auto cA = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  cA.load(tAf.slice(col0, row0));\n"
        << "  const float b_t = p.b_t, c_t = p.c_t;\n"
        << "  #pragma clang loop unroll(full)\n"
        << "  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {\n"
        << "    if (c_pos.is_valid_element(i)) {\n"
        << "      const float a2 = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];\n"
        << "      c_pos[i] = b_t * cA[i] + c_t * a2;\n"
        << "    }\n"
        << "  }\n";
    if (fp16) detail::emit_m4_herm_mirror_store(out, false, "", true, "B_h");
    else      detail::emit_m4_herm_mirror_store(out, true, "B_f", false, "");
    out << "}\n\n";

    // 3d. wb_polar_x_{h,c}_{m4_fp16,fp32}: Fused X_next = a_t * X + (B*X or X*B) -> (X_fo, X_ho)
    out << "kernel void wb_polar_x_" << slug << sfx << "(\n";
    if (fp16) {
      out << "    device half* B_h [[buffer(0)]],\n"
          << "    device half* X_hi [[buffer(1)]],\n"
          << "    device float* X_fi [[buffer(2)]],\n"
          << "    device float* X_fo [[buffer(3)]],\n"
          << "    device half* X_ho [[buffer(4)]],\n"
          << "    constant WbPolarStepParams& p [[buffer(5)]],\n";
    } else {
      out << "    device float* B_f [[buffer(0)]],\n"
          << "    device float* X_fi [[buffer(1)]],\n"
          << "    device float* X_fo [[buffer(2)]],\n"
          << "    constant WbPolarStepParams& p [[buffer(3)]],\n";
    }
    out << "    uint3 tgid [[threadgroup_position_in_grid]]) {\n"
        << "  const int M = int(p.M), N = int(p.N), K = int(p.K);\n"
        << "  const int plane_out = int(tgid.z);\n"
        << "  if (plane_out >= " << d << ") return;\n"
        << "  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;\n"
        << "  if (row0 >= M || col0 >= N) return;\n"
        << "  const ulong strideX = ulong(M) * ulong(N);\n"
        << "  const ulong strideB = ulong(K) * ulong(K);\n"
        << "  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);\n"
        << "  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
        << "  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;\n"
        << "  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;\n"
        << "  const bool is_tall = (p.tall != 0u);\n"
        << "  device " << ty << "* L_buf = is_tall ? " << (fp16 ? "X_hi" : "X_fi") << " : " << (fp16 ? "B_h" : "B_f") << ";\n"
        << "  device " << ty << "* R_buf = is_tall ? " << (fp16 ? "B_h" : "B_f") << " : " << (fp16 ? "X_hi" : "X_fi") << ";\n"
        << "  const ulong strideL = is_tall ? strideX : strideB;\n"
        << "  const ulong strideR = is_tall ? strideB : strideX;\n"
        << "  auto mkA = [&](int comp) {\n"
        << "    auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(L_buf + ulong(comp) * strideL, dextents<int32_t, 2>(K, M));\n"
        << "    return t.slice(0, row0);\n"
        << "  };\n"
        << "  auto mkB = [&](int comp) {\n"
        << "    auto t = tensor<device " << ty << ", dextents<int32_t, 2>, tensor_inline>(R_buf + ulong(comp) * strideR, dextents<int32_t, 2>(N, K));\n"
        << "    return t.slice(col0, 0);\n"
        << "  };\n"
        << "  auto sA0 = mkA(0), sB0 = mkB(0);\n"
        << "  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  bool has_neg = false;\n";
    detail::emit_m4_terms_switch(out, terms_fwd, d, "  ");
    out << "  auto tXfo = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fo + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));\n"
        << "  const float a_t = p.a_t;\n"
        << "  auto cX = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
        << "  if (a_t != 0.0f) {\n"
        << "    auto tXfi = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fi + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));\n"
        << "    cX.load(tXfi.slice(col0, row0));\n"
        << "  }\n";
    if (fp16) {
      out << "  auto tXho = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X_ho + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));\n"
          << "  auto cXh = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), half>();\n"
          << "  #pragma clang loop unroll(full)\n"
          << "  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {\n"
          << "    if (c_pos.is_valid_element(i)) {\n"
          << "      const float bx = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];\n"
          << "      const float v = (a_t == 0.0f) ? bx : (a_t * cX[i] + bx);\n"
          << "      c_pos[i] = v;\n"
          << "      cXh[i] = half(v);\n"
          << "    }\n"
          << "  }\n"
          << "  c_pos.store(tXfo.slice(col0, row0));\n"
          << "  cXh.store(tXho.slice(col0, row0));\n";
    } else {
      out << "  #pragma clang loop unroll(full)\n"
          << "  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {\n"
          << "    if (c_pos.is_valid_element(i)) {\n"
          << "      const float bx = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];\n"
          << "      c_pos[i] = (a_t == 0.0f) ? bx : (a_t * cX[i] + bx);\n"
          << "    }\n"
          << "  }\n"
          << "  c_pos.store(tXfo.slice(col0, row0));\n";
    }
    out << "}\n\n";
  }

  out << "#endif  // __METAL_VERSION__ >= 400\n\n";
}

// ============================================================================
// 4. Portable Zero-Dependency CUDA/PTX Codegen (P2: HERK, HERSQ, AOL, Polar Express)
//    Shares exact WbPolarStepParams ABI & SoA layout; works on sm_70..sm_120 (B200)
//    AND under our C++20 -Werror std::barrier WMMA host mock!
// ============================================================================
namespace cu_detail {

inline void emit_cu_tri_decode(std::ostringstream& out, int tile) {
  out << "  const uint32_t nt = (G + " << (tile - 1) << "U) / " << tile << "U;\n"
      << "  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;\n"
      << "  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }\n"
      << "  const uint32_t tx = ty + rem;\n"
      << "  const int row0 = int(ty) * " << tile << ", col0 = int(tx) * " << tile << ";\n"
      << "  if (row0 >= int(G) || col0 >= int(G)) return;\n";
}

inline void emit_cu_gemm_plane_loop(std::ostringstream& out,
                                    const std::vector<std::vector<StableTerm>>& terms,
                                    int d, int wmma_mode, const char* indent) {
  if (wmma_mode == 0) {
    // 32x32 FP32 tiled accumulation into acc[2][2] (256 threads = 16x16)
    out << indent << "auto run_term = [&](int ap, int bp, float sgn) {\n"
        << indent << "  const float* Ap = L_buf + size_t(ap) * strideL;\n"
        << indent << "  const float* Bp = R_buf + size_t(bp) * strideR;\n"
        << indent << "  for (int k0 = 0; k0 < K; k0 += 16) {\n"
        << indent << "    for (int t = 0; t < 2; ++t) {\n"
        << indent << "      int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);\n"
        << indent << "      int gr = row0 + r, gk = k0 + c;\n"
        << indent << "      sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;\n"
        << indent << "      int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;\n"
        << indent << "      sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;\n"
        << indent << "    }\n"
        << indent << "    __syncthreads();\n"
        << indent << "    for (int kk = 0; kk < 16; ++kk) {\n"
        << indent << "      float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];\n"
        << indent << "      float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];\n"
        << indent << "      acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;\n"
        << indent << "      acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;\n"
        << indent << "    }\n"
        << indent << "    __syncthreads();\n"
        << indent << "  }\n"
        << indent << "};\n";
  } else {
    const char* ty = (wmma_mode == 2) ? "__nv_bfloat16" : "__half";
    const char* cvt = (wmma_mode == 2) ? "__float2bfloat16" : "__float2half";
    // 64x64 WMMA (FP16 or BF16)->FP32 (4 warps = 128 threads, accumulates pos into c00..c11 and neg into n00..n11!)
    // Uses ONLY standard WMMA intrinsics (fill/load/mma/store) — zero fragment.x[] coupling!
    out << indent << "auto run_term = [&](int ap, int bp, float sgn) {\n"
        << indent << "  const " << ty << "* Ap = L_buf + size_t(ap) * strideL;\n"
        << indent << "  const " << ty << "* Bp = R_buf + size_t(bp) * strideR;\n"
        << indent << "  const bool is_neg = (sgn < 0.0f);\n"
        << indent << "  if (is_neg) has_neg = true;\n"
        << indent << "  for (int k0 = 0; k0 < K; k0 += 16) {\n"
        << indent << "    for (int step = 0; step < 8; ++step) {\n"
        << indent << "      int idx = tid + step * 128;\n"
        << indent << "      int ar = idx >> 4, ac = idx & 15;\n"
        << indent << "      int gr = row0 + ar, gk = k0 + ac;\n"
        << indent << "      sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : " << cvt << "(0.0f);\n"
        << indent << "      int br = idx >> 6, bc = idx & 63;\n"
        << indent << "      int bk = k0 + br, gn = col0 + bc;\n"
        << indent << "      sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : " << cvt << "(0.0f);\n"
        << indent << "    }\n"
        << indent << "    __syncthreads();\n"
        << indent << "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, " << ty << ", nvcuda::wmma::row_major> fa0, fa1;\n"
        << indent << "    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, " << ty << ", nvcuda::wmma::row_major> fb0, fb1;\n"
        << indent << "    nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);\n"
        << indent << "    nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);\n"
        << indent << "    nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);\n"
        << indent << "    nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);\n"
        << indent << "    if (!is_neg) {\n"
        << indent << "      nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);\n"
        << indent << "      nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);\n"
        << indent << "    } else {\n"
        << indent << "      nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);\n"
        << indent << "      nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);\n"
        << indent << "    }\n"
        << indent << "    __syncthreads();\n"
        << indent << "  }\n"
        << indent << "};\n";
  }
  out << indent << "switch (plane_out) {\n";
  for (int k = 0; k < d; ++k) {
    out << indent << "  case " << k << ":\n";
    for (const auto& t : terms[k]) {
      out << indent << "    run_term(" << t.a_plane << ", " << t.b_plane << ", "
          << (t.coeff > 0.0 ? "1.0f" : "-1.0f") << ");\n";
    }
    out << indent << "    break;\n";
  }
  out << indent << "}\n";
}

}  // namespace cu_detail

inline void emit_polar_v08_cuda_leaf(std::ostringstream& out,
                                     const std::string& slug,
                                     int d,
                                     const BilinearPlan& sp) {
  auto terms_fwd = extract_stable_terms(sp.U, sp.V, sp.W, d);
  auto terms_dA  = extract_stable_terms(sp.W, sp.V, sp.U, d);
  auto terms_dB  = extract_stable_terms(sp.U, sp.W, sp.V, d);

  out << "// ----------------------------------------------------------------------------\n"
      << "// Phase 8 (v0.8) CUDA: HERK / HERSQ / AOL / Fused Polar Express for `" << slug << "` (d=" << d << ")\n"
      << "// ----------------------------------------------------------------------------\n\n";

  // 1. Init & AOL kernels
  const char* cu_eps_lit = (d == 1) ? "1e-7f" : "1e-12f";
  out << "__global__ void wb_cuda_polar_init_" << slug << "_f32_f16(\n"
      << "    const float* __restrict__ W, const float* __restrict__ sum_sq_buf,\n"
      << "    float* __restrict__ X_f, __half* __restrict__ X_h, WbPolarStepParams p) {\n"
      << "  const size_t gid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);\n"
      << "  const size_t total = " << d << "ULL * size_t(p.M) * size_t(p.N);\n"
      << "  if (gid >= total) return;\n"
      << "  const float fnorm = sqrtf(" << d << ".0f * (sum_sq_buf[0] > 0.0f ? sum_sq_buf[0] : 0.0f));\n"
      << "  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + " << cu_eps_lit << "));\n"
      << "  const float v = W[gid] * inv_f;\n"
      << "  X_f[gid] = v;\n"
      << "  if (X_h) X_h[gid] = __float2half(v);\n"
      << "}\n\n";

  out << "__global__ void wb_cuda_polar_aol_scales_" << slug << "_f32(\n"
      << "    const float* __restrict__ A0, float* __restrict__ s_out, WbPolarStepParams p) {\n"
      << "  const uint32_t G = p.M, row = blockIdx.x, tid = threadIdx.x;\n"
      << "  if (row >= G) return;\n"
      << "  const size_t strideA = size_t(G) * size_t(G), row_base = size_t(row) * size_t(G);\n"
      << "  float acc = 0.0f;\n"
      << "  for (uint32_t j = tid; j < G; j += 256U) {\n"
      << "    const size_t off = row_base + size_t(j);\n"
      << "    float n2 = 0.0f;\n";
  for (int c = 0; c < d; ++c) {
    out << "    { const float v = A0[" << c << "ULL * strideA + off]; n2 += v * v; }\n";
  }
  out << "    acc += sqrtf(n2);\n"
      << "  }\n"
      << "  __shared__ float sh[256];\n"
      << "  sh[tid] = acc;\n"
      << "  __syncthreads();\n"
      << "  for (uint32_t s = 128U; s > 0U; s >>= 1U) {\n"
      << "    if (tid < s) sh[tid] += sh[tid + s];\n"
      << "    __syncthreads();\n"
      << "  }\n"
      << "  if (tid == 0U) {\n"
      << "    const float r_i = sh[0];\n"
      << "    s_out[row] = (r_i > 1e-12f) ? (1.0f / (sqrtf(r_i) * p.safety)) : 0.0f;\n"
      << "  }\n"
      << "}\n\n"
      << "__global__ void wb_cuda_polar_aol_apply_a_" << slug << "_f32_f16(\n"
      << "    float* __restrict__ A_f, __half* __restrict__ A_h, const float* __restrict__ s, WbPolarStepParams p) {\n"
      << "  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= G || c >= G) return;\n"
      << "  const float sc = s[r] * s[c];\n"
      << "  const size_t strideA = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);\n";
  for (int c = 0; c < d; ++c) {
    out << "  { const size_t off = " << c << "ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_h) A_h[off] = __float2half(v); }\n";
  }
  out << "}\n\n"
      << "__global__ void wb_cuda_polar_aol_apply_x_" << slug << "_f32_f16(\n"
      << "    float* __restrict__ X_f, __half* __restrict__ X_h, const float* __restrict__ s, WbPolarStepParams p) {\n"
      << "  const uint32_t R = p.M, C = p.N, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= R || c >= C) return;\n"
      << "  const float sc = (p.tall == 0U) ? s[r] : s[c];\n"
      << "  const size_t strideX = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c);\n";
  for (int c = 0; c < d; ++c) {
    out << "  { const size_t off = " << c << "ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_h) X_h[off] = __float2half(v); }\n";
  }
  out << "}\n\n";

  // 1b. Native BF16 Init & AOL Apply kernels (sm_80+ Ampere/Ada/Hopper/Blackwell B200)
  out << "#if WB_HAS_CUDA_BF16\n"
      << "__global__ void wb_cuda_polar_init_" << slug << "_f32_bf16(\n"
      << "    const float* __restrict__ W, const float* __restrict__ sum_sq_buf,\n"
      << "    float* __restrict__ X_f, __nv_bfloat16* __restrict__ X_bf, WbPolarStepParams p) {\n"
      << "  const size_t gid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);\n"
      << "  const size_t total = " << d << "ULL * size_t(p.M) * size_t(p.N);\n"
      << "  if (gid >= total) return;\n"
      << "  const float fnorm = sqrtf(" << d << ".0f * (sum_sq_buf[0] > 0.0f ? sum_sq_buf[0] : 0.0f));\n"
      << "  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));\n"
      << "  const float v = W[gid] * inv_f;\n"
      << "  X_f[gid] = v;\n"
      << "  if (X_bf) X_bf[gid] = __float2bfloat16(v);\n"
      << "}\n\n"
      << "__global__ void wb_cuda_polar_aol_apply_a_" << slug << "_f32_bf16(\n"
      << "    float* __restrict__ A_f, __nv_bfloat16* __restrict__ A_bf, const float* __restrict__ s, WbPolarStepParams p) {\n"
      << "  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= G || c >= G) return;\n"
      << "  const float sc = s[r] * s[c];\n"
      << "  const size_t strideA = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);\n";
  for (int c = 0; c < d; ++c) {
    out << "  { const size_t off = " << c << "ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_bf) A_bf[off] = __float2bfloat16(v); }\n";
  }
  out << "}\n\n"
      << "__global__ void wb_cuda_polar_aol_apply_x_" << slug << "_f32_bf16(\n"
      << "    float* __restrict__ X_f, __nv_bfloat16* __restrict__ X_bf, const float* __restrict__ s, WbPolarStepParams p) {\n"
      << "  const uint32_t R = p.M, C = p.N, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;\n"
      << "  if (r >= R || c >= C) return;\n"
      << "  const float sc = (p.tall == 0U) ? s[r] : s[c];\n"
      << "  const size_t strideX = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c);\n";
  for (int c = 0; c < d; ++c) {
    out << "  { const size_t off = " << c << "ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_bf) X_bf[off] = __float2bfloat16(v); }\n";
  }
  out << "}\n"
      << "#endif\n\n";

  // 2. HERK (+diag_shift), HERSQ, Polar B, Polar X in FP32, WMMA FP16, & WMMA BF16 (sm_80+)
  for (int wmma_mode = 0; wmma_mode < 3; ++wmma_mode) {
    const bool wmma = (wmma_mode > 0);
    const bool is_bf16 = (wmma_mode == 2);
    const std::string ty = is_bf16 ? "__nv_bfloat16" : (wmma ? "__half" : "float");
    const std::string low_ty = is_bf16 ? "__nv_bfloat16" : "__half";
    const std::string cvt_low = is_bf16 ? "__float2bfloat16" : "__float2half";
    const std::string sfx = is_bf16 ? "_wmma_bf16" : (wmma ? "_wmma_f16" : "_fp32");
    const int TILE = wmma ? 64 : 32;
    if (is_bf16) {
      out << "#if WB_HAS_CUDA_BF16\n";
    }

    auto emit_cu_herm_write = [&](const char* f32_ptr, const char* low_ptr, bool fuse_b, bool add_diag_shift) {
      if (!wmma) {
        out << "  const size_t base_p = size_t(plane_out) * strideA;\n"
            << "  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};\n"
            << "  for (int dr = 0; dr < 2; ++dr) {\n"
            << "    for (int dc = 0; dc < 2; ++dc) {\n"
            << "      const int gr = row0 + int(threadIdx.y) * 2 + dr;\n"
            << "      const int gc = col0 + int(threadIdx.x) * 2 + dc;\n"
            << "      if (gr < int(G) && gc < int(G)) {\n"
            << "        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);\n"
            << "        const float raw_v = " << (fuse_b ? "p.b_t * A_f[off_u] + p.c_t * vals[dr][dc]" : "vals[dr][dc]") << ";\n"
            << "        if (tx > ty || gr < gc) {\n"
            << "          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);\n"
            << "          const float mv = (plane_out == 0) ? raw_v : -raw_v;\n";
        if (f32_ptr) out << "          if (" << f32_ptr << ") { " << f32_ptr << "[off_u] = raw_v; " << f32_ptr << "[off_l] = mv; }\n";
        if (low_ptr) out << "          if (" << low_ptr << ") { " << low_ptr << "[off_u] = " << cvt_low << "(raw_v); " << low_ptr << "[off_l] = " << cvt_low << "(mv); }\n";
        out << "        } else if (gr == gc) {\n"
            << "          const float dv = (plane_out == 0) ? (raw_v" << (add_diag_shift ? " + p.diag_shift" : "") << ") : 0.0f;\n";
        if (f32_ptr) out << "          if (" << f32_ptr << ") " << f32_ptr << "[off_u] = dv;\n";
        if (low_ptr) out << "          if (" << low_ptr << ") " << low_ptr << "[off_u] = " << cvt_low << "(dv);\n";
        out << "        }\n"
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
            << "      const float raw_v = " << (fuse_b ? "p.b_t * A_f[off_u] + p.c_t * pos_reg[step]" : "pos_reg[step]") << ";\n"
            << "      if (tx > ty || gr < gc) {\n"
            << "        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);\n"
            << "        const float mv = (plane_out == 0) ? raw_v : -raw_v;\n";
        if (f32_ptr) out << "        if (" << f32_ptr << ") { " << f32_ptr << "[off_u] = raw_v; " << f32_ptr << "[off_l] = mv; }\n";
        if (low_ptr) out << "        if (" << low_ptr << ") { " << low_ptr << "[off_u] = " << cvt_low << "(raw_v); " << low_ptr << "[off_l] = " << cvt_low << "(mv); }\n";
        out << "      } else if (gr == gc) {\n"
            << "        const float dv = (plane_out == 0) ? (raw_v" << (add_diag_shift ? " + p.diag_shift" : "") << ") : 0.0f;\n";
        if (f32_ptr) out << "        if (" << f32_ptr << ") " << f32_ptr << "[off_u] = dv;\n";
        if (low_ptr) out << "        if (" << low_ptr << ") " << low_ptr << "[off_u] = " << cvt_low << "(dv);\n";
        out << "      }\n"
            << "    }\n"
            << "  }\n";
      }
    };

    auto emit_cu_preamble = [&](bool is_square) {
      if (!wmma) {
        out << "  __shared__ float sA[32][17];\n"
            << "  __shared__ float sB[16][33];\n"
            << "  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;\n";
      } else {
        out << "  const int tid = int(threadIdx.x);\n"
            << "  const int wid = tid >> 5;\n"
            << "  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;\n"
            << "  __shared__ " << ty << " sA[64][24];\n"
            << "  __shared__ " << ty << " sB[16][72];\n"
            << "  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;\n"
            << "  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);\n"
            << "  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);\n"
            << "  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);\n"
            << "  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);\n"
            << "  bool has_neg = false;\n";
      }
      (void)is_square;
    };

    // 2a. wb_cuda_herk_{h,c}_{fp32,wmma_f16,wmma_bf16} (or wb_cuda_syrk_r_* for d==1)
    const char* cu_herk_pfx = (d == 1) ? "wb_cuda_syrk_" : "wb_cuda_herk_";
    out << "__global__ void " << cu_herk_pfx << slug << sfx << "(\n"
        << "    const " << ty << "* __restrict__ X, float* __restrict__ A_f, " << low_ty << "* __restrict__ A_h, WbPolarStepParams p) {\n"
        << "  const uint32_t G = p.M;\n"
        << "  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);\n"
        << "  if (plane_out >= " << d << ") return;\n";
    cu_detail::emit_cu_tri_decode(out, TILE);
    out << "  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);\n"
        << "  const " << ty << "* L_buf = X; const " << ty << "* R_buf = X;\n"
        << "  const size_t strideL = strideX, strideR = strideX;\n"
        << "  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);\n";
    emit_cu_preamble(true);
    out << "  if (p.tall == 0U) {\n";
    cu_detail::emit_cu_gemm_plane_loop(out, terms_dA, d, wmma_mode, "    ");
    out << "  } else {\n";
    cu_detail::emit_cu_gemm_plane_loop(out, terms_dB, d, wmma_mode, "    ");
    out << "  }\n";
    emit_cu_herm_write("A_f", "A_h", false, true);
    out << "}\n\n";

    // 2b. wb_cuda_hersq_{h,c}_{fp32,wmma_f16,wmma_bf16}
    out << "__global__ void wb_cuda_hersq_" << slug << sfx << "(\n"
        << "    const " << ty << "* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {\n"
        << "  const uint32_t G = p.M;\n"
        << "  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);\n"
        << "  if (plane_out >= " << d << ") return;\n";
    cu_detail::emit_cu_tri_decode(out, TILE);
    out << "  const size_t strideA = size_t(G) * size_t(G);\n"
        << "  const " << ty << "* L_buf = A; const " << ty << "* R_buf = A;\n"
        << "  const size_t strideL = strideA, strideR = strideA;\n"
        << "  const bool tA = false, tB = false;\n";
    emit_cu_preamble(true);
    cu_detail::emit_cu_gemm_plane_loop(out, terms_fwd, d, wmma_mode, "  ");
    emit_cu_herm_write("A2_f", nullptr, false, false);
    out << "}\n\n";

    // 2c. wb_cuda_polar_b_{h,c}_{fp32,wmma_f16,wmma_bf16}
    out << "__global__ void wb_cuda_polar_b_" << slug << sfx << "(\n"
        << "    const " << ty << "* __restrict__ A_in, const float* __restrict__ A_f,\n"
        << "    float* __restrict__ B_f, " << low_ty << "* __restrict__ B_h, WbPolarStepParams p) {\n"
        << "  const uint32_t G = p.M;\n"
        << "  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);\n"
        << "  if (plane_out >= " << d << ") return;\n";
    cu_detail::emit_cu_tri_decode(out, TILE);
    out << "  const size_t strideA = size_t(G) * size_t(G);\n"
        << "  const " << ty << "* L_buf = A_in; const " << ty << "* R_buf = A_in;\n"
        << "  const size_t strideL = strideA, strideR = strideA;\n"
        << "  const bool tA = false, tB = false;\n";
    emit_cu_preamble(true);
    cu_detail::emit_cu_gemm_plane_loop(out, terms_fwd, d, wmma_mode, "  ");
    emit_cu_herm_write("B_f", "B_h", true, false);
    out << "}\n\n";

    // 2d. wb_cuda_polar_x_{h,c}_{fp32,wmma_f16,wmma_bf16}
    out << "__global__ void wb_cuda_polar_x_" << slug << sfx << "(\n"
        << "    const " << ty << "* __restrict__ B_in, const " << ty << "* __restrict__ X_in,\n"
        << "    const float* __restrict__ X_fi, float* __restrict__ X_fo, " << low_ty << "* __restrict__ X_ho, WbPolarStepParams p) {\n"
        << "  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);\n"
        << "  if (plane_out >= " << d << ") return;\n"
        << "  const int row0 = int(blockIdx.y) * " << TILE << ", col0 = int(blockIdx.x) * " << TILE << ";\n"
        << "  if (row0 >= M || col0 >= N) return;\n"
        << "  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);\n"
        << "  const bool is_tall = (p.tall != 0U);\n"
        << "  const " << ty << "* L_buf = is_tall ? X_in : B_in;\n"
        << "  const " << ty << "* R_buf = is_tall ? B_in : X_in;\n"
        << "  const size_t strideL = is_tall ? strideX : strideB;\n"
        << "  const size_t strideR = is_tall ? strideB : strideX;\n"
        << "  const bool tA = false, tB = false;\n";
    emit_cu_preamble(false);
    cu_detail::emit_cu_gemm_plane_loop(out, terms_fwd, d, wmma_mode, "  ");
    if (!wmma) {
      out << "  const size_t base_p = size_t(plane_out) * strideX;\n"
          << "  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};\n"
          << "  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {\n"
          << "    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;\n"
          << "    if (gr < M && gc < N) {\n"
          << "      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);\n"
          << "      const float v = (p.a_t == 0.0f) ? vals[dr][dc] : (p.a_t * X_fi[off] + vals[dr][dc]);\n"
          << "      X_fo[off] = v;\n"
          << "      if (X_ho) X_ho[off] = " << cvt_low << "(v);\n"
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
          << "  const size_t base_p = size_t(plane_out) * strideX;\n"
          << "  for (int step = 0; step < 32; ++step) {\n"
          << "    const int idx = tid + step * 128;\n"
          << "    const int lr = idx >> 6, lc = idx & 63;\n"
          << "    const int gr = row0 + lr, gc = col0 + lc;\n"
          << "    if (gr < M && gc < N) {\n"
          << "      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);\n"
          << "      const float v = (p.a_t == 0.0f) ? pos_reg[step] : (p.a_t * X_fi[off] + pos_reg[step]);\n"
          << "      X_fo[off] = v;\n"
          << "      if (X_ho) X_ho[off] = " << cvt_low << "(v);\n"
          << "    }\n"
          << "  }\n";
    }
    out << "}\n\n";
    if (is_bf16) {
      out << "#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800\n\n";
    }
  }
}

}  // namespace polar_v08
}  // namespace wb
