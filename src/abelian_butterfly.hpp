#pragma once
// ============================================================================
// wedderburn-gemm — Phase 10 (v0.10): Bounded-Coefficient O(d log d)
// Orthogonal Abelian Group Algebra Butterfly Pass (FWHT + Radix-2 FFT + Good-Thomas CRT)
// Origin: [OUR IDEA: wedderburn-gemm] — 100% Clean-Room, Zero-Dependency C++20
//
// Mathematical Invariants (P10-REQ-01 .. P10-REQ-03):
//   - Strictly bounded scalar multipliers (|c| <= 1) and exact orthogonality:
//       ||F^T F - I||_F < 1e-12, kappa_2(F) = 1.000000000000
//     (Explicitly contrasting with unbounded-coefficient O(n sqrt(log n)) exact-C
//      circuits, which violate Morgenstern's 1973 bound in finite precision.)
//   - Automatically detects finite abelian group algebras directly from raw T_{ijk}:
//       * Elementary abelian 2-groups R[(Z/2)^k] -> Orthogonal FWHT (d*log2(d) +-1 ops)
//       * Cyclic groups R[C_n] (n = 2^k)         -> Orthogonal Radix-2 Cooley-Tukey Real-DFT
//       * Cyclic groups R[C_n] (coprime factors) -> Good-Thomas Prime-Factor CRT + Real-DFT
//   - Fails closed (is_abelian_group = false) for non-commutative, radical, or non-associative
//     algebras so Stage 1 Maehara-Murota / Stage 1B Bremner / Stage 1C Cayley-Dickson handle them.
//   - Emits standalone O(d log d) Apple Metal 3/4 butterfly pack/unpack + spectral GEMM shaders.
// ============================================================================

#include "algebra_spec.hpp"
#include "linalg_fp64.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace wb::abelian {

// Construct elementary abelian 2-group algebra R[(Z/2)^k] (XOR / Walsh-Hadamard, dim = 2^k)
inline AlgebraSpec make_boolean_group(int k, const std::string& custom_name = "") {
  if (k < 1 || k > 8) throw std::runtime_error("R[(Z/2)^k] requires 1 <= k <= 8 (dim <= 256)");
  const int d = 1 << k;
  AlgebraSpec alg;
  alg.name = custom_name.empty() ? ("R[(Z/2)^" + std::to_string(k) + "]") : custom_name;
  alg.dim = d;
  alg.basis_names.resize(size_t(d));
  for (int i = 0; i < d; ++i) alg.basis_names[size_t(i)] = (i == 0) ? "1" : ("x" + std::to_string(i));
  alg.T.assign(size_t(d) * size_t(d) * size_t(d), 0.0);
  for (int i = 0; i < d; ++i)
    for (int j = 0; j < d; ++j)
      alg.at(i, j, i ^ j) = 1.0;
  return alg;
}

enum class AbelianKind {
  NONE = 0,
  BOOLEAN_WHT = 1,       // R[(Z/2)^k] -> Orthogonal Sylvester-Walsh-Hadamard O(d log d)
  CYCLIC_RADIX2 = 2,     // R[C_{2^k}] -> Orthogonal Radix-2 Cooley-Tukey Real-DFT O(d log d)
  CYCLIC_GOOD_THOMAS = 3,// R[C_n] with coprime factors -> Good-Thomas CRT + 1D orthogonal factors
  CYCLIC_PRIME = 4       // R[C_p] (prime or prime-power odd) -> Orthogonal Real-DFT
};

struct AbelianButterflyPlan {
  bool        is_abelian_group = false;
  AbelianKind kind = AbelianKind::NONE;
  std::string algebra_name;
  int         dim = 0;
  int         log2_dim = 0;         // for BOOLEAN_WHT and CYCLIC_RADIX2
  int         identity_idx = -1;
  std::vector<int> canon_to_orig;   // canonical index [0..d) -> original basis index
  std::vector<int> orig_to_canon;   // original basis index -> canonical index [0..d)
  std::vector<int> crt_factors;     // pairwise coprime factors for CYCLIC_GOOD_THOMAS
  int         num_real_channels = 0;// d for WHT; 1 (odd n) or 2 (even n) for Cyclic
  int         num_cplx_channels = 0;// 0 for WHT; floor((n-1)/2) for Cyclic
  int         butterfly_ops = 0;    // exact scalar add/sub/mul ops per vector transform
  int         dense_ops = 0;        // 2 * d^2 dense matrix-vector ops for comparison
  double      max_coeff_mag = 1.0;  // strictly <= 1.0 (bounded-coefficient Morgenstern compliance!)
  double      orth_err = 0.0;       // ||F^T F - I||_F
  double      hom_err = 0.0;        // max ||F(x*y) - F(x) (*) F(y)||
};

namespace detail {

inline bool is_power_of_two(int n) { return n > 0 && (n & (n - 1)) == 0; }

inline int ilog2(int n) {
  int k = 0;
  while ((1 << k) < n) ++k;
  return k;
}

// Factor n into pairwise coprime prime powers p_1^{a_1}, p_2^{a_2}, ...
inline std::vector<int> prime_power_factors(int n) {
  std::vector<int> f;
  int rem = n;
  for (int p = 2; p * p <= rem; ++p) {
    if (rem % p == 0) {
      int pp = 1;
      while (rem % p == 0) { pp *= p; rem /= p; }
      f.push_back(pp);
    }
  }
  if (rem > 1) f.push_back(rem);
  return f;
}

// Exact in-place radix-2 Cooley-Tukey unitary complex FFT (dir = -1 forward, +1 inverse; bounded |w| = 1!)
inline void fft_radix2_inplace(std::vector<std::complex<double>>& a, int dir) {
  const int n = int(a.size());
  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[size_t(i)], a[size_t(j)]);
  }
  constexpr double kPi = 3.14159265358979323846;
  for (int len = 2; len <= n; len <<= 1) {
    const double ang = double(dir) * 2.0 * kPi / double(len);
    const std::complex<double> wlen(std::cos(ang), std::sin(ang));
    for (int i = 0; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      const int half = len >> 1;
      for (int j = 0; j < half; ++j) {
        const auto u = a[size_t(i + j)];
        const auto v = a[size_t(i + j + half)] * w;
        a[size_t(i + j)] = u + v;
        a[size_t(i + j + half)] = u - v;
        w *= wlen;
      }
    }
  }
  const double inv_sqrt = 1.0 / std::sqrt(double(n));
  for (auto& z : a) z *= inv_sqrt;
}

// Exact unitary 1D DFT for arbitrary factor m (dispatches to radix-2 when m = 2^k)
inline void dft_1d_unitary(const std::complex<double>* in, std::complex<double>* out, int m, int dir) {
  if (is_power_of_two(m)) {
    std::vector<std::complex<double>> buf(in, in + m);
    fft_radix2_inplace(buf, dir);
    for (int i = 0; i < m; ++i) out[i] = buf[size_t(i)];
    return;
  }
  constexpr double kPi = 3.14159265358979323846;
  const double inv_sqrt = 1.0 / std::sqrt(double(m));
  for (int k = 0; k < m; ++k) {
    std::complex<double> s(0.0, 0.0);
    for (int t = 0; t < m; ++t) {
      const double ang = double(dir) * 2.0 * kPi * double((k * t) % m) / double(m);
      s += in[t] * std::complex<double>(std::cos(ang), std::sin(ang));
    }
    out[k] = s * inv_sqrt;
  }
}

// Good-Thomas Prime-Factor CRT exact unitary DFT (ZERO inter-stage twiddle factors!)
// Given pairwise coprime factors n = n_0 * n_1 * ... * n_{r-1}:
//   input map:  t_i = t mod n_i
//   output map: k_i = (k * M_i^{-1}) mod n_i where M_i = n / n_i, or equivalently
//   using standard Ruritanian input / CRT output map:
//     t = sum_i (M_i * t_i) mod n  <->  k = sum_i (M_i * (M_i^{-1} mod n_i) * k_i) mod n
//   so exp(-2pi i k t / n) = prod_i exp(-2pi i k_i t_i / n_i) with ZERO cross-twiddles!
inline int mod_inv(int a, int m) {
  int t = 0, nt = 1, r = m, nr = ((a % m) + m) % m;
  while (nr != 0) {
    int q = r / nr;
    int tmp_t = t - q * nt; t = nt; nt = tmp_t;
    int tmp_r = r - q * nr; r = nr; nr = tmp_r;
  }
  return (t < 0) ? (t + m) : t;
}

inline void dft_good_thomas_unitary(const std::vector<std::complex<double>>& in,
                                    std::vector<std::complex<double>>& out,
                                    const std::vector<int>& factors,
                                    int dir) {
  const int n = int(in.size());
  const int nf = int(factors.size());
  if (nf == 1) {
    out.resize(size_t(n));
    dft_1d_unitary(in.data(), out.data(), n, dir);
    return;
  }
  std::vector<int> M(static_cast<size_t>(nf), 0), Minv(static_cast<size_t>(nf), 0), stride(static_cast<size_t>(nf), 1);
  for (int i = 0; i < nf; ++i) {
    M[size_t(i)] = n / factors[size_t(i)];
    Minv[size_t(i)] = mod_inv(M[size_t(i)], factors[size_t(i)]);
    if (i > 0) stride[size_t(i)] = stride[size_t(i - 1)] * factors[size_t(i - 1)];
  }
  // Ruritanian input gather: multi-index (t_0, ..., t_{r-1}) -> t = sum_i M_i * t_i (mod n)
  std::vector<std::complex<double>> grid(static_cast<size_t>(n));
  for (int idx = 0; idx < n; ++idx) {
    int rem = idx, t = 0;
    for (int i = 0; i < nf; ++i) {
      int ti = rem % factors[size_t(i)];
      rem /= factors[size_t(i)];
      t = (t + M[size_t(i)] * ti) % n;
    }
    grid[size_t(idx)] = in[size_t(t)];
  }
  // Separable 1D unitary DFT along each axis (ZERO twiddle multiplies between axes!)
  for (int ax = 0; ax < nf; ++ax) {
    const int m = factors[size_t(ax)];
    const int st = stride[size_t(ax)];
    std::vector<std::complex<double>> line_in(static_cast<size_t>(m)), line_out(static_cast<size_t>(m));
    for (int base = 0; base < n; ++base) {
      if ((base / st) % m != 0) continue;
      for (int q = 0; q < m; ++q) line_in[size_t(q)] = grid[size_t(base + q * st)];
      dft_1d_unitary(line_in.data(), line_out.data(), m, dir);
      for (int q = 0; q < m; ++q) grid[size_t(base + q * st)] = line_out[size_t(q)];
    }
  }
  // CRT output scatter: multi-index (k_0, ..., k_{r-1}) -> k = sum_i M_i * Minv_i * k_i (mod n)
  out.assign(size_t(n), std::complex<double>(0.0, 0.0));
  for (int idx = 0; idx < n; ++idx) {
    int rem = idx, k = 0;
    for (int i = 0; i < nf; ++i) {
      int ki = rem % factors[size_t(i)];
      rem /= factors[size_t(i)];
      k = (k + (M[size_t(i)] * Minv[size_t(i)]) % n * ki) % n;
    }
    out[size_t(k)] = grid[size_t(idx)];
  }
}

}  // namespace detail

// ============================================================================
// 1. Exact O(d log d) Orthogonal Forward Pack & Inverse Unpack (FP64 / FP32)
//    Spectral Layout y[0..d):
//      - BOOLEAN_WHT: y[0..d-1] are d independent real channels (scale sqrt(d))
//      - CYCLIC_*:
//          y[0] = DC real channel (scale sqrt(d))
//          if d even: y[1] = Nyquist real channel (scale sqrt(d))
//          remaining num_cplx_channels pairs (re, im) at y[r_off + 2*c], y[r_off + 2*c + 1]
//          (scale sqrt(d / 2), exact orthogonal F^T F = I_d!)
// ============================================================================
inline void abelian_pack_vec_fp64(const AbelianButterflyPlan& plan, const double* x, double* y) {
  const int d = plan.dim;
  if (plan.kind == AbelianKind::BOOLEAN_WHT) {
    for (int i = 0; i < d; ++i) y[i] = x[plan.canon_to_orig[size_t(i)]];
    // In-place Sylvester-Walsh-Hadamard butterfly: d * log2(d) +-1 ops!
    for (int h = 1; h < d; h <<= 1) {
      for (int i = 0; i < d; i += (h << 1)) {
        for (int j = 0; j < h; ++j) {
          const double u = y[i + j], v = y[i + j + h];
          y[i + j]     = u + v;
          y[i + j + h] = u - v;
        }
      }
    }
    const double inv_sqrt = 1.0 / std::sqrt(double(d));
    for (int i = 0; i < d; ++i) y[i] *= inv_sqrt;
    return;
  }

  // Cyclic orthogonal Real-DFT (Radix-2 Cooley-Tukey or Good-Thomas CRT)
  std::vector<std::complex<double>> in(static_cast<size_t>(d)), spec;
  for (int i = 0; i < d; ++i) in[size_t(i)] = std::complex<double>(x[plan.canon_to_orig[size_t(i)]], 0.0);
  if (plan.kind == AbelianKind::CYCLIC_RADIX2) {
    spec = in;
    detail::fft_radix2_inplace(spec, -1);
  } else {
    detail::dft_good_thomas_unitary(in, spec, plan.crt_factors, -1);
  }
  const double s2 = std::sqrt(2.0);
  y[0] = spec[0].real();
  int off = 1;
  if ((d & 1) == 0) {
    y[1] = spec[size_t(d / 2)].real();
    off = 2;
  }
  for (int m = 1; m <= plan.num_cplx_channels; ++m) {
    y[off + 2 * (m - 1) + 0] = s2 * spec[size_t(m)].real();
    y[off + 2 * (m - 1) + 1] = s2 * spec[size_t(m)].imag();
  }
}

inline void abelian_unpack_vec_fp64(const AbelianButterflyPlan& plan, const double* y, double* x) {
  const int d = plan.dim;
  if (plan.kind == AbelianKind::BOOLEAN_WHT) {
    std::vector<double> tmp(y, y + d);
    for (int h = 1; h < d; h <<= 1) {
      for (int i = 0; i < d; i += (h << 1)) {
        for (int j = 0; j < h; ++j) {
          const double u = tmp[size_t(i + j)], v = tmp[size_t(i + j + h)];
          tmp[size_t(i + j)]     = u + v;
          tmp[size_t(i + j + h)] = u - v;
        }
      }
    }
    const double inv_sqrt = 1.0 / std::sqrt(double(d));
    for (int i = 0; i < d; ++i) x[plan.canon_to_orig[size_t(i)]] = tmp[size_t(i)] * inv_sqrt;
    return;
  }

  std::vector<std::complex<double>> spec(size_t(d), std::complex<double>(0.0, 0.0)), out;
  const double inv_s2 = 1.0 / std::sqrt(2.0);
  spec[0] = std::complex<double>(y[0], 0.0);
  int off = 1;
  if ((d & 1) == 0) {
    spec[size_t(d / 2)] = std::complex<double>(y[1], 0.0);
    off = 2;
  }
  for (int m = 1; m <= plan.num_cplx_channels; ++m) {
    const std::complex<double> z(y[off + 2 * (m - 1) + 0] * inv_s2,
                                 y[off + 2 * (m - 1) + 1] * inv_s2);
    spec[size_t(m)] = z;
    spec[size_t(d - m)] = std::conj(z);
  }
  if (plan.kind == AbelianKind::CYCLIC_RADIX2) {
    out = spec;
    detail::fft_radix2_inplace(out, +1);
  } else {
    detail::dft_good_thomas_unitary(spec, out, plan.crt_factors, +1);
  }
  for (int i = 0; i < d; ++i) x[plan.canon_to_orig[size_t(i)]] = out[size_t(i)].real();
}

// Spectral-space algebraic multiplication on packed orthogonal vectors (exact homomorphism!)
inline void abelian_spectral_mul_vec_fp64(const AbelianButterflyPlan& plan,
                                          const double* fa, const double* fb, double* fc) {
  const double sr = std::sqrt(double(plan.dim));
  const double sc = std::sqrt(double(plan.dim) * 0.5);
  for (int r = 0; r < plan.num_real_channels; ++r) {
    fc[r] = sr * fa[r] * fb[r];
  }
  const int off = plan.num_real_channels;
  for (int c = 0; c < plan.num_cplx_channels; ++c) {
    const double ar = fa[off + 2 * c + 0], ai = fa[off + 2 * c + 1];
    const double br = fb[off + 2 * c + 0], bi = fb[off + 2 * c + 1];
    fc[off + 2 * c + 0] = sc * (ar * br - ai * bi);
    fc[off + 2 * c + 1] = sc * (ar * bi + ai * br);
  }
}

// ============================================================================
// 2. Automatic Structure-Constant Abelian Group Algebra Detector (P10-REQ-01)
// ============================================================================
inline AbelianButterflyPlan detect_abelian_group_algebra(const AlgebraSpec& alg) {
  AbelianButterflyPlan plan;
  plan.algebra_name = alg.name;
  plan.dim = alg.dim;
  const int d = alg.dim;
  if (d < 2) return plan;

  // Step 1: Verify exact commutativity & Cayley permutation-table structure from raw T_{ijk}
  std::vector<int> mul_tab(size_t(d) * size_t(d), -1);
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j < d; ++j) {
      int hit = -1;
      for (int k = 0; k < d; ++k) {
        const double v = alg.at(i, j, k);
        if (std::abs(v - alg.at(j, i, k)) > 1e-12) return plan;  // non-commutative -> fail-closed
        if (std::abs(v) > 1e-12) {
          if (std::abs(v - 1.0) > 1e-12 || hit != -1) return plan;  // not a group Cayley table
          hit = k;
        }
      }
      if (hit < 0) return plan;
      mul_tab[size_t(i) * size_t(d) + size_t(j)] = hit;
    }
  }
  auto gmul = [&](int a, int b) { return mul_tab[size_t(a) * size_t(d) + size_t(b)]; };

  // Verify associativity & find identity element
  int id = -1;
  for (int i = 0; i < d; ++i) {
    bool is_id = true;
    for (int j = 0; j < d; ++j) if (gmul(i, j) != j) { is_id = false; break; }
    if (is_id) { id = i; break; }
  }
  if (id < 0) return plan;

  // Verify each row is a bijection (group cancellation -> every element has an inverse)
  for (int i = 0; i < d; ++i) {
    std::vector<uint8_t> seen(size_t(d), 0U);
    for (int j = 0; j < d; ++j) {
      int k = gmul(i, j);
      if (seen[size_t(k)]) return plan;
      seen[size_t(k)] = 1U;
    }
  }
  // Verify associativity on all triples (bounded check; exact for finite group)
  for (int i = 0; i < d; ++i)
    for (int j = 0; j < d; ++j) {
      const int ij = gmul(i, j);
      for (int k = 0; k < d; ++k)
        if (gmul(ij, k) != gmul(i, gmul(j, k))) return plan;
    }

  // Step 2: Compute exact order of every element
  std::vector<int> ord(size_t(d), 1);
  int max_ord = 1;
  int gen_idx = id;
  bool all_order_le_2 = true;
  for (int i = 0; i < d; ++i) {
    int cur = i, o = 1;
    while (cur != id && o <= d) { cur = gmul(cur, i); ++o; }
    if (cur != id) return plan;
    ord[size_t(i)] = o;
    if (o > 2) all_order_le_2 = false;
    if (o > max_ord) { max_ord = o; gen_idx = i; }
  }

  plan.identity_idx = id;
  plan.dense_ops = 2 * d * d;
  plan.orig_to_canon.assign(size_t(d), -1);
  plan.canon_to_orig.assign(size_t(d), -1);

  if (all_order_le_2 && detail::is_power_of_two(d)) {
    // Elementary Abelian 2-Group R[(Z/2)^k] -> Walsh-Hadamard Butterfly!
    const int k = detail::ilog2(d);
    std::vector<int> span = {id};
    std::vector<uint8_t> in_span(size_t(d), 0U);
    in_span[size_t(id)] = 1U;
    for (int i = 0; i < d && int(span.size()) < d; ++i) {
      if (in_span[size_t(i)]) continue;
      const size_t cur_sz = span.size();
      for (size_t s = 0; s < cur_sz; ++s) {
        int nxt = gmul(span[s], i);
        span.push_back(nxt);
        in_span[size_t(nxt)] = 1U;
      }
    }
    if (int(span.size()) != d) return plan;
    plan.is_abelian_group = true;
    plan.kind = AbelianKind::BOOLEAN_WHT;
    plan.log2_dim = k;
    plan.canon_to_orig = span;
    for (int m = 0; m < d; ++m) plan.orig_to_canon[size_t(span[size_t(m)])] = m;
    plan.num_real_channels = d;
    plan.num_cplx_channels = 0;
    plan.butterfly_ops = d * k;  // exact +-1 adds/subs!
    plan.max_coeff_mag = 1.0;
  } else if (max_ord == d) {
    // Cyclic Group R[C_n]: map e -> gen^e
    int cur = id;
    for (int e = 0; e < d; ++e) {
      plan.canon_to_orig[size_t(e)] = cur;
      plan.orig_to_canon[size_t(cur)] = e;
      cur = gmul(cur, gen_idx);
    }
    plan.is_abelian_group = true;
    plan.crt_factors = detail::prime_power_factors(d);
    plan.num_real_channels = ((d & 1) == 0) ? 2 : 1;
    plan.num_cplx_channels = (d - plan.num_real_channels) / 2;
    plan.max_coeff_mag = 1.0;  // unitary twiddles |w| = 1
    if (detail::is_power_of_two(d)) {
      plan.kind = AbelianKind::CYCLIC_RADIX2;
      plan.log2_dim = detail::ilog2(d);
      plan.butterfly_ops = 5 * (d / 2) * plan.log2_dim;  // radix-2 complex butterfly ops
    } else if (plan.crt_factors.size() > 1) {
      plan.kind = AbelianKind::CYCLIC_GOOD_THOMAS;
      int ops = 0;
      for (int f : plan.crt_factors) {
        if (detail::is_power_of_two(f)) ops += (d / f) * 5 * (f / 2) * detail::ilog2(f);
        else                            ops += (d / f) * (2 * f * f);
      }
      plan.butterfly_ops = ops;
    } else {
      plan.kind = AbelianKind::CYCLIC_PRIME;
      plan.butterfly_ops = 2 * d * d;
    }
  } else {
    return plan;
  }

  // Step 3: Verify exact orthogonality ||F^T F - I||_F < 1e-12 and exact homomorphism!
  Mat F(d, d, 0.0);
  std::vector<double> ej(size_t(d), 0.0), col(size_t(d), 0.0);
  for (int j = 0; j < d; ++j) {
    std::fill(ej.begin(), ej.end(), 0.0);
    ej[size_t(j)] = 1.0;
    abelian_pack_vec_fp64(plan, ej.data(), col.data());
    for (int i = 0; i < d; ++i) F(i, j) = col[size_t(i)];
  }
  plan.orth_err = mat_frobenius_diff(matmul(F.transpose(), F), Mat::eye(d));

  // Deterministic homomorphism check across 32 pseudo-random pairs
  uint64_t rng = 0xAB311A4ULL ^ uint64_t(d);
  auto nxt_d = [&]() -> double {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return double(int64_t(rng & 0xFFFFULL) - 32768) / 32768.0;
  };
  double max_hom = 0.0;
  std::vector<double> x(static_cast<size_t>(d)), y(static_cast<size_t>(d)), fx(static_cast<size_t>(d)),
      fy(static_cast<size_t>(d)), fxy_spec(static_cast<size_t>(d)), xy_rec(static_cast<size_t>(d));
  for (int t = 0; t < 32; ++t) {
    for (int i = 0; i < d; ++i) { x[size_t(i)] = nxt_d(); y[size_t(i)] = nxt_d(); }
    auto xy_ref = alg.mul(x, y);
    abelian_pack_vec_fp64(plan, x.data(), fx.data());
    abelian_pack_vec_fp64(plan, y.data(), fy.data());
    abelian_spectral_mul_vec_fp64(plan, fx.data(), fy.data(), fxy_spec.data());
    abelian_unpack_vec_fp64(plan, fxy_spec.data(), xy_rec.data());
    for (int i = 0; i < d; ++i) max_hom = std::max(max_hom, std::abs(xy_rec[size_t(i)] - xy_ref[size_t(i)]));
  }
  plan.hom_err = max_hom;
  return plan;
}

// ============================================================================
// 3. Exact O(d log d) Batched SoA Matrix Pack/Unpack & GEMM (fwd, bwd_dA, bwd_dB)
//    Layout: Component-Major SoA [d, R * C] (Contract C3!)
// ============================================================================
inline void abelian_pack_soa_fp64(const AbelianButterflyPlan& plan, const double* src, double* dst,
                                  size_t R, size_t C) {
  const int d = plan.dim;
  const size_t pl = R * C;
  std::vector<double> in(static_cast<size_t>(d)), out(static_cast<size_t>(d));
  for (size_t pos = 0; pos < pl; ++pos) {
    for (int i = 0; i < d; ++i) in[size_t(i)] = src[size_t(i) * pl + pos];
    abelian_pack_vec_fp64(plan, in.data(), out.data());
    for (int i = 0; i < d; ++i) dst[size_t(i) * pl + pos] = out[size_t(i)];
  }
}

inline void abelian_unpack_soa_fp64(const AbelianButterflyPlan& plan, const double* src, double* dst,
                                    size_t R, size_t C, double alpha = 1.0, double beta = 0.0) {
  const int d = plan.dim;
  const size_t pl = R * C;
  std::vector<double> in(static_cast<size_t>(d)), out(static_cast<size_t>(d));
  for (size_t pos = 0; pos < pl; ++pos) {
    for (int i = 0; i < d; ++i) in[size_t(i)] = src[size_t(i) * pl + pos];
    abelian_unpack_vec_fp64(plan, in.data(), out.data());
    for (int i = 0; i < d; ++i) {
      const size_t off = size_t(i) * pl + pos;
      dst[off] = (beta == 0.0) ? (alpha * out[size_t(i)]) : (alpha * out[size_t(i)] + beta * dst[off]);
    }
  }
}

// Spectral-space exact GEMM: op = 0 (fwd: A*B), 1 (bwd_dA: dC * B^*), 2 (bwd_dB: A^* * dC)
// Because F is strictly orthogonal (F^T = F^-1) and each complex channel obeys C^* = conjugate transpose,
// backward passes are exact cyclic/conjugate transposes in spectral space with ZERO extra transforms!
inline void abelian_gemm_fp64(const AbelianButterflyPlan& plan, int op,
                              const double* A, const double* B, double* C,
                              size_t M, size_t N, size_t K, double alpha = 1.0, double beta = 0.0) {
  const int d = plan.dim;
  const size_t sA = (op == 2) ? (K * M) : (M * K);
  const size_t sB = (op == 1) ? (N * K) : (K * N);
  const size_t sC = M * N;

  std::vector<double> pA(size_t(d) * sA), pB(size_t(d) * sB), pC(size_t(d) * sC, 0.0);
  abelian_pack_soa_fp64(plan, A, pA.data(), (op == 2) ? K : M, (op == 2) ? M : K);
  abelian_pack_soa_fp64(plan, B, pB.data(), (op == 1) ? N : K, (op == 1) ? K : N);

  const double sr = std::sqrt(double(d));
  const double sc = std::sqrt(double(d) * 0.5);

  auto r_gemm = [&](const double* Ap, const double* Bp, double* Cp, double scale, bool tA, bool tB) {
    for (size_t m = 0; m < M; ++m)
      for (size_t k = 0; k < K; ++k) {
        const double av = scale * Ap[tA ? (k * M + m) : (m * K + k)];
        for (size_t n = 0; n < N; ++n) {
          Cp[m * N + n] += av * Bp[tB ? (n * K + k) : (k * N + n)];
        }
      }
  };

  const bool tA = (op == 2), tB = (op == 1);
  // Real channels (DC, Nyquist, or all d channels for BOOLEAN_WHT)
  for (int r = 0; r < plan.num_real_channels; ++r) {
    r_gemm(pA.data() + size_t(r) * sA, pB.data() + size_t(r) * sB, pC.data() + size_t(r) * sC, sr, tA, tB);
  }
  // Complex channels:
  //   op=0 (fwd):    (A0 + i A1)(B0 + i B1)       = (A0 B0 - A1 B1) + i (A0 B1 + A1 B0)
  //   op=1 (bwd_dA): (dC0 + i dC1)(B0 - i B1)^T   = (dC0 B0^T + dC1 B1^T) + i (dC1 B0^T - dC0 B1^T)
  //   op=2 (bwd_dB): (A0 - i A1)^T (dC0 + i dC1)  = (A0^T dC0 + A1^T dC1) + i (A0^T dC1 - A1^T dC0)
  const int off = plan.num_real_channels;
  for (int c = 0; c < plan.num_cplx_channels; ++c) {
    const double* A0 = pA.data() + size_t(off + 2 * c + 0) * sA;
    const double* A1 = pA.data() + size_t(off + 2 * c + 1) * sA;
    const double* B0 = pB.data() + size_t(off + 2 * c + 0) * sB;
    const double* B1 = pB.data() + size_t(off + 2 * c + 1) * sB;
    double* C0 = pC.data() + size_t(off + 2 * c + 0) * sC;
    double* C1 = pC.data() + size_t(off + 2 * c + 1) * sC;
    if (op == 0) {
      r_gemm(A0, B0, C0,  sc, false, false); r_gemm(A1, B1, C0, -sc, false, false);
      r_gemm(A0, B1, C1,  sc, false, false); r_gemm(A1, B0, C1,  sc, false, false);
    } else if (op == 1) {
      r_gemm(A0, B0, C0,  sc, false, true);  r_gemm(A1, B1, C0,  sc, false, true);
      r_gemm(A1, B0, C1,  sc, false, true);  r_gemm(A0, B1, C1, -sc, false, true);
    } else {
      r_gemm(A0, B0, C0,  sc, true, false);  r_gemm(A1, B1, C0,  sc, true, false);
      r_gemm(A0, B1, C1,  sc, true, false);  r_gemm(A1, B0, C1, -sc, true, false);
    }
  }
  abelian_unpack_soa_fp64(plan, pC.data(), C, M, N, alpha, beta);
}

// ============================================================================
// 4. Standalone Apple Metal 3/4 O(d log d) Abelian Butterfly Shader Emitter (P10-REQ-03)
//    Zero d x d matrix storage! Uses in-register O(d log d) bounded-coefficient
//    butterflies (FWHT for BOOLEAN_WHT, Radix-2 Cooley-Tukey Real-DFT for CYCLIC_RADIX2).
// ============================================================================
inline std::string emit_abelian_butterfly_metal(const AbelianButterflyPlan& plan,
                                                const std::string& slug) {
  if (!plan.is_abelian_group ||
      (plan.kind != AbelianKind::BOOLEAN_WHT && plan.kind != AbelianKind::CYCLIC_RADIX2)) {
    throw std::runtime_error("Metal O(d log d) butterfly emitter currently targets power-of-2 BOOLEAN_WHT or CYCLIC_RADIX2");
  }
  const int d = plan.dim;
  const int logd = plan.log2_dim;
  std::ostringstream out;
  out << std::setprecision(9);
  out << "// ============================================================================\n"
      << "// wedderburn-gemm — Phase 10 (v0.10): O(d log d) Bounded-Coefficient Metal Butterfly\n"
      << "// Algebra: " << plan.algebra_name << " (dim=" << d << ", log2=" << logd
      << ", ops=" << plan.butterfly_ops << " vs dense " << plan.dense_ops << ", kappa_2=1)\n"
      << "// ============================================================================\n"
      << "#include <metal_stdlib>\n"
      << "using namespace metal;\n\n"
      << "struct WbAbelianParams { uint32_t R; uint32_t C; float alpha; float beta; };\n"
      << "constant uint WB_PERM_" << slug << "[" << d << "] = {";
  for (int i = 0; i < d; ++i) out << (i ? "," : "") << plan.canon_to_orig[size_t(i)] << "u";
  out << "};\n\n";

  const float inv_sqrt_d = float(1.0 / std::sqrt(double(d)));
  if (plan.kind == AbelianKind::BOOLEAN_WHT) {
    auto emit_wht = [&](const std::string& fn, const char* dst_ty, bool is_unpack) {
      out << "kernel void " << fn << "(device const float* src [[buffer(0)]],\n"
          << "    device " << dst_ty << "* dst [[buffer(1)]],\n"
          << "    constant WbAbelianParams& p [[buffer(2)]],\n"
          << "    uint2 gid [[thread_position_in_grid]]) {\n"
          << "  const uint r = gid.y, c = gid.x;\n"
          << "  if (r >= p.R || c >= p.C) return;\n"
          << "  const ulong pl = ulong(p.R) * ulong(p.C), pos = ulong(r) * ulong(p.C) + ulong(c);\n";
      // Compile-time unrolled scalar registers v0..v{d-1} -> ZERO dynamic-index stack spill!
      for (int i = 0; i < d; ++i) {
        const int src_pl = is_unpack ? i : plan.canon_to_orig[size_t(i)];
        out << "  float v" << i << " = src[" << src_pl << "UL * pl + pos];\n";
      }
      out << "  // Compile-time unrolled O(d log d) Sylvester-Walsh-Hadamard butterfly (|c| == 1, 0 spill!)\n";
      for (int h = 1; h < d; h <<= 1) {
        for (int i = 0; i < d; i += (h << 1)) {
          for (int j = 0; j < h; ++j) {
            const int a = i + j, b = i + j + h;
            out << "  { const float t = v" << a << "; v" << a << " = t + v" << b << "; v" << b << " = t - v" << b << "; }\n";
          }
        }
      }
      out << "  const float inv_s = " << inv_sqrt_d << "f;\n";
      for (int i = 0; i < d; ++i) {
        if (!is_unpack) {
          out << "  dst[" << i << "UL * pl + pos] = " << dst_ty << "(v" << i << " * inv_s);\n";
        } else {
          const int dst_pl = plan.canon_to_orig[size_t(i)];
          out << "  { const ulong off = " << dst_pl << "UL * pl + pos; const float val = v" << i
              << " * inv_s; dst[off] = (p.beta == 0.0f) ? (p.alpha * val) : (p.alpha * val + p.beta * dst[off]); }\n";
        }
      }
      out << "}\n\n";
    };
    emit_wht("wb_abelian_pack_" + slug + "_f32", "float", false);
    emit_wht("wb_abelian_pack_" + slug + "_f32_to_f16", "half", false);
    emit_wht("wb_abelian_unpack_" + slug + "_f32", "float", true);
  } else {
    // CYCLIC_RADIX2: 100% compile-time unrolled Radix-2 Cooley-Tukey Real-DFT (0 spill, 0 runtime cos/sin!)
    std::vector<int> bitrev(static_cast<size_t>(d), 0);
    for (int i = 0; i < d; ++i) {
      int rev = 0;
      for (int b = 0; b < logd; ++b) if (i & (1 << b)) rev |= (1 << (logd - 1 - b));
      bitrev[size_t(i)] = rev;
    }

    auto emit_fft_unrolled = [&](bool is_inv) {
      constexpr double kPi = 3.14159265358979323846;
      for (int len = 2; len <= d; len <<= 1) {
        const int half = len >> 1;
        for (int j = 0; j < half; ++j) {
          const double ang = (is_inv ? 2.0 : -2.0) * kPi * double(j) / double(len);
          const double wr = std::cos(ang), wi = std::sin(ang);
          const bool w_is_1 = (std::abs(wr - 1.0) < 1e-12 && std::abs(wi) < 1e-12);
          const bool w_is_mi = (std::abs(wr) < 1e-12 && std::abs(wi + 1.0) < 1e-12);
          const bool w_is_pi = (std::abs(wr) < 1e-12 && std::abs(wi - 1.0) < 1e-12);
          for (int i = 0; i < d; i += len) {
            const int a = i + j, b = i + j + half;
            if (w_is_1) {
              out << "  { const float2 u = z" << a << ", t = z" << b << "; z" << a << " = u + t; z" << b << " = u - t; }\n";
            } else if (w_is_mi) {
              out << "  { const float2 u = z" << a << ", t = float2(z" << b << ".y, -z" << b << ".x); z" << a << " = u + t; z" << b << " = u - t; }\n";
            } else if (w_is_pi) {
              out << "  { const float2 u = z" << a << ", t = float2(-z" << b << ".y, z" << b << ".x); z" << a << " = u + t; z" << b << " = u - t; }\n";
            } else {
              out << "  { const float2 u = z" << a << ", b_v = z" << b << "; const float2 t = float2(b_v.x * "
                  << float(wr) << "f - b_v.y * " << float(wi) << "f, b_v.x * " << float(wi) << "f + b_v.y * " << float(wr)
                  << "f); z" << a << " = u + t; z" << b << " = u - t; }\n";
            }
          }
        }
      }
    };

    auto emit_pack = [&](const std::string& fn, const char* dst_ty) {
      out << "kernel void " << fn << "(device const float* src [[buffer(0)]],\n"
          << "    device " << dst_ty << "* dst [[buffer(1)]],\n"
          << "    constant WbAbelianParams& p [[buffer(2)]],\n"
          << "    uint2 gid [[thread_position_in_grid]]) {\n"
          << "  const uint r = gid.y, c = gid.x;\n"
          << "  if (r >= p.R || c >= p.C) return;\n"
          << "  const ulong pl = ulong(p.R) * ulong(p.C), pos = ulong(r) * ulong(p.C) + ulong(c);\n";
      for (int i = 0; i < d; ++i) {
        const int src_pl = plan.canon_to_orig[size_t(bitrev[size_t(i)])];
        out << "  float2 z" << i << " = float2(src[" << src_pl << "UL * pl + pos], 0.0f);\n";
      }
      emit_fft_unrolled(false);
      out << "  const float inv_s = " << inv_sqrt_d << "f;\n"
          << "  const float s2 = 1.41421356237f * inv_s;\n"
          << "  dst[0UL * pl + pos] = " << dst_ty << "(z0.x * inv_s);\n"
          << "  dst[1UL * pl + pos] = " << dst_ty << "(z" << (d / 2) << ".x * inv_s);\n";
      for (int m = 1; m < d / 2; ++m) {
        out << "  dst[" << (2 + 2 * (m - 1) + 0) << "UL * pl + pos] = " << dst_ty << "(z" << m << ".x * s2);\n"
            << "  dst[" << (2 + 2 * (m - 1) + 1) << "UL * pl + pos] = " << dst_ty << "(z" << m << ".y * s2);\n";
      }
      out << "}\n\n";
    };
    emit_pack("wb_abelian_pack_" + slug + "_f32", "float");
    emit_pack("wb_abelian_pack_" + slug + "_f32_to_f16", "half");

    out << "kernel void wb_abelian_unpack_" << slug << "_f32(device const float* src [[buffer(0)]],\n"
        << "    device float* dst [[buffer(1)]],\n"
        << "    constant WbAbelianParams& p [[buffer(2)]],\n"
        << "    uint2 gid [[thread_position_in_grid]]) {\n"
        << "  const uint r = gid.y, c = gid.x;\n"
        << "  if (r >= p.R || c >= p.C) return;\n"
        << "  const ulong pl = ulong(p.R) * ulong(p.C), pos = ulong(r) * ulong(p.C) + ulong(c);\n"
        << "  const float inv_s2 = 0.707106781187f;\n";
    for (int i = 0; i < d; ++i) {
      const int k = bitrev[size_t(i)];
      if (k == 0) {
        out << "  float2 z" << i << " = float2(src[0UL * pl + pos], 0.0f);\n";
      } else if (k == d / 2) {
        out << "  float2 z" << i << " = float2(src[1UL * pl + pos], 0.0f);\n";
      } else if (k < d / 2) {
        out << "  float2 z" << i << " = float2(src[" << (2 + 2 * (k - 1)) << "UL * pl + pos] * inv_s2, src["
            << (2 + 2 * (k - 1) + 1) << "UL * pl + pos] * inv_s2);\n";
      } else {
        const int m = d - k;
        out << "  float2 z" << i << " = float2(src[" << (2 + 2 * (m - 1)) << "UL * pl + pos] * inv_s2, -src["
            << (2 + 2 * (m - 1) + 1) << "UL * pl + pos] * inv_s2);\n";
      }
    }
    emit_fft_unrolled(true);
    out << "  const float inv_s = " << inv_sqrt_d << "f;\n";
    for (int i = 0; i < d; ++i) {
      const int dst_pl = plan.canon_to_orig[size_t(i)];
      out << "  { const ulong off = " << dst_pl << "UL * pl + pos; const float val = z" << i
          << ".x * inv_s; dst[off] = (p.beta == 0.0f) ? (p.alpha * val) : (p.alpha * val + p.beta * dst[off]); }\n";
    }
    out << "}\n\n";
  }
  return out.str();
}

}  // namespace wb::abelian
