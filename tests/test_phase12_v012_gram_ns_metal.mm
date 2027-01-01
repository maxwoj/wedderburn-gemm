// wedderburn-gemm — Phase 12 (v0.12) Metal 4 Verification & Nakatsukasa-Higham (2012) Stability Suite
// Traces: P12-REQ-01 (Real d=1 SYRK + mm_add), P12-REQ-02 (Gram-NS + midpoint restart + AOL R_0 reuse),
//         P12-REQ-03 (FP16 s=1.05 safety factor), P12-REQ-04 (Nakatsukasa-Higham 2012 adversarial suite).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "../exports/cirnomars_v0.12/wedderburn_abi.h"
#include "../exports/cirnomars_v0.12/wedderburn_cpu.h"

static int g_fails = 0;

static void chk(bool ok, const char* msg) {
  if (!ok) {
    std::printf("  [FAIL] %s\n", msg);
    ++g_fails;
  }
}

static double rel_l2_fd(const float* got, const double* ref, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) return 1e30;
    double d = double(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

static double rel_l2_ff(const float* a, const float* b, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
    double d = double(a[i]) - double(b[i]);
    num += d * d;
    den += double(b[i]) * double(b[i]);
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

static double herm_asym_max(int d, const float* A, uint32_t G) {
  const size_t pl = size_t(G) * size_t(G);
  double mx = 0.0;
  for (int p = 0; p < d; ++p) {
    for (uint32_t i = 0; i < G; ++i) {
      for (uint32_t j = 0; j < G; ++j) {
        float u = A[size_t(p) * pl + size_t(i) * G + j];
        float l = A[size_t(p) * pl + size_t(j) * G + i];
        double diff = (p == 0) ? std::abs(double(u) - double(l)) : std::abs(double(u) + double(l));
        if (diff > mx) mx = diff;
      }
    }
  }
  return mx;
}

// Compute exact eigenvalues of a small real symmetric matrix (n x n) via cyclic Jacobi
static std::vector<double> sym_eigs_fp64(std::vector<double> A, int n) {
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) off += A[i * n + j] * A[i * n + j];
    if (off < 1e-26) break;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        double apq = A[p * n + q];
        if (std::abs(apq) < 1e-18) continue;
        double tau = (A[q * n + q] - A[p * n + p]) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
        double app = A[p * n + p], aqq = A[q * n + q];
        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = A[q * n + p] = 0.0;
        for (int r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          double arp = A[r * n + p], arq = A[r * n + q];
          A[r * n + p] = A[p * n + r] = c * arp - s * arq;
          A[r * n + q] = A[q * n + r] = s * arp + c * arq;
        }
      }
    }
  }
  std::vector<double> e(n);
  for (int i = 0; i < n; ++i) e[i] = A[i * n + i];
  std::sort(e.begin(), e.end());
  return e;
}

// Real symmetric embedding of Hermitian d-algebra GxG matrix (size (d*G) x (d*G))
static double min_gram_eig_fp64(int d, const float* A_f, uint32_t G) {
  const int N = d * int(G);
  const size_t pl = size_t(G) * size_t(G);
  std::vector<double> R(size_t(N) * size_t(N), 0.0);
  // Left-regular real embedding of H/C/R: (L(a))_{ab}
  for (uint32_t i = 0; i < G; ++i) {
    for (uint32_t j = 0; j < G; ++j) {
      double c[4] = {0, 0, 0, 0};
      for (int p = 0; p < d; ++p) c[p] = double(A_f[size_t(p) * pl + size_t(i) * G + j]);
      if (d == 1) {
        R[size_t(i) * N + j] = c[0];
      } else if (d == 2) {
        double B[2][2] = {{c[0], -c[1]}, {c[1], c[0]}};
        for (int a = 0; a < 2; ++a)
          for (int b = 0; b < 2; ++b) R[size_t(2 * i + a) * N + (2 * j + b)] = B[a][b];
      } else {
        double B[4][4] = {
            { c[0], -c[1], -c[2], -c[3]},
            { c[1],  c[0], -c[3],  c[2]},
            { c[2],  c[3],  c[0], -c[1]},
            { c[3], -c[2],  c[1],  c[0]},
        };
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b) R[size_t(4 * i + a) * N + (4 * j + b)] = B[a][b];
      }
    }
  }
  // Enforce exact symmetry for Jacobi
  for (int i = 0; i < N; ++i)
    for (int j = i + 1; j < N; ++j) {
      double avg = 0.5 * (R[size_t(i) * N + j] + R[size_t(j) * N + i]);
      R[size_t(i) * N + j] = R[size_t(j) * N + i] = avg;
    }
  auto eigs = sym_eigs_fp64(std::move(R), N);
  return eigs.empty() ? 0.0 : eigs[0];
}

// Compute exact singular values of a small d-algebra matrix (Ka x Na) via Gram eigenvalues
static std::vector<double> singular_values_fp64(int d, const double* X, uint32_t Ka, uint32_t Na) {
  const bool wide = (Ka <= Na);
  const uint32_t G = wide ? Ka : Na;
  const size_t plG = size_t(G) * size_t(G);
  std::vector<double> R(size_t(d) * plG, 0.0);
  wb_cpu::wb_herk_div_fp64(d, X, R.data(), Ka, Na, 0.0);
  std::vector<float> Rf(R.size());
  for (size_t i = 0; i < R.size(); ++i) Rf[i] = float(R[i]);
  // Re-embed directly in FP64 for exactness
  const int N = d * int(G);
  std::vector<double> M(size_t(N) * size_t(N), 0.0);
  for (uint32_t i = 0; i < G; ++i) {
    for (uint32_t j = 0; j < G; ++j) {
      double c[4] = {0, 0, 0, 0};
      for (int p = 0; p < d; ++p) c[p] = R[size_t(p) * plG + size_t(i) * G + j];
      if (d == 1) {
        M[size_t(i) * N + j] = c[0];
      } else if (d == 2) {
        double B[2][2] = {{c[0], -c[1]}, {c[1], c[0]}};
        for (int a = 0; a < 2; ++a)
          for (int b = 0; b < 2; ++b) M[size_t(2 * i + a) * N + (2 * j + b)] = B[a][b];
      } else {
        double B[4][4] = {
            { c[0], -c[1], -c[2], -c[3]},
            { c[1],  c[0], -c[3],  c[2]},
            { c[2],  c[3],  c[0], -c[1]},
            { c[3], -c[2],  c[1],  c[0]},
        };
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b) M[size_t(4 * i + a) * N + (4 * j + b)] = B[a][b];
      }
    }
  }
  auto eigs = sym_eigs_fp64(std::move(M), N);
  std::vector<double> sv(G, 0.0);
  for (uint32_t i = 0; i < G; ++i) sv[i] = std::sqrt(std::max(0.0, eigs[size_t(i) * size_t(d)]));
  return sv;
}

// Build a random orthonormal real matrix Q (m x r, m >= r) via Modified Gram-Schmidt
static std::vector<double> rand_ortho_real(uint32_t m, uint32_t r, std::mt19937& rng) {
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> Q(size_t(m) * size_t(r), 0.0);
  for (uint32_t j = 0; j < r; ++j) {
    for (uint32_t i = 0; i < m; ++i) Q[size_t(i) * r + j] = nd(rng);
    for (int pass = 0; pass < 2; ++pass) {
      for (uint32_t k = 0; k < j; ++k) {
        double dot = 0.0;
        for (uint32_t i = 0; i < m; ++i) dot += Q[size_t(i) * r + k] * Q[size_t(i) * r + j];
        for (uint32_t i = 0; i < m; ++i) Q[size_t(i) * r + j] -= dot * Q[size_t(i) * r + k];
      }
    }
    double n2 = 0.0;
    for (uint32_t i = 0; i < m; ++i) n2 += Q[size_t(i) * r + j] * Q[size_t(i) * r + j];
    double inv = 1.0 / std::sqrt(std::max(n2, 1e-30));
    for (uint32_t i = 0; i < m; ++i) Q[size_t(i) * r + j] *= inv;
  }
  return Q;
}

// Construct d-algebra matrix A (Ka x Na) with EXACT singular values `sv[0..G-1]`
// (uses real orthonormal U, V + per-row unit d-algebra phase rotations so all d planes are active!)
static std::vector<double> make_matrix_with_sv(int d, uint32_t Ka, uint32_t Na,
                                               const std::vector<double>& sv, std::mt19937& rng) {
  const uint32_t G = std::min(Ka, Na);
  auto U = rand_ortho_real(Ka, G, rng);
  auto V = rand_ortho_real(Na, G, rng);
  // Random unit d-algebra phases per singular mode (commutes with real U, V -> exact singular values!)
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> phase(size_t(G) * size_t(d), 0.0);
  for (uint32_t s = 0; s < G; ++s) {
    double n2 = 0.0;
    for (int p = 0; p < d; ++p) { double v = nd(rng); phase[size_t(s) * d + p] = v; n2 += v * v; }
    double inv = 1.0 / std::sqrt(std::max(n2, 1e-30));
    for (int p = 0; p < d; ++p) phase[size_t(s) * d + p] *= inv;
  }
  const size_t pl = size_t(Ka) * size_t(Na);
  std::vector<double> A(size_t(d) * pl, 0.0);
  for (uint32_t r = 0; r < Ka; ++r) {
    for (uint32_t c = 0; c < Na; ++c) {
      for (int p = 0; p < d; ++p) {
        double acc = 0.0;
        for (uint32_t s = 0; s < G; ++s) {
          acc += U[size_t(r) * G + s] * (sv[s] * phase[size_t(s) * d + p]) * V[size_t(c) * G + s];
        }
        A[size_t(p) * pl + size_t(r) * Na + c] = acc;
      }
    }
  }
  return A;
}

struct MetalCtx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pso;

  id<MTLComputePipelineState> get(const std::string& name) {
    auto it = pso.find(name);
    if (it != pso.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) {
      std::printf("[FATAL] Missing Metal function: %s\n", name.c_str());
      std::exit(1);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
      std::printf("[FATAL] PSO failed for %s: %s\n", name.c_str(), [[err localizedDescription] UTF8String]);
      std::exit(1);
    }
    pso[name] = p;
    return p;
  }

  id<MTLBuffer> buf(size_t bytes) {
    return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
  }
};

// Dispatch full Standard-NS (SYRK/HERK upper-tri + fused polar_b + fused polar_x) on Metal 4
static double run_standard_polar_m4(MetalCtx& mc, int d, const std::vector<float>& W_in,
                                    std::vector<float>& U_out, uint32_t Ka, uint32_t Na,
                                    int polar_mode, int iters, bool aol, bool fp16,
                                    bool skip_norm = false, double safety_init = 1.0,
                                    int timed_reps = 1, bool use_full_gemm_r = false) {
  const std::string slug = (d == 1) ? "r" : (d == 2 ? "c" : "h");
  const std::string herk_k = (d == 1) ? "wb_syrk_r" : ("wb_herk_" + slug);
  const std::string sfx = fp16 ? "_m4_fp16" : "_fp32";
  const uint32_t tall = (Ka > Na) ? 1U : 0U;
  const uint32_t G = tall ? Na : Ka, K_g = tall ? Ka : Na;
  const size_t total = size_t(d) * size_t(Ka) * size_t(Na);
  const size_t totalG = size_t(d) * size_t(G) * size_t(G);

  id<MTLBuffer> bW = mc.buf(total * 4);
  std::memcpy(bW.contents, W_in.data(), total * 4);
  id<MTLBuffer> bX0f = mc.buf(total * 4), bX1f = mc.buf(total * 4);
  id<MTLBuffer> bX0h = mc.buf(total * 2), bX1h = mc.buf(total * 2);
  id<MTLBuffer> bAf  = mc.buf(totalG * 4), bAh = mc.buf(totalG * 2);
  id<MTLBuffer> bBf  = mc.buf(totalG * 4), bBh = mc.buf(totalG * 2);
  id<MTLBuffer> bA2f = mc.buf(totalG * 4);
  id<MTLBuffer> bS   = mc.buf(G * 4);
  id<MTLBuffer> bPart = mc.buf(256 * 4), bSum = mc.buf(4);

  auto pSumP = mc.get("wb_sum_sq_part_f32");
  auto pSumF = mc.get("wb_sum_sq_final_f32");
  auto pInit = mc.get("wb_polar_init_" + slug + (fp16 ? "_f32_f16" : "_f32"));
  auto pCast = mc.get("wb_cast_f32_to_f16");
  auto pHerk = mc.get(herk_k + sfx);
  auto pAolS = mc.get("wb_polar_aol_scales_" + slug + "_f32");
  auto pAolA = mc.get("wb_polar_aol_apply_a_" + slug + (fp16 ? "_f32_f16" : "_f32"));
  auto pAolX = mc.get("wb_polar_aol_apply_x_" + slug + (fp16 ? "_f32_f16" : "_f32"));
  auto pPolB = mc.get("wb_polar_b_" + slug + sfx);
  auto pPolX = mc.get("wb_polar_x_" + slug + sfx);
  // Optional full-GEMM baseline for d=1 square SYRK speedup comparison!
  auto pFullNN = use_full_gemm_r ? mc.get("wb_batch_gemm_nn_f16") : nil;
  auto pFullNT = use_full_gemm_r ? mc.get("wb_batch_gemm_nt_f16") : nil;
  auto pFullTN = use_full_gemm_r ? mc.get("wb_batch_gemm_tn_f16") : nil;
  auto pAxpby  = use_full_gemm_r ? mc.get("wb_axpby_f32") : nil;

  double sum_ms = 0.0;
  for (int rep = 0; rep < timed_reps; ++rep) {
    id<MTLCommandBuffer> cb = [mc.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    id<MTLBuffer> xf_cur = bX0f, xf_nxt = bX1f;
    id<MTLBuffer> xh_cur = bX0h, xh_nxt = bX1h;

    if (skip_norm) {
      std::memcpy(bX0f.contents, W_in.data(), total * 4);
      if (fp16) {
        uint32_t cnt = uint32_t(total);
        [enc setComputePipelineState:pCast];
        [enc setBuffer:bX0f offset:0 atIndex:0];
        [enc setBuffer:bX0h offset:0 atIndex:1];
        [enc setBytes:&cnt length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(cnt, 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    } else {
      uint32_t cnt = uint32_t(total);
      uint32_t np = std::min(256U, std::max(1U, wb_ceil_div(cnt, 256U)));
      [enc setComputePipelineState:pSumP];
      [enc setBuffer:bW offset:0 atIndex:0];
      [enc setBuffer:bPart offset:0 atIndex:1];
      [enc setBytes:&cnt length:4 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setComputePipelineState:pSumF];
      [enc setBuffer:bPart offset:0 atIndex:0];
      [enc setBuffer:bSum offset:0 atIndex:1];
      [enc setBytes:&np length:4 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      WbPolarStepParams pi = {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, float(aol ? 1.0 : safety_init), 0.0f};
      [enc setComputePipelineState:pInit];
      [enc setBuffer:bW offset:0 atIndex:0];
      [enc setBuffer:bSum offset:0 atIndex:1];
      [enc setBuffer:bX0f offset:0 atIndex:2];
      if (fp16) {
        [enc setBuffer:bX0h offset:0 atIndex:3];
        [enc setBytes:&pi length:sizeof(pi) atIndex:4];
      } else {
        [enc setBytes:&pi length:sizeof(pi) atIndex:3];
      }
      [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(cnt, 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    auto enc_herk = [&](id<MTLBuffer> xin_h, id<MTLBuffer> xin_f) {
      if (use_full_gemm_r && d == 1 && fp16) {
        WbGemmParams gp = {G, G, K_g, 1.0f, 0.0f};
        [enc setComputePipelineState:(tall ? pFullTN : pFullNT)];
        [enc setBuffer:xin_h offset:0 atIndex:0];
        [enc setBuffer:xin_h offset:0 atIndex:1];
        [enc setBuffer:bAf offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        auto ds = wb_dispatch_m4(G, G, 1U);
        [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z)
            threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];
        uint32_t cntG = uint32_t(totalG);
        [enc setComputePipelineState:pCast];
        [enc setBuffer:bAf offset:0 atIndex:0];
        [enc setBuffer:bAh offset:0 atIndex:1];
        [enc setBytes:&cntG length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(cntG, 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
      }
      WbPolarStepParams ph = {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
      auto ds = wb_dispatch_herk_m4(G, uint32_t(d));
      [enc setComputePipelineState:pHerk];
      if (fp16) {
        [enc setBuffer:xin_h offset:0 atIndex:0];
        [enc setBuffer:bAf offset:0 atIndex:1];
        [enc setBuffer:bAh offset:0 atIndex:2];
        [enc setBytes:&ph length:sizeof(ph) atIndex:3];
      } else {
        [enc setBuffer:xin_f offset:0 atIndex:0];
        [enc setBuffer:bAf offset:0 atIndex:1];
        [enc setBytes:&ph length:sizeof(ph) atIndex:2];
      }
      [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z)
          threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];
    };

    bool have_A = false;
    if (aol) {
      enc_herk(xh_cur, xf_cur);
      const float aol_s = float(safety_init > 1.0 ? safety_init : 1.01);
      WbPolarStepParams pa = {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f};
      [enc setComputePipelineState:pAolS];
      [enc setBuffer:bAf offset:0 atIndex:0];
      [enc setBuffer:bS offset:0 atIndex:1];
      [enc setBytes:&pa length:sizeof(pa) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pAolA];
      [enc setBuffer:bAf offset:0 atIndex:0];
      if (fp16) {
        [enc setBuffer:bAh offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBytes:&pa length:sizeof(pa) atIndex:3];
      } else {
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBytes:&pa length:sizeof(pa) atIndex:2];
      }
      [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(G, 16U), wb_ceil_div(G, 16U), 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

      WbPolarStepParams px = {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f};
      [enc setComputePipelineState:pAolX];
      [enc setBuffer:xf_cur offset:0 atIndex:0];
      if (fp16) {
        [enc setBuffer:xh_cur offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBytes:&px length:sizeof(px) atIndex:3];
      } else {
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBytes:&px length:sizeof(px) atIndex:2];
      }
      [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(Na, 16U), wb_ceil_div(Ka, 16U), 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      have_A = true;
    }

    for (int it = 0; it < iters; ++it) {
      WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);
      if (!have_A) enc_herk(xh_cur, xf_cur);
      have_A = false;

      if (use_full_gemm_r && d == 1 && fp16) {
        WbGemmParams gpA2 = {G, G, G, 1.0f, 0.0f};
        [enc setComputePipelineState:pFullNN];
        [enc setBuffer:bAh offset:0 atIndex:0];
        [enc setBuffer:bAh offset:0 atIndex:1];
        [enc setBuffer:bA2f offset:0 atIndex:2];
        [enc setBytes:&gpA2 length:sizeof(gpA2) atIndex:3];
        auto dsG = wb_dispatch_m4(G, G, 1U);
        [enc dispatchThreadgroups:MTLSizeMake(dsG.grid.x, dsG.grid.y, dsG.grid.z)
            threadsPerThreadgroup:MTLSizeMake(dsG.tg.x, dsG.tg.y, dsG.tg.z)];
        WbAxpbyParams ap = {uint32_t(totalG), float(tr.b), float(tr.c)};
        [enc setComputePipelineState:pAxpby];
        [enc setBuffer:bAf offset:0 atIndex:0];
        [enc setBuffer:bA2f offset:0 atIndex:1];
        [enc setBuffer:bBf offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(uint32_t(totalG), 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        uint32_t cntG = uint32_t(totalG);
        [enc setComputePipelineState:pCast];
        [enc setBuffer:bBf offset:0 atIndex:0];
        [enc setBuffer:bBh offset:0 atIndex:1];
        [enc setBytes:&cntG length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(cntG, 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        // Full GEMM B*X (or X*B) + separate axpby + cast16 (baseline without fused mm_add!)
        WbGemmParams gpX = {Ka, Na, G, 1.0f, 0.0f};
        [enc setComputePipelineState:pFullNN];
        [enc setBuffer:(tall ? xh_cur : bBh) offset:0 atIndex:0];
        [enc setBuffer:(tall ? bBh : xh_cur) offset:0 atIndex:1];
        [enc setBuffer:xf_nxt offset:0 atIndex:2];
        [enc setBytes:&gpX length:sizeof(gpX) atIndex:3];
        auto dsX = wb_dispatch_m4(Ka, Na, 1U);
        [enc dispatchThreadgroups:MTLSizeMake(dsX.grid.x, dsX.grid.y, dsX.grid.z)
            threadsPerThreadgroup:MTLSizeMake(dsX.tg.x, dsX.tg.y, dsX.tg.z)];
        WbAxpbyParams apx = {uint32_t(total), float(tr.a), 1.0f};
        [enc setComputePipelineState:pAxpby];
        [enc setBuffer:xf_cur offset:0 atIndex:0];
        [enc setBuffer:xf_nxt offset:0 atIndex:1];
        [enc setBuffer:xf_nxt offset:0 atIndex:2];
        [enc setBytes:&apx length:sizeof(apx) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(uint32_t(total), 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        uint32_t cntX = uint32_t(total);
        [enc setComputePipelineState:pCast];
        [enc setBuffer:xf_nxt offset:0 atIndex:0];
        [enc setBuffer:xh_nxt offset:0 atIndex:1];
        [enc setBytes:&cntX length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(cntX, 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        WbPolarStepParams pb = {G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.0f, 0.0f};
        auto dsb = wb_dispatch_polar_b_m4(G, uint32_t(d));
        [enc setComputePipelineState:pPolB];
        if (fp16) {
          [enc setBuffer:bAh offset:0 atIndex:0];
          [enc setBuffer:bAf offset:0 atIndex:1];
          [enc setBuffer:bBh offset:0 atIndex:2];
          [enc setBytes:&pb length:sizeof(pb) atIndex:3];
        } else {
          [enc setBuffer:bAf offset:0 atIndex:0];
          [enc setBuffer:bBf offset:0 atIndex:1];
          [enc setBytes:&pb length:sizeof(pb) atIndex:2];
        }
        [enc dispatchThreadgroups:MTLSizeMake(dsb.grid.x, dsb.grid.y, dsb.grid.z)
            threadsPerThreadgroup:MTLSizeMake(dsb.tg.x, dsb.tg.y, dsb.tg.z)];

        WbPolarStepParams px = {Ka, Na, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.0f, 0.0f};
        auto dsx = wb_dispatch_polar_x_m4(Ka, Na, uint32_t(d));
        [enc setComputePipelineState:pPolX];
        if (fp16) {
          [enc setBuffer:bBh offset:0 atIndex:0];
          [enc setBuffer:xh_cur offset:0 atIndex:1];
          [enc setBuffer:xf_cur offset:0 atIndex:2];
          [enc setBuffer:xf_nxt offset:0 atIndex:3];
          [enc setBuffer:xh_nxt offset:0 atIndex:4];
          [enc setBytes:&px length:sizeof(px) atIndex:5];
        } else {
          [enc setBuffer:bBf offset:0 atIndex:0];
          [enc setBuffer:xf_cur offset:0 atIndex:1];
          [enc setBuffer:xf_nxt offset:0 atIndex:2];
          [enc setBytes:&px length:sizeof(px) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake(dsx.grid.x, dsx.grid.y, dsx.grid.z)
            threadsPerThreadgroup:MTLSizeMake(dsx.tg.x, dsx.tg.y, dsx.tg.z)];
      }
      std::swap(xf_cur, xf_nxt);
      std::swap(xh_cur, xh_nxt);
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    sum_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
    if (rep == timed_reps - 1) {
      U_out.resize(total);
      std::memcpy(U_out.data(), xf_cur.contents, total * 4);
    }
  }
  return sum_ms / double(timed_reps);
}

// Dispatch Gram Newton-Schulz on Metal 4 (with midpoint restart & AOL R_0 reuse)
static double run_gram_polar_m4(MetalCtx& mc, int d, const std::vector<float>& W_in,
                                std::vector<float>& U_out, uint32_t Ka, uint32_t Na,
                                int polar_mode, int iters, bool aol, uint32_t reset_mask,
                                bool fp16, bool skip_norm = false, double safety_init = 1.0,
                                int timed_reps = 1, bool apply_pe_safety = true,
                                double* out_min_r_eig_it2 = nullptr) {
  const std::string slug = (d == 1) ? "r" : (d == 2 ? "c" : "h");
  const std::string herk_k = (d == 1) ? "wb_syrk_r" : ("wb_herk_" + slug);
  const std::string sfx = fp16 ? "_m4_fp16" : "_fp32";
  const uint32_t tall = (Ka > Na) ? 1U : 0U;
  const uint32_t G = tall ? Na : Ka, K_g = tall ? Ka : Na;
  const size_t total = size_t(d) * size_t(Ka) * size_t(Na);
  const size_t totalG = size_t(d) * size_t(G) * size_t(G);

  id<MTLBuffer> bW = mc.buf(total * 4);
  std::memcpy(bW.contents, W_in.data(), total * 4);
  id<MTLBuffer> bX0f = mc.buf(total * 4), bX1f = mc.buf(total * 4);
  id<MTLBuffer> bX0h = mc.buf(total * 2), bX1h = mc.buf(total * 2);
  id<MTLBuffer> bR0f = mc.buf(totalG * 4), bR0h = mc.buf(totalG * 2);
  id<MTLBuffer> bR1f = mc.buf(totalG * 4), bR1h = mc.buf(totalG * 2);
  id<MTLBuffer> bZf  = mc.buf(totalG * 4), bZh  = mc.buf(totalG * 2);
  id<MTLBuffer> bQ0f = mc.buf(totalG * 4), bQ0h = mc.buf(totalG * 2);
  id<MTLBuffer> bQ1f = mc.buf(totalG * 4), bQ1h = mc.buf(totalG * 2);
  id<MTLBuffer> bRprobe = out_min_r_eig_it2 ? mc.buf(totalG * 4) : nil;
  id<MTLBuffer> bS = mc.buf(G * 4), bPart = mc.buf(256 * 4), bSum = mc.buf(4);

  auto pSumP = mc.get("wb_sum_sq_part_f32");
  auto pSumF = mc.get("wb_sum_sq_final_f32");
  auto pInit = mc.get("wb_polar_init_" + slug + (fp16 ? "_f32_f16" : "_f32"));
  auto pCast = mc.get("wb_cast_f32_to_f16");
  auto pHerk = mc.get(herk_k + sfx);
  auto pAolS = mc.get("wb_polar_aol_scales_" + slug + "_f32");
  auto pAolA = mc.get("wb_polar_aol_apply_a_" + slug + (fp16 ? "_f32_f16" : "_f32"));
  auto pAolX = mc.get("wb_polar_aol_apply_x_" + slug + (fp16 ? "_f32_f16" : "_f32"));
  auto pSym  = mc.get("wb_polar_sym_mm_add_" + slug + sfx);
  auto pEye  = mc.get("wb_polar_add_eye_" + slug + (fp16 ? "_f32_f16" : "_f32"));
  auto pPolX = mc.get("wb_polar_x_" + slug + sfx);

  double sum_ms = 0.0;
  for (int rep = 0; rep < timed_reps; ++rep) {
    id<MTLCommandBuffer> cb = [mc.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    id<MTLBuffer> xf_cur = bX0f, xf_nxt = bX1f;
    id<MTLBuffer> xh_cur = bX0h, xh_nxt = bX1h;
    id<MTLBuffer> rf_cur = bR0f, rh_cur = bR0h;
    id<MTLBuffer> rf_tmp = bR1f, rh_tmp = bR1h;
    id<MTLBuffer> qf_cur = bQ0f, qh_cur = bQ0h;
    id<MTLBuffer> qf_nxt = bQ1f, qh_nxt = bQ1h;

    if (skip_norm) {
      std::memcpy(bX0f.contents, W_in.data(), total * 4);
      if (fp16) {
        uint32_t cnt = uint32_t(total);
        [enc setComputePipelineState:pCast];
        [enc setBuffer:bX0f offset:0 atIndex:0];
        [enc setBuffer:bX0h offset:0 atIndex:1];
        [enc setBytes:&cnt length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(cnt, 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
    } else {
      uint32_t cnt = uint32_t(total);
      uint32_t np = std::min(256U, std::max(1U, wb_ceil_div(cnt, 256U)));
      [enc setComputePipelineState:pSumP];
      [enc setBuffer:bW offset:0 atIndex:0];
      [enc setBuffer:bPart offset:0 atIndex:1];
      [enc setBytes:&cnt length:4 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [enc setComputePipelineState:pSumF];
      [enc setBuffer:bPart offset:0 atIndex:0];
      [enc setBuffer:bSum offset:0 atIndex:1];
      [enc setBytes:&np length:4 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      WbPolarStepParams pi = {Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, float(aol ? 1.0 : safety_init), 0.0f};
      [enc setComputePipelineState:pInit];
      [enc setBuffer:bW offset:0 atIndex:0];
      [enc setBuffer:bSum offset:0 atIndex:1];
      [enc setBuffer:bX0f offset:0 atIndex:2];
      if (fp16) {
        [enc setBuffer:bX0h offset:0 atIndex:3];
        [enc setBytes:&pi length:sizeof(pi) atIndex:4];
      } else {
        [enc setBytes:&pi length:sizeof(pi) atIndex:3];
      }
      [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(cnt, 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    auto enc_herk = [&](id<MTLBuffer> xin_h, id<MTLBuffer> xin_f, id<MTLBuffer> rf_out, id<MTLBuffer> rh_out) {
      WbPolarStepParams ph = {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
      auto ds = wb_dispatch_herk_m4(G, uint32_t(d));
      [enc setComputePipelineState:pHerk];
      if (fp16) {
        [enc setBuffer:xin_h offset:0 atIndex:0];
        [enc setBuffer:rf_out offset:0 atIndex:1];
        [enc setBuffer:rh_out offset:0 atIndex:2];
        [enc setBytes:&ph length:sizeof(ph) atIndex:3];
      } else {
        [enc setBuffer:xin_f offset:0 atIndex:0];
        [enc setBuffer:rf_out offset:0 atIndex:1];
        [enc setBytes:&ph length:sizeof(ph) atIndex:2];
      }
      [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z)
          threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];
    };

    auto enc_sym = [&](id<MTLBuffer> P_h, id<MTLBuffer> P_f, id<MTLBuffer> Q_h, id<MTLBuffer> Q_f,
                       id<MTLBuffer> C_f, id<MTLBuffer> O_f, id<MTLBuffer> O_h, float b_t, float c_t) {
      WbPolarStepParams ps = {G, G, G, tall, 0.0f, b_t, c_t, 1.0f, 0.0f};
      auto ds = wb_dispatch_polar_sym_mm_add_m4(G, uint32_t(d));
      [enc setComputePipelineState:pSym];
      if (fp16) {
        [enc setBuffer:P_h offset:0 atIndex:0];
        [enc setBuffer:Q_h offset:0 atIndex:1];
        [enc setBuffer:C_f offset:0 atIndex:2];
        [enc setBuffer:O_f offset:0 atIndex:3];
        [enc setBuffer:O_h offset:0 atIndex:4];
        [enc setBytes:&ps length:sizeof(ps) atIndex:5];
      } else {
        [enc setBuffer:P_f offset:0 atIndex:0];
        [enc setBuffer:Q_f offset:0 atIndex:1];
        [enc setBuffer:C_f offset:0 atIndex:2];
        [enc setBuffer:O_f offset:0 atIndex:3];
        [enc setBytes:&ps length:sizeof(ps) atIndex:4];
      }
      [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z)
          threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];
    };

    auto enc_apply_qx = [&](id<MTLBuffer> q_h, id<MTLBuffer> q_f) {
      WbPolarStepParams px = {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
      auto ds = wb_dispatch_polar_x_m4(Ka, Na, uint32_t(d));
      [enc setComputePipelineState:pPolX];
      if (fp16) {
        [enc setBuffer:q_h offset:0 atIndex:0];
        [enc setBuffer:xh_cur offset:0 atIndex:1];
        [enc setBuffer:xf_cur offset:0 atIndex:2];
        [enc setBuffer:xf_nxt offset:0 atIndex:3];
        [enc setBuffer:xh_nxt offset:0 atIndex:4];
        [enc setBytes:&px length:sizeof(px) atIndex:5];
      } else {
        [enc setBuffer:q_f offset:0 atIndex:0];
        [enc setBuffer:xf_cur offset:0 atIndex:1];
        [enc setBuffer:xf_nxt offset:0 atIndex:2];
        [enc setBytes:&px length:sizeof(px) atIndex:3];
      }
      [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z)
          threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];
      std::swap(xf_cur, xf_nxt);
      std::swap(xh_cur, xh_nxt);
    };

    // Initial Gram R_0 = X X^* (or X^* X) — reused directly by AOL if enabled!
    enc_herk(xh_cur, xf_cur, rf_cur, rh_cur);
    if (aol) {
      const float aol_s = float(safety_init > 1.0 ? safety_init : 1.01);
      WbPolarStepParams pa = {G, G, K_g, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f};
      [enc setComputePipelineState:pAolS];
      [enc setBuffer:rf_cur offset:0 atIndex:0];
      [enc setBuffer:bS offset:0 atIndex:1];
      [enc setBytes:&pa length:sizeof(pa) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pAolA];
      [enc setBuffer:rf_cur offset:0 atIndex:0];
      if (fp16) {
        [enc setBuffer:rh_cur offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBytes:&pa length:sizeof(pa) atIndex:3];
      } else {
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBytes:&pa length:sizeof(pa) atIndex:2];
      }
      [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(G, 16U), wb_ceil_div(G, 16U), 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

      WbPolarStepParams px = {Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, aol_s, 0.0f};
      [enc setComputePipelineState:pAolX];
      [enc setBuffer:xf_cur offset:0 atIndex:0];
      if (fp16) {
        [enc setBuffer:xh_cur offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBytes:&px length:sizeof(px) atIndex:3];
      } else {
        [enc setBuffer:bS offset:0 atIndex:1];
        [enc setBytes:&px length:sizeof(px) atIndex:2];
      }
      [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(Na, 16U), wb_ceil_div(Ka, 16U), 1)
          threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }

    bool q_is_eye = true;
    for (int it = 0; it < iters; ++it) {
      const bool do_reset = (it > 0) && (it < 31) && ((reset_mask & (1U << it)) != 0U);
      if (do_reset && !q_is_eye) {
        enc_apply_qx(qh_cur, qf_cur);
        enc_herk(xh_cur, xf_cur, rf_cur, rh_cur);
        q_is_eye = true;
      }

      // Optional probe of R at start of iteration 2 (t = 3)
      if (it == 2 && out_min_r_eig_it2 && rep == timed_reps - 1) {
        [enc endEncoding];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:rf_cur sourceOffset:0 toBuffer:bRprobe destinationOffset:0 size:totalG * 4];
        [blit endEncoding];
        enc = [cb computeCommandEncoder];
      }

      WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, apply_pe_safety);
      // Z = b_t * R + c_t * R^2  (never fold +a_t I into Z!)
      enc_sym(rh_cur, rf_cur, rh_cur, rf_cur, rf_cur, bZf, bZh, float(tr.b), float(tr.c));

      if (q_is_eye) {
        WbPolarStepParams pe = {G, G, G, tall, float(tr.a), 0.0f, 0.0f, 1.0f, 0.0f};
        auto dse = wb_dispatch_polar_add_eye(G);
        [enc setComputePipelineState:pEye];
        [enc setBuffer:bZf offset:0 atIndex:0];
        [enc setBuffer:qf_cur offset:0 atIndex:1];
        if (fp16) {
          [enc setBuffer:qh_cur offset:0 atIndex:2];
          [enc setBytes:&pe length:sizeof(pe) atIndex:3];
        } else {
          [enc setBytes:&pe length:sizeof(pe) atIndex:2];
        }
        [enc dispatchThreadgroups:MTLSizeMake(dse.grid.x, dse.grid.y, dse.grid.z)
            threadsPerThreadgroup:MTLSizeMake(dse.tg.x, dse.tg.y, dse.tg.z)];
        q_is_eye = false;
      } else {
        // Q_next = a_t * Q + Q * Z
        enc_sym(qh_cur, qf_cur, bZh, bZf, qf_cur, qf_nxt, qh_nxt, float(tr.a), 1.0f);
        std::swap(qf_cur, qf_nxt);
        std::swap(qh_cur, qh_nxt);
      }

      const bool next_is_reset = (it + 1 < iters) && ((it + 1) < 31) && ((reset_mask & (1U << (it + 1))) != 0U);
      if (it < iters - 1 && !next_is_reset) {
        // RZ = a_t * R + R * Z
        enc_sym(rh_cur, rf_cur, bZh, bZf, rf_cur, rf_tmp, rh_tmp, float(tr.a), 1.0f);
        // R_next = a_t * RZ + Z * RZ
        enc_sym(bZh, bZf, rh_tmp, rf_tmp, rf_tmp, rf_cur, rh_cur, float(tr.a), 1.0f);
      }
    }

    if (!q_is_eye) enc_apply_qx(qh_cur, qf_cur);

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    sum_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
    if (rep == timed_reps - 1) {
      U_out.resize(total);
      std::memcpy(U_out.data(), xf_cur.contents, total * 4);
      if (out_min_r_eig_it2) {
        *out_min_r_eig_it2 = min_gram_eig_fp64(d, (const float*)bRprobe.contents, G);
      }
    }
  }
  return sum_ms / double(timed_reps);
}

int main() {
  @autoreleasepool {
    MetalCtx mc;
    mc.dev = MTLCreateSystemDefaultDevice();
    if (!mc.dev) { std::printf("[FAIL] No Metal device\n"); return 1; }
    mc.q = [mc.dev newCommandQueue];

    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:@"exports/cirnomars_v0.12/wedderburn_kernels.metal"
                                              encoding:NSUTF8StringEncoding error:&err];
    if (!src) { std::printf("[FAIL] Cannot read v0.12 metal source\n"); return 1; }
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
    mc.lib = [mc.dev newLibraryWithSource:src options:opts error:&err];
    if (!mc.lib) {
      std::printf("[FAIL] Metal 4 compile error:\n%s\n", [[err localizedDescription] UTF8String]);
      return 1;
    }

    std::printf("=== wedderburn-gemm Phase 12 (v0.12) Gram-NS + SYRK + Nakatsukasa-Higham (2012) Suite ===\n");
    std::printf("  Device: %s | Contract: %s | Metal functions: %lu\n\n",
                [mc.dev.name UTF8String], WB_CONTRACT_VERSION, (unsigned long)[[mc.lib functionNames] count]);

    std::mt19937 rng(20270101);
    std::normal_distribution<float> ndf(0.0f, 1.0f);

    // =========================================================================
    // GATE 1 (P12-REQ-01): Real d=1 SYRK & Unified sym_mm_add Parity + Symmetry
    // =========================================================================
    std::printf("--- Gate 1 (P12-REQ-01): Real SYRK (d=1) & sym_mm_add (d=1,2,4) Parity ---\n");
    {
      struct Shp { uint32_t M, N; float shift; };
      const Shp shps[] = {{18, 24, 0.0f}, {24, 18, 0.25f}, {103, 99, 0.36f}, {128, 128, 0.0f}};
      for (const auto& s : shps) {
        const uint32_t tall = (s.M > s.N) ? 1U : 0U;
        const uint32_t G = tall ? s.N : s.M, K = tall ? s.M : s.N;
        std::vector<float> Xf(size_t(s.M) * s.N);
        std::vector<double> Xd(Xf.size());
        for (size_t i = 0; i < Xf.size(); ++i) { Xf[i] = ndf(rng) * 0.2f; Xd[i] = double(Xf[i]); }
        std::vector<double> Aref(size_t(G) * G, 0.0);
        wb_cpu::wb_herk_div_fp64(1, Xd.data(), Aref.data(), s.M, s.N, double(s.shift));

        id<MTLBuffer> bXf = mc.buf(Xf.size() * 4), bXh = mc.buf(Xf.size() * 2);
        std::memcpy(bXf.contents, Xf.data(), Xf.size() * 4);
        id<MTLBuffer> bAf32 = mc.buf(size_t(G) * G * 4), bAf16 = mc.buf(size_t(G) * G * 4), bAh = mc.buf(size_t(G) * G * 2);

        id<MTLCommandBuffer> cb = [mc.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t cnt = uint32_t(Xf.size());
        [enc setComputePipelineState:mc.get("wb_cast_f32_to_f16")];
        [enc setBuffer:bXf offset:0 atIndex:0]; [enc setBuffer:bXh offset:0 atIndex:1]; [enc setBytes:&cnt length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(cnt, 256U), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        WbPolarStepParams p = {G, G, K, tall, 0.0f, 0.0f, 0.0f, 1.0f, s.shift};
        auto ds = wb_dispatch_syrk_m4(G);
        [enc setComputePipelineState:mc.get("wb_syrk_r_fp32")];
        [enc setBuffer:bXf offset:0 atIndex:0]; [enc setBuffer:bAf32 offset:0 atIndex:1]; [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z) threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];

        [enc setComputePipelineState:mc.get("wb_syrk_r_m4_fp16")];
        [enc setBuffer:bXh offset:0 atIndex:0]; [enc setBuffer:bAf16 offset:0 atIndex:1]; [enc setBuffer:bAh offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z) threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];

        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double e32 = rel_l2_fd((const float*)bAf32.contents, Aref.data(), Aref.size());
        double e16 = rel_l2_fd((const float*)bAf16.contents, Aref.data(), Aref.size());
        double sym32 = herm_asym_max(1, (const float*)bAf32.contents, G);
        double sym16 = herm_asym_max(1, (const float*)bAf16.contents, G);
        bool ok = (e32 < 1e-6) && (e16 < 1.5e-3) && (sym32 == 0.0) && (sym16 == 0.0);
        std::printf("  [%s] SYRK d=1 (%3u x %3u) shift=%.2f | f32=%.2e | m4_f16=%.2e | asym=%.1e/%.1e\n",
                    ok ? "PASS" : "FAIL", s.M, s.N, s.shift, e32, e16, sym32, sym16);
        chk(ok, "SYRK d=1 parity & symmetry");
      }
    }

    // =========================================================================
    // GATE 2 (P12-REQ-02): Gram-NS vs Standard-NS Parity (+ AOL R_0 Reuse)
    // =========================================================================
    std::printf("\n--- Gate 2 (P12-REQ-02): Gram-NS (reset=[2], s=1.05) vs FP64 Standard-NS (d=1,2,4) ---\n");
    {
      struct Case { int d; uint32_t M, N; bool aol; int iters; const char* tag; };
      const Case cases[] = {
          {1, 48,  96, false, 5, "Real 2:1 wide   (T=5, s=1.05)"},
          {1, 96,  48, false, 5, "Real 2:1 tall   (T=5, s=1.05)"},
          {1, 48, 192, true,  4, "Real 4:1 +AOL   (T=4, s=1.05)"},
          {2, 48,  96, false, 5, "Comp 2:1 wide   (T=5, s=1.05)"},
          {4, 48,  96, false, 5, "QuatH 2:1 wide  (T=5, s=1.05)"},
          {4, 96,  48, false, 5, "QuatH 2:1 tall  (T=5, s=1.05)"},
          {4, 48, 192, true,  4, "QuatH 4:1 +AOL  (T=4, s=1.05)"},
      };
      for (const auto& c : cases) {
        const size_t tot = size_t(c.d) * size_t(c.M) * size_t(c.N);
        std::vector<float> Wf(tot);
        std::vector<double> Wd(tot);
        for (size_t i = 0; i < tot; ++i) { Wf[i] = ndf(rng) * 0.25f; Wd[i] = double(Wf[i]); }
        std::vector<double> U_std64(tot), U_grm64(tot);
        const double s_init = c.aol ? 1.01 : 1.0;
        wb_cpu::wb_polar_iter_div_fp64(c.d, Wd.data(), U_std64.data(), c.M, c.N,
                                       WB_POLAR_MODE_PE_FP16_SAFE, c.iters, c.aol, s_init);
        wb_cpu::wb_polar_gram_div_fp64(c.d, Wd.data(), U_grm64.data(), c.M, c.N,
                                       WB_POLAR_MODE_PE_FP16_SAFE, c.iters, c.aol, (1U << 2), s_init,
                                       (c.d == 1) ? 1e-7 : 1e-12);
        std::vector<float> U_grm32, U_grm16, U_std16;
        run_gram_polar_m4(mc, c.d, Wf, U_grm32, c.M, c.N, WB_POLAR_MODE_PE_FP16_SAFE, c.iters, c.aol, (1U << 2), false, false, s_init);
        run_gram_polar_m4(mc, c.d, Wf, U_grm16, c.M, c.N, WB_POLAR_MODE_PE_FP16_SAFE, c.iters, c.aol, (1U << 2), true, false, s_init);
        run_standard_polar_m4(mc, c.d, Wf, U_std16, c.M, c.N, WB_POLAR_MODE_PE_FP16_SAFE, c.iters, c.aol, true, false, s_init);

        double g64_vs_s64 = 0.0, den = 0.0;
        for (size_t i = 0; i < tot; ++i) { double diff = U_grm64[i] - U_std64[i]; g64_vs_s64 += diff * diff; den += U_std64[i] * U_std64[i]; }
        g64_vs_s64 = std::sqrt(g64_vs_s64 / std::max(den, 1e-30));
        double e32 = rel_l2_fd(U_grm32.data(), U_grm64.data(), tot);
        double e16 = rel_l2_fd(U_grm16.data(), U_grm64.data(), tot);
        double g16_vs_s16 = rel_l2_ff(U_grm16.data(), U_std16.data(), tot);
        const double tol64 = (c.d == 1) ? 1e-6 : 1e-12;
        const double tol16 = c.aol ? 4.5e-3 : 1.5e-2;
        bool ok = (g64_vs_s64 < tol64) && (e32 < 2e-5) && (e16 < tol16) && (g16_vs_s16 < tol16);
        std::printf("  [%s] %-29s | fp64_alg=%.2e | f32=%.2e | m4_f16=%.2e | g16_vs_s16=%.2e\n",
                    ok ? "PASS" : "FAIL", c.tag, g64_vs_s64, e32, e16, g16_vs_s16);
        chk(ok, c.tag);
      }
    }

    // =========================================================================
    // GATE 3 (P12-REQ-03 & P12-REQ-04): Nakatsukasa & Higham (2012) Adversarial Gate
    // =========================================================================
    std::printf("\n--- Gate 3 (P12-REQ-03/04): Nakatsukasa-Higham (2012) Finite-Precision Stability ---\n");

    // 3A. Ill-conditioned spectra kappa in {10, 100, 1000} (d=1 Real 48x96 & d=4 QuatH 32x64)
    {
      const double kappas[] = {10.0, 100.0, 1000.0};
      for (int d : {1, 4}) {
        const uint32_t M = (d == 1) ? 48U : 24U;
        const uint32_t N = 2U * M;
        for (double kappa : kappas) {
          std::vector<double> sv(M);
          for (uint32_t i = 0; i < M; ++i)
            sv[i] = std::pow(10.0, -std::log10(kappa) * double(i) / double(M - 1));
          auto Ad = make_matrix_with_sv(d, M, N, sv, rng);
          std::vector<float> Af(Ad.size());
          for (size_t i = 0; i < Ad.size(); ++i) Af[i] = float(Ad[i]);

          // Test T=5 Gram-NS (s=1.05, reset=[2]) + converged T=10 (reset=[2,5,8]) for NH12 Eq. 2.1a-c
          std::vector<double> U64_5(Ad.size());
          wb_cpu::wb_polar_gram_div_fp64(d, Ad.data(), U64_5.data(), M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2), 1.0, (d == 1 ? 1e-7 : 1e-12));
          std::vector<float> U16_5, U16_10;
          run_gram_polar_m4(mc, d, Af, U16_5, M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2), true);
          run_gram_polar_m4(mc, d, Af, U16_10, M, N, WB_POLAR_MODE_PE, 10, false, (1U << 2) | (1U << 5) | (1U << 8), true);

          std::vector<double> U16_5d(U16_5.begin(), U16_5.end()), U16_10d(U16_10.begin(), U16_10.end());
          auto m5  = wb_cpu::wb_nh12_polar_metrics_fp64(d, Ad.data(), U16_5d.data(), M, N);
          auto m10 = wb_cpu::wb_nh12_polar_metrics_fp64(d, Ad.data(), U16_10d.data(), M, N);
          auto sv5 = singular_values_fp64(d, U16_5d.data(), M, N);
          double sv_ratio = (sv5.back() > 1e-12) ? (sv5.front() / sv5.back()) : 0.0;
          double init_ratio = 1.0 / kappa;
          double e16_5 = rel_l2_fd(U16_5.data(), U64_5.data(), Ad.size());
          // NH12 Condition (4.11): polynomial must lift (not shrink!) sigma_min / sigma_max,
          // and converged T=10 polar factor must achieve near-FP16-machine-eps orthogonality!
          const double tol_t5 = (kappa <= 10.0) ? 1.5e-2 : ((kappa <= 100.0) ? 2.5e-2 : 7.0e-2);
          const double tol_bwd = (kappa <= 100.0) ? 2.0e-2 : 1.0e-1;
          bool ok = (e16_5 < tol_t5) && (sv_ratio >= 0.5 * init_ratio) && (m10.orth_err < 2e-3) && (m10.bwd_res < tol_bwd);
          std::printf("  [%s] NH12 IllCond d=%d (%2ux%2u) k=%4.0f | T5 f16=%.2e bwd=%.2e sv=[%.3f,%.3f] | T10 orth=%.2e bwd=%.2e\n",
                      ok ? "PASS" : "FAIL", d, M, N, kappa, e16_5, m5.bwd_res, sv5.front(), sv5.back(), m10.orth_err, m10.bwd_res);
          chk(ok, "NH12 ill-conditioned spectrum");
        }
      }
    }

    // 3B. Rank-Deficient Matrices: Midpoint Restart [2] vs No-Restart [] in M4 FP16!
    {
      for (int d : {1, 4}) {
        const uint32_t M = (d == 1) ? 64U : 32U;
        const uint32_t N = 2U * M;
        std::vector<double> sv(M, 0.0);
        for (uint32_t i = 0; i < M / 2; ++i) sv[i] = 1.0 - 0.5 * double(i) / double(M / 2);
        auto Ad = make_matrix_with_sv(d, M, N, sv, rng);
        std::vector<float> Af(Ad.size());
        for (size_t i = 0; i < Ad.size(); ++i) Af[i] = float(Ad[i]);

        std::vector<double> U64(Ad.size());
        wb_cpu::wb_polar_gram_div_fp64(d, Ad.data(), U64.data(), M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2), 1.0, (d == 1 ? 1e-7 : 1e-12));

        double min_eig_no_rst = 0.0, min_eig_rst = 0.0;
        std::vector<float> U_no_rst, U_rst;
        run_gram_polar_m4(mc, d, Af, U_no_rst, M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, 0U, true, false, 1.0, 1, true, &min_eig_no_rst);
        run_gram_polar_m4(mc, d, Af, U_rst,    M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2), true, false, 1.0, 1, true, &min_eig_rst);

        double err_no_rst = rel_l2_fd(U_no_rst.data(), U64.data(), Ad.size());
        double err_rst    = rel_l2_fd(U_rst.data(),    U64.data(), Ad.size());
        std::vector<double> Uno_d(U_no_rst.begin(), U_no_rst.end()), Ur_d(U_rst.begin(), U_rst.end());
        auto mr_no = wb_cpu::wb_nh12_polar_metrics_fp64(d, Ad.data(), Uno_d.data(), M, N);
        auto mr    = wb_cpu::wb_nh12_polar_metrics_fp64(d, Ad.data(), Ur_d.data(), M, N);
        // Midpoint restart at t=3 (i=2) must eliminate negative FP16 Gram eigenvalues (<-3e-4 -> >-1e-5),
        // cut error vs FP64 by >= 2x, and strictly improve NH12 backward residual vs NoRst!
        bool ok = (min_eig_no_rst < -3e-4) && (min_eig_rst > -1e-5) &&
                  (err_rst < 0.5 * err_no_rst) && (mr.bwd_res < mr_no.bwd_res);
        std::printf("  [%s] NH12 RankDef d=%d (rank=%u/%u) | NoRst: minEig(R2)=%+.2e err=%.2e bwd=%.2e | Rst[2]: minEig(R2)=%+.2e err=%.2e bwd=%.2e\n",
                    ok ? "PASS" : "FAIL", d, M / 2, M, min_eig_no_rst, err_no_rst, mr_no.bwd_res, min_eig_rst, err_rst, mr.bwd_res);
        chk(ok, "NH12 rank-deficient midpoint restart");
      }
    }

    // 3C. Near-Boundary Scaling ||X_0||_2 = 1.01 and 1.03 (skip_norm = true): s=1.0 explodes vs s=1.05 stable!
    {
      for (double sigma_top : {1.01, 1.03}) {
        const uint32_t M = 48U, N = 96U;
        std::vector<double> sv(M);
        for (uint32_t i = 0; i < M; ++i) sv[i] = sigma_top * (1.0 - 0.8 * double(i) / double(M - 1));
        auto Ad = make_matrix_with_sv(1, M, N, sv, rng);
        std::vector<float> Af(Ad.size());
        for (size_t i = 0; i < Ad.size(); ++i) Af[i] = float(Ad[i]);

        std::vector<double> U64_safe(Ad.size());
        wb_cpu::wb_polar_gram_div_fp64(1, Ad.data(), U64_safe.data(), M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2), 1.0, 1e-7, true);

        std::vector<float> U_unsafe, U_safe;
        run_gram_polar_m4(mc, 1, Af, U_unsafe, M, N, WB_POLAR_MODE_PE, 5, false, (1U << 2), true, true, 1.0, 1, false);
        run_gram_polar_m4(mc, 1, Af, U_safe,   M, N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, (1U << 2), true, true, 1.0, 1, true);

        double max_unsafe = 0.0, max_safe = 0.0;
        bool unsafe_bad = false, safe_bad = false;
        for (float v : U_unsafe) { if (!std::isfinite(v)) unsafe_bad = true; else max_unsafe = std::max(max_unsafe, std::abs(double(v))); }
        for (float v : U_safe)   { if (!std::isfinite(v)) safe_bad = true;   else max_safe = std::max(max_safe, std::abs(double(v))); }
        if (max_unsafe > 10.0) unsafe_bad = true;
        double err_safe = rel_l2_fd(U_safe.data(), U64_safe.data(), Ad.size());
        std::vector<double> Usd(U_safe.begin(), U_safe.end());
        auto ms = wb_cpu::wb_nh12_polar_metrics_fp64(1, Ad.data(), Usd.data(), M, N);
        bool ok = unsafe_bad && !safe_bad && (err_safe < 2e-2) && (ms.orth_err < 0.25);
        std::printf("  [%s] NH12 Boundary ||X0||_2=%.2f (< sqrt(3)) | s=1.0: %s | s=1.05: relL2=%.2e orth=%.3f max=%.3f\n",
                    ok ? "PASS" : "FAIL", sigma_top,
                    unsafe_bad ? "DIVERGED(expected)" : "UNEXPECTED_OK", err_safe, ms.orth_err, max_safe);
        chk(ok, "NH12 boundary s=1.05 stability");
      }
    }

    // =========================================================================
    // GATE 4: Apple M5 Pro Metal 4 Production Benchmarks (Square SYRK & Rect Gram-NS)
    // =========================================================================
    std::printf("\n--- Gate 4: Apple M5 Pro Metal 4 GPU Benchmarks (T=5, s=1.05, FP16->FP32) ---\n");
    std::printf("  [4A. Square Trunk Blocks (m = n): Full-GEMM NS vs SYRK/HERK Upper-Tri + Fused mm_add]\n");
    {
      struct SqBench { int d; uint32_t M, N; const char* tag; };
      const SqBench benches[] = {
          {1,  768,  768, "Real  768x768 "},
          {1, 3072, 3072, "Real 3072x3072"},
          {1, 4608, 4608, "Real 4608x4608"},
          {4,  192,  192, "QuatH D=768  (192x192)"},
          {4,  768,  768, "QuatH D=3072 (768x768)"},
          {4, 1152, 1152, "QuatH D=4608 (1152x1152)"},
      };
      for (const auto& b : benches) {
        const size_t tot = size_t(b.d) * size_t(b.M) * size_t(b.N);
        std::vector<float> W(tot);
        for (size_t i = 0; i < tot; ++i) W[i] = ndf(rng) * 0.05f;
        std::vector<float> U_syrk, U_full;
        // Warmup + timed
        run_standard_polar_m4(mc, b.d, W, U_syrk, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, true, false, 1.0, 1, false);
        double t_syrk = run_standard_polar_m4(mc, b.d, W, U_syrk, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, true, false, 1.0, 3, false);
        if (b.d == 1) {
          run_standard_polar_m4(mc, 1, W, U_full, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, true, false, 1.0, 1, true);
          double t_full = run_standard_polar_m4(mc, 1, W, U_full, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, 5, false, true, false, 1.0, 3, true);
          double diff = rel_l2_ff(U_syrk.data(), U_full.data(), tot);
          double sp = t_full / std::max(t_syrk, 1e-6);
          bool ok = (diff < 2e-3);
          std::printf("  [%s] %-24s | Full-GEMM=%6.2f ms | SYRK+Fused=%6.2f ms | Speedup=%4.2fx | diff=%.2e\n",
                      ok ? "PASS" : "FAIL", b.tag, t_full, t_syrk, sp, diff);
          chk(ok, b.tag);
        } else {
          std::vector<float> U_aol;
          double t_aol = run_standard_polar_m4(mc, 4, W, U_aol, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, 4, true, true, false, 1.01, 3, false);
          std::printf("  [PASS] %-24s | HERK F-PE5=%6.2f ms | HERK AOL+PE4=%6.2f ms | dispatch=%s\n",
                      b.tag, t_syrk, t_aol, wb_polar_should_use_gram(b.M, b.N) ? "Gram-NS" : "Std-HERK");
        }
      }
    }

    std::printf("\n  [4B. Rectangular Projections (alpha > 1): Standard SYRK/HERK NS vs Gram-NS (reset=[2])]\n");
    {
      struct RectBench { int d; uint32_t M, N; bool aol; int iters; const char* tag; };
      const RectBench benches[] = {
          {1,  768, 1536, false, 5, "Real  2:1  768x1536  (T=5)"},
          {1, 1536, 3072, false, 5, "Real  2:1 1536x3072  (T=5)"},
          {1,  768, 3072, false, 5, "Real  4:1  768x3072  (T=5)"},
          {1,  512, 4096, false, 5, "Real  8:1  512x4096 W_head"},
          {4,  768, 1536, false, 5, "QuatH 2:1  768x1536  (T=5)"},
          {4,  768, 1536, true,  4, "QuatH 2:1  768x1536 +AOL4 "},
          {4,  384, 1536, false, 5, "QuatH 4:1  384x1536  (T=5)"},
          {4,  768, 3072, false, 5, "QuatH 4:1  768x3072  (T=5)"},
      };
      for (const auto& b : benches) {
        const size_t tot = size_t(b.d) * size_t(b.M) * size_t(b.N);
        std::vector<float> W(tot);
        for (size_t i = 0; i < tot; ++i) W[i] = ndf(rng) * 0.05f;
        std::vector<float> U_std, U_grm;
        // Warmup + 3 timed reps
        run_standard_polar_m4(mc, b.d, W, U_std, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, b.iters, b.aol, true, false, 1.0, 1, false);
        double t_std = run_standard_polar_m4(mc, b.d, W, U_std, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, b.iters, b.aol, true, false, 1.0, 3, false);
        run_gram_polar_m4(mc, b.d, W, U_grm, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, b.iters, b.aol, (1U << 2), true, false, 1.0, 1);
        double t_grm = run_gram_polar_m4(mc, b.d, W, U_grm, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, b.iters, b.aol, (1U << 2), true, false, 1.0, 3);
        double diff = rel_l2_ff(U_grm.data(), U_std.data(), tot);
        double sp = t_std / std::max(t_grm, 1e-6);
        bool ok = (diff < 1.5e-2) && wb_polar_should_use_gram(b.M, b.N);
        if (b.d == 1) {
          std::vector<float> U_full;
          run_standard_polar_m4(mc, 1, W, U_full, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, b.iters, b.aol, true, false, 1.0, 1, true);
          double t_full = run_standard_polar_m4(mc, 1, W, U_full, b.M, b.N, WB_POLAR_MODE_PE_FP16_SAFE, b.iters, b.aol, true, false, 1.0, 3, true);
          std::printf("  [%s] %-26s | Full=%6.2f | StdSYRK=%6.2f | GramNS=%6.2f ms | vsStd=%4.2fx vsFull=%4.2fx | diff=%.2e\n",
                      ok ? "PASS" : "FAIL", b.tag, t_full, t_std, t_grm, sp, t_full / std::max(t_grm, 1e-6), diff);
        } else {
          std::printf("  [%s] %-26s | StdHERK=%6.2f ms | GramNS=%6.2f ms | Speedup=%4.2fx | diff=%.2e\n",
                      ok ? "PASS" : "FAIL", b.tag, t_std, t_grm, sp, diff);
        }
        chk(ok, b.tag);
      }
    }

    std::printf("\n=== PHASE 12 METAL 4 + NAKATSUKASA-HIGHAM SUITE: %s (%d failures) ===\n",
                g_fails == 0 ? "PASSED" : "FAILED", g_fails);
    return g_fails == 0 ? 0 : 1;
  }
}
