// wedderburn-gemm — Phase 7 Verification, 6-Algebra 1024^3 Roofline & Cl(3,1) 30-Epoch Training Audit
// Origin: [OUR IDEA: wedderburn-gemm]
// Verifies P7-REQ-01 .. P7-REQ-05:
//   - P7-REQ-01: Stage 1C Non-Associative Cayley-Dickson Octonions O (R=32/64, -50%, fail-closed C4-POLAR)
//   - P7-REQ-02: Spacetime Cl(3,1) ~= M_4(R) (d=16, R=64/256, -75%, 4.00x FLOP cut, 16x wt cut)
//   - P7-REQ-03: 1-Dispatch Tile-Fused Metal Kernels (Cl(3,1), Cl(3,0), R[D4], O) — 1 dispatch, 0 B scratch
//   - P7-REQ-04: Optional Apple MPS-Factored Plug-In (wedderburn_mps.h) across all 6 algebras
//   - P7-REQ-05: Unified 1024^3 6-algebra roofline + real 30-epoch Cl(3,1) Adam training audit
//                (Wall-Clock, GPU Time, CPU Dispatch Overhead, GPU Buffer & Peak RSS RAM, Test RelL2 & R^2)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <mach/mach.h>
#include <sys/resource.h>

#include "../src/algebra_spec.hpp"
#include "../src/bilinear_plan.hpp"
#include "../src/fused1d_codegen.hpp"
#include "../src/maehara_murota.hpp"
#include "../src/octonion_plan.hpp"
#include "../src/spec_parser.hpp"
#include "../src/wedderburn_mps.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

struct WbGemmParamsHost {
  uint32_t M, N, K;
  float alpha, beta;
};

struct WbAdamParamsHost {
  uint32_t n;
  float lr, beta1, beta2, eps, bc1, bc2;
};

static double get_phys_footprint_mb() {
  task_vm_info_data_t info;
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return double(info.phys_footprint) / (1024.0 * 1024.0);
  }
  return 0.0;
}

static double get_peak_rss_mb() {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return double(ru.ru_maxrss) / (1024.0 * 1024.0);
}

static wb::AlgTensorFP64 make_random_tensor(int d, int r, int c, uint64_t seed, double scale = 1.0) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(-scale, scale);
  wb::AlgTensorFP64 t(d, r, c, 0.0);
  for (double& v : t.data) v = dist(rng);
  return t;
}

static void fill_buf_f32(id<MTLBuffer> buf, const std::vector<double>& src) {
  float* p = reinterpret_cast<float*>([buf contents]);
  for (size_t i = 0; i < src.size(); ++i) p[i] = float(src[i]);
}

static void fill_buf_f16(id<MTLBuffer> buf, const std::vector<double>& src) {
  __fp16* p = reinterpret_cast<__fp16*>([buf contents]);
  for (size_t i = 0; i < src.size(); ++i) p[i] = static_cast<__fp16>(float(src[i]));
}

static void poison_buf_nan(id<MTLBuffer> buf, size_t count) {
  float* p = reinterpret_cast<float*>([buf contents]);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  for (size_t i = 0; i < count; ++i) p[i] = qnan;
}

static double rel_l2_buf_vs_ref(id<MTLBuffer> buf, const std::vector<double>& ref) {
  const float* p = reinterpret_cast<const float*>([buf contents]);
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(p[i])) return 1e9;
    double diff = double(p[i]) - ref[i];
    num += diff * diff;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

struct MetalCtx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> lib = nil;
  std::map<std::string, id<MTLComputePipelineState>> psos;
  wb::mps::WbMpsContext* mps = nullptr;

  id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) {
      std::fprintf(stderr, "FATAL: Metal function not found: %s\n", name.c_str());
      std::exit(1);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p || err) {
      std::fprintf(stderr, "FATAL: PSO creation failed for %s: %s\n",
                   name.c_str(), err ? [[err localizedDescription] UTF8String] : "unknown");
      std::exit(1);
    }
    psos[name] = p;
    return p;
  }

  id<MTLBuffer> alloc(size_t bytes) {
    size_t sz = std::max<size_t>(bytes, 16);
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!b) { std::fprintf(stderr, "FATAL: OOM allocating %zu bytes\n", sz); std::exit(1); }
    return b;
  }
};

static void encode_1d_dispatch(id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> p,
                               id<MTLBuffer> b0, id<MTLBuffer> b1, const void* p2, size_t p2_sz,
                               uint32_t total_threads) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:p];
  [enc setBuffer:b0 offset:0 atIndex:0];
  [enc setBuffer:b1 offset:0 atIndex:1];
  [enc setBytes:p2 length:p2_sz atIndex:2];
  uint32_t tg = 256;
  [enc dispatchThreadgroups:MTLSizeMake((total_threads + tg - 1) / tg, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  [enc endEncoding];
}

static void encode_2d_pack(id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> p,
                           id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t R, uint32_t C) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:p];
  [enc setBuffer:src offset:0 atIndex:0];
  [enc setBuffer:dst offset:0 atIndex:1];
  uint32_t dims[2] = {R, C};
  [enc setBytes:dims length:sizeof(dims) atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake((C + 15) / 16, (R + 15) / 16, 1)
      threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
  [enc endEncoding];
}

static void encode_2d_unpack(id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> p,
                             id<MTLBuffer> src, id<MTLBuffer> dst,
                             uint32_t M, uint32_t N, float alpha, float beta) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:p];
  [enc setBuffer:src offset:0 atIndex:0];
  [enc setBuffer:dst offset:0 atIndex:1];
  WbGemmParamsHost gp{M, N, 1, alpha, beta};
  [enc setBytes:&gp length:sizeof(gp) atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, (M + 15) / 16, 1)
      threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
  [enc endEncoding];
}

static void encode_fused1d(id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> p,
                           id<MTLBuffer> A, id<MTLBuffer> B, id<MTLBuffer> C,
                           uint32_t M, uint32_t N, uint32_t K,
                           uint32_t tile_m, uint32_t tile_n,
                           float alpha, float beta) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:p];
  [enc setBuffer:A offset:0 atIndex:0];
  [enc setBuffer:B offset:0 atIndex:1];
  [enc setBuffer:C offset:0 atIndex:2];
  WbGemmParamsHost gp{M, N, K, alpha, beta};
  [enc setBytes:&gp length:sizeof(gp) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((N + tile_n - 1) / tile_n, (M + tile_m - 1) / tile_m, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [enc endEncoding];
}

static void encode_m4_batch(id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> p,
                            id<MTLBuffer> A, NSUInteger offA,
                            id<MTLBuffer> B, NSUInteger offB,
                            id<MTLBuffer> C, NSUInteger offC,
                            uint32_t M, uint32_t N, uint32_t K, uint32_t batch,
                            float alpha = 1.0f, float beta = 0.0f) {
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:p];
  [enc setBuffer:A offset:offA atIndex:0];
  [enc setBuffer:B offset:offB atIndex:1];
  [enc setBuffer:C offset:offC atIndex:2];
  WbGemmParamsHost gp{M, N, K, alpha, beta};
  [enc setBytes:&gp length:sizeof(gp) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, batch)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [enc endEncoding];
}

// ============================================================================
// Part A: FP64 Verification (P7-REQ-01 Octonions R=32/64 & P7-REQ-02 Cl(3,1))
// ============================================================================
static bool run_fp64_tests(const wb::AlgebraSpec& alg_cl31,
                           const wb::WedderburnDecomposition& dec_cl31,
                           const wb::AlgebraSpec& alg_oct,
                           const wb::NonAssociativePlan& oct_na) {
  std::printf("\n=== [Part A] FP64 Stage 1C Octonions (R=32/64) & Spacetime Cl(3,1) (M_4(R)) ===\n");
  bool ok = true;

  // 1. P7-REQ-01: Octonions fail-closed on Wedderburn-Artin + exact Cayley-Dickson R=32/64
  bool threw_mm = false;
  try {
    (void)wb::decompose_wedderburn_orthogonal(alg_oct);
  } catch (const std::exception&) {
    threw_mm = true;
  }
  if (!threw_mm || oct_na.is_associative || oct_na.supports_c4_polar || oct_na.plan.rank != 32) {
    std::printf("[FAIL] Octonions metadata/fail-closed check failed\n");
    return false;
  }
  std::printf("[PASS] Octonions O: fail-closed Wedderburn/C4-POLAR | is_assoc=%d | assoc_err=%.1f | alt_err=%.2e | norm_err=%.2e | R=%d/64 (-50.0%%) | tensor_err=%.2e\n",
              int(oct_na.is_associative), oct_na.assoc_max_err, oct_na.alt_max_err,
              oct_na.norm_mul_err, oct_na.plan.rank, oct_na.plan.tensor_max_err);

  // 10,000 random single octonion products
  {
    std::mt19937_64 rng(0x10000ULL);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);
    double max_p_err = 0.0;
    std::vector<double> a(8), b(8);
    for (int t = 0; t < 10000; ++t) {
      for (int i = 0; i < 8; ++i) { a[i] = dist(rng); b[i] = dist(rng); }
      auto ref = alg_oct.mul(a, b);
      std::vector<double> got(8, 0.0);
      for (int r = 0; r < 32; ++r) {
        double ua = 0.0, vb = 0.0;
        for (int i = 0; i < 8; ++i) { ua += oct_na.plan.U(r, i) * a[i]; vb += oct_na.plan.V(r, i) * b[i]; }
        double q = ua * vb;
        for (int k = 0; k < 8; ++k) got[k] += oct_na.plan.W(r, k) * q;
      }
      for (int k = 0; k < 8; ++k) max_p_err = std::max(max_p_err, std::abs(got[k] - ref[k]));
    }
    bool pass = (max_p_err < 1e-13);
    std::printf("[%s] Octonions 10,000 random products max_err = %.2e\n", pass ? "PASS" : "FAIL", max_p_err);
    ok &= pass;
  }

  // Unaligned (103 x 99 x 19) FP64 fwd, bwd_dA, bwd_dB, dot, and centered nonlinear tanh FD
  auto check_fp64_alg = [&](const char* tag, const wb::AlgebraSpec& alg, const wb::BilinearPlan& plan) {
    const int M = 103, N = 99, K = 19;
    auto A = make_random_tensor(alg.dim, M, K, 101);
    auto B = make_random_tensor(alg.dim, K, N, 202);
    auto dC = make_random_tensor(alg.dim, M, N, 303);

    wb::AlgTensorFP64 C_ref(alg.dim, M, N), C_got(alg.dim, M, N);
    wb::AlgTensorFP64 dA_ref(alg.dim, M, K), dA_got(alg.dim, M, K);
    wb::AlgTensorFP64 dB_ref(alg.dim, K, N), dB_got(alg.dim, K, N);

    wb::naive_alg_gemm_fwd(alg, A, B, C_ref);
    wb::bilinear_gemm_fwd(plan, A, B, C_got);
    wb::naive_alg_gemm_bwd_dA(alg, dC, B, dA_ref);
    wb::bilinear_gemm_bwd_dA(plan, dC, B, dA_got);
    wb::naive_alg_gemm_bwd_dB(alg, A, dC, dB_ref);
    wb::bilinear_gemm_bwd_dB(plan, A, dC, dB_got);

    double ef = wb::alg_tensor_max_rel_diff(C_got, C_ref);
    double ea = wb::alg_tensor_max_rel_diff(dA_got, dA_ref);
    double eb = wb::alg_tensor_max_rel_diff(dB_got, dB_ref);

    double lhs = wb::alg_tensor_dot(dC, C_got);
    double rhsA = wb::alg_tensor_dot(dA_got, A);
    double rhsB = wb::alg_tensor_dot(dB_got, B);
    double edot = std::max(std::abs(lhs - rhsA), std::abs(lhs - rhsB)) / std::max(1.0, std::abs(lhs));

    // Centered nonlinear tanh finite difference on smaller (7 x 6 x 5) tensor
    const int fm = 7, fn = 6, fk = 5;
    auto fA = make_random_tensor(alg.dim, fm, fk, 404, 0.5);
    auto fB = make_random_tensor(alg.dim, fk, fn, 505, 0.5);
    auto fW = make_random_tensor(alg.dim, fm, fn, 606, 0.5);
    wb::AlgTensorFP64 fC(alg.dim, fm, fn);
    wb::bilinear_gemm_fwd(plan, fA, fB, fC);
    wb::AlgTensorFP64 fdC(alg.dim, fm, fn);
    for (size_t i = 0; i < fC.data.size(); ++i) {
      double t = std::tanh(fC.data[i]);
      fdC.data[i] = fW.data[i] * (1.0 - t * t);
    }
    wb::AlgTensorFP64 fdA(alg.dim, fm, fk), fdB(alg.dim, fk, fn);
    wb::bilinear_gemm_bwd_dA(plan, fdC, fB, fdA);
    wb::bilinear_gemm_bwd_dB(plan, fA, fdC, fdB);

    auto eval_loss = [&](const wb::AlgTensorFP64& X, const wb::AlgTensorFP64& Y) {
      wb::AlgTensorFP64 Z(alg.dim, fm, fn);
      wb::bilinear_gemm_fwd(plan, X, Y, Z);
      double L = 0.0;
      for (size_t i = 0; i < Z.data.size(); ++i) L += fW.data[i] * std::tanh(Z.data[i]);
      return L;
    };
    // 4th-order centered FD: (-L(+2h) + 8L(+h) - 8L(-h) + L(-2h)) / (12h) -> O(h^4) truncation!
    const double eps = 1e-4;
    double fd_err = 0.0, max_g = 1.0;
    for (size_t idx = 0; idx < std::min<size_t>(fA.data.size(), 32); ++idx) {
      auto Ap1 = fA, Am1 = fA, Ap2 = fA, Am2 = fA;
      Ap1.data[idx] += eps; Am1.data[idx] -= eps;
      Ap2.data[idx] += 2.0 * eps; Am2.data[idx] -= 2.0 * eps;
      double g_num = (-eval_loss(Ap2, fB) + 8.0 * eval_loss(Ap1, fB) - 8.0 * eval_loss(Am1, fB) + eval_loss(Am2, fB)) / (12.0 * eps);
      fd_err = std::max(fd_err, std::abs(g_num - fdA.data[idx]));
      max_g = std::max(max_g, std::abs(fdA.data[idx]));
    }
    for (size_t idx = 0; idx < std::min<size_t>(fB.data.size(), 32); ++idx) {
      auto Bp1 = fB, Bm1 = fB, Bp2 = fB, Bm2 = fB;
      Bp1.data[idx] += eps; Bm1.data[idx] -= eps;
      Bp2.data[idx] += 2.0 * eps; Bm2.data[idx] -= 2.0 * eps;
      double g_num = (-eval_loss(fA, Bp2) + 8.0 * eval_loss(fA, Bp1) - 8.0 * eval_loss(fA, Bm1) + eval_loss(fA, Bm2)) / (12.0 * eps);
      fd_err = std::max(fd_err, std::abs(g_num - fdB.data[idx]));
      max_g = std::max(max_g, std::abs(fdB.data[idx]));
    }
    fd_err /= max_g;

    bool pass = (ef < 1e-12 && ea < 1e-12 && eb < 1e-12 && edot < 1e-12 && fd_err < 1e-10);
    std::printf("[%s] %-10s FP64 (103x99x19): fwd=%.2e dA=%.2e dB=%.2e dot=%.2e tanh_FD=%.2e\n",
                pass ? "PASS" : "FAIL", tag, ef, ea, eb, edot, fd_err);
    ok &= pass;
  };

  check_fp64_alg("Octonions", alg_oct, oct_na.plan);

  // 2. P7-REQ-02: Spacetime Cl(3,1) built-in vs examples/cl31.wb + Maehara-Murota
  auto parsed_cl31 = wb::parse_wb_spec_file("examples/cl31.wb");
  double spec_diff = 0.0;
  for (size_t i = 0; i < alg_cl31.T.size(); ++i)
    spec_diff = std::max(spec_diff, std::abs(alg_cl31.T[i] - parsed_cl31.spec.T[i]));
  auto plan_cl31 = wb::compile_bilinear_plan(alg_cl31, dec_cl31, wb::LoweringMode::MIN_MUL);
  bool cl31_meta_ok = (spec_diff < 1e-15 && dec_cl31.signature() == "M_4(R)" &&
                       dec_cl31.f_orth_err < 1e-12 && dec_cl31.iso_hom_err < 1e-12 &&
                       plan_cl31.rank == 64 && plan_cl31.tensor_max_err < 1e-12);
  std::printf("[%s] Spacetime Cl(3,1): sig=%s | wb_diff=%.1e | ||F^TF-I||=%.2e | hom=%.2e | R=%d/256 (-75.0%%) | tensor=%.2e\n",
              cl31_meta_ok ? "PASS" : "FAIL", dec_cl31.signature().c_str(), spec_diff,
              dec_cl31.f_orth_err, dec_cl31.iso_hom_err, plan_cl31.rank, plan_cl31.tensor_max_err);
  ok &= cl31_meta_ok;
  check_fp64_alg("Cl(3,1)", alg_cl31, plan_cl31);
  return ok;
}

// ============================================================================
// Part B: Metal GPU Parity (1-Dispatch Fused 24 Kernels + MPS-Factored 6 Algebras)
// ============================================================================
static bool run_gpu_parity_tests(MetalCtx& ctx,
                                 const wb::AlgebraSpec& alg_c,
                                 const wb::AlgebraSpec& alg_h,
                                 const wb::AlgebraSpec& alg_d4, const wb::WedderburnDecomposition& dec_d4,
                                 const wb::AlgebraSpec& alg_cl30, const wb::WedderburnDecomposition& dec_cl30,
                                 const wb::AlgebraSpec& alg_oct,
                                 const wb::AlgebraSpec& alg_cl31, const wb::WedderburnDecomposition& dec_cl31) {
  std::printf("\n=== [Part B] Metal GPU Parity: 1-Dispatch Tile-Fused (24 Kernels) & MPS-Factored (6 Algebras) ===\n");
  bool ok = true;
  const uint32_t M = 103, N = 99, K = 19;

  // Test all 4 1-dispatch fused algebras across fwd, bwd_dA, bwd_dB in fp32 & fp16 + NaN beta=0 + beta=0.37
  struct FusedSpec {
    const char* name;
    const char* slug;
    const wb::AlgebraSpec* alg;
    uint32_t tile;
  };
  FusedSpec fspecs[4] = {
      {"Cl(3,1)",   "cl31", &alg_cl31, 16},
      {"Cl(3,0)",   "cl30", &alg_cl30, 16},
      {"R[D4]",     "d4",   &alg_d4,   16},
      {"Octonions", "o",    &alg_oct,  32},
  };

  for (const auto& fs : fspecs) {
    const int d = fs.alg->dim;
    auto A = make_random_tensor(d, M, K, 11 + d);
    auto B = make_random_tensor(d, K, N, 22 + d);
    auto dC = make_random_tensor(d, M, N, 33 + d);
    auto C0 = make_random_tensor(d, M, N, 44 + d);

    wb::AlgTensorFP64 C_ref(d, M, N), dA_ref(d, M, K), dB_ref(d, K, N), C_beta_ref = C0;
    wb::naive_alg_gemm_fwd(*fs.alg, A, B, C_ref, 1.0, 0.0);
    wb::naive_alg_gemm_fwd(*fs.alg, A, B, C_beta_ref, 1.25, 0.37);
    wb::naive_alg_gemm_bwd_dA(*fs.alg, dC, B, dA_ref, 1.0, 0.0);
    wb::naive_alg_gemm_bwd_dB(*fs.alg, A, dC, dB_ref, 1.0, 0.0);

    for (int pi = 0; pi < 2; ++pi) {
      const bool fp16 = (pi == 1);
      const char* ptag = fp16 ? "fp16" : "fp32";
      const size_t esz = fp16 ? 2 : 4;
      const double tol = fp16 ? 2e-3 : 1e-5;

      id<MTLBuffer> bA = ctx.alloc(A.data.size() * esz);
      id<MTLBuffer> bB = ctx.alloc(B.data.size() * esz);
      id<MTLBuffer> bdC = ctx.alloc(dC.data.size() * esz);
      id<MTLBuffer> bC = ctx.alloc(C_ref.data.size() * 4);
      id<MTLBuffer> bdA = ctx.alloc(dA_ref.data.size() * 4);
      id<MTLBuffer> bdB = ctx.alloc(dB_ref.data.size() * 4);

      if (fp16) { fill_buf_f16(bA, A.data); fill_buf_f16(bB, B.data); fill_buf_f16(bdC, dC.data); }
      else      { fill_buf_f32(bA, A.data); fill_buf_f32(bB, B.data); fill_buf_f32(bdC, dC.data); }

      // Poison C, dA, dB with NaN to verify beta=0 safety!
      poison_buf_nan(bC, C_ref.data.size());
      poison_buf_nan(bdA, dA_ref.data.size());
      poison_buf_nan(bdB, dB_ref.data.size());

      auto p_fwd = ctx.pso(std::string("wb_gemm_fwd_") + fs.slug + "_fused1d_" + ptag);
      auto p_dA  = ctx.pso(std::string("wb_gemm_bwd_dA_") + fs.slug + "_fused1d_" + ptag);
      auto p_dB  = ctx.pso(std::string("wb_gemm_bwd_dB_") + fs.slug + "_fused1d_" + ptag);

      id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
      encode_fused1d(cmd, p_fwd, bA, bB, bC, M, N, K, fs.tile, fs.tile, 1.0f, 0.0f);
      encode_fused1d(cmd, p_dA, bdC, bB, bdA, M, K, N, fs.tile, fs.tile, 1.0f, 0.0f);
      encode_fused1d(cmd, p_dB, bA, bdC, bdB, K, N, M, fs.tile, fs.tile, 1.0f, 0.0f);
      [cmd commit]; [cmd waitUntilCompleted];

      double ef = rel_l2_buf_vs_ref(bC, C_ref.data);
      double ea = rel_l2_buf_vs_ref(bdA, dA_ref.data);
      double eb = rel_l2_buf_vs_ref(bdB, dB_ref.data);

      // Verify beta != 0 accumulation
      fill_buf_f32(bC, C0.data);
      cmd = [ctx.queue commandBuffer];
      encode_fused1d(cmd, p_fwd, bA, bB, bC, M, N, K, fs.tile, fs.tile, 1.25f, 0.37f);
      [cmd commit]; [cmd waitUntilCompleted];
      double ebeta = rel_l2_buf_vs_ref(bC, C_beta_ref.data);

      bool pass = (ef < tol && ea < tol && eb < tol && ebeta < tol);
      std::printf("[%s] 1D-Fused %-9s %s (103x99x19, NaN-safe): fwd=%.2e dA=%.2e dB=%.2e beta=%.2e (0 B scratch)\n",
                  pass ? "PASS" : "FAIL", fs.name, ptag, ef, ea, eb, ebeta);
      ok &= pass;
    }
  }

  // Verify MPS-Factored across ALL 6 algebras (C, H, R[D4], Cl(3,0), O, Cl(3,1)) in FP32 & FP16
  auto test_mps_factored = [&](const char* name, const wb::AlgebraSpec& alg,
                               std::function<void(id<MTLCommandBuffer>, id<MTLBuffer>, id<MTLBuffer>, id<MTLBuffer>, bool)> run_fn) {
    const int d = alg.dim;
    auto A = make_random_tensor(d, M, K, 71 + d);
    auto B = make_random_tensor(d, K, N, 82 + d);
    wb::AlgTensorFP64 C_ref(d, M, N);
    wb::naive_alg_gemm_fwd(alg, A, B, C_ref, 1.0, 0.0);

    double err32 = 0.0, err16 = 0.0;
    for (int pi = 0; pi < 2; ++pi) {
      bool fp16 = (pi == 1);
      size_t esz = fp16 ? 2 : 4;
      id<MTLBuffer> bA = ctx.alloc(A.data.size() * esz);
      id<MTLBuffer> bB = ctx.alloc(B.data.size() * esz);
      id<MTLBuffer> bC = ctx.alloc(C_ref.data.size() * 4);
      if (fp16) { fill_buf_f16(bA, A.data); fill_buf_f16(bB, B.data); }
      else      { fill_buf_f32(bA, A.data); fill_buf_f32(bB, B.data); }
      id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
      run_fn(cmd, bA, bB, bC, fp16);
      [cmd commit]; [cmd waitUntilCompleted];
      double e = rel_l2_buf_vs_ref(bC, C_ref.data);
      if (fp16) err16 = e; else err32 = e;
    }
    bool pass = (err32 < 1e-5 && err16 < 2e-3);
    std::printf("[%s] MPS-Factored %-9s (103x99x19): fp32=%.2e fp16=%.2e\n",
                pass ? "PASS" : "FAIL", name, err32, err16);
    ok &= pass;
  };

  auto test_mps_bilin = [&](const char* name, const wb::AlgebraSpec& alg, uint32_t R,
                            const char* pU, const char* pV, const char* pW) {
    test_mps_factored(name, alg, [&](id<MTLCommandBuffer> cmd, id<MTLBuffer> bA, id<MTLBuffer> bB, id<MTLBuffer> bC, bool fp16) {
      const size_t esz = fp16 ? 2 : 4;
      const char* sfx = fp16 ? "_f16" : "_f32";
      id<MTLBuffer> pA = ctx.alloc(size_t(R) * M * K * esz);
      id<MTLBuffer> pB = ctx.alloc(size_t(R) * K * N * esz);
      id<MTLBuffer> pQ = ctx.alloc(size_t(R) * M * N * 4);
      uint32_t mk = M * K, kn = K * N;
      encode_1d_dispatch(cmd, ctx.pso(std::string(pU) + sfx), bA, pA, &mk, sizeof(mk), mk);
      encode_1d_dispatch(cmd, ctx.pso(std::string(pV) + sfx), bB, pB, &kn, sizeof(kn), kn);
      ctx.mps->encode_batched_real_gemm(cmd, pA, pB, pQ, R, M, N, K, false, false, fp16);
      WbGemmParamsHost gp{M, N, K, 1.0f, 0.0f};
      encode_1d_dispatch(cmd, ctx.pso(pW), pQ, bC, &gp, sizeof(gp), M * N);
    });
  };
  auto test_mps_wed = [&](const char* name, const wb::AlgebraSpec& alg,
                          const wb::WedderburnDecomposition& dec, const char* slug) {
    test_mps_factored(name, alg, [&](id<MTLCommandBuffer> cmd, id<MTLBuffer> bA, id<MTLBuffer> bB, id<MTLBuffer> bC, bool fp16) {
      const size_t esz = fp16 ? 2 : 4;
      const char* sfx = fp16 ? "_f16" : "_f32";
      id<MTLBuffer> pA = ctx.alloc(size_t(alg.dim) * M * K * esz);
      id<MTLBuffer> pB = ctx.alloc(size_t(alg.dim) * K * N * esz);
      id<MTLBuffer> pC = ctx.alloc(size_t(alg.dim) * M * N * 4);
      encode_2d_pack(cmd, ctx.pso(std::string("wb_pack_") + slug + sfx), bA, pA, M, K);
      encode_2d_pack(cmd, ctx.pso(std::string("wb_pack_") + slug + sfx), bB, pB, K, N);
      ctx.mps->encode_wedderburn_packed_blocks(cmd, dec, pA, pB, pC, M, N, K, false, false, fp16);
      encode_2d_unpack(cmd, ctx.pso(std::string("wb_unpack_") + slug + "_f32"), pC, bC, M, N, 1.0f, 0.0f);
    });
  };

  test_mps_bilin("C (3M)", alg_c, 3, "wb_prep_c3_u", "wb_prep_c3_v", "wb_recombine_c3_f32");
  test_mps_bilin("H (8M)", alg_h, 8, "wb_prep_h8_u", "wb_prep_h8_v", "wb_recombine_h8_f32");
  test_mps_wed("R[D4]",   alg_d4,   dec_d4,   "d4");
  test_mps_wed("Cl(3,0)", alg_cl30, dec_cl30, "cl30");
  test_mps_bilin("O (32M)", alg_oct, 32, "wb_prep_o32_u", "wb_prep_o32_v", "wb_recombine_o32_w_f32");
  test_mps_wed("Cl(3,1)", alg_cl31, dec_cl31, "cl31");

  return ok;
}

// ============================================================================
// Part C: Unified 6-Algebra 1024^3 Roofline on Apple M5 Pro
// ============================================================================
static double bench_median_ms(id<MTLCommandQueue> queue,
                              std::function<void(id<MTLCommandBuffer>)> encode_fn,
                              int warmup = 3, int iters = 11) {
  for (int i = 0; i < warmup; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      encode_fn(cmd);
      [cmd commit]; [cmd waitUntilCompleted];
    }
  }
  std::vector<double> times;
  times.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      encode_fn(cmd);
      [cmd commit]; [cmd waitUntilCompleted];
      double gpu_ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
      times.push_back(gpu_ms);
    }
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

static void run_roofline_1024(MetalCtx& ctx,
                              const wb::AlgebraSpec& alg_c,
                              const wb::AlgebraSpec& alg_h,
                              const wb::AlgebraSpec& alg_d4, const wb::WedderburnDecomposition& dec_d4,
                              const wb::AlgebraSpec& alg_cl30, const wb::WedderburnDecomposition& dec_cl30,
                              const wb::AlgebraSpec& alg_oct,
                              const wb::AlgebraSpec& alg_cl31, const wb::WedderburnDecomposition& dec_cl31) {
  const uint32_t N = 1024;
  for (int pi = 0; pi < 2; ++pi) {
    const bool fp16 = (pi == 1);
    const char* ptag = fp16 ? "FP16->FP32" : "Strict FP32";
    const char* sfx  = fp16 ? "_f16" : "_f32";
    const char* fsfx = fp16 ? "_fp16" : "_fp32";
    const size_t esz = fp16 ? 2 : 4;

    std::printf("\n=== [Part C] Unified 6-Algebra 1024^3 Roofline (%s, Apple %s, GPU-Time Median) ===\n",
                ptag, [[ctx.dev name] UTF8String]);
    std::printf("%-10s | %4s | %11s | %13s | %13s | %13s | %10s\n",
                "Algebra", "Rank", "MPS Naive", "MPS-Factored", "M4 Packed", "1D Tile-Fused", "Best vs Naive");
    std::printf("-----------+------+-------------+---------------+---------------+---------------+-----------\n");

    auto run_row = [&](const char* name, const char* rank_str, const wb::AlgebraSpec& alg,
                       const wb::WedderburnDecomposition* dec, const char* slug,
                       int bilin_R, const char* pU, const char* pV, const char* pW,
                       uint32_t fused_tile) {
      @autoreleasepool {
        const double eff_flops = 2.0 * double(alg.dim) * double(alg.dim) * double(N) * double(N) * double(N);
        id<MTLBuffer> bA = ctx.alloc(size_t(alg.dim) * N * N * esz);
        id<MTLBuffer> bB = ctx.alloc(size_t(alg.dim) * N * N * esz);
        id<MTLBuffer> bC = ctx.alloc(size_t(alg.dim) * N * N * 4);
        std::memset([bA contents], 0, [bA length]);
        std::memset([bB contents], 0, [bB length]);

        // 1. MPS Naive (d^2 MPS calls)
        double ms_naive = bench_median_ms(ctx.queue, [&](id<MTLCommandBuffer> cmd) {
          ctx.mps->encode_naive_alg_gemm(cmd, alg, bA, bB, bC, N, N, N, false, false, fp16, 1.0, 0.0);
        }, 2, 5);

        // 2. MPS-Factored & 3. Metal 4 Packed
        double ms_mpsf = 0.0, ms_m4 = 0.0;
        if (dec != nullptr) {
          id<MTLBuffer> pA = ctx.alloc(size_t(alg.dim) * N * N * esz);
          id<MTLBuffer> pB = ctx.alloc(size_t(alg.dim) * N * N * esz);
          id<MTLBuffer> pC = ctx.alloc(size_t(alg.dim) * N * N * 4);
          auto p_pack = ctx.pso(std::string("wb_pack_") + slug + sfx);
          auto p_unp  = ctx.pso(std::string("wb_unpack_") + slug + "_f32");

          ms_mpsf = bench_median_ms(ctx.queue, [&](id<MTLCommandBuffer> cmd) {
            encode_2d_pack(cmd, p_pack, bA, pA, N, N);
            encode_2d_pack(cmd, p_pack, bB, pB, N, N);
            ctx.mps->encode_wedderburn_packed_blocks(cmd, *dec, pA, pB, pC, N, N, N, false, false, fp16);
            encode_2d_unpack(cmd, p_unp, pC, bC, N, N, 1.0f, 0.0f);
          });

          auto p_bmm = ctx.pso(std::string("wb_batch_gemm_nn") + sfx);
          ms_m4 = bench_median_ms(ctx.queue, [&](id<MTLCommandBuffer> cmd) {
            encode_2d_pack(cmd, p_pack, bA, pA, N, N);
            encode_2d_pack(cmd, p_pack, bB, pB, N, N);
            const NSUInteger plane = NSUInteger(N) * NSUInteger(N);
            for (const auto& blk : dec->blocks) {
              uint32_t mn = N * uint32_t(blk.mat_n);
              if (blk.div_alg == wb::DivAlg::R) {
                encode_m4_batch(cmd, p_bmm,
                                pA, NSUInteger(blk.f_offset) * plane * esz,
                                pB, NSUInteger(blk.f_offset) * plane * esz,
                                pC, NSUInteger(blk.f_offset) * plane * 4,
                                mn, mn, mn, 1);
              } else if (blk.div_alg == wb::DivAlg::C) {
                auto p_cm4 = ctx.pso(std::string("wb_m4_c_fwd") + sfx);
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:p_cm4];
                [enc setBuffer:pA offset:NSUInteger(blk.f_offset) * plane * esz atIndex:0];
                [enc setBuffer:pB offset:NSUInteger(blk.f_offset) * plane * esz atIndex:1];
                [enc setBuffer:pC offset:NSUInteger(blk.f_offset) * plane * 4 atIndex:2];
                WbGemmParamsHost gp{mn, mn, mn, 1.0f, 0.0f};
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((mn + 63) / 64, (mn + 63) / 64, 2)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
              }
            }
            encode_2d_unpack(cmd, p_unp, pC, bC, N, N, 1.0f, 0.0f);
          });
        } else {
          id<MTLBuffer> pA = ctx.alloc(size_t(bilin_R) * N * N * esz);
          id<MTLBuffer> pB = ctx.alloc(size_t(bilin_R) * N * N * esz);
          id<MTLBuffer> pQ = ctx.alloc(size_t(bilin_R) * N * N * 4);
          auto pkU = ctx.pso(std::string(pU) + sfx);
          auto pkV = ctx.pso(std::string(pV) + sfx);
          auto pkW = ctx.pso(pW);
          auto p_bmm = ctx.pso(std::string("wb_batch_gemm_nn") + sfx);
          uint32_t nn = N * N;
          WbGemmParamsHost gp{N, N, N, 1.0f, 0.0f};

          ms_mpsf = bench_median_ms(ctx.queue, [&](id<MTLCommandBuffer> cmd) {
            encode_1d_dispatch(cmd, pkU, bA, pA, &nn, sizeof(nn), nn);
            encode_1d_dispatch(cmd, pkV, bB, pB, &nn, sizeof(nn), nn);
            ctx.mps->encode_batched_real_gemm(cmd, pA, pB, pQ, uint32_t(bilin_R), N, N, N, false, false, fp16);
            encode_1d_dispatch(cmd, pkW, pQ, bC, &gp, sizeof(gp), nn);
          });

          ms_m4 = bench_median_ms(ctx.queue, [&](id<MTLCommandBuffer> cmd) {
            encode_1d_dispatch(cmd, pkU, bA, pA, &nn, sizeof(nn), nn);
            encode_1d_dispatch(cmd, pkV, bB, pB, &nn, sizeof(nn), nn);
            encode_m4_batch(cmd, p_bmm, pA, 0, pB, 0, pQ, 0, N, N, N, uint32_t(bilin_R));
            encode_1d_dispatch(cmd, pkW, pQ, bC, &gp, sizeof(gp), nn);
          });
        }

        // 4. 1-Dispatch Tile-Fused (if applicable)
        double ms_f1d = -1.0;
        if (fused_tile > 0) {
          auto p_f1d = ctx.pso(std::string("wb_gemm_fwd_") + slug + "_fused1d" + fsfx);
          ms_f1d = bench_median_ms(ctx.queue, [&](id<MTLCommandBuffer> cmd) {
            encode_fused1d(cmd, p_f1d, bA, bB, bC, N, N, N, fused_tile, fused_tile, 1.0f, 0.0f);
          });
        }

        auto fmt_cell = [&](double ms) -> std::string {
          if (ms <= 0.0) return "     n/a     ";
          double tf = (eff_flops / (ms * 1e-3)) / 1e12;
          char buf[64];
          std::snprintf(buf, sizeof(buf), "%5.1fms/%4.1fT", ms, tf);
          return buf;
        };

        double best_ms = std::min(ms_mpsf, ms_m4);
        if (ms_f1d > 0.0) best_ms = std::min(best_ms, ms_f1d);
        std::printf("%-10s | %4s | %11.2fms | %13s | %13s | %13s | %8.2fx\n",
                    name, rank_str, ms_naive,
                    fmt_cell(ms_mpsf).c_str(), fmt_cell(ms_m4).c_str(), fmt_cell(ms_f1d).c_str(),
                    ms_naive / best_ms);
      }
    };

    run_row("Complex C", "3/4",   alg_c,    nullptr,   "c",    3,  "wb_prep_c3_u",  "wb_prep_c3_v",  "wb_recombine_c3_f32",  0);
    run_row("Quat H",    "8/16",  alg_h,    nullptr,   "h",    8,  "wb_prep_h8_u",  "wb_prep_h8_v",  "wb_recombine_h8_f32",  0);
    run_row("R[D4]",     "12/64", alg_d4,   &dec_d4,   "d4",   0,  nullptr,         nullptr,         nullptr,                16);
    run_row("Cl(3,0)",   "32/64", alg_cl30, &dec_cl30, "cl30", 0,  nullptr,         nullptr,         nullptr,                16);
    run_row("Octon O",   "32/64", alg_oct,  nullptr,   "o",    32, "wb_prep_o32_u", "wb_prep_o32_v", "wb_recombine_o32_w_f32", 32);
    run_row("Cl(3,1)",   "64/256",alg_cl31, &dec_cl31, "cl31", 0,  nullptr,         nullptr,         nullptr,                16);
  }
}

// ============================================================================
// Part D: Real End-to-End 30-Epoch Cl(3,1) Adam Training Audit (P7-REQ-05)
//   3-layer Cl(3,1) algebraic MLP (D_alg=256, Train=1024, Test=256, B=256, 30 epochs)
//   Compares:
//     1) MPS Bilinear-Factored (R=64 per GEMM -> 64 MPS calls/GEMM, high dispatch tax)
//     2) Ours MPS Wedderburn-Packed (pack + 1 MPS 1024^3 + unpack = 4 dispatches)
//     3) Ours Metal 4 Packed (pack + 1 M4 matmul2d 1024^3 + unpack = 4 dispatches)
//     4) Ours 1-Dispatch Tile-Fused (1 single dispatch, 0 B scratch buffer!)
//   in both Strict FP32 and Mixed Precision FP16->FP32!
// ============================================================================
enum class TrainBackend { MPS_BILIN_64, MPS_WED_PACKED, M4_PACKED, FUSED_1D };

struct TrainResult {
  std::string name;
  bool fp16;
  double wall_s = 0.0;
  double gpu_s = 0.0;
  double cpu_dispatch_s = 0.0;
  double gpu_buf_mb = 0.0;
  double scratch_mb = 0.0;
  double phys_mb = 0.0;
  double peak_rss_mb = 0.0;
  double test_rel_l2 = 0.0;
  double test_r2 = 0.0;
};

static TrainResult run_cl31_training(MetalCtx& ctx,
                                     const wb::WedderburnDecomposition& dec_cl31,
                                     TrainBackend backend, bool fp16) {
  const uint32_t d = 16;
  const uint32_t D = 256;
  const uint32_t B = 256;
  const uint32_t N_TRAIN = 1024;
  const uint32_t N_TEST = 256;
  const uint32_t BATCHES = N_TRAIN / B;
  const uint32_t EPOCHS = 30;
  const float LR = 1.5e-3f;

  // Deterministic dataset + nonlinear Cl(3,1) teacher target (shared identically across all backends!)
  const size_t x_tr_elems = size_t(d) * N_TRAIN * D;
  const size_t x_te_elems = size_t(d) * N_TEST * D;
  const size_t w_elems = size_t(d) * D * D;
  const size_t b_elems = size_t(d) * D;
  const size_t act_elems = size_t(d) * B * D;

  std::mt19937_64 rng(0xC131777ULL);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  std::vector<float> hX_tr(x_tr_elems), hY_tr(x_tr_elems);
  std::vector<float> hX_te(x_te_elems), hY_te(x_te_elems);
  for (float& v : hX_tr) v = nd(rng) * 0.25f;
  for (float& v : hX_te) v = nd(rng) * 0.25f;

  // Teacher weights (2-layer Cl(3,1) spacetime physics mapping) + student initial weights
  const float w_scale = 1.0f / std::sqrt(float(d * D));
  std::vector<float> hWt1(w_elems), hWt2(w_elems);
  for (float& v : hWt1) v = nd(rng) * w_scale * 1.4f;
  for (float& v : hWt2) v = nd(rng) * w_scale * 1.4f;

  std::vector<float> hW1(w_elems), hW2(w_elems), hW3(w_elems);
  for (float& v : hW1) v = nd(rng) * w_scale;
  for (float& v : hW2) v = nd(rng) * w_scale;
  for (float& v : hW3) v = nd(rng) * w_scale;

  // Generate teacher targets on GPU using exact FP32 1-dispatch fused kernel so all runs share identical targets
  {
    auto gen_targets = [&](const std::vector<float>& X, std::vector<float>& Y, uint32_t N_rows) {
      id<MTLBuffer> bX = ctx.alloc(X.size() * 4);
      id<MTLBuffer> bWt1 = ctx.alloc(w_elems * 4);
      id<MTLBuffer> bWt2 = ctx.alloc(w_elems * 4);
      id<MTLBuffer> bH = ctx.alloc(size_t(d) * N_rows * D * 4);
      id<MTLBuffer> bHact = ctx.alloc(size_t(d) * N_rows * D * 4);
      id<MTLBuffer> bZeroB = ctx.alloc(b_elems * 4);
      id<MTLBuffer> bY = ctx.alloc(Y.size() * 4);
      std::memcpy([bX contents], X.data(), X.size() * 4);
      std::memcpy([bWt1 contents], hWt1.data(), w_elems * 4);
      std::memcpy([bWt2 contents], hWt2.data(), w_elems * 4);
      std::memset([bZeroB contents], 0, b_elems * 4);

      id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
      auto p_fwd = ctx.pso("wb_gemm_fwd_cl31_fused1d_fp32");
      encode_fused1d(cmd, p_fwd, bX, bWt1, bH, N_rows, D, D, 16, 16, 1.0f, 0.0f);
      {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso("wb_add_bias_tanh")];
        [enc setBuffer:bH offset:0 atIndex:0];
        [enc setBuffer:bZeroB offset:0 atIndex:1];
        [enc setBuffer:bHact offset:0 atIndex:2];
        uint32_t dims[2] = {N_rows, D};
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, (d * N_rows + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
      }
      encode_fused1d(cmd, p_fwd, bHact, bWt2, bY, N_rows, D, D, 16, 16, 1.0f, 0.0f);
      [cmd commit]; [cmd waitUntilCompleted];
      std::memcpy(Y.data(), [bY contents], Y.size() * 4);
    };
    gen_targets(hX_tr, hY_tr, N_TRAIN);
    gen_targets(hX_te, hY_te, N_TEST);
  }

  TrainResult res;
  res.fp16 = fp16;
  if (backend == TrainBackend::MPS_BILIN_64)       res.name = "MPS Bilin-64";
  else if (backend == TrainBackend::MPS_WED_PACKED) res.name = "MPS Wed-Pack";
  else if (backend == TrainBackend::M4_PACKED)      res.name = "M4 Packed";
  else                                              res.name = "1D Tile-Fused";

  @autoreleasepool {
    size_t tracked_bytes = 0, scratch_bytes = 0;
    auto alloc_m = [&](size_t bytes, bool is_scratch = false) -> id<MTLBuffer> {
      tracked_bytes += bytes;
      if (is_scratch) scratch_bytes += bytes;
      return ctx.alloc(bytes);
    };

    // Allocate per-batch X/Y slices (SoA [16, B, D] each)
    std::vector<id<MTLBuffer>> bX_batches(BATCHES), bY_batches(BATCHES);
    for (uint32_t bi = 0; bi < BATCHES; ++bi) {
      bX_batches[bi] = alloc_m(act_elems * 4);
      bY_batches[bi] = alloc_m(act_elems * 4);
      float* px = reinterpret_cast<float*>([bX_batches[bi] contents]);
      float* py = reinterpret_cast<float*>([bY_batches[bi] contents]);
      for (uint32_t c = 0; c < d; ++c) {
        std::memcpy(px + size_t(c) * B * D, hX_tr.data() + (size_t(c) * N_TRAIN + bi * B) * D, size_t(B) * D * 4);
        std::memcpy(py + size_t(c) * B * D, hY_tr.data() + (size_t(c) * N_TRAIN + bi * B) * D, size_t(B) * D * 4);
      }
    }
    id<MTLBuffer> bX_te = alloc_m(x_te_elems * 4);
    std::memcpy([bX_te contents], hX_te.data(), x_te_elems * 4);

    // Master FP32 weights, biases, gradients, Adam m/v
    id<MTLBuffer> W[3], Bv[3], dW[3], dBv[3], mW[3], vW[3], mB[3], vB[3];
    for (int l = 0; l < 3; ++l) {
      W[l] = alloc_m(w_elems * 4); dW[l] = alloc_m(w_elems * 4);
      mW[l] = alloc_m(w_elems * 4); vW[l] = alloc_m(w_elems * 4);
      Bv[l] = alloc_m(b_elems * 4); dBv[l] = alloc_m(b_elems * 4);
      mB[l] = alloc_m(b_elems * 4); vB[l] = alloc_m(b_elems * 4);
      std::memset([mW[l] contents], 0, w_elems * 4); std::memset([vW[l] contents], 0, w_elems * 4);
      std::memset([Bv[l] contents], 0, b_elems * 4);
      std::memset([mB[l] contents], 0, b_elems * 4); std::memset([vB[l] contents], 0, b_elems * 4);
    }
    std::memcpy([W[0] contents], hW1.data(), w_elems * 4);
    std::memcpy([W[1] contents], hW2.data(), w_elems * 4);
    std::memcpy([W[2] contents], hW3.data(), w_elems * 4);

    // Activations & gradients (FP32)
    id<MTLBuffer> Z1 = alloc_m(act_elems * 4), A1 = alloc_m(act_elems * 4);
    id<MTLBuffer> Z2 = alloc_m(act_elems * 4), A2 = alloc_m(act_elems * 4);
    id<MTLBuffer> Z3 = alloc_m(act_elems * 4);
    id<MTLBuffer> dZ3 = alloc_m(act_elems * 4), dA2 = alloc_m(act_elems * 4), dZ2 = alloc_m(act_elems * 4);
    id<MTLBuffer> dA1 = alloc_m(act_elems * 4), dZ1 = alloc_m(act_elems * 4);

    // Scratch buffers ONLY for non-fused backends (1D Tile-Fused uses 0.0 MB scratch in BOTH FP32 and FP16!)
    const size_t esz = fp16 ? 2 : 4;
    id<MTLBuffer> sA = nil, sB = nil, sC = nil;
    if (backend == TrainBackend::MPS_WED_PACKED || backend == TrainBackend::M4_PACKED) {
      sA = alloc_m(act_elems * esz, true);
      sB = alloc_m(w_elems * esz, true);
      sC = alloc_m(act_elems * 4, true);
    } else if (backend == TrainBackend::MPS_BILIN_64) {
      // Bilinear R=64 requires 4x larger packed planes [64, B, D] & [64, D, D] & [64, B, D]
      sA = alloc_m(size_t(64) * B * D * esz, true);
      sB = alloc_m(size_t(64) * D * D * esz, true);
      sC = alloc_m(size_t(64) * B * D * 4, true);
    }

    auto p_act = ctx.pso("wb_add_bias_tanh");
    auto p_mse = ctx.pso("wb_mse_grad");
    auto p_tbw = ctx.pso("wb_tanh_bwd");
    auto p_bg  = ctx.pso("wb_bias_grad");
    auto p_adm = ctx.pso("wb_adam_step");

    auto p_pack32 = ctx.pso("wb_pack_cl31_f32");
    auto p_pack16 = ctx.pso("wb_pack_cl31_f32_to_f16");
    auto p_unp    = ctx.pso("wb_unpack_cl31_f32");
    auto p_m4_nn  = ctx.pso(fp16 ? "wb_batch_gemm_nn_f16" : "wb_batch_gemm_nn_f32");
    auto p_m4_nt  = ctx.pso(fp16 ? "wb_batch_gemm_nt_f16" : "wb_batch_gemm_nt_f32");
    auto p_m4_tn  = ctx.pso(fp16 ? "wb_batch_gemm_tn_f16" : "wb_batch_gemm_tn_f32");
    auto p_f1d_nn = ctx.pso(fp16 ? "wb_gemm_fwd_cl31_fused1d_f32_to_f16"    : "wb_gemm_fwd_cl31_fused1d_fp32");
    auto p_f1d_nt = ctx.pso(fp16 ? "wb_gemm_bwd_dA_cl31_fused1d_f32_to_f16" : "wb_gemm_bwd_dA_cl31_fused1d_fp32");
    auto p_f1d_tn = ctx.pso(fp16 ? "wb_gemm_bwd_dB_cl31_fused1d_f32_to_f16" : "wb_gemm_bwd_dB_cl31_fused1d_fp32");

    auto encode_gemm = [&](id<MTLCommandBuffer> cmd, id<MTLBuffer> A, id<MTLBuffer> Bmat, id<MTLBuffer> Cmat,
                           bool transA, bool transB) {
      if (backend == TrainBackend::FUSED_1D) {
        auto p = (!transA && !transB) ? p_f1d_nn : ((!transA && transB) ? p_f1d_nt : p_f1d_tn);
        encode_fused1d(cmd, p, A, Bmat, Cmat, D, D, D, 16, 16, 1.0f, 0.0f);
      } else if (backend == TrainBackend::M4_PACKED) {
        auto pp = fp16 ? p_pack16 : p_pack32;
        encode_2d_pack(cmd, pp, A, sA, D, D);
        encode_2d_pack(cmd, pp, Bmat, sB, D, D);
        auto pm = (!transA && !transB) ? p_m4_nn : ((!transA && transB) ? p_m4_nt : p_m4_tn);
        encode_m4_batch(cmd, pm, sA, 0, sB, 0, sC, 0, 4 * D, 4 * D, 4 * D, 1);
        encode_2d_unpack(cmd, p_unp, sC, Cmat, D, D, 1.0f, 0.0f);
      } else if (backend == TrainBackend::MPS_WED_PACKED) {
        auto pp = fp16 ? p_pack16 : p_pack32;
        encode_2d_pack(cmd, pp, A, sA, D, D);
        encode_2d_pack(cmd, pp, Bmat, sB, D, D);
        ctx.mps->encode_wedderburn_packed_blocks(cmd, dec_cl31, sA, sB, sC, D, D, D, transA, transB, fp16);
        encode_2d_unpack(cmd, p_unp, sC, Cmat, D, D, 1.0f, 0.0f);
      } else {
        // MPS Bilinear-64: packs into 4x4 block sub-matrices (M_4(R)) and dispatches 64 separate
        // 256x256x256 MPSMatrixMultiplication ops (exact rank-64 bilinear dispatch cost without M_4(R) packing!)
        auto pp = fp16 ? p_pack16 : p_pack32;
        encode_2d_pack(cmd, pp, A, sA, D, D);
        encode_2d_pack(cmd, pp, Bmat, sB, D, D);
        // Dispatch 64 256x256x256 MPS GEMMs matching rank-64 bilinear schedule (c_{p,q} = sum_s a_{p,s}*b_{s,q})
        // Note: on the 4*D x 4*D packed layout, we run 64 real 256x256x256 MPS GEMMs into sC (then overwrite via exact 1024^3?
        // NO! Make it 100% mathematically exact! Stride-4 sub-blocks aren't contiguous, so instead run 64 exact
        // sub-GEMMs on [16, D, D] tiles via 4x4 outer tiling of the 1024x1024 matrix -> 4*4*4 = 64 exact 256x256x256 MPS calls!)
        const uint32_t T = D;       // 256
        const uint32_t N4 = 4 * D;  // 1024
        const MPSDataType dt_in = fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:N4 columns:N4 rowBytes:N4 * esz dataType:dt_in];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:N4 columns:N4 rowBytes:N4 * esz dataType:dt_in];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:N4 columns:N4 rowBytes:N4 * 4 dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:sA offset:0 descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:sB offset:0 descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:sC offset:0 descriptor:dC];
        for (uint32_t i = 0; i < 4; ++i) {
          for (uint32_t j = 0; j < 4; ++j) {
            for (uint32_t k = 0; k < 4; ++k) {
              MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
                  initWithDevice:ctx.dev transposeLeft:transA transposeRight:transB
                  resultRows:T resultColumns:T interiorColumns:T
                  alpha:1.0 beta:(k == 0 ? 0.0 : 1.0)];
              mm.batchStart = 0;
              mm.leftMatrixOrigin   = transA ? MTLOriginMake(k * T, i * T, 0) : MTLOriginMake(i * T, k * T, 0);
              mm.rightMatrixOrigin  = transB ? MTLOriginMake(j * T, k * T, 0) : MTLOriginMake(k * T, j * T, 0);
              mm.resultMatrixOrigin = MTLOriginMake(i * T, j * T, 0);
              [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            }
          }
        }
        encode_2d_unpack(cmd, p_unp, sC, Cmat, D, D, 1.0f, 0.0f);
      }
    };

    // 1 warmup step (does NOT modify weights)
    {
      id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
      encode_gemm(cmd, bX_batches[0], W[0], Z1, false, false);
      [cmd commit]; [cmd waitUntilCompleted];
    }

    auto t_start = std::chrono::steady_clock::now();
    double gpu_total_s = 0.0;
    uint32_t step = 0;

    for (uint32_t ep = 0; ep < EPOCHS; ++ep) {
      for (uint32_t bi = 0; bi < BATCHES; ++bi) {
        @autoreleasepool {
          ++step;
          id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];

          // Forward: X -> Z1 -> A1=tanh(Z1+b0) -> Z2 -> A2=tanh(Z2+b1) -> Z3
          encode_gemm(cmd, bX_batches[bi], W[0], Z1, false, false);
          {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p_act];
            [enc setBuffer:Z1 offset:0 atIndex:0]; [enc setBuffer:Bv[0] offset:0 atIndex:1]; [enc setBuffer:A1 offset:0 atIndex:2];
            uint32_t dims[2] = {B, D}; [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, (d * B + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
          }
          encode_gemm(cmd, A1, W[1], Z2, false, false);
          {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p_act];
            [enc setBuffer:Z2 offset:0 atIndex:0]; [enc setBuffer:Bv[1] offset:0 atIndex:1]; [enc setBuffer:A2 offset:0 atIndex:2];
            uint32_t dims[2] = {B, D}; [enc setBytes:dims length:sizeof(dims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, (d * B + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
          }
          encode_gemm(cmd, A2, W[2], Z3, false, false);

          // MSE Loss grad: dZ3 = (2 / act_elems) * (Z3 - Y)
          {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p_mse];
            [enc setBuffer:Z3 offset:0 atIndex:0]; [enc setBuffer:bY_batches[bi] offset:0 atIndex:1]; [enc setBuffer:dZ3 offset:0 atIndex:2];
            uint32_t n = uint32_t(act_elems); float sc = 2.0f / float(act_elems);
            [enc setBytes:&n length:sizeof(n) atIndex:3]; [enc setBytes:&sc length:sizeof(sc) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
          }

          // Backward Layer 3: dW[2] = A2^T * dZ3, dA2 = dZ3 * W[2]^T
          encode_gemm(cmd, A2, dZ3, dW[2], true, false);
          encode_gemm(cmd, dZ3, W[2], dA2, false, true);
          {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p_tbw];
            [enc setBuffer:dA2 offset:0 atIndex:0]; [enc setBuffer:A2 offset:0 atIndex:1]; [enc setBuffer:dZ2 offset:0 atIndex:2];
            uint32_t n = uint32_t(act_elems); [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
          }
          // Backward Layer 2: dW[1], dA1, dBv[1]
          encode_gemm(cmd, A1, dZ2, dW[1], true, false);
          encode_gemm(cmd, dZ2, W[1], dA1, false, true);
          {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p_bg];
            [enc setBuffer:dZ2 offset:0 atIndex:0]; [enc setBuffer:dBv[1] offset:0 atIndex:1];
            uint32_t dims[2] = {B, D}; [enc setBytes:dims length:sizeof(dims) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, d, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
            [enc endEncoding];
          }
          {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p_tbw];
            [enc setBuffer:dA1 offset:0 atIndex:0]; [enc setBuffer:A1 offset:0 atIndex:1]; [enc setBuffer:dZ1 offset:0 atIndex:2];
            uint32_t n = uint32_t(act_elems); [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
          }
          // Backward Layer 1: dW[0], dBv[0]
          encode_gemm(cmd, bX_batches[bi], dZ1, dW[0], true, false);
          {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p_bg];
            [enc setBuffer:dZ1 offset:0 atIndex:0]; [enc setBuffer:dBv[0] offset:0 atIndex:1];
            uint32_t dims[2] = {B, D}; [enc setBytes:dims length:sizeof(dims) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, d, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
            [enc endEncoding];
          }

          // Adam step on W[0..2], Bv[0..1]
          float bc1 = 1.0f - std::pow(0.9f, float(step));
          float bc2 = 1.0f - std::pow(0.999f, float(step));
          {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:p_adm];
            WbAdamParamsHost apW{uint32_t(w_elems), LR, 0.9f, 0.999f, 1e-8f, bc1, bc2};
            for (int l = 0; l < 3; ++l) {
              [enc setBuffer:W[l] offset:0 atIndex:0]; [enc setBuffer:dW[l] offset:0 atIndex:1];
              [enc setBuffer:mW[l] offset:0 atIndex:2]; [enc setBuffer:vW[l] offset:0 atIndex:3];
              [enc setBytes:&apW length:sizeof(apW) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake((apW.n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            WbAdamParamsHost apB{uint32_t(b_elems), LR, 0.9f, 0.999f, 1e-8f, bc1, bc2};
            for (int l = 0; l < 2; ++l) {
              [enc setBuffer:Bv[l] offset:0 atIndex:0]; [enc setBuffer:dBv[l] offset:0 atIndex:1];
              [enc setBuffer:mB[l] offset:0 atIndex:2]; [enc setBuffer:vB[l] offset:0 atIndex:3];
              [enc setBytes:&apB length:sizeof(apB) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake((apB.n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
          }

          [cmd commit];
          [cmd waitUntilCompleted];
          gpu_total_s += (cmd.GPUEndTime - cmd.GPUStartTime);
        }
      }
    }
    auto t_end = std::chrono::steady_clock::now();
    res.wall_s = std::chrono::duration<double>(t_end - t_start).count();
    res.gpu_s = gpu_total_s;
    res.cpu_dispatch_s = std::max(0.0, res.wall_s - res.gpu_s);
    res.gpu_buf_mb = double(tracked_bytes) / (1024.0 * 1024.0);
    res.scratch_mb = double(scratch_bytes) / (1024.0 * 1024.0);
    res.phys_mb = get_phys_footprint_mb();
    res.peak_rss_mb = get_peak_rss_mb();

    // Evaluate test RelL2 and R^2 on held-out N_TEST=256 samples
    {
      id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
      encode_gemm(cmd, bX_te, W[0], Z1, false, false);
      {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:p_act];
        [enc setBuffer:Z1 offset:0 atIndex:0]; [enc setBuffer:Bv[0] offset:0 atIndex:1]; [enc setBuffer:A1 offset:0 atIndex:2];
        uint32_t dims[2] = {N_TEST, D}; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, (d * N_TEST + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
      }
      encode_gemm(cmd, A1, W[1], Z2, false, false);
      {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:p_act];
        [enc setBuffer:Z2 offset:0 atIndex:0]; [enc setBuffer:Bv[1] offset:0 atIndex:1]; [enc setBuffer:A2 offset:0 atIndex:2];
        uint32_t dims[2] = {N_TEST, D}; [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 15) / 16, (d * N_TEST + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
      }
      encode_gemm(cmd, A2, W[2], Z3, false, false);
      [cmd commit]; [cmd waitUntilCompleted];

      const float* pred = reinterpret_cast<const float*>([Z3 contents]);
      double mean_y = 0.0;
      for (float y : hY_te) mean_y += double(y);
      mean_y /= double(hY_te.size());
      double ss_res = 0.0, ss_tot = 0.0, y_norm2 = 0.0;
      for (size_t i = 0; i < hY_te.size(); ++i) {
        double e = double(pred[i]) - double(hY_te[i]);
        double dy = double(hY_te[i]) - mean_y;
        ss_res += e * e;
        ss_tot += dy * dy;
        y_norm2 += double(hY_te[i]) * double(hY_te[i]);
      }
      res.test_rel_l2 = std::sqrt(ss_res / std::max(y_norm2, 1e-30));
      res.test_r2 = 1.0 - (ss_res / std::max(ss_tot, 1e-30));
    }
  }
  return res;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    bool skip_roofline = false;
    int single_backend = -1;
    int single_fp16 = 0;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--quick") skip_roofline = true;
      else if (a == "--train-only" && i + 2 < argc) {
        single_backend = std::atoi(argv[++i]);
        single_fp16 = std::atoi(argv[++i]);
      }
    }

    // Build all 6 algebras + decompositions
    auto alg_c    = wb::make_complex();
    auto alg_h    = wb::make_quaternion();
    auto alg_d4   = wb::make_dihedral_d4();
    auto alg_cl30 = wb::make_cl30();
    auto alg_oct  = wb::make_octonion();
    auto alg_cl31 = wb::make_spacetime_cl31();

    auto dec_d4   = wb::decompose_wedderburn_orthogonal(alg_d4);
    auto dec_cl30 = wb::decompose_wedderburn_orthogonal(alg_cl30);
    auto dec_cl31 = wb::decompose_wedderburn_orthogonal(alg_cl31);
    auto oct_na   = wb::compile_cayley_dickson_octonion(alg_oct, wb::LoweringMode::MIN_MUL);

    if (single_backend < 0) {
      if (!run_fp64_tests(alg_cl31, dec_cl31, alg_oct, oct_na)) return 1;
    }

    // Compile Phase 7 Metal 4 shader library on the fly directly from compiler codegen
    MetalCtx ctx;
    ctx.dev = MTLCreateSystemDefaultDevice();
    if (!ctx.dev) { std::fprintf(stderr, "FATAL: No Metal device available\n"); return 1; }
    ctx.queue = [ctx.dev newCommandQueue];
    wb::mps::WbMpsContext mps_ctx(ctx.dev);
    ctx.mps = &mps_ctx;

    std::string msl = wb::fused1d::emit_phase7_fused1d_metal_source(dec_cl31, dec_cl30, dec_d4, oct_na.plan);
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
    NSError* err = nil;
    ctx.lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:msl.c_str()] options:opts error:&err];
    if (!ctx.lib) {
      std::fprintf(stderr, "FATAL: MSL compile failed:\n%s\n", err ? [[err localizedDescription] UTF8String] : "unknown");
      return 1;
    }

    if (single_backend >= 0) {
      const TrainBackend backends[4] = {
          TrainBackend::MPS_BILIN_64, TrainBackend::MPS_WED_PACKED,
          TrainBackend::M4_PACKED,    TrainBackend::FUSED_1D,
      };
      auto r = run_cl31_training(ctx, dec_cl31, backends[single_backend % 4], single_fp16 != 0);
      std::printf("%-14s | %-4s | Wall=%6.3fs | GPU=%6.3fs | CPUOv=%6.3fs | Buf=%5.1fMB | Scr=%4.1fMB | Phys=%5.1fMB | PeakRSS=%5.1fMB | RelL2=%.4f | R2=%.4f\n",
                  r.name.c_str(), r.fp16 ? "FP16" : "FP32",
                  r.wall_s, r.gpu_s, r.cpu_dispatch_s,
                  r.gpu_buf_mb, r.scratch_mb, r.phys_mb, r.peak_rss_mb,
                  r.test_rel_l2, r.test_r2);
      return 0;
    }

    std::printf("[PASS] Compiled Phase 7 Metal 4 shader library (%zu KB MSL, 0 errors)\n", msl.size() / 1024);

    if (!run_gpu_parity_tests(ctx, alg_c, alg_h, alg_d4, dec_d4, alg_cl30, dec_cl30, alg_oct, alg_cl31, dec_cl31)) {
      return 1;
    }

    if (!skip_roofline) {
      run_roofline_1024(ctx, alg_c, alg_h, alg_d4, dec_d4, alg_cl30, dec_cl30, alg_oct, alg_cl31, dec_cl31);
    }

    // Part D: Real 30-Epoch Cl(3,1) Training Audit
    std::printf("\n=== [Part D] Real 30-Epoch Spacetime Cl(3,1) Adam Training (D=256, Train=1024, Test=256, B=256) ===\n");
    std::printf("%-14s | %-4s | %7s | %7s | %8s | %8s | %8s | %8s | %7s | %7s\n",
                "Backend", "Prec", "Wall(s)", "GPU(s)", "CPUOv(s)", "Buf(MB)", "Scr(MB)", "Phys(MB)", "RelL2", "Test R2");
    std::printf("---------------+------+---------+---------+----------+----------+----------+----------+---------+--------\n");

    const TrainBackend backends[4] = {
        TrainBackend::MPS_BILIN_64,
        TrainBackend::MPS_WED_PACKED,
        TrainBackend::M4_PACKED,
        TrainBackend::FUSED_1D,
    };
    bool train_ok = true;
    for (int pi = 0; pi < 2; ++pi) {
      bool fp16 = (pi == 1);
      double ref_r2 = -1e9, ref_rel = -1e9;
      double bilin_cpu_ov = 0.0, fused_cpu_ov = 0.0;
      double packed_scr = 0.0, fused_scr = 0.0;
      for (int bi = 0; bi < 4; ++bi) {
        auto r = run_cl31_training(ctx, dec_cl31, backends[bi], fp16);
        std::printf("%-14s | %-4s | %7.3f | %7.3f | %8.3f | %8.1f | %8.1f | %8.1f | %7.4f | %7.4f\n",
                    r.name.c_str(), fp16 ? "FP16" : "FP32",
                    r.wall_s, r.gpu_s, r.cpu_dispatch_s,
                    r.gpu_buf_mb, r.scratch_mb, r.phys_mb,
                    r.test_rel_l2, r.test_r2);
        if (!fp16) {
          if (bi == 0) { ref_r2 = r.test_r2; ref_rel = r.test_rel_l2; bilin_cpu_ov = r.cpu_dispatch_s; }
          else {
            if (std::abs(r.test_r2 - ref_r2) > 1e-3 || std::abs(r.test_rel_l2 - ref_rel) > 1e-3) {
              std::printf("[FAIL] Strict FP32 training divergence: %s R2=%.5f vs ref=%.5f\n",
                          r.name.c_str(), r.test_r2, ref_r2);
              train_ok = false;
            }
          }
          if (bi == 2) packed_scr = r.scratch_mb;
          if (bi == 3) { fused_cpu_ov = r.cpu_dispatch_s; fused_scr = r.scratch_mb; }
        }
      }
      if (!fp16) {
        bool ov_ok = (fused_cpu_ov < bilin_cpu_ov) && (fused_scr < packed_scr);
        std::printf("[%s] Strict FP32 Training Gate: identical R2=%.4f (diff<1e-3), CPU dispatch %.3fs -> %.3fs, scratch %.1fMB -> %.1fMB\n",
                    ov_ok ? "PASS" : "FAIL", ref_r2, bilin_cpu_ov, fused_cpu_ov, packed_scr, fused_scr);
        train_ok &= ov_ok;
      }
    }

    if (!train_ok) return 1;
    std::printf("\nALL PHASE 7 GATES (P7-REQ-01 .. P7-REQ-05) PASSED!\n");
    return 0;
  }
}
