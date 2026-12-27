// wedderburn-gemm — Phase 4B Verification & Benchmark Suite
// Non-Semisimple Bremner (arXiv:1008.2006) Radical Quotient & Orthogonal Skew-Dual Compiler
// Targets (Zero Hand-Coding):
//   - Dual Numbers R[eps]/(eps^2=0)     (d=2,  4 -> 3 GEMMs, 1.33x cut)
//   - Dual Quaternions DH (SE(3))       (d=8, 64 -> 48 STABLE / 24 MIN_MUL, 8x Wt cut)
//   - 3D Projective Geometric Alg PGA   (d=16, 256 -> 96 STABLE / 72 MIN_MUL, 16x Wt cut!)
//   - Blind O(8)-scrambled DH_rot & O(16)-scrambled Cl(3,0,1)_rot -> Metal 4 GPU!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../src/algebra_spec.hpp"
#include "../src/bilinear_plan.hpp"
#include "../src/codegen.hpp"
#include "../src/maehara_murota.hpp"
#include "../src/radical_decomp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
void check_gate(bool ok, const std::string& msg) {
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str());
  }
}

struct WbGemmParamsHost { uint32_t M, N, K; float alpha, beta; };

uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

double max_rel(const float* got, const std::vector<double>& ref) {
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

double dot_f32(const float* a, const float* b, size_t n) {
  double s = 0.0; for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]); return s;
}
double dot_f16_f32(const __fp16* a, const float* b, size_t n) {
  double s = 0.0; for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]); return s;
}
double norm_f32(const float* a, size_t n) {
  double s = 0.0; for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(a[i]); return std::sqrt(s);
}
double norm_f16(const __fp16* a, size_t n) {
  double s = 0.0; for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(a[i]); return std::sqrt(s);
}

// Reference FP64 GEMM directly from arbitrary dense T_{ijk}
void fp64_from_T(const wb::AlgebraSpec& spec, int op,
                 const std::vector<double>& A, const std::vector<double>& B,
                 std::vector<double>& C, uint32_t M, uint32_t N, uint32_t K,
                 double alpha, double beta) {
  const int d = spec.dim;
  const size_t sA = size_t(M) * K, sB = size_t(K) * N, sC = size_t(M) * N;
  for (double& v : C) v = (beta == 0.0) ? 0.0 : beta * v;
  for (int i = 0; i < d; ++i)
    for (int j = 0; j < d; ++j)
      for (int k = 0; k < d; ++k) {
        double t = spec.at(i, j, k);
        if (std::abs(t) < 1e-15) continue;
        double sc = alpha * t;
        if (op == 0) {
          for (size_t m = 0; m < M; ++m)
            for (size_t kk = 0; kk < K; ++kk) {
              double av = sc * A[i * sA + m * K + kk];
              for (size_t n = 0; n < N; ++n) C[k * sC + m * N + n] += av * B[j * sB + kk * N + n];
            }
        } else if (op == 1) {
          for (size_t m = 0; m < M; ++m)
            for (size_t kk = 0; kk < K; ++kk) {
              double acc = 0.0;
              for (size_t n = 0; n < N; ++n) acc += A[k * sC + m * N + n] * B[j * sB + kk * N + n];
              C[i * sA + m * K + kk] += sc * acc;
            }
        } else {
          for (size_t m = 0; m < M; ++m)
            for (size_t kk = 0; kk < K; ++kk) {
              double av = sc * A[i * sA + m * K + kk];
              for (size_t n = 0; n < N; ++n) C[j * sB + kk * N + n] += av * B[k * sC + m * N + n];
            }
        }
      }
}

double med_gpu_ms(id<MTLCommandQueue> q, int warm, int iters, void (^fn)(id<MTLCommandBuffer>)) {
  for (int i = 0; i < warm; ++i) { @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; } }
  std::vector<double> ts; ts.reserve(iters);
  for (int i = 0; i < iters; ++i) { @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3); } }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

struct RadicalRunner {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib = nil;
  std::map<std::string, id<MTLComputePipelineState>> psos;

  id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { std::fprintf(stderr, "Missing fn: %s\n", name.c_str()); std::exit(1); }
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p) { std::fprintf(stderr, "PSO fail: %s\n", name.c_str()); std::exit(1); }
    psos[name] = p;
    return p;
  }

  // Run one semisimple quotient S-GEMM directly on packed buffers (op=0 NN, 1 NT, 2 TN)
  void encode_S_gemm(id<MTLComputeCommandEncoder> enc,
                     const wb::WedderburnDecomposition& S_dec,
                     int op, bool fp16,
                     id<MTLBuffer> pA, id<MTLBuffer> pB, id<MTLBuffer> pC,
                     WbGemmParamsHost par,
                     bool min_mul = false,
                     id<MTLBuffer> mmA = nil, id<MTLBuffer> mmB = nil, id<MTLBuffer> mmC = nil) {
    auto groups = wb::group_wedderburn_blocks(S_dec);
    const std::string op_s = (op == 0) ? "fwd" : (op == 1 ? "bwd_dA" : "bwd_dB");
    const std::string tr_s = (op == 0) ? "nn" : (op == 1 ? "nt" : "tn");
    const std::string ftag = fp16 ? "f16" : "f32";
    const std::string ptag = fp16 ? "m4_fp16" : "fp32";
    const size_t ein = fp16 ? 2 : 4;
    const size_t eA = size_t(par.M) * par.K, eB = size_t(par.K) * par.N, eC = size_t(par.M) * par.N;

    for (const auto& g : groups) {
      uint32_t n = uint32_t(g.mat_n);
      WbGemmParamsHost gp{par.M * n, par.N * n, par.K * n, par.alpha, par.beta};
      NSUInteger offA = NSUInteger(g.f_offset) * eA * ein;
      NSUInteger offB = NSUInteger(g.f_offset) * eB * ein;
      NSUInteger offC = NSUInteger(g.f_offset) * eC * 4;
      if (g.div_alg == wb::DivAlg::R) {
        [enc setComputePipelineState:pso("wb_batch_gemm_" + tr_s + "_" + ftag)];
        [enc setBuffer:pA offset:offA atIndex:0]; [enc setBuffer:pB offset:offB atIndex:1];
        [enc setBuffer:pC offset:offC atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cdiv(gp.N, 64), cdiv(gp.M, 64), uint32_t(g.batch_count))
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else if (min_mul && op == 0 && mmA != nil) {
        std::string ls = (g.div_alg == wb::DivAlg::C) ? "c" : "h";
        uint32_t rank = (g.div_alg == wb::DivAlg::C) ? 3U : 8U;
        uint32_t peA = gp.M * gp.K, peB = gp.K * gp.N, peC = gp.M * gp.N;
        [enc setComputePipelineState:pso("wb_prep_U_" + ls + "_" + ftag)];
        [enc setBuffer:pA offset:offA atIndex:0]; [enc setBuffer:mmA offset:0 atIndex:1];
        [enc setBytes:&peA length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(peA, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:pso("wb_prep_V_" + ls + "_" + ftag)];
        [enc setBuffer:pB offset:offB atIndex:0]; [enc setBuffer:mmB offset:0 atIndex:1];
        [enc setBytes:&peB length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(peB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        WbGemmParamsHost gp1{gp.M, gp.N, gp.K, 1.0f, 0.0f};
        [enc setComputePipelineState:pso("wb_batch_gemm_nn_" + ftag)];
        [enc setBuffer:mmA offset:0 atIndex:0]; [enc setBuffer:mmB offset:0 atIndex:1];
        [enc setBuffer:mmC offset:0 atIndex:2]; [enc setBytes:&gp1 length:sizeof(gp1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cdiv(gp.N, 64), cdiv(gp.M, 64), rank)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:pso("wb_recombine_W_" + ls + "_f32")];
        [enc setBuffer:mmC offset:0 atIndex:0]; [enc setBuffer:pC offset:offC atIndex:1];
        [enc setBytes:&gp length:sizeof(gp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(peC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      } else {
        std::string ls = (g.div_alg == wb::DivAlg::C) ? "c" : "h";
        uint32_t ld = (g.div_alg == wb::DivAlg::C) ? 2U : 4U;
        [enc setComputePipelineState:pso("wb_gemm_" + op_s + "_" + ls + "_" + ptag)];
        [enc setBuffer:pA offset:offA atIndex:0]; [enc setBuffer:pB offset:offB atIndex:1];
        [enc setBuffer:pC offset:offC atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(cdiv(gp.N, 64), cdiv(gp.M, 64), ld)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }
  }

  // Complete non-semisimple radical algebra GEMM (fwd / bwd_dA / bwd_dB) using ONLY 3 S-GEMMs!
  void encode_radical_gemm(id<MTLComputeCommandEncoder> enc,
                           const std::string& slug, const wb::RadicalDecomposition& rdec,
                           int op, bool fp16,
                           id<MTLBuffer> in0, id<MTLBuffer> in1, id<MTLBuffer> out,
                           WbGemmParamsHost par,
                           id<MTLBuffer> a0, id<MTLBuffer> a1, id<MTLBuffer> at,
                           id<MTLBuffer> b0, id<MTLBuffer> b1,
                           id<MTLBuffer> c0, id<MTLBuffer> c1, id<MTLBuffer> ct,
                           bool min_mul = false,
                           id<MTLBuffer> mmA = nil, id<MTLBuffer> mmB = nil, id<MTLBuffer> mmC = nil) {
    const std::string ftag = fp16 ? "f16" : "f32";
    struct { uint32_t r, c; } d0{(op == 2) ? par.K : par.M, (op == 2) ? par.M : par.K};
    struct { uint32_t r, c; } d1{(op == 1) ? par.N : par.K, (op == 1) ? par.K : par.N};

    auto pack = [&](const std::string& kname, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t R, uint32_t C) {
      struct { uint32_t r, c; } dm{R, C};
      [enc setComputePipelineState:pso(kname)];
      [enc setBuffer:src offset:0 atIndex:0]; [enc setBuffer:dst offset:0 atIndex:1];
      [enc setBytes:&dm length:8 atIndex:2];
      [enc dispatchThreads:MTLSizeMake(C, R, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    };

    pack("wb_rad_pack0_" + slug + "_" + ftag, in0, a0, d0.r, d0.c);
    pack("wb_rad_pack1_" + slug + "_" + ftag, in0, a1, d0.r, d0.c);
    if (!rdec.tau_is_identity && (op == 0 || op == 2)) {
      pack("wb_rad_packT_" + slug + "_" + ftag, in0, at, d0.r, d0.c);
    }
    id<MTLBuffer> a_tau = rdec.tau_is_identity ? a0 : at;

    pack("wb_rad_pack0_" + slug + "_" + ftag, in1, b0, d1.r, d1.c);
    pack("wb_rad_pack1_" + slug + "_" + ftag, in1, b1, d1.r, d1.c);

    if (op == 0) {
      // fwd: c0 = a0*b0; c1 = a_tau*b1 + a1*b0
      encode_S_gemm(enc, rdec.S_dec, 0, fp16, a0, b0, c0, {par.M, par.N, par.K, 1.0f, 0.0f}, min_mul, mmA, mmB, mmC);
      encode_S_gemm(enc, rdec.S_dec, 0, fp16, a_tau, b1, c1, {par.M, par.N, par.K, 1.0f, 0.0f}, min_mul, mmA, mmB, mmC);
      encode_S_gemm(enc, rdec.S_dec, 0, fp16, a1, b0, c1, {par.M, par.N, par.K, 1.0f, 1.0f}, min_mul, mmA, mmB, mmC);
      [enc setComputePipelineState:pso("wb_rad_unpack_" + slug + "_f32")];
      [enc setBuffer:c0 offset:0 atIndex:0]; [enc setBuffer:c1 offset:0 atIndex:1];
      [enc setBuffer:out offset:0 atIndex:2]; [enc setBytes:&par length:sizeof(par) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(par.N, par.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    } else if (op == 1) {
      // bwd_dA (in0=dC, in1=B):
      //   dA0 = dC0 * B0^†; dA_tau = dC1 * B1^†; dA1 = dC1 * B0^†
      encode_S_gemm(enc, rdec.S_dec, 1, fp16, a0, b0, c0, {par.M, par.N, par.K, 1.0f, 0.0f});
      encode_S_gemm(enc, rdec.S_dec, 1, fp16, a1, b0, c1, {par.M, par.N, par.K, 1.0f, 0.0f});
      if (rdec.tau_is_identity) {
        encode_S_gemm(enc, rdec.S_dec, 1, fp16, a1, b1, c0, {par.M, par.N, par.K, 1.0f, 1.0f});
        [enc setComputePipelineState:pso("wb_rad_unpack_" + slug + "_f32")];
        [enc setBuffer:c0 offset:0 atIndex:0]; [enc setBuffer:c1 offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2]; [enc setBytes:&par length:sizeof(par) atIndex:3];
      } else {
        encode_S_gemm(enc, rdec.S_dec, 1, fp16, a1, b1, ct, {par.M, par.N, par.K, 1.0f, 0.0f});
        [enc setComputePipelineState:pso("wb_rad_unpack_dA_" + slug + "_f32")];
        [enc setBuffer:c0 offset:0 atIndex:0]; [enc setBuffer:c1 offset:0 atIndex:1];
        [enc setBuffer:ct offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&par length:sizeof(par) atIndex:4];
      }
      [enc dispatchThreads:MTLSizeMake(par.N, par.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    } else {
      // bwd_dB (in0=A, in1=dC):
      //   dB0 = A0^† * dC0 + A1^† * dC1; dB1 = A_tau^† * dC1
      encode_S_gemm(enc, rdec.S_dec, 2, fp16, a0, b0, c0, {par.M, par.N, par.K, 1.0f, 0.0f});
      encode_S_gemm(enc, rdec.S_dec, 2, fp16, a1, b1, c0, {par.M, par.N, par.K, 1.0f, 1.0f});
      encode_S_gemm(enc, rdec.S_dec, 2, fp16, a_tau, b1, c1, {par.M, par.N, par.K, 1.0f, 0.0f});
      [enc setComputePipelineState:pso("wb_rad_unpack_" + slug + "_f32")];
      [enc setBuffer:c0 offset:0 atIndex:0]; [enc setBuffer:c1 offset:0 atIndex:1];
      [enc setBuffer:out offset:0 atIndex:2]; [enc setBytes:&par length:sizeof(par) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(par.N, par.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
  }
};

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];

    std::printf("==================================================================================\n");
    std::printf("  wedderburn-gemm — Phase 4B Bremner Radical Quotient & Skew-Dual Compiler\n");
    std::printf("  Targets: Dual(d=2), DH(SE3, d=8), 3D PGA Cl(3,0,1)(d=16) + Blind O(d)-Scrambled\n");
    std::printf("  Device : %s\n", dev.name.UTF8String);
    std::printf("==================================================================================\n\n");

    struct RadTarget {
      std::string slug;
      wb::AlgebraSpec spec;
      wb::RadicalDecomposition rdec;
    };

    std::vector<std::pair<std::string, wb::AlgebraSpec>> inputs = {
        {"dual",    wb::make_dual_numbers()},
        {"dh",      wb::make_dual_quaternions()},
        {"pga3d",   wb::make_pga3d()},
        {"dh_rot",  wb::rotate_basis(wb::make_dual_quaternions(), wb::random_orthogonal(8, 0xB8E00008ULL))},
        {"pga_rot", wb::rotate_basis(wb::make_pga3d(),            wb::random_orthogonal(16, 0xB8E00016ULL))},
    };

    // ------------------------------------------------------------------------
    // [1] Stage 1B: Automatic Bremner Trace-Form Radical & Skew-Dual Decomposer
    // ------------------------------------------------------------------------
    std::printf("[1] Stage 1B: Automatic Bremner Trace-Form Radical & Orthogonal Skew-Dual Decomposer (FP64)\n");
    std::vector<RadTarget> rtargets;
    wb::Rng rng(0x4B000001ULL);
    for (auto& [slug, sp] : inputs) {
      auto t0 = std::chrono::steady_clock::now();
      auto rdec = wb::decompose_radical_skew_dual(sp);
      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      auto p_st = wb::compile_radical_bilinear_plan(sp, rdec, wb::LoweringMode::STABLE);
      auto p_mm = wb::compile_radical_bilinear_plan(sp, rdec, wb::LoweringMode::MIN_MUL);

      // Verify 5,000 random products for BOTH STABLE and MIN_MUL plans
      auto eval_plan_elem = [](const wb::BilinearPlan& p, const std::vector<double>& a, const std::vector<double>& b) {
        std::vector<double> m(p.rank, 0.0);
        for (int r = 0; r < p.rank; ++r) {
          double ua = 0.0, vb = 0.0;
          for (int i = 0; i < p.dim; ++i) { ua += p.U(r, i) * a[i]; vb += p.V(r, i) * b[i]; }
          m[r] = ua * vb;
        }
        std::vector<double> c(p.dim, 0.0);
        for (int k = 0; k < p.dim; ++k) {
          double acc = 0.0;
          for (int r = 0; r < p.rank; ++r) acc += p.W(r, k) * m[r];
          c[k] = acc;
        }
        return c;
      };
      double err_5k = 0.0;
      for (int it = 0; it < 5000; ++it) {
        std::vector<double> a(sp.dim), b(sp.dim);
        for (int i = 0; i < sp.dim; ++i) { a[i] = rng.uniform(-1.0, 1.0); b[i] = rng.uniform(-1.0, 1.0); }
        auto ref = sp.mul(a, b);
        auto got_st = eval_plan_elem(p_st, a, b);
        auto got_mm = eval_plan_elem(p_mm, a, b);
        for (int k = 0; k < sp.dim; ++k) {
          err_5k = std::max(err_5k, std::abs(got_st[k] - ref[k]));
          err_5k = std::max(err_5k, std::abs(got_mm[k] - ref[k]));
        }
      }

      bool ok = (rdec.rad_sq_err < 1e-12 && rdec.subalg_leak_err < 1e-12 &&
                 rdec.j_orth_err < 1e-12 && rdec.tau_orth_err < 1e-12 &&
                 rdec.recon_err < 1e-12 && p_st.tensor_max_err < 1e-12 &&
                 p_mm.tensor_max_err < 1e-12 && err_5k < 1e-11);
      std::printf("  %-14s (d=%2d, rad=%d) -> %-24s | %.2f ms | GEMMs: %3d->%2d/%2d (%.2fx/%.2fx)\n"
                  "                 ||J^TJ-I||=%.2e ||tau^Ttau-I||=%.2e recon=%.2e 5k_err=%.2e [%s]\n",
                  sp.name.c_str(), sp.dim, rdec.rad_dim, rdec.signature().c_str(), ms,
                  sp.dim * sp.dim, rdec.stable_real_gemms(), rdec.min_mul_real_gemms(),
                  double(sp.dim * sp.dim) / rdec.stable_real_gemms(),
                  double(sp.dim * sp.dim) / rdec.min_mul_real_gemms(),
                  rdec.j_orth_err, rdec.tau_orth_err, rdec.recon_err, err_5k, ok ? "PASS" : "FAIL");
      check_gate(ok, sp.name + " radical decomposition failed");
      rtargets.push_back({slug, std::move(sp), std::move(rdec)});
    }
    // Fail-closed negative test: R[x]/(x^3) has N^2 != 0 -> MUST reject cleanly!
    {
      wb::AlgebraSpec rx3;
      rx3.name = "R[x]/(x^3)";
      rx3.dim = 3;
      rx3.basis_names = {"1", "x", "x2"};
      rx3.T.assign(27, 0.0);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          if (i + j < 3) rx3.at(i, j, i + j) = 1.0;
      bool rejected = false;
      std::string err_msg;
      try { (void)wb::decompose_radical_skew_dual(rx3); }
      catch (const std::exception& ex) { rejected = true; err_msg = ex.what(); }
      std::printf("  %-14s (d= 3, N^2!=0) -> Fail-closed guard: %s [%s]\n",
                  rx3.name.c_str(), rejected ? err_msg.c_str() : "UNEXPECTED PASS!", rejected ? "PASS" : "FAIL");
      check_gate(rejected, "R[x]/(x^3) with N^2!=0 was not rejected");
    }
    std::printf("\n");

    // ------------------------------------------------------------------------
    // [2] JIT-Compile Standalone Metal 4 Kernels for All 5 Radical Algebras + Parity (103x99x19)
    // ------------------------------------------------------------------------
    wb::AlgebraSpec c_sp = wb::make_complex(), h_sp = wb::make_quaternion();
    auto c_dec = wb::decompose_wedderburn_orthogonal(c_sp);
    auto h_dec = wb::decompose_wedderburn_orthogonal(h_sp);
    std::vector<wb::CodegenTarget> leaf_targets = {
        {"c", c_sp, c_dec, wb::compile_bilinear_plan(c_sp, c_dec, wb::LoweringMode::STABLE), wb::compile_bilinear_plan(c_sp, c_dec, wb::LoweringMode::MIN_MUL)},
        {"h", h_sp, h_dec, wb::compile_bilinear_plan(h_sp, h_dec, wb::LoweringMode::STABLE), wb::compile_bilinear_plan(h_sp, h_dec, wb::LoweringMode::MIN_MUL)},
    };
    std::ostringstream msl_ss;
    msl_ss << wb::emit_wedderburn_kernels_metal(leaf_targets);
    for (const auto& rt : rtargets) {
      wb::radical_codegen::emit_radical_algebra_kernels_metal(msl_ss, rt.slug, rt.rdec);
    }

    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) + 0);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msl_ss.str().c_str()] options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "Metal 4 radical compile error:\n%s\n", err ? err.localizedDescription.UTF8String : "");
      return 1;
    }
    RadicalRunner rr{dev, q, lib, {}};
    RadicalRunner* rrp = &rr;

    std::printf("[2] Metal 4 GPU Parity (All 5 Non-Semisimple & Blind O(d)-Scrambled Algebras, Unaligned 103x99x19)\n");
    {
      const uint32_t M = 103, K = 99, N = 19;
      for (size_t idx = 0; idx < rtargets.size(); ++idx) {
        @autoreleasepool {
        const auto& rt = rtargets[idx];
        const uint32_t d = uint32_t(rt.spec.dim), s = uint32_t(rt.rdec.s_dim);
        std::vector<double> Ad(d * M * K), Bd(d * K * N), dCd(d * M * N), C0d(d * M * N);
        std::vector<float> Af(d * M * K), Bf(d * K * N), dCf(d * M * N), C0f(d * M * N);
        std::vector<__fp16> Ah(d * M * K), Bh(d * K * N), dCh(d * M * N);
        for (size_t i = 0; i < Ad.size(); ++i) { double v = rng.uniform(-0.35, 0.35); Ad[i] = v; Af[i] = float(v); Ah[i] = static_cast<__fp16>(v); }
        for (size_t i = 0; i < Bd.size(); ++i) { double v = rng.uniform(-0.35, 0.35); Bd[i] = v; Bf[i] = float(v); Bh[i] = static_cast<__fp16>(v); }
        for (size_t i = 0; i < dCd.size(); ++i) { double v = rng.uniform(-0.35, 0.35); dCd[i] = v; dCf[i] = float(v); dCh[i] = static_cast<__fp16>(v); }
        for (size_t i = 0; i < C0d.size(); ++i) { double v = rng.uniform(-0.35, 0.35); C0d[i] = v; C0f[i] = float(v); }

        std::vector<double> C_ref(d * M * N), C1_ref = C0d, dA_ref(d * M * K), dB_ref(d * K * N);
        fp64_from_T(rt.spec, 0, Ad, Bd, C_ref, M, N, K, 1.0, 0.0);
        fp64_from_T(rt.spec, 0, Ad, Bd, C1_ref, M, N, K, 0.73, 1.0);
        fp64_from_T(rt.spec, 1, dCd, Bd, dA_ref, M, N, K, 1.0, 0.0);
        fp64_from_T(rt.spec, 2, Ad, dCd, dB_ref, M, N, K, 1.0, 0.0);

        id<MTLBuffer> bAf = [dev newBufferWithBytes:Af.data() length:Af.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBf = [dev newBufferWithBytes:Bf.data() length:Bf.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdCf = [dev newBufferWithBytes:dCf.data() length:dCf.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAh = [dev newBufferWithBytes:Ah.data() length:Ah.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBh = [dev newBufferWithBytes:Bh.data() length:Bh.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdCh = [dev newBufferWithBytes:dCh.data() length:dCh.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:C_ref.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdA = [dev newBufferWithLength:dA_ref.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdB = [dev newBufferWithLength:dB_ref.size() * 4 options:MTLResourceStorageModeShared];

        size_t max_e = std::max({size_t(M) * K, size_t(K) * N, size_t(M) * N});
        id<MTLBuffer> a0 = [dev newBufferWithLength:s * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> a1 = [dev newBufferWithLength:s * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> at = [dev newBufferWithLength:s * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b0 = [dev newBufferWithLength:s * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b1 = [dev newBufferWithLength:s * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> c0 = [dev newBufferWithLength:s * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> c1 = [dev newBufferWithLength:s * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ct = [dev newBufferWithLength:s * max_e * 4 options:MTLResourceStorageModeShared];

        for (int prec = 0; prec < 2; ++prec) {
          bool fp16 = (prec == 1);
          id<MTLBuffer> inA = fp16 ? bAh : bAf, inB = fp16 ? bBh : bBf, indC = fp16 ? bdCh : bdCf;
          auto run_op = [&](int op, id<MTLBuffer> x0, id<MTLBuffer> x1, id<MTLBuffer> y, WbGemmParamsHost p) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            rr.encode_radical_gemm(e, rt.slug, rt.rdec, op, fp16, x0, x1, y, p, a0, a1, at, b0, b1, c0, c1, ct);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          };
          run_op(0, inA, inB, bC, {M, N, K, 1.0f, 0.0f});
          double ef = max_rel(static_cast<const float*>(bC.contents), C_ref);
          run_op(1, indC, inB, bdA, {M, K, N, 1.0f, 0.0f});
          double ea = max_rel(static_cast<const float*>(bdA.contents), dA_ref);
          run_op(2, inA, indC, bdB, {K, N, M, 1.0f, 0.0f});
          double eb = max_rel(static_cast<const float*>(bdB.contents), dB_ref);

          double dc = fp16 ? dot_f16_f32(dCh.data(), static_cast<const float*>(bC.contents), C_ref.size())
                           : dot_f32(dCf.data(), static_cast<const float*>(bC.contents), C_ref.size());
          double da = fp16 ? dot_f16_f32(Ah.data(), static_cast<const float*>(bdA.contents), dA_ref.size())
                           : dot_f32(Af.data(), static_cast<const float*>(bdA.contents), dA_ref.size());
          double db = fp16 ? dot_f16_f32(Bh.data(), static_cast<const float*>(bdB.contents), dB_ref.size())
                           : dot_f32(Bf.data(), static_cast<const float*>(bdB.contents), dB_ref.size());
          double cs = (fp16 ? norm_f16(dCh.data(), C_ref.size()) : norm_f32(dCf.data(), C_ref.size()))
                    * norm_f32(static_cast<const float*>(bC.contents), C_ref.size());
          double edot = std::max(std::abs(dc - da), std::abs(dc - db)) / std::max(1.0, cs);

          std::memcpy(bC.contents, C0f.data(), C0f.size() * 4);
          run_op(0, inA, inB, bC, {M, N, K, 0.73f, 1.0f});
          double e1 = max_rel(static_cast<const float*>(bC.contents), C1_ref);

          double tol = fp16 ? 2e-3 : 1e-6;
          double dtol = fp16 ? 1e-4 : 1e-6;
          bool ok = (ef < tol && ea < tol && eb < tol && e1 < tol && edot < dtol);
          std::printf("  %-14s %-7s | fwd=%.2e dA=%.2e dB=%.2e b1=%.2e dot=%.2e [%s]\n",
                      rt.spec.name.c_str(), fp16 ? "m4_fp16" : "fp32", ef, ea, eb, e1, edot, ok ? "PASS" : "FAIL");
          check_gate(ok, rt.spec.name + " GPU radical parity failed");
        }
        // Also verify MIN_MUL GPU forward parity (Howell-Lafon 8M on DH, Gauss 3M on 3D PGA)!
        if (rt.rdec.min_mul_real_gemms() < rt.rdec.stable_real_gemms()) {
          size_t mm_max = size_t(std::max(M, std::max(N, K))) * size_t(std::max(M, std::max(N, K))) * 16;
          id<MTLBuffer> mmA = [dev newBufferWithLength:mm_max * 2 options:MTLResourceStorageModeShared];
          id<MTLBuffer> mmB = [dev newBufferWithLength:mm_max * 2 options:MTLResourceStorageModeShared];
          id<MTLBuffer> mmC = [dev newBufferWithLength:mm_max * 4 options:MTLResourceStorageModeShared];
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          rrp->encode_radical_gemm(e, rt.slug, rt.rdec, 0, true, bAh, bBh, bC, {M, N, K, 1.0f, 0.0f},
                                   a0, a1, at, b0, b1, c0, c1, ct, true, mmA, mmB, mmC);
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          double emm = max_rel(static_cast<const float*>(bC.contents), C_ref);
          bool ok_mm = (emm < 3e-3);
          std::printf("  %-14s %-7s | fwd=%.2e (MIN_MUL %dM vs %dM) [%s]\n",
                      rt.spec.name.c_str(), "min_f16", emm,
                      rt.rdec.min_mul_real_gemms(), rt.rdec.stable_real_gemms(), ok_mm ? "PASS" : "FAIL");
          check_gate(ok_mm, rt.spec.name + " MIN_MUL GPU parity failed");
        }
        }
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [3] Apple M5 Pro Metal 4 Throughput Benchmark (Dual d=2, DH d=8, 3D PGA d=16)
    // ------------------------------------------------------------------------
    std::printf("[3] Apple M5 Pro Metal 4 Roofline Benchmark (M=K=N=1024 for Dual/DH, M=K=N=512 & 1024 for 3D PGA)\n");
    std::printf("  %-14s | %-8s | %5s | %7s | %9s | %9s | %5s | %7s | %11s\n",
                "Algebra", "Mode", "Size", "GPU ms", "Eff TF/s", "Exc TF/s", "Cut", "Wt GB/s", "%ALU / %WtBW");
    std::printf("  ---------------+----------+-------+---------+-----------+-----------+-------+---------+------------\n");
    const double kPeakBW = 274.5, kPeakF16 = 30460.0, kPeakF32 = 7800.0;
    struct BCase { size_t rt_idx; uint32_t sz; };
    std::vector<BCase> bcases = {{0, 1024}, {1, 1024}, {2, 512}, {2, 1024}};
    for (const auto& bc : bcases) {
      @autoreleasepool {
      const auto& rt = rtargets[bc.rt_idx];
      const uint32_t d = uint32_t(rt.spec.dim), s = uint32_t(rt.rdec.s_dim), M = bc.sz;
      const size_t elems = size_t(d) * M * M, selems = size_t(s) * M * M;
      id<MTLBuffer> bAf = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBf = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAh = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBh = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC  = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      std::memset(bAf.contents, 0x3E, elems * 4); std::memset(bBf.contents, 0x3E, elems * 4);
      std::memset(bAh.contents, 0x38, elems * 2); std::memset(bBh.contents, 0x38, elems * 2);
      id<MTLBuffer> a0 = [dev newBufferWithLength:selems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> a1 = [dev newBufferWithLength:selems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> at = [dev newBufferWithLength:selems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b0 = [dev newBufferWithLength:selems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b1 = [dev newBufferWithLength:selems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> c0 = [dev newBufferWithLength:selems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> c1 = [dev newBufferWithLength:selems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> ct = [dev newBufferWithLength:selems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> mmA = [dev newBufferWithLength:size_t(12) * M * M * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> mmB = [dev newBufferWithLength:size_t(12) * M * M * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> mmC = [dev newBufferWithLength:size_t(12) * M * M * 4 options:MTLResourceStorageModeShared];

      const double eff_flops = 2.0 * double(d) * double(d) * double(M) * double(M) * double(M);
      const RadTarget* rtp = &rt;

      for (int mode = 0; mode < 3; ++mode) {
        if (mode == 2 && rt.rdec.min_mul_real_gemms() >= rt.rdec.stable_real_gemms()) continue;
        bool fp16 = (mode >= 1);
        bool minm = (mode == 2);
        const char* mlabel = (mode == 0) ? "fp32" : (mode == 1 ? "m4_fp16" : "min_f16");
        const double exc_gemms = double(minm ? rt.rdec.min_mul_real_gemms() : rt.rdec.stable_real_gemms());
        const double exc_flops = 2.0 * exc_gemms * double(M) * double(M) * double(M);
        id<MTLBuffer> inA = fp16 ? bAh : bAf, inB = fp16 ? bBh : bBf;
        WbGemmParamsHost wp{M, M, M, 1.0f, 0.0f};
        double ms = med_gpu_ms(q, 3, 11, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          rrp->encode_radical_gemm(e, rtp->slug, rtp->rdec, 0, fp16, inA, inB, bC, wp,
                                   a0, a1, at, b0, b1, c0, c1, ct, minm, mmA, mmB, mmC);
          [e endEncoding];
        });
        double eff_tf = (eff_flops / 1e12) / (ms / 1e3);
        double exc_tf = (exc_flops / 1e12) / (ms / 1e3);
        double wt_gbs = (double(elems) * (fp16 ? 2.0 : 4.0) / 1e9) / (ms / 1e3);
        double pct_alu = 100.0 * (exc_tf * 1e3) / (fp16 ? kPeakF16 : kPeakF32);
        double pct_bw = 100.0 * wt_gbs / kPeakBW;
        std::printf("  %-14s | %-8s | %5u | %7.3f | %9.2f | %9.2f | %4.2fx | %7.2f | %4.0f%% / %4.1f%%\n",
                    rt.spec.name.c_str(), mlabel, M, ms, eff_tf, exc_tf, eff_tf / exc_tf, wt_gbs, pct_alu, pct_bw);
      }
      }
    }

    std::printf("\n==================================================================================\n");
    if (g_failures == 0) {
      std::printf("  ALL PHASE 4B BREMNER RADICAL & 3D PGA Cl(3,0,1) GATES PASSED (0 failures)\n");
    } else {
      std::printf("  FAILED: %d gate failure(s)\n", g_failures);
    }
    std::printf("==================================================================================\n");
    return (g_failures == 0) ? 0 : 1;
  }
}
