// wedderburn-gemm — End-to-End O(d)-Scrambled Basis -> Metal 4 GPU Proof
// Origin: [OUR IDEA: wedderburn-gemm]
// Proves ZERO hand-coding across the entire pipeline (Stage 0 -> Stage 1 -> Stage 4 -> M5 Pro GPU):
// Takes dense O(d)-rotated structure constants T_{ijk} for H (d=4), Cl(3,0) (d=8), and R[D4] (d=8),
// decomposes blindly via Maehara-Murota, emits standalone MSL 4.0 kernels in memory, compiles on
// Apple Metal 4, and verifies fwd / bwd_dA / bwd_dB / beta=1 on unaligned (103x99x19).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../src/algebra_spec.hpp"
#include "../src/bilinear_plan.hpp"
#include "../src/codegen.hpp"
#include "../src/maehara_murota.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

struct WbGemmParamsHost {
  uint32_t M, N, K;
  float alpha, beta;
};

double max_rel(const float* got, const std::vector<double>& ref) {
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

// Reference FP64 GEMM directly from arbitrary dense T_{ijk}
void fp64_from_T(const wb::AlgebraSpec& spec, int op,
                 const std::vector<double>& A, const std::vector<double>& B,
                 std::vector<double>& C, uint32_t M, uint32_t N, uint32_t K,
                 double alpha, double beta) {
  const int d = spec.dim;
  const size_t sA = size_t(M) * K, sB = size_t(K) * N, sC = size_t(M) * N;
  if (op == 0) {
    for (double& v : C) v = (beta == 0.0) ? 0.0 : beta * v;
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k) {
          double t = spec.at(i, j, k);
          if (std::abs(t) < 1e-15) continue;
          double sc = alpha * t;
          for (size_t m = 0; m < M; ++m)
            for (size_t kk = 0; kk < K; ++kk) {
              double av = sc * A[i * sA + m * K + kk];
              for (size_t n = 0; n < N; ++n) C[k * sC + m * N + n] += av * B[j * sB + kk * N + n];
            }
        }
  } else if (op == 1) {
    // dA[d, M, K] = alpha * sum T_{ijk} dC_k * B_j^T
    for (double& v : C) v = (beta == 0.0) ? 0.0 : beta * v;
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k) {
          double t = spec.at(i, j, k);
          if (std::abs(t) < 1e-15) continue;
          double sc = alpha * t;
          for (size_t m = 0; m < M; ++m)
            for (size_t kk = 0; kk < K; ++kk) {
              double acc = 0.0;
              for (size_t n = 0; n < N; ++n) acc += A[k * sC + m * N + n] * B[j * sB + kk * N + n];
              C[i * sA + m * K + kk] += sc * acc;
            }
        }
  } else {
    // dB[d, K, N] = alpha * sum T_{ijk} A_i^T * dC_k
    for (double& v : C) v = (beta == 0.0) ? 0.0 : beta * v;
    for (int i = 0; i < d; ++i)
      for (int j = 0; j < d; ++j)
        for (int k = 0; k < d; ++k) {
          double t = spec.at(i, j, k);
          if (std::abs(t) < 1e-15) continue;
          double sc = alpha * t;
          for (size_t m = 0; m < M; ++m)
            for (size_t kk = 0; kk < K; ++kk) {
              double av = sc * A[i * sA + m * K + kk];
              for (size_t n = 0; n < N; ++n) C[j * sB + kk * N + n] += av * B[k * sC + m * N + n];
            }
        }
  }
}

uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];

    // Include canonical C and H leaves (needed by packed blocks) + 3 blindly O(d)-scrambled algebras!
    wb::Rng rng(0x5C8A81E0ULL);
    wb::AlgebraSpec c_spec = wb::make_complex();
    wb::AlgebraSpec h_spec = wb::make_quaternion();
    wb::AlgebraSpec h_rot  = wb::rotate_basis(wb::make_quaternion(),  wb::random_orthogonal(4, 0x5C8A81E1ULL));
    wb::AlgebraSpec cl_rot = wb::rotate_basis(wb::make_cl30(),        wb::random_orthogonal(8, 0x5C8A81E2ULL));
    wb::AlgebraSpec d4_rot = wb::rotate_basis(wb::make_dihedral_d4(), wb::random_orthogonal(8, 0x5C8A81E3ULL));

    auto build_target = [](const std::string& slug, const wb::AlgebraSpec& sp, uint64_t seed) {
      auto dec = wb::decompose_wedderburn_orthogonal(sp, seed);
      auto st  = wb::compile_bilinear_plan(sp, dec, wb::LoweringMode::STABLE);
      auto mm  = wb::compile_bilinear_plan(sp, dec, wb::LoweringMode::MIN_MUL);
      return wb::CodegenTarget{slug, sp, dec, st, mm};
    };

    std::vector<wb::CodegenTarget> targets;
    targets.push_back(build_target("c",      c_spec, 0x101));
    targets.push_back(build_target("h",      h_spec, 0x102));
    targets.push_back(build_target("h_rot",  h_rot,  0x201));
    targets.push_back(build_target("cl_rot", cl_rot, 0x202));
    targets.push_back(build_target("d4_rot", d4_rot, 0x203));

    std::string msl = wb::emit_wedderburn_kernels_metal(targets);
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) + 0);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msl.c_str()] options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "Metal 4 JIT compile failed:\n%s\n", err ? err.localizedDescription.UTF8String : "");
      return 1;
    }

    std::map<std::string, id<MTLComputePipelineState>> psos;
    auto pso = [&](const std::string& name) {
      auto it = psos.find(name);
      if (it != psos.end()) return it->second;
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
      if (!fn) { std::fprintf(stderr, "Missing fn: %s\n", name.c_str()); std::exit(1); }
      NSError* e = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
      if (!p) { std::fprintf(stderr, "PSO fail: %s\n", name.c_str()); std::exit(1); }
      psos[name] = p;
      return p;
    };

    std::printf("==================================================================================\n");
    std::printf("  wedderburn-gemm — Blind O(d)-Scrambled Stage 0 -> Stage 4 -> M5 Pro GPU Proof\n");
    std::printf("  Device: %s | Unaligned shape (103x99x19) | FP32 & Metal 4 FP16\n", dev.name.UTF8String);
    std::printf("==================================================================================\n");

    const uint32_t M = 103, K = 99, N = 19;
    for (size_t idx = 2; idx < targets.size(); ++idx) {
      const auto& t = targets[idx];
      const uint32_t d = uint32_t(t.spec.dim);
      auto groups = wb::group_wedderburn_blocks(t.dec);

      std::vector<double> Ad(d * M * K), Bd(d * K * N), dCd(d * M * N), C0d(d * M * N);
      std::vector<float> Af(d * M * K), Bf(d * K * N), dCf(d * M * N), C0f(d * M * N);
      std::vector<__fp16> Ah(d * M * K), Bh(d * K * N), dCh(d * M * N);
      for (size_t i = 0; i < Ad.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Ad[i] = v; Af[i] = float(v); Ah[i] = static_cast<__fp16>(v); }
      for (size_t i = 0; i < Bd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Bd[i] = v; Bf[i] = float(v); Bh[i] = static_cast<__fp16>(v); }
      for (size_t i = 0; i < dCd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); dCd[i] = v; dCf[i] = float(v); dCh[i] = static_cast<__fp16>(v); }
      for (size_t i = 0; i < C0d.size(); ++i) { double v = rng.uniform(-0.4, 0.4); C0d[i] = v; C0f[i] = float(v); }

      std::vector<double> C_ref(d * M * N), dA_ref(d * M * K), dB_ref(d * K * N), C_ref1 = C0d;
      fp64_from_T(t.spec, 0, Ad, Bd, C_ref, M, N, K, 1.0, 0.0);
      fp64_from_T(t.spec, 1, dCd, Bd, dA_ref, M, N, K, 1.0, 0.0);
      fp64_from_T(t.spec, 2, Ad, dCd, dB_ref, M, N, K, 1.0, 0.0);
      fp64_from_T(t.spec, 0, Ad, Bd, C_ref1, M, N, K, 0.73, 1.0);

      id<MTLBuffer> bAf = [dev newBufferWithBytes:Af.data() length:Af.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBf = [dev newBufferWithBytes:Bf.data() length:Bf.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdCf = [dev newBufferWithBytes:dCf.data() length:dCf.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAh = [dev newBufferWithBytes:Ah.data() length:Ah.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBh = [dev newBufferWithBytes:Bh.data() length:Bh.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdCh = [dev newBufferWithBytes:dCh.data() length:dCh.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC  = [dev newBufferWithLength:C_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdA = [dev newBufferWithLength:dA_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdB = [dev newBufferWithLength:dB_ref.size() * 4 options:MTLResourceStorageModeShared];
      size_t max_e = std::max({size_t(M) * K, size_t(K) * N, size_t(M) * N});
      id<MTLBuffer> bP0 = [dev newBufferWithLength:d * max_e * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bP1 = [dev newBufferWithLength:d * max_e * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bPO = [dev newBufferWithLength:d * max_e * 4 options:MTLResourceStorageModeShared];

      for (int prec = 0; prec < 2; ++prec) {
        const bool fp16 = (prec == 1);
        const std::string ftag = fp16 ? "f16" : "f32";
        const std::string ptag = fp16 ? "m4_fp16" : "fp32";
        const size_t ein = fp16 ? 2 : 4;
        id<MTLBuffer> inA = fp16 ? bAh : bAf, inB = fp16 ? bBh : bBf, indC = fp16 ? bdCh : bdCf;

        auto run_op = [&](int op, id<MTLBuffer> x0, id<MTLBuffer> x1, id<MTLBuffer> y, WbGemmParamsHost par) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          uint32_t d0[2] = {(op == 2) ? par.K : par.M, (op == 2) ? par.M : par.K};
          uint32_t d1[2] = {(op == 1) ? par.N : par.K, (op == 1) ? par.K : par.N};
          id<MTLComputePipelineState> pp = pso("wb_wbpack_" + t.slug + "_" + ftag);
          [enc setComputePipelineState:pp];
          [enc setBuffer:x0 offset:0 atIndex:0]; [enc setBuffer:bP0 offset:0 atIndex:1]; [enc setBytes:d0 length:8 atIndex:2];
          [enc dispatchThreads:MTLSizeMake(d0[1], d0[0], 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          [enc setBuffer:x1 offset:0 atIndex:0]; [enc setBuffer:bP1 offset:0 atIndex:1]; [enc setBytes:d1 length:8 atIndex:2];
          [enc dispatchThreads:MTLSizeMake(d1[1], d1[0], 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

          const std::string op_s = (op == 0) ? "fwd" : (op == 1 ? "bwd_dA" : "bwd_dB");
          const std::string tr_s = (op == 0) ? "nn" : (op == 1 ? "nt" : "tn");
          const size_t pA = size_t(par.M) * par.K, pB = size_t(par.K) * par.N, pC = size_t(par.M) * par.N;
          for (const auto& g : groups) {
            uint32_t n = uint32_t(g.mat_n);
            WbGemmParamsHost gp{par.M * n, par.N * n, par.K * n, 1.0f, 0.0f};
            NSUInteger offA = NSUInteger(g.f_offset) * pA * ein;
            NSUInteger offB = NSUInteger(g.f_offset) * pB * ein;
            NSUInteger offC = NSUInteger(g.f_offset) * pC * 4;
            if (g.div_alg == wb::DivAlg::R) {
              [enc setComputePipelineState:pso("wb_batch_gemm_" + tr_s + "_" + ftag)];
              [enc setBuffer:bP0 offset:offA atIndex:0]; [enc setBuffer:bP1 offset:offB atIndex:1];
              [enc setBuffer:bPO offset:offC atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake(cdiv(gp.N, 64), cdiv(gp.M, 64), uint32_t(g.batch_count))
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              std::string ls = (g.div_alg == wb::DivAlg::C) ? "c" : "h";
              uint32_t ld = (g.div_alg == wb::DivAlg::C) ? 2U : 4U;
              [enc setComputePipelineState:pso("wb_gemm_" + op_s + "_" + ls + "_" + ptag)];
              [enc setBuffer:bP0 offset:offA atIndex:0]; [enc setBuffer:bP1 offset:offB atIndex:1];
              [enc setBuffer:bPO offset:offC atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake(cdiv(gp.N, 64), cdiv(gp.M, 64), ld)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
          }
          [enc setComputePipelineState:pso("wb_wbunpack_" + t.slug + "_f32")];
          [enc setBuffer:bPO offset:0 atIndex:0]; [enc setBuffer:y offset:0 atIndex:1];
          [enc setBytes:&par length:sizeof(par) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(par.N, par.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        };

        run_op(0, inA, inB, bC, {M, N, K, 1.0f, 0.0f});
        double ef = max_rel(static_cast<const float*>(bC.contents), C_ref);
        run_op(1, indC, inB, bdA, {M, K, N, 1.0f, 0.0f});
        double ea = max_rel(static_cast<const float*>(bdA.contents), dA_ref);
        run_op(2, inA, indC, bdB, {K, N, M, 1.0f, 0.0f});
        double eb = max_rel(static_cast<const float*>(bdB.contents), dB_ref);
        std::memcpy(bC.contents, C0f.data(), C0f.size() * 4);
        run_op(0, inA, inB, bC, {M, N, K, 0.73f, 1.0f});
        double e1 = max_rel(static_cast<const float*>(bC.contents), C_ref1);

        double tol = fp16 ? 2e-3 : 1e-6;
        bool ok = (ef < tol && ea < tol && eb < tol && e1 < tol);
        if (!ok) ++g_failures;
        std::printf("  %-14s (sig=%-22s, %-7s) | fwd=%.2e dA=%.2e dB=%.2e b1=%.2e [%s]\n",
                    t.spec.name.c_str(), t.dec.signature().c_str(), ptag.c_str(),
                    ef, ea, eb, e1, ok ? "PASS" : "FAIL");
      }
    }

    std::printf("==================================================================================\n");
    if (g_failures == 0) {
      std::printf("  ALL BLIND O(d)-SCRAMBLED METAL 4 GPU GATES PASSED (0 failures)\n");
    } else {
      std::printf("  FAILED: %d failure(s)\n", g_failures);
    }
    std::printf("==================================================================================\n");
    return (g_failures == 0) ? 0 : 1;
  }
}
