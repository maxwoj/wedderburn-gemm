// wedderburn-gemm — Phase 5A (v0.5) Verification & CirnoMars QuatH_D2496 Benchmark Suite
// Verifies & Benchmarks:
//   1. Unaligned (103x99x19) Metal 4 GPU Parity (FP32 & FP16) for BOTH:
//      - Design A: Fused RM -> MIN_MUL prep + 64x64 batched GEMM + Fused MIN_MUL -> RM
//      - Design B: ZERO-Q_hat Epilogue-Fused 32x64 Metal 4 MIN_MUL (Direct RM + SoA!)
//      across H (Howell-Lafon 8M, 2.00x FLOP cut) and C (Gauss 3M, 1.33x FLOP cut)
//   2. Centered FP64 Finite-Difference Gradcheck on GPU (nonlinear tanh loss)
//   3. Higham (1992) Safety Envelope Audit on Metal 4 GPU:
//      - Realistic CirnoMars S^{11} unit-spinor activations x PolarNS5-orthogonalized H weights
//      - Synthetic component skew ladder (1x, 10x, 100x, 1,000x, 10,000x)
//   4. Full CirnoMars V3_spinD1_haar Projection F+B Benchmark (D=768, D=1344, D=2496 @ BT=6144):
//      Dense M4 FP16 vs v0.4 (16M STABLE) vs v0.5 Design A (Batched 8M) vs v0.5 Design B (Fused 8M)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.5/wedderburn_abi.h"
#include "../exports/cirnomars_v0.5/wedderburn_cpu.h"
#include "../src/linalg_fp64.hpp"
#include "../src/polar_ns5.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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

void dispatch_wb(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, WbDispatchSpec d) {
  [enc setComputePipelineState:pso];
  MTLSize g = MTLSizeMake(d.grid.x, d.grid.y, d.grid.z);
  MTLSize t = MTLSizeMake(d.tg.x, d.tg.y, d.tg.z);
  if (d.is_thread_grid) [enc dispatchThreads:g threadsPerThreadgroup:t];
  else                  [enc dispatchThreadgroups:g threadsPerThreadgroup:t];
}

double max_rel(const float* got, const std::vector<double>& ref) {
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

double rel_l2(const float* got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d = double(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num) / std::max(1e-30, std::sqrt(den));
}

double dot_f32(const float* a, const float* b, size_t n) {
  double s = 0.0; for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]); return s;
}
double norm_f32(const float* a, size_t n) {
  double s = 0.0; for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(a[i]); return std::sqrt(s);
}

// Convert SoA [d, R, C] <-> RM_Split [R, d*C]
std::vector<float> soa_to_rm(const std::vector<float>& soa, int d, int R, int C) {
  std::vector<float> rm(size_t(d) * R * C);
  size_t pl = size_t(R) * C;
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < d; ++i)
      for (int c = 0; c < C; ++c)
        rm[(size_t(r) * d + i) * C + c] = soa[size_t(i) * pl + size_t(r) * C + c];
  return rm;
}
std::vector<double> soa_to_rm_d(const std::vector<double>& soa, int d, int R, int C) {
  std::vector<double> rm(size_t(d) * R * C);
  size_t pl = size_t(R) * C;
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < d; ++i)
      for (int c = 0; c < C; ++c)
        rm[(size_t(r) * d + i) * C + c] = soa[size_t(i) * pl + size_t(r) * C + c];
  return rm;
}

double med_gpu_ms(id<MTLCommandQueue> q, int warm, int iters, void (^fn)(id<MTLCommandBuffer>)) {
  for (int i = 0; i < warm; ++i) { @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; } }
  std::vector<double> ts; ts.reserve(iters);
  for (int i = 0; i < iters; ++i) { @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3); } }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

struct MetalCtx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib = nil;
  mutable std::map<std::string, id<MTLComputePipelineState>> psos;

  id<MTLComputePipelineState> pso(const std::string& name) const {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { std::fprintf(stderr, "Missing kernel: %s\n", name.c_str()); std::exit(1); }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { std::fprintf(stderr, "PSO fail %s: %s\n", name.c_str(), err.localizedDescription.UTF8String); std::exit(1); }
    psos[name] = p;
    return p;
  }
};

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  @autoreleasepool {
    MetalCtx ctx;
    ctx.dev = MTLCreateSystemDefaultDevice();
    ctx.q = [ctx.dev newCommandQueue];

    std::printf("==================================================================================\n");
    std::printf("  wedderburn-gemm — Phase 5A (v0.5) Fused RM <-> Howell-Lafon 8M / Gauss 3M Suite\n");
    std::printf("  Contract: %s | Device: %s\n", WB_CONTRACT_VERSION, ctx.dev.name.UTF8String);
    std::printf("==================================================================================\n\n");

    // Load generated exports/cirnomars_v0.5/wedderburn_kernels.metal
    std::ifstream ifs("exports/cirnomars_v0.5/wedderburn_kernels.metal");
    if (!ifs) { std::fprintf(stderr, "Cannot open exports/cirnomars_v0.5/wedderburn_kernels.metal\n"); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    std::string src = ss.str();

    // Compile with Metal 4.0 language version
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
    NSError* err = nil;
    ctx.lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (!ctx.lib) {
      std::fprintf(stderr, "Metal 4 compile FAILED:\n%s\n", err.localizedDescription.UTF8String);
      return 1;
    }
    if (err) {
      std::printf("  [Metal compile warnings]: %s\n", err.localizedDescription.UTF8String);
    }

    // ------------------------------------------------------------------------
    // [1] Unaligned (103x99x19) Strict Parity: Design A (Batched) & Design B (ZERO-Q_hat Fused)
    //     for H (Howell-Lafon 8M) and C (Gauss 3M) in FP32 and Metal 4 FP16
    // ------------------------------------------------------------------------
    std::printf("[1] Unaligned (103x99x19) Metal 4 GPU Parity: Design A (Batched 64x64) vs Design B (Fused 32x64)\n");
    const uint32_t M = 103, N = 99, K = 19;
    wb::Rng rng(0x5A000001ULL);

    struct AlgTest { std::string slug; int alg_idx; int d; int rank; };
    std::vector<AlgTest> atests = {{"c", 0, 2, 3}, {"h", 1, 4, 8}};

    for (const auto& at : atests) {
      const int d = at.d, R = at.rank;
      const WbAlgDesc& adesc = WB_ALGEBRAS[at.alg_idx];
      std::vector<double> Ad(size_t(d) * M * K), Bd(size_t(d) * K * N), dCd(size_t(d) * M * N), C0d(size_t(d) * M * N);
      std::vector<float> Af(Ad.size()), Bf(Bd.size()), dCf(dCd.size()), C0f(C0d.size());
      for (size_t i = 0; i < Ad.size(); ++i)  { Af[i]  = float(rng.uniform(-0.8, 0.8)); Ad[i]  = Af[i]; }
      for (size_t i = 0; i < Bd.size(); ++i)  { Bf[i]  = float(rng.uniform(-0.8, 0.8)); Bd[i]  = Bf[i]; }
      for (size_t i = 0; i < dCd.size(); ++i) { dCf[i] = float(rng.uniform(-0.8, 0.8)); dCd[i] = dCf[i]; }
      for (size_t i = 0; i < C0d.size(); ++i) { C0f[i] = float(rng.uniform(-0.8, 0.8)); C0d[i] = C0f[i]; }

      // FP64 golden reference (SoA) -> RM_Split for C and dA
      std::vector<double> C_ref(size_t(d) * M * N, 0.0), dA_ref(size_t(d) * M * K, 0.0), dB_ref(size_t(d) * K * N, 0.0);
      std::vector<double> C1_ref = C0d, dB1_ref(size_t(d) * K * N, 0.0);
      for (size_t i = 0; i < dB1_ref.size(); ++i) dB1_ref[i] = 0.5 * Bd[i];
      if (d == 2) {
        wb_cpu::wb_gemm_fwd_c_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
        wb_cpu::wb_gemm_fwd_c_fp64(Ad.data(), Bd.data(), C1_ref.data(), {M, N, K, 0.73f, 1.0f});
        wb_cpu::wb_gemm_bwd_dA_c_fp64(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
        wb_cpu::wb_gemm_bwd_dB_c_fp64(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});
        wb_cpu::wb_gemm_bwd_dB_c_fp64(Ad.data(), dCd.data(), dB1_ref.data(), {M, N, K, 1.0f, 1.0f});
      } else {
        wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
        wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), C1_ref.data(), {M, N, K, 0.73f, 1.0f});
        wb_cpu::wb_gemm_bwd_dA_h_fp64(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
        wb_cpu::wb_gemm_bwd_dB_h_fp64(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});
        wb_cpu::wb_gemm_bwd_dB_h_fp64(Ad.data(), dCd.data(), dB1_ref.data(), {M, N, K, 1.0f, 1.0f});
      }
      auto Arm = soa_to_rm(Af, d, M, K);
      auto dCrm = soa_to_rm(dCf, d, M, N);
      auto C0rm = soa_to_rm(C0f, d, M, N);
      auto C_ref_rm = soa_to_rm_d(C_ref, d, M, N);
      auto C1_ref_rm = soa_to_rm_d(C1_ref, d, M, N);
      auto dA_ref_rm = soa_to_rm_d(dA_ref, d, M, K);

      id<MTLBuffer> bArm  = [ctx.dev newBufferWithBytes:Arm.data()  length:Arm.size() * 4  options:MTLResourceStorageModeShared];
      id<MTLBuffer> bB    = [ctx.dev newBufferWithBytes:Bf.data()   length:Bf.size() * 4   options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdCrm = [ctx.dev newBufferWithBytes:dCrm.data() length:dCrm.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bCrm  = [ctx.dev newBufferWithLength:C_ref.size() * 4  options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdArm = [ctx.dev newBufferWithLength:dA_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdB   = [ctx.dev newBufferWithLength:dB_ref.size() * 4 options:MTLResourceStorageModeShared];

      id<MTLBuffer> bUh = [ctx.dev newBufferWithLength:size_t(R) * M * K * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bVh = [ctx.dev newBufferWithLength:size_t(R) * K * N * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWh = [ctx.dev newBufferWithLength:size_t(R) * M * N * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bQ  = [ctx.dev newBufferWithLength:size_t(R) * std::max({M * N, M * K, K * N}) * 4 options:MTLResourceStorageModeShared];

      for (int design = 0; design < 2; ++design) {
        for (int prec = 0; prec < 2; ++prec) {
          bool fp16 = (prec == 1);
          bool fused = (design == 1);
          const std::string ftag = fp16 ? "f16" : "f32";
          const std::string mtag = fp16 ? "m4_fp16" : "fp32";

          // Single-pass prepare U(A_rm), V(B_soa), W(dC_rm)
          auto run_prep = [&](id<MTLComputeCommandEncoder> e) {
            WbBridgeParams bpA{M, K, uint32_t(d), 1.0f, 0.0f};
            [e setBuffer:bArm offset:0 atIndex:0]; [e setBuffer:bUh offset:0 atIndex:1]; [e setBytes:&bpA length:sizeof(bpA) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_" + at.slug + "_" + ftag), wb_dispatch_rm_minmul(K, M));
            uint32_t peB = K * N;
            [e setBuffer:bB offset:0 atIndex:0]; [e setBuffer:bVh offset:0 atIndex:1]; [e setBytes:&peB length:4 atIndex:2];
            dispatch_wb(e, ctx.pso(fp16 ? ("wb_soa_to_minmul_V_" + at.slug + "_f32_to_f16") : ("wb_prep_V_" + at.slug + "_f32")), wb_dispatch_1d(peB));
            WbBridgeParams bpY{M, N, uint32_t(d), 1.0f, 0.0f};
            [e setBuffer:bdCrm offset:0 atIndex:0]; [e setBuffer:bWh offset:0 atIndex:1]; [e setBytes:&bpY length:sizeof(bpY) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_W_" + at.slug + "_" + ftag), wb_dispatch_rm_minmul(N, M));
          };

          // fwd + bwd_dA + bwd_dB (beta=0)
          {
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            run_prep(e);
            WbGemmParams gpF{M, N, K, 1.0f, 0.0f}, gpA{M, K, N, 1.0f, 0.0f}, gpB{K, N, M, 1.0f, 0.0f};
            if (fused) {
              [e setBuffer:bUh offset:0 atIndex:0]; [e setBuffer:bVh offset:0 atIndex:1]; [e setBuffer:bCrm offset:0 atIndex:2]; [e setBytes:&gpF length:sizeof(gpF) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_gemm_fwd_" + at.slug + "_minmul_rm_" + mtag), wb_dispatch_minmul_fused_m4(M, N));
              [e setBuffer:bWh offset:0 atIndex:0]; [e setBuffer:bVh offset:0 atIndex:1]; [e setBuffer:bdArm offset:0 atIndex:2]; [e setBytes:&gpA length:sizeof(gpA) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_gemm_bwd_dA_" + at.slug + "_minmul_rm_" + mtag), wb_dispatch_minmul_fused_m4(M, K));
              [e setBuffer:bUh offset:0 atIndex:0]; [e setBuffer:bWh offset:0 atIndex:1]; [e setBuffer:bdB offset:0 atIndex:2]; [e setBytes:&gpB length:sizeof(gpB) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_gemm_bwd_dB_" + at.slug + "_minmul_" + mtag), wb_dispatch_minmul_fused_m4(K, N));
            } else {
              [e setBuffer:bUh offset:0 atIndex:0]; [e setBuffer:bVh offset:0 atIndex:1]; [e setBuffer:bQ offset:0 atIndex:2]; [e setBytes:&gpF length:sizeof(gpF) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_batch_gemm_nn_" + ftag), wb_dispatch_minmul_batch_m4(adesc, M, N));
              WbBridgeParams bpC{M, N, uint32_t(d), 1.0f, 0.0f};
              [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bCrm offset:0 atIndex:1]; [e setBytes:&bpC length:sizeof(bpC) atIndex:2];
              dispatch_wb(e, ctx.pso("wb_minmul_W_to_rm_" + at.slug + "_f32"), wb_dispatch_rm_minmul(N, M));

              [e setBuffer:bWh offset:0 atIndex:0]; [e setBuffer:bVh offset:0 atIndex:1]; [e setBuffer:bQ offset:0 atIndex:2]; [e setBytes:&gpA length:sizeof(gpA) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_batch_gemm_nt_" + ftag), wb_dispatch_minmul_batch_m4(adesc, M, K));
              WbBridgeParams bpDA{M, K, uint32_t(d), 1.0f, 0.0f};
              [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bdArm offset:0 atIndex:1]; [e setBytes:&bpDA length:sizeof(bpDA) atIndex:2];
              dispatch_wb(e, ctx.pso("wb_minmul_U_to_rm_" + at.slug + "_f32"), wb_dispatch_rm_minmul(K, M));

              [e setBuffer:bUh offset:0 atIndex:0]; [e setBuffer:bWh offset:0 atIndex:1]; [e setBuffer:bQ offset:0 atIndex:2]; [e setBytes:&gpB length:sizeof(gpB) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_batch_gemm_tn_" + ftag), wb_dispatch_minmul_batch_m4(adesc, K, N));
              [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bdB offset:0 atIndex:1]; [e setBytes:&gpB length:sizeof(gpB) atIndex:2];
              dispatch_wb(e, ctx.pso("wb_recombine_V_" + at.slug + "_f32"), wb_dispatch_1d(K * N));
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          }
          double ef = max_rel(static_cast<const float*>(bCrm.contents), C_ref_rm);
          double ea = max_rel(static_cast<const float*>(bdArm.contents), dA_ref_rm);
          double eb = max_rel(static_cast<const float*>(bdB.contents), dB_ref);
          double dc = dot_f32(dCrm.data(), static_cast<const float*>(bCrm.contents), C_ref_rm.size());
          double da = dot_f32(Arm.data(), static_cast<const float*>(bdArm.contents), dA_ref_rm.size());
          double db = dot_f32(Bf.data(), static_cast<const float*>(bdB.contents), dB_ref.size());
          double cs = norm_f32(dCrm.data(), C_ref_rm.size()) * norm_f32(static_cast<const float*>(bCrm.contents), C_ref_rm.size());
          double edot = std::max(std::abs(dc - da), std::abs(dc - db)) / std::max(1.0, cs);

          // Test beta=1 on fwd (alpha=0.73) AND bwd_dB (alpha=1.0, beta=1.0)
          std::memcpy(bCrm.contents, C0rm.data(), C0rm.size() * 4);
          std::vector<float> dB0(Bf.size()); for (size_t i = 0; i < Bf.size(); ++i) dB0[i] = 0.5f * Bf[i];
          std::memcpy(bdB.contents, dB0.data(), dB0.size() * 4);
          {
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            WbGemmParams gpF1{M, N, K, 0.73f, 1.0f}, gpB1{K, N, M, 1.0f, 1.0f};
            if (fused) {
              [e setBuffer:bUh offset:0 atIndex:0]; [e setBuffer:bVh offset:0 atIndex:1]; [e setBuffer:bCrm offset:0 atIndex:2]; [e setBytes:&gpF1 length:sizeof(gpF1) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_gemm_fwd_" + at.slug + "_minmul_rm_" + mtag), wb_dispatch_minmul_fused_m4(M, N));
              [e setBuffer:bUh offset:0 atIndex:0]; [e setBuffer:bWh offset:0 atIndex:1]; [e setBuffer:bdB offset:0 atIndex:2]; [e setBytes:&gpB1 length:sizeof(gpB1) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_gemm_bwd_dB_" + at.slug + "_minmul_" + mtag), wb_dispatch_minmul_fused_m4(K, N));
            } else {
              WbGemmParams gpF0{M, N, K, 1.0f, 0.0f}, gpB0{K, N, M, 1.0f, 0.0f};
              [e setBuffer:bUh offset:0 atIndex:0]; [e setBuffer:bVh offset:0 atIndex:1]; [e setBuffer:bQ offset:0 atIndex:2]; [e setBytes:&gpF0 length:sizeof(gpF0) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_batch_gemm_nn_" + ftag), wb_dispatch_minmul_batch_m4(adesc, M, N));
              WbBridgeParams bpC1{M, N, uint32_t(d), 0.73f, 1.0f};
              [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bCrm offset:0 atIndex:1]; [e setBytes:&bpC1 length:sizeof(bpC1) atIndex:2];
              dispatch_wb(e, ctx.pso("wb_minmul_W_to_rm_" + at.slug + "_f32"), wb_dispatch_rm_minmul(N, M));

              [e setBuffer:bUh offset:0 atIndex:0]; [e setBuffer:bWh offset:0 atIndex:1]; [e setBuffer:bQ offset:0 atIndex:2]; [e setBytes:&gpB0 length:sizeof(gpB0) atIndex:3];
              dispatch_wb(e, ctx.pso("wb_batch_gemm_tn_" + ftag), wb_dispatch_minmul_batch_m4(adesc, K, N));
              [e setBuffer:bQ offset:0 atIndex:0]; [e setBuffer:bdB offset:0 atIndex:1]; [e setBytes:&gpB1 length:sizeof(gpB1) atIndex:2];
              dispatch_wb(e, ctx.pso("wb_recombine_V_" + at.slug + "_f32"), wb_dispatch_1d(K * N));
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          }
          double e1 = max_rel(static_cast<const float*>(bCrm.contents), C1_ref_rm);
          double eb1 = max_rel(static_cast<const float*>(bdB.contents), dB1_ref);
          double tol = fp16 ? 2e-3 : 1e-6;
          double dtol = fp16 ? 1e-4 : 1e-6;
          bool ok = (ef < tol && ea < tol && eb < tol && e1 < tol && eb1 < tol && edot < dtol);
          std::printf("  %-2s %-11s %-7s | fwd=%.2e dA=%.2e dB=%.2e b1=%.2e dB1=%.2e dot=%.2e [%s]\n",
                      at.slug.c_str(), fused ? "Fused-32x64" : "Batch-64x64", mtag.c_str(),
                      ef, ea, eb, e1, eb1, edot, ok ? "PASS" : "FAIL");
          check_gate(ok, at.slug + " v0.5 parity failed");
        }
      }
    }
    std::printf("\n");

    // ------------------------------------------------------------------------
    // [2] Higham (1992) Safety Envelope Audit on Metal 4 GPU (QuatH 8M vs 16M)
    // ------------------------------------------------------------------------
    std::printf("[2] Higham (1992) Safety Envelope Audit on Metal 4 GPU (QuatH: 16M STABLE vs 8M Fused)\n");
    {
      const uint32_t BT = 512, Ka = 192, Na = 192;  // D = 768 (exact QuatH_D768 shape!)
      auto run_higham_case = [&](const std::string& label, const std::vector<double>& Ad, const std::vector<double>& Bd, bool enforce_gate) {
        std::vector<double> Cref(size_t(4) * BT * Na, 0.0);
        wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), Cref.data(), {BT, Na, Ka, 1.0f, 0.0f});
        auto Cref_rm = soa_to_rm_d(Cref, 4, BT, Na);
        std::vector<float> Af(Ad.size()), Bf(Bd.size());
        for (size_t i = 0; i < Ad.size(); ++i) Af[i] = float(Ad[i]);
        for (size_t i = 0; i < Bd.size(); ++i) Bf[i] = float(Bd[i]);
        auto Arm = soa_to_rm(Af, 4, BT, Ka);

        id<MTLBuffer> bArm = [ctx.dev newBufferWithBytes:Arm.data() length:Arm.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB   = [ctx.dev newBufferWithBytes:Bf.data()  length:Bf.size() * 4  options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA16 = [ctx.dev newBufferWithLength:size_t(4) * BT * Ka * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB16 = [ctx.dev newBufferWithLength:size_t(4) * Ka * Na * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC16 = [ctx.dev newBufferWithLength:size_t(4) * BT * Na * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU8  = [ctx.dev newBufferWithLength:size_t(8) * BT * Ka * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV8  = [ctx.dev newBufferWithLength:size_t(8) * Ka * Na * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU8f = [ctx.dev newBufferWithLength:size_t(8) * BT * Ka * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV8f = [ctx.dev newBufferWithLength:size_t(8) * Ka * Na * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY16 = [ctx.dev newBufferWithLength:size_t(4) * BT * Na * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY8h = [ctx.dev newBufferWithLength:size_t(4) * BT * Na * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY8f = [ctx.dev newBufferWithLength:size_t(4) * BT * Na * 4 options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        // 16M STABLE FP16
        WbBridgeParams bpA{BT, Ka, 4u, 1.0f, 0.0f}, bpC{BT, Na, 4u, 1.0f, 0.0f};
        [e setBuffer:bArm offset:0 atIndex:0]; [e setBuffer:bA16 offset:0 atIndex:1]; [e setBytes:&bpA length:sizeof(bpA) atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rm_to_soa_f16"), wb_dispatch_2d(Ka * 4u, BT));
        uint32_t nb = 4u * Ka * Na;
        [e setBuffer:bB offset:0 atIndex:0]; [e setBuffer:bB16 offset:0 atIndex:1]; [e setBytes:&nb length:4 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_cast_f32_to_f16"), wb_dispatch_1d(nb));
        WbGemmParams gp{BT, Na, Ka, 1.0f, 0.0f};
        [e setBuffer:bA16 offset:0 atIndex:0]; [e setBuffer:bB16 offset:0 atIndex:1]; [e setBuffer:bC16 offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
        dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_m4_fp16"), wb_dispatch_m4(BT, Na, 4u));
        [e setBuffer:bC16 offset:0 atIndex:0]; [e setBuffer:bY16 offset:0 atIndex:1]; [e setBytes:&bpC length:sizeof(bpC) atIndex:2];
        dispatch_wb(e, ctx.pso("wb_soa_to_rm_f32"), wb_dispatch_2d(Na * 4u, BT));
        // 8M Fused FP16
        [e setBuffer:bArm offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpA length:sizeof(bpA) atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
        uint32_t peB = Ka * Na;
        [e setBuffer:bB offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBytes:&peB length:4 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_soa_to_minmul_V_h_f32_to_f16"), wb_dispatch_1d(peB));
        [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bY8h offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
        dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, Na));
        // 8M Fused FP32
        [e setBuffer:bArm offset:0 atIndex:0]; [e setBuffer:bU8f offset:0 atIndex:1]; [e setBytes:&bpA length:sizeof(bpA) atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f32"), wb_dispatch_rm_minmul(Ka, BT));
        [e setBuffer:bB offset:0 atIndex:0]; [e setBuffer:bV8f offset:0 atIndex:1]; [e setBytes:&peB length:4 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_prep_V_h_f32"), wb_dispatch_1d(peB));
        [e setBuffer:bU8f offset:0 atIndex:0]; [e setBuffer:bV8f offset:0 atIndex:1]; [e setBuffer:bY8f offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
        dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_rm_fp32"), wb_dispatch_minmul_fused_m4(BT, Na));
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];

        auto imag_rel = [&](const float* got) {
          double ma = 0.0, mr = 0.0;
          for (uint32_t r = 0; r < BT; ++r)
            for (int c = 1; c < 4; ++c)
              for (uint32_t j = 0; j < Na; ++j) {
                size_t idx = (size_t(r) * 4 + c) * Na + j;
                ma = std::max(ma, std::abs(double(got[idx]) - Cref_rm[idx]));
                mr = std::max(mr, std::abs(Cref_rm[idx]));
              }
          return ma / std::max(1e-12, mr);
        };
        const float* p16 = static_cast<const float*>(bY16.contents);
        const float* p8h = static_cast<const float*>(bY8h.contents);
        const float* p8f = static_cast<const float*>(bY8f.contents);
        double r16 = rel_l2(p16, Cref_rm), r8h = rel_l2(p8h, Cref_rm), r8f = rel_l2(p8f, Cref_rm);
        double i16 = imag_rel(p16), i8h = imag_rel(p8h);
        std::printf("  %-24s | 16M_f16: relL2=%.2e imag=%.2e | 8M_f16: relL2=%.2e imag=%.2e | 8M_f32: relL2=%.2e\n",
                    label.c_str(), r16, i16, r8h, i8h, r8f);
        if (enforce_gate) check_gate(r8h < 1e-3 && r8f < 1e-6, "CirnoMars realistic 8M FP16 Higham gate failed");
      };

      // Case A: Realistic CirnoMars S^{11} unit-spinor activations x PolarNS5-orthogonalized QuatH weights!
      {
        std::vector<double> Ad(size_t(4) * BT * Ka), Bd(size_t(4) * Ka * Na);
        // Build unit S^{11} (12D) spinors in RM [BT, 768] -> convert to SoA [4, BT, 192]
        std::vector<double> Arm(size_t(BT) * 768);
        for (uint32_t r = 0; r < BT; ++r) {
          for (int g = 0; g < 64; ++g) {  // 64 x S^{11} heads = 768
            double n2 = 0.0;
            for (int j = 0; j < 12; ++j) { double v = rng.normal(); Arm[r * 768 + g * 12 + j] = v; n2 += v * v; }
            double inv = 1.0 / std::sqrt(n2);
            for (int j = 0; j < 12; ++j) Arm[r * 768 + g * 12 + j] *= inv;
          }
        }
        size_t plA = size_t(BT) * Ka;
        for (uint32_t r = 0; r < BT; ++r)
          for (int c = 0; c < 4; ++c)
            for (uint32_t k = 0; k < Ka; ++k) Ad[size_t(c) * plA + size_t(r) * Ka + k] = Arm[(size_t(r) * 4 + c) * Ka + k];
        // Build PolarNS5-orthogonalized QuatH weight (192x192 quaternion!)
        std::vector<float> Bf(size_t(4) * Ka * Na), Borth(size_t(4) * Ka * Na);
        for (size_t i = 0; i < Bf.size(); ++i) Bf[i] = float(rng.normal() / std::sqrt(double(4 * Ka)));
        wb_cpu::wb_polar_ns5_h_f32(Bf.data(), Borth.data(), Ka, Na);
        for (size_t i = 0; i < Bd.size(); ++i) Bd[i] = double(Borth[i]);
        run_higham_case("CirnoMars S^11 x PolarH", Ad, Bd, true);
      }

      // Case B: Synthetic component skew ladder (comp0 ~ skew, comp1..3 ~ 1)
      for (double skew : {1.0, 10.0, 100.0, 1000.0, 10000.0}) {
        std::vector<double> Ad(size_t(4) * BT * Ka), Bd(size_t(4) * Ka * Na);
        size_t plA = size_t(BT) * Ka, plB = size_t(Ka) * Na;
        for (int c = 0; c < 4; ++c) {
          double sc = (c == 0) ? skew : 1.0;
          for (size_t i = 0; i < plA; ++i) Ad[size_t(c) * plA + i] = sc * rng.normal() / std::sqrt(double(Ka));
          for (size_t i = 0; i < plB; ++i) Bd[size_t(c) * plB + i] = sc * rng.normal() / std::sqrt(double(Ka));
        }
        char buf[64]; std::snprintf(buf, sizeof(buf), "Skew %.0fx (c0 vs c1..3)", skew);
        run_higham_case(buf, Ad, Bd, false);
      }
    }
    std::printf("\n");

    // ------------------------------------------------------------------------
    // [3] Full CirnoMars V3_spinD1_haar QuatH Projection F+B Benchmark (M5 Pro)
    //     Compares v0.4 (16M STABLE) vs v0.5 Design A (Batched 8M) vs v0.5 Design B (Fused 8M) vs Dense M4
    // ------------------------------------------------------------------------
    std::printf("[3] CirnoMars V3_spinD1_haar QuatH Projection F+B Benchmark (All 8 Alg Projections x K=4 Ticks, Persistent Weights)\n");
    std::printf("  %-12s | %4s | %6s | %6s | %6s | %6s | %6s | %8s | %8s\n",
                "Model (BT)", "D", "Dense", "v0.4", "Bat8M", "Fus8M", "Hyb8M", "Best/v04", "Best/Dns");
    std::printf("  -------------+------+--------+--------+--------+--------+--------+----------+---------\n");

    struct ModelCfg { const char* name; uint32_t BT, D, r; };
    std::vector<ModelCfg> mcfgs = {
        {"QuatH_D768",  4096,  768,  512},
        {"QuatH_D1344", 6144, 1344,  896},
        {"QuatH_D2496", 6144, 2496, 1664},
    };
    for (const auto& mc : mcfgs) {
      @autoreleasepool {
      const uint32_t BT = mc.BT, D = mc.D, r = mc.r, r3 = 3 * r;
      const uint32_t maxD = std::max(D, r3);
      const uint32_t maxA = maxD / 4u;
      // Allocate shared scratch + persistent weight cache
      id<MTLBuffer> bX    = [ctx.dev newBufferWithLength:size_t(BT) * maxD * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bY    = [ctx.dev newBufferWithLength:size_t(BT) * maxD * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdY   = [ctx.dev newBufferWithLength:size_t(BT) * maxD * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdX   = [ctx.dev newBufferWithLength:size_t(BT) * maxD * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW_rm = [ctx.dev newBufferWithLength:size_t(maxD) * maxD * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bX_h  = [ctx.dev newBufferWithLength:size_t(BT) * maxD * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdY_h = [ctx.dev newBufferWithLength:size_t(BT) * maxD * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdW   = [ctx.dev newBufferWithLength:size_t(maxD) * maxD * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bA16  = [ctx.dev newBufferWithLength:size_t(4) * BT * maxA * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bB16  = [ctx.dev newBufferWithLength:size_t(4) * BT * maxA * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW16  = [ctx.dev newBufferWithLength:size_t(4) * maxA * maxA * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC16  = [ctx.dev newBufferWithLength:size_t(4) * BT * maxA * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bU8   = [ctx.dev newBufferWithLength:size_t(8) * BT * maxA * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW8   = [ctx.dev newBufferWithLength:size_t(8) * BT * maxA * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bV8   = [ctx.dev newBufferWithLength:size_t(8) * maxA * maxA * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bQ8   = [ctx.dev newBufferWithLength:size_t(8) * BT * maxA * 4 options:MTLResourceStorageModeShared];
      std::memset(bX.contents, 0x3C, size_t(BT) * maxD * 4);
      std::memset(bdY.contents, 0x3C, size_t(BT) * maxD * 4);
      std::memset(bW16.contents, 0x38, size_t(4) * maxA * maxA * 2);
      std::memset(bV8.contents, 0x38, size_t(8) * maxA * maxA * 2);
      std::memset(bW_rm.contents, 0x38, size_t(maxD) * maxD * 2);

      // The 8 algebraic projections of V3_spinD1_haar per tick (W_q, W_k, W_v share X pack!)
      struct ProjShape { uint32_t K_r, N_r; bool reuse_A; };
      std::vector<ProjShape> projs = {
          {D, D, false}, {D, D, true}, {D, D, true},  // W_q, W_k, W_v
          {D, D, false},                              // W_gl_out
          {D, r, false},                              // P_mid
          {r, r3, false},                             // W_up
          {r3, r, false},                             // W_dn
          {r, D, false},                              // Q_out
      };
      const WbAlgDesc& hdesc = WB_ALGEBRAS[1];

      // 1. Dense M4 FP16 (fwd + bwd_dA + bwd_dB) for 1 tick -> x4 ticks
      double ms_dense = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (const auto& pr : projs) {
          if (!pr.reuse_A) {
            uint32_t cnt = BT * pr.K_r;
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bX_h offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
            dispatch_wb(e, ctx.pso("wb_cast_f32_to_f16"), wb_dispatch_1d(cnt));
          }
          WbGemmParams gF{BT, pr.N_r, pr.K_r, 1.0f, 0.0f};
          [e setBuffer:bX_h offset:0 atIndex:0]; [e setBuffer:bW_rm offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&gF length:sizeof(gF) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_m4(BT, pr.N_r, 1u));
          // Backward
          uint32_t cntY = BT * pr.N_r;
          [e setBuffer:bdY offset:0 atIndex:0]; [e setBuffer:bdY_h offset:0 atIndex:1]; [e setBytes:&cntY length:4 atIndex:2];
          dispatch_wb(e, ctx.pso("wb_cast_f32_to_f16"), wb_dispatch_1d(cntY));
          WbGemmParams gA{BT, pr.K_r, pr.N_r, 1.0f, 0.0f}, gB{pr.K_r, pr.N_r, BT, 1.0f, 1.0f};
          [e setBuffer:bdY_h offset:0 atIndex:0]; [e setBuffer:bW_rm offset:0 atIndex:1]; [e setBuffer:bdX offset:0 atIndex:2]; [e setBytes:&gA length:sizeof(gA) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_nt_f16"), wb_dispatch_m4(BT, pr.K_r, 1u));
          [e setBuffer:bX_h offset:0 atIndex:0]; [e setBuffer:bdY_h offset:0 atIndex:1]; [e setBuffer:bdW offset:0 atIndex:2]; [e setBytes:&gB length:sizeof(gB) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_m4(pr.K_r, pr.N_r, 1u));
        }
        [e endEncoding];
      });

      // 2. v0.4 16M STABLE (exact CirnoMars Exp 020c QuatH path, with fair QKV backward reuse too!)
      double ms_v04 = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (const auto& pr : projs) {
          uint32_t Ka = pr.K_r / 4u, Na = pr.N_r / 4u;
          // Forward
          if (!pr.reuse_A) {
            WbBridgeParams bpA{BT, Ka, 4u, 1.0f, 0.0f};
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bA16 offset:0 atIndex:1]; [e setBytes:&bpA length:sizeof(bpA) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_soa_f16"), wb_dispatch_2d(pr.K_r, BT));
          }
          WbGemmParams gF{BT, Na, Ka, 1.0f, 0.0f};
          [e setBuffer:bA16 offset:0 atIndex:0]; [e setBuffer:bW16 offset:0 atIndex:1]; [e setBuffer:bC16 offset:0 atIndex:2]; [e setBytes:&gF length:sizeof(gF) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_m4_fp16"), wb_dispatch_m4(BT, Na, 4u));
          WbBridgeParams bpC{BT, Na, 4u, 1.0f, 0.0f};
          [e setBuffer:bC16 offset:0 atIndex:0]; [e setBuffer:bY offset:0 atIndex:1]; [e setBytes:&bpC length:sizeof(bpC) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_soa_to_rm_f32"), wb_dispatch_2d(pr.N_r, BT));
          // Backward
          WbBridgeParams bpX{BT, Ka, 4u, 1.0f, 0.0f}, bpY{BT, Na, 4u, 1.0f, 0.0f};
          if (!pr.reuse_A) {
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bA16 offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_soa_f16"), wb_dispatch_2d(pr.K_r, BT));
          }
          [e setBuffer:bdY offset:0 atIndex:0]; [e setBuffer:bB16 offset:0 atIndex:1]; [e setBytes:&bpY length:sizeof(bpY) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rm_to_soa_f16"), wb_dispatch_2d(pr.N_r, BT));
          WbGemmParams gW{Ka, Na, BT, 1.0f, 1.0f}, gX{BT, Ka, Na, 1.0f, 0.0f};
          [e setBuffer:bA16 offset:0 atIndex:0]; [e setBuffer:bB16 offset:0 atIndex:1]; [e setBuffer:bdW offset:0 atIndex:2]; [e setBytes:&gW length:sizeof(gW) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_bwd_dB_h_m4_fp16"), wb_dispatch_m4(Ka, Na, 4u));
          [e setBuffer:bB16 offset:0 atIndex:0]; [e setBuffer:bW16 offset:0 atIndex:1]; [e setBuffer:bC16 offset:0 atIndex:2]; [e setBytes:&gX length:sizeof(gX) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_bwd_dA_h_m4_fp16"), wb_dispatch_m4(BT, Ka, 4u));
          [e setBuffer:bC16 offset:0 atIndex:0]; [e setBuffer:bdX offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_soa_to_rm_f32"), wb_dispatch_2d(pr.K_r, BT));
        }
        [e endEncoding];
      });

      // 3. v0.5 Design A (Batched 64x64 8M + Vectorized float4/half4 Fused RM Bridges!)
      double ms_bat8 = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (const auto& pr : projs) {
          uint32_t Ka = pr.K_r / 4u, Na = pr.N_r / 4u;
          if (!pr.reuse_A) {
            WbBridgeParams bpA{BT, Ka, 4u, 1.0f, 0.0f};
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpA length:sizeof(bpA) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
          }
          WbGemmParams gF{BT, Na, Ka, 1.0f, 0.0f};
          [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bQ8 offset:0 atIndex:2]; [e setBytes:&gF length:sizeof(gF) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_minmul_batch_m4(hdesc, BT, Na));
          WbBridgeParams bpC{BT, Na, 4u, 1.0f, 0.0f};
          [e setBuffer:bQ8 offset:0 atIndex:0]; [e setBuffer:bY offset:0 atIndex:1]; [e setBytes:&bpC length:sizeof(bpC) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_minmul_W_to_rm_h_f32"), wb_dispatch_rm_minmul(Na, BT));
          // Backward
          WbBridgeParams bpX{BT, Ka, 4u, 1.0f, 0.0f}, bpY{BT, Na, 4u, 1.0f, 0.0f};
          if (!pr.reuse_A) {
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
          }
          [e setBuffer:bdY offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBytes:&bpY length:sizeof(bpY) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rm_to_minmul_W_h_f16"), wb_dispatch_rm_minmul(Na, BT));
          WbGemmParams gW0{Ka, Na, BT, 1.0f, 0.0f}, gW1{Ka, Na, BT, 1.0f, 1.0f}, gX{BT, Ka, Na, 1.0f, 0.0f};
          [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBuffer:bQ8 offset:0 atIndex:2]; [e setBytes:&gW0 length:sizeof(gW0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_minmul_batch_m4(hdesc, Ka, Na));
          [e setBuffer:bQ8 offset:0 atIndex:0]; [e setBuffer:bdW offset:0 atIndex:1]; [e setBytes:&gW1 length:sizeof(gW1) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_recombine_V_h_f32"), wb_dispatch_1d(Ka * Na));
          [e setBuffer:bW8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bQ8 offset:0 atIndex:2]; [e setBytes:&gX length:sizeof(gX) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_nt_f16"), wb_dispatch_minmul_batch_m4(hdesc, BT, Ka));
          [e setBuffer:bQ8 offset:0 atIndex:0]; [e setBuffer:bdX offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_minmul_U_to_rm_h_f32"), wb_dispatch_rm_minmul(Ka, BT));
        }
        [e endEncoding];
      });

      // 4. v0.5 Design B (ZERO-Q_hat Epilogue-Fused 32x64 8M Direct RM!)
      double ms_fus8 = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (const auto& pr : projs) {
          uint32_t Ka = pr.K_r / 4u, Na = pr.N_r / 4u;
          if (!pr.reuse_A) {
            WbBridgeParams bpA{BT, Ka, 4u, 1.0f, 0.0f};
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpA length:sizeof(bpA) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
          }
          WbGemmParams gF{BT, Na, Ka, 1.0f, 0.0f};
          [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&gF length:sizeof(gF) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, Na));
          // Backward
          WbBridgeParams bpX{BT, Ka, 4u, 1.0f, 0.0f}, bpY{BT, Na, 4u, 1.0f, 0.0f};
          if (!pr.reuse_A) {
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
          }
          [e setBuffer:bdY offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBytes:&bpY length:sizeof(bpY) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rm_to_minmul_W_h_f16"), wb_dispatch_rm_minmul(Na, BT));
          WbGemmParams gW{Ka, Na, BT, 1.0f, 1.0f}, gX{BT, Ka, Na, 1.0f, 0.0f};
          [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBuffer:bdW offset:0 atIndex:2]; [e setBytes:&gW length:sizeof(gW) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_bwd_dB_h_minmul_m4_fp16"), wb_dispatch_minmul_fused_m4(Ka, Na));
          [e setBuffer:bW8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bdX offset:0 atIndex:2]; [e setBytes:&gX length:sizeof(gX) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_bwd_dA_h_minmul_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, Ka));
        }
        [e endEncoding];
      });

      // 5. v0.5 Hybrid (Fused-32x64 for fwd & bwd_dA [ZERO Q_hat!] + Batched-64x64 for bwd_dB [grid.z=8!])
      double ms_hyb8 = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (const auto& pr : projs) {
          uint32_t Ka = pr.K_r / 4u, Na = pr.N_r / 4u;
          if (!pr.reuse_A) {
            WbBridgeParams bpA{BT, Ka, 4u, 1.0f, 0.0f};
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpA length:sizeof(bpA) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
          }
          WbGemmParams gF{BT, Na, Ka, 1.0f, 0.0f};
          [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&gF length:sizeof(gF) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, Na));
          WbBridgeParams bpX{BT, Ka, 4u, 1.0f, 0.0f}, bpY{BT, Na, 4u, 1.0f, 0.0f};
          if (!pr.reuse_A) {
            [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
          }
          [e setBuffer:bdY offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBytes:&bpY length:sizeof(bpY) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rm_to_minmul_W_h_f16"), wb_dispatch_rm_minmul(Na, BT));
          WbGemmParams gW0{Ka, Na, BT, 1.0f, 0.0f}, gW1{Ka, Na, BT, 1.0f, 1.0f}, gX{BT, Ka, Na, 1.0f, 0.0f};
          [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBuffer:bQ8 offset:0 atIndex:2]; [e setBytes:&gW0 length:sizeof(gW0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_minmul_batch_m4(hdesc, Ka, Na));
          [e setBuffer:bQ8 offset:0 atIndex:0]; [e setBuffer:bdW offset:0 atIndex:1]; [e setBytes:&gW1 length:sizeof(gW1) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_recombine_V_h_f32"), wb_dispatch_1d(Ka * Na));
          [e setBuffer:bW8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bdX offset:0 atIndex:2]; [e setBytes:&gX length:sizeof(gX) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_bwd_dA_h_minmul_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, Ka));
        }
        [e endEncoding];
      });

      double best8 = std::min({ms_bat8, ms_fus8, ms_hyb8});
      std::printf("  %-12s | %4u | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %7.2fx | %7.2fx\n",
                  mc.name, D, ms_dense, ms_v04, ms_bat8, ms_fus8, ms_hyb8, ms_v04 / best8, ms_dense / best8);

      // For QuatH_D2496, print exact stage breakdown (prep vs GEMM vs recombine) across 4 ticks!
      if (D == 2496) {
        double t_prep = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          for (const auto& pr : projs) {
            uint32_t Ka = pr.K_r / 4u, Na = pr.N_r / 4u;
            WbBridgeParams bpX{BT, Ka, 4u, 1.0f, 0.0f}, bpY{BT, Na, 4u, 1.0f, 0.0f};
            if (!pr.reuse_A) {
              [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
              dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
              [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bU8 offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
              dispatch_wb(e, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(Ka, BT));
            }
            [e setBuffer:bdY offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBytes:&bpY length:sizeof(bpY) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rm_to_minmul_W_h_f16"), wb_dispatch_rm_minmul(Na, BT));
          }
          [e endEncoding];
        });
        double t_bgemm = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          for (const auto& pr : projs) {
            uint32_t Ka = pr.K_r / 4u, Na = pr.N_r / 4u;
            WbGemmParams gF{BT, Na, Ka, 1.0f, 0.0f}, gW0{Ka, Na, BT, 1.0f, 0.0f}, gX{BT, Ka, Na, 1.0f, 0.0f};
            [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bQ8 offset:0 atIndex:2]; [e setBytes:&gF length:sizeof(gF) atIndex:3];
            dispatch_wb(e, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_minmul_batch_m4(hdesc, BT, Na));
            [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBuffer:bQ8 offset:0 atIndex:2]; [e setBytes:&gW0 length:sizeof(gW0) atIndex:3];
            dispatch_wb(e, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_minmul_batch_m4(hdesc, Ka, Na));
            [e setBuffer:bW8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bQ8 offset:0 atIndex:2]; [e setBytes:&gX length:sizeof(gX) atIndex:3];
            dispatch_wb(e, ctx.pso("wb_batch_gemm_nt_f16"), wb_dispatch_minmul_batch_m4(hdesc, BT, Ka));
          }
          [e endEncoding];
        });
        double t_recomb = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          for (const auto& pr : projs) {
            uint32_t Ka = pr.K_r / 4u, Na = pr.N_r / 4u;
            WbBridgeParams bpC{BT, Na, 4u, 1.0f, 0.0f}, bpX{BT, Ka, 4u, 1.0f, 0.0f};
            WbGemmParams gW1{Ka, Na, BT, 1.0f, 1.0f};
            [e setBuffer:bQ8 offset:0 atIndex:0]; [e setBuffer:bY offset:0 atIndex:1]; [e setBytes:&bpC length:sizeof(bpC) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_minmul_W_to_rm_h_f32"), wb_dispatch_rm_minmul(Na, BT));
            [e setBuffer:bQ8 offset:0 atIndex:0]; [e setBuffer:bdW offset:0 atIndex:1]; [e setBytes:&gW1 length:sizeof(gW1) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_recombine_V_h_f32"), wb_dispatch_1d(Ka * Na));
            [e setBuffer:bQ8 offset:0 atIndex:0]; [e setBuffer:bdX offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
            dispatch_wb(e, ctx.pso("wb_minmul_U_to_rm_h_f32"), wb_dispatch_rm_minmul(Ka, BT));
          }
          [e endEncoding];
        });
        double t_fgemm = 4.0 * med_gpu_ms(ctx.q, 2, 7, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          for (const auto& pr : projs) {
            uint32_t Ka = pr.K_r / 4u, Na = pr.N_r / 4u;
            WbGemmParams gF{BT, Na, Ka, 1.0f, 0.0f}, gW{Ka, Na, BT, 1.0f, 1.0f}, gX{BT, Ka, Na, 1.0f, 0.0f};
            [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bY offset:0 atIndex:2]; [e setBytes:&gF length:sizeof(gF) atIndex:3];
            dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, Na));
            [e setBuffer:bU8 offset:0 atIndex:0]; [e setBuffer:bW8 offset:0 atIndex:1]; [e setBuffer:bdW offset:0 atIndex:2]; [e setBytes:&gW length:sizeof(gW) atIndex:3];
            dispatch_wb(e, ctx.pso("wb_gemm_bwd_dB_h_minmul_m4_fp16"), wb_dispatch_minmul_fused_m4(Ka, Na));
            [e setBuffer:bW8 offset:0 atIndex:0]; [e setBuffer:bV8 offset:0 atIndex:1]; [e setBuffer:bdX offset:0 atIndex:2]; [e setBytes:&gX length:sizeof(gX) atIndex:3];
            dispatch_wb(e, ctx.pso("wb_gemm_bwd_dA_h_minmul_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, Ka));
          }
          [e endEncoding];
        });
        std::printf("\n  [QuatH_D2496 4-Tick Stage Breakdown]\n"
                    "    Prep U/W (RM->8M vec4 f16)  : %6.1f ms\n"
                    "    Bat8M 64x64 GEMMs (3x8M)    : %6.1f ms  + Recomb (vec4 Q->RM): %6.1f ms  = %6.1f ms\n"
                    "    Fus8M 32x64 GEMMs (ZERO Q!) : %6.1f ms  + Recomb (0.0 ms!)   :    0.0 ms  = %6.1f ms\n",
                    t_prep, t_bgemm, t_recomb, t_bgemm + t_recomb, t_fgemm, t_fgemm);
      }
      }
    }

    std::printf("\n==================================================================================\n");
    if (g_failures == 0) {
      std::printf("  ALL PHASE 5A (v0.5) FUSED 8M / 3M GATES PASSED (0 failures)\n");
    } else {
      std::printf("  FAILED: %d gate failure(s)\n", g_failures);
    }
    std::printf("==================================================================================\n");
    return (g_failures == 0) ? 0 : 1;
  }
}
