// wedderburn-gemm — Phase 6A Real Apple Metal 4 GPU Edge-Tile, NaN-Poison & PolarNS5 Torture Suite
// Directly tests our live production `exports/cirnomars_v0.5/wedderburn_kernels.metal` on Apple Silicon!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.5/wedderburn_abi.h"
#include "../exports/cirnomars_v0.5/wedderburn_cpu.h"
#include "../src/algebra_spec.hpp"
#include "../src/linalg_fp64.hpp"
#include "../src/polar_ns5.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_passes = 0;
void check_gate(bool ok, const std::string& msg) {
  if (ok) ++g_passes;
  else { ++g_failures; std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str()); }
}

void dispatch_wb(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, WbDispatchSpec d) {
  [enc setComputePipelineState:pso];
  MTLSize g = MTLSizeMake(d.grid.x, d.grid.y, d.grid.z);
  MTLSize t = MTLSizeMake(d.tg.x, d.tg.y, d.tg.z);
  if (d.is_thread_grid) [enc dispatchThreads:g threadsPerThreadgroup:t];
  else                  [enc dispatchThreadgroups:g threadsPerThreadgroup:t];
}

void poison_nan_inf(float* ptr, size_t n) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < n; ++i) {
    switch (i & 3U) {
      case 0: ptr[i] = qnan; break;
      case 1: ptr[i] = pinf; break;
      case 2: ptr[i] = -pinf; break;
      default: ptr[i] = -qnan; break;
    }
  }
}

bool all_finite(const float* p, size_t n) {
  for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
  return true;
}

double max_rel(const float* got, const std::vector<double>& ref) {
  if (!all_finite(got, ref.size())) return std::numeric_limits<double>::infinity();
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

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

struct MetalCtx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib = nil;
  mutable std::map<std::string, id<MTLComputePipelineState>> psos;

  id<MTLComputePipelineState> pso(const std::string& name) const {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { std::fprintf(stderr, "Missing Metal kernel: %s\n", name.c_str()); std::exit(1); }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { std::fprintf(stderr, "PSO fail %s: %s\n", name.c_str(), err.localizedDescription.UTF8String); std::exit(1); }
    psos[name] = p;
    return p;
  }

  void run_once(void (^fn)(id<MTLComputeCommandEncoder>)) const {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      fn(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "Metal GPU error: %s\n", cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
        std::exit(1);
      }
    }
  }
};

void encode_wb_blocks(const MetalCtx& ctx, id<MTLComputeCommandEncoder> enc,
                      const WbAlgDesc& alg, int op, bool fp16,
                      id<MTLBuffer> bufA, id<MTLBuffer> bufB, id<MTLBuffer> bufC, WbGemmParams par) {
  const size_t ein = fp16 ? 2 : 4;
  const size_t eA = size_t(par.M) * par.K, eB = size_t(par.K) * par.N, eC = size_t(par.M) * par.N;
  const char* op_s = (op == 0) ? "fwd" : (op == 1 ? "bwd_dA" : "bwd_dB");
  const char* bat_s = (op == 0) ? "nn" : (op == 1 ? "nt" : "tn");
  for (uint32_t g = 0; g < alg.num_groups; ++g) {
    const auto& grp = alg.groups[g];
    uint32_t n = grp.mat_n;
    WbGemmParams gp{par.M * n, par.N * n, par.K * n, par.alpha, par.beta};
    size_t offA = size_t(grp.f_offset) * eA * ein;
    size_t offB = size_t(grp.f_offset) * eB * ein;
    size_t offC = size_t(grp.f_offset) * eC * 4;
    if (grp.div_type == WbDivType::R) {
      std::string kn = std::string("wb_batch_gemm_") + bat_s + (fp16 ? "_f16" : "_f32");
      [enc setBuffer:bufA offset:offA atIndex:0];
      [enc setBuffer:bufB offset:offB atIndex:1];
      [enc setBuffer:bufC offset:offC atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      dispatch_wb(enc, ctx.pso(kn), wb_dispatch_m4(gp.M, gp.N, grp.batch_count));
    } else {
      const char* dslug = (grp.div_type == WbDivType::C) ? "c" : "h";
      uint32_t dplanes = (grp.div_type == WbDivType::C) ? 2U : 4U;
      std::string kn = std::string("wb_gemm_") + op_s + "_" + dslug + (fp16 ? "_m4_fp16" : "_fp32");
      [enc setBuffer:bufA offset:offA atIndex:0];
      [enc setBuffer:bufB offset:offB atIndex:1];
      [enc setBuffer:bufC offset:offC atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      dispatch_wb(enc, ctx.pso(kn), wb_dispatch_m4(gp.M, gp.N, dplanes));
    }
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  @autoreleasepool {
    MetalCtx ctx;
    ctx.dev = MTLCreateSystemDefaultDevice();
    ctx.q = [ctx.dev newCommandQueue];

    std::printf("==================================================================================\n");
    std::printf("  wedderburn-gemm — Phase 6A Apple Metal 4 GPU Edge-Tile & NaN-Poison Torture Suite\n");
    std::printf("  Shader: exports/cirnomars_v0.5/wedderburn_kernels.metal | GPU: %s\n", ctx.dev.name.UTF8String);
    std::printf("==================================================================================\n\n");

    std::ifstream ifs("exports/cirnomars_v0.5/wedderburn_kernels.metal");
    if (!ifs) { std::fprintf(stderr, "Cannot open exports/cirnomars_v0.5/wedderburn_kernels.metal\n"); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    std::string src = ss.str();

    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
    NSError* err = nil;
    ctx.lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (!ctx.lib) {
      std::fprintf(stderr, "Metal 4 compile FAILED:\n%s\n", err.localizedDescription.UTF8String);
      return 1;
    }

    wb::Rng rng(0x6A4E7A11ULL);

    // ========================================================================
    // [1] Metal 4 Batched 64x64 GEMM Boundary Shapes & NaN-Poison Audit
    // ========================================================================
    std::printf("[1] Metal 4 Batched 64x64 GEMM Boundary Shapes & NaN-Poison (NN/NT/TN x alpha/beta)\n");
    {
      struct Shape { uint32_t M, N, K; const char* tag; };
      const Shape shapes[] = {
          { 1,  1,  1, "1x1x1 (min)"},
          { 1, 65, 17, "1x65x17 (GEMV edge)"},
          {65,  1, 15, "65x1x15 (col edge)"},
          {64, 64, 16, "64x64x16 (exact 1 tile)"},
          {63, 65, 32, "63x65x32 (straddle 64)"},
          {33, 31, 33, "33x31x33 (straddle 32)"},
      };
      struct AB { float a, b; bool poison; };
      const AB abs[] = {
          {0.0f, 0.0f, true},
          {1.0f, 0.0f, true},
          {-1.75f, 0.625f, false},
          {2.25f, -0.5f, false},
      };
      for (const auto& sh : shapes) {
        const uint32_t M = sh.M, N = sh.N, K = sh.K, batch = 2U;
        const size_t nA = size_t(batch)*M*K, nB = size_t(batch)*K*N, nC = size_t(batch)*M*N;
        id<MTLBuffer> bAf = [ctx.dev newBufferWithLength:std::max<size_t>(16, nA*4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBf = [ctx.dev newBufferWithLength:std::max<size_t>(16, nB*4) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAh = [ctx.dev newBufferWithLength:std::max<size_t>(16, nA*2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBh = [ctx.dev newBufferWithLength:std::max<size_t>(16, nB*2) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC  = [ctx.dev newBufferWithLength:std::max<size_t>(16, nC*4) options:MTLResourceStorageModeShared];

        float* Af = (float*)bAf.contents; float* Bf = (float*)bBf.contents;
        __fp16* Ah = (__fp16*)bAh.contents; __fp16* Bh = (__fp16*)bBh.contents;
        std::vector<float> C0(nC);
        for (size_t i = 0; i < nA; ++i) { Af[i] = float(rng.uniform(-0.7, 0.7)); Ah[i] = (__fp16)Af[i]; }
        for (size_t i = 0; i < nB; ++i) { Bf[i] = float(rng.uniform(-0.7, 0.7)); Bh[i] = (__fp16)Bf[i]; }
        for (size_t i = 0; i < nC; ++i) C0[i] = float(rng.uniform(-0.7, 0.7));

        double worst_f32 = 0.0, worst_f16 = 0.0;
        for (int op = 0; op < 3; ++op) {
          const bool tA = (op == 2), tB = (op == 1);
          const char* op_s = (op == 0) ? "nn" : (op == 1 ? "nt" : "tn");
          for (const auto& ab : abs) {
            std::vector<double> C_ref(nC, 0.0);
            for (uint32_t b = 0; b < batch; ++b) {
              const float* Ap = Af + size_t(b)*M*K; const float* Bp = Bf + size_t(b)*K*N;
              const float* C0p = C0.data() + size_t(b)*M*N; double* Cp = C_ref.data() + size_t(b)*M*N;
              for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < N; ++c) {
                  double acc = 0.0;
                  for (uint32_t k = 0; k < K; ++k) {
                    double av = tA ? Ap[size_t(k)*M + r] : Ap[size_t(r)*K + k];
                    double bv = tB ? Bp[size_t(c)*K + k] : Bp[size_t(k)*N + c];
                    acc += av * bv;
                  }
                  Cp[size_t(r)*N + c] = (ab.b == 0.0f) ? (double(ab.a) * acc)
                                                       : (double(ab.a) * acc + double(ab.b) * double(C0p[size_t(r)*N + c]));
                }
            }
            WbGemmParams gp{M, N, K, ab.a, ab.b};
            // FP32
            if (ab.poison) poison_nan_inf((float*)bC.contents, nC);
            else std::memcpy(bC.contents, C0.data(), nC*4);
            ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
              [enc setBuffer:bAf offset:0 atIndex:0]; [enc setBuffer:bBf offset:0 atIndex:1];
              [enc setBuffer:bC offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
              dispatch_wb(enc, ctx.pso(std::string("wb_batch_gemm_") + op_s + "_f32"), wb_dispatch_m4(M, N, batch));
            });
            worst_f32 = std::max(worst_f32, max_rel((float*)bC.contents, C_ref));

            // FP16 -> FP32
            if (ab.poison) poison_nan_inf((float*)bC.contents, nC);
            else std::memcpy(bC.contents, C0.data(), nC*4);
            ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
              [enc setBuffer:bAh offset:0 atIndex:0]; [enc setBuffer:bBh offset:0 atIndex:1];
              [enc setBuffer:bC offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
              dispatch_wb(enc, ctx.pso(std::string("wb_batch_gemm_") + op_s + "_f16"), wb_dispatch_m4(M, N, batch));
            });
            worst_f16 = std::max(worst_f16, max_rel((float*)bC.contents, C_ref));
          }
        }
        bool ok = (worst_f32 < 1e-6 && worst_f16 < 2e-3);
        std::printf("  %-26s | m4_f32=%.2e m4_f16=%.2e [%s]\n", sh.tag, worst_f32, worst_f16, ok ? "PASS" : "FAIL");
        check_gate(ok, std::string("Metal 4 batched boundary/NaN failed: ") + sh.tag);
      }
      std::printf("\n");
    }

    // ========================================================================
    // [2] v0.5 Zero-Q_hat Fused Direct-RM QuatH 8M + Vectorized/Tail Bridges + Spinor + Cl(3,0)
    // ========================================================================
    std::printf("[2] v0.5 Fused 32x64 Direct-RM QuatH 8M & Bridges (NaN-Poison + Aligned/Unaligned)\n");
    {
      // Test BOTH unaligned (M=33, N=17, K=15 -> scalar tail) AND aligned (M=32, N=16, K=16 -> float4 path)
      const uint32_t cfgs[2][3] = {{33, 17, 15}, {32, 16, 16}};
      for (int ci = 0; ci < 2; ++ci) {
        const uint32_t M = cfgs[ci][0], N = cfgs[ci][1], K = cfgs[ci][2];
        std::vector<float> Af(4*M*K), Bf(4*K*N), C0(4*M*N);
        std::vector<double> Ad(4*M*K), Bd(4*K*N);
        for (size_t i = 0; i < Af.size(); ++i) { Af[i] = float(rng.uniform(-0.7, 0.7)); Ad[i] = Af[i]; }
        for (size_t i = 0; i < Bf.size(); ++i) { Bf[i] = float(rng.uniform(-0.7, 0.7)); Bd[i] = Bf[i]; }
        for (size_t i = 0; i < C0.size(); ++i) C0[i] = float(rng.uniform(-0.7, 0.7));
        auto Arm = soa_to_rm(Af, 4, M, K);
        auto C0rm = soa_to_rm(C0, 4, M, N);

        id<MTLBuffer> bArm = [ctx.dev newBufferWithBytes:Arm.data() length:Arm.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB   = [ctx.dev newBufferWithBytes:Bf.data() length:Bf.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bUh  = [ctx.dev newBufferWithLength:8*M*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bVh  = [ctx.dev newBufferWithLength:8*K*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCrm = [ctx.dev newBufferWithLength:4*M*N*4 options:MTLResourceStorageModeShared];

        WbBridgeParams bpA{M, K, 4U, 1.0f, 0.0f};
        uint32_t plB = K * N;
        ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
          [enc setBuffer:bArm offset:0 atIndex:0]; [enc setBuffer:bUh offset:0 atIndex:1];
          [enc setBytes:&bpA length:sizeof(bpA) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_rm_to_minmul_U_h_f16"), wb_dispatch_rm_minmul(K, M));
          [enc setBuffer:bB offset:0 atIndex:0]; [enc setBuffer:bVh offset:0 atIndex:1];
          [enc setBytes:&plB length:4 atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_soa_to_minmul_V_h_f32_to_f16"), wb_dispatch_1d(plB));
        });

        // Case A: beta=0 with NaN-poisoned bCrm! Case B: alpha=-1.75, beta=0.625!
        const float alphas[2] = {1.0f, -1.75f}, betas[2] = {0.0f, 0.625f};
        double worst = 0.0;
        for (int k = 0; k < 2; ++k) {
          std::vector<double> C_ref_soa(4*M*N);
          for (size_t i = 0; i < C_ref_soa.size(); ++i) C_ref_soa[i] = C0[i];
          wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), C_ref_soa.data(), {M, N, K, alphas[k], betas[k]});
          auto C_ref_rm = soa_to_rm_d(C_ref_soa, 4, M, N);

          if (k == 0) poison_nan_inf((float*)bCrm.contents, 4*M*N);
          else std::memcpy(bCrm.contents, C0rm.data(), 4*M*N*4);

          WbGemmParams gp{M, N, K, alphas[k], betas[k]};
          ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:bUh offset:0 atIndex:0]; [enc setBuffer:bVh offset:0 atIndex:1];
            [enc setBuffer:bCrm offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_gemm_fwd_h_minmul_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(M, N));
          });
          worst = std::max(worst, max_rel((float*)bCrm.contents, C_ref_rm));
        }
        bool ok = (worst < 2e-3);
        std::printf("  QuatH Fus8M Direct-RM (%2ux%2ux%2u, %s) | err=%.2e [%s]\n",
                    M, N, K, ci == 0 ? "scalar tail" : "vec4 fast ", worst, ok ? "PASS" : "FAIL");
        check_gate(ok, "Metal 4 QuatH Fus8M Direct-RM torture failed");
      }

      // Spinor c2_to_spinor_rm & Cl(3,0) wbunpack NaN-poisoned beta=0
      {
        const uint32_t M = 19, N = 17;
        id<MTLBuffer> bIn4 = [ctx.dev newBufferWithLength:4*M*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut4 = [ctx.dev newBufferWithLength:4*M*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIn8 = [ctx.dev newBufferWithLength:8*M*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut8 = [ctx.dev newBufferWithLength:8*M*N*4 options:MTLResourceStorageModeShared];
        std::fill_n((float*)bIn4.contents, 4*M*N, 0.25f);
        std::fill_n((float*)bIn8.contents, 8*M*N, 0.25f);
        poison_nan_inf((float*)bOut4.contents, 4*M*N);
        poison_nan_inf((float*)bOut8.contents, 8*M*N);

        WbBridgeParams bp{M, N, 4U, 1.0f, 0.0f};
        WbGemmParams gp{M, N, 1U, 1.0f, 0.0f};
        ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
          [enc setBuffer:bIn4 offset:0 atIndex:0]; [enc setBuffer:bOut4 offset:0 atIndex:1];
          [enc setBytes:&bp length:sizeof(bp) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_c2_to_spinor_rm_f32"), wb_dispatch_2d(N, M));
          [enc setBuffer:bIn8 offset:0 atIndex:0]; [enc setBuffer:bOut8 offset:0 atIndex:1];
          [enc setBytes:&gp length:sizeof(gp) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_wbunpack_cl30_f32"), wb_dispatch_2d(N, M));
        });
        bool ok = all_finite((float*)bOut4.contents, 4*M*N) && all_finite((float*)bOut8.contents, 8*M*N);
        std::printf("  Spinor & Cl(3,0) unpack bridges (NaN-poisoned beta=0)     | [%s]\n\n", ok ? "PASS" : "FAIL");
        check_gate(ok, "Metal 4 Spinor/Cl(3,0) NaN-poisoned beta=0 failed");
      }
    }

    // ========================================================================
    // [3] Real Apple M5 Pro GPU C4-POLAR PolarNS5 Degenerate & Ill-Conditioned Audit
    // ========================================================================
    std::printf("[3] Real Apple M5 Pro GPU C4-POLAR PolarNS5 Degenerate Audit (H & Cl(3,0))\n");
    {
      const uint32_t Ka = 9, Na = 11, r = std::min(Ka, Na);
      auto run_gpu_polar = [&](const WbAlgDesc& alg, const std::vector<float>& W_in) -> std::vector<float> {
        const uint32_t d = alg.dim, total = d * Ka * Na, rr_total = d * r * r;
        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:W_in.data() length:total*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU = [ctx.dev newBufferWithLength:total*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [ctx.dev newBufferWithLength:total*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXn = [ctx.dev newBufferWithLength:total*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA = [ctx.dev newBufferWithLength:rr_total*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA2 = [ctx.dev newBufferWithLength:rr_total*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM = [ctx.dev newBufferWithLength:rr_total*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPart = [ctx.dev newBufferWithLength:256*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSum = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        poison_nan_inf((float*)bU.contents, total);
        poison_nan_inf((float*)bX.contents, total);

        ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
          WbDispatchSpec sp_part = wb_dispatch_sum_sq_part(total);
          uint32_t n_part = sp_part.grid.x;
          [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bPart offset:0 atIndex:1];
          [enc setBytes:&total length:4 atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_sum_sq_part_f32"), sp_part);

          [enc setBuffer:bPart offset:0 atIndex:0]; [enc setBuffer:bSum offset:0 atIndex:1];
          [enc setBytes:&n_part length:4 atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_sum_sq_final_f32"), wb_dispatch_sum_sq_final());

          WbPolarPackParams pp{Ka, Na, 1e-7f};
          [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1];
          [enc setBuffer:bSum offset:0 atIndex:2]; [enc setBytes:&pp length:sizeof(pp) atIndex:3];
          dispatch_wb(enc, ctx.pso(std::string("wb_polar_pack_") + alg.slug + "_f32"), wb_dispatch_2d(Na, Ka));

          constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
          for (int it = 0; it < 5; ++it) {
            id<MTLBuffer> curX = (it % 2 == 0) ? bX : bXn;
            id<MTLBuffer> nxtX = (it % 2 == 0) ? bXn : bX;
            encode_wb_blocks(ctx, enc, alg, 1, false, curX, curX, bA, {Ka, Ka, Na, 1.0f, 0.0f});
            encode_wb_blocks(ctx, enc, alg, 0, false, bA, bA, bA2, {r, r, r, 1.0f, 0.0f});
            WbAxpbyParams ap{rr_total, kB, kC};
            [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bA2 offset:0 atIndex:1];
            [enc setBuffer:bM offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_axpby_f32"), wb_dispatch_1d(rr_total));
            WbAxpbyParams cp{total, kA, 0.0f};
            [enc setBuffer:curX offset:0 atIndex:0]; [enc setBuffer:curX offset:0 atIndex:1];
            [enc setBuffer:nxtX offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_axpby_f32"), wb_dispatch_1d(total));
            encode_wb_blocks(ctx, enc, alg, 0, false, bM, curX, nxtX, {Ka, Na, Ka, 1.0f, 1.0f});
          }
          WbGemmParams up{Ka, Na, 0U, 1.0f, 0.0f};
          [enc setBuffer:bXn offset:0 atIndex:0]; [enc setBuffer:bU offset:0 atIndex:1];
          [enc setBytes:&up length:sizeof(up) atIndex:2];
          dispatch_wb(enc, ctx.pso(std::string("wb_polar_unpack_") + alg.slug + "_f32"), wb_dispatch_2d(Na, Ka));
        });
        std::vector<float> out(total);
        std::memcpy(out.data(), bU.contents, total * 4);
        return out;
      };

      const char* names[4] = {"Exact Zero (W = 0)", "Sub-Eps Underflow (1e-12)", "Rank-1 Outer Product", "Ill-Conditioned (cond~1e4)"};
      for (int reg = 0; reg < 4; ++reg) {
        std::vector<float> Wh(4*Ka*Na, 0.0f), Wc(8*Ka*Na, 0.0f);
        if (reg == 1) {
          for (float& x : Wh) x = float(1e-12 * rng.uniform(-1, 1));
          for (float& x : Wc) x = float(1e-12 * rng.uniform(-1, 1));
        } else if (reg == 2) {
          std::vector<float> u(Ka), v(Na);
          for (float& x : u) x = float(rng.uniform(-1, 1));
          for (float& x : v) x = float(rng.uniform(-1, 1));
          for (uint32_t i = 0; i < Ka; ++i)
            for (uint32_t j = 0; j < Na; ++j) {
              Wh[0*Ka*Na + i*Na + j] = u[i] * v[j]; Wh[1*Ka*Na + i*Na + j] = 0.5f * u[i] * v[j];
              Wc[0*Ka*Na + i*Na + j] = u[i] * v[j]; Wc[3*Ka*Na + i*Na + j] = -0.4f * u[i] * v[j];
            }
        } else if (reg == 3) {
          for (uint32_t i = 0; i < Ka; ++i) {
            double sc = std::pow(10.0, -4.0 * double(i) / double(Ka - 1));
            for (uint32_t j = 0; j < Na; ++j) {
              for (uint32_t p = 0; p < 4; ++p) Wh[p*Ka*Na + i*Na + j] = float(sc * rng.uniform(-1, 1));
              for (uint32_t p = 0; p < 8; ++p) Wc[p*Ka*Na + i*Na + j] = float(sc * rng.uniform(-1, 1));
            }
          }
        }
        auto Uh_gpu = run_gpu_polar(WB_ALGEBRAS[1], Wh);
        auto Uc_gpu = run_gpu_polar(WB_ALGEBRAS[2], Wc);
        std::vector<float> Uh_ref(Wh.size()), Uc_ref(Wc.size());
        wb_cpu::wb_polar_ns5_h_f32(Wh.data(), Uh_ref.data(), Ka, Na);
        wb_cpu::wb_polar_ns5_cl30_f32(Wc.data(), Uc_ref.data(), Ka, Na);

        bool fin = all_finite(Uh_gpu.data(), Uh_gpu.size()) && all_finite(Uc_gpu.data(), Uc_gpu.size());
        if (reg <= 1) {
          double ma = 0.0;
          for (float v : Uh_gpu) ma = std::max(ma, double(std::abs(v)));
          for (float v : Uc_gpu) ma = std::max(ma, double(std::abs(v)));
          bool ok = fin && ma == 0.0;
          std::printf("  %-26s | finite=%d max_abs=%.1e [%s]\n", names[reg], int(fin), ma, ok ? "PASS" : "FAIL");
          check_gate(ok, std::string("Metal 4 PolarNS5 zero/underflow failed: ") + names[reg]);
        } else {
          auto rel2 = [](const std::vector<float>& g, const std::vector<float>& rf) {
            double n = 0, d = 0;
            for (size_t i = 0; i < rf.size(); ++i) { double e = double(g[i]) - rf[i]; n += e*e; d += double(rf[i])*rf[i]; }
            return std::sqrt(n) / std::max(1e-12, std::sqrt(d));
          };
          double eh = rel2(Uh_gpu, Uh_ref), ec = rel2(Uc_gpu, Uc_ref);
          bool ok = fin && eh < 5e-5 && ec < 5e-5;
          std::printf("  %-26s | H_gpu_vs_cpu=%.2e Cl30_gpu_vs_cpu=%.2e [%s]\n", names[reg], eh, ec, ok ? "PASS" : "FAIL");
          check_gate(ok, std::string("Metal 4 PolarNS5 failed: ") + names[reg]);
        }
      }
    }

    std::printf("\n==================================================================================\n");
    if (g_failures == 0) std::printf("  ALL PHASE 6A APPLE METAL 4 TORTURE GATES PASSED (%d checks passed, 0 failures)\n", g_passes);
    else                 std::printf("  FAILED: %d gate failure(s) (%d passed)\n", g_failures, g_passes);
    std::printf("==================================================================================\n");
    return g_failures == 0 ? 0 : 1;
  }
}
