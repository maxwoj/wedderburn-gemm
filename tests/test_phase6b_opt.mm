// wedderburn-gemm — Phase 6B Optimization Verification, Higham 3M Audit & Apple M5 Pro Benchmark Suite
// Verifies & Benchmarks:
//   1. Compile-Time Butterfly CSE ALU reduction (Cl(3,0), R[D4])
//   2. Gauss 3M Spinor (Cl(3,0)->C^2) & Cl(3,0) (M_2(C)) Metal 4 Parity (Bat3M + ZERO-Q_hat 64x64 Fus3M)
//      + Higham (1992) Safety Envelope on realistic CirnoMars S^11 x PolarNS5(Cl(3,0))
//   3. Real Apple M5 Pro Metal 4 Speedups:
//      - CirnoMars Spinor_D528 & Spinor_D1824 K=4 Tick F+B (Dense vs 4M vs Bat3M vs Fus3M vs Hyb3M)
//      - Cl(3,0) M_2(C) 1024^3 & D=2688 (Dense vs 4M vs 3M 2.67x FLOP cut!)
//      - QuatH_D2496 float4-epilogue Fus8M / Hyb8M
//   4. ARM64 NEON INT8 (vdotq_s32 / SDOT) M=1 Single-Token Edge-Inference Algebraic GEMV
//      Parity + Real L2/DRAM Latency & Effective GFLOP/s vs Dense W8A8 SDOT!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.6/wedderburn_abi.h"
#include "../exports/cirnomars_v0.6/wedderburn_cpu.h"
#include "../src/codegen.hpp"
#include "../src/linalg_fp64.hpp"
#include "../src/maehara_murota.hpp"
#include "../src/polar_ns5.hpp"

#include <algorithm>
#include <chrono>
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

double max_rel(const float* got, const std::vector<double>& ref) {
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) return std::numeric_limits<double>::infinity();
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

double rel_l2(const float* got, const std::vector<double>& ref) {
  double n = 0.0, d = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) return std::numeric_limits<double>::infinity();
    double e = double(got[i]) - ref[i];
    n += e * e; d += ref[i] * ref[i];
  }
  return std::sqrt(n) / std::max(1e-12, std::sqrt(d));
}

template <class Fn>
double med_gpu_ms(id<MTLCommandQueue> q, int warm, int iters, Fn&& fn) {
  for (int i = 0; i < warm; ++i) { @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; } }
  std::vector<double> ts; ts.reserve(iters);
  for (int i = 0; i < iters; ++i) { @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3); } }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

template <class Fn>
double med_cpu_us(int warm, int iters, Fn&& fn) {
  for (int i = 0; i < warm; ++i) fn();
  std::vector<double> ts; ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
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
  void run_once(void (^fn)(id<MTLComputeCommandEncoder>)) const {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      fn(enc);
      [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "GPU err\n"); std::exit(1); }
    }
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
    std::printf("  wedderburn-gemm — Phase 6B (v0.6) Verification & M5 Pro Benchmark Suite\n");
    std::printf("  Contract: %s | Device: %s | Bundle: exports/cirnomars_v0.6/\n", WB_CONTRACT_VERSION, ctx.dev.name.UTF8String);
    std::printf("==================================================================================\n\n");

    std::ifstream ifs("exports/cirnomars_v0.6/wedderburn_kernels.metal");
    if (!ifs) { std::fprintf(stderr, "Cannot open exports/cirnomars_v0.6/wedderburn_kernels.metal\n"); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    std::string src = ss.str();
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
    NSError* err = nil;
    ctx.lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (!ctx.lib) { std::fprintf(stderr, "Metal 4 compile FAILED:\n%s\n", err.localizedDescription.UTF8String); return 1; }

    wb::Rng rng(0x6B00F00DULL);

    // ========================================================================
    // [1] Compile-Time Algebraic Butterfly CSE Audit
    // ========================================================================
    std::printf("[1] Compile-Time Algebraic Butterfly CSE Reduction Audit\n");
    {
      auto cl30_d = wb::decompose_wedderburn_orthogonal(wb::make_cl30());
      auto d4_d   = wb::decompose_wedderburn_orthogonal(wb::make_dihedral_d4());
      auto c_cl   = wb::codegen_detail::emit_lincomb_block_cse(cl30_d.F, "x");
      auto c_d4   = wb::codegen_detail::emit_lincomb_block_cse(d4_d.F, "x");
      std::printf("  Cl(3,0) F (24/64 nnz) : %d -> %d terms (%.2fx fewer ops)\n",
                  c_cl.orig_ops, c_cl.cse_ops, double(c_cl.orig_ops) / std::max(1, c_cl.cse_ops));
      std::printf("  R[D4]   F (56/64 nnz) : %d -> %d terms (%.2fx fewer ops — auto Walsh-Hadamard!)\n\n",
                  c_d4.orig_ops, c_d4.cse_ops, double(c_d4.orig_ops) / std::max(1, c_d4.cse_ops));
      check_gate(c_d4.cse_ops < c_d4.orig_ops, "Butterfly CSE did not reduce R[D4] ops");
    }

    // ========================================================================
    // [2] Gauss 3M Spinor (Cl(3,0)->C^2) & Cl(3,0) (M_2(C)) Metal 4 GPU Parity
    // ========================================================================
    std::printf("[2] Gauss 3M Spinor (Cl(3,0)->C^2) & Cl(3,0) (M_2(C)) Metal 4 Parity\n");
    {
      // Test BOTH unaligned (M=103, Ks=19, Ns=17 -> scalar tail) AND aligned (M=64, Ks=16, Ns=16 -> float4 fast)
      const uint32_t cfgs[2][3] = {{103, 19, 17}, {64, 16, 16}};
      for (int ci = 0; ci < 2; ++ci) {
        const uint32_t M = cfgs[ci][0], Ks = cfgs[ci][1], Ns = cfgs[ci][2];
        std::vector<float> Xrm(4*M*Ks), dYrm(4*M*Ns), Wf(8*Ks*Ns);
        std::vector<double> Xc2(4*M*Ks), dYc2(4*M*Ns), Wd(8*Ks*Ns);
        for (size_t i = 0; i < Xrm.size(); ++i) Xrm[i] = float(rng.uniform(-0.7, 0.7));
        for (size_t i = 0; i < dYrm.size(); ++i) dYrm[i] = float(rng.uniform(-0.7, 0.7));
        for (size_t i = 0; i < Wf.size(); ++i) { Wf[i] = float(rng.uniform(-0.7, 0.7)); Wd[i] = Wf[i]; }
        auto rm_to_c2_d = [](const std::vector<float>& rm, uint32_t R, uint32_t C) {
          std::vector<double> c2(4*R*C);
          size_t pl = size_t(R) * 2 * C;
          for (uint32_t r = 0; r < R; ++r) for (uint32_t k = 0; k < C; ++k) {
            size_t b = size_t(r)*(4*C) + k, idx = (size_t(r)*C + k)*2;
            c2[idx+0] = rm[b+0*C]; c2[idx+1] = rm[b+2*C];
            c2[pl+idx+0] = rm[b+1*C]; c2[pl+idx+1] = rm[b+3*C];
          }
          return c2;
        };
        auto c2_to_rm_d = [](const std::vector<double>& c2, uint32_t R, uint32_t C) {
          std::vector<double> rm(4*R*C);
          size_t pl = size_t(R) * 2 * C;
          for (uint32_t r = 0; r < R; ++r) for (uint32_t k = 0; k < C; ++k) {
            size_t b = size_t(r)*(4*C) + k, idx = (size_t(r)*C + k)*2;
            rm[b+0*C] = c2[idx+0]; rm[b+1*C] = c2[pl+idx+0];
            rm[b+2*C] = c2[idx+1]; rm[b+3*C] = c2[pl+idx+1];
          }
          return rm;
        };
        Xc2 = rm_to_c2_d(Xrm, M, Ks); dYc2 = rm_to_c2_d(dYrm, M, Ns);
        std::vector<double> Yc2_ref(4*M*Ns), dXc2_ref(4*M*Ks), dW_ref(8*Ks*Ns);
        wb_cpu::wb_spinor_fwd_cl30_fp64(Xc2.data(), Wd.data(), Yc2_ref.data(), {M, Ns, Ks, 1.0f, 0.0f});
        wb_cpu::wb_spinor_bwd_dX_cl30_fp64(dYc2.data(), Wd.data(), dXc2_ref.data(), {M, Ns, Ks, 1.0f, 0.0f});
        wb_cpu::wb_spinor_bwd_dW_cl30_fp64(Xc2.data(), dYc2.data(), dW_ref.data(), {M, Ns, Ks, 1.0f, 0.0f});
        auto Yrm_ref = c2_to_rm_d(Yc2_ref, M, Ns);
        auto dXrm_ref = c2_to_rm_d(dXc2_ref, M, Ks);

        id<MTLBuffer> bXrm = [ctx.dev newBufferWithBytes:Xrm.data() length:Xrm.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdYrm = [ctx.dev newBufferWithBytes:dYrm.data() length:dYrm.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:Wf.data() length:Wf.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU3 = [ctx.dev newBufferWithLength:3*M*(2*Ks)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW3 = [ctx.dev newBufferWithLength:3*M*(2*Ns)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV3 = [ctx.dev newBufferWithLength:3*(2*Ks)*(2*Ns)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ3 = [ctx.dev newBufferWithLength:3*std::max({size_t(M)*2*Ns, size_t(M)*2*Ks, size_t(2*Ks)*2*Ns})*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYrm = [ctx.dev newBufferWithLength:4*M*Ns*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdXrm = [ctx.dev newBufferWithLength:4*M*Ks*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdW = [ctx.dev newBufferWithLength:8*Ks*Ns*4 options:MTLResourceStorageModeShared];

        // Pack persistent V3 + U3 + W3
        ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
          WbBridgeParams bpX{M, Ks, 4U, 1.0f, 0.0f}, bpY{M, Ns, 4U, 1.0f, 0.0f};
          uint32_t dimsW[2] = {Ks, Ns};
          [enc setBuffer:bXrm offset:0 atIndex:0]; [enc setBuffer:bU3 offset:0 atIndex:1]; [enc setBytes:&bpX length:sizeof(bpX) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_3m_U_f16"), wb_dispatch_2d(Ks, M));
          [enc setBuffer:bdYrm offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBytes:&bpY length:sizeof(bpY) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_3m_W_f16"), wb_dispatch_2d(Ns, M));
          [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBytes:dimsW length:8 atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_phi_pack_3m_cl30_f32_to_f16"), wb_dispatch_2d(Ns, Ks));
        });

        // A) Batched 3M (fwd, dX, dW)
        std::fill_n((float*)bYrm.contents, 4*M*Ns, std::numeric_limits<float>::quiet_NaN());
        std::fill_n((float*)bdXrm.contents, 4*M*Ks, std::numeric_limits<float>::quiet_NaN());
        std::fill_n((float*)bdW.contents, 8*Ks*Ns, std::numeric_limits<float>::quiet_NaN());
        ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
          WbGemmParams gf{M, 2*Ns, 2*Ks, 1.0f, 0.0f}, gx{M, 2*Ks, 2*Ns, 1.0f, 0.0f}, gw{2*Ks, 2*Ns, M, 1.0f, 0.0f}, gu{Ks, Ns, M, 1.0f, 0.0f};
          WbBridgeParams bpY{M, Ns, 4U, 1.0f, 0.0f}, bpX{M, Ks, 4U, 1.0f, 0.0f};
          [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_m4(M, 2*Ns, 3U));
          [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bYrm offset:0 atIndex:1]; [enc setBytes:&bpY length:sizeof(bpY) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_spinor_3m_W_to_rm_f32"), wb_dispatch_2d(Ns, M));

          [enc setBuffer:bW3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gx length:sizeof(gx) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_batch_gemm_nt_f16"), wb_dispatch_m4(M, 2*Ks, 3U));
          [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bdXrm offset:0 atIndex:1]; [enc setBytes:&bpX length:sizeof(bpX) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_spinor_3m_U_to_rm_f32"), wb_dispatch_2d(Ks, M));

          [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gw length:sizeof(gw) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_m4(2*Ks, 2*Ns, 3U));
          [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bdW offset:0 atIndex:1]; [enc setBytes:&gu length:sizeof(gu) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_wbunpack_3m_UV_cl30_f32"), wb_dispatch_2d(Ns, Ks));
        });
        double ef = max_rel((float*)bYrm.contents, Yrm_ref);
        double ex = max_rel((float*)bdXrm.contents, dXrm_ref);
        double ew = max_rel((float*)bdW.contents, dW_ref);
        bool ok = (ef < 2e-3 && ex < 2e-3 && ew < 2e-3);
        std::printf("  Spinor Bat3M (%3ux%2ux%2u, %s) | fwd=%.2e dX=%.2e dW=%.2e [%s]\n",
                    M, Ns, Ks, ci == 0 ? "unaligned" : "vec4     ", ef, ex, ew, ok ? "PASS" : "FAIL");
        check_gate(ok, "Spinor Bat3M parity failed");

        // B) ZERO-Q_hat Fused 64x64 3M Direct-RM (fwd & dX, NaN-poisoned!)
        std::fill_n((float*)bYrm.contents, 4*M*Ns, std::numeric_limits<float>::quiet_NaN());
        std::fill_n((float*)bdXrm.contents, 4*M*Ks, std::numeric_limits<float>::quiet_NaN());
        ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
          WbGemmParams gf{M, 2*Ns, 2*Ks, 1.0f, 0.0f}, gx{M, 2*Ks, 2*Ns, 1.0f, 0.0f};
          [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bYrm offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_spinor_gemm_fwd_3m_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(M, 2*Ns));
          [enc setBuffer:bW3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bdXrm offset:0 atIndex:2]; [enc setBytes:&gx length:sizeof(gx) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_spinor_gemm_bwd_dX_3m_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(M, 2*Ks));
        });
        ef = max_rel((float*)bYrm.contents, Yrm_ref);
        ex = max_rel((float*)bdXrm.contents, dXrm_ref);
        ok = (ef < 2e-3 && ex < 2e-3);
        std::printf("  Spinor Fus3M (%3ux%2ux%2u, %s) | fwd=%.2e dX=%.2e (ZERO-Q!)  [%s]\n",
                    M, Ns, Ks, ci == 0 ? "unaligned" : "vec4     ", ef, ex, ok ? "PASS" : "FAIL");
        check_gate(ok, "Spinor Fus3M Direct-RM parity failed");
      }

      // Regular Cl(3,0) M_2(C) Batched 3M (2.67x FLOP cut!)
      {
        const uint32_t M = 103, N = 99, K = 19;
        std::vector<float> Af(8*M*K), Bf(8*K*N), dCf(8*M*N);
        std::vector<double> Ad(8*M*K), Bd(8*K*N), dCd(8*M*N);
        for (size_t i = 0; i < Af.size(); ++i)  { Af[i]  = float(rng.uniform(-0.6, 0.6)); Ad[i] = Af[i]; }
        for (size_t i = 0; i < Bf.size(); ++i)  { Bf[i]  = float(rng.uniform(-0.6, 0.6)); Bd[i] = Bf[i]; }
        for (size_t i = 0; i < dCf.size(); ++i) { dCf[i] = float(rng.uniform(-0.6, 0.6)); dCd[i] = dCf[i]; }
        std::vector<double> C_ref(8*M*N), dA_ref(8*M*K), dB_ref(8*K*N);
        wb_cpu::wb_gemm_fwd_cl30_fp64(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
        wb_cpu::wb_gemm_bwd_dA_cl30_fp64(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
        wb_cpu::wb_gemm_bwd_dB_cl30_fp64(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});

        id<MTLBuffer> bA = [ctx.dev newBufferWithBytes:Af.data() length:Af.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [ctx.dev newBufferWithBytes:Bf.data() length:Bf.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdC = [ctx.dev newBufferWithBytes:dCf.data() length:dCf.size()*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU3 = [ctx.dev newBufferWithLength:3*4*M*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV3 = [ctx.dev newBufferWithLength:3*4*K*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW3 = [ctx.dev newBufferWithLength:3*4*M*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ3 = [ctx.dev newBufferWithLength:3*4*std::max({M*N, M*K, K*N})*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC  = [ctx.dev newBufferWithLength:8*M*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdA = [ctx.dev newBufferWithLength:8*M*K*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdB = [ctx.dev newBufferWithLength:8*K*N*4 options:MTLResourceStorageModeShared];
        ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
          uint32_t dA_dim[2]={M,K}, dB_dim[2]={K,N}, dC_dim[2]={M,N};
          [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bU3 offset:0 atIndex:1]; [enc setBytes:dA_dim length:8 atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_wbpack_3m_U_cl30_f32_to_f16"), wb_dispatch_2d(K, M));
          [enc setBuffer:bB offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBytes:dB_dim length:8 atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_wbpack_3m_U_cl30_f32_to_f16"), wb_dispatch_2d(N, K));
          [enc setBuffer:bdC offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBytes:dC_dim length:8 atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_wbpack_3m_W_cl30_f32_to_f16"), wb_dispatch_2d(N, M));

          WbGemmParams gf{2*M, 2*N, 2*K, 1.0f, 0.0f}, uf{M, N, K, 1.0f, 0.0f};
          [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_m4(2*M, 2*N, 3U));
          [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bC offset:0 atIndex:1]; [enc setBytes:&uf length:sizeof(uf) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_wbunpack_3m_W_cl30_f32"), wb_dispatch_2d(N, M));

          WbGemmParams ga{2*M, 2*K, 2*N, 1.0f, 0.0f}, ua{M, K, N, 1.0f, 0.0f};
          [enc setBuffer:bW3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&ga length:sizeof(ga) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_batch_gemm_nt_f16"), wb_dispatch_m4(2*M, 2*K, 3U));
          [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bdA offset:0 atIndex:1]; [enc setBytes:&ua length:sizeof(ua) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_wbunpack_3m_UV_cl30_f32"), wb_dispatch_2d(K, M));

          WbGemmParams gb{2*K, 2*N, 2*M, 1.0f, 0.0f}, ub{K, N, M, 1.0f, 0.0f};
          [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gb length:sizeof(gb) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_m4(2*K, 2*N, 3U));
          [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bdB offset:0 atIndex:1]; [enc setBytes:&ub length:sizeof(ub) atIndex:2];
          dispatch_wb(enc, ctx.pso("wb_wbunpack_3m_UV_cl30_f32"), wb_dispatch_2d(N, K));
        });
        double ef = max_rel((float*)bC.contents, C_ref), ea = max_rel((float*)bdA.contents, dA_ref), eb = max_rel((float*)bdB.contents, dB_ref);
        bool ok = (ef < 2e-3 && ea < 2e-3 && eb < 2e-3);
        std::printf("  Cl(3,0) Bat3M (103x99x19, 2.67x cut) | fwd=%.2e dA=%.2e dB=%.2e [%s]\n\n", ef, ea, eb, ok ? "PASS" : "FAIL");
        check_gate(ok, "Cl(3,0) Bat3M parity failed");
      }
    }

    // ========================================================================
    // [3] Higham (1992) Safety Audit for Spinor 3M FP16 (CirnoMars S^11 x PolarNS5(Cl(3,0)))
    // ========================================================================
    std::printf("[3] Higham (1992) Safety Audit on Metal 4 GPU: Spinor 4M vs Gauss 3M FP16\n");
    {
      const uint32_t BT = 512, Ks = 132, Ns = 132;  // Spinor_D528 width!
      std::vector<float> Wraw(8*Ks*Ns), Wpol(8*Ks*Ns);
      for (float& v : Wraw) v = float(rng.uniform(-1.0, 1.0));
      wb_cpu::wb_spinor_polar_ns5_cl30_f32(Wraw.data(), Wpol.data(), Ks, Ns);
      std::vector<double> Wd(Wpol.begin(), Wpol.end());

      // Realistic CirnoMars S^11 unit-spinor activations
      std::vector<float> Xrm(4*BT*Ks);
      for (uint32_t r = 0; r < BT; ++r) {
        for (uint32_t g = 0; g < Ks / 3; ++g) {
          double sq = 0.0; float tmp[12];
          for (int i = 0; i < 12; ++i) { tmp[i] = float(rng.uniform(-1.0, 1.0)); sq += tmp[i]*tmp[i]; }
          float inv = float(1.0 / std::sqrt(sq));
          for (int i = 0; i < 12; ++i) {
            uint32_t comp = i % 4, k = g * 3 + (i / 4);
            Xrm[size_t(r)*(4*Ks) + comp*Ks + k] = tmp[i] * inv;
          }
        }
      }
      std::vector<double> Xc2(4*BT*Ks), Yc2_ref(4*BT*Ns), Yrm_ref(4*BT*Ns);
      for (uint32_t r = 0; r < BT; ++r) for (uint32_t k = 0; k < Ks; ++k) {
        size_t b = size_t(r)*(4*Ks)+k, pl = size_t(BT)*(2*Ks), idx=(size_t(r)*Ks+k)*2;
        Xc2[idx+0]=Xrm[b+0*Ks]; Xc2[idx+1]=Xrm[b+2*Ks]; Xc2[pl+idx+0]=Xrm[b+1*Ks]; Xc2[pl+idx+1]=Xrm[b+3*Ks];
      }
      wb_cpu::wb_spinor_fwd_cl30_fp64(Xc2.data(), Wd.data(), Yc2_ref.data(), {BT, Ns, Ks, 1.0f, 0.0f});
      for (uint32_t r = 0; r < BT; ++r) for (uint32_t k = 0; k < Ns; ++k) {
        size_t b = size_t(r)*(4*Ns)+k, pl = size_t(BT)*(2*Ns), idx=(size_t(r)*Ns+k)*2;
        Yrm_ref[b+0*Ns]=Yc2_ref[idx+0]; Yrm_ref[b+1*Ns]=Yc2_ref[pl+idx+0]; Yrm_ref[b+2*Ns]=Yc2_ref[idx+1]; Yrm_ref[b+3*Ns]=Yc2_ref[pl+idx+1];
      }

      id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:Xrm.data() length:Xrm.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:Wpol.data() length:Wpol.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bXc2 = [ctx.dev newBufferWithLength:4*BT*Ks*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW4  = [ctx.dev newBufferWithLength:8*Ks*Ns*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bYc2 = [ctx.dev newBufferWithLength:4*BT*Ns*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bU3  = [ctx.dev newBufferWithLength:3*BT*(2*Ks)*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bV3  = [ctx.dev newBufferWithLength:3*(2*Ks)*(2*Ns)*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bY4  = [ctx.dev newBufferWithLength:4*BT*Ns*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bY3  = [ctx.dev newBufferWithLength:4*BT*Ns*4 options:MTLResourceStorageModeShared];
      ctx.run_once(^(id<MTLComputeCommandEncoder> enc) {
        WbBridgeParams bpX{BT, Ks, 4U, 1.0f, 0.0f}, bpY{BT, Ns, 4U, 1.0f, 0.0f};
        uint32_t dw[2]={Ks, Ns}; WbGemmParams g{BT, 2*Ns, 2*Ks, 1.0f, 0.0f};
        // 4M path
        [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bXc2 offset:0 atIndex:1]; [enc setBytes:&bpX length:sizeof(bpX) atIndex:2];
        dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_c2_f16"), wb_dispatch_2d(Ks, BT));
        [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bW4 offset:0 atIndex:1]; [enc setBytes:dw length:8 atIndex:2];
        dispatch_wb(enc, ctx.pso("wb_phi_pack_cl30_f32_to_f16"), wb_dispatch_2d(Ns, Ks));
        [enc setBuffer:bXc2 offset:0 atIndex:0]; [enc setBuffer:bW4 offset:0 atIndex:1]; [enc setBuffer:bYc2 offset:0 atIndex:2]; [enc setBytes:&g length:sizeof(g) atIndex:3];
        dispatch_wb(enc, ctx.pso("wb_gemm_fwd_c_m4_fp16"), wb_dispatch_m4(BT, 2*Ns, 2U));
        [enc setBuffer:bYc2 offset:0 atIndex:0]; [enc setBuffer:bY4 offset:0 atIndex:1]; [enc setBytes:&bpY length:sizeof(bpY) atIndex:2];
        dispatch_wb(enc, ctx.pso("wb_c2_to_spinor_rm_f32"), wb_dispatch_2d(Ns, BT));
        // 3M Fus3M path
        [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bU3 offset:0 atIndex:1]; [enc setBytes:&bpX length:sizeof(bpX) atIndex:2];
        dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_3m_U_f16"), wb_dispatch_2d(Ks, BT));
        [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBytes:dw length:8 atIndex:2];
        dispatch_wb(enc, ctx.pso("wb_phi_pack_3m_cl30_f32_to_f16"), wb_dispatch_2d(Ns, Ks));
        [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bY3 offset:0 atIndex:2]; [enc setBytes:&g length:sizeof(g) atIndex:3];
        dispatch_wb(enc, ctx.pso("wb_spinor_gemm_fwd_3m_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, 2*Ns));
      });
      double e4 = rel_l2((float*)bY4.contents, Yrm_ref), e3 = rel_l2((float*)bY3.contents, Yrm_ref);
      bool ok = (e3 < 1e-3);
      std::printf("  CirnoMars S^11 x PolarNS5(Cl30) | 4M_f16 relL2=%.2e | 3M_f16 relL2=%.2e [%s]\n\n",
                  e4, e3, ok ? "PASS (Safe!)" : "FAIL");
      check_gate(ok, "Spinor 3M Higham S^11 x PolarNS5 audit failed");
    }

    // ========================================================================
    // [4] Apple M5 Pro Metal 4 Benchmarks: Spinor K=4 F+B & Cl(3,0) 3M vs 4M
    // ========================================================================
    std::printf("[4] Apple M5 Pro Metal 4 Benchmarks (Spinor K=4 F+B & Cl(3,0) 3M vs 4M)\n");
    {
      // 4A) CirnoMars Spinor_D528 (BT=4096) & Spinor_D1824 (BT=6144), 8 projs x K=4 ticks!
      struct SpCfg { const char* name; uint32_t BT, D; };
      const SpCfg sp_cfgs[2] = {{"Spinor_D528 ", 4096, 528}, {"Spinor_D1824", 6144, 1824}};
      for (const auto& sc : sp_cfgs) {
        const uint32_t BT = sc.BT, D = sc.D, Ks = D / 4;
        id<MTLBuffer> bX = [ctx.dev newBufferWithLength:size_t(BT)*D*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:size_t(BT)*D*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXh = [ctx.dev newBufferWithLength:size_t(BT)*D*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWh = [ctx.dev newBufferWithLength:size_t(D)*D*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU3 = [ctx.dev newBufferWithLength:3*size_t(BT)*(2*Ks)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW3 = [ctx.dev newBufferWithLength:3*size_t(BT)*(2*Ks)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV3 = [ctx.dev newBufferWithLength:3*size_t(2*Ks)*(2*Ks)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ3 = [ctx.dev newBufferWithLength:3*std::max(size_t(BT)*2*Ks, size_t(2*Ks)*2*Ks)*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdW = [ctx.dev newBufferWithLength:size_t(D)*D*4 options:MTLResourceStorageModeShared];

        // Dense baseline (8 projs x 4 ticks F+B)
        double ms_dense = med_gpu_ms(ctx.q, 2, 5, [&](id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          uint32_t nX = BT * D;
          WbGemmParams gf{BT, D, D, 1.0f, 0.0f}, gb{D, D, BT, 1.0f, 1.0f};
          for (int p = 0; p < 32; ++p) {
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bXh offset:0 atIndex:1]; [enc setBytes:&nX length:4 atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_cast_f32_to_f16"), wb_dispatch_1d(nX));
            [enc setBuffer:bXh offset:0 atIndex:0]; [enc setBuffer:bWh offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_m4(BT, D, 1U));
            [enc setBuffer:bY offset:0 atIndex:0]; [enc setBuffer:bXh offset:0 atIndex:1]; [enc setBytes:&nX length:4 atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_cast_f32_to_f16"), wb_dispatch_1d(nX));
            [enc setBuffer:bXh offset:0 atIndex:0]; [enc setBuffer:bWh offset:0 atIndex:1]; [enc setBuffer:bX offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_batch_gemm_nt_f16"), wb_dispatch_m4(BT, D, 1U));
            [enc setBuffer:bXh offset:0 atIndex:0]; [enc setBuffer:bXh offset:0 atIndex:1]; [enc setBuffer:bdW offset:0 atIndex:2]; [enc setBytes:&gb length:sizeof(gb) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_m4(D, D, 1U));
          }
          [enc endEncoding];
        });

        // Spinor 4M (v0.4)
        double ms_4m = med_gpu_ms(ctx.q, 2, 5, [&](id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          WbBridgeParams bp{BT, Ks, 4U, 1.0f, 0.0f};
          WbGemmParams gf{BT, 2*Ks, 2*Ks, 1.0f, 0.0f}, gw{2*Ks, 2*Ks, BT, 1.0f, 0.0f}, gu{Ks, Ks, BT, 1.0f, 1.0f};
          uint32_t dw[2]={Ks, Ks};
          for (int p = 0; p < 8; ++p) {
            [enc setBuffer:bdW offset:0 atIndex:0]; [enc setBuffer:bWh offset:0 atIndex:1]; [enc setBytes:dw length:8 atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_phi_pack_cl30_f32_to_f16"), wb_dispatch_2d(Ks, Ks));
          }
          for (int p = 0; p < 32; ++p) {
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bXh offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_c2_f16"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bXh offset:0 atIndex:0]; [enc setBuffer:bWh offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_gemm_fwd_c_m4_fp16"), wb_dispatch_m4(BT, 2*Ks, 2U));
            [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bY offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_c2_to_spinor_rm_f32"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bY offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_c2_f16"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bW3 offset:0 atIndex:0]; [enc setBuffer:bWh offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_gemm_bwd_dA_c_m4_fp16"), wb_dispatch_m4(BT, 2*Ks, 2U));
            [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_c2_to_spinor_rm_f32"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bXh offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gw length:sizeof(gw) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_gemm_bwd_dB_c_m4_fp16"), wb_dispatch_m4(2*Ks, 2*Ks, 2U));
            [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bdW offset:0 atIndex:1]; [enc setBytes:&gu length:sizeof(gu) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_wbunpack_cl30_f32"), wb_dispatch_2d(Ks, Ks));
          }
          [enc endEncoding];
        });

        // Spinor Bat3M (Phase 6B: 64x64 batched 3M + 3M->RM bridges)
        double ms_bat3m = med_gpu_ms(ctx.q, 2, 5, [&](id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          WbBridgeParams bp{BT, Ks, 4U, 1.0f, 0.0f};
          WbGemmParams gf{BT, 2*Ks, 2*Ks, 1.0f, 0.0f}, gw{2*Ks, 2*Ks, BT, 1.0f, 0.0f}, gu{Ks, Ks, BT, 1.0f, 1.0f};
          uint32_t dw[2]={Ks, Ks};
          for (int p = 0; p < 8; ++p) {
            [enc setBuffer:bdW offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBytes:dw length:8 atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_phi_pack_3m_cl30_f32_to_f16"), wb_dispatch_2d(Ks, Ks));
          }
          for (int p = 0; p < 32; ++p) {
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bU3 offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_3m_U_f16"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_m4(BT, 2*Ks, 3U));
            [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bY offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_spinor_3m_W_to_rm_f32"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bY offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_3m_W_f16"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bW3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_batch_gemm_nt_f16"), wb_dispatch_m4(BT, 2*Ks, 3U));
            [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bX offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_spinor_3m_U_to_rm_f32"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gw length:sizeof(gw) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_m4(2*Ks, 2*Ks, 3U));
            [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bdW offset:0 atIndex:1]; [enc setBytes:&gu length:sizeof(gu) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_wbunpack_3m_UV_cl30_f32"), wb_dispatch_2d(Ks, Ks));
          }
          [enc endEncoding];
        });

        // Spinor Hyb3M (Phase 6B: ZERO-Q_hat 32x64 Fus3M fwd/dX + Bat3M dW!)
        double ms_3m = med_gpu_ms(ctx.q, 2, 5, [&](id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          WbBridgeParams bp{BT, Ks, 4U, 1.0f, 0.0f};
          WbGemmParams gf{BT, 2*Ks, 2*Ks, 1.0f, 0.0f}, gw{2*Ks, 2*Ks, BT, 1.0f, 0.0f}, gu{Ks, Ks, BT, 1.0f, 1.0f};
          uint32_t dw[2]={Ks, Ks};
          for (int p = 0; p < 8; ++p) {
            [enc setBuffer:bdW offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBytes:dw length:8 atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_phi_pack_3m_cl30_f32_to_f16"), wb_dispatch_2d(Ks, Ks));
          }
          for (int p = 0; p < 32; ++p) {
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bU3 offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_3m_U_f16"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_spinor_gemm_fwd_3m_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, 2*Ks));
            [enc setBuffer:bY offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_spinor_rm_to_3m_W_f16"), wb_dispatch_2d(Ks, BT));
            [enc setBuffer:bW3 offset:0 atIndex:0]; [enc setBuffer:bV3 offset:0 atIndex:1]; [enc setBuffer:bX offset:0 atIndex:2]; [enc setBytes:&gf length:sizeof(gf) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_spinor_gemm_bwd_dX_3m_rm_m4_fp16"), wb_dispatch_minmul_fused_m4(BT, 2*Ks));
            [enc setBuffer:bU3 offset:0 atIndex:0]; [enc setBuffer:bW3 offset:0 atIndex:1]; [enc setBuffer:bQ3 offset:0 atIndex:2]; [enc setBytes:&gw length:sizeof(gw) atIndex:3];
            dispatch_wb(enc, ctx.pso("wb_batch_gemm_tn_f16"), wb_dispatch_m4(2*Ks, 2*Ks, 3U));
            [enc setBuffer:bQ3 offset:0 atIndex:0]; [enc setBuffer:bdW offset:0 atIndex:1]; [enc setBytes:&gu length:sizeof(gu) atIndex:2];
            dispatch_wb(enc, ctx.pso("wb_wbunpack_3m_UV_cl30_f32"), wb_dispatch_2d(Ks, Ks));
          }
          [enc endEncoding];
        });

        double best3m = std::min(ms_bat3m, ms_3m);
        std::printf("  %s (BT=%u) K=4 F+B | Dense=%5.1f | 4M=%5.1f | Bat3M=%5.1f | Hyb3M=%5.1f (%.2fx vs 4M, %.2fx vs Dense)\n",
                    sc.name, BT, ms_dense, ms_4m, ms_bat3m, ms_3m, ms_4m / best3m, ms_dense / best3m);
      }

      // 4B) Cl(3,0) M_2(C) Persistent 1024^3 (4M 2.00x cut vs 3M 2.67x cut!)
      {
        const uint32_t M = 1024, N = 1024, K = 1024;
        id<MTLBuffer> bA = [ctx.dev newBufferWithLength:3*size_t(2*M)*(2*K)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [ctx.dev newBufferWithLength:3*size_t(2*K)*(2*N)*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [ctx.dev newBufferWithLength:3*size_t(2*M)*(2*N)*4 options:MTLResourceStorageModeShared];
        const double eff_flops = 2.0 * 64.0 * double(M) * double(N) * double(K);
        WbGemmParams g{2*M, 2*N, 2*K, 1.0f, 0.0f};
        double ms_4m = med_gpu_ms(ctx.q, 3, 11, [&](id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:bC offset:0 atIndex:2]; [enc setBytes:&g length:sizeof(g) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_gemm_fwd_c_m4_fp16"), wb_dispatch_m4(2*M, 2*N, 2U));
          [enc endEncoding];
        });
        double ms_3m = med_gpu_ms(ctx.q, 3, 11, [&](id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1]; [enc setBuffer:bC offset:0 atIndex:2]; [enc setBytes:&g length:sizeof(g) atIndex:3];
          dispatch_wb(enc, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_m4(2*M, 2*N, 3U));
          [enc endEncoding];
        });
        std::printf("  Cl(3,0) Persist 1024^3 | 4M=%.3f ms (%.2f Eff TF/s) | 3M=%.3f ms (%.2f Eff TF/s, %.2fx!)\n\n",
                    ms_4m, (eff_flops/1e12)/(ms_4m/1e3), ms_3m, (eff_flops/1e12)/(ms_3m/1e3), ms_4m / ms_3m);
      }
    }

    // ========================================================================
    // [5] ARM64 NEON INT8 (vdotq_s32 / SDOT) M=1 Edge-Inference Algebraic GEMV
    // ========================================================================
    std::printf("[5] ARM64 NEON INT8 (SDOT) M=1 Edge-Inference Algebraic GEMV Parity & Latency\n");
    {
      // 5A) Unaligned (Ka=67, Na=71) W8A8 Parity vs FP64 Oracle
      const uint32_t Ka = 67, Na = 71;
      {
        // H
        std::vector<float> x(4*Ka), W(4*Ka*Na), y(4*Na);
        std::vector<double> xd(4*Ka), Wd(4*Ka*Na), yref(4*Na);
        for (size_t i = 0; i < x.size(); ++i) { x[i] = float(rng.uniform(-1, 1)); xd[i] = x[i]; }
        for (size_t i = 0; i < W.size(); ++i) { W[i] = float(rng.uniform(-1, 1)); Wd[i] = W[i]; }
        wb_cpu::wb_gemm_fwd_h_fp64(xd.data(), Wd.data(), yref.data(), {1U, Na, Ka, 1.0f, 0.0f});
        auto Wq = wb_cpu::wb_quantize_w8_h(W.data(), Ka, Na);
        wb_cpu::wb_gemv_w8_h_neon(x.data(), Wq, y.data(), 1.0f, 0.0f);
        double e = rel_l2(y.data(), yref); bool ok = (e < 2.5e-2);
        std::printf("  W8A8 SDOT Parity H         (67x71) | relL2=%.2e [%s]\n", e, ok ? "PASS" : "FAIL");
        check_gate(ok, "NEON W8A8 H GEMV parity failed");
      }
      {
        // Cl(3,0) & R[D4] & Spinor Cl(3,0)->C^2
        std::vector<float> x(8*Ka), W(8*Ka*Na), y(8*Na);
        std::vector<double> xd(8*Ka), Wd(8*Ka*Na), yref(8*Na);
        for (size_t i = 0; i < x.size(); ++i) { x[i] = float(rng.uniform(-1, 1)); xd[i] = x[i]; }
        for (size_t i = 0; i < W.size(); ++i) { W[i] = float(rng.uniform(-1, 1)); Wd[i] = W[i]; }
        wb_cpu::wb_gemm_fwd_cl30_fp64(xd.data(), Wd.data(), yref.data(), {1U, Na, Ka, 1.0f, 0.0f});
        auto Wq_c = wb_cpu::wb_quantize_w8_cl30(W.data(), Ka, Na);
        wb_cpu::wb_gemv_w8_cl30_neon(x.data(), Wq_c, y.data(), 1.0f, 0.0f);
        double ec = rel_l2(y.data(), yref); bool okc = (ec < 2.5e-2);
        std::printf("  W8A8 SDOT Parity Cl(3,0)   (67x71) | relL2=%.2e [%s]\n", ec, okc ? "PASS" : "FAIL");
        check_gate(okc, "NEON W8A8 Cl(3,0) GEMV parity failed");

        wb_cpu::wb_gemm_fwd_d4_fp64(xd.data(), Wd.data(), yref.data(), {1U, Na, Ka, 1.0f, 0.0f});
        auto Wq_d = wb_cpu::wb_quantize_w8_d4(W.data(), Ka, Na);
        wb_cpu::wb_gemv_w8_d4_neon(x.data(), Wq_d, y.data(), 1.0f, 0.0f);
        double ed = rel_l2(y.data(), yref); bool okd = (ed < 2.5e-2);
        std::printf("  W8A8 SDOT Parity R[D4]     (67x71) | relL2=%.2e [%s]\n", ed, okd ? "PASS" : "FAIL");
        check_gate(okd, "NEON W8A8 R[D4] GEMV parity failed");

        std::vector<float> xs(4*Ka), ys(4*Na);
        std::vector<double> xsd(4*Ka), ysref(4*Na);
        for (size_t i = 0; i < xs.size(); ++i) { xs[i] = float(rng.uniform(-1, 1)); xsd[i] = xs[i]; }
        wb_cpu::wb_spinor_fwd_cl30_fp64(xsd.data(), Wd.data(), ysref.data(), {1U, Na, Ka, 1.0f, 0.0f});
        auto Wq_s = wb_cpu::wb_spinor_quantize_w8_cl30(W.data(), Ka, Na);
        wb_cpu::wb_spinor_gemv_w8_cl30_neon(xs.data(), Wq_s, ys.data(), 1.0f, 0.0f);
        double es = rel_l2(ys.data(), ysref); bool oks = (es < 2.5e-2);
        std::printf("  W8A8 SDOT Parity Cl30->C^2 (67x71) | relL2=%.2e [%s]\n\n", es, oks ? "PASS" : "FAIL");
        check_gate(oks, "NEON W8A8 Spinor GEMV parity failed");
      }

      // 5B) M=1 Single-Token Decode Latency & Effective GFLOP/s at D=2688 (L2/SLC Edge Tier!)
      const size_t D = 2688;
      std::printf("  [M=1 Single-Token Decode @ D=%zu (Effective FLOPs = %.2f MFLOPs/proj)]\n",
                  D, 2.0 * double(D) * double(D) / 1e6);
      std::vector<float> xD(D, 0.3f), yD(D, 0.0f), WD(D * D, 0.1f);
      auto qDense = wb_cpu::wb_quantize_dense_w8(WD.data(), D, D);
      auto qSpin  = wb_cpu::wb_spinor_quantize_w8_cl30(WD.data(), D/4, D/4);
      auto qH     = wb_cpu::wb_quantize_w8_h(WD.data(), D/4, D/4);
      auto qCl30  = wb_cpu::wb_quantize_w8_cl30(WD.data(), D/8, D/8);
      auto qD4    = wb_cpu::wb_quantize_w8_d4(WD.data(), D/8, D/8);

      const double flops = 2.0 * double(D) * double(D);
      double us_dense = med_cpu_us(5, 31, [&]() { wb_cpu::wb_gemv_dense_w8_neon(xD.data(), qDense, yD.data()); });
      double us_spin  = med_cpu_us(5, 31, [&]() { wb_cpu::wb_spinor_gemv_w8_cl30_neon(xD.data(), qSpin, yD.data()); });
      double us_h     = med_cpu_us(5, 31, [&]() { wb_cpu::wb_gemv_w8_h_neon(xD.data(), qH, yD.data()); });
      double us_cl30  = med_cpu_us(5, 31, [&]() { wb_cpu::wb_gemv_w8_cl30_neon(xD.data(), qCl30, yD.data()); });
      double us_d4    = med_cpu_us(5, 31, [&]() { wb_cpu::wb_gemv_w8_d4_neon(xD.data(), qD4, yD.data()); });

      auto row = [&](const char* nm, double us, size_t bytes) {
        double eff_gf = (flops / 1e9) / (us / 1e6);
        std::printf("  %-18s | %6.1f us | %6.1f Eff GF/s | %5.2f MB | %5.2fx vs Dense\n",
                    nm, us, eff_gf, double(bytes) / (1024.0 * 1024.0), us_dense / us);
      };
      row("Dense W8A8 SDOT", us_dense, qDense.Wq_T.size() + qDense.sW.size()*4);
      row("Spinor W8A8 (2x)", us_spin, qSpin.weight_bytes());
      row("QuatH  W8A8 (4x)", us_h,    qH.weight_bytes());
      row("Cl(3,0)W8A8 (8x)", us_cl30, qCl30.weight_bytes());
      row("R[D4]  W8A8 (8x)", us_d4,   qD4.weight_bytes());

      // 5C) Full 8-Projection CirnoMars Layer M=1 Decode (Dense 55.2 MB spills L2 vs Alg 6.9-13.8 MB fits in L2!)
      std::printf("\n  [Full 8-Projection Layer M=1 Decode @ D=%zu (L2/SLC Cache-Residency Test!)]\n", D);
      std::vector<wb_cpu::WbQuantMatrixW8> lDense(8, qDense);
      std::vector<wb_cpu::WbQuantAlgW8> lSpin(8, qSpin), lH(8, qH), lCl(8, qCl30), lD4(8, qD4);
      double u8_dense = med_cpu_us(3, 15, [&]() { for (int p = 0; p < 8; ++p) wb_cpu::wb_gemv_dense_w8_neon(xD.data(), lDense[p], yD.data()); });
      double u8_spin  = med_cpu_us(3, 15, [&]() { for (int p = 0; p < 8; ++p) wb_cpu::wb_spinor_gemv_w8_cl30_neon(xD.data(), lSpin[p], yD.data()); });
      double u8_h     = med_cpu_us(3, 15, [&]() { for (int p = 0; p < 8; ++p) wb_cpu::wb_gemv_w8_h_neon(xD.data(), lH[p], yD.data()); });
      double u8_cl    = med_cpu_us(3, 15, [&]() { for (int p = 0; p < 8; ++p) wb_cpu::wb_gemv_w8_cl30_neon(xD.data(), lCl[p], yD.data()); });
      double u8_d4    = med_cpu_us(3, 15, [&]() { for (int p = 0; p < 8; ++p) wb_cpu::wb_gemv_w8_d4_neon(xD.data(), lD4[p], yD.data()); });
      auto row8 = [&](const char* nm, double us, size_t bytes_per_proj) {
        double eff_gf = (8.0 * flops / 1e9) / (us / 1e6);
        std::printf("  %-18s | %6.1f us | %6.1f Eff GF/s | %5.2f MB | %5.2fx vs Dense\n",
                    nm, us, eff_gf, double(8 * bytes_per_proj) / (1024.0 * 1024.0), u8_dense / us);
      };
      row8("Dense  8x W8A8", u8_dense, qDense.Wq_T.size() + qDense.sW.size()*4);
      row8("Spinor 8x (2x wt)", u8_spin, qSpin.weight_bytes());
      row8("QuatH  8x (4x wt)", u8_h,    qH.weight_bytes());
      row8("Cl(3,0)8x (8x wt)", u8_cl,   qCl30.weight_bytes());
      row8("R[D4]  8x (8x wt)", u8_d4,   qD4.weight_bytes());
    }

    std::printf("\n==================================================================================\n");
    if (g_failures == 0) std::printf("  ALL PHASE 6B OPTIMIZATION GATES PASSED (%d checks passed, 0 failures)\n", g_passes);
    else                 std::printf("  FAILED: %d gate failure(s) (%d passed)\n", g_failures, g_passes);
    std::printf("==================================================================================\n");
    return g_failures == 0 ? 0 : 1;
  }
}
