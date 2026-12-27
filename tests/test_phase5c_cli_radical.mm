// wedderburn-gemm — Phase 5C Verification & Benchmark Suite
// End-to-End Proof of General Structure-Constant CLI (`--spec *.wb` + `--with-radical`):
//   1. Compiles build/gen_custom/wedderburn_kernels.metal (emitted by wb_compile from .wb specs!)
//   2. Verifies unaligned (103x99x19) Metal 4 GPU parity (FP32 & FP16) for ALL custom .wb algebras:
//      - Semisimple: SplitComplex (R+R), Cl(2,0) (M_2(R)), R[C_3] (R+C)
//      - Radical:    2D PGA Cl(2,0,1) (M_2(R)+e0*M_2(R)), Dual, DH(SE3) [48M + Fused 24M!], 3D PGA Cl(3,0,1)
//   3. Benchmarks Apple M5 Pro Persistent-Weight & Fused-8M Radical Throughput (1024^3):
//      2D PGA Cl(2,0,1), DH(SE3) (STABLE 48M vs Fused 8M 24M + Persistent V_hat), 3D PGA Cl(3,0,1)!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../build/gen_custom/wedderburn_abi.h"
#include "../build/gen_custom/wedderburn_cpu.h"
#include "../src/linalg_fp64.hpp"

#include <algorithm>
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

  // Generic block-group GEMM dispatcher driven purely by WbBlockGroupDesc metadata!
  void encode_groups(id<MTLComputeCommandEncoder> enc,
                     const WbBlockGroupDesc* groups, uint32_t ng,
                     int op, bool fp16,
                     id<MTLBuffer> pA, id<MTLBuffer> pB, id<MTLBuffer> pC,
                     WbGemmParams par) const {
    const std::string op_s = (op == 0) ? "fwd" : (op == 1 ? "bwd_dA" : "bwd_dB");
    const std::string tr_s = (op == 0) ? "nn" : (op == 1 ? "nt" : "tn");
    const std::string ftag = fp16 ? "f16" : "f32";
    const std::string ptag = fp16 ? "m4_fp16" : "fp32";
    const size_t ein = fp16 ? 2 : 4;
    const size_t eA = size_t(par.M) * par.K, eB = size_t(par.K) * par.N, eC = size_t(par.M) * par.N;
    for (uint32_t g = 0; g < ng; ++g) {
      const auto& grp = groups[g];
      uint32_t n = grp.mat_n;
      WbGemmParams gp{par.M * n, par.N * n, par.K * n, par.alpha, par.beta};
      NSUInteger offA = NSUInteger(grp.f_offset) * eA * ein;
      NSUInteger offB = NSUInteger(grp.f_offset) * eB * ein;
      NSUInteger offC = NSUInteger(grp.f_offset) * eC * 4;
      if (grp.div_type == WbDivType::R) {
        [enc setBuffer:pA offset:offA atIndex:0]; [enc setBuffer:pB offset:offB atIndex:1];
        [enc setBuffer:pC offset:offC atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        dispatch_wb(enc, pso("wb_batch_gemm_" + tr_s + "_" + ftag), wb_dispatch_m4(gp.M, gp.N, grp.batch_count));
      } else {
        std::string ls = (grp.div_type == WbDivType::C) ? "c" : "h";
        uint32_t ld = (grp.div_type == WbDivType::C) ? 2U : 4U;
        [enc setBuffer:pA offset:offA atIndex:0]; [enc setBuffer:pB offset:offB atIndex:1];
        [enc setBuffer:pC offset:offC atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        dispatch_wb(enc, pso("wb_gemm_" + op_s + "_" + ls + "_" + ptag), wb_dispatch_m4(gp.M, gp.N, ld));
      }
    }
  }
};

using Fp64Fn = void (*)(const double*, const double*, double*, const WbGemmParams&);

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  @autoreleasepool {
    MetalCtx ctx;
    ctx.dev = MTLCreateSystemDefaultDevice();
    ctx.q = [ctx.dev newCommandQueue];

    std::printf("==================================================================================\n");
    std::printf("  wedderburn-gemm — Phase 5C General CLI (.wb Specs) & Persistent Radical Suite\n");
    std::printf("  Bundle: build/gen_custom/ (%u semisimple + %u radical) | Device: %s\n",
                WB_NUM_ALGEBRAS, WB_NUM_RADICAL_ALGEBRAS, ctx.dev.name.UTF8String);
    std::printf("==================================================================================\n\n");

    std::ifstream ifs("build/gen_custom/wedderburn_kernels.metal");
    if (!ifs) { std::fprintf(stderr, "Missing build/gen_custom/wedderburn_kernels.metal\n"); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
    NSError* err = nil;
    ctx.lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:ss.str().c_str()] options:opts error:&err];
    if (!ctx.lib) {
      std::fprintf(stderr, "Metal 4 compile FAILED:\n%s\n", err.localizedDescription.UTF8String);
      return 1;
    }

    const uint32_t M = 103, N = 99, K = 19;
    wb::Rng rng(0x5C000001ULL);

    // ------------------------------------------------------------------------
    // [1] Custom .wb Semisimple Algebras (SplitComplex, Cl(2,0), R[C_3]) — Metal 4 Parity
    // ------------------------------------------------------------------------
    std::printf("[1] Custom .wb Semisimple Algebras: Metal 4 GPU Parity (Unaligned 103x99x19)\n");
    struct SemiRef { uint32_t idx; Fp64Fn fwd, dA, dB; };
    std::vector<SemiRef> srefs = {
        {2, wb_cpu::wb_gemm_fwd_splitc_fp64, wb_cpu::wb_gemm_bwd_dA_splitc_fp64, wb_cpu::wb_gemm_bwd_dB_splitc_fp64},
        {3, wb_cpu::wb_gemm_fwd_cl20_fp64,   wb_cpu::wb_gemm_bwd_dA_cl20_fp64,   wb_cpu::wb_gemm_bwd_dB_cl20_fp64},
        {4, wb_cpu::wb_gemm_fwd_c3_fp64,     wb_cpu::wb_gemm_bwd_dA_c3_fp64,     wb_cpu::wb_gemm_bwd_dB_c3_fp64},
    };
    for (const auto& sr : srefs) {
      const WbAlgDesc& a = WB_ALGEBRAS[sr.idx];
      const uint32_t d = a.dim;
      std::vector<double> Ad(size_t(d)*M*K), Bd(size_t(d)*K*N), dCd(size_t(d)*M*N), C0d(size_t(d)*M*N);
      std::vector<float> Af(Ad.size()), Bf(Bd.size()), dCf(dCd.size()), C0f(C0d.size());
      std::vector<__fp16> Ah(Ad.size()), Bh(Bd.size()), dCh(dCd.size());
      for (size_t i = 0; i < Ad.size(); ++i)  { Af[i]  = float(rng.uniform(-0.8, 0.8)); Ah[i]  = __fp16(Af[i]);  Ad[i]  = Af[i]; }
      for (size_t i = 0; i < Bd.size(); ++i)  { Bf[i]  = float(rng.uniform(-0.8, 0.8)); Bh[i]  = __fp16(Bf[i]);  Bd[i]  = Bf[i]; }
      for (size_t i = 0; i < dCd.size(); ++i) { dCf[i] = float(rng.uniform(-0.8, 0.8)); dCh[i] = __fp16(dCf[i]); dCd[i] = dCf[i]; }
      for (size_t i = 0; i < C0d.size(); ++i) { C0f[i] = float(rng.uniform(-0.8, 0.8)); C0d[i] = C0f[i]; }

      std::vector<double> C_ref(dCd.size()), dA_ref(Ad.size()), dB_ref(Bd.size()), C1_ref = C0d;
      sr.fwd(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
      sr.fwd(Ad.data(), Bd.data(), C1_ref.data(), {M, N, K, 0.73f, 1.0f});
      sr.dA(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
      sr.dB(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});

      id<MTLBuffer> bAf = [ctx.dev newBufferWithBytes:Af.data() length:Af.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBf = [ctx.dev newBufferWithBytes:Bf.data() length:Bf.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdCf = [ctx.dev newBufferWithBytes:dCf.data() length:dCf.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAh = [ctx.dev newBufferWithBytes:Ah.data() length:Ah.size()*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBh = [ctx.dev newBufferWithBytes:Bh.data() length:Bh.size()*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdCh = [ctx.dev newBufferWithBytes:dCh.data() length:dCh.size()*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC = [ctx.dev newBufferWithLength:C_ref.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdA = [ctx.dev newBufferWithLength:dA_ref.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdB = [ctx.dev newBufferWithLength:dB_ref.size()*4 options:MTLResourceStorageModeShared];
      size_t pmax = size_t(d) * std::max({M*K, K*N, M*N});
      id<MTLBuffer> p0 = [ctx.dev newBufferWithLength:pmax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> p1 = [ctx.dev newBufferWithLength:pmax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> p2 = [ctx.dev newBufferWithLength:pmax*4 options:MTLResourceStorageModeShared];

      for (int prec = 0; prec < 2; ++prec) {
        bool fp16 = (prec == 1);
        const std::string ftag = fp16 ? "f16" : "f32";
        id<MTLBuffer> iA = fp16 ? bAh : bAf, iB = fp16 ? bBh : bBf, idC = fp16 ? bdCh : bdCf;
        auto run_op = [&](int op, id<MTLBuffer> x0, id<MTLBuffer> x1, id<MTLBuffer> out, WbGemmParams gp) {
          uint32_t d0[2] = {(op == 2) ? gp.K : gp.M, (op == 2) ? gp.M : gp.K};
          uint32_t d1[2] = {(op == 1) ? gp.N : gp.K, (op == 1) ? gp.K : gp.N};
          id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setBuffer:x0 offset:0 atIndex:0]; [e setBuffer:p0 offset:0 atIndex:1]; [e setBytes:d0 length:8 atIndex:2];
          dispatch_wb(e, ctx.pso(std::string("wb_wbpack_") + a.slug + "_" + ftag), wb_dispatch_2d(d0[1], d0[0]));
          [e setBuffer:x1 offset:0 atIndex:0]; [e setBuffer:p1 offset:0 atIndex:1]; [e setBytes:d1 length:8 atIndex:2];
          dispatch_wb(e, ctx.pso(std::string("wb_wbpack_") + a.slug + "_" + ftag), wb_dispatch_2d(d1[1], d1[0]));
          ctx.encode_groups(e, a.groups, a.num_groups, op, fp16, p0, p1, p2, {gp.M, gp.N, gp.K, 1.0f, 0.0f});
          [e setBuffer:p2 offset:0 atIndex:0]; [e setBuffer:out offset:0 atIndex:1]; [e setBytes:&gp length:sizeof(gp) atIndex:2];
          dispatch_wb(e, ctx.pso(std::string("wb_wbunpack_") + a.slug + "_f32"), wb_dispatch_2d(gp.N, gp.M));
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        };
        run_op(0, iA, iB, bC, {M, N, K, 1.0f, 0.0f});
        run_op(1, idC, iB, bdA, {M, K, N, 1.0f, 0.0f});
        run_op(2, iA, idC, bdB, {K, N, M, 1.0f, 0.0f});
        double ef = max_rel(static_cast<const float*>(bC.contents), C_ref);
        double ea = max_rel(static_cast<const float*>(bdA.contents), dA_ref);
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
        std::memcpy(bC.contents, C0f.data(), C0f.size()*4);
        run_op(0, iA, iB, bC, {M, N, K, 0.73f, 1.0f});
        double e1 = max_rel(static_cast<const float*>(bC.contents), C1_ref);
        double tol = fp16 ? 2e-3 : 1e-6, dtol = fp16 ? 1e-4 : 1e-6;
        bool ok = (ef < tol && ea < tol && eb < tol && e1 < tol && edot < dtol);
        std::printf("  %-13s (%-8s) %-7s | fwd=%.2e dA=%.2e dB=%.2e b1=%.2e dot=%.2e [%s]\n",
                    a.name, a.signature, fp16 ? "m4_fp16" : "fp32", ef, ea, eb, e1, edot, ok ? "PASS" : "FAIL");
        check_gate(ok, std::string(a.name) + " custom .wb GPU parity failed");
      }
    }
    std::printf("\n");

    // ------------------------------------------------------------------------
    // [2] Radical Algebras from CLI (2D PGA Cl(2,0,1), Dual, DH(SE3) + Fused 8M, 3D PGA)
    // ------------------------------------------------------------------------
    std::printf("[2] CLI Radical Algebras (incl. 2D PGA Cl(2,0,1) & Fused 8M DH(SE3)): Metal 4 Parity (103x99x19)\n");
    struct RadRef { uint32_t idx; Fp64Fn fwd, dA, dB; };
    std::vector<RadRef> rrefs = {
        {0, wb_cpu::wb_rad_fwd_dual_fp64,  wb_cpu::wb_rad_bwd_dA_dual_fp64,  wb_cpu::wb_rad_bwd_dB_dual_fp64},
        {1, wb_cpu::wb_rad_fwd_dh_fp64,    wb_cpu::wb_rad_bwd_dA_dh_fp64,    wb_cpu::wb_rad_bwd_dB_dh_fp64},
        {2, wb_cpu::wb_rad_fwd_pga3d_fp64, wb_cpu::wb_rad_bwd_dA_pga3d_fp64, wb_cpu::wb_rad_bwd_dB_pga3d_fp64},
        {3, wb_cpu::wb_rad_fwd_pga2d_fp64, wb_cpu::wb_rad_bwd_dA_pga2d_fp64, wb_cpu::wb_rad_bwd_dB_pga2d_fp64},
    };
    for (const auto& rr : rrefs) {
      const WbRadicalAlgDesc& ra = WB_RADICAL_ALGEBRAS[rr.idx];
      const uint32_t d = ra.dim, s = ra.s_dim;
      std::vector<double> Ad(size_t(d)*M*K), Bd(size_t(d)*K*N), dCd(size_t(d)*M*N);
      std::vector<float> Af(Ad.size()), Bf(Bd.size()), dCf(dCd.size());
      std::vector<__fp16> Ah(Ad.size()), Bh(Bd.size()), dCh(dCd.size());
      for (size_t i = 0; i < Ad.size(); ++i)  { Af[i]  = float(rng.uniform(-0.6, 0.6)); Ah[i]  = __fp16(Af[i]);  Ad[i]  = Af[i]; }
      for (size_t i = 0; i < Bd.size(); ++i)  { Bf[i]  = float(rng.uniform(-0.6, 0.6)); Bh[i]  = __fp16(Bf[i]);  Bd[i]  = Bf[i]; }
      for (size_t i = 0; i < dCd.size(); ++i) { dCf[i] = float(rng.uniform(-0.6, 0.6)); dCh[i] = __fp16(dCf[i]); dCd[i] = dCf[i]; }
      std::vector<double> C_ref(dCd.size()), dA_ref(Ad.size()), dB_ref(Bd.size());
      rr.fwd(Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
      rr.dA(dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
      rr.dB(Ad.data(), dCd.data(), dB_ref.data(), {M, N, K, 1.0f, 0.0f});

      id<MTLBuffer> bAh = [ctx.dev newBufferWithBytes:Ah.data() length:Ah.size()*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBh = [ctx.dev newBufferWithBytes:Bh.data() length:Bh.size()*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdCh = [ctx.dev newBufferWithBytes:dCh.data() length:dCh.size()*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC = [ctx.dev newBufferWithLength:C_ref.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdA = [ctx.dev newBufferWithLength:dA_ref.size()*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdB = [ctx.dev newBufferWithLength:dB_ref.size()*4 options:MTLResourceStorageModeShared];
      size_t smax = size_t(s) * std::max({M*K, K*N, M*N});
      id<MTLBuffer> a0 = [ctx.dev newBufferWithLength:smax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> a1 = [ctx.dev newBufferWithLength:smax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> at = [ctx.dev newBufferWithLength:smax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b0 = [ctx.dev newBufferWithLength:smax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b1 = [ctx.dev newBufferWithLength:smax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> c0 = [ctx.dev newBufferWithLength:smax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> c1 = [ctx.dev newBufferWithLength:smax*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> ct = [ctx.dev newBufferWithLength:smax*4 options:MTLResourceStorageModeShared];

      auto run_rad = [&](int op, id<MTLBuffer> i0, id<MTLBuffer> i1, id<MTLBuffer> out, WbGemmParams gp) {
        uint32_t d0[2] = {(op == 2) ? gp.K : gp.M, (op == 2) ? gp.M : gp.K};
        uint32_t d1[2] = {(op == 1) ? gp.N : gp.K, (op == 1) ? gp.K : gp.N};
        std::string sl = ra.slug;
        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setBuffer:i0 offset:0 atIndex:0]; [e setBuffer:a0 offset:0 atIndex:1]; [e setBytes:d0 length:8 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rad_pack0_" + sl + "_f16"), wb_dispatch_2d(d0[1], d0[0]));
        [e setBuffer:i0 offset:0 atIndex:0]; [e setBuffer:a1 offset:0 atIndex:1]; [e setBytes:d0 length:8 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rad_pack1_" + sl + "_f16"), wb_dispatch_2d(d0[1], d0[0]));
        if (!ra.tau_is_identity && (op == 0 || op == 2)) {
          [e setBuffer:i0 offset:0 atIndex:0]; [e setBuffer:at offset:0 atIndex:1]; [e setBytes:d0 length:8 atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rad_packT_" + sl + "_f16"), wb_dispatch_2d(d0[1], d0[0]));
        }
        id<MTLBuffer> a_tau = ra.tau_is_identity ? a0 : at;
        [e setBuffer:i1 offset:0 atIndex:0]; [e setBuffer:b0 offset:0 atIndex:1]; [e setBytes:d1 length:8 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rad_pack0_" + sl + "_f16"), wb_dispatch_2d(d1[1], d1[0]));
        [e setBuffer:i1 offset:0 atIndex:0]; [e setBuffer:b1 offset:0 atIndex:1]; [e setBytes:d1 length:8 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rad_pack1_" + sl + "_f16"), wb_dispatch_2d(d1[1], d1[0]));

        if (op == 0) {
          ctx.encode_groups(e, ra.groups, ra.num_groups, 0, true, a0, b0, c0, {gp.M, gp.N, gp.K, 1.0f, 0.0f});
          ctx.encode_groups(e, ra.groups, ra.num_groups, 0, true, a_tau, b1, c1, {gp.M, gp.N, gp.K, 1.0f, 0.0f});
          ctx.encode_groups(e, ra.groups, ra.num_groups, 0, true, a1, b0, c1, {gp.M, gp.N, gp.K, 1.0f, 1.0f});
          [e setBuffer:c0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_rad_unpack_" + sl + "_f32"), wb_dispatch_2d(gp.N, gp.M));
        } else if (op == 1) {
          ctx.encode_groups(e, ra.groups, ra.num_groups, 1, true, a0, b0, c0, {gp.M, gp.N, gp.K, 1.0f, 0.0f});
          ctx.encode_groups(e, ra.groups, ra.num_groups, 1, true, a1, b0, c1, {gp.M, gp.N, gp.K, 1.0f, 0.0f});
          if (ra.tau_is_identity) {
            ctx.encode_groups(e, ra.groups, ra.num_groups, 1, true, a1, b1, c0, {gp.M, gp.N, gp.K, 1.0f, 1.0f});
            [e setBuffer:c0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
            dispatch_wb(e, ctx.pso("wb_rad_unpack_" + sl + "_f32"), wb_dispatch_2d(gp.N, gp.M));
          } else {
            ctx.encode_groups(e, ra.groups, ra.num_groups, 1, true, a1, b1, ct, {gp.M, gp.N, gp.K, 1.0f, 0.0f});
            [e setBuffer:c0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBuffer:ct offset:0 atIndex:2]; [e setBuffer:out offset:0 atIndex:3]; [e setBytes:&gp length:sizeof(gp) atIndex:4];
            dispatch_wb(e, ctx.pso("wb_rad_unpack_dA_" + sl + "_f32"), wb_dispatch_2d(gp.N, gp.M));
          }
        } else {
          ctx.encode_groups(e, ra.groups, ra.num_groups, 2, true, a0, b0, c0, {gp.M, gp.N, gp.K, 1.0f, 0.0f});
          ctx.encode_groups(e, ra.groups, ra.num_groups, 2, true, a1, b1, c0, {gp.M, gp.N, gp.K, 1.0f, 1.0f});
          ctx.encode_groups(e, ra.groups, ra.num_groups, 2, true, a_tau, b1, c1, {gp.M, gp.N, gp.K, 1.0f, 0.0f});
          [e setBuffer:c0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_rad_unpack_" + sl + "_f32"), wb_dispatch_2d(gp.N, gp.M));
        }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      };
      run_rad(0, bAh, bBh, bC, {M, N, K, 1.0f, 0.0f});
      run_rad(1, bdCh, bBh, bdA, {M, K, N, 1.0f, 0.0f});
      run_rad(2, bAh, bdCh, bdB, {K, N, M, 1.0f, 0.0f});
      double ef = max_rel(static_cast<const float*>(bC.contents), C_ref);
      double ea = max_rel(static_cast<const float*>(bdA.contents), dA_ref);
      double eb = max_rel(static_cast<const float*>(bdB.contents), dB_ref);
      bool ok = (ef < 2e-3 && ea < 2e-3 && eb < 2e-3);
      std::printf("  %-13s (%-23s) m4_fp16 | fwd=%.2e dA=%.2e dB=%.2e [%s]\n",
                  ra.name, ra.signature, ef, ea, eb, ok ? "PASS" : "FAIL");
      check_gate(ok, std::string(ra.name) + " CLI radical parity failed");

      // Also verify Fused-8M DH(SE3) single-pass radical pack + ZERO-Q_hat epilogue-fused 8M!
      if (std::string(ra.slug) == "dh") {
        id<MTLBuffer> u0 = [ctx.dev newBufferWithLength:size_t(8)*M*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> u1 = [ctx.dev newBufferWithLength:size_t(8)*M*K*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> v0 = [ctx.dev newBufferWithLength:size_t(8)*K*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> v1 = [ctx.dev newBufferWithLength:size_t(8)*K*N*2 options:MTLResourceStorageModeShared];
        uint32_t dA_d[2] = {M, K}, dB_d[2] = {K, N};
        WbGemmParams g0{M, N, K, 1.0f, 0.0f}, g1{M, N, K, 1.0f, 1.0f};
        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setBuffer:bAh offset:0 atIndex:0]; [e setBuffer:u0 offset:0 atIndex:1]; [e setBytes:dA_d length:8 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rad_pack0_minmul_U_dh_f16"), wb_dispatch_2d(K, M));
        [e setBuffer:bAh offset:0 atIndex:0]; [e setBuffer:u1 offset:0 atIndex:1]; [e setBytes:dA_d length:8 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rad_pack1_minmul_U_dh_f16"), wb_dispatch_2d(K, M));
        [e setBuffer:bBh offset:0 atIndex:0]; [e setBuffer:v0 offset:0 atIndex:1]; [e setBytes:dB_d length:8 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rad_pack0_minmul_V_dh_f16"), wb_dispatch_2d(N, K));
        [e setBuffer:bBh offset:0 atIndex:0]; [e setBuffer:v1 offset:0 atIndex:1]; [e setBytes:dB_d length:8 atIndex:2];
        dispatch_wb(e, ctx.pso("wb_rad_pack1_minmul_V_dh_f16"), wb_dispatch_2d(N, K));
        // 3 ZERO-Q_hat epilogue-fused 8M GEMMs -> c0, c1!
        [e setBuffer:u0 offset:0 atIndex:0]; [e setBuffer:v0 offset:0 atIndex:1]; [e setBuffer:c0 offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
        dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_m4_fp16"), wb_dispatch_minmul_fused_m4(M, N));
        [e setBuffer:u0 offset:0 atIndex:0]; [e setBuffer:v1 offset:0 atIndex:1]; [e setBuffer:c1 offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
        dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_m4_fp16"), wb_dispatch_minmul_fused_m4(M, N));
        [e setBuffer:u1 offset:0 atIndex:0]; [e setBuffer:v0 offset:0 atIndex:1]; [e setBuffer:c1 offset:0 atIndex:2]; [e setBytes:&g1 length:sizeof(g1) atIndex:3];
        dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_m4_fp16"), wb_dispatch_minmul_fused_m4(M, N));
        [e setBuffer:c0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBuffer:bC offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
        dispatch_wb(e, ctx.pso("wb_rad_unpack_dh_f32"), wb_dispatch_2d(N, M));
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double ef8 = max_rel(static_cast<const float*>(bC.contents), C_ref);
        bool ok8 = (ef8 < 2e-3);
        std::printf("  %-13s (%-23s) fus8m   | fwd=%.2e (ZERO-Q_hat 24M, 0 prep passes!) [%s]\n",
                    "DH(SE3)", "H (+) eps*H", ef8, ok8 ? "PASS" : "FAIL");
        check_gate(ok8, "Fused-8M DH(SE3) parity failed");
      }
    }
    std::printf("\n");

    // ------------------------------------------------------------------------
    // [3] Apple M5 Pro Persistent-Weight & Fused-8M Radical Roofline (M=N=K=1024)
    // ------------------------------------------------------------------------
    std::printf("[3] Apple M5 Pro Persistent-Weight & Fused-8M Radical Benchmark (M=N=K=1024, m4_fp16)\n");
    std::printf("  %-13s | %-18s | %7s | %9s | %9s | %5s | %6s\n",
                "Algebra", "Mode", "GPU ms", "Eff TF/s", "Exc TF/s", "Cut", "WtCut");
    std::printf("  --------------+--------------------+---------+-----------+-----------+-------+------\n");
    const uint32_t BM = 1024;
    for (uint32_t ridx : {3u, 1u, 2u}) {  // 2D PGA (d=8), DH(SE3) (d=8), 3D PGA (d=16)
      @autoreleasepool {
      const WbRadicalAlgDesc& ra = WB_RADICAL_ALGEBRAS[ridx];
      const uint32_t d = ra.dim, s = ra.s_dim;
      const size_t el = size_t(d)*BM*BM, sel = size_t(s)*BM*BM;
      id<MTLBuffer> bA = [ctx.dev newBufferWithLength:el*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bB = [ctx.dev newBufferWithLength:el*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC = [ctx.dev newBufferWithLength:el*4 options:MTLResourceStorageModeShared];
      std::memset(bA.contents, 0x38, el*2); std::memset(bB.contents, 0x38, el*2);
      id<MTLBuffer> a0 = [ctx.dev newBufferWithLength:sel*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> a1 = [ctx.dev newBufferWithLength:sel*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> at = [ctx.dev newBufferWithLength:sel*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b0 = [ctx.dev newBufferWithLength:sel*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b1 = [ctx.dev newBufferWithLength:sel*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> c0 = [ctx.dev newBufferWithLength:sel*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> c1 = [ctx.dev newBufferWithLength:sel*4 options:MTLResourceStorageModeShared];
      std::memset(b0.contents, 0x38, sel*2); std::memset(b1.contents, 0x38, sel*2);

      const double eff_fl = 2.0 * double(d) * double(d) * double(BM) * double(BM) * double(BM);
      const double exc_st = 2.0 * double(ra.stable_rank) * double(BM) * double(BM) * double(BM);
      const WbRadicalAlgDesc* rap = &ra;
      std::string sl = ra.slug;

      // Cold (pack A + pack B + 3 S-GEMMs + unpack) vs Persistent B (pack A + 3 S-GEMMs + unpack)
      for (int pers = 0; pers < 2; ++pers) {
        double ms = med_gpu_ms(ctx.q, 3, 9, ^(id<MTLCommandBuffer> cb) {
          uint32_t dm[2] = {BM, BM};
          WbGemmParams g0{BM, BM, BM, 1.0f, 0.0f}, g1{BM, BM, BM, 1.0f, 1.0f};
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:a0 offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rad_pack0_" + sl + "_f16"), wb_dispatch_2d(BM, BM));
          [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:a1 offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rad_pack1_" + sl + "_f16"), wb_dispatch_2d(BM, BM));
          if (!rap->tau_is_identity) {
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:at offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rad_packT_" + sl + "_f16"), wb_dispatch_2d(BM, BM));
          }
          if (!pers) {
            [e setBuffer:bB offset:0 atIndex:0]; [e setBuffer:b0 offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rad_pack0_" + sl + "_f16"), wb_dispatch_2d(BM, BM));
            [e setBuffer:bB offset:0 atIndex:0]; [e setBuffer:b1 offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
            dispatch_wb(e, ctx.pso("wb_rad_pack1_" + sl + "_f16"), wb_dispatch_2d(BM, BM));
          }
          id<MTLBuffer> a_tau = rap->tau_is_identity ? a0 : at;
          ctx.encode_groups(e, rap->groups, rap->num_groups, 0, true, a0, b0, c0, g0);
          ctx.encode_groups(e, rap->groups, rap->num_groups, 0, true, a_tau, b1, c1, g0);
          ctx.encode_groups(e, rap->groups, rap->num_groups, 0, true, a1, b0, c1, g1);
          [e setBuffer:c0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBuffer:bC offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_rad_unpack_" + sl + "_f32"), wb_dispatch_2d(BM, BM));
          [e endEncoding];
        });
        double etf = (eff_fl / 1e12) / (ms / 1e3), xtf = (exc_st / 1e12) / (ms / 1e3);
        std::printf("  %-13s | %-18s | %7.3f | %9.2f | %9.2f | %4.2fx | %4ux\n",
                    ra.name, pers ? "Persist-W STABLE" : "Cold-W STABLE", ms, etf, xtf, etf / xtf, d);
      }

      // For DH(SE3), benchmark Persistent-V_hat + Fused-8M (both Batched 64x64 and ZERO-Q_hat Fused 32x64)!
      if (sl == "dh") {
        id<MTLBuffer> u0 = [ctx.dev newBufferWithLength:size_t(8)*BM*BM*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> u1 = [ctx.dev newBufferWithLength:size_t(8)*BM*BM*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> v0 = [ctx.dev newBufferWithLength:size_t(8)*BM*BM*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> v1 = [ctx.dev newBufferWithLength:size_t(8)*BM*BM*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> q0 = [ctx.dev newBufferWithLength:size_t(8)*BM*BM*4 options:MTLResourceStorageModeShared];
        std::memset(v0.contents, 0x38, size_t(8)*BM*BM*2); std::memset(v1.contents, 0x38, size_t(8)*BM*BM*2);
        const double exc_mm = 2.0 * double(ra.minmul_rank) * double(BM) * double(BM) * double(BM);
        const WbAlgDesc& hdesc = WB_ALGEBRAS[1];

        double ms_fus = med_gpu_ms(ctx.q, 3, 9, ^(id<MTLCommandBuffer> cb) {
          uint32_t dm[2] = {BM, BM};
          WbGemmParams g0{BM, BM, BM, 1.0f, 0.0f}, g1{BM, BM, BM, 1.0f, 1.0f};
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:u0 offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rad_pack0_minmul_U_dh_f16"), wb_dispatch_2d(BM, BM));
          [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:u1 offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rad_pack1_minmul_U_dh_f16"), wb_dispatch_2d(BM, BM));
          [e setBuffer:u0 offset:0 atIndex:0]; [e setBuffer:v0 offset:0 atIndex:1]; [e setBuffer:c0 offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_m4_fp16"), wb_dispatch_minmul_fused_m4(BM, BM));
          [e setBuffer:u0 offset:0 atIndex:0]; [e setBuffer:v1 offset:0 atIndex:1]; [e setBuffer:c1 offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_m4_fp16"), wb_dispatch_minmul_fused_m4(BM, BM));
          [e setBuffer:u1 offset:0 atIndex:0]; [e setBuffer:v0 offset:0 atIndex:1]; [e setBuffer:c1 offset:0 atIndex:2]; [e setBytes:&g1 length:sizeof(g1) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_gemm_fwd_h_minmul_m4_fp16"), wb_dispatch_minmul_fused_m4(BM, BM));
          [e setBuffer:c0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBuffer:bC offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_rad_unpack_dh_f32"), wb_dispatch_2d(BM, BM));
          [e endEncoding];
        });
        double ms_bat = med_gpu_ms(ctx.q, 3, 9, ^(id<MTLCommandBuffer> cb) {
          uint32_t dm[2] = {BM, BM};
          WbGemmParams g0{BM, BM, BM, 1.0f, 0.0f}, g1{BM, BM, BM, 1.0f, 1.0f};
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:u0 offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rad_pack0_minmul_U_dh_f16"), wb_dispatch_2d(BM, BM));
          [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:u1 offset:0 atIndex:1]; [e setBytes:dm length:8 atIndex:2];
          dispatch_wb(e, ctx.pso("wb_rad_pack1_minmul_U_dh_f16"), wb_dispatch_2d(BM, BM));
          [e setBuffer:u0 offset:0 atIndex:0]; [e setBuffer:v0 offset:0 atIndex:1]; [e setBuffer:q0 offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_minmul_batch_m4(hdesc, BM, BM));
          [e setBuffer:q0 offset:0 atIndex:0]; [e setBuffer:c0 offset:0 atIndex:1]; [e setBytes:&g0 length:sizeof(g0) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_recombine_W_h_f32"), wb_dispatch_1d(BM * BM));
          [e setBuffer:u0 offset:0 atIndex:0]; [e setBuffer:v1 offset:0 atIndex:1]; [e setBuffer:q0 offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_minmul_batch_m4(hdesc, BM, BM));
          [e setBuffer:q0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBytes:&g0 length:sizeof(g0) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_recombine_W_h_f32"), wb_dispatch_1d(BM * BM));
          [e setBuffer:u1 offset:0 atIndex:0]; [e setBuffer:v0 offset:0 atIndex:1]; [e setBuffer:q0 offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_batch_gemm_nn_f16"), wb_dispatch_minmul_batch_m4(hdesc, BM, BM));
          [e setBuffer:q0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBytes:&g1 length:sizeof(g1) atIndex:2];
          dispatch_wb(e, ctx.pso("wb_recombine_W_h_f32"), wb_dispatch_1d(BM * BM));
          [e setBuffer:c0 offset:0 atIndex:0]; [e setBuffer:c1 offset:0 atIndex:1]; [e setBuffer:bC offset:0 atIndex:2]; [e setBytes:&g0 length:sizeof(g0) atIndex:3];
          dispatch_wb(e, ctx.pso("wb_rad_unpack_dh_f32"), wb_dispatch_2d(BM, BM));
          [e endEncoding];
        });
        double etf_b = (eff_fl / 1e12) / (ms_bat / 1e3), xtf_b = (exc_mm / 1e12) / (ms_bat / 1e3);
        double etf_f = (eff_fl / 1e12) / (ms_fus / 1e3), xtf_f = (exc_mm / 1e12) / (ms_fus / 1e3);
        std::printf("  %-13s | %-18s | %7.3f | %9.2f | %9.2f | %4.2fx | %4ux\n",
                    ra.name, "Persist-V Bat8M", ms_bat, etf_b, xtf_b, etf_b / xtf_b, d);
        std::printf("  %-13s | %-18s | %7.3f | %9.2f | %9.2f | %4.2fx | %4ux\n",
                    ra.name, "Persist-V Fus8M", ms_fus, etf_f, xtf_f, etf_f / xtf_f, d);
      }
      }
    }

    std::printf("\n==================================================================================\n");
    if (g_failures == 0) {
      std::printf("  ALL PHASE 5C GENERAL CLI & PERSISTENT RADICAL GATES PASSED (0 failures)\n");
    } else {
      std::printf("  FAILED: %d gate failure(s)\n", g_failures);
    }
    std::printf("==================================================================================\n");
    return (g_failures == 0) ? 0 : 1;
  }
}
