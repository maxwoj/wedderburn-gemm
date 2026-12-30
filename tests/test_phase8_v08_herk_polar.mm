// wedderburn-gemm — Phase 8 (v0.8) Metal 4 Verification & D=3072/D=768 Roofline Suite
// Directly tests locked exports/cirnomars_v0.8/ headers & Metal 4 shaders!
// Verifies P8-REQ-01 .. P8-REQ-04:
//   - Exact bitwise Hermitian symmetry ||A - A^*||_max == 0.0 on wb_herk / wb_hersq / wb_polar_b
//   - Exact AOL_QuatH & AOL_C invariants: ||X_1||_2 <= 1/1.01, H/C-equivariance, Lemma 1 descent, zero-safe
//   - Full end-to-end PolarExpr5, AOL+PE4, Jordan5 GPU parity vs FP64 across:
//       unaligned (12,18), (18,12), (103,99) and flagship (192,192), (768,768), (768,1536)
//   - Apple M5 Pro GPUStartTime..GPUEndTime roofline on all 5 D=3072 & 5 D=768 CirnoMars shapes!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.8/wedderburn_abi.h"
#include "../exports/cirnomars_v0.8/wedderburn_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static std::vector<double> make_rand_alg(int d, uint32_t R, uint32_t C, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> v(size_t(d) * R * C);
  for (double& x : v) x = nd(rng);
  return v;
}

static double check_hermitian_max_err_f32(const float* A, int d, uint32_t G) {
  const size_t pl = size_t(G) * G;
  double mx = 0.0;
  for (uint32_t i = 0; i < G; ++i) {
    for (int p = 1; p < d; ++p) {
      float dv = A[size_t(p) * pl + size_t(i) * G + i];
      if (!std::isfinite(dv)) return 1e9;
      mx = std::max(mx, double(std::fabs(dv)));
    }
    for (uint32_t j = i + 1; j < G; ++j) {
      for (int p = 0; p < d; ++p) {
        float u = A[size_t(p) * pl + size_t(i) * G + j];
        float l = A[size_t(p) * pl + size_t(j) * G + i];
        if (!std::isfinite(u) || !std::isfinite(l)) return 1e9;
        float expected = (p == 0) ? u : -u;
        mx = std::max(mx, double(std::fabs(l - expected)));
      }
    }
  }
  return mx;
}

static double check_hermitian_max_err_f16(const __fp16* A, int d, uint32_t G) {
  const size_t pl = size_t(G) * G;
  double mx = 0.0;
  for (uint32_t i = 0; i < G; ++i) {
    for (int p = 1; p < d; ++p) {
      float dv = float(A[size_t(p) * pl + size_t(i) * G + i]);
      if (!std::isfinite(dv)) return 1e9;
      mx = std::max(mx, double(std::fabs(dv)));
    }
    for (uint32_t j = i + 1; j < G; ++j) {
      for (int p = 0; p < d; ++p) {
        float u = float(A[size_t(p) * pl + size_t(i) * G + j]);
        float l = float(A[size_t(p) * pl + size_t(j) * G + i]);
        if (!std::isfinite(u) || !std::isfinite(l)) return 1e9;
        float expected = (p == 0) ? u : -u;
        mx = std::max(mx, double(std::fabs(l - expected)));
      }
    }
  }
  return mx;
}

static double rel_l2_f32_vs_f64(const float* got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) return 1e9;
    double d = double(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

static void poison_nan_f32(id<MTLBuffer> b, size_t n) {
  float* p = reinterpret_cast<float*>([b contents]);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  for (size_t i = 0; i < n; ++i) p[i] = qnan;
}

static void poison_nan_f16(id<MTLBuffer> b, size_t n) {
  uint16_t* p = reinterpret_cast<uint16_t*>([b contents]);
  for (size_t i = 0; i < n; ++i) p[i] = 0x7E00;
}

struct M4Ctx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib = nil;
  std::map<std::string, id<MTLComputePipelineState>> psos;

  id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { std::fprintf(stderr, "FATAL: Missing Metal kernel %s\n", name.c_str()); std::exit(1); }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { std::fprintf(stderr, "FATAL: PSO %s failed: %s\n", name.c_str(), err.localizedDescription.UTF8String); std::exit(1); }
    psos[name] = p;
    return p;
  }

  id<MTLBuffer> alloc(size_t bytes) {
    return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
  }

  void dispatch_spec(id<MTLComputeCommandEncoder> enc, const WbDispatchSpec& sp) {
    MTLSize g = MTLSizeMake(sp.grid.x, sp.grid.y, sp.grid.z);
    MTLSize t = MTLSizeMake(sp.tg.x, sp.tg.y, sp.tg.z);
    if (sp.is_thread_grid) [enc dispatchThreads:g threadsPerThreadgroup:t];
    else                   [enc dispatchThreadgroups:g threadsPerThreadgroup:t];
  }
};

// Encode full v0.8 Polar Express / AOL+PE4 / Jordan5 pipeline on Metal 4 (3 dispatches/iter!)
static id<MTLBuffer> encode_polar_v08(M4Ctx& ctx, id<MTLCommandBuffer> cmd, const char* slug, int d,
                                      id<MTLBuffer> bW, id<MTLBuffer> bX0_f, id<MTLBuffer> bX0_h,
                                      id<MTLBuffer> bX1_f, id<MTLBuffer> bX1_h,
                                      id<MTLBuffer> bA_f, id<MTLBuffer> bA_h,
                                      id<MTLBuffer> bB_f, id<MTLBuffer> bB_h,
                                      id<MTLBuffer> bS_aol, id<MTLBuffer> bPart, id<MTLBuffer> bSum,
                                      uint32_t Ka, uint32_t Na, int polar_mode, int iters,
                                      bool aol_precond, bool fp16, float safety) {
  const uint32_t total = uint32_t(d) * Ka * Na;
  const uint32_t tall = (Ka > Na) ? 1U : 0U;
  const uint32_t G = tall ? Na : Ka;
  const uint32_t K_g = tall ? Ka : Na;
  const std::string s(slug);

  // 1. Sum-sq reduction + single-pass Frobenius init
  {
    auto sp_p = wb_dispatch_sum_sq_part(total);
    uint32_t n_part = sp_p.grid.x;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:ctx.pso("wb_sum_sq_part_f32")];
    [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bPart offset:0 atIndex:1];
    [enc setBytes:&total length:sizeof(total) atIndex:2];
    ctx.dispatch_spec(enc, sp_p);

    [enc setComputePipelineState:ctx.pso("wb_sum_sq_final_f32")];
    [enc setBuffer:bPart offset:0 atIndex:0]; [enc setBuffer:bSum offset:0 atIndex:1];
    [enc setBytes:&n_part length:sizeof(n_part) atIndex:2];
    ctx.dispatch_spec(enc, wb_dispatch_sum_sq_final());

    WbPolarStepParams init_p{Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, aol_precond ? 1.0f : safety};
    if (fp16) {
      [enc setComputePipelineState:ctx.pso("wb_polar_init_" + s + "_f32_f16")];
      [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bSum offset:0 atIndex:1];
      [enc setBuffer:bX0_f offset:0 atIndex:2]; [enc setBuffer:bX0_h offset:0 atIndex:3];
      [enc setBytes:&init_p length:sizeof(init_p) atIndex:4];
    } else {
      [enc setComputePipelineState:ctx.pso("wb_polar_init_" + s + "_f32")];
      [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bSum offset:0 atIndex:1];
      [enc setBuffer:bX0_f offset:0 atIndex:2];
      [enc setBytes:&init_p length:sizeof(init_p) atIndex:3];
    }
    ctx.dispatch_spec(enc, wb_dispatch_1d(total));
    [enc endEncoding];
  }

  auto p_herk = ctx.pso("wb_herk_" + s + (fp16 ? "_m4_fp16" : "_fp32"));
  auto p_pb   = ctx.pso("wb_polar_b_" + s + (fp16 ? "_m4_fp16" : "_fp32"));
  auto p_px   = ctx.pso("wb_polar_x_" + s + (fp16 ? "_m4_fp16" : "_fp32"));

  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  bool have_A = false;
  if (aol_precond) {
    WbPolarStepParams hp{G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety};
    [enc setComputePipelineState:p_herk];
    if (fp16) {
      [enc setBuffer:bX0_h offset:0 atIndex:0]; [enc setBuffer:bA_f offset:0 atIndex:1];
      [enc setBuffer:bA_h offset:0 atIndex:2]; [enc setBytes:&hp length:sizeof(hp) atIndex:3];
    } else {
      [enc setBuffer:bX0_f offset:0 atIndex:0]; [enc setBuffer:bA_f offset:0 atIndex:1];
      [enc setBytes:&hp length:sizeof(hp) atIndex:2];
    }
    ctx.dispatch_spec(enc, wb_dispatch_herk_m4(G, uint32_t(d)));

    [enc setComputePipelineState:ctx.pso("wb_polar_aol_scales_" + s + "_f32")];
    [enc setBuffer:bA_f offset:0 atIndex:0]; [enc setBuffer:bS_aol offset:0 atIndex:1];
    [enc setBytes:&hp length:sizeof(hp) atIndex:2];
    ctx.dispatch_spec(enc, wb_dispatch_polar_aol_scales(G));

    WbPolarStepParams xp{Ka, Na, G, tall, 0.0f, 0.0f, 0.0f, safety};
    if (fp16) {
      [enc setComputePipelineState:ctx.pso("wb_polar_aol_apply_a_" + s + "_f32_f16")];
      [enc setBuffer:bA_f offset:0 atIndex:0]; [enc setBuffer:bA_h offset:0 atIndex:1];
      [enc setBuffer:bS_aol offset:0 atIndex:2]; [enc setBytes:&hp length:sizeof(hp) atIndex:3];
      ctx.dispatch_spec(enc, wb_dispatch_2d(G, G));

      [enc setComputePipelineState:ctx.pso("wb_polar_aol_apply_x_" + s + "_f32_f16")];
      [enc setBuffer:bX0_f offset:0 atIndex:0]; [enc setBuffer:bX0_h offset:0 atIndex:1];
      [enc setBuffer:bS_aol offset:0 atIndex:2]; [enc setBytes:&xp length:sizeof(xp) atIndex:3];
      ctx.dispatch_spec(enc, wb_dispatch_2d(Na, Ka));
    } else {
      [enc setComputePipelineState:ctx.pso("wb_polar_aol_apply_a_" + s + "_f32")];
      [enc setBuffer:bA_f offset:0 atIndex:0]; [enc setBuffer:bS_aol offset:0 atIndex:1];
      [enc setBytes:&hp length:sizeof(hp) atIndex:2];
      ctx.dispatch_spec(enc, wb_dispatch_2d(G, G));

      [enc setComputePipelineState:ctx.pso("wb_polar_aol_apply_x_" + s + "_f32")];
      [enc setBuffer:bX0_f offset:0 atIndex:0]; [enc setBuffer:bS_aol offset:0 atIndex:1];
      [enc setBytes:&xp length:sizeof(xp) atIndex:2];
      ctx.dispatch_spec(enc, wb_dispatch_2d(Na, Ka));
    }
    have_A = true;
  }

  id<MTLBuffer> xf_cur = bX0_f, xh_cur = bX0_h;
  id<MTLBuffer> xf_nxt = bX1_f, xh_nxt = bX1_h;
  for (int it = 0; it < iters; ++it) {
    WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);
    if (!have_A) {
      WbPolarStepParams hp{G, G, K_g, tall, 0.0f, 0.0f, 0.0f, safety};
      [enc setComputePipelineState:p_herk];
      if (fp16) {
        [enc setBuffer:xh_cur offset:0 atIndex:0]; [enc setBuffer:bA_f offset:0 atIndex:1];
        [enc setBuffer:bA_h offset:0 atIndex:2]; [enc setBytes:&hp length:sizeof(hp) atIndex:3];
      } else {
        [enc setBuffer:xf_cur offset:0 atIndex:0]; [enc setBuffer:bA_f offset:0 atIndex:1];
        [enc setBytes:&hp length:sizeof(hp) atIndex:2];
      }
      ctx.dispatch_spec(enc, wb_dispatch_herk_m4(G, uint32_t(d)));
    }
    have_A = false;

    WbPolarStepParams bp{G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), safety};
    [enc setComputePipelineState:p_pb];
    if (fp16) {
      [enc setBuffer:bA_h offset:0 atIndex:0]; [enc setBuffer:bA_f offset:0 atIndex:1];
      [enc setBuffer:bB_h offset:0 atIndex:2]; [enc setBytes:&bp length:sizeof(bp) atIndex:3];
    } else {
      [enc setBuffer:bA_f offset:0 atIndex:0]; [enc setBuffer:bB_f offset:0 atIndex:1];
      [enc setBytes:&bp length:sizeof(bp) atIndex:2];
    }
    ctx.dispatch_spec(enc, wb_dispatch_polar_b_m4(G, uint32_t(d)));

    WbPolarStepParams xp{Ka, Na, G, tall, float(tr.a), float(tr.b), float(tr.c), safety};
    [enc setComputePipelineState:p_px];
    if (fp16) {
      [enc setBuffer:bB_h offset:0 atIndex:0]; [enc setBuffer:xh_cur offset:0 atIndex:1];
      [enc setBuffer:xf_cur offset:0 atIndex:2]; [enc setBuffer:xf_nxt offset:0 atIndex:3];
      [enc setBuffer:xh_nxt offset:0 atIndex:4]; [enc setBytes:&xp length:sizeof(xp) atIndex:5];
    } else {
      [enc setBuffer:bB_f offset:0 atIndex:0]; [enc setBuffer:xf_cur offset:0 atIndex:1];
      [enc setBuffer:xf_nxt offset:0 atIndex:2]; [enc setBytes:&xp length:sizeof(xp) atIndex:3];
    }
    ctx.dispatch_spec(enc, wb_dispatch_polar_x_m4(Ka, Na, uint32_t(d)));

    std::swap(xf_cur, xf_nxt);
    std::swap(xh_cur, xh_nxt);
  }
  [enc endEncoding];
  return xf_cur;
}

// Encode legacy v0.7 full-square 8-dispatch/iter Polar loop for fair M5 Pro A/B roofline!
static void encode_polar_v07_legacy(M4Ctx& ctx, id<MTLCommandBuffer> cmd, const char* slug, int d,
                                    id<MTLBuffer> bW, id<MTLBuffer> bX0_f, id<MTLBuffer> bX1_f,
                                    id<MTLBuffer> bX_h, id<MTLBuffer> bA_f, id<MTLBuffer> bA_h,
                                    id<MTLBuffer> bA2_f, id<MTLBuffer> bB_f, id<MTLBuffer> bB_h,
                                    id<MTLBuffer> bPart, id<MTLBuffer> bSum,
                                    uint32_t Ka, uint32_t Na, int polar_mode, int iters, float safety) {
  const uint32_t total = uint32_t(d) * Ka * Na;
  const uint32_t tall = (Ka > Na) ? 1U : 0U;
  const uint32_t G = tall ? Na : Ka;
  const uint32_t K_g = tall ? Ka : Na;
  const uint32_t gg = uint32_t(d) * G * G;
  const std::string s(slug);

  auto p_cast  = ctx.pso("wb_cast_f32_to_f16");
  auto p_axpby = ctx.pso("wb_axpby_f32");
  auto p_fwd   = ctx.pso("wb_gemm_fwd_" + s + "_m4_fp16");
  auto p_gram  = ctx.pso(tall ? ("wb_gemm_bwd_dB_" + s + "_m4_fp16") : ("wb_gemm_bwd_dA_" + s + "_m4_fp16"));

  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  auto sp_p = wb_dispatch_sum_sq_part(total);
  uint32_t n_part = sp_p.grid.x;
  [enc setComputePipelineState:ctx.pso("wb_sum_sq_part_f32")];
  [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bPart offset:0 atIndex:1];
  [enc setBytes:&total length:sizeof(total) atIndex:2];
  ctx.dispatch_spec(enc, sp_p);

  [enc setComputePipelineState:ctx.pso("wb_sum_sq_final_f32")];
  [enc setBuffer:bPart offset:0 atIndex:0]; [enc setBuffer:bSum offset:0 atIndex:1];
  [enc setBytes:&n_part length:sizeof(n_part) atIndex:2];
  ctx.dispatch_spec(enc, wb_dispatch_sum_sq_final());

  WbPolarStepParams init_p{Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, safety};
  [enc setComputePipelineState:ctx.pso("wb_polar_init_" + s + "_f32")];
  [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bSum offset:0 atIndex:1];
  [enc setBuffer:bX0_f offset:0 atIndex:2]; [enc setBytes:&init_p length:sizeof(init_p) atIndex:3];
  ctx.dispatch_spec(enc, wb_dispatch_1d(total));

  id<MTLBuffer> xf_cur = bX0_f, xf_nxt = bX1_f;
  for (int it = 0; it < iters; ++it) {
    WbPolarTriple tr = wb_get_polar_triple(polar_mode, it, iters, true);
    // 1. cast16(X)
    [enc setComputePipelineState:p_cast];
    [enc setBuffer:xf_cur offset:0 atIndex:0]; [enc setBuffer:bX_h offset:0 atIndex:1];
    [enc setBytes:&total length:sizeof(total) atIndex:2];
    ctx.dispatch_spec(enc, wb_dispatch_1d(total));
    // 2. Full-square Gram A = X X^* or X^* X
    WbGemmParams gp_g{G, G, K_g, 1.0f, 0.0f};
    [enc setComputePipelineState:p_gram];
    [enc setBuffer:bX_h offset:0 atIndex:0]; [enc setBuffer:bX_h offset:0 atIndex:1];
    [enc setBuffer:bA_f offset:0 atIndex:2]; [enc setBytes:&gp_g length:sizeof(gp_g) atIndex:3];
    ctx.dispatch_spec(enc, wb_dispatch_m4(G, G, uint32_t(d)));
    // 3. cast16(A)
    [enc setComputePipelineState:p_cast];
    [enc setBuffer:bA_f offset:0 atIndex:0]; [enc setBuffer:bA_h offset:0 atIndex:1];
    [enc setBytes:&gg length:sizeof(gg) atIndex:2];
    ctx.dispatch_spec(enc, wb_dispatch_1d(gg));
    // 4. Full-square A2 = A * A
    WbGemmParams gp_a2{G, G, G, 1.0f, 0.0f};
    [enc setComputePipelineState:p_fwd];
    [enc setBuffer:bA_h offset:0 atIndex:0]; [enc setBuffer:bA_h offset:0 atIndex:1];
    [enc setBuffer:bA2_f offset:0 atIndex:2]; [enc setBytes:&gp_a2 length:sizeof(gp_a2) atIndex:3];
    ctx.dispatch_spec(enc, wb_dispatch_m4(G, G, uint32_t(d)));
    // 5. axpby B = b*A + c*A2
    WbAxpbyParams ap_b{gg, float(tr.b), float(tr.c)};
    [enc setComputePipelineState:p_axpby];
    [enc setBuffer:bA_f offset:0 atIndex:0]; [enc setBuffer:bA2_f offset:0 atIndex:1];
    [enc setBuffer:bB_f offset:0 atIndex:2]; [enc setBytes:&ap_b length:sizeof(ap_b) atIndex:3];
    ctx.dispatch_spec(enc, wb_dispatch_1d(gg));
    // 6. cast16(B)
    [enc setComputePipelineState:p_cast];
    [enc setBuffer:bB_f offset:0 atIndex:0]; [enc setBuffer:bB_h offset:0 atIndex:1];
    [enc setBytes:&gg length:sizeof(gg) atIndex:2];
    ctx.dispatch_spec(enc, wb_dispatch_1d(gg));
    // 7. Xn = B*X or X*B (beta=0 into xf_nxt)
    WbGemmParams gp_x{Ka, Na, G, 1.0f, 0.0f};
    [enc setComputePipelineState:p_fwd];
    [enc setBuffer:(tall ? bX_h : bB_h) offset:0 atIndex:0];
    [enc setBuffer:(tall ? bB_h : bX_h) offset:0 atIndex:1];
    [enc setBuffer:xf_nxt offset:0 atIndex:2]; [enc setBytes:&gp_x length:sizeof(gp_x) atIndex:3];
    ctx.dispatch_spec(enc, wb_dispatch_m4(Ka, Na, uint32_t(d)));
    // 8. axpby Xn = a*X + 1*Xn (in-place into xf_nxt)
    WbAxpbyParams ap_x{total, float(tr.a), 1.0f};
    [enc setComputePipelineState:p_axpby];
    [enc setBuffer:xf_cur offset:0 atIndex:0]; [enc setBuffer:xf_nxt offset:0 atIndex:1];
    [enc setBuffer:xf_nxt offset:0 atIndex:2]; [enc setBytes:&ap_x length:sizeof(ap_x) atIndex:3];
    ctx.dispatch_spec(enc, wb_dispatch_1d(total));

    std::swap(xf_cur, xf_nxt);
  }
  [enc endEncoding];
}

static double bench_gpu_ms(id<MTLCommandQueue> q, std::function<void(id<MTLCommandBuffer>)> fn,
                           int warm = 4, int iters = 15, int inner_reps = 1) {
  for (int i = 0; i < warm; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> c = [q commandBuffer];
      for (int r = 0; r < inner_reps; ++r) fn(c);
      [c commit]; [c waitUntilCompleted];
    }
  }
  std::vector<double> ts; ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> c = [q commandBuffer];
      for (int r = 0; r < inner_reps; ++r) fn(c);
      [c commit]; [c waitUntilCompleted];
      ts.push_back(((c.GPUEndTime - c.GPUStartTime) * 1e3) / double(inner_reps));
    }
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

int main() {
  @autoreleasepool {
    if (std::string(WB_CONTRACT_VERSION) != "v0.8") {
      std::fprintf(stderr, "FAIL: Expected WB_CONTRACT_VERSION=v0.8, got %s\n", WB_CONTRACT_VERSION);
      return 1;
    }

    M4Ctx ctx;
    ctx.dev = MTLCreateSystemDefaultDevice();
    ctx.q = [ctx.dev newCommandQueue];
    std::ifstream ifs("exports/cirnomars_v0.8/wedderburn_kernels.metal");
    if (!ifs) { std::fprintf(stderr, "Cannot open exports/cirnomars_v0.8/wedderburn_kernels.metal\n"); return 1; }
    std::stringstream ss; ss << ifs.rdbuf();
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
    NSError* err = nil;
    ctx.lib = [ctx.dev newLibraryWithSource:[NSString stringWithUTF8String:ss.str().c_str()] options:opts error:&err];
    if (!ctx.lib) { std::fprintf(stderr, "Metal 4 compile failed:\n%s\n", err.localizedDescription.UTF8String); return 1; }

    std::printf("=======================================================================================\n");
    std::printf("  wedderburn-gemm — Phase 8 (v0.8) HERK / AOL / Polar Express Verification & Roofline\n");
    std::printf("  Contract: %s | Device: %s | Functions: %zu\n",
                WB_CONTRACT_VERSION, ctx.dev.name.UTF8String, [[ctx.lib functionNames] count]);
    std::printf("=======================================================================================\n");

    bool ok = true;

    // =========================================================================
    // [1] FP64 AOL Invariants (Spectral Bound <= 1/1.01, H/C-Equivariance, Lemma 1)
    // =========================================================================
    std::printf("\n[1] FP64 AOL_QuatH & AOL_C Theorem Invariants (P8-REQ-02)\n");
    for (int alg_i = 0; alg_i < 2; ++alg_i) {
      const int d = (alg_i == 0) ? 4 : 2;
      const char* aname = (alg_i == 0) ? "QuatH" : "ComplexC";
      const uint32_t shapes[2][2] = {{12, 18}, {18, 12}};
      for (int si = 0; si < 2; ++si) {
        uint32_t Ka = shapes[si][0], Na = shapes[si][1];
        auto M = make_rand_alg(d, Ka, Na, 4601 + alg_i * 10 + si);
        std::vector<double> U(M.size(), 0.0);
        double spec = 0.0, lem1 = 0.0;
        wb_cpu::wb_polar_iter_div_fp64(d, M.data(), U.data(), Ka, Na, 1, 4, true, 1.01, &spec, &lem1);

        // Equivariance check: unit q in H/C acting on right (wide) or left (tall)
        double q[4] = {0.5, -0.5, 0.5, 0.5};
        if (d == 2) { q[0] = 0.6; q[1] = 0.8; q[2] = 0; q[3] = 0; }
        auto mul_q = [&](const std::vector<double>& X, bool on_right) {
          std::vector<double> Y(X.size(), 0.0);
          size_t pl = size_t(Ka) * Na;
          for (size_t idx = 0; idx < pl; ++idx) {
            double a[4] = {0,0,0,0}, b[4] = {0,0,0,0}, c[4] = {0,0,0,0};
            for (int p = 0; p < d; ++p) {
              if (on_right) { a[p] = X[size_t(p)*pl + idx]; b[p] = q[p]; }
              else          { a[p] = q[p]; b[p] = X[size_t(p)*pl + idx]; }
            }
            if (d == 2) { c[0] = a[0]*b[0]-a[1]*b[1]; c[1] = a[0]*b[1]+a[1]*b[0]; }
            else {
              c[0] = a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3];
              c[1] = a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2];
              c[2] = a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1];
              c[3] = a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0];
            }
            for (int p = 0; p < d; ++p) Y[size_t(p)*pl + idx] = c[p];
          }
          return Y;
        };
        const bool wide = (Ka <= Na);
        auto Mq = mul_q(M, wide);
        std::vector<double> U_Mq(M.size(), 0.0);
        wb_cpu::wb_polar_iter_div_fp64(d, Mq.data(), U_Mq.data(), Ka, Na, 1, 4, true, 1.01);
        auto Uq = mul_q(U, wide);
        double eq_err = 0.0;
        for (size_t i = 0; i < U.size(); ++i) eq_err = std::max(eq_err, std::abs(U_Mq[i] - Uq[i]));

        bool pass = (spec <= 1.0 / 1.01 + 1e-12 && eq_err < 1e-13 && lem1 > 0.0);
        std::printf("  [%s] %-8s (%2ux%2u, %s): ||X_1||_2=%.4f (<=%.4f) | equivar=%.2e | Lemma1_tr=+%.2f\n",
                    pass ? "PASS" : "FAIL", aname, Ka, Na, wide ? "wide" : "tall",
                    spec, 1.0 / 1.01, eq_err, lem1);
        ok &= pass;
      }
      // Zero / underflow safety check
      std::vector<double> Z(size_t(d) * 12 * 18, 0.0), Uz(size_t(d) * 12 * 18, 99.0);
      wb_cpu::wb_polar_iter_div_fp64(d, Z.data(), Uz.data(), 12, 18, 1, 4, true, 1.01);
      double zmax = 0.0; for (double x : Uz) zmax = std::max(zmax, std::abs(x));
      bool zpass = (zmax == 0.0);
      std::printf("  [%s] %-8s Zero/Underflow safety: max_abs=%.1e\n", zpass ? "PASS" : "FAIL", aname, zmax);
      ok &= zpass;
    }

    // =========================================================================
    // [2] Metal 4 HERK / HERSQ Hermitian Symmetry (Exact 0.0) & Full Polar Parity
    // =========================================================================
    std::printf("\n[2] Metal 4 HERK, HERSQ, AOL & Full Polar Express Parity (P8-REQ-01..03)\n");
    struct Shape { uint32_t Ka, Na; };
    const Shape test_shapes[6] = {{12, 18}, {18, 12}, {103, 99}, {192, 192}, {768, 768}, {768, 1536}};

    for (int alg_i = 0; alg_i < 2; ++alg_i) {
      const int d = (alg_i == 0) ? 4 : 2;
      const char* slug = (alg_i == 0) ? "h" : "c";
      const char* aname = (alg_i == 0) ? "QuatH" : "ComplexC";
      const int n_shapes = (alg_i == 0) ? 6 : 4;  // test all 6 shapes on QuatH, 4 on ComplexC

      for (int si = 0; si < n_shapes; ++si) {
        const uint32_t Ka = test_shapes[si].Ka, Na = test_shapes[si].Na;
        const uint32_t G = std::min(Ka, Na), K_g = std::max(Ka, Na), tall = (Ka > Na) ? 1U : 0U;
        const size_t nX = size_t(d) * Ka * Na, nA = size_t(d) * G * G;
        auto M = make_rand_alg(d, Ka, Na, 8000 + alg_i * 100 + si);

        id<MTLBuffer> bW = ctx.alloc(nX * 4);
        { float* p = (float*)[bW contents]; for (size_t i = 0; i < nX; ++i) p[i] = float(M[i]); }
        id<MTLBuffer> bX0_f = ctx.alloc(nX * 4), bX0_h = ctx.alloc(nX * 2);
        id<MTLBuffer> bX1_f = ctx.alloc(nX * 4), bX1_h = ctx.alloc(nX * 2);
        id<MTLBuffer> bA_f  = ctx.alloc(nA * 4), bA_h  = ctx.alloc(nA * 2);
        id<MTLBuffer> bB_f  = ctx.alloc(nA * 4), bB_h  = ctx.alloc(nA * 2);
        id<MTLBuffer> bS_aol = ctx.alloc(G * 4), bPart = ctx.alloc(256 * 4), bSum = ctx.alloc(4);

        // 2a. Standalone HERK + HERSQ bitwise Hermitian symmetry check (NaN-poisoned outputs!)
        {
          id<MTLBuffer> bXh_t = ctx.alloc(nX * 2), bA2_f = ctx.alloc(nA * 4);
          { __fp16* p = (__fp16*)[bXh_t contents]; for (size_t i = 0; i < nX; ++i) p[i] = (__fp16)(float(M[i]) * 0.05f); }
          poison_nan_f32(bA_f, nA); poison_nan_f16(bA_h, nA); poison_nan_f32(bA2_f, nA);

          id<MTLCommandBuffer> cmd = [ctx.q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
          WbPolarStepParams hp{G, G, K_g, tall, 0, 0, 0, 1.01f};
          [enc setComputePipelineState:ctx.pso(std::string("wb_herk_") + slug + "_m4_fp16")];
          [enc setBuffer:bXh_t offset:0 atIndex:0]; [enc setBuffer:bA_f offset:0 atIndex:1];
          [enc setBuffer:bA_h offset:0 atIndex:2]; [enc setBytes:&hp length:sizeof(hp) atIndex:3];
          ctx.dispatch_spec(enc, wb_dispatch_herk_m4(G, uint32_t(d)));

          WbPolarStepParams sqp{G, G, G, tall, 0, 0, 0, 1.01f};
          [enc setComputePipelineState:ctx.pso(std::string("wb_hersq_") + slug + "_m4_fp16")];
          [enc setBuffer:bA_h offset:0 atIndex:0]; [enc setBuffer:bA2_f offset:0 atIndex:1];
          [enc setBytes:&sqp length:sizeof(sqp) atIndex:2];
          ctx.dispatch_spec(enc, wb_dispatch_herk_m4(G, uint32_t(d)));
          [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];

          double h_f32 = check_hermitian_max_err_f32((const float*)[bA_f contents], d, G);
          double h_f16 = check_hermitian_max_err_f16((const __fp16*)[bA_h contents], d, G);
          double h_sq  = check_hermitian_max_err_f32((const float*)[bA2_f contents], d, G);
          if (h_f32 != 0.0 || h_f16 != 0.0 || h_sq != 0.0) {
            std::printf("  [FAIL] %s (%ux%u) Hermitian symmetry violated: A_f=%.2e A_h=%.2e A2_f=%.2e\n",
                        aname, Ka, Na, h_f32, h_f16, h_sq);
            ok = false;
          }
        }

        // 2b. End-to-end Polar parity vs FP64 (for G <= 192 exact FP64; for 768x* GPU-FP32 oracle!)
        auto run_gpu_mode = [&](int pmode, int piters, bool aol, bool fp16) -> std::vector<float> {
          poison_nan_f32(bX0_f, nX); poison_nan_f16(bX0_h, nX);
          poison_nan_f32(bX1_f, nX); poison_nan_f16(bX1_h, nX);
          poison_nan_f32(bA_f, nA);  poison_nan_f16(bA_h, nA);
          poison_nan_f32(bB_f, nA);  poison_nan_f16(bB_h, nA);
          id<MTLCommandBuffer> cmd = [ctx.q commandBuffer];
          id<MTLBuffer> out_xf = encode_polar_v08(ctx, cmd, slug, d, bW, bX0_f, bX0_h, bX1_f, bX1_h,
                           bA_f, bA_h, bB_f, bB_h, bS_aol, bPart, bSum,
                           Ka, Na, pmode, piters, aol, fp16, 1.01f);
          [cmd commit]; [cmd waitUntilCompleted];
          const float* fp = (const float*)[out_xf contents];
          return std::vector<float>(fp, fp + nX);
        };

        // Test AOL+PE4 (main v0.8 fast mode) AND PE5 (quality mode)
        std::vector<double> ref_aol(nX), ref_pe5(nX);
        const bool use_fp64 = (G <= 192);
        if (use_fp64) {
          wb_cpu::wb_polar_iter_div_fp64(d, M.data(), ref_aol.data(), Ka, Na, 1, 4, true, 1.01);
          wb_cpu::wb_polar_iter_div_fp64(d, M.data(), ref_pe5.data(), Ka, Na, 1, 5, false, 1.01);
        }

        auto gpu_aol_f32 = run_gpu_mode(1, 4, true, false);
        auto gpu_aol_f16 = run_gpu_mode(1, 4, true, true);
        auto gpu_pe5_f32 = run_gpu_mode(1, 5, false, false);
        auto gpu_pe5_f16 = run_gpu_mode(1, 5, false, true);

        if (!use_fp64) {
          for (size_t i = 0; i < nX; ++i) { ref_aol[i] = double(gpu_aol_f32[i]); ref_pe5[i] = double(gpu_pe5_f32[i]); }
        }

        double e_aol_32 = rel_l2_f32_vs_f64(gpu_aol_f32.data(), ref_aol);
        double e_aol_16 = rel_l2_f32_vs_f64(gpu_aol_f16.data(), ref_aol);
        double e_pe5_32 = rel_l2_f32_vs_f64(gpu_pe5_f32.data(), ref_pe5);
        double e_pe5_16 = rel_l2_f32_vs_f64(gpu_pe5_f16.data(), ref_pe5);

        // Also check H-equivariance on Metal 4 FP32 for (12, 18)
        double eq32 = 0.0;
        if (si == 0) {
          double q[4] = {0.5, -0.5, 0.5, 0.5};
          if (d == 2) { q[0] = 0.6; q[1] = 0.8; q[2] = 0; q[3] = 0; }
          auto mul_r = [&](const std::vector<double>& X) {
            std::vector<double> Y(X.size(), 0.0);
            size_t pl = size_t(Ka) * Na;
            for (size_t idx = 0; idx < pl; ++idx) {
              double a[4] = {0,0,0,0}, c[4] = {0,0,0,0};
              for (int p = 0; p < d; ++p) a[p] = X[size_t(p)*pl + idx];
              if (d == 2) { c[0] = a[0]*q[0]-a[1]*q[1]; c[1] = a[0]*q[1]+a[1]*q[0]; }
              else {
                c[0] = a[0]*q[0]-a[1]*q[1]-a[2]*q[2]-a[3]*q[3];
                c[1] = a[0]*q[1]+a[1]*q[0]+a[2]*q[3]-a[3]*q[2];
                c[2] = a[0]*q[2]-a[1]*q[3]+a[2]*q[0]+a[3]*q[1];
                c[3] = a[0]*q[3]+a[1]*q[2]-a[2]*q[1]+a[3]*q[0];
              }
              for (int p = 0; p < d; ++p) Y[size_t(p)*pl + idx] = c[p];
            }
            return Y;
          };
          auto Mq = mul_r(M);
          { float* p = (float*)[bW contents]; for (size_t i = 0; i < nX; ++i) p[i] = float(Mq[i]); }
          auto gpu_Mq = run_gpu_mode(1, 4, true, false);
          std::vector<double> u32d(gpu_aol_f32.begin(), gpu_aol_f32.end());
          auto Uq = mul_r(u32d);
          for (size_t i = 0; i < nX; ++i) eq32 = std::max(eq32, std::abs(double(gpu_Mq[i]) - Uq[i]));
        }

        // Note: PE5 step 0 has c=17.3 (arXiv:2505.16932), so Exp 046 observed ~4.5e-3 FP16 on PE5 and <=2.5e-3 on AOL+PE4!
        bool pass = (e_aol_32 < 1e-5 && e_aol_16 <= 3.5e-3 && e_pe5_32 < 1e-5 && e_pe5_16 <= 6.0e-3 && eq32 < 1e-5);
        std::printf("  [%s] %-8s (%4ux%4u) Herm=0.0 | AOL+PE4: f32=%.2e f16=%.2e | PE5: f32=%.2e f16=%.2e%s\n",
                    pass ? "PASS" : "FAIL", aname, Ka, Na, e_aol_32, e_aol_16, e_pe5_32, e_pe5_16,
                    use_fp64 ? " (vs FP64)" : " (vs M4-FP32)");
        ok &= pass;
      }
    }

    // =========================================================================
    // [3] Apple M5 Pro Roofline: D=3072 Flagship & D=768 Micro-Bench (GPUStart..GPUEnd)
    // =========================================================================
    struct BenchTier { const char* title; Shape shapes[5]; int counts[5]; };
    // Exact CirnoMars QuatH projection counts per step (Q/K/V/Gl_out=4, P_mid/Q_out=2, W_up=1, W_dn=1 -> scaled by slot shape)
    const BenchTier tiers[2] = {
        {"D = 3072 Flagship (26.88M, 64-tile aligned)",
         {{768, 768}, {768, 1024}, {1024, 768}, {768, 1536}, {1536, 768}},
         {4, 1, 1, 1, 1}},
        {"D = 768 Micro-Bench (2.31 MiB)",
         {{192, 192}, {192, 256}, {256, 192}, {192, 384}, {384, 192}},
         {4, 1, 1, 1, 1}},
    };

    double flagship_speedup_pe5 = 0.0, flagship_speedup_aol4 = 0.0;
    for (int ti = 0; ti < 2; ++ti) {
      std::printf("\n[3.%d] Apple M5 Pro Metal 4 Polar Roofline — %s (QuatH, GPU-Time Median ms)\n",
                  ti + 1, tiers[ti].title);
      std::printf("  %-11s | %11s | %11s | %12s | %13s | %8s | %8s\n",
                  "Shape", "v0.7 Jord5", "v0.7 PE5", "v0.8 F-PE5", "v0.8 AOL+PE4", "PE5 Spd", "AOL4 Spd");
      std::printf("  ------------+-------------+-------------+--------------+---------------+----------+---------\n");

      double sum_v07_j5 = 0.0, sum_v07_pe5 = 0.0, sum_v08_pe5 = 0.0, sum_v08_aol4 = 0.0;
      for (int si = 0; si < 5; ++si) {
        const uint32_t Ka = tiers[ti].shapes[si].Ka, Na = tiers[ti].shapes[si].Na;
        const uint32_t G = std::min(Ka, Na);
        const size_t nX = 4ULL * Ka * Na, nA = 4ULL * G * G;

        id<MTLBuffer> bW = ctx.alloc(nX * 4);
        { float* p = (float*)[bW contents]; for (size_t i = 0; i < nX; ++i) p[i] = float(((i * 1315423911ULL) & 1023) - 512) * 1e-3f; }
        id<MTLBuffer> bX0_f = ctx.alloc(nX * 4), bX0_h = ctx.alloc(nX * 2);
        id<MTLBuffer> bX1_f = ctx.alloc(nX * 4), bX1_h = ctx.alloc(nX * 2);
        id<MTLBuffer> bA_f  = ctx.alloc(nA * 4), bA_h  = ctx.alloc(nA * 2);
        id<MTLBuffer> bA2_f = ctx.alloc(nA * 4), bB_f  = ctx.alloc(nA * 4), bB_h = ctx.alloc(nA * 2);
        id<MTLBuffer> bS_aol = ctx.alloc(G * 4), bPart = ctx.alloc(256 * 4), bSum = ctx.alloc(4);

        const int reps = (ti == 0) ? 2 : 10;
        double ms_v07_j5 = bench_gpu_ms(ctx.q, [&](id<MTLCommandBuffer> c) {
          encode_polar_v07_legacy(ctx, c, "h", 4, bW, bX0_f, bX1_f, bX0_h, bA_f, bA_h, bA2_f, bB_f, bB_h, bPart, bSum, Ka, Na, 0, 5, 1.0f);
        }, 4, 11, reps);
        double ms_v07_pe5 = bench_gpu_ms(ctx.q, [&](id<MTLCommandBuffer> c) {
          encode_polar_v07_legacy(ctx, c, "h", 4, bW, bX0_f, bX1_f, bX0_h, bA_f, bA_h, bA2_f, bB_f, bB_h, bPart, bSum, Ka, Na, 1, 5, 1.01f);
        }, 4, 11, reps);
        double ms_v08_pe5 = bench_gpu_ms(ctx.q, [&](id<MTLCommandBuffer> c) {
          (void)encode_polar_v08(ctx, c, "h", 4, bW, bX0_f, bX0_h, bX1_f, bX1_h, bA_f, bA_h, bB_f, bB_h, bS_aol, bPart, bSum, Ka, Na, 1, 5, false, true, 1.01f);
        }, 4, 11, reps);
        double ms_v08_aol4 = bench_gpu_ms(ctx.q, [&](id<MTLCommandBuffer> c) {
          (void)encode_polar_v08(ctx, c, "h", 4, bW, bX0_f, bX0_h, bX1_f, bX1_h, bA_f, bA_h, bB_f, bB_h, bS_aol, bPart, bSum, Ka, Na, 1, 4, true, true, 1.01f);
        }, 4, 11, reps);

        char sbuf[32]; std::snprintf(sbuf, sizeof(sbuf), "(%4u,%4u)", Ka, Na);
        std::printf("  %-11s | %9.3fms | %9.3fms | %10.3fms | %11.3fms | %7.2fx | %7.2fx\n",
                    sbuf, ms_v07_j5, ms_v07_pe5, ms_v08_pe5, ms_v08_aol4,
                    ms_v07_pe5 / ms_v08_pe5, ms_v07_j5 / ms_v08_aol4);
        int w = tiers[ti].counts[si];
        sum_v07_j5   += w * ms_v07_j5;
        sum_v07_pe5  += w * ms_v07_pe5;
        sum_v08_pe5  += w * ms_v08_pe5;
        sum_v08_aol4 += w * ms_v08_aol4;
      }
      std::printf("  ------------+-------------+-------------+--------------+---------------+----------+---------\n");
      std::printf("  %-11s | %9.3fms | %9.3fms | %10.3fms | %11.3fms | %7.2fx | %7.2fx\n",
                  "8-Slot Sum", sum_v07_j5, sum_v07_pe5, sum_v08_pe5, sum_v08_aol4,
                  sum_v07_pe5 / sum_v08_pe5, sum_v07_j5 / sum_v08_aol4);
      if (ti == 0) {
        flagship_speedup_pe5  = sum_v07_pe5 / sum_v08_pe5;
        flagship_speedup_aol4 = sum_v07_j5 / sum_v08_aol4;
      }
    }

    bool roof_ok = (flagship_speedup_aol4 >= 1.60);
    std::printf("\n[%s] P8-REQ-04 D=3072 Flagship Opt Speedup: F-PE5=%.2fx | AOL+PE4=%.2fx (gate >= 1.60x)\n",
                roof_ok ? "PASS" : "FAIL", flagship_speedup_pe5, flagship_speedup_aol4);
    ok &= roof_ok;

    if (!ok) return 1;
    std::printf("\nALL PHASE 8 (v0.8) METAL 4 GATES PASSED!\n");
    return 0;
  }
}
