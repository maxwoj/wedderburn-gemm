// Phase 10 (v0.10) — Apple Metal 4 O(d log d) Abelian Butterfly Parity & GPU Benchmark (P10-REQ-03)
// Verifies emit_abelian_butterfly_metal() for Boolean32 (R[(Z/2)^5]) and Cyclic32 (R[C_32])
// on unaligned (103x99), NaN-poisoned beta=0, beta=0.37, and benchmarks M5 Pro GPU speedup vs dense O(d^2) pack!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../src/abelian_butterfly.hpp"
#include "../src/spec_parser.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static int g_fail = 0;

static void expect(bool cond, const char* msg) {
  if (!cond) { std::fprintf(stderr, "[FAIL] %s\n", msg); ++g_fail; }
  else       { std::printf("[PASS] %s\n", msg); }
}

struct WbAbelianParamsHost { uint32_t R; uint32_t C; float alpha; float beta; };

static double rel_l2_fd(const std::vector<float>& got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) return 1e9;
    double d = double(got[i]) - ref[i];
    num += d * d; den += ref[i] * ref[i];
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

static void fill_det(std::vector<float>& v, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (float& x : v) x = dist(rng);
}

// Reference dense O(d^2) Metal shader for apples-to-apples GPU benchmark
static std::string make_dense_pack_metal(int d) {
  return std::string(R"MSL(
#include <metal_stdlib>
using namespace metal;
struct WbAbelianParams { uint32_t R; uint32_t C; float alpha; float beta; };
kernel void wb_dense_pack_f32(device const float* src [[buffer(0)]],
                              device float* dst [[buffer(1)]],
                              device const float* F [[buffer(2)]],
                              constant WbAbelianParams& p [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint r = gid.y, c = gid.x;
  if (r >= p.R || c >= p.C) return;
  const ulong pl = ulong(p.R) * ulong(p.C), pos = ulong(r) * ulong(p.C) + ulong(c);
  float x[)MSL") + std::to_string(d) + R"MSL(];
  for (uint j = 0u; j < )MSL" + std::to_string(d) + R"MSL(u; ++j) x[j] = src[ulong(j) * pl + pos];
  for (uint i = 0u; i < )MSL" + std::to_string(d) + R"MSL(u; ++i) {
    float s = 0.0f;
    for (uint j = 0u; j < )MSL" + std::to_string(d) + R"MSL(u; ++j) s += F[i * )MSL" + std::to_string(d) + R"MSL(u + j] * x[j];
    dst[ulong(i) * pl + pos] = s;
  }
}
)MSL";
}

int main() {
  std::printf("=== Phase 10 (v0.10) Apple Metal 4 O(d log d) Abelian Butterfly Verification ===\n");
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    expect(dev != nil, "Metal device available");
    if (!dev) return 1;
    id<MTLCommandQueue> queue = [dev newCommandQueue];

    auto test_metal_alg = [&](const std::string& wb_path, const std::string& slug) {
      auto parsed = wb::parse_wb_spec_file(wb_path);
      auto plan = wb::abelian::detect_abelian_group_algebra(parsed.spec);
      expect(plan.is_abelian_group, ("Detected abelian group from " + wb_path).c_str());

      const std::string msl = wb::abelian::emit_abelian_butterfly_metal(plan, slug);
      MTLCompileOptions* opts = [MTLCompileOptions new];
      opts.languageVersion = static_cast<MTLLanguageVersion>(0x40000);
      NSError* err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msl.c_str()] options:opts error:&err];
      if (!lib) {
        std::fprintf(stderr, "[FAIL] Metal 4 compile error (%s): %s\n", slug.c_str(), [[err localizedDescription] UTF8String]);
        ++g_fail; return;
      }

      auto get_pso = [&](const std::string& nm) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm.c_str()]];
        NSError* pe = nil;
        return fn ? [dev newComputePipelineStateWithFunction:fn error:&pe] : nil;
      };
      id<MTLComputePipelineState> p_pack32 = get_pso("wb_abelian_pack_" + slug + "_f32");
      id<MTLComputePipelineState> p_pack16 = get_pso("wb_abelian_pack_" + slug + "_f32_to_f16");
      id<MTLComputePipelineState> p_unpk32 = get_pso("wb_abelian_unpack_" + slug + "_f32");
      expect(p_pack32 && p_pack16 && p_unpk32, ("Compiled Metal 4 butterfly kernels for " + slug).c_str());
      if (!p_pack32 || !p_pack16 || !p_unpk32) return;

      // 1. Unaligned (103 x 99) parity: pack_f32, pack_f16, unpack beta=0 (NaN-poisoned), unpack beta=0.37
      const uint32_t R = 103, C = 99;
      const size_t d = size_t(plan.dim), total = d * R * C;
      std::vector<float> X(total), Y_init(total);
      fill_det(X, 1111ULL + d); fill_det(Y_init, 2222ULL + d);
      std::vector<double> Xd(X.begin(), X.end()), Pack_ref(total), Unpk0_ref(total, 0.0), UnpkB_ref(Y_init.begin(), Y_init.end());
      wb::abelian::abelian_pack_soa_fp64(plan, Xd.data(), Pack_ref.data(), R, C);
      wb::abelian::abelian_unpack_soa_fp64(plan, Pack_ref.data(), Unpk0_ref.data(), R, C, 1.0, 0.0);
      wb::abelian::abelian_unpack_soa_fp64(plan, Pack_ref.data(), UnpkB_ref.data(), R, C, 0.73, 0.37);

      id<MTLBuffer> bX = [dev newBufferWithBytes:X.data() length:total * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bP32 = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bP16 = [dev newBufferWithLength:total * 2 options:MTLResourceStorageModeShared];
      std::vector<float> nan_buf(total, std::numeric_limits<float>::quiet_NaN());
      id<MTLBuffer> bU0 = [dev newBufferWithBytes:nan_buf.data() length:total * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bUB = [dev newBufferWithBytes:Y_init.data() length:total * 4 options:MTLResourceStorageModeShared];

      auto run_2d = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> s, id<MTLBuffer> dst, WbAbelianParamsHost par) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:s offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&par length:sizeof(par) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(C, R, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      };

      run_2d(p_pack32, bX, bP32, {R, C, 1.0f, 0.0f});
      run_2d(p_pack16, bX, bP16, {R, C, 1.0f, 0.0f});
      run_2d(p_unpk32, bP32, bU0, {R, C, 1.0f, 0.0f});
      run_2d(p_unpk32, bP32, bUB, {R, C, 0.73f, 0.37f});

      std::vector<float> got_p32(total), got_p16(total), got_u0(total), got_uB(total);
      std::memcpy(got_p32.data(), [bP32 contents], total * 4);
      const __fp16* hp = reinterpret_cast<const __fp16*>([bP16 contents]);
      for (size_t i = 0; i < total; ++i) got_p16[i] = float(hp[i]);
      std::memcpy(got_u0.data(), [bU0 contents], total * 4);
      std::memcpy(got_uB.data(), [bUB contents], total * 4);

      const double ep32 = rel_l2_fd(got_p32, Pack_ref);
      const double ep16 = rel_l2_fd(got_p16, Pack_ref);
      const double eu0  = rel_l2_fd(got_u0,  Unpk0_ref);
      const double euB  = rel_l2_fd(got_uB,  UnpkB_ref);
      char msg[220];
      std::snprintf(msg, sizeof(msg),
                    "Metal 4 %s (103x99): pack_f32=%.2e pack_f16=%.2e unpk_b0=%.2e unpk_b0.37=%.2e",
                    slug.c_str(), ep32, ep16, eu0, euB);
      expect(ep32 < 1e-5 && ep16 < 2e-3 && eu0 < 1e-5 && euB < 1e-5, msg);

      // 2. M5 Pro GPU Benchmark: O(d log d) Butterfly Pack vs Dense O(d^2) Pack on 512x512 (d=32)
      const uint32_t BR = 512, BC = 512;
      const size_t btot = d * BR * BC;
      const std::string d_msl = make_dense_pack_metal(plan.dim);
      id<MTLLibrary> dlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:d_msl.c_str()] options:opts error:&err];
      id<MTLFunction> dfn = [dlib newFunctionWithName:@"wb_dense_pack_f32"];
      id<MTLComputePipelineState> p_dense = [dev newComputePipelineStateWithFunction:dfn error:&err];

      id<MTLBuffer> bbIn  = [dev newBufferWithLength:btot * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bbOut = [dev newBufferWithLength:btot * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bbF   = [dev newBufferWithLength:d * d * 4 options:MTLResourceStorageModeShared];
      std::memset([bbIn contents], 0, btot * 4);
      std::memset([bbF contents], 0, d * d * 4);

      auto bench_gpu = [&](bool fast) -> double {
        const int inner = 6;
        auto run_once = [&]() -> double {
          WbAbelianParamsHost par{BR, BC, 1.0f, 0.0f};
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          if (fast) {
            [enc setComputePipelineState:p_pack32];
            [enc setBuffer:bbIn offset:0 atIndex:0];
            [enc setBuffer:bbOut offset:0 atIndex:1];
            [enc setBytes:&par length:sizeof(par) atIndex:2];
          } else {
            [enc setComputePipelineState:p_dense];
            [enc setBuffer:bbIn offset:0 atIndex:0];
            [enc setBuffer:bbOut offset:0 atIndex:1];
            [enc setBuffer:bbF offset:0 atIndex:2];
            [enc setBytes:&par length:sizeof(par) atIndex:3];
          }
          for (int r = 0; r < inner; ++r)
            [enc dispatchThreads:MTLSizeMake(BC, BR, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / double(inner);
        };
        for (int w = 0; w < 3; ++w) run_once();
        std::vector<double> ts;
        for (int t = 0; t < 9; ++t) ts.push_back(run_once());
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
      };

      const double ms_fast = bench_gpu(true);
      const double ms_dense = bench_gpu(false);
      std::printf("  [M5 Pro GPU] %s (512x512, d=%zu): O(d log d) butterfly=%.3f ms vs Dense O(d^2)=%.3f ms (%.2fx speedup)\n",
                  slug.c_str(), d, ms_fast, ms_dense, ms_dense / ms_fast);
    };

    test_metal_alg("examples/boolean32.wb", "boolean32");
    test_metal_alg("examples/cyclic32.wb", "cyclic32");
  }
  std::printf("=== Phase 10 Metal 4 Summary: %d failures ===\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
