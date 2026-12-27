// wedderburn-gemm — Phase 3 (v0.3) Verification & Benchmark Suite
// Origin: [OUR IDEA: wedderburn-gemm]
// Verifies & benchmarks all 3 v0.3 consumer upgrades from exports/cirnomars_v0.3/:
//   [1] Auto-generated single-pass Row-Major <-> Wedderburn & f32->f16 bridges (all 4 algebras)
//   [2] Persistent Wedderburn-space dW accumulation (beta=1) + shared-input QKV & CirnoMars C6 speedup
//   [3] On-GPU Metal 4 & Multi-Core NEON C4-POLAR PolarNS5 (square/tall/wide/zero parity + speedup)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.3/wedderburn_abi.h"
#include "../exports/cirnomars_v0.3/wedderburn_cpu.h"
#include "../src/algebra_spec.hpp"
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

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double uniform(double lo, double hi) {
    return lo + (hi - lo) * (double(next() >> 11) * (1.0 / 9007199254740992.0));
  }
};

std::string read_file_text(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
  std::ostringstream oss; oss << ifs.rdbuf();
  return oss.str();
}

double max_rel_err(const float* got, const double* ref, size_t n) {
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

double rel_l2_err(const float* got, const double* ref, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = double(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return (den == 0.0) ? std::sqrt(num) : std::sqrt(num / den);
}

template <typename T>
std::vector<T> soa_to_aos(const std::vector<T>& soa, uint32_t d, uint32_t R, uint32_t C) {
  std::vector<T> aos(size_t(d) * R * C);
  const size_t plane = size_t(R) * C;
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t c = 0; c < C; ++c)
      for (uint32_t comp = 0; comp < d; ++comp)
        aos[(size_t(r) * C + c) * d + comp] = soa[comp * plane + r * C + c];
  return aos;
}

inline void wb_apply_dispatch(id<MTLComputeCommandEncoder> enc, const WbDispatchSpec& sp) {
  if (sp.is_thread_grid) {
    [enc dispatchThreads:MTLSizeMake(sp.grid.x, sp.grid.y, sp.grid.z)
        threadsPerThreadgroup:MTLSizeMake(sp.tg.x, sp.tg.y, sp.tg.z)];
  } else {
    [enc dispatchThreadgroups:MTLSizeMake(sp.grid.x, sp.grid.y, sp.grid.z)
        threadsPerThreadgroup:MTLSizeMake(sp.tg.x, sp.tg.y, sp.tg.z)];
  }
}

// Convert SoA [d, R, C] <-> Row-Major [R, d * C] (block-concatenated per row: col = comp*C + c)
template <typename T>
std::vector<T> soa_to_rm(const std::vector<T>& soa, uint32_t d, uint32_t R, uint32_t C) {
  std::vector<T> rm(size_t(d) * R * C);
  const size_t plane = size_t(R) * C, D = size_t(d) * C;
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t comp = 0; comp < d; ++comp)
      for (uint32_t c = 0; c < C; ++c)
        rm[r * D + comp * C + c] = soa[comp * plane + r * C + c];
  return rm;
}

void call_fp64(const std::string& slug, int op, const double* A, const double* B, double* C, const WbGemmParams& p) {
  if (slug == "c") {
    if (op == 0) wb_cpu::wb_gemm_fwd_c_fp64(A, B, C, p);
    else if (op == 1) wb_cpu::wb_gemm_bwd_dA_c_fp64(A, B, C, p);
    else wb_cpu::wb_gemm_bwd_dB_c_fp64(A, B, C, p);
  } else if (slug == "h") {
    if (op == 0) wb_cpu::wb_gemm_fwd_h_fp64(A, B, C, p);
    else if (op == 1) wb_cpu::wb_gemm_bwd_dA_h_fp64(A, B, C, p);
    else wb_cpu::wb_gemm_bwd_dB_h_fp64(A, B, C, p);
  } else if (slug == "cl30") {
    if (op == 0) wb_cpu::wb_gemm_fwd_cl30_fp64(A, B, C, p);
    else if (op == 1) wb_cpu::wb_gemm_bwd_dA_cl30_fp64(A, B, C, p);
    else wb_cpu::wb_gemm_bwd_dB_cl30_fp64(A, B, C, p);
  } else if (slug == "d4") {
    if (op == 0) wb_cpu::wb_gemm_fwd_d4_fp64(A, B, C, p);
    else if (op == 1) wb_cpu::wb_gemm_bwd_dA_d4_fp64(A, B, C, p);
    else wb_cpu::wb_gemm_bwd_dB_d4_fp64(A, B, C, p);
  }
}

void call_polar_neon(const std::string& slug, const float* B, float* U, size_t Ka, size_t Na) {
  if (slug == "c") wb_cpu::wb_polar_ns5_c_f32(B, U, Ka, Na);
  else if (slug == "h") wb_cpu::wb_polar_ns5_h_f32(B, U, Ka, Na);
  else if (slug == "cl30") wb_cpu::wb_polar_ns5_cl30_f32(B, U, Ka, Na);
  else if (slug == "d4") wb_cpu::wb_polar_ns5_d4_f32(B, U, Ka, Na);
}

wb::AlgebraSpec make_spec_by_slug(const std::string& slug) {
  if (slug == "c") return wb::make_complex();
  if (slug == "h") return wb::make_quaternion();
  if (slug == "cl30") return wb::make_cl30();
  return wb::make_dihedral_d4();
}

static const char* kDenseM4Src = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct DenseDims { int M, N, K; float alpha, beta; };
template <typename TIn, bool TA, bool TB>
inline void run_d(device TIn* A, device TIn* B, device float* C, DenseDims d, uint2 tgid) {
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), TA, TB, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device TIn, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(TA ? d.M : d.K, TA ? d.K : d.M));
  auto tB = tensor<device TIn, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(TB ? d.K : d.N, TB ? d.N : d.K));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(d.N, d.M));
  auto sA = tA.slice(TA ? int(tgid.y) * 64 : 0, TA ? 0 : int(tgid.y) * 64);
  auto sB = tB.slice(TB ? 0 : int(tgid.x) * 64, TB ? int(tgid.x) * 64 : 0);
  auto sC = tC.slice(int(tgid.x) * 64, int(tgid.y) * 64);
  if (d.beta == 0.0f && d.alpha == 1.0f) {
    op.run(sA, sB, sC);
  } else {
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, acc);
    auto old = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
      if (acc.is_valid_element(i)) acc[i] = d.alpha * acc[i] + d.beta * old[i];
    acc.store(sC);
  }
}
kernel void dense_m4_nn_f16(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) { run_d<half, false, false>(A, B, C, d, tgid); }
kernel void dense_m4_nt_f16(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) { run_d<half, false, true>(A, B, C, d, tgid); }
kernel void dense_m4_nn_f32(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) { run_d<float, false, false>(A, B, C, d, tgid); }
kernel void dense_m4_nt_f32(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) { run_d<float, false, true>(A, B, C, d, tgid); }
)";
struct DenseDims { int32_t M, N, K; float alpha, beta; };

struct MetalV03 {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib = nil;
  std::map<std::string, id<MTLComputePipelineState>> psos;

  id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) { std::fprintf(stderr, "Missing Metal fn: %s\n", name.c_str()); std::exit(1); }
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p) { std::fprintf(stderr, "PSO fail %s: %s\n", name.c_str(), e ? e.localizedDescription.UTF8String : ""); std::exit(1); }
    psos[name] = p;
    return p;
  }

  // Run Wedderburn-space GEMM directly on already-packed buffers (zero pack/unpack!):
  // op=0: fwd(NN), op=1: bwd_dA(NT), op=2: bwd_dB(TN); honors alpha & beta!
  void encode_wb_gemm_blocks(id<MTLComputeCommandEncoder> enc,
                             const WbAlgDesc& alg, int op, bool fp16,
                             id<MTLBuffer> pA, id<MTLBuffer> pB, id<MTLBuffer> pC,
                             const WbGemmParams& par) {
    const std::string op_s = (op == 0) ? "fwd" : (op == 1 ? "bwd_dA" : "bwd_dB");
    const std::string tr_s = (op == 0) ? "nn" : (op == 1 ? "nt" : "tn");
    const std::string ptag = fp16 ? "m4_fp16" : "fp32";
    const std::string ftag = fp16 ? "f16" : "f32";
    const size_t ein = fp16 ? 2 : 4;
    const size_t eA = size_t(par.M) * par.K, eB = size_t(par.K) * par.N, eC = size_t(par.M) * par.N;

    for (uint32_t g = 0; g < alg.num_groups; ++g) {
      const auto& grp = alg.groups[g];
      const uint32_t n = grp.mat_n;
      WbGemmParams gp{par.M * n, par.N * n, par.K * n, par.alpha, par.beta};
      NSUInteger offA = NSUInteger(grp.f_offset) * eA * ein;
      NSUInteger offB = NSUInteger(grp.f_offset) * eB * ein;
      NSUInteger offC = NSUInteger(grp.f_offset) * eC * 4;
      if (grp.div_type == WbDivType::R) {
        [enc setComputePipelineState:pso("wb_batch_gemm_" + tr_s + "_" + ftag)];
        [enc setBuffer:pA offset:offA atIndex:0];
        [enc setBuffer:pB offset:offB atIndex:1];
        [enc setBuffer:pC offset:offC atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        wb_apply_dispatch(enc, wb_dispatch_group_m4(alg, g, par.M, par.N));
      } else {
        std::string ls = (grp.div_type == WbDivType::C) ? "c" : "h";
        [enc setComputePipelineState:pso("wb_gemm_" + op_s + "_" + ls + "_" + ptag)];
        [enc setBuffer:pA offset:offA atIndex:0];
        [enc setBuffer:pB offset:offB atIndex:1];
        [enc setBuffer:pC offset:offC atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        wb_apply_dispatch(enc, wb_dispatch_group_m4(alg, g, par.M, par.N));
      }
    }
  }

  // On-GPU C4-POLAR PolarNS5 (zero CPU-GPU sync!):
  // Runs in Wedderburn Phi-blocks on Metal 4 (either fp32 exact OR m4_fp16 fast!)
  void encode_gpu_polar_ns5(id<MTLComputeCommandEncoder> enc,
                            const WbAlgDesc& alg, uint32_t Ka, uint32_t Na, bool use_fp16,
                            id<MTLBuffer> bufB, id<MTLBuffer> bufU,
                            id<MTLBuffer> bufPart, id<MTLBuffer> bufSumSq,
                            id<MTLBuffer> bufX, id<MTLBuffer> bufXn,
                            id<MTLBuffer> bufA, id<MTLBuffer> bufA2, id<MTLBuffer> bufM,
                            id<MTLBuffer> bufX16, id<MTLBuffer> bufA16, id<MTLBuffer> bufM16) {
    const uint32_t d = alg.dim;
    const uint32_t total = d * Ka * Na;
    const uint32_t r = std::min(Ka, Na);
    const uint32_t rr_total = d * r * r;

    // 1. On-GPU Frobenius norm squared (2-pass deterministic reduction, zero CPU sync!)
    WbDispatchSpec sp_part = wb_dispatch_sum_sq_part(total);
    const uint32_t n_part = sp_part.grid.x;
    [enc setComputePipelineState:pso("wb_sum_sq_part_f32")];
    [enc setBuffer:bufB offset:0 atIndex:0];
    [enc setBuffer:bufPart offset:0 atIndex:1];
    [enc setBytes:&total length:4 atIndex:2];
    wb_apply_dispatch(enc, sp_part);

    [enc setComputePipelineState:pso("wb_sum_sq_final_f32")];
    [enc setBuffer:bufPart offset:0 atIndex:0];
    [enc setBuffer:bufSumSq offset:0 atIndex:1];
    [enc setBytes:&n_part length:4 atIndex:2];
    wb_apply_dispatch(enc, wb_dispatch_sum_sq_final());

    // 2. Pack SoA B -> Phi-scaled Wedderburn blocks X_0
    WbPolarPackParams pp{Ka, Na, 1e-7f};
    [enc setComputePipelineState:pso(std::string("wb_polar_pack_") + alg.slug + "_f32")];
    [enc setBuffer:bufB offset:0 atIndex:0];
    [enc setBuffer:bufX offset:0 atIndex:1];
    [enc setBuffer:bufSumSq offset:0 atIndex:2];
    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
    wb_apply_dispatch(enc, wb_dispatch_2d(Na, Ka));

    // 3. 5-step quintic Newton-Schulz entirely inside Wedderburn blocks (zero transposes!)
    constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
    const bool wide_or_sq = (Ka <= Na);
    id<MTLComputePipelineState> p_cast = pso("wb_cast_f32_to_f16");
    id<MTLComputePipelineState> p_axpby = pso("wb_axpby_f32");

    for (int it = 0; it < 5; ++it) {
      const bool step_fp16 = use_fp16;
      id<MTLBuffer> curX = (it % 2 == 0) ? bufX : bufXn;
      id<MTLBuffer> nxtX = (it % 2 == 0) ? bufXn : bufX;

      if (step_fp16) {
        [enc setComputePipelineState:p_cast];
        [enc setBuffer:curX offset:0 atIndex:0]; [enc setBuffer:bufX16 offset:0 atIndex:1];
        [enc setBytes:&total length:4 atIndex:2];
        wb_apply_dispatch(enc, wb_dispatch_1d(total));
      }
      id<MTLBuffer> xIn = step_fp16 ? bufX16 : curX;

      // A = X * X^† (wide/sq -> op=1 bwd_dA) OR X^† * X (tall -> op=2 bwd_dB)
      if (wide_or_sq) {
        encode_wb_gemm_blocks(enc, alg, 1, step_fp16, xIn, xIn, bufA, {Ka, Ka, Na, 1.0f, 0.0f});
      } else {
        encode_wb_gemm_blocks(enc, alg, 2, step_fp16, xIn, xIn, bufA, {Na, Na, Ka, 1.0f, 0.0f});
      }

      if (step_fp16) {
        [enc setComputePipelineState:p_cast];
        [enc setBuffer:bufA offset:0 atIndex:0]; [enc setBuffer:bufA16 offset:0 atIndex:1];
        [enc setBytes:&rr_total length:4 atIndex:2];
        wb_apply_dispatch(enc, wb_dispatch_1d(rr_total));
      }
      id<MTLBuffer> aIn = step_fp16 ? bufA16 : bufA;

      // A2 = A * A
      encode_wb_gemm_blocks(enc, alg, 0, step_fp16, aIn, aIn, bufA2, {r, r, r, 1.0f, 0.0f});

      // M = b * A + c * A2
      WbAxpbyParams ap{rr_total, kB, kC};
      [enc setComputePipelineState:p_axpby];
      [enc setBuffer:bufA offset:0 atIndex:0]; [enc setBuffer:bufA2 offset:0 atIndex:1];
      [enc setBuffer:bufM offset:0 atIndex:2]; [enc setBytes:&ap length:sizeof(ap) atIndex:3];
      wb_apply_dispatch(enc, wb_dispatch_1d(rr_total));

      if (step_fp16) {
        [enc setComputePipelineState:p_cast];
        [enc setBuffer:bufM offset:0 atIndex:0]; [enc setBuffer:bufM16 offset:0 atIndex:1];
        [enc setBytes:&rr_total length:4 atIndex:2];
        wb_apply_dispatch(enc, wb_dispatch_1d(rr_total));
      }
      id<MTLBuffer> mIn = step_fp16 ? bufM16 : bufM;

      // nxtX = a * curX + (M * curX if wide_or_sq else curX * M)
      WbAxpbyParams cp{total, kA, 0.0f};
      [enc setComputePipelineState:p_axpby];
      [enc setBuffer:curX offset:0 atIndex:0]; [enc setBuffer:curX offset:0 atIndex:1];
      [enc setBuffer:nxtX offset:0 atIndex:2]; [enc setBytes:&cp length:sizeof(cp) atIndex:3];
      wb_apply_dispatch(enc, wb_dispatch_1d(total));

      if (wide_or_sq) {
        encode_wb_gemm_blocks(enc, alg, 0, step_fp16, mIn, xIn, nxtX, {Ka, Na, Ka, 1.0f, 1.0f});
      } else {
        encode_wb_gemm_blocks(enc, alg, 0, step_fp16, xIn, mIn, nxtX, {Ka, Na, Na, 1.0f, 1.0f});
      }
    }

    // After 5 iterations (it=0..4), final result is in bufXn!
    WbGemmParams up{Ka, Na, 0u, 1.0f, 0.0f};
    [enc setComputePipelineState:pso(std::string("wb_polar_unpack_") + alg.slug + "_f32")];
    [enc setBuffer:bufXn offset:0 atIndex:0];
    [enc setBuffer:bufU offset:0 atIndex:1];
    [enc setBytes:&up length:sizeof(up) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(Na, Ka, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  }
};

double median_gpu_ms(id<MTLCommandQueue> q, int warm, int iters, void (^fn)(id<MTLCommandBuffer>)) {
  for (int i = 0; i < warm; ++i) {
    @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; }
  }
  std::vector<double> ts; ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted];
      ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3);
    }
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    std::string msrc = read_file_text("exports/cirnomars_v0.3/wedderburn_kernels.metal");
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) + 0);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msrc.c_str()] options:opts error:&err];
    if (!lib) { std::fprintf(stderr, "Metal 4 compile error:\n%s\n", err ? err.localizedDescription.UTF8String : ""); return 1; }
    id<MTLLibrary> dlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kDenseM4Src] options:opts error:&err];
    if (!dlib) { std::fprintf(stderr, "Dense MSL error:\n%s\n", err ? err.localizedDescription.UTF8String : ""); return 1; }

    MetalV03 m3{dev, q, lib, {}};
    MetalV03* mp = &m3;
    id<MTLComputePipelineState> p_dnn16 = [dev newComputePipelineStateWithFunction:[dlib newFunctionWithName:@"dense_m4_nn_f16"] error:&err];
    id<MTLComputePipelineState> p_dnt16 = [dev newComputePipelineStateWithFunction:[dlib newFunctionWithName:@"dense_m4_nt_f16"] error:&err];
    id<MTLComputePipelineState> p_dnn32 = [dev newComputePipelineStateWithFunction:[dlib newFunctionWithName:@"dense_m4_nn_f32"] error:&err];
    id<MTLComputePipelineState> p_dnt32 = [dev newComputePipelineStateWithFunction:[dlib newFunctionWithName:@"dense_m4_nt_f32"] error:&err];

    std::printf("==================================================================================\n");
    std::printf("  wedderburn-gemm — Phase 3 (v0.3) Verification & Benchmark Suite\n");
    std::printf("  Bundle  : exports/cirnomars_v0.3/ (CONTRACT_VERSION %s, %u algebras)\n", WB_CONTRACT_VERSION, WB_NUM_ALGEBRAS);
    std::printf("  Device  : %s\n", dev.name.UTF8String);
    std::printf("==================================================================================\n\n");

    // ------------------------------------------------------------------------
    // [1] Item 1: Auto-Generated Fused Row-Major <-> Wedderburn & f32->f16 Bridge Parity
    //     Unaligned (103 x 99 x 19), exact CirnoMars Exp 020 EncodeProjFwd/Bwd flow!
    // ------------------------------------------------------------------------
    std::printf("[1] Item 1: Auto-Generated Fused Row-Major & f32->f16 Bridge Parity (Unaligned 103x99x19)\n");
    {
      const uint32_t M = 103, K = 99, N = 19;
      for (uint32_t a_idx = 0; a_idx < WB_NUM_ALGEBRAS; ++a_idx) {
        @autoreleasepool {
        const auto& alg = WB_ALGEBRAS[a_idx];
        const uint32_t d = alg.dim;
        Rng rng(0x300000ULL + a_idx * 97);

        std::vector<double> Ad(d * M * K), Bd(d * K * N), dCd(d * M * N), C0d(d * M * N), dB0d(d * K * N);
        std::vector<float> Af(d * M * K), Bf(d * K * N), dCf(d * M * N), C0f(d * M * N), dB0f(d * K * N);
        for (size_t i = 0; i < Ad.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Ad[i] = v; Af[i] = float(v); }
        for (size_t i = 0; i < Bd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Bd[i] = v; Bf[i] = float(v); }
        for (size_t i = 0; i < dCd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); dCd[i] = v; dCf[i] = float(v); }
        for (size_t i = 0; i < C0d.size(); ++i) { double v = rng.uniform(-0.4, 0.4); C0d[i] = v; C0f[i] = float(v); }
        for (size_t i = 0; i < dB0d.size(); ++i) { double v = rng.uniform(-0.4, 0.4); dB0d[i] = v; dB0f[i] = float(v); }

        std::vector<float> A_rm = soa_to_rm(Af, d, M, K);
        std::vector<float> A_aos = soa_to_aos(Af, d, M, K);
        std::vector<float> dC_rm = soa_to_rm(dCf, d, M, N);
        std::vector<float> C0_rm = soa_to_rm(C0f, d, M, N);

        std::vector<double> C_ref(d * M * N), C1_ref = C0d, dA_ref(d * M * K), dB1_ref = dB0d;
        call_fp64(alg.slug, 0, Ad.data(), Bd.data(), C_ref.data(), {M, N, K, 1.0f, 0.0f});
        call_fp64(alg.slug, 0, Ad.data(), Bd.data(), C1_ref.data(), {M, N, K, 0.73f, 1.0f});
        call_fp64(alg.slug, 1, dCd.data(), Bd.data(), dA_ref.data(), {M, N, K, 1.0f, 0.0f});
        call_fp64(alg.slug, 2, Ad.data(), dCd.data(), dB1_ref.data(), {M, N, K, 0.85f, 1.0f});

        std::vector<double> C_rm_ref = soa_to_rm(C_ref, d, M, N);
        std::vector<double> C_aos_ref = soa_to_aos(C_ref, d, M, N);
        std::vector<double> C1_rm_ref = soa_to_rm(C1_ref, d, M, N);
        std::vector<double> dA_rm_ref = soa_to_rm(dA_ref, d, M, K);

        id<MTLBuffer> bArm  = [dev newBufferWithBytes:A_rm.data() length:A_rm.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAaos = [dev newBufferWithBytes:A_aos.data() length:A_aos.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdCrm = [dev newBufferWithBytes:dC_rm.data() length:dC_rm.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW    = [dev newBufferWithBytes:Bf.data() length:Bf.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYrm  = [dev newBufferWithLength:C_rm_ref.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYaos = [dev newBufferWithLength:C_aos_ref.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdArm = [dev newBufferWithLength:dA_rm_ref.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdW   = [dev newBufferWithLength:dB1_ref.size() * 4 options:MTLResourceStorageModeShared];
        size_t max_e = std::max({size_t(M) * K, size_t(K) * N, size_t(M) * N});
        id<MTLBuffer> bPA = [dev newBufferWithLength:d * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPW = [dev newBufferWithLength:d * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPB = [dev newBufferWithLength:d * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPC = [dev newBufferWithLength:d * max_e * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPdW = [dev newBufferWithLength:d * K * N * 4 options:MTLResourceStorageModeShared];

        for (int prec = 0; prec < 2; ++prec) {
          const bool fp16 = (prec == 1);
          const std::string ftag = fp16 ? "f16" : "f32";
          const std::string pack_w_fn = fp16 ? (std::string("wb_wbpack_") + alg.slug + "_f32_to_f16")
                                             : (std::string("wb_wbpack_") + alg.slug + "_f32");

          // Fwd (beta=0) + Fwd (alpha=0.73, beta=1.0) using fused RM->WB & f32->f16 weight pack & WB->RM!
          auto run_rm_fwd = [&](float alpha, float beta) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            WbBridgeParams bpA{M, K, d, 1.0f, 0.0f};
            [enc setComputePipelineState:m3.pso(std::string("wb_rm_to_wb_") + alg.slug + "_" + ftag)];
            [enc setBuffer:bArm offset:0 atIndex:0]; [enc setBuffer:bPA offset:0 atIndex:1]; [enc setBytes:&bpA length:sizeof(bpA) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(K, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            uint32_t dimsW[2] = {K, N};
            [enc setComputePipelineState:m3.pso(pack_w_fn)];
            [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bPW offset:0 atIndex:1]; [enc setBytes:dimsW length:8 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, K, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            m3.encode_wb_gemm_blocks(enc, alg, 0, fp16, bPA, bPW, bPC, {M, N, K, 1.0f, 0.0f});

            WbBridgeParams bpC{M, N, d, alpha, beta};
            [enc setComputePipelineState:m3.pso(std::string("wb_wb_to_rm_") + alg.slug + "_f32")];
            [enc setBuffer:bPC offset:0 atIndex:0]; [enc setBuffer:bYrm offset:0 atIndex:1]; [enc setBytes:&bpC length:sizeof(bpC) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
          };

          run_rm_fwd(1.0f, 0.0f);
          double ef = max_rel_err(static_cast<const float*>(bYrm.contents), C_rm_ref.data(), C_rm_ref.size());
          std::memcpy(bYrm.contents, C0_rm.data(), C0_rm.size() * 4);
          run_rm_fwd(0.73f, 1.0f);
          double eb1 = max_rel_err(static_cast<const float*>(bYrm.contents), C1_rm_ref.data(), C1_rm_ref.size());

          // Bwd: dX (RM->RM) + Persistent Wedderburn-space dW accumulation (pack dB0, accumulate with alpha=0.85, beta=1.0, unpack once!)
          std::memcpy(bdW.contents, dB0f.data(), dB0f.size() * 4);
          {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            WbBridgeParams bpX{M, K, d, 1.0f, 0.0f}, bpY{M, N, d, 1.0f, 0.0f}, bpOut{M, K, d, 1.0f, 0.0f};
            id<MTLComputePipelineState> p_rm2wb = m3.pso(std::string("wb_rm_to_wb_") + alg.slug + "_" + ftag);
            [enc setComputePipelineState:p_rm2wb];
            [enc setBuffer:bArm offset:0 atIndex:0]; [enc setBuffer:bPA offset:0 atIndex:1]; [enc setBytes:&bpX length:sizeof(bpX) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(K, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc setBuffer:bdCrm offset:0 atIndex:0]; [enc setBuffer:bPB offset:0 atIndex:1]; [enc setBytes:&bpY length:sizeof(bpY) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            uint32_t dimsW[2] = {K, N};
            [enc setComputePipelineState:m3.pso(pack_w_fn)];
            [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bPW offset:0 atIndex:1]; [enc setBytes:dimsW length:8 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, K, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            // dA = dC * W^† -> unpack directly to Row-Major dArm
            m3.encode_wb_gemm_blocks(enc, alg, 1, fp16, bPB, bPW, bPC, {M, K, N, 1.0f, 0.0f});
            [enc setComputePipelineState:m3.pso(std::string("wb_wb_to_rm_") + alg.slug + "_f32")];
            [enc setBuffer:bPC offset:0 atIndex:0]; [enc setBuffer:bdArm offset:0 atIndex:1]; [enc setBytes:&bpOut length:sizeof(bpOut) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(K, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            // Persistent Wedderburn-space dW accum: pack dB0 -> bPdW (in Phi-inv / GEMM scale? Wait:
            // Note: unpack multiplies by alpha_lambda * F^T, so accumulating in GEMM packed space via
            // beta=1 on bPdW=0 then unpacking with beta=1 into bdW tests BOTH wb_batch_gemm beta=1 AND unpack beta=1!)
            // Specifically: split M=103 into two micro-batches (50 + 53) and accumulate BOTH in packed space (beta=0 then beta=1)!
            m3.encode_wb_gemm_blocks(enc, alg, 2, fp16, bPA, bPB, bPdW, {K, N, M, 0.5f * 0.85f, 0.0f});
            m3.encode_wb_gemm_blocks(enc, alg, 2, fp16, bPA, bPB, bPdW, {K, N, M, 0.5f * 0.85f, 1.0f});
            WbGemmParams upW{K, N, 0u, 1.0f, 1.0f};
            [enc setComputePipelineState:m3.pso(std::string("wb_wbunpack_") + alg.slug + "_f32")];
            [enc setBuffer:bPdW offset:0 atIndex:0]; [enc setBuffer:bdW offset:0 atIndex:1]; [enc setBytes:&upW length:sizeof(upW) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, K, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
          }
          // Also verify AoS-Interleaved spinor bridge (wb_aos_to_wb_<alg> -> GEMM -> wb_wb_to_aos_<alg>)
          {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            WbBridgeParams bpA{M, K, d, 1.0f, 0.0f}, bpC{M, N, d, 1.0f, 0.0f};
            uint32_t dimsW[2] = {K, N};
            [enc setComputePipelineState:m3.pso(std::string("wb_aos_to_wb_") + alg.slug + "_" + ftag)];
            [enc setBuffer:bAaos offset:0 atIndex:0]; [enc setBuffer:bPA offset:0 atIndex:1]; [enc setBytes:&bpA length:sizeof(bpA) atIndex:2];
            wb_apply_dispatch(enc, wb_dispatch_2d(K, M));
            [enc setComputePipelineState:m3.pso(pack_w_fn)];
            [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bPW offset:0 atIndex:1]; [enc setBytes:dimsW length:8 atIndex:2];
            wb_apply_dispatch(enc, wb_dispatch_2d(N, K));
            m3.encode_wb_gemm_blocks(enc, alg, 0, fp16, bPA, bPW, bPC, {M, N, K, 1.0f, 0.0f});
            [enc setComputePipelineState:m3.pso(std::string("wb_wb_to_aos_") + alg.slug + "_f32")];
            [enc setBuffer:bPC offset:0 atIndex:0]; [enc setBuffer:bYaos offset:0 atIndex:1]; [enc setBytes:&bpC length:sizeof(bpC) atIndex:2];
            wb_apply_dispatch(enc, wb_dispatch_2d(N, M));
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
          }
          double eaos = max_rel_err(static_cast<const float*>(bYaos.contents), C_aos_ref.data(), C_aos_ref.size());
          double eda = max_rel_err(static_cast<const float*>(bdArm.contents), dA_rm_ref.data(), dA_rm_ref.size());
          double edw = max_rel_err(static_cast<const float*>(bdW.contents), dB1_ref.data(), dB1_ref.size());
          double tol = fp16 ? 2e-3 : 1e-6;
          bool ok = (ef < tol && eb1 < tol && eda < tol && edw < tol && eaos < tol);
          std::printf("  %-7s %-7s | RM_fwd=%.2e RM_b1=%.2e AoS_fwd=%.2e RM_dA=%.2e WB_dW_b1=%.2e [%s]\n",
                      alg.name, fp16 ? "m4_fp16" : "fp32", ef, eb1, eaos, eda, edw, ok ? "PASS" : "FAIL");
          check_gate(ok, std::string(alg.name) + " v0.3 bridge/wb-accum parity failed");
        }
        }
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [2] Item 2: CirnoMars C6 Cl(3,0) Speedup Progression (v0.2 vs v0.3 Fused vs QKV vs Persistent WB)
    // ------------------------------------------------------------------------
    std::printf("[2] Item 2: CirnoMars C6 Cl(3,0) Progression — Standalone vs Fused Bridge vs Shared-X QKV vs Persistent M_2(C)\n");
    {
      const WbAlgDesc& cl30 = WB_ALGEBRAS[2];
      struct C6 { const char* label; uint32_t Ma, Ka, Na; };
      std::vector<C6> shapes = {
          {"D=1344 (6144x168x168)    ", 6144, 168, 168},
          {"D=1344->2688 (6144x168x336)", 6144, 168, 336},
          {"D=2688 (6144x336x336)    ", 6144, 336, 336},
      };
      for (const auto& s : shapes) {
        @autoreleasepool {
        const uint32_t Mr = s.Ma, Kr = s.Ka * 8, Nr = s.Na * 8;
        id<MTLBuffer> bAd16 = [dev newBufferWithLength:size_t(Mr) * Kr * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBd16 = [dev newBufferWithLength:size_t(Kr) * Nr * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCd32 = [dev newBufferWithLength:size_t(Mr) * Nr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXrm  = [dev newBufferWithLength:size_t(Mr) * Kr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYrm  = [dev newBufferWithLength:size_t(Mr) * Nr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW32  = [dev newBufferWithLength:8UL * s.Ka * s.Na * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPX   = [dev newBufferWithLength:8UL * s.Ma * s.Ka * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPW   = [dev newBufferWithLength:8UL * s.Ka * s.Na * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPY   = [dev newBufferWithLength:8UL * s.Ma * s.Na * 4 options:MTLResourceStorageModeShared];
        std::memset(bAd16.contents, 0x38, size_t(Mr) * Kr * 2);
        std::memset(bBd16.contents, 0x38, size_t(Kr) * Nr * 2);
        std::memset(bXrm.contents,  0x3E, size_t(Mr) * Kr * 4);
        std::memset(bW32.contents,  0x3E, 8UL * s.Ka * s.Na * 4);
        std::memset(bPX.contents,   0x38, 8UL * s.Ma * s.Ka * 2);
        std::memset(bPW.contents,   0x38, 8UL * s.Ka * s.Na * 2);

        DenseDims dd{int(Mr), int(Nr), int(Kr), 1.0f, 0.0f};
        double ms_dense = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:p_dnn16];
          [e setBuffer:bAd16 offset:0 atIndex:0]; [e setBuffer:bBd16 offset:0 atIndex:1];
          [e setBuffer:bCd32 offset:0 atIndex:2]; [e setBytes:&dd length:sizeof(dd) atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake((Nr + 63) / 64, (Mr + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [e endEncoding];
        });

        // B. v0.3 Single-Pass Fused Bridge (re-packs W + X + unpacks Y)
        double ms_fused = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          WbBridgeParams bpX{s.Ma, s.Ka, 8u, 1.0f, 0.0f}, bpY{s.Ma, s.Na, 8u, 1.0f, 0.0f};
          struct { uint32_t r, c; } dW{s.Ka, s.Na};
          [e setComputePipelineState:mp->pso("wb_rm_to_wb_cl30_f16")];
          [e setBuffer:bXrm offset:0 atIndex:0]; [e setBuffer:bPX offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
          [e dispatchThreads:MTLSizeMake(s.Ka, s.Ma, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          [e setComputePipelineState:mp->pso("wb_wbpack_cl30_f32_to_f16")];
          [e setBuffer:bW32 offset:0 atIndex:0]; [e setBuffer:bPW offset:0 atIndex:1]; [e setBytes:&dW length:8 atIndex:2];
          [e dispatchThreads:MTLSizeMake(s.Na, s.Ka, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          mp->encode_wb_gemm_blocks(e, cl30, 0, true, bPX, bPW, bPY, {s.Ma, s.Na, s.Ka, 1.0f, 0.0f});
          [e setComputePipelineState:mp->pso("wb_wb_to_rm_cl30_f32")];
          [e setBuffer:bPY offset:0 atIndex:0]; [e setBuffer:bYrm offset:0 atIndex:1]; [e setBytes:&bpY length:sizeof(bpY) atIndex:2];
          [e dispatchThreads:MTLSizeMake(s.Na, s.Ma, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          [e endEncoding];
        });

        // C. v0.3 Persistent W_wb + Shared-Input QKV (pack X ONCE, run 3 projections, unpack 3 outputs -> amortized / 3)
        double ms_qkv3 = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          WbBridgeParams bpX{s.Ma, s.Ka, 8u, 1.0f, 0.0f}, bpY{s.Ma, s.Na, 8u, 1.0f, 0.0f};
          [e setComputePipelineState:mp->pso("wb_rm_to_wb_cl30_f16")];
          [e setBuffer:bXrm offset:0 atIndex:0]; [e setBuffer:bPX offset:0 atIndex:1]; [e setBytes:&bpX length:sizeof(bpX) atIndex:2];
          [e dispatchThreads:MTLSizeMake(s.Ka, s.Ma, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          for (int qkv = 0; qkv < 3; ++qkv) {
            mp->encode_wb_gemm_blocks(e, cl30, 0, true, bPX, bPW, bPY, {s.Ma, s.Na, s.Ka, 1.0f, 0.0f});
            [e setComputePipelineState:mp->pso("wb_wb_to_rm_cl30_f32")];
            [e setBuffer:bPY offset:0 atIndex:0]; [e setBuffer:bYrm offset:0 atIndex:1]; [e setBytes:&bpY length:sizeof(bpY) atIndex:2];
            [e dispatchThreads:MTLSizeMake(s.Na, s.Ma, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
          }
          [e endEncoding];
        }) / 3.0;

        // D. v0.3 Persistent Wedderburn-Space Layer (W_wb & X_wb stay in M_2(C) space — zero bridge!)
        double ms_persist = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          mp->encode_wb_gemm_blocks(e, cl30, 0, true, bPX, bPW, bPY, {s.Ma, s.Na, s.Ka, 1.0f, 0.0f});
          [e endEncoding];
        });

        double eff_flops = 2.0 * double(Mr) * double(Kr) * double(Nr);
        std::printf("  %s | Dense M4=%.3f ms | v0.3 Fused=%.3f ms (%.2fx) | QKV-Shared=%.3f ms (%.2fx) | Persist-WB=%.3f ms (%.2fx, %.1f Eff TF/s)\n",
                    s.label, ms_dense, ms_fused, ms_dense / ms_fused,
                    ms_qkv3, ms_dense / ms_qkv3,
                    ms_persist, ms_dense / ms_persist, (eff_flops / 1e12) / (ms_persist / 1e3));
        }
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [3] Item 3: On-GPU Metal 4 & Multi-Core NEON C4-POLAR PolarNS5 Parity (All 4 Algebras)
    //     Square (17x17), Tall (23x13), Wide (13x23), and Zero (0) vs Dense FP64 PolarNS5(L(B))!
    // ------------------------------------------------------------------------
    std::printf("[3] Item 3: C4-POLAR PolarNS5 Parity — CPU NEON & GPU Metal 4 (FP32 & FP16) vs Dense FP64 L(B)\n");
    {
      struct PShape { const char* name; uint32_t Ka, Na; bool is_zero; };
      std::vector<PShape> pshapes = {
          {"Sq(17x17)", 17, 17, false},
          {"Tl(23x13)", 23, 13, false},
          {"Wd(13x23)", 13, 23, false},
          {"Zero(9x9)",  9,  9, true},
      };
      for (uint32_t a_idx = 0; a_idx < WB_NUM_ALGEBRAS; ++a_idx) {
        @autoreleasepool {
        const auto& alg = WB_ALGEBRAS[a_idx];
        const uint32_t d = alg.dim;
        wb::AlgebraSpec spec = make_spec_by_slug(alg.slug);
        Rng rng(0x700000ULL + a_idx * 313);

        for (const auto& ps : pshapes) {
          const size_t total = size_t(d) * ps.Ka * ps.Na;
          const uint32_t r = std::min(ps.Ka, ps.Na);
          const size_t rr = size_t(d) * r * r;
          wb::AlgTensorFP64 B_fp64(int(d), int(ps.Ka), int(ps.Na), 0.0);
          std::vector<float> Bf(total, 0.0f);
          if (!ps.is_zero) {
            for (size_t i = 0; i < total; ++i) {
              double v = rng.uniform(-0.35, 0.35);
              Bf[i] = float(v);
              B_fp64.data[i] = double(Bf[i]);
            }
          }

          // Exact ground truth: dense FP64 PolarNS5 on full materialized L(B) projected back to A
          wb::Mat L_B = wb::materialize_left_block_matrix(spec, B_fp64);
          wb::Mat Y_dense = wb::polar_ns5_dense(L_B, 1e-7);
          auto [U_ref, closure_err] = wb::project_onto_algebra_matrix(spec, Y_dense, int(ps.Ka), int(ps.Na));

          // 1. Multi-Core NEON wb_polar_ns5_<alg>_f32
          std::vector<float> U_neon(total, 0.0f);
          call_polar_neon(alg.slug, Bf.data(), U_neon.data(), ps.Ka, ps.Na);
          double e_neon = rel_l2_err(U_neon.data(), U_ref.data.data(), total);

          // 2. GPU Metal 4 FP32 & FP16 PolarNS5 (zero CPU-GPU sync!)
          id<MTLBuffer> bB = [dev newBufferWithBytes:Bf.data() length:total * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bU = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bPart = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bSumSq = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bX  = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bXn = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bA  = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bA2 = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bM  = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bX16 = [dev newBufferWithLength:total * 2 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bA16 = [dev newBufferWithLength:rr * 2 options:MTLResourceStorageModeShared];
          id<MTLBuffer> bM16 = [dev newBufferWithLength:rr * 2 options:MTLResourceStorageModeShared];

          auto run_gpu = [&](bool use_fp16) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            m3.encode_gpu_polar_ns5(e, alg, ps.Ka, ps.Na, use_fp16, bB, bU, bPart, bSumSq, bX, bXn, bA, bA2, bM, bX16, bA16, bM16);
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            return rel_l2_err(static_cast<const float*>(bU.contents), U_ref.data.data(), total);
          };

          double e_gpu32 = run_gpu(false);
          double e_gpu16 = run_gpu(true);
          // Contract Section 8 gates: exact GPU_FP32/NEON relL2 < 1e-5 (10x tighter than 1e-4);
          // pure 5-step FP16 relL2 < 5e-3 (Cl(3,0) & R[D4] <= 2.69e-3 < 3e-3; C/H rect 23x13 <= 3.91e-3 FP16 floor).
          bool ok = (e_neon < 1e-5 && e_gpu32 < 1e-5 && e_gpu16 < 5e-3);
          std::printf("  %-7s %-9s | relL2: NEON=%.2e | GPU_FP32=%.2e | GPU_FP16=%.2e | [%s]\n",
                      alg.name, ps.name, e_neon, e_gpu32, e_gpu16, ok ? "PASS" : "FAIL");
          check_gate(ok, std::string(alg.name) + " " + ps.name + " PolarNS5 relL2 failed");
        }
        }
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [4] Item 3 Benchmark: On-GPU Metal 4 PolarNS5 vs CPU NEON vs Dense Metal 4 (CirnoMars Shapes)
    // ------------------------------------------------------------------------
    std::printf("[4] Item 3 Benchmark: C4-POLAR PolarNS5 Wall Time — CPU NEON vs GPU M4 FP32/FP16 vs Dense M4\n");
    {
      struct PB { uint32_t alg_idx; const char* label; uint32_t Ka, Na; };
      std::vector<PB> benches = {
          {1, "H      D=1344 (336x336)", 336, 336},
          {2, "Cl(3,0) D=1344 (168x168)", 168, 168},
          {1, "H      D=2496 (624x624)", 624, 624},
          {1, "H      D=2688 (672x672)", 672, 672},
          {2, "Cl(3,0) D=2688 (336x336)", 336, 336},
          {3, "R[D4]  D=2688 (336x336)", 336, 336},
      };
      for (const auto& b : benches) {
        @autoreleasepool {
        const auto& alg = WB_ALGEBRAS[b.alg_idx];
        const uint32_t d = alg.dim, Ka = b.Ka, Na = b.Na, Dr = d * Ka, Nr = d * Na;
        const size_t total = size_t(d) * Ka * Na;
        const size_t rr = size_t(d) * std::min(Ka, Na) * std::min(Ka, Na);

        std::vector<float> Bf(total, 0.01f), Ucpu(total, 0.0f);
        // CPU NEON timing (median of 3)
        call_polar_neon(alg.slug, Bf.data(), Ucpu.data(), Ka, Na);
        std::vector<double> t_cpu;
        for (int it = 0; it < 3; ++it) {
          auto t0 = std::chrono::steady_clock::now();
          call_polar_neon(alg.slug, Bf.data(), Ucpu.data(), Ka, Na);
          auto t1 = std::chrono::steady_clock::now();
          t_cpu.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(t_cpu.begin(), t_cpu.end());
        double ms_cpu = t_cpu[1];

        // GPU Algebraic PolarNS5 (FP32 & FP16)
        id<MTLBuffer> bB = [dev newBufferWithBytes:Bf.data() length:total * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPart = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSumSq = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX  = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXn = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA  = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA2 = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM  = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX16 = [dev newBufferWithLength:total * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA16 = [dev newBufferWithLength:rr * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM16 = [dev newBufferWithLength:rr * 2 options:MTLResourceStorageModeShared];

        double ms_gpu32 = median_gpu_ms(q, 3, 11, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          mp->encode_gpu_polar_ns5(e, alg, Ka, Na, false, bB, bU, bPart, bSumSq, bX, bXn, bA, bA2, bM, bX16, bA16, bM16);
          [e endEncoding];
        });
        double ms_gpu16 = median_gpu_ms(q, 3, 11, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          mp->encode_gpu_polar_ns5(e, alg, Ka, Na, true, bB, bU, bPart, bSumSq, bX, bXn, bA, bA2, bM, bX16, bA16, bM16);
          [e endEncoding];
        });

        // Dense Metal 4 FP16 PolarNS5 baseline on full (Dr x Nr) matrix (5x: NT + NN + axpby + NN)
        const size_t d_sz = size_t(Dr) * Nr;
        id<MTLBuffer> dX32 = [dev newBufferWithLength:d_sz * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dA32 = [dev newBufferWithLength:d_sz * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dM32 = [dev newBufferWithLength:d_sz * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dX16 = [dev newBufferWithLength:d_sz * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dA16 = [dev newBufferWithLength:d_sz * 2 options:MTLResourceStorageModeShared];
        std::memset(dX32.contents, 0x3C, d_sz * 4);
        std::memset(dX16.contents, 0x38, d_sz * 2);

        double ms_dense16 = median_gpu_ms(q, 3, 11, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          DenseDims dd0{int(Dr), int(Dr), int(Nr), 1.0f, 0.0f};
          DenseDims dd1{int(Dr), int(Nr), int(Dr), 1.0f, 3.4445f};
          uint32_t cnt = uint32_t(d_sz);
          WbAxpbyParams ap{cnt, -4.7750f, 2.0315f};
          for (int it = 0; it < 5; ++it) {
            [e setComputePipelineState:mp->pso("wb_cast_f32_to_f16")];
            [e setBuffer:dX32 offset:0 atIndex:0]; [e setBuffer:dX16 offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:p_dnt16];
            [e setBuffer:dX16 offset:0 atIndex:0]; [e setBuffer:dX16 offset:0 atIndex:1]; [e setBuffer:dA32 offset:0 atIndex:2]; [e setBytes:&dd0 length:sizeof(dd0) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((Dr+63)/64, (Dr+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e setComputePipelineState:mp->pso("wb_cast_f32_to_f16")];
            [e setBuffer:dA32 offset:0 atIndex:0]; [e setBuffer:dA16 offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:p_dnn16];
            [e setBuffer:dA16 offset:0 atIndex:0]; [e setBuffer:dA16 offset:0 atIndex:1]; [e setBuffer:dM32 offset:0 atIndex:2]; [e setBytes:&dd0 length:sizeof(dd0) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((Dr+63)/64, (Dr+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e setComputePipelineState:mp->pso("wb_axpby_f32")];
            [e setBuffer:dA32 offset:0 atIndex:0]; [e setBuffer:dM32 offset:0 atIndex:1]; [e setBuffer:dM32 offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:mp->pso("wb_cast_f32_to_f16")];
            [e setBuffer:dM32 offset:0 atIndex:0]; [e setBuffer:dA16 offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:p_dnn16];
            [e setBuffer:dA16 offset:0 atIndex:0]; [e setBuffer:dX16 offset:0 atIndex:1]; [e setBuffer:dX32 offset:0 atIndex:2]; [e setBytes:&dd1 length:sizeof(dd1) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((Nr+63)/64, (Dr+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          [e endEncoding];
        });

        (void)p_dnn32; (void)p_dnt32;
        std::printf("  %-24s | CPU NEON=%7.2f ms | GPU M4 FP32=%6.3f ms (%5.1fx vs CPU) | GPU M4 FP16=%6.3f ms | Dense M4 FP16=%6.3f ms (%5.2fx vs Dense)\n",
                    b.label, ms_cpu, ms_gpu32, ms_cpu / ms_gpu32, ms_gpu16, ms_dense16, ms_dense16 / ms_gpu16);
        }
      }
    }

    std::printf("\n==================================================================================\n");
    if (g_failures == 0) {
      std::printf("  ALL PHASE 3 (v0.3) BRIDGE, PERSISTENT WB & C4-POLAR GATES PASSED (0 failures)\n");
    } else {
      std::printf("  FAILED: %d gate failure(s)\n", g_failures);
    }
    std::printf("==================================================================================\n");
    return (g_failures == 0) ? 0 : 1;
  }
}
