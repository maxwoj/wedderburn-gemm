// wedderburn-gemm — Phase 2B Unified 4-Algebra Verification & Reproduction Suite
// Origin: [OUR IDEA: wedderburn-gemm]
// Clean-room reproduction & Apple M5 Pro Metal 4 extension of @ElliotHaisee's
// finite-dimensional algebra compiler (C, H, Cl(3,0), R[D4]) consuming ONLY
// the standalone generated bundle in exports/cirnomars_v0.2/.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.2/wedderburn_abi.h"
#include "../exports/cirnomars_v0.2/wedderburn_cpu.h"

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
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

double max_rel_err(const float* got, const double* ref, size_t n) {
  double max_abs = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < n; ++i) {
    max_abs = std::max(max_abs, std::abs(double(got[i]) - ref[i]));
    max_ref = std::max(max_ref, std::abs(ref[i]));
  }
  return max_abs / std::max(1.0, max_ref);
}

double dot_f32(const float* a, const float* b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]);
  return s;
}

double dot_f16_f32(const __fp16* a, const float* b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]);
  return s;
}

double norm_f32(const float* a, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(a[i]);
  return std::sqrt(s);
}

double norm_f16(const __fp16* a, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(a[i]);
  return std::sqrt(s);
}

// Generic FP64 / NEON dispatchers by slug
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

void call_neon(const std::string& slug, int op, const float* A, const float* B, float* C, const WbGemmParams& p) {
  if (slug == "c") {
    if (op == 0) wb_cpu::wb_gemm_fwd_c_neon(A, B, C, p);
    else if (op == 1) wb_cpu::wb_gemm_bwd_dA_c_neon(A, B, C, p);
    else wb_cpu::wb_gemm_bwd_dB_c_neon(A, B, C, p);
  } else if (slug == "h") {
    if (op == 0) wb_cpu::wb_gemm_fwd_h_neon(A, B, C, p);
    else if (op == 1) wb_cpu::wb_gemm_bwd_dA_h_neon(A, B, C, p);
    else wb_cpu::wb_gemm_bwd_dB_h_neon(A, B, C, p);
  } else if (slug == "cl30") {
    if (op == 0) wb_cpu::wb_gemm_fwd_cl30_neon(A, B, C, p);
    else if (op == 1) wb_cpu::wb_gemm_bwd_dA_cl30_neon(A, B, C, p);
    else wb_cpu::wb_gemm_bwd_dB_cl30_neon(A, B, C, p);
  } else if (slug == "d4") {
    if (op == 0) wb_cpu::wb_gemm_fwd_d4_neon(A, B, C, p);
    else if (op == 1) wb_cpu::wb_gemm_bwd_dA_d4_neon(A, B, C, p);
    else wb_cpu::wb_gemm_bwd_dB_d4_neon(A, B, C, p);
  }
}

static const char* kDenseM4Src = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct DenseDims { int M, N, K; };
template <typename TIn>
inline void run_d(device TIn* A, device TIn* B, device float* C, DenseDims d, uint2 tgid) {
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device TIn, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(d.K, d.M));
  auto tB = tensor<device TIn, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(d.N, d.K));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(d.N, d.M));
  auto sA = tA.slice(0, int(tgid.y) * 64);
  auto sB = tB.slice(int(tgid.x) * 64, 0);
  auto sC = tC.slice(int(tgid.x) * 64, int(tgid.y) * 64);
  op.run(sA, sB, sC);
}
kernel void dense_m4_f16(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) { run_d<half>(A, B, C, d, tgid); }
kernel void dense_m4_f32(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) { run_d<float>(A, B, C, d, tgid); }
)";
struct DenseDims { int32_t M, N, K; };

enum class PrecMode { FP32, FP32_MINMUL, SG_FP16, M4_FP16, M4_FP16_MINMUL };
const char* prec_name(PrecMode m) {
  switch (m) {
    case PrecMode::FP32: return "fp32";
    case PrecMode::FP32_MINMUL: return "fp32_minmul";
    case PrecMode::SG_FP16: return "sg_fp16";
    case PrecMode::M4_FP16: return "m4_fp16";
    case PrecMode::M4_FP16_MINMUL: return "m4_fp16_minmul";
  }
  return "?";
}
bool is_fp16_mode(PrecMode m) { return m == PrecMode::SG_FP16 || m == PrecMode::M4_FP16 || m == PrecMode::M4_FP16_MINMUL; }
bool is_minmul_mode(PrecMode m) { return m == PrecMode::FP32_MINMUL || m == PrecMode::M4_FP16_MINMUL; }

struct MetalRunner {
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

  // Generic compiler-metadata-driven Metal encoder for ANY algebra (direct leaf OR packed Wedderburn!)
  // op: 0 = fwd (NN), 1 = bwd_dA (NT), 2 = bwd_dB (TN)
  // For packed algebras: workA/workB hold 1:1 packed inputs, workC holds 1:1 packed FP32 output.
  // For minmul leaves (3M/8M): mm0/mm1/mmQ hold R-plane workspace.
  void encode_leaf(id<MTLComputeCommandEncoder> enc,
                   const std::string& leaf_slug, uint32_t leaf_d, uint32_t leaf_mm_rank,
                   int op, PrecMode mode,
                   id<MTLBuffer> bufA, NSUInteger offA,
                   id<MTLBuffer> bufB, NSUInteger offB,
                   id<MTLBuffer> bufC, NSUInteger offC,
                   const WbGemmParams& par,
                   id<MTLBuffer> mm0, id<MTLBuffer> mm1, id<MTLBuffer> mmQ) {
    const std::string op_str = (op == 0) ? "fwd" : (op == 1 ? "bwd_dA" : "bwd_dB");
    const std::string trans_str = (op == 0) ? "nn" : (op == 1 ? "nt" : "tn");
    const bool fp16 = is_fp16_mode(mode);
    const std::string ftag = fp16 ? "f16" : "f32";

    if (is_minmul_mode(mode)) {
      const char* p0 = (op == 0) ? "U" : (op == 1 ? "W" : "U");
      const char* p1 = (op == 0) ? "V" : (op == 1 ? "V" : "W");
      const char* rW = (op == 0) ? "W" : (op == 1 ? "U" : "V");
      uint32_t e0 = par.M * par.K;
      uint32_t e1 = par.K * par.N;
      uint32_t eOut = par.M * par.N;

      [enc setComputePipelineState:pso(std::string("wb_prep_") + p0 + "_" + leaf_slug + "_" + ftag)];
      [enc setBuffer:bufA offset:offA atIndex:0];
      [enc setBuffer:mm0 offset:0 atIndex:1];
      [enc setBytes:&e0 length:sizeof(e0) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(e0, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso(std::string("wb_prep_") + p1 + "_" + leaf_slug + "_" + ftag)];
      [enc setBuffer:bufB offset:offB atIndex:0];
      [enc setBuffer:mm1 offset:0 atIndex:1];
      [enc setBytes:&e1 length:sizeof(e1) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(e1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:pso("wb_batch_gemm_" + trans_str + "_" + ftag)];
      [enc setBuffer:mm0 offset:0 atIndex:0];
      [enc setBuffer:mm1 offset:0 atIndex:1];
      [enc setBuffer:mmQ offset:0 atIndex:2];
      [enc setBytes:&par length:sizeof(par) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(par.N, 64), wb_ceil_div(par.M, 64), leaf_mm_rank)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:pso(std::string("wb_recombine_") + rW + "_" + leaf_slug + "_f32")];
      [enc setBuffer:mmQ offset:0 atIndex:0];
      [enc setBuffer:bufC offset:offC atIndex:1];
      [enc setBytes:&par length:sizeof(par) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(eOut, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      const std::string ptag = (mode == PrecMode::FP32) ? "fp32"
                             : (mode == PrecMode::SG_FP16 ? "sg_fp16" : "m4_fp16");
      const uint32_t tile = (mode == PrecMode::SG_FP16) ? 32U : 64U;
      [enc setComputePipelineState:pso("wb_gemm_" + op_str + "_" + leaf_slug + "_" + ptag)];
      [enc setBuffer:bufA offset:offA atIndex:0];
      [enc setBuffer:bufB offset:offB atIndex:1];
      [enc setBuffer:bufC offset:offC atIndex:2];
      [enc setBytes:&par length:sizeof(par) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(par.N, tile), wb_ceil_div(par.M, tile), leaf_d)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  }

  void encode_alg(id<MTLComputeCommandEncoder> enc,
                  const WbAlgDesc& alg, int op, PrecMode mode,
                  id<MTLBuffer> in0, id<MTLBuffer> in1, id<MTLBuffer> out,
                  const WbGemmParams& par,
                  id<MTLBuffer> pack0, id<MTLBuffer> pack1, id<MTLBuffer> packOut,
                  id<MTLBuffer> mm0, id<MTLBuffer> mm1, id<MTLBuffer> mmQ) {
    if (alg.direct_leaf) {
      encode_leaf(enc, alg.slug, alg.dim, alg.minmul_rank, op, mode,
                  in0, 0, in1, 0, out, 0, par, mm0, mm1, mmQ);
      return;
    }

    // General Packed Block-Wedderburn execution: Pack(in0), Pack(in1) -> Block Group GEMMs -> Unpack(out)!
    const bool fp16 = is_fp16_mode(mode);
    const std::string ftag = fp16 ? "f16" : "f32";
    const size_t elem_in = fp16 ? 2 : 4;
    const std::string trans_str = (op == 0) ? "nn" : (op == 1 ? "nt" : "tn");

    // Input matrix shapes before transpose:
    //   op=0 (fwd NN):   in0=[M, K], in1=[K, N], out=[M, N]
    //   op=1 (bwd_dA NT): in0=[M, K] (dC is M x N -> par.K=N), in1=[N, K] (B is K_orig x N -> par.N=K_orig, par.K=N)
    //   op=2 (bwd_dB TN): in0=[K, M] (A is M_orig x K_orig -> par.M=K_orig, par.K=M_orig), in1=[K, N] (dC is M_orig x N)
    uint32_t d0[2] = {(op == 2) ? par.K : par.M, (op == 2) ? par.M : par.K};
    uint32_t d1[2] = {(op == 1) ? par.N : par.K, (op == 1) ? par.K : par.N};

    id<MTLComputePipelineState> p_pack = pso(std::string("wb_wbpack_") + alg.slug + "_" + ftag);
    [enc setComputePipelineState:p_pack];
    [enc setBuffer:in0 offset:0 atIndex:0];
    [enc setBuffer:pack0 offset:0 atIndex:1];
    [enc setBytes:d0 length:sizeof(d0) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(d0[1], d0[0], 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

    [enc setComputePipelineState:p_pack];
    [enc setBuffer:in1 offset:0 atIndex:0];
    [enc setBuffer:pack1 offset:0 atIndex:1];
    [enc setBytes:d1 length:sizeof(d1) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(d1[1], d1[0], 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

    const size_t pA_elems = size_t(par.M) * par.K;
    const size_t pB_elems = size_t(par.K) * par.N;
    const size_t pC_elems = size_t(par.M) * par.N;

    for (uint32_t g = 0; g < alg.num_groups; ++g) {
      const auto& grp = alg.groups[g];
      const uint32_t n = grp.mat_n;
      WbGemmParams gp{par.M * n, par.N * n, par.K * n, 1.0f, 0.0f};
      NSUInteger offA = NSUInteger(grp.f_offset) * pA_elems * elem_in;
      NSUInteger offB = NSUInteger(grp.f_offset) * pB_elems * elem_in;
      NSUInteger offC = NSUInteger(grp.f_offset) * pC_elems * 4;

      if (grp.div_type == WbDivType::R) {
        if (mode == PrecMode::SG_FP16) {
          [enc setComputePipelineState:pso("wb_sg_batch_gemm_" + trans_str + "_f16")];
          [enc setBuffer:pack0 offset:offA atIndex:0];
          [enc setBuffer:pack1 offset:offB atIndex:1];
          [enc setBuffer:packOut offset:offC atIndex:2];
          [enc setBytes:&gp length:sizeof(gp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(gp.N, 32), wb_ceil_div(gp.M, 32), grp.batch_count)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:pso("wb_batch_gemm_" + trans_str + "_" + ftag)];
          [enc setBuffer:pack0 offset:offA atIndex:0];
          [enc setBuffer:pack1 offset:offB atIndex:1];
          [enc setBuffer:packOut offset:offC atIndex:2];
          [enc setBytes:&gp length:sizeof(gp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(gp.N, 64), wb_ceil_div(gp.M, 64), grp.batch_count)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
      } else if (grp.div_type == WbDivType::C) {
        encode_leaf(enc, "c", 2, 3, op, mode, pack0, offA, pack1, offB, packOut, offC, gp, mm0, mm1, mmQ);
      } else {
        encode_leaf(enc, "h", 4, 8, op, mode, pack0, offA, pack1, offB, packOut, offC, gp, mm0, mm1, mmQ);
      }
    }

    [enc setComputePipelineState:pso(std::string("wb_wbunpack_") + alg.slug + "_f32")];
    [enc setBuffer:packOut offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBytes:&par length:sizeof(par) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(par.N, par.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
  }
};

double median_gpu_ms(id<MTLCommandQueue> q, int warmup, int iters,
                     void (^encode)(id<MTLCommandBuffer>)) {
  for (int i = 0; i < warmup; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      encode(cb);
      [cb commit];
      [cb waitUntilCompleted];
    }
  }
  std::vector<double> ts;
  ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      encode(cb);
      [cb commit];
      [cb waitUntilCompleted];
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

    std::string msrc = read_file_text("exports/cirnomars_v0.2/wedderburn_kernels.metal");
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) + 0);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msrc.c_str()] options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "Metal 4 compile error:\n%s\n", err ? err.localizedDescription.UTF8String : "");
      return 1;
    }
    id<MTLLibrary> dlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kDenseM4Src] options:opts error:&err];
    if (!dlib) { std::fprintf(stderr, "Dense MSL error\n"); return 1; }

    MetalRunner mr{dev, q, lib, {}};
    MetalRunner* mrp = &mr;
    id<MTLComputePipelineState> p_dense16 = [dev newComputePipelineStateWithFunction:[dlib newFunctionWithName:@"dense_m4_f16"] error:&err];
    id<MTLComputePipelineState> p_dense32 = [dev newComputePipelineStateWithFunction:[dlib newFunctionWithName:@"dense_m4_f32"] error:&err];

    std::printf("==================================================================================\n");
    std::printf("  wedderburn-gemm — Phase 2B Full 4-Algebra Verification & Reproduction Suite\n");
    std::printf("  Bundle  : exports/cirnomars_v0.2/ (%u algebras, CONTRACT_VERSION %s)\n", WB_NUM_ALGEBRAS, WB_CONTRACT_VERSION);
    std::printf("  Device  : %s (Peak DRAM=274.5 GB/s, M4 FP16=30.46 TF/s, M4 FP32=7.80 TF/s)\n", dev.name.UTF8String);
    std::printf("==================================================================================\n\n");

    // ------------------------------------------------------------------------
    // [1] Multi-Core ARM64 NEON Parity (Unaligned 103x99x19, fwd/dA/dB + beta=1)
    // ------------------------------------------------------------------------
    std::printf("[1] Multi-Core ARM64 NEON Parity (All 4 Algebras, Unaligned 103x99x19, fwd/dA/dB + b1)\n");
    {
      const uint32_t M = 103, K = 99, N = 19;
      for (uint32_t a_idx = 0; a_idx < WB_NUM_ALGEBRAS; ++a_idx) {
        const auto& alg = WB_ALGEBRAS[a_idx];
        const uint32_t d = alg.dim;
        Rng rng(0xAA0000ULL + a_idx * 131);

        std::vector<float> Af(d * M * K), Bf(d * K * N), dCf(d * M * N), C0f(d * M * N);
        std::vector<double> Ad(d * M * K), Bd(d * K * N), dCd(d * M * N), C0d(d * M * N);
        for (size_t i = 0; i < Af.size(); ++i) { Af[i] = float(rng.uniform(-0.5, 0.5)); Ad[i] = Af[i]; }
        for (size_t i = 0; i < Bf.size(); ++i) { Bf[i] = float(rng.uniform(-0.5, 0.5)); Bd[i] = Bf[i]; }
        for (size_t i = 0; i < dCf.size(); ++i) { dCf[i] = float(rng.uniform(-0.5, 0.5)); dCd[i] = dCf[i]; }
        for (size_t i = 0; i < C0f.size(); ++i) { C0f[i] = float(rng.uniform(-0.5, 0.5)); C0d[i] = C0f[i]; }

        WbGemmParams pf0{M, N, K, 1.0f, 0.0f}, pf1{M, N, K, 0.73f, 1.0f};
        WbGemmParams pda{M, K, N, 1.0f, 0.0f}, pdb{K, N, M, 1.0f, 0.0f};

        std::vector<double> C_ref(d * M * N), dA_ref(d * M * K), dB_ref(d * K * N), C_ref1 = C0d;
        call_fp64(alg.slug, 0, Ad.data(), Bd.data(), C_ref.data(), pf0);
        call_fp64(alg.slug, 1, dCd.data(), Bd.data(), dA_ref.data(), pf0);
        call_fp64(alg.slug, 2, Ad.data(), dCd.data(), dB_ref.data(), pf0);
        call_fp64(alg.slug, 0, Ad.data(), Bd.data(), C_ref1.data(), pf1);

        std::vector<float> C_got(d * M * N), dA_got(d * M * K), dB_got(d * K * N), C_got1 = C0f;
        call_neon(alg.slug, 0, Af.data(), Bf.data(), C_got.data(), pf0);
        call_neon(alg.slug, 1, dCf.data(), Bf.data(), dA_got.data(), pda);
        call_neon(alg.slug, 2, Af.data(), dCf.data(), dB_got.data(), pdb);
        call_neon(alg.slug, 0, Af.data(), Bf.data(), C_got1.data(), pf1);

        double ef = max_rel_err(C_got.data(), C_ref.data(), C_ref.size());
        double ea = max_rel_err(dA_got.data(), dA_ref.data(), dA_ref.size());
        double eb = max_rel_err(dB_got.data(), dB_ref.data(), dB_ref.size());
        double e1 = max_rel_err(C_got1.data(), C_ref1.data(), C_ref1.size());
        bool ok = (ef < 1e-6 && ea < 1e-6 && eb < 1e-6 && e1 < 1e-6);
        std::printf("  %-7s (d=%d, %-22s) | fwd=%.2e dA=%.2e dB=%.2e b1=%.2e [%s]\n",
                    alg.name, d, alg.signature, ef, ea, eb, e1, ok ? "PASS" : "FAIL");
        check_gate(ok, std::string(alg.name) + " NEON parity failed");
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [2] Metal GPU C5 Parity Gate (All 4 Algebras x All 5 Precisions, 103x99x19)
    // ------------------------------------------------------------------------
    std::printf("[2] Metal GPU C5 Parity Gate (All 4 Algebras, Unaligned 103x99x19, fwd/dA/dB/b1/dot/FD)\n");
    std::vector<PrecMode> all_modes = {
        PrecMode::FP32, PrecMode::FP32_MINMUL, PrecMode::SG_FP16, PrecMode::M4_FP16, PrecMode::M4_FP16_MINMUL
    };
    {
      const uint32_t M = 103, K = 99, N = 19;
      for (uint32_t a_idx = 0; a_idx < WB_NUM_ALGEBRAS; ++a_idx) {
        @autoreleasepool {
        const auto& alg = WB_ALGEBRAS[a_idx];
        const uint32_t d = alg.dim;
        Rng rng(0xBB0000ULL + a_idx * 173);

        std::vector<double> Ad(d * M * K), Bd(d * K * N), dCd(d * M * N), C0d(d * M * N);
        std::vector<float> Af(d * M * K), Bf(d * K * N), dCf(d * M * N), C0f(d * M * N);
        std::vector<__fp16> Ah(d * M * K), Bh(d * K * N), dCh(d * M * N);
        for (size_t i = 0; i < Ad.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Ad[i] = v; Af[i] = float(v); Ah[i] = static_cast<__fp16>(v); }
        for (size_t i = 0; i < Bd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Bd[i] = v; Bf[i] = float(v); Bh[i] = static_cast<__fp16>(v); }
        for (size_t i = 0; i < dCd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); dCd[i] = v; dCf[i] = float(v); dCh[i] = static_cast<__fp16>(v); }
        for (size_t i = 0; i < C0d.size(); ++i) { double v = rng.uniform(-0.4, 0.4); C0d[i] = v; C0f[i] = float(v); }

        WbGemmParams pf0{M, N, K, 1.0f, 0.0f}, pf1{M, N, K, 0.73f, 1.0f};
        WbGemmParams pda{M, K, N, 1.0f, 0.0f}, pdb{K, N, M, 1.0f, 0.0f};

        std::vector<double> C_ref(d * M * N), dA_ref(d * M * K), dB_ref(d * K * N), C_ref1 = C0d;
        call_fp64(alg.slug, 0, Ad.data(), Bd.data(), C_ref.data(), pf0);
        call_fp64(alg.slug, 1, dCd.data(), Bd.data(), dA_ref.data(), pf0);
        call_fp64(alg.slug, 2, Ad.data(), dCd.data(), dB_ref.data(), pf0);
        call_fp64(alg.slug, 0, Ad.data(), Bd.data(), C_ref1.data(), pf1);

        id<MTLBuffer> bAf = [dev newBufferWithBytes:Af.data() length:Af.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBf = [dev newBufferWithBytes:Bf.data() length:Bf.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdCf = [dev newBufferWithBytes:dCf.data() length:dCf.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAh = [dev newBufferWithBytes:Ah.data() length:Ah.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBh = [dev newBufferWithBytes:Bh.data() length:Bh.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdCh = [dev newBufferWithBytes:dCh.data() length:dCh.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:C_ref.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdA = [dev newBufferWithLength:dA_ref.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdB = [dev newBufferWithLength:dB_ref.size() * 4 options:MTLResourceStorageModeShared];

        size_t max_elems = std::max({size_t(M) * K, size_t(K) * N, size_t(M) * N});
        // Generous workspace covering packed blocks (d * max_elems) and 3M/8M leaf scratch (12 * max_elems)
        id<MTLBuffer> bP0 = [dev newBufferWithLength:size_t(d) * max_elems * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bP1 = [dev newBufferWithLength:size_t(d) * max_elems * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPO = [dev newBufferWithLength:size_t(d) * max_elems * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMM0 = [dev newBufferWithLength:16 * max_elems * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMM1 = [dev newBufferWithLength:16 * max_elems * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMMQ = [dev newBufferWithLength:16 * max_elems * 4 options:MTLResourceStorageModeShared];

        for (PrecMode mode : all_modes) {
          // For R[D4], STABLE and MIN_MUL are identical (12M real blocks); still verify both paths!
          bool fp16 = is_fp16_mode(mode);
          id<MTLBuffer> inA = fp16 ? bAh : bAf;
          id<MTLBuffer> inB = fp16 ? bBh : bBf;
          id<MTLBuffer> indC = fp16 ? bdCh : bdCf;

          auto run_op = [&](int op, id<MTLBuffer> x0, id<MTLBuffer> x1, id<MTLBuffer> y, const WbGemmParams& par) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            mr.encode_alg(enc, alg, op, mode, x0, x1, y, par, bP0, bP1, bPO, bMM0, bMM1, bMMQ);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
          };

          run_op(0, inA, inB, bC, pf0);
          double ef = max_rel_err(static_cast<const float*>(bC.contents), C_ref.data(), C_ref.size());
          run_op(1, indC, inB, bdA, pda);
          double ea = max_rel_err(static_cast<const float*>(bdA.contents), dA_ref.data(), dA_ref.size());
          run_op(2, inA, indC, bdB, pdb);
          double eb = max_rel_err(static_cast<const float*>(bdB.contents), dB_ref.data(), dB_ref.size());

          double dot_c = fp16 ? dot_f16_f32(dCh.data(), static_cast<const float*>(bC.contents), C_ref.size())
                              : dot_f32(dCf.data(), static_cast<const float*>(bC.contents), C_ref.size());
          double dot_a = fp16 ? dot_f16_f32(Ah.data(), static_cast<const float*>(bdA.contents), dA_ref.size())
                              : dot_f32(Af.data(), static_cast<const float*>(bdA.contents), dA_ref.size());
          double dot_b = fp16 ? dot_f16_f32(Bh.data(), static_cast<const float*>(bdB.contents), dB_ref.size())
                              : dot_f32(Bf.data(), static_cast<const float*>(bdB.contents), dB_ref.size());
          // Cauchy-Schwarz adjoint norm scale ||dC||_F * ||C||_F avoids false blow-up from
          // random zero-mean inner-product cancellation while tightening the true relative bound.
          double cs_scale = (fp16 ? norm_f16(dCh.data(), C_ref.size()) : norm_f32(dCf.data(), C_ref.size()))
                          * norm_f32(static_cast<const float*>(bC.contents), C_ref.size());
          double edot = std::max(std::abs(dot_c - dot_a), std::abs(dot_c - dot_b)) / std::max(1.0, cs_scale);

          std::memcpy(bC.contents, C0f.data(), C0f.size() * 4);
          run_op(0, inA, inB, bC, pf1);
          double e1 = max_rel_err(static_cast<const float*>(bC.contents), C_ref1.data(), C_ref1.size());

          // Centered GPU FD (6 probes each in A & B)
          double efd = 0.0;
          const float eps = fp16 ? (1.0f / 16.0f) : 1e-2f;
          const float* da_g = static_cast<const float*>(bdA.contents);
          const float* db_g = static_cast<const float*>(bdB.contents);
          auto gpu_loss = [&]() {
            run_op(0, inA, inB, bC, pf0);
            return fp16 ? dot_f16_f32(dCh.data(), static_cast<const float*>(bC.contents), C_ref.size())
                        : dot_f32(dCf.data(), static_cast<const float*>(bC.contents), C_ref.size());
          };
          for (int pr = 0; pr < 6; ++pr) {
            size_t pA = size_t(rng.next() % Af.size());
            if (fp16) {
              __fp16* ptr = static_cast<__fp16*>(bAh.contents); __fp16 o = ptr[pA];
              ptr[pA] = static_cast<__fp16>(float(o) + eps); double lp = gpu_loss();
              ptr[pA] = static_cast<__fp16>(float(o) - eps); double lm = gpu_loss();
              ptr[pA] = o;
              double fd = (lp - lm) / (2.0 * eps);
              efd = std::max(efd, std::abs(fd - double(da_g[pA])) / std::max(1.0, std::abs(fd)));
            } else {
              float* ptr = static_cast<float*>(bAf.contents); float o = ptr[pA];
              ptr[pA] = o + eps; double lp = gpu_loss();
              ptr[pA] = o - eps; double lm = gpu_loss();
              ptr[pA] = o;
              double fd = (lp - lm) / (2.0 * eps);
              efd = std::max(efd, std::abs(fd - double(da_g[pA])) / std::max(1.0, std::abs(fd)));
            }
            size_t pB = size_t(rng.next() % Bf.size());
            if (fp16) {
              __fp16* ptr = static_cast<__fp16*>(bBh.contents); __fp16 o = ptr[pB];
              ptr[pB] = static_cast<__fp16>(float(o) + eps); double lp = gpu_loss();
              ptr[pB] = static_cast<__fp16>(float(o) - eps); double lm = gpu_loss();
              ptr[pB] = o;
              double fd = (lp - lm) / (2.0 * eps);
              efd = std::max(efd, std::abs(fd - double(db_g[pB])) / std::max(1.0, std::abs(fd)));
            } else {
              float* ptr = static_cast<float*>(bBf.contents); float o = ptr[pB];
              ptr[pB] = o + eps; double lp = gpu_loss();
              ptr[pB] = o - eps; double lm = gpu_loss();
              ptr[pB] = o;
              double fd = (lp - lm) / (2.0 * eps);
              efd = std::max(efd, std::abs(fd - double(db_g[pB])) / std::max(1.0, std::abs(fd)));
            }
          }

          double rtol = fp16 ? 2e-3 : 1e-6;
          double dtol = fp16 ? 1e-4 : 1e-6;
          double ftol = fp16 ? 5e-3 : 2e-4;
          bool ok = (ef < rtol && ea < rtol && eb < rtol && e1 < rtol && edot < dtol && efd < ftol);
          std::printf("  %-7s %-14s | fwd=%.2e dA=%.2e dB=%.2e b1=%.2e dot=%.2e fd=%.2e [%s]\n",
                      alg.name, prec_name(mode), ef, ea, eb, e1, edot, efd, ok ? "PASS" : "FAIL");
          check_gate(ok, std::string(alg.name) + " " + prec_name(mode) + " C5 failed");
        }
        }
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [3] Unified @ElliotHaisee Reproduction Benchmark Table (M = K = N = 1024)
    //     + Multi-Core ARM64 NEON at M = K = N = 256
    // ------------------------------------------------------------------------
    std::printf("[3] Unified @ElliotHaisee Reproduction Table (Apple M5 Pro, M=K=N=1024, median of 15)\n");
    std::printf("    Note: AI uses FP16 3-tensor bytes (3*n*M*K*2) matching @ElliotHaisee's exact 682.7/1365.3/2730.7 metric;\n");
    std::printf("          WtBW = weight read GB/s as %% of 274.5 GB/s peak DRAM; %%ALU vs 30.46 TF/s (FP16) / 7.80 TF/s (FP32).\n\n");
    std::printf("  %-7s | %-14s | %7s | %9s | %9s | %5s | %7s | %7s | %11s\n",
                "Algebra", "Backend", "GPU ms", "Eff TF/s", "Exc TF/s", "Cut", "Wt GB/s", "AI(F16)", "%ALU / %WtBW");
    std::printf("  --------+----------------+---------+-----------+-----------+-------+---------+---------+------------\n");

    const double kPeakBW = 274.5;
    const double kPeakF16 = 30460.0;
    const double kPeakF32 = 7800.0;

    for (uint32_t a_idx = 0; a_idx < WB_NUM_ALGEBRAS; ++a_idx) {
      @autoreleasepool {
      const auto& alg = WB_ALGEBRAS[a_idx];
      const uint32_t d = alg.dim;
      const uint32_t M = 1024, K = 1024, N = 1024;
      const size_t elems = size_t(d) * M * K;

      id<MTLBuffer> bAf = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBf = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAh = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBh = [dev newBufferWithLength:elems * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC  = [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      std::memset(bAf.contents, 0x3E, elems * 4);
      std::memset(bBf.contents, 0x3E, elems * 4);
      std::memset(bAh.contents, 0x38, elems * 2);
      std::memset(bBh.contents, 0x38, elems * 2);

      // Workspace (allocated only as needed)
      id<MTLBuffer> bP0 = alg.direct_leaf ? nil : [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bP1 = alg.direct_leaf ? nil : [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bPO = alg.direct_leaf ? nil : [dev newBufferWithLength:elems * 4 options:MTLResourceStorageModeShared];
      size_t mm_planes = (std::string(alg.slug) == "cl30") ? 12 : (alg.direct_leaf ? alg.minmul_rank : 1);
      id<MTLBuffer> bMM0 = [dev newBufferWithLength:mm_planes * M * K * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bMM1 = [dev newBufferWithLength:mm_planes * K * N * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bMMQ = [dev newBufferWithLength:mm_planes * M * N * 4 options:MTLResourceStorageModeShared];

      WbGemmParams wp{M, N, K, 1.0f, 0.0f};
      const double eff_flops = 2.0 * double(d) * double(d) * double(M) * double(K) * double(N);
      const double ai_f16 = eff_flops / (3.0 * double(d) * double(M) * double(K) * 2.0);

      for (PrecMode mode : all_modes) {
        if (std::string(alg.slug) == "d4" && is_minmul_mode(mode)) continue;  // R[D4] STABLE == MIN_MUL (12M)
        bool fp16 = is_fp16_mode(mode);
        id<MTLBuffer> inA = fp16 ? bAh : bAf;
        id<MTLBuffer> inB = fp16 ? bBh : bBf;

        double ms = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          mrp->encode_alg(enc, alg, 0, mode, inA, inB, bC, wp, bP0, bP1, bPO, bMM0, bMM1, bMMQ);
          [enc endEncoding];
        });

        uint32_t exec_rank = is_minmul_mode(mode) ? alg.minmul_rank : alg.stable_rank;
        double exec_flops = 2.0 * double(exec_rank) * double(M) * double(K) * double(N);
        double eff_tf = (eff_flops / 1e12) / (ms / 1e3);
        double exec_tf = (exec_flops / 1e12) / (ms / 1e3);
        double wt_gbs = (double(elems) * (fp16 ? 2.0 : 4.0) / 1e9) / (ms / 1e3);
        double pct_alu = 100.0 * (exec_tf * 1e3) / (fp16 ? kPeakF16 : kPeakF32);
        double pct_bw = 100.0 * wt_gbs / kPeakBW;

        std::printf("  %-7s | %-14s | %7.3f | %9.2f | %9.2f | %4.2fx | %7.2f | %7.1f | %4.0f%% / %4.1f%%\n",
                    alg.name, prec_name(mode), ms, eff_tf, exec_tf, eff_tf / exec_tf, wt_gbs, ai_f16, pct_alu, pct_bw);
      }
      }
    }
    std::printf("\n");

    // ------------------------------------------------------------------------
    // [4] CirnoMars Contract C6 Production Shapes for Cl(3,0) (n=8, 8x weight cut!)
    //     vs Dense Metal 4 mpp::tensor_ops at matched feature width D=1344 & D=2688
    // ------------------------------------------------------------------------
    std::printf("[4] CirnoMars Contract C6: Clifford Cl(3,0) (8x weight cut, 64->32 zero-expansion) vs Dense M4\n");
    {
      const WbAlgDesc& cl30 = WB_ALGEBRAS[2];
      struct C6Shape { const char* label; uint32_t Ma, Ka, Na; };
      std::vector<C6Shape> c6s = {
          {"Cl30 1.69M (4096x48x48)   [D=384]   ", 4096,  48,  48},
          {"Cl30 Prod  (6144x168x168) [D=1344]  ", 6144, 168, 168},
          {"Cl30 Prod  (6144x168x336) [1344->2688]", 6144, 168, 336},
          {"Cl30 Expnd (6144x336x336) [D=2688]  ", 6144, 336, 336},
      };
      for (const auto& sc : c6s) {
        @autoreleasepool {
        const uint32_t Mr = sc.Ma, Kr = sc.Ka * 8, Nr = sc.Na * 8;
        id<MTLBuffer> bAd16 = [dev newBufferWithLength:size_t(Mr) * Kr * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBd16 = [dev newBufferWithLength:size_t(Kr) * Nr * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAd32 = [dev newBufferWithLength:size_t(Mr) * Kr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBd32 = [dev newBufferWithLength:size_t(Kr) * Nr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCd32 = [dev newBufferWithLength:size_t(Mr) * Nr * 4 options:MTLResourceStorageModeShared];
        std::memset(bAd16.contents, 0x38, size_t(Mr) * Kr * 2);
        std::memset(bBd16.contents, 0x38, size_t(Kr) * Nr * 2);
        std::memset(bAd32.contents, 0x3E, size_t(Mr) * Kr * 4);
        std::memset(bBd32.contents, 0x3E, size_t(Kr) * Nr * 4);

        DenseDims dd{int(Mr), int(Nr), int(Kr)};
        double ms_d16 = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_dense16];
          [enc setBuffer:bAd16 offset:0 atIndex:0]; [enc setBuffer:bBd16 offset:0 atIndex:1];
          [enc setBuffer:bCd32 offset:0 atIndex:2]; [enc setBytes:&dd length:sizeof(dd) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((Nr + 63) / 64, (Mr + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
        });
        double ms_d32 = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:p_dense32];
          [enc setBuffer:bAd32 offset:0 atIndex:0]; [enc setBuffer:bBd32 offset:0 atIndex:1];
          [enc setBuffer:bCd32 offset:0 atIndex:2]; [enc setBytes:&dd length:sizeof(dd) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((Nr + 63) / 64, (Mr + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [enc endEncoding];
        });

        const size_t szA = 8UL * sc.Ma * sc.Ka, szB = 8UL * sc.Ka * sc.Na, szC = 8UL * sc.Ma * sc.Na;
        id<MTLBuffer> bAa16 = [dev newBufferWithLength:szA * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBa16 = [dev newBufferWithLength:szB * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAa32 = [dev newBufferWithLength:szA * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBa32 = [dev newBufferWithLength:szB * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCa32 = [dev newBufferWithLength:szC * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bP0 = [dev newBufferWithLength:szA * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bP1 = [dev newBufferWithLength:szB * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPO = [dev newBufferWithLength:szC * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM0 = [dev newBufferWithLength:12UL * sc.Ma * sc.Ka * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM1 = [dev newBufferWithLength:12UL * sc.Ka * sc.Na * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMQ = [dev newBufferWithLength:12UL * sc.Ma * sc.Na * 4 options:MTLResourceStorageModeShared];
        std::memset(bAa16.contents, 0x38, szA * 2); std::memset(bBa16.contents, 0x38, szB * 2);
        std::memset(bAa32.contents, 0x3E, szA * 4); std::memset(bBa32.contents, 0x3E, szB * 4);

        WbGemmParams wp{sc.Ma, sc.Na, sc.Ka, 1.0f, 0.0f};
        double eff_flops = 2.0 * double(Mr) * double(Kr) * double(Nr);

        double ms_m4_16 = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          mrp->encode_alg(enc, cl30, 0, PrecMode::M4_FP16, bAa16, bBa16, bCa32, wp, bP0, bP1, bPO, bM0, bM1, bMQ);
          [enc endEncoding];
        });
        double ms_f32_mm = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          mrp->encode_alg(enc, cl30, 0, PrecMode::FP32_MINMUL, bAa32, bBa32, bCa32, wp, bP0, bP1, bPO, bM0, bM1, bMQ);
          [enc endEncoding];
        });

        double wt_mb_alg = double(szB * 2) / (1024.0 * 1024.0);
        double wt_mb_dns = double(size_t(Kr) * Nr * 2) / (1024.0 * 1024.0);
        double wt_bw_pct = 100.0 * ((double(szB * 2) / 1e9) / (ms_m4_16 / 1e3)) / kPeakBW;
        std::printf("  %s | Wt: %.2f vs %.2f MB (8x) | M4 FP16: %.3f vs %.3f ms (%.2fx, %.1f Eff TF/s, %.2f%% WtBW) | FP32-24M: %.3f vs %.3f ms (%.2fx)\n",
                    sc.label, wt_mb_alg, wt_mb_dns,
                    ms_m4_16, ms_d16, ms_d16 / ms_m4_16, (eff_flops / 1e12) / (ms_m4_16 / 1e3), wt_bw_pct,
                    ms_f32_mm, ms_d32, ms_d32 / ms_f32_mm);
        }
      }
    }

    // ------------------------------------------------------------------------
    // [5] Multi-Core ARM64 NEON Throughput (M=K=N=256, all 4 algebras)
    // ------------------------------------------------------------------------
    std::printf("\n[5] Multi-Core ARM64 NEON GEMM Throughput (M=K=N=256, median of 5 runs)\n");
    for (uint32_t a_idx = 0; a_idx < WB_NUM_ALGEBRAS; ++a_idx) {
      const auto& alg = WB_ALGEBRAS[a_idx];
      const uint32_t M = 256, K = 256, N = 256;
      std::vector<float> A(alg.dim * M * K, 0.25f), B(alg.dim * K * N, 0.25f), C(alg.dim * M * N, 0.0f);
      WbGemmParams wp{M, N, K, 1.0f, 0.0f};
      call_neon(alg.slug, 0, A.data(), B.data(), C.data(), wp);  // warmup
      std::vector<double> ms_l;
      for (int it = 0; it < 5; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        call_neon(alg.slug, 0, A.data(), B.data(), C.data(), wp);
        auto t1 = std::chrono::steady_clock::now();
        ms_l.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
      std::sort(ms_l.begin(), ms_l.end());
      double ms = ms_l[ms_l.size() / 2];
      double eff_gf = (2.0 * double(alg.dim) * double(alg.dim) * M * K * N / 1e9) / (ms / 1e3);
      double exc_gf = (2.0 * double(alg.minmul_rank) * M * K * N / 1e9) / (ms / 1e3);
      std::printf("  %-7s (rank=%2u/%2u) | %6.2f ms | Eff=%6.1f GFLOP/s | Exc=%5.1f GFLOP/s (%.2fx cut)\n",
                  alg.name, alg.minmul_rank, alg.dim * alg.dim, ms, eff_gf, exc_gf, eff_gf / exc_gf);
    }

    std::printf("\n==================================================================================\n");
    if (g_failures == 0) {
      std::printf("  ALL PHASE 2B 4-ALGEBRA NEON & METAL GPU C5 PARITY GATES PASSED (0 failures)\n");
    } else {
      std::printf("  FAILED: %d gate failure(s)\n", g_failures);
    }
    std::printf("==================================================================================\n");
    return (g_failures == 0) ? 0 : 1;
  }
}
