// wedderburn-gemm — Phase 0 Empirical Apple Silicon Roofline & Dense Baseline Probe
// Origin: [OUR IDEA: wedderburn-gemm]
// Measures honest hardware ceilings on local Apple Silicon via MTLCommandBuffer
// GPUStartTime..GPUEndTime (pure GPU kernel time, excluding host overhead):
//   1. Peak Unified Memory DRAM Bandwidth (128 MiB streaming float4 copy, > L2/SLC)
//   2. Peak FP32 FMA ALU Throughput (register-resident unrolled FMA kernel)
//   3. Dense Real GEMM Baselines (MPS FP32/FP16, simdgroup_matrix FP16->FP32,
//      Metal 4 mpp::tensor_ops FP32 & FP16->FP32) on CirnoMars C2/C6 shapes
//   4. Metal 4 mpp::tensor_ops unaligned (103 x 99 x 19) boundary correctness probe
//   5. CPU Accelerate cblas_sgemv baseline on M=1 (1, 1344, 1344) & (1, 1344, 2688)

#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static const char* kRooflineMsl4Src = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// 1. Streaming DRAM bandwidth probe (float4 copy across 128 MiB -> bypasses SLC)
kernel void bw_copy_f4(device const float4* src [[buffer(0)]],
                       device float4* dst [[buffer(1)]],
                       constant uint& n_vec [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
  if (gid < n_vec) dst[gid] = src[gid];
}

// 2. Peak FP32 FMA ALU probe (8 independent accumulators x 2048 FMAs = 32768 FLOPs/thread)
kernel void alu_fma_peak(device float* out [[buffer(0)]],
                         constant float& c [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
  float a0 = float(gid & 31) * 0.001f + 0.5f;
  float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
  float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
  float b = c;
  float k = 0.999991f;
  for (int it = 0; it < 2048; ++it) {
    a0 = fma(a0, k, b); a1 = fma(a1, k, b);
    a2 = fma(a2, k, b); a3 = fma(a3, k, b);
    a4 = fma(a4, k, b); a5 = fma(a5, k, b);
    a6 = fma(a6, k, b); a7 = fma(a7, k, b);
  }
  out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

struct GemmDims {
  int M, N, K;
};

// 3. Metal 3 simdgroup_matrix FP16->FP32 dense GEMM (32x32 tile per threadgroup, 4 simdgroups)
//    Each simdgroup owns a 16x16 sub-tile (2x2 of 8x8 simdgroup_float8x8 accumulators).
kernel void sg_dense_f16_nn(device const half* A [[buffer(0)]],
                            device const half* B [[buffer(1)]],
                            device float* C [[buffer(2)]],
                            constant GemmDims& d [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint sg_id [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  constexpr int BM = 32, BN = 32, BK = 32;
  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];

  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);  // 0..127

  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

  for (int k0 = 0; k0 < d.K; k0 += BK) {
    // 128 threads load 32x32 = 1024 halfs (8 halfs per thread)
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      int idx = tid + step * 128;
      int r = idx >> 5;
      int c = idx & 31;
      int gr = row0 + r;
      int gk = k0 + c;
      sA[r][c] = (gr < d.M && gk < d.K) ? A[gr * d.K + gk] : half(0.0h);

      int br = k0 + r;
      int bc = col0 + c;
      sB[r][c] = (br < d.K && bc < d.N) ? B[br * d.N + bc] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_half8x8 a0, a1, b0, b1;
      simdgroup_load(a0, &sA[sg_r + 0][kk], BK + 8);
      simdgroup_load(a1, &sA[sg_r + 8][kk], BK + 8);
      simdgroup_load(b0, &sB[kk][sg_c + 0], BN + 8);
      simdgroup_load(b1, &sB[kk][sg_c + 8], BN + 8);
      simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
      simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
      simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
      simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Safe boundary store via threadgroup staging for arbitrary unaligned M, N
  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5;
    int c = idx & 31;
    int gr = row0 + r;
    int gc = col0 + c;
    if (gr < d.M && gc < d.N) {
      C[gr * d.N + gc] = sC[r][c];
    }
  }
}

// 4. Metal 4 mpp::tensor_ops dense GEMM (64x64 tile, 4 simdgroups, native M5 Neural Accelerators)
template <typename TIn>
inline void run_m4_dense_nn(device TIn* A, device TIn* B, device float* C,
                            int M, int N, int K, uint2 tgid) {
  constexpr auto desc = matmul2d_descriptor(
      64, 64, static_cast<int>(dynamic_extent), false, false, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;

  auto tA = tensor<device TIn, dextents<int32_t, 2>, tensor_inline>(
      A, dextents<int32_t, 2>(K, M));
  auto tB = tensor<device TIn, dextents<int32_t, 2>, tensor_inline>(
      B, dextents<int32_t, 2>(N, K));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C, dextents<int32_t, 2>(N, M));

  int row0 = int(tgid.y) * 64;
  int col0 = int(tgid.x) * 64;
  auto sA = tA.slice(0, row0);
  auto sB = tB.slice(col0, 0);
  auto sC = tC.slice(col0, row0);
  op.run(sA, sB, sC);
}

kernel void m4_dense_f16_nn(device half* A [[buffer(0)]],
                            device half* B [[buffer(1)]],
                            device float* C [[buffer(2)]],
                            constant GemmDims& d [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]]) {
  run_m4_dense_nn<half>(A, B, C, d.M, d.N, d.K, tgid);
}

kernel void m4_dense_f32_nn(device float* A [[buffer(0)]],
                            device float* B [[buffer(1)]],
                            device float* C [[buffer(2)]],
                            constant GemmDims& d [[buffer(3)]],
                            uint2 tgid [[threadgroup_position_in_grid]]) {
  run_m4_dense_nn<float>(A, B, C, d.M, d.N, d.K, tgid);
}
)";

struct GemmDims {
  int32_t M, N, K;
};

static double median_gpu_ms(id<MTLCommandQueue> q, int warmup, int iters,
                            void (^encode)(id<MTLCommandBuffer>)) {
  for (int i = 0; i < warmup; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      encode(cb);
      [cb commit];
      [cb waitUntilCompleted];
    }
  }
  std::vector<double> times;
  times.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      encode(cb);
      [cb commit];
      [cb waitUntilCompleted];
      double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
      times.push_back(dt);
    }
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::fprintf(stderr, "No Metal device found!\n");
      return 1;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    std::printf("========================================================================\n");
    std::printf("  wedderburn-gemm — Empirical Apple Silicon Roofline & Dense Baselines\n");
    std::printf("  GPU Device : %s\n", dev.name.UTF8String);
    std::printf("  Rec Max WS : %.2f GiB\n", double(dev.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0 * 1024.0));
    std::printf("========================================================================\n\n");

    // Compile MSL 4.0 library
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) + 0);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kRooflineMsl4Src]
                                           options:opts
                                             error:&err];
    if (!lib) {
      std::fprintf(stderr, "MSL 4.0 compile error:\n%s\n",
                   err ? err.localizedDescription.UTF8String : "unknown");
      return 1;
    }

    auto mk_pso = [&](const char* name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
      NSError* e = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
      if (!p) {
        std::fprintf(stderr, "PSO failed for %s: %s\n", name,
                     e ? e.localizedDescription.UTF8String : "unknown");
        std::exit(1);
      }
      return p;
    };

    id<MTLComputePipelineState> p_bw = mk_pso("bw_copy_f4");
    id<MTLComputePipelineState> p_alu = mk_pso("alu_fma_peak");
    id<MTLComputePipelineState> p_sg = mk_pso("sg_dense_f16_nn");
    id<MTLComputePipelineState> p_m4_f16 = mk_pso("m4_dense_f16_nn");
    id<MTLComputePipelineState> p_m4_f32 = mk_pso("m4_dense_f32_nn");

    // 1. Empirical Peak DRAM Bandwidth (128 MiB read + 128 MiB write = 256 MiB moved)
    double peak_bw_gbs = 0.0;
    {
      const uint32_t n_vec = (128U * 1024U * 1024U) / 16U;  // 128 MiB of float4
      id<MTLBuffer> b_src = [dev newBufferWithLength:size_t(n_vec) * 16 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_dst = [dev newBufferWithLength:size_t(n_vec) * 16 options:MTLResourceStorageModeShared];
      std::memset(b_src.contents, 0x3F, size_t(n_vec) * 16);

      double ms = median_gpu_ms(q, 5, 21, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_bw];
        [enc setBuffer:b_src offset:0 atIndex:0];
        [enc setBuffer:b_dst offset:0 atIndex:1];
        [enc setBytes:&n_vec length:sizeof(n_vec) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_vec, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
      });
      double bytes = 2.0 * double(n_vec) * 16.0;
      peak_bw_gbs = (bytes / 1e9) / (ms / 1e3);
      std::printf("[1] Peak DRAM Bandwidth (128 MiB copy): %7.1f GB/s  (%.3f ms)\n", peak_bw_gbs, ms);
    }

    // 2. Empirical Peak FP32 FMA ALU Throughput
    double peak_fma_gflops = 0.0;
    {
      const uint32_t n_threads = 262144;
      id<MTLBuffer> b_out = [dev newBufferWithLength:size_t(n_threads) * 4 options:MTLResourceStorageModeShared];
      float c_val = 0.000123f;

      double ms = median_gpu_ms(q, 5, 21, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_alu];
        [enc setBuffer:b_out offset:0 atIndex:0];
        [enc setBytes:&c_val length:sizeof(c_val) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
      });
      double flops = double(n_threads) * 8.0 * 2048.0 * 2.0;  // 8 acc x 2048 fma x 2 FLOPs
      peak_fma_gflops = (flops / 1e9) / (ms / 1e3);
      std::printf("[2] Peak FP32 FMA ALU                 : %7.1f GFLOP/s (%.3f ms) | Ridge = %.1f FLOP/B\n\n",
                  peak_fma_gflops, ms, peak_fma_gflops / peak_bw_gbs);
    }

    // 3. Metal 4 mpp::tensor_ops unaligned (103, 99, 19) correctness probe
    {
      const int M = 103, K = 99, N = 19;
      id<MTLBuffer> bA = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bB = [dev newBufferWithLength:size_t(K) * N * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC = [dev newBufferWithLength:size_t(M) * N * 4 options:MTLResourceStorageModeShared];
      __fp16* hA = static_cast<__fp16*>(bA.contents);
      __fp16* hB = static_cast<__fp16*>(bB.contents);
      std::vector<double> dA(M * K), dB(K * N);
      for (int i = 0; i < M * K; ++i) {
        double v = std::sin(double(i) * 0.173) * 0.5;
        hA[i] = static_cast<__fp16>(v);
        dA[i] = static_cast<double>(hA[i]);
      }
      for (int i = 0; i < K * N; ++i) {
        double v = std::cos(double(i) * 0.231) * 0.5;
        hB[i] = static_cast<__fp16>(v);
        dB[i] = static_cast<double>(hB[i]);
      }
      GemmDims dims{M, N, K};
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_m4_f16];
      [enc setBuffer:bA offset:0 atIndex:0];
      [enc setBuffer:bB offset:0 atIndex:1];
      [enc setBuffer:bC offset:0 atIndex:2];
      [enc setBytes:&dims length:sizeof(dims) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      const float* outC = static_cast<const float*>(bC.contents);
      double max_err = 0.0, max_ref = 0.0;
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
          double ref = 0.0;
          for (int k = 0; k < K; ++k) ref += dA[m * K + k] * dB[k * N + n];
          max_ref = std::max(max_ref, std::abs(ref));
          max_err = std::max(max_err, std::abs(double(outC[m * N + n]) - ref));
        }
      }
      std::printf("[3] Metal 4 mpp::tensor_ops Unaligned (103x99x19) FP16->FP32 Probe: maxRel=%.2e [%s]\n\n",
                  max_err / std::max(1.0, max_ref),
                  (max_err / std::max(1.0, max_ref) < 2e-3) ? "PASS" : "FAIL");
    }

    // 4. Dense Real GEMM Baselines on CirnoMars C2/C6 shapes
    struct Shape { const char* name; int M, K, N; };
    std::vector<Shape> shapes = {
        {"Ref   (1024x1024x1024)", 1024, 1024, 1024},
        {"1.69M (4096x384x384)  ", 4096,  384,  384},
        {"Prod  (6144x1344x1344)", 6144, 1344, 1344},
        {"Prod  (6144x1344x2688)", 6144, 1344, 2688},
        {"Expnd (6144x2688x2688)", 6144, 2688, 2688},
    };

    std::printf("[4] Dense Real GEMM Baselines (MTLCommandBuffer GPU time, median of 15 runs)\n");
    std::printf("  %-23s | %-11s | %8s | %9s | %7s\n",
                "Shape (M x K x N)", "Backend", "GPU (ms)", "TFLOP/s", "AI");
    std::printf("  ------------------------+-------------+----------+-----------+--------\n");

    double peak_m4_f16_tflops = 0.0;
    for (const auto& s : shapes) {
      const size_t szA = size_t(s.M) * s.K;
      const size_t szB = size_t(s.K) * s.N;
      const size_t szC = size_t(s.M) * s.N;

      id<MTLBuffer> bA16 = [dev newBufferWithLength:szA * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bB16 = [dev newBufferWithLength:szB * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bA32 = [dev newBufferWithLength:szA * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bB32 = [dev newBufferWithLength:szB * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC32 = [dev newBufferWithLength:szC * 4 options:MTLResourceStorageModeShared];
      std::memset(bA16.contents, 0x38, szA * 2);
      std::memset(bB16.contents, 0x38, szB * 2);
      std::memset(bA32.contents, 0x3E, szA * 4);
      std::memset(bB32.contents, 0x3E, szB * 4);

      const double flops = 2.0 * double(s.M) * double(s.K) * double(s.N);
      const double bytes_f16 = double(szA + szB) * 2.0 + double(szC) * 4.0;
      const double bytes_f32 = double(szA + szB + szC) * 4.0;
      GemmDims dims{s.M, s.N, s.K};

      // (a) Metal 4 mpp::tensor_ops FP16->FP32
      double ms_m4_16 = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_m4_f16];
        [enc setBuffer:bA16 offset:0 atIndex:0];
        [enc setBuffer:bB16 offset:0 atIndex:1];
        [enc setBuffer:bC32 offset:0 atIndex:2];
        [enc setBytes:&dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((s.N + 63) / 64, (s.M + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
      });
      double tf_m4_16 = (flops / 1e12) / (ms_m4_16 / 1e3);
      peak_m4_f16_tflops = std::max(peak_m4_f16_tflops, tf_m4_16);
      std::printf("  %-23s | M4 FP16->32 | %8.3f | %9.2f | %7.1f\n",
                  s.name, ms_m4_16, tf_m4_16, flops / bytes_f16);

      // (b) Metal 4 mpp::tensor_ops FP32
      double ms_m4_32 = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_m4_f32];
        [enc setBuffer:bA32 offset:0 atIndex:0];
        [enc setBuffer:bB32 offset:0 atIndex:1];
        [enc setBuffer:bC32 offset:0 atIndex:2];
        [enc setBytes:&dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((s.N + 63) / 64, (s.M + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
      });
      double tf_m4_32 = (flops / 1e12) / (ms_m4_32 / 1e3);
      std::printf("  %-23s | M4 FP32     | %8.3f | %9.2f | %7.1f\n",
                  s.name, ms_m4_32, tf_m4_32, flops / bytes_f32);

      // (c) Metal 3 simdgroup_matrix FP16->FP32
      double ms_sg = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_sg];
        [enc setBuffer:bA16 offset:0 atIndex:0];
        [enc setBuffer:bB16 offset:0 atIndex:1];
        [enc setBuffer:bC32 offset:0 atIndex:2];
        [enc setBytes:&dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((s.N + 31) / 32, (s.M + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
      });
      double tf_sg = (flops / 1e12) / (ms_sg / 1e3);
      std::printf("  %-23s | SG FP16->32 | %8.3f | %9.2f | %7.1f\n",
                  s.name, ms_sg, tf_sg, flops / bytes_f16);

      // (d) Apple MPSMatrixMultiplication FP16->FP32
      MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:s.M columns:s.K
                                                                     rowBytes:s.K * 2 dataType:MPSDataTypeFloat16];
      MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:s.K columns:s.N
                                                                     rowBytes:s.N * 2 dataType:MPSDataTypeFloat16];
      MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:s.M columns:s.N
                                                                     rowBytes:s.N * 4 dataType:MPSDataTypeFloat32];
      MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bA16 descriptor:dA];
      MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bB16 descriptor:dB];
      MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bC32 descriptor:dC];
      MPSMatrixMultiplication* mps = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                                       transposeLeft:NO
                                                                      transposeRight:NO
                                                                          resultRows:s.M
                                                                       resultColumns:s.N
                                                                     interiorColumns:s.K
                                                                               alpha:1.0
                                                                                beta:0.0];
      double ms_mps = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
        [mps encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
      });
      double tf_mps = (flops / 1e12) / (ms_mps / 1e3);
      std::printf("  %-23s | MPS FP16->32| %8.3f | %9.2f | %7.1f\n",
                  s.name, ms_mps, tf_mps, flops / bytes_f16);
    }
    std::printf("\n  Peak M4 FP16->32 Measured: %.2f TFLOP/s | M4 Ridge = %.1f FLOP/B\n\n",
                peak_m4_f16_tflops, (peak_m4_f16_tflops * 1e3) / peak_bw_gbs);

    // 5. CPU Streaming M=1 Baseline (Accelerate cblas_sgemv)
    std::printf("[5] CPU Streaming M=1 Baseline (Accelerate cblas_sgemv, FP32, median of 1000 runs)\n");
    for (int N : {1344, 2688}) {
      const int K = 1344;
      std::vector<float> x(K, 0.25f), W(size_t(K) * N, 0.01f), y(N, 0.0f);
      // Warmup
      for (int i = 0; i < 100; ++i) {
        cblas_sgemv(CblasRowMajor, CblasTrans, K, N, 1.0f, W.data(), N, x.data(), 1, 0.0f, y.data(), 1);
      }
      std::vector<double> us_list;
      us_list.reserve(1000);
      for (int i = 0; i < 1000; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        cblas_sgemv(CblasRowMajor, CblasTrans, K, N, 1.0f, W.data(), N, x.data(), 1, 0.0f, y.data(), 1);
        auto t1 = std::chrono::steady_clock::now();
        us_list.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
      }
      std::sort(us_list.begin(), us_list.end());
      double us = us_list[us_list.size() / 2];
      double flops = 2.0 * double(K) * double(N);
      double bytes = double(K * N + K + N) * 4.0;
      std::printf("  cblas_sgemv (1 x %4d x %4d): %6.1f us | %6.1f GFLOP/s | %5.1f GB/s\n",
                  K, N, us, (flops / 1e9) / (us / 1e6), (bytes / 1e9) / (us / 1e6));
    }
  }
  return 0;
}
