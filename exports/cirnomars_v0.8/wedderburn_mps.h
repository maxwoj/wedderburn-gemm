#pragma once
// ============================================================================
// wedderburn-gemm — Optional Standalone Apple MPS-Factored Plug-In (v0.7)
// Origin: [OUR IDEA: wedderburn-gemm] (AUTO-GENERATED)
// Depends ONLY on wedderburn_abi.h and Apple Metal / MetalPerformanceShaders.
// Mirrors wedderburn_cuda_cublas.cuh for portable Apple Silicon (M1-M5) Macs.
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "wedderburn_abi.h"

#include <cstdint>
#include <map>
#include <tuple>

namespace wb_mps {

struct GemmKey {
  uint32_t M, N, K;
  bool transA, transB;
  double alpha, beta;
  bool operator<(const GemmKey& o) const {
    return std::tie(M, N, K, transA, transB, alpha, beta) <
           std::tie(o.M, o.N, o.K, o.transA, o.transB, o.alpha, o.beta);
  }
};

struct Context {
  id<MTLDevice> device = nil;
  std::map<GemmKey, MPSMatrixMultiplication*> cache;

  explicit Context(id<MTLDevice> dev) : device(dev) {}

  MPSMatrixMultiplication* get_gemm(uint32_t M, uint32_t N, uint32_t K,
                                    bool transA, bool transB,
                                    double alpha = 1.0, double beta = 0.0) {
    GemmKey key{M, N, K, transA, transB, alpha, beta};
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
        initWithDevice:device
         transposeLeft:transA
        transposeRight:transB
            resultRows:M
         resultColumns:N
       interiorColumns:K
                 alpha:alpha
                  beta:beta];
    cache[key] = mm;
    return mm;
  }

  void encode_real_gemm(id<MTLCommandBuffer> cmd,
                        id<MTLBuffer> bufA, NSUInteger offA,
                        id<MTLBuffer> bufB, NSUInteger offB,
                        id<MTLBuffer> bufC, NSUInteger offC,
                        uint32_t M, uint32_t N, uint32_t K,
                        bool transA, bool transB, bool in_fp16,
                        double alpha = 1.0, double beta = 0.0) {
    const MPSDataType dt_in = in_fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const uint32_t a_rows = transA ? K : M, a_cols = transA ? M : K;
    const uint32_t b_rows = transB ? N : K, b_cols = transB ? K : N;
    MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows columns:a_cols rowBytes:NSUInteger(a_cols) * elem_in dataType:dt_in];
    MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows columns:b_cols rowBytes:NSUInteger(b_cols) * elem_in dataType:dt_in];
    MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M columns:N rowBytes:NSUInteger(N) * 4 dataType:MPSDataTypeFloat32];
    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:dA];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:dB];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:dC];
    [get_gemm(M, N, K, transA, transB, alpha, beta) encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
  }

  // Batched rank-R real GEMMs (for C 3M, H 8M, Octonions O 32M)
  void encode_batched_gemm(id<MTLCommandBuffer> cmd,
                           id<MTLBuffer> bufA, id<MTLBuffer> bufB, id<MTLBuffer> bufQ,
                           uint32_t R, uint32_t M, uint32_t N, uint32_t K,
                           bool transA, bool transB, bool in_fp16) {
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const NSUInteger planeA = NSUInteger(M) * NSUInteger(K) * elem_in;
    const NSUInteger planeB = NSUInteger(K) * NSUInteger(N) * elem_in;
    const NSUInteger planeQ = NSUInteger(M) * NSUInteger(N) * 4;
    for (uint32_t r = 0; r < R; ++r) {
      encode_real_gemm(cmd, bufA, r * planeA, bufB, r * planeB, bufQ, r * planeQ,
                       M, N, K, transA, transB, in_fp16, 1.0, 0.0);
    }
  }

  // Generic Wedderburn-Packed block dispatch driven directly by WB_ALGEBRAS[idx]!
  void encode_wedderburn_groups(id<MTLCommandBuffer> cmd,
                                const WbAlgDesc& desc,
                                id<MTLBuffer> bufPA, id<MTLBuffer> bufPB, id<MTLBuffer> bufPC,
                                uint32_t M, uint32_t N, uint32_t K,
                                bool transA, bool transB, bool in_fp16) {
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const NSUInteger planeA = NSUInteger(M) * NSUInteger(K);
    const NSUInteger planeB = NSUInteger(K) * NSUInteger(N);
    const NSUInteger planeC = NSUInteger(M) * NSUInteger(N);
    for (uint32_t gi = 0; gi < desc.num_groups; ++gi) {
      const WbBlockGroupDesc& g = desc.groups[gi];
      const uint32_t n = g.mat_n, n2 = n * n;
      const uint32_t Mn = M * n, Nn = N * n, Kn = K * n;
      if (g.div_type == WbDivType::R) {
        for (uint32_t b = 0; b < g.batch_count; ++b) {
          const NSUInteger off = NSUInteger(g.f_offset + b * n2);
          encode_real_gemm(cmd, bufPA, off * planeA * elem_in, bufPB, off * planeB * elem_in,
                           bufPC, off * planeC * 4, Mn, Nn, Kn, transA, transB, in_fp16, 1.0, 0.0);
        }
      } else if (g.div_type == WbDivType::C) {
        const NSUInteger offAr = NSUInteger(g.f_offset) * planeA * elem_in;
        const NSUInteger offAi = NSUInteger(g.f_offset + n2) * planeA * elem_in;
        const NSUInteger offBr = NSUInteger(g.f_offset) * planeB * elem_in;
        const NSUInteger offBi = NSUInteger(g.f_offset + n2) * planeB * elem_in;
        const NSUInteger offCr = NSUInteger(g.f_offset) * planeC * 4;
        const NSUInteger offCi = NSUInteger(g.f_offset + n2) * planeC * 4;
        if (!transA && !transB) {
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, false, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, false, false, in_fp16, -1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, false, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, false, false, in_fp16,  1.0, 1.0);
        } else if (!transA && transB) {
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, false, true, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, false, true, in_fp16,  1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, false, true, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, false, true, in_fp16, -1.0, 1.0);
        } else {
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, true, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, true, false, in_fp16,  1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, true, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, true, false, in_fp16, -1.0, 1.0);
        }
      }
    }
  }
};

}  // namespace wb_mps
