#pragma once
// wedderburn-gemm — Phase 7: Optional Apple MPS-Factored Plug-In (wedderburn_mps.h)
// Origin: [OUR IDEA: wedderburn-gemm]
// Provenance:
//   - Mirrors exports/cirnomars_v0.5_cuda/wedderburn_cuda_cublas.cuh: strictly OPTIONAL
//     Objective-C++ plug-in wrapping Apple MetalPerformanceShaders (MPSMatrixMultiplication)
//     behind our compiler's Maehara-Murota (R[D4], Cl(3,0), Cl(3,1)), Howell-Lafon (H 8M),
//     Gauss (C 3M), and Cayley-Dickson (O 32M) factorizations.
//   - Zero changes to the standalone zero-dependency compiler or base Metal shaders!
//   - Supports strict FP32 (A,B: FP32 -> C: FP32) and mixed FP16->FP32 (A,B: FP16 -> C: FP32).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "algebra_spec.hpp"
#include "maehara_murota.hpp"

#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace wb {
namespace mps {

struct MpsGemmKey {
  uint32_t M, N, K;
  bool transA, transB;
  double alpha, beta;
  bool operator<(const MpsGemmKey& o) const {
    return std::tie(M, N, K, transA, transB, alpha, beta) <
           std::tie(o.M, o.N, o.K, o.transA, o.transB, o.alpha, o.beta);
  }
};

// Lightweight MPSMatrixMultiplication kernel cache + pre-bound transform PSOs
struct WbMpsContext {
  id<MTLDevice> device = nil;
  std::map<MpsGemmKey, MPSMatrixMultiplication*> cache;

  explicit WbMpsContext(id<MTLDevice> dev) : device(dev) {}

  MPSMatrixMultiplication* get_gemm(uint32_t M, uint32_t N, uint32_t K,
                                    bool transA, bool transB,
                                    double alpha = 1.0, double beta = 0.0) {
    MpsGemmKey key{M, N, K, transA, transB, alpha, beta};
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

  // Encode a single real GEMM: C <- alpha * op(A) * op(B) + beta * C
  // A, B are in_fp16 ? FP16 : FP32; C is always FP32.
  void encode_real_gemm(id<MTLCommandBuffer> cmd,
                        id<MTLBuffer> bufA, NSUInteger offA,
                        id<MTLBuffer> bufB, NSUInteger offB,
                        id<MTLBuffer> bufC, NSUInteger offC,
                        uint32_t M, uint32_t N, uint32_t K,
                        bool transA, bool transB,
                        bool in_fp16,
                        double alpha = 1.0, double beta = 0.0) {
    const MPSDataType dt_in = in_fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const uint32_t a_rows = transA ? K : M;
    const uint32_t a_cols = transA ? M : K;
    const uint32_t b_rows = transB ? N : K;
    const uint32_t b_cols = transB ? K : N;

    MPSMatrixDescriptor* dA = [MPSMatrixDescriptor
        matrixDescriptorWithRows:a_rows
                         columns:a_cols
                        rowBytes:NSUInteger(a_cols) * elem_in
                        dataType:dt_in];
    MPSMatrixDescriptor* dB = [MPSMatrixDescriptor
        matrixDescriptorWithRows:b_rows
                         columns:b_cols
                        rowBytes:NSUInteger(b_cols) * elem_in
                        dataType:dt_in];
    MPSMatrixDescriptor* dC = [MPSMatrixDescriptor
        matrixDescriptorWithRows:M
                         columns:N
                        rowBytes:NSUInteger(N) * 4
                        dataType:MPSDataTypeFloat32];

    MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:dA];
    MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:dB];
    MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:dC];

    MPSMatrixMultiplication* mm = get_gemm(M, N, K, transA, transB, alpha, beta);
    [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
  }

  // Encode batched rank-R real GEMMs (planes r = 0..R-1) via MPSMatrixMultiplication
  void encode_batched_real_gemm(id<MTLCommandBuffer> cmd,
                                id<MTLBuffer> bufA, id<MTLBuffer> bufB, id<MTLBuffer> bufQ,
                                uint32_t R, uint32_t M, uint32_t N, uint32_t K,
                                bool transA, bool transB, bool in_fp16) {
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const NSUInteger planeA = NSUInteger(M) * NSUInteger(K) * elem_in;
    const NSUInteger planeB = NSUInteger(K) * NSUInteger(N) * elem_in;
    const NSUInteger planeQ = NSUInteger(M) * NSUInteger(N) * 4;
    for (uint32_t r = 0; r < R; ++r) {
      encode_real_gemm(cmd,
                       bufA, r * planeA,
                       bufB, r * planeB,
                       bufQ, r * planeQ,
                       M, N, K, transA, transB, in_fp16, 1.0, 0.0);
    }
  }

  // Encode MPS Naive structure-constant baseline (d^2 real GEMMs per algebra op)
  // Supports fwd (transA=false, transB=false), bwd_dA (false, true), bwd_dB (true, false).
  void encode_naive_alg_gemm(id<MTLCommandBuffer> cmd,
                             const AlgebraSpec& alg,
                             id<MTLBuffer> bufA, id<MTLBuffer> bufB, id<MTLBuffer> bufC,
                             uint32_t M, uint32_t N, uint32_t K,
                             bool transA, bool transB, bool in_fp16,
                             double alpha = 1.0, double beta = 0.0) {
    const int d = alg.dim;
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const NSUInteger planeA = NSUInteger(M) * NSUInteger(K) * elem_in;
    const NSUInteger planeB = NSUInteger(K) * NSUInteger(N) * elem_in;
    const NSUInteger planeC = NSUInteger(M) * NSUInteger(N) * 4;

    // Group nonzero T_{i,j,k} by output plane so first write uses caller's beta, subsequent use beta=1.0
    std::vector<bool> plane_init(d, false);
    for (int i = 0; i < d; ++i) {
      for (int j = 0; j < d; ++j) {
        for (int k = 0; k < d; ++k) {
          double t = alg.at(i, j, k);
          if (std::abs(t) <= 1e-14) continue;
          int pA = 0, pB = 0, pC = 0;
          if (!transA && !transB)      { pA = i; pB = j; pC = k; }  // fwd:    C_k += T_ijk A_i * B_j
          else if (!transA && transB)  { pA = k; pB = j; pC = i; }  // bwd_dA: dA_i += T_ijk dC_k * B_j^T
          else                         { pA = i; pB = k; pC = j; }  // bwd_dB: dB_j += T_ijk A_i^T * dC_k

          double eff_beta = plane_init[pC] ? 1.0 : beta;
          plane_init[pC] = true;
          encode_real_gemm(cmd,
                           bufA, NSUInteger(pA) * planeA,
                           bufB, NSUInteger(pB) * planeB,
                           bufC, NSUInteger(pC) * planeC,
                           M, N, K, transA, transB, in_fp16, alpha * t, eff_beta);
        }
      }
    }
  }

  // Encode Wedderburn-Packed MPS-Factored GEMM for ANY Maehara-Murota decomposition
  // with blocks over R and C (Cl(3,1) ~= M_4(R), Cl(3,0) ~= M_2(C), R[D4] ~= R^4 (+) M_2(R)):
  // Expects pA, pB already packed via wb_pack_<alg>, writes packed pC for wb_unpack_<alg>.
  void encode_wedderburn_packed_blocks(id<MTLCommandBuffer> cmd,
                                       const WedderburnDecomposition& dec,
                                       id<MTLBuffer> bufPA, id<MTLBuffer> bufPB, id<MTLBuffer> bufPC,
                                       uint32_t M, uint32_t N, uint32_t K,
                                       bool transA, bool transB, bool in_fp16) {
    const NSUInteger elem_in = in_fp16 ? 2 : 4;
    const NSUInteger planeA = NSUInteger(M) * NSUInteger(K);
    const NSUInteger planeB = NSUInteger(K) * NSUInteger(N);
    const NSUInteger planeC = NSUInteger(M) * NSUInteger(N);

    for (const auto& blk : dec.blocks) {
      const uint32_t n = uint32_t(blk.mat_n);
      const uint32_t n2 = n * n;
      const uint32_t Mn = M * n, Nn = N * n, Kn = K * n;
      if (blk.div_alg == DivAlg::R) {
        encode_real_gemm(cmd,
                         bufPA, NSUInteger(blk.f_offset) * planeA * elem_in,
                         bufPB, NSUInteger(blk.f_offset) * planeB * elem_in,
                         bufPC, NSUInteger(blk.f_offset) * planeC * 4,
                         Mn, Nn, Kn, transA, transB, in_fp16, 1.0, 0.0);
      } else if (blk.div_alg == DivAlg::C) {
        const NSUInteger offAr = NSUInteger(blk.f_offset) * planeA * elem_in;
        const NSUInteger offAi = NSUInteger(blk.f_offset + n2) * planeA * elem_in;
        const NSUInteger offBr = NSUInteger(blk.f_offset) * planeB * elem_in;
        const NSUInteger offBi = NSUInteger(blk.f_offset + n2) * planeB * elem_in;
        const NSUInteger offCr = NSUInteger(blk.f_offset) * planeC * 4;
        const NSUInteger offCi = NSUInteger(blk.f_offset + n2) * planeC * 4;

        if (!transA && !transB) {
          // Complex fwd: Cr = Ar*Br - Ai*Bi, Ci = Ar*Bi + Ai*Br
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, false, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, false, false, in_fp16, -1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, false, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, false, false, in_fp16,  1.0, 1.0);
        } else if (!transA && transB) {
          // Complex bwd_dA (dC * B*): Cr = dCr*Br^T + dCi*Bi^T, Ci = dCi*Br^T - dCr*Bi^T
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, false, true, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, false, true, in_fp16,  1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, false, true, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, false, true, in_fp16, -1.0, 1.0);
        } else {
          // Complex bwd_dB (A* * dC): Cr = Ar^T*dCr + Ai^T*dCi, Ci = Ar^T*dCi - Ai^T*dCr
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBr, bufPC, offCr, Mn, Nn, Kn, true, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBi, bufPC, offCr, Mn, Nn, Kn, true, false, in_fp16,  1.0, 1.0);
          encode_real_gemm(cmd, bufPA, offAr, bufPB, offBi, bufPC, offCi, Mn, Nn, Kn, true, false, in_fp16,  1.0, 0.0);
          encode_real_gemm(cmd, bufPA, offAi, bufPB, offBr, bufPC, offCi, Mn, Nn, Kn, true, false, in_fp16, -1.0, 1.0);
        }
      } else {
        throw std::runtime_error("encode_wedderburn_packed_blocks: H blocks should use Howell-Lafon 8M batched MPS");
      }
    }
  }
};

}  // namespace mps
}  // namespace wb
