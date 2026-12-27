// ============================================================================
// wedderburn-gemm — Generated Standalone Apple Metal Kernels (MSL 3.1 / 4.0)
// Contract Version: v0.1 (C4.2) — AUTO-GENERATED from Stage 0-3 IR
// Zero external dependencies. Supports:
//   - sg_fp16        : Portable Metal 3 simdgroup_matrix FP16->FP32 (STABLE)
//   - m4_fp16        : Apple M5 Metal 4 mpp::tensor_ops FP16->FP32 (STABLE)
//   - m4_fp16_minmul : Apple M5 Metal 4 cooperative_tensor fused 3M / 8M
//   - fp32           : Metal 4 FP32 (STABLE) + fp32_minmul (3M/8M) + MSL3 fallback
//   - Exact automatic backward (bwd_dA, bwd_dB) via cyclic transpose duality
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

#define WB_M4_BM 64
#define WB_M4_BN 64
#define WB_SG_BM 32
#define WB_SG_BN 32

struct WbGemmParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  float    alpha;
  float    beta;
};

// Utility: FP32 -> FP16 cast for SoA planes
kernel void wb_cast_f32_to_f16(device const float* src [[buffer(0)]],
                               device half* dst [[buffer(1)]],
                               constant uint32_t& count [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
  if (gid < count) dst[gid] = half(src[gid]);
}

#if __METAL_VERSION__ >= 400
// Shared Batched 64x64 dynamic_extent Metal 4 GEMM kernels (grid.z = R) for MIN_MUL
kernel void wb_batch_gemm_nn_f16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* Q_hat [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r = ulong(tgid.z);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      A_hat + r * ulong(M) * ulong(K), dextents<int32_t, 2>(K, M));
  auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      B_hat + r * ulong(K) * ulong(N), dextents<int32_t, 2>(N, K));
  auto tQ = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      Q_hat + r * ulong(M) * ulong(N), dextents<int32_t, 2>(N, M));
  auto sA = tA.slice(0, row0);
  auto sB = tB.slice(col0, 0);
  auto sQ = tQ.slice(col0, row0);
  op.run(sA, sB, sQ);
}

kernel void wb_batch_gemm_nt_f16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* Q_hat [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r = ulong(tgid.z);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      A_hat + r * ulong(M) * ulong(K), dextents<int32_t, 2>(K, M));
  auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      B_hat + r * ulong(K) * ulong(N), dextents<int32_t, 2>(K, N));
  auto tQ = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      Q_hat + r * ulong(M) * ulong(N), dextents<int32_t, 2>(N, M));
  auto sA = tA.slice(0, row0);
  auto sB = tB.slice(0, col0);
  auto sQ = tQ.slice(col0, row0);
  op.run(sA, sB, sQ);
}

kernel void wb_batch_gemm_tn_f16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* Q_hat [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r = ulong(tgid.z);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      A_hat + r * ulong(M) * ulong(K), dextents<int32_t, 2>(M, K));
  auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      B_hat + r * ulong(K) * ulong(N), dextents<int32_t, 2>(N, K));
  auto tQ = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      Q_hat + r * ulong(M) * ulong(N), dextents<int32_t, 2>(N, M));
  auto sA = tA.slice(row0, 0);
  auto sB = tB.slice(col0, 0);
  auto sQ = tQ.slice(col0, row0);
  op.run(sA, sB, sQ);
}

kernel void wb_batch_gemm_nn_f32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* Q_hat [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r = ulong(tgid.z);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      A_hat + r * ulong(M) * ulong(K), dextents<int32_t, 2>(K, M));
  auto tB = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      B_hat + r * ulong(K) * ulong(N), dextents<int32_t, 2>(N, K));
  auto tQ = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      Q_hat + r * ulong(M) * ulong(N), dextents<int32_t, 2>(N, M));
  auto sA = tA.slice(0, row0);
  auto sB = tB.slice(col0, 0);
  auto sQ = tQ.slice(col0, row0);
  op.run(sA, sB, sQ);
}

kernel void wb_batch_gemm_nt_f32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* Q_hat [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r = ulong(tgid.z);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      A_hat + r * ulong(M) * ulong(K), dextents<int32_t, 2>(K, M));
  auto tB = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      B_hat + r * ulong(K) * ulong(N), dextents<int32_t, 2>(K, N));
  auto tQ = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      Q_hat + r * ulong(M) * ulong(N), dextents<int32_t, 2>(N, M));
  auto sA = tA.slice(0, row0);
  auto sB = tB.slice(0, col0);
  auto sQ = tQ.slice(col0, row0);
  op.run(sA, sB, sQ);
}

kernel void wb_batch_gemm_tn_f32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* Q_hat [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r = ulong(tgid.z);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      A_hat + r * ulong(M) * ulong(K), dextents<int32_t, 2>(M, K));
  auto tB = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      B_hat + r * ulong(K) * ulong(N), dextents<int32_t, 2>(N, K));
  auto tQ = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      Q_hat + r * ulong(M) * ulong(N), dextents<int32_t, 2>(N, M));
  auto sA = tA.slice(row0, 0);
  auto sB = tB.slice(col0, 0);
  auto sQ = tQ.slice(col0, row0);
  op.run(sA, sB, sQ);
}

#endif

// ============================================================================
// Algebra: C (dim=2, STABLE rank=4, MIN_MUL rank=3)
// ============================================================================

kernel void wb_gemm_fwd_c_sg_fp16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);

  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

  auto run_pair = [&](int compA, int compB, float sign_f) {
    device const half* Ap = A + ulong(compA) * strideA;
    device const half* Bp = B + ulong(compB) * strideB;
    const half h_sign = half(sign_f);
    for (int k0 = 0; k0 < K; k0 += BK) {
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int r = idx >> 5;
        int c = idx & 31;
        int gr = row0 + r;
        int gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r;
        int bc = col0 + c;
        sB[r][c] = (br < K && bc < N) ? Bp[ulong(br) * ulong(N) + ulong(bc)] : half(0.0h);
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
  };

  switch (plane_out) {
    case 0:
      run_pair(0, 0, 1.0f);
      run_pair(1, 1, -1.0f);
      break;
    case 1:
      run_pair(0, 1, 1.0f);
      run_pair(1, 0, 1.0f);
      break;
  }

  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* Cp = C + ulong(plane_out) * strideC;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5;
    int c = idx & 31;
    int gr = row0 + r;
    int gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

kernel void wb_gemm_bwd_dA_c_sg_fp16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);

  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

  auto run_pair = [&](int compA, int compB, float sign_f) {
    device const half* Ap = A + ulong(compA) * strideA;
    device const half* Bp = B + ulong(compB) * strideB;
    const half h_sign = half(sign_f);
    for (int k0 = 0; k0 < K; k0 += BK) {
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int r = idx >> 5;
        int c = idx & 31;
        int gr = row0 + r;
        int gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r;
        int bc = col0 + c;
        sB[r][c] = (br < K && bc < N) ? Bp[ulong(bc) * ulong(K) + ulong(br)] : half(0.0h);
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
  };

  switch (plane_out) {
    case 0:
      run_pair(0, 0, 1.0f);
      run_pair(1, 1, 1.0f);
      break;
    case 1:
      run_pair(0, 1, -1.0f);
      run_pair(1, 0, 1.0f);
      break;
  }

  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* Cp = C + ulong(plane_out) * strideC;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5;
    int c = idx & 31;
    int gr = row0 + r;
    int gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

kernel void wb_gemm_bwd_dB_c_sg_fp16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);

  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

  auto run_pair = [&](int compA, int compB, float sign_f) {
    device const half* Ap = A + ulong(compA) * strideA;
    device const half* Bp = B + ulong(compB) * strideB;
    const half h_sign = half(sign_f);
    for (int k0 = 0; k0 < K; k0 += BK) {
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int r = idx >> 5;
        int c = idx & 31;
        int gr = row0 + r;
        int gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gk) * ulong(M) + ulong(gr)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r;
        int bc = col0 + c;
        sB[r][c] = (br < K && bc < N) ? Bp[ulong(br) * ulong(N) + ulong(bc)] : half(0.0h);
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
  };

  switch (plane_out) {
    case 0:
      run_pair(0, 0, 1.0f);
      run_pair(1, 1, 1.0f);
      break;
    case 1:
      run_pair(1, 0, -1.0f);
      run_pair(0, 1, 1.0f);
      break;
  }

  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* Cp = C + ulong(plane_out) * strideC;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5;
    int c = idx & 31;
    int gr = row0 + r;
    int gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#if __METAL_VERSION__ >= 400

kernel void wb_gemm_fwd_c_m4_fp16(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      break;
    }
    case 1: {
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(0); op_acc.run(sA, sB, c_pos); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_gemm_bwd_dA_c_m4_fp16(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      break;
    }
    case 1: {
      { auto sA = mkA(1); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_gemm_bwd_dB_c_m4_fp16(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(M, K));
    return t.slice(row0, 0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      break;
    }
    case 1: {
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(0); op_mul.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_prep_U_c_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = half(s0);
  dst[1UL * stride + ulong(gid)] = half(s1);
  dst[2UL * stride + ulong(gid)] = half(s0 + s1);
}

kernel void wb_prep_V_c_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = half(s0);
  dst[1UL * stride + ulong(gid)] = half(s1);
  dst[2UL * stride + ulong(gid)] = half(s0 + s1);
}

kernel void wb_prep_W_c_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = half(s0 - s1);
  dst[1UL * stride + ulong(gid)] = half(-s0 - s1);
  dst[2UL * stride + ulong(gid)] = half(s1);
}

kernel void wb_prep_U_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = float(s0);
  dst[1UL * stride + ulong(gid)] = float(s1);
  dst[2UL * stride + ulong(gid)] = float(s0 + s1);
}

kernel void wb_prep_V_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = float(s0);
  dst[1UL * stride + ulong(gid)] = float(s1);
  dst[2UL * stride + ulong(gid)] = float(s0 + s1);
}

kernel void wb_prep_W_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = float(s0 - s1);
  dst[1UL * stride + ulong(gid)] = float(-s0 - s1);
  dst[2UL * stride + ulong(gid)] = float(s1);
}

kernel void wb_recombine_W_c_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* C [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong plane_elems = ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= plane_elems) return;
  const float q0 = Q_hat[0UL * plane_elems + ulong(gid)];
  const float q1 = Q_hat[1UL * plane_elems + ulong(gid)];
  const float q2 = Q_hat[2UL * plane_elems + ulong(gid)];
  {
    const ulong off = 0UL * plane_elems + ulong(gid);
    const float v = q0 - q1;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 1UL * plane_elems + ulong(gid);
    const float v = -q0 - q1 + q2;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
}

kernel void wb_recombine_U_c_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* C [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong plane_elems = ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= plane_elems) return;
  const float q0 = Q_hat[0UL * plane_elems + ulong(gid)];
  const float q1 = Q_hat[1UL * plane_elems + ulong(gid)];
  const float q2 = Q_hat[2UL * plane_elems + ulong(gid)];
  {
    const ulong off = 0UL * plane_elems + ulong(gid);
    const float v = q0 + q2;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 1UL * plane_elems + ulong(gid);
    const float v = q1 + q2;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
}

kernel void wb_recombine_V_c_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* C [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong plane_elems = ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= plane_elems) return;
  const float q0 = Q_hat[0UL * plane_elems + ulong(gid)];
  const float q1 = Q_hat[1UL * plane_elems + ulong(gid)];
  const float q2 = Q_hat[2UL * plane_elems + ulong(gid)];
  {
    const ulong off = 0UL * plane_elems + ulong(gid);
    const float v = q0 + q2;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 1UL * plane_elems + ulong(gid);
    const float v = q1 + q2;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
}

kernel void wb_gemm_fwd_c_fp32(
    device float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      break;
    }
    case 1: {
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(0); op_acc.run(sA, sB, c_pos); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_gemm_bwd_dA_c_fp32(
    device float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      break;
    }
    case 1: {
      { auto sA = mkA(1); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_gemm_bwd_dB_c_fp32(
    device float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(M, K));
    return t.slice(row0, 0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      break;
    }
    case 1: {
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(0); op_mul.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

#else

kernel void wb_gemm_fwd_c_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int m = int(gid.y), n = int(gid.x), plane_out = int(gid.z);
  if (m >= M || n >= N || plane_out >= 2) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  float acc = 0.0f;
  auto dot_pair = [&](int ca, int cb, float sgn) {
    device const float* Ap = A + ulong(ca) * strideA;
    device const float* Bp = B + ulong(cb) * strideB;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) {
      float av = Ap[ulong(m) * ulong(K) + ulong(k)];
      float bv = Bp[ulong(k) * ulong(N) + ulong(n)];
      s = fma(av, bv, s);
    }
    acc = fma(sgn, s, acc);
  };
  switch (plane_out) {
    case 0:
      dot_pair(0, 0, 1.0f);
      dot_pair(1, 1, -1.0f);
      break;
    case 1:
      dot_pair(0, 1, 1.0f);
      dot_pair(1, 0, 1.0f);
      break;
  }
  ulong off = ulong(plane_out) * strideC + ulong(m) * ulong(N) + ulong(n);
  C[off] = (p.beta == 0.0f) ? (p.alpha * acc) : (p.alpha * acc + p.beta * C[off]);
}

kernel void wb_gemm_bwd_dA_c_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int m = int(gid.y), n = int(gid.x), plane_out = int(gid.z);
  if (m >= M || n >= N || plane_out >= 2) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  float acc = 0.0f;
  auto dot_pair = [&](int ca, int cb, float sgn) {
    device const float* Ap = A + ulong(ca) * strideA;
    device const float* Bp = B + ulong(cb) * strideB;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) {
      float av = Ap[ulong(m) * ulong(K) + ulong(k)];
      float bv = Bp[ulong(n) * ulong(K) + ulong(k)];
      s = fma(av, bv, s);
    }
    acc = fma(sgn, s, acc);
  };
  switch (plane_out) {
    case 0:
      dot_pair(0, 0, 1.0f);
      dot_pair(1, 1, 1.0f);
      break;
    case 1:
      dot_pair(0, 1, -1.0f);
      dot_pair(1, 0, 1.0f);
      break;
  }
  ulong off = ulong(plane_out) * strideC + ulong(m) * ulong(N) + ulong(n);
  C[off] = (p.beta == 0.0f) ? (p.alpha * acc) : (p.alpha * acc + p.beta * C[off]);
}

kernel void wb_gemm_bwd_dB_c_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int m = int(gid.y), n = int(gid.x), plane_out = int(gid.z);
  if (m >= M || n >= N || plane_out >= 2) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  float acc = 0.0f;
  auto dot_pair = [&](int ca, int cb, float sgn) {
    device const float* Ap = A + ulong(ca) * strideA;
    device const float* Bp = B + ulong(cb) * strideB;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) {
      float av = Ap[ulong(k) * ulong(M) + ulong(m)];
      float bv = Bp[ulong(k) * ulong(N) + ulong(n)];
      s = fma(av, bv, s);
    }
    acc = fma(sgn, s, acc);
  };
  switch (plane_out) {
    case 0:
      dot_pair(0, 0, 1.0f);
      dot_pair(1, 1, 1.0f);
      break;
    case 1:
      dot_pair(1, 0, -1.0f);
      dot_pair(0, 1, 1.0f);
      break;
  }
  ulong off = ulong(plane_out) * strideC + ulong(m) * ulong(N) + ulong(n);
  C[off] = (p.beta == 0.0f) ? (p.alpha * acc) : (p.alpha * acc + p.beta * C[off]);
}

#endif  // __METAL_VERSION__ >= 400

// ============================================================================
// Algebra: H (dim=4, STABLE rank=16, MIN_MUL rank=8)
// ============================================================================

kernel void wb_gemm_fwd_h_sg_fp16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);

  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

  auto run_pair = [&](int compA, int compB, float sign_f) {
    device const half* Ap = A + ulong(compA) * strideA;
    device const half* Bp = B + ulong(compB) * strideB;
    const half h_sign = half(sign_f);
    for (int k0 = 0; k0 < K; k0 += BK) {
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int r = idx >> 5;
        int c = idx & 31;
        int gr = row0 + r;
        int gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r;
        int bc = col0 + c;
        sB[r][c] = (br < K && bc < N) ? Bp[ulong(br) * ulong(N) + ulong(bc)] : half(0.0h);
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
  };

  switch (plane_out) {
    case 0:
      run_pair(0, 0, 1.0f);
      run_pair(1, 1, -1.0f);
      run_pair(2, 2, -1.0f);
      run_pair(3, 3, -1.0f);
      break;
    case 1:
      run_pair(0, 1, 1.0f);
      run_pair(1, 0, 1.0f);
      run_pair(2, 3, 1.0f);
      run_pair(3, 2, -1.0f);
      break;
    case 2:
      run_pair(0, 2, 1.0f);
      run_pair(1, 3, -1.0f);
      run_pair(2, 0, 1.0f);
      run_pair(3, 1, 1.0f);
      break;
    case 3:
      run_pair(0, 3, 1.0f);
      run_pair(1, 2, 1.0f);
      run_pair(2, 1, -1.0f);
      run_pair(3, 0, 1.0f);
      break;
  }

  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* Cp = C + ulong(plane_out) * strideC;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5;
    int c = idx & 31;
    int gr = row0 + r;
    int gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

kernel void wb_gemm_bwd_dA_h_sg_fp16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);

  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

  auto run_pair = [&](int compA, int compB, float sign_f) {
    device const half* Ap = A + ulong(compA) * strideA;
    device const half* Bp = B + ulong(compB) * strideB;
    const half h_sign = half(sign_f);
    for (int k0 = 0; k0 < K; k0 += BK) {
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int r = idx >> 5;
        int c = idx & 31;
        int gr = row0 + r;
        int gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r;
        int bc = col0 + c;
        sB[r][c] = (br < K && bc < N) ? Bp[ulong(bc) * ulong(K) + ulong(br)] : half(0.0h);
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
  };

  switch (plane_out) {
    case 0:
      run_pair(0, 0, 1.0f);
      run_pair(1, 1, 1.0f);
      run_pair(2, 2, 1.0f);
      run_pair(3, 3, 1.0f);
      break;
    case 1:
      run_pair(1, 0, 1.0f);
      run_pair(0, 1, -1.0f);
      run_pair(3, 2, 1.0f);
      run_pair(2, 3, -1.0f);
      break;
    case 2:
      run_pair(2, 0, 1.0f);
      run_pair(3, 1, -1.0f);
      run_pair(0, 2, -1.0f);
      run_pair(1, 3, 1.0f);
      break;
    case 3:
      run_pair(3, 0, 1.0f);
      run_pair(2, 1, 1.0f);
      run_pair(1, 2, -1.0f);
      run_pair(0, 3, -1.0f);
      break;
  }

  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* Cp = C + ulong(plane_out) * strideC;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5;
    int c = idx & 31;
    int gr = row0 + r;
    int gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

kernel void wb_gemm_bwd_dB_h_sg_fp16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);

  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

  auto run_pair = [&](int compA, int compB, float sign_f) {
    device const half* Ap = A + ulong(compA) * strideA;
    device const half* Bp = B + ulong(compB) * strideB;
    const half h_sign = half(sign_f);
    for (int k0 = 0; k0 < K; k0 += BK) {
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int r = idx >> 5;
        int c = idx & 31;
        int gr = row0 + r;
        int gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gk) * ulong(M) + ulong(gr)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r;
        int bc = col0 + c;
        sB[r][c] = (br < K && bc < N) ? Bp[ulong(br) * ulong(N) + ulong(bc)] : half(0.0h);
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
  };

  switch (plane_out) {
    case 0:
      run_pair(0, 0, 1.0f);
      run_pair(1, 1, 1.0f);
      run_pair(2, 2, 1.0f);
      run_pair(3, 3, 1.0f);
      break;
    case 1:
      run_pair(0, 1, 1.0f);
      run_pair(1, 0, -1.0f);
      run_pair(2, 3, -1.0f);
      run_pair(3, 2, 1.0f);
      break;
    case 2:
      run_pair(0, 2, 1.0f);
      run_pair(1, 3, 1.0f);
      run_pair(2, 0, -1.0f);
      run_pair(3, 1, -1.0f);
      break;
    case 3:
      run_pair(0, 3, 1.0f);
      run_pair(1, 2, -1.0f);
      run_pair(2, 1, 1.0f);
      run_pair(3, 0, -1.0f);
      break;
  }

  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* Cp = C + ulong(plane_out) * strideC;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5;
    int c = idx & 31;
    int gr = row0 + r;
    int gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#if __METAL_VERSION__ >= 400

kernel void wb_gemm_fwd_h_m4_fp16(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(2); auto sB = mkB(2); op_acc.run(sA, sB, c_neg); }
      { auto sA = mkA(3); auto sB = mkB(3); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 1: {
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(0); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(3); auto sB = mkB(2); op_mul.run(sA, sB, c_neg); }
      break;
    }
    case 2: {
      { auto sA = mkA(0); auto sB = mkB(2); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(0); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(3); op_mul.run(sA, sB, c_neg); }
      break;
    }
    case 3: {
      { auto sA = mkA(0); auto sB = mkB(3); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(0); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(2); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_gemm_bwd_dA_h_m4_fp16(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      break;
    }
    case 1: {
      { auto sA = mkA(1); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(2); auto sB = mkB(3); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 2: {
      { auto sA = mkA(2); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(3); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(0); auto sB = mkB(2); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 3: {
      { auto sA = mkA(3); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(2); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(0); auto sB = mkB(3); op_acc.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_gemm_bwd_dB_h_m4_fp16(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(M, K));
    return t.slice(row0, 0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      break;
    }
    case 1: {
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(0); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(2); auto sB = mkB(3); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 2: {
      { auto sA = mkA(0); auto sB = mkB(2); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(2); auto sB = mkB(0); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(3); auto sB = mkB(1); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 3: {
      { auto sA = mkA(0); auto sB = mkB(3); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(2); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(3); auto sB = mkB(0); op_acc.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_prep_U_h_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  const float s2 = float(src[2UL * stride + ulong(gid)]);
  const float s3 = float(src[3UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = half(s0 + s1);
  dst[1UL * stride + ulong(gid)] = half(-s2 + s3);
  dst[2UL * stride + ulong(gid)] = half(-s0 + s1);
  dst[3UL * stride + ulong(gid)] = half(s2 + s3);
  dst[4UL * stride + ulong(gid)] = half(s1 + s3);
  dst[5UL * stride + ulong(gid)] = half(s1 - s3);
  dst[6UL * stride + ulong(gid)] = half(s0 + s2);
  dst[7UL * stride + ulong(gid)] = half(s0 - s2);
}

kernel void wb_prep_V_h_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  const float s2 = float(src[2UL * stride + ulong(gid)]);
  const float s3 = float(src[3UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = half(s0 + s1);
  dst[1UL * stride + ulong(gid)] = half(s2 - s3);
  dst[2UL * stride + ulong(gid)] = half(s2 + s3);
  dst[3UL * stride + ulong(gid)] = half(-s0 + s1);
  dst[4UL * stride + ulong(gid)] = half(s1 + s2);
  dst[5UL * stride + ulong(gid)] = half(s1 - s2);
  dst[6UL * stride + ulong(gid)] = half(s0 - s3);
  dst[7UL * stride + ulong(gid)] = half(s0 + s3);
}

kernel void wb_prep_W_h_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  const float s2 = float(src[2UL * stride + ulong(gid)]);
  const float s3 = float(src[3UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = half(s1);
  dst[1UL * stride + ulong(gid)] = half(s0);
  dst[2UL * stride + ulong(gid)] = half(-s2);
  dst[3UL * stride + ulong(gid)] = half(-s3);
  dst[4UL * stride + ulong(gid)] = half(-0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3);
  dst[5UL * stride + ulong(gid)] = half(-0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3);
  dst[6UL * stride + ulong(gid)] = half(0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3);
  dst[7UL * stride + ulong(gid)] = half(0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3);
}

kernel void wb_prep_U_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  const float s2 = float(src[2UL * stride + ulong(gid)]);
  const float s3 = float(src[3UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = float(s0 + s1);
  dst[1UL * stride + ulong(gid)] = float(-s2 + s3);
  dst[2UL * stride + ulong(gid)] = float(-s0 + s1);
  dst[3UL * stride + ulong(gid)] = float(s2 + s3);
  dst[4UL * stride + ulong(gid)] = float(s1 + s3);
  dst[5UL * stride + ulong(gid)] = float(s1 - s3);
  dst[6UL * stride + ulong(gid)] = float(s0 + s2);
  dst[7UL * stride + ulong(gid)] = float(s0 - s2);
}

kernel void wb_prep_V_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  const float s2 = float(src[2UL * stride + ulong(gid)]);
  const float s3 = float(src[3UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = float(s0 + s1);
  dst[1UL * stride + ulong(gid)] = float(s2 - s3);
  dst[2UL * stride + ulong(gid)] = float(s2 + s3);
  dst[3UL * stride + ulong(gid)] = float(-s0 + s1);
  dst[4UL * stride + ulong(gid)] = float(s1 + s2);
  dst[5UL * stride + ulong(gid)] = float(s1 - s2);
  dst[6UL * stride + ulong(gid)] = float(s0 - s3);
  dst[7UL * stride + ulong(gid)] = float(s0 + s3);
}

kernel void wb_prep_W_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = float(src[0UL * stride + ulong(gid)]);
  const float s1 = float(src[1UL * stride + ulong(gid)]);
  const float s2 = float(src[2UL * stride + ulong(gid)]);
  const float s3 = float(src[3UL * stride + ulong(gid)]);
  dst[0UL * stride + ulong(gid)] = float(s1);
  dst[1UL * stride + ulong(gid)] = float(s0);
  dst[2UL * stride + ulong(gid)] = float(-s2);
  dst[3UL * stride + ulong(gid)] = float(-s3);
  dst[4UL * stride + ulong(gid)] = float(-0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3);
  dst[5UL * stride + ulong(gid)] = float(-0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3);
  dst[6UL * stride + ulong(gid)] = float(0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3);
  dst[7UL * stride + ulong(gid)] = float(0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3);
}

kernel void wb_recombine_W_h_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* C [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong plane_elems = ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= plane_elems) return;
  const float q0 = Q_hat[0UL * plane_elems + ulong(gid)];
  const float q1 = Q_hat[1UL * plane_elems + ulong(gid)];
  const float q2 = Q_hat[2UL * plane_elems + ulong(gid)];
  const float q3 = Q_hat[3UL * plane_elems + ulong(gid)];
  const float q4 = Q_hat[4UL * plane_elems + ulong(gid)];
  const float q5 = Q_hat[5UL * plane_elems + ulong(gid)];
  const float q6 = Q_hat[6UL * plane_elems + ulong(gid)];
  const float q7 = Q_hat[7UL * plane_elems + ulong(gid)];
  {
    const ulong off = 0UL * plane_elems + ulong(gid);
    const float v = q1 - 0.5f * q4 - 0.5f * q5 + 0.5f * q6 + 0.5f * q7;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 1UL * plane_elems + ulong(gid);
    const float v = q0 - 0.5f * q4 - 0.5f * q5 - 0.5f * q6 - 0.5f * q7;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 2UL * plane_elems + ulong(gid);
    const float v = -q2 + 0.5f * q4 - 0.5f * q5 + 0.5f * q6 - 0.5f * q7;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 3UL * plane_elems + ulong(gid);
    const float v = -q3 + 0.5f * q4 - 0.5f * q5 - 0.5f * q6 + 0.5f * q7;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
}

kernel void wb_recombine_U_h_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* C [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong plane_elems = ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= plane_elems) return;
  const float q0 = Q_hat[0UL * plane_elems + ulong(gid)];
  const float q1 = Q_hat[1UL * plane_elems + ulong(gid)];
  const float q2 = Q_hat[2UL * plane_elems + ulong(gid)];
  const float q3 = Q_hat[3UL * plane_elems + ulong(gid)];
  const float q4 = Q_hat[4UL * plane_elems + ulong(gid)];
  const float q5 = Q_hat[5UL * plane_elems + ulong(gid)];
  const float q6 = Q_hat[6UL * plane_elems + ulong(gid)];
  const float q7 = Q_hat[7UL * plane_elems + ulong(gid)];
  {
    const ulong off = 0UL * plane_elems + ulong(gid);
    const float v = q0 - q2 + q6 + q7;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 1UL * plane_elems + ulong(gid);
    const float v = q0 + q2 + q4 + q5;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 2UL * plane_elems + ulong(gid);
    const float v = -q1 + q3 + q6 - q7;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 3UL * plane_elems + ulong(gid);
    const float v = q1 + q3 + q4 - q5;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
}

kernel void wb_recombine_V_h_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* C [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong plane_elems = ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= plane_elems) return;
  const float q0 = Q_hat[0UL * plane_elems + ulong(gid)];
  const float q1 = Q_hat[1UL * plane_elems + ulong(gid)];
  const float q2 = Q_hat[2UL * plane_elems + ulong(gid)];
  const float q3 = Q_hat[3UL * plane_elems + ulong(gid)];
  const float q4 = Q_hat[4UL * plane_elems + ulong(gid)];
  const float q5 = Q_hat[5UL * plane_elems + ulong(gid)];
  const float q6 = Q_hat[6UL * plane_elems + ulong(gid)];
  const float q7 = Q_hat[7UL * plane_elems + ulong(gid)];
  {
    const ulong off = 0UL * plane_elems + ulong(gid);
    const float v = q0 - q3 + q6 + q7;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 1UL * plane_elems + ulong(gid);
    const float v = q0 + q3 + q4 + q5;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 2UL * plane_elems + ulong(gid);
    const float v = q1 + q2 + q4 - q5;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
  {
    const ulong off = 3UL * plane_elems + ulong(gid);
    const float v = -q1 + q2 - q6 + q7;
    C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
  }
}

kernel void wb_gemm_fwd_h_fp32(
    device float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(2); auto sB = mkB(2); op_acc.run(sA, sB, c_neg); }
      { auto sA = mkA(3); auto sB = mkB(3); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 1: {
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(0); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(3); auto sB = mkB(2); op_mul.run(sA, sB, c_neg); }
      break;
    }
    case 2: {
      { auto sA = mkA(0); auto sB = mkB(2); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(0); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(3); op_mul.run(sA, sB, c_neg); }
      break;
    }
    case 3: {
      { auto sA = mkA(0); auto sB = mkB(3); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(0); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(2); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_gemm_bwd_dA_h_fp32(
    device float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      break;
    }
    case 1: {
      { auto sA = mkA(1); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(2); auto sB = mkB(3); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 2: {
      { auto sA = mkA(2); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(3); auto sB = mkB(1); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(0); auto sB = mkB(2); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 3: {
      { auto sA = mkA(3); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(2); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(0); auto sB = mkB(3); op_acc.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

kernel void wb_gemm_bwd_dB_h_fp32(
    device float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * WB_M4_BM;
  const int col0 = int(tgid.x) * WB_M4_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);

  constexpr auto desc_mul = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(
      WB_M4_BM, WB_M4_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A + ulong(comp) * strideA, dextents<int32_t, 2>(M, K));
    return t.slice(row0, 0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);

  auto sA_probe = mkA(0);
  auto sB_probe = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
  bool has_neg = false;

  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      break;
    }
    case 1: {
      { auto sA = mkA(0); auto sB = mkB(1); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(3); auto sB = mkB(2); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(0); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(2); auto sB = mkB(3); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 2: {
      { auto sA = mkA(0); auto sB = mkB(2); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(1); auto sB = mkB(3); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(2); auto sB = mkB(0); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(3); auto sB = mkB(1); op_acc.run(sA, sB, c_neg); }
      break;
    }
    case 3: {
      { auto sA = mkA(0); auto sB = mkB(3); op_mul.run(sA, sB, c_pos); }
      { auto sA = mkA(2); auto sB = mkB(1); op_acc.run(sA, sB, c_pos); }
      has_neg = true;
      { auto sA = mkA(1); auto sB = mkB(2); op_mul.run(sA, sB, c_neg); }
      { auto sA = mkA(3); auto sB = mkB(0); op_acc.run(sA, sB, c_neg); }
      break;
    }
  }

  if (p.beta == 0.0f) {
    if (has_neg || p.alpha != 1.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
        if (c_pos.is_valid_element(i)) {
          float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
          c_pos[i] = p.alpha * v;
        }
      }
    }
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(sA_probe), decltype(sB_probe), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
      if (c_pos.is_valid_element(i)) {
        float v = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
        c_pos[i] = p.alpha * v + p.beta * c_old[i];
      }
    }
  }
  c_pos.store(sC);
}

#else

kernel void wb_gemm_fwd_h_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int m = int(gid.y), n = int(gid.x), plane_out = int(gid.z);
  if (m >= M || n >= N || plane_out >= 4) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  float acc = 0.0f;
  auto dot_pair = [&](int ca, int cb, float sgn) {
    device const float* Ap = A + ulong(ca) * strideA;
    device const float* Bp = B + ulong(cb) * strideB;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) {
      float av = Ap[ulong(m) * ulong(K) + ulong(k)];
      float bv = Bp[ulong(k) * ulong(N) + ulong(n)];
      s = fma(av, bv, s);
    }
    acc = fma(sgn, s, acc);
  };
  switch (plane_out) {
    case 0:
      dot_pair(0, 0, 1.0f);
      dot_pair(1, 1, -1.0f);
      dot_pair(2, 2, -1.0f);
      dot_pair(3, 3, -1.0f);
      break;
    case 1:
      dot_pair(0, 1, 1.0f);
      dot_pair(1, 0, 1.0f);
      dot_pair(2, 3, 1.0f);
      dot_pair(3, 2, -1.0f);
      break;
    case 2:
      dot_pair(0, 2, 1.0f);
      dot_pair(1, 3, -1.0f);
      dot_pair(2, 0, 1.0f);
      dot_pair(3, 1, 1.0f);
      break;
    case 3:
      dot_pair(0, 3, 1.0f);
      dot_pair(1, 2, 1.0f);
      dot_pair(2, 1, -1.0f);
      dot_pair(3, 0, 1.0f);
      break;
  }
  ulong off = ulong(plane_out) * strideC + ulong(m) * ulong(N) + ulong(n);
  C[off] = (p.beta == 0.0f) ? (p.alpha * acc) : (p.alpha * acc + p.beta * C[off]);
}

kernel void wb_gemm_bwd_dA_h_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int m = int(gid.y), n = int(gid.x), plane_out = int(gid.z);
  if (m >= M || n >= N || plane_out >= 4) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  float acc = 0.0f;
  auto dot_pair = [&](int ca, int cb, float sgn) {
    device const float* Ap = A + ulong(ca) * strideA;
    device const float* Bp = B + ulong(cb) * strideB;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) {
      float av = Ap[ulong(m) * ulong(K) + ulong(k)];
      float bv = Bp[ulong(n) * ulong(K) + ulong(k)];
      s = fma(av, bv, s);
    }
    acc = fma(sgn, s, acc);
  };
  switch (plane_out) {
    case 0:
      dot_pair(0, 0, 1.0f);
      dot_pair(1, 1, 1.0f);
      dot_pair(2, 2, 1.0f);
      dot_pair(3, 3, 1.0f);
      break;
    case 1:
      dot_pair(1, 0, 1.0f);
      dot_pair(0, 1, -1.0f);
      dot_pair(3, 2, 1.0f);
      dot_pair(2, 3, -1.0f);
      break;
    case 2:
      dot_pair(2, 0, 1.0f);
      dot_pair(3, 1, -1.0f);
      dot_pair(0, 2, -1.0f);
      dot_pair(1, 3, 1.0f);
      break;
    case 3:
      dot_pair(3, 0, 1.0f);
      dot_pair(2, 1, 1.0f);
      dot_pair(1, 2, -1.0f);
      dot_pair(0, 3, -1.0f);
      break;
  }
  ulong off = ulong(plane_out) * strideC + ulong(m) * ulong(N) + ulong(n);
  C[off] = (p.beta == 0.0f) ? (p.alpha * acc) : (p.alpha * acc + p.beta * C[off]);
}

kernel void wb_gemm_bwd_dB_h_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int m = int(gid.y), n = int(gid.x), plane_out = int(gid.z);
  if (m >= M || n >= N || plane_out >= 4) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  float acc = 0.0f;
  auto dot_pair = [&](int ca, int cb, float sgn) {
    device const float* Ap = A + ulong(ca) * strideA;
    device const float* Bp = B + ulong(cb) * strideB;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) {
      float av = Ap[ulong(k) * ulong(M) + ulong(m)];
      float bv = Bp[ulong(k) * ulong(N) + ulong(n)];
      s = fma(av, bv, s);
    }
    acc = fma(sgn, s, acc);
  };
  switch (plane_out) {
    case 0:
      dot_pair(0, 0, 1.0f);
      dot_pair(1, 1, 1.0f);
      dot_pair(2, 2, 1.0f);
      dot_pair(3, 3, 1.0f);
      break;
    case 1:
      dot_pair(0, 1, 1.0f);
      dot_pair(1, 0, -1.0f);
      dot_pair(2, 3, -1.0f);
      dot_pair(3, 2, 1.0f);
      break;
    case 2:
      dot_pair(0, 2, 1.0f);
      dot_pair(1, 3, 1.0f);
      dot_pair(2, 0, -1.0f);
      dot_pair(3, 1, -1.0f);
      break;
    case 3:
      dot_pair(0, 3, 1.0f);
      dot_pair(1, 2, -1.0f);
      dot_pair(2, 1, 1.0f);
      dot_pair(3, 0, -1.0f);
      break;
  }
  ulong off = ulong(plane_out) * strideC + ulong(m) * ulong(N) + ulong(n);
  C[off] = (p.beta == 0.0f) ? (p.alpha * acc) : (p.alpha * acc + p.beta * C[off]);
}

#endif  // __METAL_VERSION__ >= 400

