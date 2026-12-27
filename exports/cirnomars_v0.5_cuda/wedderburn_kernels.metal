// ============================================================================
// wedderburn-gemm — Generated Standalone Apple Metal Kernels (MSL 3.1 / 4.0)
// Contract Version: v0.3 — AUTO-GENERATED for C, H, Cl(3,0), R[D4]
// Zero external dependencies. Supports:
//   - Direct division leaves (C, H): fp32, fp32_minmul, sg_fp16, m4_fp16, m4_fp16_minmul
//   - Packed Block-Wedderburn (Cl(3,0), R[D4], or any *-alg): coalesced pack/unpack
//   - Auto-generated fused Row-Major <-> Wedderburn & f32->f16 single-pass bridges
//   - On-GPU C4-POLAR PolarNS5 Phi-pack/unpack, Frobenius norm reduction & axpby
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
#define WB_M4_FUSED_BM 32
#define WB_M4_FUSED_BN 64
#define WB_SG_BM 32
#define WB_SG_BN 32

struct WbGemmParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  float    alpha;
  float    beta;
};

struct WbBridgeParams {
  uint32_t M;
  uint32_t K_a;
  uint32_t n;
  float    alpha;
  float    beta;
};

struct WbAxpbyParams {
  uint32_t count;
  float    a;
  float    b;
};

struct WbPolarPackParams {
  uint32_t R;
  uint32_t C;
  float    eps_ns;
};

kernel void wb_cast_f32_to_f16(device const float* src [[buffer(0)]],
                               device half* dst [[buffer(1)]],
                               constant uint32_t& count [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
  if (gid < count) dst[gid] = half(src[gid]);
}

kernel void wb_axpby_f32(device const float* x [[buffer(0)]],
                         device const float* y [[buffer(1)]],
                         device float* dst [[buffer(2)]],
                         constant WbAxpbyParams& p [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
  if (gid < p.count) dst[gid] = p.a * x[gid] + p.b * y[gid];
}

kernel void wb_sum_sq_part_f32(device const float* src [[buffer(0)]],
                               device float* partials [[buffer(1)]],
                               constant uint32_t& count [[buffer(2)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint ntg [[threadgroups_per_grid]]) {
  threadgroup float smem[256];
  float acc = 0.0f;
  const uint stride = ntg * 256u;
  for (uint i = tgid * 256u + tid; i < count; i += stride) { float v = src[i]; acc += v * v; }
  smem[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) smem[tid] += smem[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) partials[tgid] = smem[0];
}

kernel void wb_sum_sq_final_f32(device const float* partials [[buffer(0)]],
                                device float* out_sum_sq [[buffer(1)]],
                                constant uint32_t& n_part [[buffer(2)]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float smem[256];
  float acc = 0.0f;
  for (uint i = tid; i < n_part; i += 256u) acc += partials[i];
  smem[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) smem[tid] += smem[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) out_sum_sq[0] = smem[0];
}

kernel void wb_rm_to_soa_f16(device const float* src [[buffer(0)]],
                             device half* dst [[buffer(1)]],
                             constant WbBridgeParams& p [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, row = gid.y, D = p.n * p.K_a;
  if (row >= p.M || col >= D) return;
  const uint c = col / p.K_a, k = col - c * p.K_a;
  dst[ulong(c) * ulong(p.M) * ulong(p.K_a) + ulong(row) * ulong(p.K_a) + ulong(k)] =
      half(src[ulong(row) * ulong(D) + ulong(col)]);
}

kernel void wb_rm_to_soa_f32(device const float* src [[buffer(0)]],
                             device float* dst [[buffer(1)]],
                             constant WbBridgeParams& p [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, row = gid.y, D = p.n * p.K_a;
  if (row >= p.M || col >= D) return;
  const uint c = col / p.K_a, k = col - c * p.K_a;
  dst[ulong(c) * ulong(p.M) * ulong(p.K_a) + ulong(row) * ulong(p.K_a) + ulong(k)] =
      src[ulong(row) * ulong(D) + ulong(col)];
}

kernel void wb_soa_to_rm_f32(device const float* src [[buffer(0)]],
                             device float* dst [[buffer(1)]],
                             constant WbBridgeParams& p [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x, row = gid.y, D = p.n * p.K_a;
  if (row >= p.M || col >= D) return;
  const uint c = col / p.K_a, k = col - c * p.K_a;
  const float v = src[ulong(c) * ulong(p.M) * ulong(p.K_a) + ulong(row) * ulong(p.K_a) + ulong(k)];
  const ulong out_idx = ulong(row) * ulong(D) + ulong(col);
  dst[out_idx] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[out_idx]);
}

// Coalesced float4/half2 S^3 ~= C^2 Minimal Spinor-Module Bridges (Zero F-multiply on activations!)
// Interleaved AoS [M, K_s, 4] (re0, im0, re1, im1) <-> Complex SoA [2, M, 2*K_s]
kernel void wb_spinor_aos_to_c2_f16(device const float4* src [[buffer(0)]],
                                    device half2* dst [[buffer(1)]],
                                    constant WbBridgeParams& p [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const float4 v = src[idx];
  dst[idx]          = half2(half(v.x), half(v.z));
  dst[plane2 + idx] = half2(half(v.y), half(v.w));
}

kernel void wb_spinor_aos_to_c2_f32(device const float4* src [[buffer(0)]],
                                    device float2* dst [[buffer(1)]],
                                    constant WbBridgeParams& p [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const float4 v = src[idx];
  dst[idx]          = float2(v.x, v.z);
  dst[plane2 + idx] = float2(v.y, v.w);
}

kernel void wb_c2_to_spinor_aos_f32(device const float2* src [[buffer(0)]],
                                    device float4* dst [[buffer(1)]],
                                    constant WbBridgeParams& p [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const float2 re = src[idx];
  const float2 im = src[plane2 + idx];
  const float4 v = float4(re.x, im.x, re.y, im.y);
  dst[idx] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[idx]);
}

// Block-concatenated RM [M, 4*K_s] ([re0|im0|re1|im1]) <-> Complex SoA [2, M, 2*K_s]
kernel void wb_spinor_rm_to_c2_f16(device const float* src [[buffer(0)]],
                                   device half2* dst [[buffer(1)]],
                                   constant WbBridgeParams& p [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);
  dst[idx]          = half2(half(src[base + 0UL * p.K_a]), half(src[base + 2UL * p.K_a]));
  dst[plane2 + idx] = half2(half(src[base + 1UL * p.K_a]), half(src[base + 3UL * p.K_a]));
}

kernel void wb_spinor_rm_to_c2_f32(device const float* src [[buffer(0)]],
                                   device float2* dst [[buffer(1)]],
                                   constant WbBridgeParams& p [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);
  dst[idx]          = float2(src[base + 0UL * p.K_a], src[base + 2UL * p.K_a]);
  dst[plane2 + idx] = float2(src[base + 1UL * p.K_a], src[base + 3UL * p.K_a]);
}

kernel void wb_c2_to_spinor_rm_f32(device const float2* src [[buffer(0)]],
                                   device float* dst [[buffer(1)]],
                                   constant WbBridgeParams& p [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const float2 re = src[idx], im = src[plane2 + idx];
  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);
  const float vals[4] = {re.x, im.x, re.y, im.y};
  for (uint c = 0; c < 4u; ++c) {
    const ulong off = base + ulong(c) * ulong(p.K_a);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);
  }
}

// Portable Metal 3 simdgroup_matrix batched real GEMMs (for R blocks & R[D4])
kernel void wb_sg_batch_gemm_nn_f16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r_idx = ulong(tgid.z);
  device const half* Ap = A + r_idx * ulong(M) * ulong(K);
  device const half* Bp = B + r_idx * ulong(K) * ulong(N);
  device float* Cp = C + r_idx * ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);
  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
  for (int k0 = 0; k0 < K; k0 += BK) {
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      int idx = tid + step * 128;
      int r = idx >> 5, c = idx & 31;
      int gr = row0 + r, gk = k0 + c;
      sA[r][c] = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
      int br = k0 + r, bc = col0 + c;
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
  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

kernel void wb_sg_batch_gemm_nt_f16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r_idx = ulong(tgid.z);
  device const half* Ap = A + r_idx * ulong(M) * ulong(K);
  device const half* Bp = B + r_idx * ulong(K) * ulong(N);
  device float* Cp = C + r_idx * ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);
  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
  for (int k0 = 0; k0 < K; k0 += BK) {
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      int idx = tid + step * 128;
      int r = idx >> 5, c = idx & 31;
      int gr = row0 + r, gk = k0 + c;
      sA[r][c] = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
      int br = k0 + r, bc = col0 + c;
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
  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

kernel void wb_sg_batch_gemm_tn_f16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  constexpr int BM = WB_SG_BM, BN = WB_SG_BN, BK = 32;
  const int row0 = int(tgid.y) * BM;
  const int col0 = int(tgid.x) * BN;
  if (row0 >= M || col0 >= N) return;
  const ulong r_idx = ulong(tgid.z);
  device const half* Ap = A + r_idx * ulong(M) * ulong(K);
  device const half* Bp = B + r_idx * ulong(K) * ulong(N);
  device float* Cp = C + r_idx * ulong(M) * ulong(N);
  const int sg_r = int(sg_id >> 1) * 16;
  const int sg_c = int(sg_id & 1) * 16;
  const int tid = int(sg_id) * 32 + int(lane);
  threadgroup half sA[BM][BK + 8];
  threadgroup half sB[BK][BN + 8];
  simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
  for (int k0 = 0; k0 < K; k0 += BK) {
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      int idx = tid + step * 128;
      int r = idx >> 5, c = idx & 31;
      int gr = row0 + r, gk = k0 + c;
      sA[r][c] = (gr < M && gk < K) ? Ap[ulong(gk) * ulong(M) + ulong(gr)] : half(0.0h);
      int br = k0 + r, bc = col0 + c;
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
  threadgroup float sC[BM][BN];
  simdgroup_store(acc00, &sC[sg_r + 0][sg_c + 0], BN);
  simdgroup_store(acc01, &sC[sg_r + 0][sg_c + 8], BN);
  simdgroup_store(acc10, &sC[sg_r + 8][sg_c + 0], BN);
  simdgroup_store(acc11, &sC[sg_r + 8][sg_c + 8], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int idx = tid + step * 128;
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
    if (gr < M && gc < N) {
      ulong off = ulong(gr) * ulong(N) + ulong(gc);
      float v = sC[r][c];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#if __METAL_VERSION__ >= 400
// Native Metal 4 batched 64x64 real GEMMs (for MIN_MUL and R[D4] R^4 + M_2(R))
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
  if (p.beta == 0.0f && p.alpha == 1.0f) {
    op.run(sA, sB, sQ);
  } else {
    auto c_acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, c_acc);
    if (p.beta == 0.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] *= p.alpha;
    } else {
      auto c_old = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      c_old.load(sQ);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] = p.alpha * c_acc[i] + p.beta * c_old[i];
    }
    c_acc.store(sQ);
  }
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
  if (p.beta == 0.0f && p.alpha == 1.0f) {
    op.run(sA, sB, sQ);
  } else {
    auto c_acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, c_acc);
    if (p.beta == 0.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] *= p.alpha;
    } else {
      auto c_old = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      c_old.load(sQ);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] = p.alpha * c_acc[i] + p.beta * c_old[i];
    }
    c_acc.store(sQ);
  }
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
  if (p.beta == 0.0f && p.alpha == 1.0f) {
    op.run(sA, sB, sQ);
  } else {
    auto c_acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, c_acc);
    if (p.beta == 0.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] *= p.alpha;
    } else {
      auto c_old = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      c_old.load(sQ);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] = p.alpha * c_acc[i] + p.beta * c_old[i];
    }
    c_acc.store(sQ);
  }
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
  if (p.beta == 0.0f && p.alpha == 1.0f) {
    op.run(sA, sB, sQ);
  } else {
    auto c_acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, c_acc);
    if (p.beta == 0.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] *= p.alpha;
    } else {
      auto c_old = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      c_old.load(sQ);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] = p.alpha * c_acc[i] + p.beta * c_old[i];
    }
    c_acc.store(sQ);
  }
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
  if (p.beta == 0.0f && p.alpha == 1.0f) {
    op.run(sA, sB, sQ);
  } else {
    auto c_acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, c_acc);
    if (p.beta == 0.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] *= p.alpha;
    } else {
      auto c_old = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      c_old.load(sQ);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] = p.alpha * c_acc[i] + p.beta * c_old[i];
    }
    c_acc.store(sQ);
  }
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
  if (p.beta == 0.0f && p.alpha == 1.0f) {
    op.run(sA, sB, sQ);
  } else {
    auto c_acc = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, c_acc);
    if (p.beta == 0.0f) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] *= p.alpha;
    } else {
      auto c_old = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      c_old.load(sQ);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_acc.get_capacity(); ++i)
        if (c_acc.is_valid_element(i)) c_acc[i] = p.alpha * c_acc[i] + p.beta * c_old[i];
    }
    c_acc.store(sQ);
  }
}

#endif

// ============================================================================
// Algebra: C (dim=2, sig=C, STABLE=4M, MIN_MUL=3M)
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
        int r = idx >> 5, c = idx & 31;
        int gr = row0 + r, gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r, bc = col0 + c;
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
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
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
        int r = idx >> 5, c = idx & 31;
        int gr = row0 + r, gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r, bc = col0 + c;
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
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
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
        int r = idx >> 5, c = idx & 31;
        int gr = row0 + r, gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gk) * ulong(M) + ulong(gr)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r, bc = col0 + c;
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
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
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

kernel void wb_rm_to_minmul_U_c_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 2UL) + ulong(gid.x);
    device const float4* src4 = (device const float4*)src;
    device half4* dst4 = (device half4*)dst;
    const float4 s0 = src4[vrm + 0UL * vKa];
    const float4 s1 = src4[vrm + 1UL * vKa];
    dst4[0UL * vplane + vpos] = half4(s0);
    dst4[1UL * vplane + vpos] = half4(s1);
    dst4[2UL * vplane + vpos] = half4(s0 + s1);
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 2UL) + ulong(c);
    const float s0 = src[rm_base + 0UL * ulong(p.K_a)];
    const float s1 = src[rm_base + 1UL * ulong(p.K_a)];
    dst[0UL * plane + pos] = half(s0);
    dst[1UL * plane + pos] = half(s1);
    dst[2UL * plane + pos] = half(s0 + s1);
  }
}

kernel void wb_rm_to_minmul_W_c_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 2UL) + ulong(gid.x);
    device const float4* src4 = (device const float4*)src;
    device half4* dst4 = (device half4*)dst;
    const float4 s0 = src4[vrm + 0UL * vKa];
    const float4 s1 = src4[vrm + 1UL * vKa];
    dst4[0UL * vplane + vpos] = half4(s0 - s1);
    dst4[1UL * vplane + vpos] = half4(-s0 - s1);
    dst4[2UL * vplane + vpos] = half4(s1);
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 2UL) + ulong(c);
    const float s0 = src[rm_base + 0UL * ulong(p.K_a)];
    const float s1 = src[rm_base + 1UL * ulong(p.K_a)];
    dst[0UL * plane + pos] = half(s0 - s1);
    dst[1UL * plane + pos] = half(-s0 - s1);
    dst[2UL * plane + pos] = half(s1);
  }
}

kernel void wb_rm_to_minmul_U_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 2UL) + ulong(gid.x);
    device const float4* src4 = (device const float4*)src;
    device float4* dst4 = (device float4*)dst;
    const float4 s0 = src4[vrm + 0UL * vKa];
    const float4 s1 = src4[vrm + 1UL * vKa];
    dst4[0UL * vplane + vpos] = float4(s0);
    dst4[1UL * vplane + vpos] = float4(s1);
    dst4[2UL * vplane + vpos] = float4(s0 + s1);
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 2UL) + ulong(c);
    const float s0 = src[rm_base + 0UL * ulong(p.K_a)];
    const float s1 = src[rm_base + 1UL * ulong(p.K_a)];
    dst[0UL * plane + pos] = float(s0);
    dst[1UL * plane + pos] = float(s1);
    dst[2UL * plane + pos] = float(s0 + s1);
  }
}

kernel void wb_rm_to_minmul_W_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 2UL) + ulong(gid.x);
    device const float4* src4 = (device const float4*)src;
    device float4* dst4 = (device float4*)dst;
    const float4 s0 = src4[vrm + 0UL * vKa];
    const float4 s1 = src4[vrm + 1UL * vKa];
    dst4[0UL * vplane + vpos] = float4(s0 - s1);
    dst4[1UL * vplane + vpos] = float4(-s0 - s1);
    dst4[2UL * vplane + vpos] = float4(s1);
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 2UL) + ulong(c);
    const float s0 = src[rm_base + 0UL * ulong(p.K_a)];
    const float s1 = src[rm_base + 1UL * ulong(p.K_a)];
    dst[0UL * plane + pos] = float(s0 - s1);
    dst[1UL * plane + pos] = float(-s0 - s1);
    dst[2UL * plane + pos] = float(s1);
  }
}

kernel void wb_soa_to_minmul_V_c_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = src[0UL * stride + ulong(gid)];
  const float s1 = src[1UL * stride + ulong(gid)];
  dst[0UL * stride + ulong(gid)] = half(s0);
  dst[1UL * stride + ulong(gid)] = half(s1);
  dst[2UL * stride + ulong(gid)] = half(s0 + s1);
}

kernel void wb_minmul_W_to_rm_c_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 2UL) + ulong(gid.x);
    device const float4* qp4 = (device const float4*)Q_hat;
    device float4* dst4 = (device float4*)dst;
    const float4 q0 = qp4[0UL * vplane + vpos];
    const float4 q1 = qp4[1UL * vplane + vpos];
    const float4 q2 = qp4[2UL * vplane + vpos];
    {
      const ulong off = vrm + 0UL * vKa;
      const float4 v = q0 - q1;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    {
      const ulong off = vrm + 1UL * vKa;
      const float4 v = -q0 - q1 + q2;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 2UL) + ulong(c);
    const float q0 = Q_hat[0UL * plane + pos];
    const float q1 = Q_hat[1UL * plane + pos];
    const float q2 = Q_hat[2UL * plane + pos];
    {
      const ulong off = rm_base + 0UL * ulong(p.K_a);
      const float v = q0 - q1;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
    {
      const ulong off = rm_base + 1UL * ulong(p.K_a);
      const float v = -q0 - q1 + q2;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
  }
}

kernel void wb_minmul_U_to_rm_c_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 2UL) + ulong(gid.x);
    device const float4* qp4 = (device const float4*)Q_hat;
    device float4* dst4 = (device float4*)dst;
    const float4 q0 = qp4[0UL * vplane + vpos];
    const float4 q1 = qp4[1UL * vplane + vpos];
    const float4 q2 = qp4[2UL * vplane + vpos];
    {
      const ulong off = vrm + 0UL * vKa;
      const float4 v = q0 + q2;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    {
      const ulong off = vrm + 1UL * vKa;
      const float4 v = q1 + q2;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 2UL) + ulong(c);
    const float q0 = Q_hat[0UL * plane + pos];
    const float q1 = Q_hat[1UL * plane + pos];
    const float q2 = Q_hat[2UL * plane + pos];
    {
      const ulong off = rm_base + 0UL * ulong(p.K_a);
      const float v = q0 + q2;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
    {
      const ulong off = rm_base + 1UL * ulong(p.K_a);
      const float v = q1 + q2;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
  }
}

kernel void wb_gemm_fwd_c_minmul_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
}

kernel void wb_gemm_bwd_dA_c_minmul_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
}

kernel void wb_gemm_bwd_dB_c_minmul_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(M, K));
    return t.slice(row0, 0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
}

kernel void wb_gemm_fwd_c_minmul_rm_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
      }
    }
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 2UL) + 0UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 2UL) + 1UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
}

kernel void wb_gemm_bwd_dA_c_minmul_rm_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c1[i] += qv;
      }
    }
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 2UL) + 0UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 2UL) + 1UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
}

kernel void wb_gemm_fwd_c_minmul_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
}

kernel void wb_gemm_bwd_dA_c_minmul_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
}

kernel void wb_gemm_bwd_dB_c_minmul_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(M, K));
    return t.slice(row0, 0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
}

kernel void wb_gemm_fwd_c_minmul_rm_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
      }
    }
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 2UL) + 0UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 2UL) + 1UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
}

kernel void wb_gemm_bwd_dA_c_minmul_rm_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c1[i] += qv;
      }
    }
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 2UL) + 0UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 2UL) + 1UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
}

#endif  // __METAL_VERSION__ >= 400

kernel void wb_wbpack_c_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(x1);
}

kernel void wb_wbpack_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(x1);
}

kernel void wb_wbpack_c_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(x1);
}

kernel void wb_rm_to_wb_c_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong rm_base = ulong(r) * (ulong(C) * 2UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(x1);
}

kernel void wb_rm_to_wb_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong rm_base = ulong(r) * (ulong(C) * 2UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(x1);
}

kernel void wb_aos_to_wb_c_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 2UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(x1);
}

kernel void wb_aos_to_wb_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 2UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(x1);
}

kernel void wb_wbunpack_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  {
    const ulong off = 0UL * plane + pos;
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_rm_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const ulong rm_base = ulong(r) * (ulong(C) * 2UL) + ulong(c);
  {
    const ulong off = rm_base + 0UL * ulong(C);
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 1UL * ulong(C);
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_aos_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const ulong aos_base = pos * 2UL;
  {
    const ulong off = aos_base + 0UL;
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 1UL;
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_polar_pack_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* sum_sq_buf [[buffer(2)]],
    constant WbPolarPackParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.R, C = p.C;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float fnorm = sqrt(2.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = inv_f * float(src[0UL * plane + pos]);
  const float x1 = inv_f * float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(x1);
}

kernel void wb_polar_unpack_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  {
    const ulong off = 0UL * plane + pos;
    const float v = y0;
    dst[off] = v;
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = y1;
    dst[off] = v;
  }
}

// ============================================================================
// Algebra: H (dim=4, sig=H, STABLE=16M, MIN_MUL=8M)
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
        int r = idx >> 5, c = idx & 31;
        int gr = row0 + r, gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r, bc = col0 + c;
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
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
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
        int r = idx >> 5, c = idx & 31;
        int gr = row0 + r, gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gr) * ulong(K) + ulong(gk)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r, bc = col0 + c;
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
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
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
        int r = idx >> 5, c = idx & 31;
        int gr = row0 + r, gk = k0 + c;
        half va = (gr < M && gk < K) ? Ap[ulong(gk) * ulong(M) + ulong(gr)] : half(0.0h);
        sA[r][c] = va * h_sign;
        int br = k0 + r, bc = col0 + c;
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
    int r = idx >> 5, c = idx & 31;
    int gr = row0 + r, gc = col0 + c;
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

kernel void wb_rm_to_minmul_U_h_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 4UL) + ulong(gid.x);
    device const float4* src4 = (device const float4*)src;
    device half4* dst4 = (device half4*)dst;
    const float4 s0 = src4[vrm + 0UL * vKa];
    const float4 s1 = src4[vrm + 1UL * vKa];
    const float4 s2 = src4[vrm + 2UL * vKa];
    const float4 s3 = src4[vrm + 3UL * vKa];
    dst4[0UL * vplane + vpos] = half4(s0 + s1);
    dst4[1UL * vplane + vpos] = half4(-s2 + s3);
    dst4[2UL * vplane + vpos] = half4(-s0 + s1);
    dst4[3UL * vplane + vpos] = half4(s2 + s3);
    dst4[4UL * vplane + vpos] = half4(s1 + s3);
    dst4[5UL * vplane + vpos] = half4(s1 - s3);
    dst4[6UL * vplane + vpos] = half4(s0 + s2);
    dst4[7UL * vplane + vpos] = half4(s0 - s2);
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(c);
    const float s0 = src[rm_base + 0UL * ulong(p.K_a)];
    const float s1 = src[rm_base + 1UL * ulong(p.K_a)];
    const float s2 = src[rm_base + 2UL * ulong(p.K_a)];
    const float s3 = src[rm_base + 3UL * ulong(p.K_a)];
    dst[0UL * plane + pos] = half(s0 + s1);
    dst[1UL * plane + pos] = half(-s2 + s3);
    dst[2UL * plane + pos] = half(-s0 + s1);
    dst[3UL * plane + pos] = half(s2 + s3);
    dst[4UL * plane + pos] = half(s1 + s3);
    dst[5UL * plane + pos] = half(s1 - s3);
    dst[6UL * plane + pos] = half(s0 + s2);
    dst[7UL * plane + pos] = half(s0 - s2);
  }
}

kernel void wb_rm_to_minmul_W_h_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 4UL) + ulong(gid.x);
    device const float4* src4 = (device const float4*)src;
    device half4* dst4 = (device half4*)dst;
    const float4 s0 = src4[vrm + 0UL * vKa];
    const float4 s1 = src4[vrm + 1UL * vKa];
    const float4 s2 = src4[vrm + 2UL * vKa];
    const float4 s3 = src4[vrm + 3UL * vKa];
    dst4[0UL * vplane + vpos] = half4(s1);
    dst4[1UL * vplane + vpos] = half4(s0);
    dst4[2UL * vplane + vpos] = half4(-s2);
    dst4[3UL * vplane + vpos] = half4(-s3);
    dst4[4UL * vplane + vpos] = half4(-0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3);
    dst4[5UL * vplane + vpos] = half4(-0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3);
    dst4[6UL * vplane + vpos] = half4(0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3);
    dst4[7UL * vplane + vpos] = half4(0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3);
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(c);
    const float s0 = src[rm_base + 0UL * ulong(p.K_a)];
    const float s1 = src[rm_base + 1UL * ulong(p.K_a)];
    const float s2 = src[rm_base + 2UL * ulong(p.K_a)];
    const float s3 = src[rm_base + 3UL * ulong(p.K_a)];
    dst[0UL * plane + pos] = half(s1);
    dst[1UL * plane + pos] = half(s0);
    dst[2UL * plane + pos] = half(-s2);
    dst[3UL * plane + pos] = half(-s3);
    dst[4UL * plane + pos] = half(-0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3);
    dst[5UL * plane + pos] = half(-0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3);
    dst[6UL * plane + pos] = half(0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3);
    dst[7UL * plane + pos] = half(0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3);
  }
}

kernel void wb_rm_to_minmul_U_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 4UL) + ulong(gid.x);
    device const float4* src4 = (device const float4*)src;
    device float4* dst4 = (device float4*)dst;
    const float4 s0 = src4[vrm + 0UL * vKa];
    const float4 s1 = src4[vrm + 1UL * vKa];
    const float4 s2 = src4[vrm + 2UL * vKa];
    const float4 s3 = src4[vrm + 3UL * vKa];
    dst4[0UL * vplane + vpos] = float4(s0 + s1);
    dst4[1UL * vplane + vpos] = float4(-s2 + s3);
    dst4[2UL * vplane + vpos] = float4(-s0 + s1);
    dst4[3UL * vplane + vpos] = float4(s2 + s3);
    dst4[4UL * vplane + vpos] = float4(s1 + s3);
    dst4[5UL * vplane + vpos] = float4(s1 - s3);
    dst4[6UL * vplane + vpos] = float4(s0 + s2);
    dst4[7UL * vplane + vpos] = float4(s0 - s2);
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(c);
    const float s0 = src[rm_base + 0UL * ulong(p.K_a)];
    const float s1 = src[rm_base + 1UL * ulong(p.K_a)];
    const float s2 = src[rm_base + 2UL * ulong(p.K_a)];
    const float s3 = src[rm_base + 3UL * ulong(p.K_a)];
    dst[0UL * plane + pos] = float(s0 + s1);
    dst[1UL * plane + pos] = float(-s2 + s3);
    dst[2UL * plane + pos] = float(-s0 + s1);
    dst[3UL * plane + pos] = float(s2 + s3);
    dst[4UL * plane + pos] = float(s1 + s3);
    dst[5UL * plane + pos] = float(s1 - s3);
    dst[6UL * plane + pos] = float(s0 + s2);
    dst[7UL * plane + pos] = float(s0 - s2);
  }
}

kernel void wb_rm_to_minmul_W_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 4UL) + ulong(gid.x);
    device const float4* src4 = (device const float4*)src;
    device float4* dst4 = (device float4*)dst;
    const float4 s0 = src4[vrm + 0UL * vKa];
    const float4 s1 = src4[vrm + 1UL * vKa];
    const float4 s2 = src4[vrm + 2UL * vKa];
    const float4 s3 = src4[vrm + 3UL * vKa];
    dst4[0UL * vplane + vpos] = float4(s1);
    dst4[1UL * vplane + vpos] = float4(s0);
    dst4[2UL * vplane + vpos] = float4(-s2);
    dst4[3UL * vplane + vpos] = float4(-s3);
    dst4[4UL * vplane + vpos] = float4(-0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3);
    dst4[5UL * vplane + vpos] = float4(-0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3);
    dst4[6UL * vplane + vpos] = float4(0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3);
    dst4[7UL * vplane + vpos] = float4(0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3);
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(c);
    const float s0 = src[rm_base + 0UL * ulong(p.K_a)];
    const float s1 = src[rm_base + 1UL * ulong(p.K_a)];
    const float s2 = src[rm_base + 2UL * ulong(p.K_a)];
    const float s3 = src[rm_base + 3UL * ulong(p.K_a)];
    dst[0UL * plane + pos] = float(s1);
    dst[1UL * plane + pos] = float(s0);
    dst[2UL * plane + pos] = float(-s2);
    dst[3UL * plane + pos] = float(-s3);
    dst[4UL * plane + pos] = float(-0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3);
    dst[5UL * plane + pos] = float(-0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3);
    dst[6UL * plane + pos] = float(0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3);
    dst[7UL * plane + pos] = float(0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3);
  }
}

kernel void wb_soa_to_minmul_V_h_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint32_t& plane_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= plane_elems) return;
  const ulong stride = ulong(plane_elems);
  const float s0 = src[0UL * stride + ulong(gid)];
  const float s1 = src[1UL * stride + ulong(gid)];
  const float s2 = src[2UL * stride + ulong(gid)];
  const float s3 = src[3UL * stride + ulong(gid)];
  dst[0UL * stride + ulong(gid)] = half(s0 + s1);
  dst[1UL * stride + ulong(gid)] = half(s2 - s3);
  dst[2UL * stride + ulong(gid)] = half(s2 + s3);
  dst[3UL * stride + ulong(gid)] = half(-s0 + s1);
  dst[4UL * stride + ulong(gid)] = half(s1 + s2);
  dst[5UL * stride + ulong(gid)] = half(s1 - s2);
  dst[6UL * stride + ulong(gid)] = half(s0 - s3);
  dst[7UL * stride + ulong(gid)] = half(s0 + s3);
}

kernel void wb_minmul_W_to_rm_h_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 4UL) + ulong(gid.x);
    device const float4* qp4 = (device const float4*)Q_hat;
    device float4* dst4 = (device float4*)dst;
    const float4 q0 = qp4[0UL * vplane + vpos];
    const float4 q1 = qp4[1UL * vplane + vpos];
    const float4 q2 = qp4[2UL * vplane + vpos];
    const float4 q3 = qp4[3UL * vplane + vpos];
    const float4 q4 = qp4[4UL * vplane + vpos];
    const float4 q5 = qp4[5UL * vplane + vpos];
    const float4 q6 = qp4[6UL * vplane + vpos];
    const float4 q7 = qp4[7UL * vplane + vpos];
    {
      const ulong off = vrm + 0UL * vKa;
      const float4 v = q1 - 0.5f * q4 - 0.5f * q5 + 0.5f * q6 + 0.5f * q7;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    {
      const ulong off = vrm + 1UL * vKa;
      const float4 v = q0 - 0.5f * q4 - 0.5f * q5 - 0.5f * q6 - 0.5f * q7;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    {
      const ulong off = vrm + 2UL * vKa;
      const float4 v = -q2 + 0.5f * q4 - 0.5f * q5 + 0.5f * q6 - 0.5f * q7;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    {
      const ulong off = vrm + 3UL * vKa;
      const float4 v = -q3 + 0.5f * q4 - 0.5f * q5 - 0.5f * q6 + 0.5f * q7;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(c);
    const float q0 = Q_hat[0UL * plane + pos];
    const float q1 = Q_hat[1UL * plane + pos];
    const float q2 = Q_hat[2UL * plane + pos];
    const float q3 = Q_hat[3UL * plane + pos];
    const float q4 = Q_hat[4UL * plane + pos];
    const float q5 = Q_hat[5UL * plane + pos];
    const float q6 = Q_hat[6UL * plane + pos];
    const float q7 = Q_hat[7UL * plane + pos];
    {
      const ulong off = rm_base + 0UL * ulong(p.K_a);
      const float v = q1 - 0.5f * q4 - 0.5f * q5 + 0.5f * q6 + 0.5f * q7;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
    {
      const ulong off = rm_base + 1UL * ulong(p.K_a);
      const float v = q0 - 0.5f * q4 - 0.5f * q5 - 0.5f * q6 - 0.5f * q7;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
    {
      const ulong off = rm_base + 2UL * ulong(p.K_a);
      const float v = -q2 + 0.5f * q4 - 0.5f * q5 + 0.5f * q6 - 0.5f * q7;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
    {
      const ulong off = rm_base + 3UL * ulong(p.K_a);
      const float v = -q3 + 0.5f * q4 - 0.5f * q5 - 0.5f * q6 + 0.5f * q7;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
  }
}

kernel void wb_minmul_U_to_rm_h_f32(
    device const float* Q_hat [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint c0 = gid.x * 4u, r = gid.y;
  if (r >= p.M || c0 >= p.K_a) return;
  const ulong plane = ulong(p.M) * ulong(p.K_a);
  if ((p.K_a & 3u) == 0u) {
    const ulong vpos = (ulong(r) * ulong(p.K_a) + ulong(c0)) >> 2;
    const ulong vplane = plane >> 2;
    const ulong vKa = ulong(p.K_a) >> 2;
    const ulong vrm = ulong(r) * (vKa * 4UL) + ulong(gid.x);
    device const float4* qp4 = (device const float4*)Q_hat;
    device float4* dst4 = (device float4*)dst;
    const float4 q0 = qp4[0UL * vplane + vpos];
    const float4 q1 = qp4[1UL * vplane + vpos];
    const float4 q2 = qp4[2UL * vplane + vpos];
    const float4 q3 = qp4[3UL * vplane + vpos];
    const float4 q4 = qp4[4UL * vplane + vpos];
    const float4 q5 = qp4[5UL * vplane + vpos];
    const float4 q6 = qp4[6UL * vplane + vpos];
    const float4 q7 = qp4[7UL * vplane + vpos];
    {
      const ulong off = vrm + 0UL * vKa;
      const float4 v = q0 - q2 + q6 + q7;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    {
      const ulong off = vrm + 1UL * vKa;
      const float4 v = q0 + q2 + q4 + q5;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    {
      const ulong off = vrm + 2UL * vKa;
      const float4 v = -q1 + q3 + q6 - q7;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    {
      const ulong off = vrm + 3UL * vKa;
      const float4 v = q1 + q3 + q4 - q5;
      dst4[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst4[off]);
    }
    return;
  }
  for (uint j = 0; j < 4u; ++j) {
    const uint c = c0 + j;
    if (c >= p.K_a) break;
    const ulong pos = ulong(r) * ulong(p.K_a) + ulong(c);
    const ulong rm_base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(c);
    const float q0 = Q_hat[0UL * plane + pos];
    const float q1 = Q_hat[1UL * plane + pos];
    const float q2 = Q_hat[2UL * plane + pos];
    const float q3 = Q_hat[3UL * plane + pos];
    const float q4 = Q_hat[4UL * plane + pos];
    const float q5 = Q_hat[5UL * plane + pos];
    const float q6 = Q_hat[6UL * plane + pos];
    const float q7 = Q_hat[7UL * plane + pos];
    {
      const ulong off = rm_base + 0UL * ulong(p.K_a);
      const float v = q0 - q2 + q6 + q7;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
    {
      const ulong off = rm_base + 1UL * ulong(p.K_a);
      const float v = q0 + q2 + q4 + q5;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
    {
      const ulong off = rm_base + 2UL * ulong(p.K_a);
      const float v = -q1 + q3 + q6 - q7;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
    {
      const ulong off = rm_base + 3UL * ulong(p.K_a);
      const float v = q1 + q3 + q4 - q5;
      dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
    }
  }
}

kernel void wb_gemm_fwd_h_minmul_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c3[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += -0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += 0.5f * qv;
        c3[i] += 0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += -0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += -0.5f * qv;
        c3[i] += -0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += 0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += 0.5f * qv;
        c3[i] += -0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += 0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += -0.5f * qv;
        c3[i] += 0.5f * qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 2UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c2.get_capacity(); ++i)
          if (c2.is_valid_element(i)) c2[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c2.get_capacity(); ++i)
        if (c2.is_valid_element(i)) c2[i] = p.alpha * c2[i] + p.beta * q[i];
    }
    c2.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 3UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c3.get_capacity(); ++i)
          if (c3.is_valid_element(i)) c3[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c3.get_capacity(); ++i)
        if (c3.is_valid_element(i)) c3[i] = p.alpha * c3[i] + p.beta * q[i];
    }
    c3.store(sC);
  }
}

kernel void wb_gemm_bwd_dA_h_minmul_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = -qv;
        c3[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c3[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c2[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c2[i] -= qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 2UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c2.get_capacity(); ++i)
          if (c2.is_valid_element(i)) c2[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c2.get_capacity(); ++i)
        if (c2.is_valid_element(i)) c2[i] = p.alpha * c2[i] + p.beta * q[i];
    }
    c2.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 3UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c3.get_capacity(); ++i)
          if (c3.is_valid_element(i)) c3[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c3.get_capacity(); ++i)
        if (c3.is_valid_element(i)) c3[i] = p.alpha * c3[i] + p.beta * q[i];
    }
    c3.store(sC);
  }
}

kernel void wb_gemm_bwd_dB_h_minmul_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(M, K));
    return t.slice(row0, 0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = qv;
        c3[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c2[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c2[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c3[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 2UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c2.get_capacity(); ++i)
          if (c2.is_valid_element(i)) c2[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c2.get_capacity(); ++i)
        if (c2.is_valid_element(i)) c2[i] = p.alpha * c2[i] + p.beta * q[i];
    }
    c2.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 3UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c3.get_capacity(); ++i)
          if (c3.is_valid_element(i)) c3[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c3.get_capacity(); ++i)
        if (c3.is_valid_element(i)) c3[i] = p.alpha * c3[i] + p.beta * q[i];
    }
    c3.store(sC);
  }
}

kernel void wb_gemm_fwd_h_minmul_rm_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c3[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += -0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += 0.5f * qv;
        c3[i] += 0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += -0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += -0.5f * qv;
        c3[i] += -0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += 0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += 0.5f * qv;
        c3[i] += -0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += 0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += -0.5f * qv;
        c3[i] += 0.5f * qv;
      }
    }
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 0UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 1UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c2.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 2UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c3.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 3UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
}

kernel void wb_gemm_bwd_dA_h_minmul_rm_m4_fp16(
    device half* A_hat [[buffer(0)]],
    device half* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = -qv;
        c3[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c3[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c2[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c2[i] -= qv;
      }
    }
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 0UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 1UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c2.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 2UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c3.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 3UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
}

kernel void wb_gemm_fwd_h_minmul_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c3[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += -0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += 0.5f * qv;
        c3[i] += 0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += -0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += -0.5f * qv;
        c3[i] += -0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += 0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += 0.5f * qv;
        c3[i] += -0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += 0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += -0.5f * qv;
        c3[i] += 0.5f * qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 2UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c2.get_capacity(); ++i)
          if (c2.is_valid_element(i)) c2[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c2.get_capacity(); ++i)
        if (c2.is_valid_element(i)) c2[i] = p.alpha * c2[i] + p.beta * q[i];
    }
    c2.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 3UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c3.get_capacity(); ++i)
          if (c3.is_valid_element(i)) c3[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c3.get_capacity(); ++i)
        if (c3.is_valid_element(i)) c3[i] = p.alpha * c3[i] + p.beta * q[i];
    }
    c3.store(sC);
  }
}

kernel void wb_gemm_bwd_dA_h_minmul_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = -qv;
        c3[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c3[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c2[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c2[i] -= qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 2UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c2.get_capacity(); ++i)
          if (c2.is_valid_element(i)) c2[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c2.get_capacity(); ++i)
        if (c2.is_valid_element(i)) c2[i] = p.alpha * c2[i] + p.beta * q[i];
    }
    c2.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 3UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c3.get_capacity(); ++i)
          if (c3.is_valid_element(i)) c3[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c3.get_capacity(); ++i)
        if (c3.is_valid_element(i)) c3[i] = p.alpha * c3[i] + p.beta * q[i];
    }
    c3.store(sC);
  }
}

kernel void wb_gemm_bwd_dB_h_minmul_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  const ulong strideC = ulong(M) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(M, K));
    return t.slice(row0, 0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = qv;
        c3[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c2[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c2[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c3[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 0UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i)
          if (c0.is_valid_element(i)) c0[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c0.get_capacity(); ++i)
        if (c0.is_valid_element(i)) c0[i] = p.alpha * c0[i] + p.beta * q[i];
    }
    c0.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 1UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c1.get_capacity(); ++i)
          if (c1.is_valid_element(i)) c1[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c1.get_capacity(); ++i)
        if (c1.is_valid_element(i)) c1[i] = p.alpha * c1[i] + p.beta * q[i];
    }
    c1.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 2UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c2.get_capacity(); ++i)
          if (c2.is_valid_element(i)) c2[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c2.get_capacity(); ++i)
        if (c2.is_valid_element(i)) c2[i] = p.alpha * c2[i] + p.beta * q[i];
    }
    c2.store(sC);
  }
  {
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C + 3UL * strideC, dextents<int32_t, 2>(N, M));
    auto sC = tC.slice(col0, row0);
    if (p.beta == 0.0f) {
      if (p.alpha != 1.0f) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c3.get_capacity(); ++i)
          if (c3.is_valid_element(i)) c3[i] *= p.alpha;
      }
    } else {
      q.load(sC);
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c3.get_capacity(); ++i)
        if (c3.is_valid_element(i)) c3[i] = p.alpha * c3[i] + p.beta * q[i];
    }
    c3.store(sC);
  }
}

kernel void wb_gemm_fwd_h_minmul_rm_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c3[i] = -qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += -0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += 0.5f * qv;
        c3[i] += 0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += -0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += -0.5f * qv;
        c3[i] += -0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += 0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += 0.5f * qv;
        c3[i] += -0.5f * qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += 0.5f * qv;
        c1[i] += -0.5f * qv;
        c2[i] += -0.5f * qv;
        c3[i] += 0.5f * qv;
      }
    }
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 0UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 1UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c2.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 2UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c3.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 3UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
}

kernel void wb_gemm_bwd_dA_h_minmul_rm_fp32(
    device float* A_hat [[buffer(0)]],
    device float* B_hat [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM;
  const int col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N) return;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideB = ulong(K) * ulong(N);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        A_hat + ulong(comp) * strideA, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        B_hat + ulong(comp) * strideB, dextents<int32_t, 2>(K, N));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0);
  auto sB0 = mkB(0);
  auto q = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  {
    auto sA = mkA(0); auto sB = mkB(0);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] = qv;
        c1[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(1); auto sB = mkB(1);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] = -qv;
        c3[i] = qv;
      }
    }
  }
  {
    auto sA = mkA(2); auto sB = mkB(2);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] -= qv;
        c1[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(3); auto sB = mkB(3);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c2[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(4); auto sB = mkB(4);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c3[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(5); auto sB = mkB(5);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c1[i] += qv;
        c3[i] -= qv;
      }
    }
  }
  {
    auto sA = mkA(6); auto sB = mkB(6);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c2[i] += qv;
      }
    }
  }
  {
    auto sA = mkA(7); auto sB = mkB(7);
    op.run(sA, sB, q);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < q.get_capacity(); ++i) {
      if (q.is_valid_element(i)) {
        const float qv = q[i];
        c0[i] += qv;
        c2[i] -= qv;
      }
    }
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 0UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 1UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c2.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 2UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c3.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const ulong off = ulong(gr) * (ulong(N) * 4UL) + 3UL * ulong(N) + ulong(gc);
      const float v = sTile[idx];
      C[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C[off]);
    }
  }
}

#endif  // __METAL_VERSION__ >= 400

kernel void wb_wbpack_h_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(x1);
  dst[2UL * plane + pos] = half(x2);
  dst[3UL * plane + pos] = half(x3);
}

kernel void wb_wbpack_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(x1);
  dst[2UL * plane + pos] = float(x2);
  dst[3UL * plane + pos] = float(x3);
}

kernel void wb_wbpack_h_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(x1);
  dst[2UL * plane + pos] = half(x2);
  dst[3UL * plane + pos] = half(x3);
}

kernel void wb_rm_to_wb_h_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong rm_base = ulong(r) * (ulong(C) * 4UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  const float x2 = float(src[rm_base + 2UL * ulong(C)]);
  const float x3 = float(src[rm_base + 3UL * ulong(C)]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(x1);
  dst[2UL * plane + pos] = half(x2);
  dst[3UL * plane + pos] = half(x3);
}

kernel void wb_rm_to_wb_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong rm_base = ulong(r) * (ulong(C) * 4UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  const float x2 = float(src[rm_base + 2UL * ulong(C)]);
  const float x3 = float(src[rm_base + 3UL * ulong(C)]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(x1);
  dst[2UL * plane + pos] = float(x2);
  dst[3UL * plane + pos] = float(x3);
}

kernel void wb_aos_to_wb_h_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 4UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  const float x2 = float(src[aos_base + 2UL]);
  const float x3 = float(src[aos_base + 3UL]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(x1);
  dst[2UL * plane + pos] = half(x2);
  dst[3UL * plane + pos] = half(x3);
}

kernel void wb_aos_to_wb_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 4UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  const float x2 = float(src[aos_base + 2UL]);
  const float x3 = float(src[aos_base + 3UL]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(x1);
  dst[2UL * plane + pos] = float(x2);
  dst[3UL * plane + pos] = float(x3);
}

kernel void wb_wbunpack_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const float y2 = src[2UL * plane + pos];
  const float y3 = src[3UL * plane + pos];
  {
    const ulong off = 0UL * plane + pos;
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = y2;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_rm_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const float y2 = src[2UL * plane + pos];
  const float y3 = src[3UL * plane + pos];
  const ulong rm_base = ulong(r) * (ulong(C) * 4UL) + ulong(c);
  {
    const ulong off = rm_base + 0UL * ulong(C);
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 1UL * ulong(C);
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 2UL * ulong(C);
    const float v = y2;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 3UL * ulong(C);
    const float v = y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_aos_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const float y2 = src[2UL * plane + pos];
  const float y3 = src[3UL * plane + pos];
  const ulong aos_base = pos * 4UL;
  {
    const ulong off = aos_base + 0UL;
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 1UL;
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 2UL;
    const float v = y2;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 3UL;
    const float v = y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_polar_pack_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* sum_sq_buf [[buffer(2)]],
    constant WbPolarPackParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.R, C = p.C;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float fnorm = sqrt(4.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = inv_f * float(src[0UL * plane + pos]);
  const float x1 = inv_f * float(src[1UL * plane + pos]);
  const float x2 = inv_f * float(src[2UL * plane + pos]);
  const float x3 = inv_f * float(src[3UL * plane + pos]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(x1);
  dst[2UL * plane + pos] = float(x2);
  dst[3UL * plane + pos] = float(x3);
}

kernel void wb_polar_unpack_h_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const float y2 = src[2UL * plane + pos];
  const float y3 = src[3UL * plane + pos];
  {
    const ulong off = 0UL * plane + pos;
    const float v = y0;
    dst[off] = v;
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = y1;
    dst[off] = v;
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = y2;
    dst[off] = v;
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = y3;
    dst[off] = v;
  }
}

// ============================================================================
// Algebra: Cl(3,0) (dim=8, sig=M_2(C), STABLE=32M, MIN_MUL=24M)
// ============================================================================

kernel void wb_wbpack_cl30_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x0 - 0.707106781f * x1), half(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5), half(0.707106781f * x0 + 0.707106781f * x1));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x6 - 0.707106781f * x7), half(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5), half(-0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_wbpack_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x0 - 0.707106781f * x1), float(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5), float(0.707106781f * x0 + 0.707106781f * x1));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x6 - 0.707106781f * x7), float(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5), float(-0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_wbpack_cl30_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x0 - 0.707106781f * x1), half(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5), half(0.707106781f * x0 + 0.707106781f * x1));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x6 - 0.707106781f * x7), half(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5), half(-0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_rm_to_wb_cl30_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong rm_base = ulong(r) * (ulong(C) * 8UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  const float x2 = float(src[rm_base + 2UL * ulong(C)]);
  const float x3 = float(src[rm_base + 3UL * ulong(C)]);
  const float x4 = float(src[rm_base + 4UL * ulong(C)]);
  const float x5 = float(src[rm_base + 5UL * ulong(C)]);
  const float x6 = float(src[rm_base + 6UL * ulong(C)]);
  const float x7 = float(src[rm_base + 7UL * ulong(C)]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x0 - 0.707106781f * x1), half(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5), half(0.707106781f * x0 + 0.707106781f * x1));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x6 - 0.707106781f * x7), half(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5), half(-0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_rm_to_wb_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong rm_base = ulong(r) * (ulong(C) * 8UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  const float x2 = float(src[rm_base + 2UL * ulong(C)]);
  const float x3 = float(src[rm_base + 3UL * ulong(C)]);
  const float x4 = float(src[rm_base + 4UL * ulong(C)]);
  const float x5 = float(src[rm_base + 5UL * ulong(C)]);
  const float x6 = float(src[rm_base + 6UL * ulong(C)]);
  const float x7 = float(src[rm_base + 7UL * ulong(C)]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x0 - 0.707106781f * x1), float(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5), float(0.707106781f * x0 + 0.707106781f * x1));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x6 - 0.707106781f * x7), float(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5), float(-0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_aos_to_wb_cl30_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 8UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  const float x2 = float(src[aos_base + 2UL]);
  const float x3 = float(src[aos_base + 3UL]);
  const float x4 = float(src[aos_base + 4UL]);
  const float x5 = float(src[aos_base + 5UL]);
  const float x6 = float(src[aos_base + 6UL]);
  const float x7 = float(src[aos_base + 7UL]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x0 - 0.707106781f * x1), half(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5), half(0.707106781f * x0 + 0.707106781f * x1));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x6 - 0.707106781f * x7), half(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5), half(-0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_aos_to_wb_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 8UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  const float x2 = float(src[aos_base + 2UL]);
  const float x3 = float(src[aos_base + 3UL]);
  const float x4 = float(src[aos_base + 4UL]);
  const float x5 = float(src[aos_base + 5UL]);
  const float x6 = float(src[aos_base + 6UL]);
  const float x7 = float(src[aos_base + 7UL]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x0 - 0.707106781f * x1), float(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5), float(0.707106781f * x0 + 0.707106781f * x1));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x6 - 0.707106781f * x7), float(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5), float(-0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_wbunpack_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float2 v_0 = ((device const float2*)(src + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y0 = v_0.x, y1 = v_0.y;
  const float2 v_2 = ((device const float2*)(src + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y2 = v_2.x, y3 = v_2.y;
  const float2 v_4 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y4 = v_4.x, y5 = v_4.y;
  const float2 v_6 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y6 = v_6.x, y7 = v_6.y;
  {
    const ulong off = 0UL * plane + pos;
    const float v = y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = -y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = -y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_rm_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const float2 v_0 = ((device const float2*)(src + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y0 = v_0.x, y1 = v_0.y;
  const float2 v_2 = ((device const float2*)(src + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y2 = v_2.x, y3 = v_2.y;
  const float2 v_4 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y4 = v_4.x, y5 = v_4.y;
  const float2 v_6 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y6 = v_6.x, y7 = v_6.y;
  const ulong rm_base = ulong(r) * (ulong(C) * 8UL) + ulong(c);
  {
    const ulong off = rm_base + 0UL * ulong(C);
    const float v = y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 1UL * ulong(C);
    const float v = -y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 2UL * ulong(C);
    const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 3UL * ulong(C);
    const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 4UL * ulong(C);
    const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 5UL * ulong(C);
    const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 6UL * ulong(C);
    const float v = y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 7UL * ulong(C);
    const float v = -y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_aos_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float2 v_0 = ((device const float2*)(src + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y0 = v_0.x, y1 = v_0.y;
  const float2 v_2 = ((device const float2*)(src + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y2 = v_2.x, y3 = v_2.y;
  const float2 v_4 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y4 = v_4.x, y5 = v_4.y;
  const float2 v_6 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y6 = v_6.x, y7 = v_6.y;
  const ulong aos_base = pos * 8UL;
  {
    const ulong off = aos_base + 0UL;
    const float v = y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 1UL;
    const float v = -y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 2UL;
    const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 3UL;
    const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 4UL;
    const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 5UL;
    const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 6UL;
    const float v = y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 7UL;
    const float v = -y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_polar_pack_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* sum_sq_buf [[buffer(2)]],
    constant WbPolarPackParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.R, C = p.C;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float fnorm = sqrt(8.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = inv_f * float(src[0UL * plane + pos]);
  const float x1 = inv_f * float(src[1UL * plane + pos]);
  const float x2 = inv_f * float(src[2UL * plane + pos]);
  const float x3 = inv_f * float(src[3UL * plane + pos]);
  const float x4 = inv_f * float(src[4UL * plane + pos]);
  const float x5 = inv_f * float(src[5UL * plane + pos]);
  const float x6 = inv_f * float(src[6UL * plane + pos]);
  const float x7 = inv_f * float(src[7UL * plane + pos]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(x0 - x1), float(-0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5), float(x0 + x1));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(x6 - x7), float(-0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5), float(-x6 - x7));
}

kernel void wb_polar_unpack_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float2 v_0 = ((device const float2*)(src + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y0 = v_0.x, y1 = v_0.y;
  const float2 v_2 = ((device const float2*)(src + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y2 = v_2.x, y3 = v_2.y;
  const float2 v_4 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y4 = v_4.x, y5 = v_4.y;
  const float2 v_6 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y6 = v_6.x, y7 = v_6.y;
  {
    const ulong off = 0UL * plane + pos;
    const float v = 0.5f * y0 + 0.5f * y3;
    dst[off] = v;
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = -0.5f * y0 + 0.5f * y3;
    dst[off] = v;
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = -0.499546297f * y1 - 0.499546297f * y2 - 0.0212954681f * y5 + 0.0212954681f * y6;
    dst[off] = v;
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = 0.499546297f * y1 - 0.499546297f * y2 + 0.0212954681f * y5 + 0.0212954681f * y6;
    dst[off] = v;
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = -0.0212954681f * y1 - 0.0212954681f * y2 + 0.499546297f * y5 - 0.499546297f * y6;
    dst[off] = v;
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = 0.0212954681f * y1 - 0.0212954681f * y2 - 0.499546297f * y5 - 0.499546297f * y6;
    dst[off] = v;
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = 0.5f * y4 - 0.5f * y7;
    dst[off] = v;
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = -0.5f * y4 - 0.5f * y7;
    dst[off] = v;
  }
}

kernel void wb_phi_pack_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(x0 - x1), float(-0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5), float(x0 + x1));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(x6 - x7), float(-0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5), float(-x6 - x7));
}

kernel void wb_phi_pack_cl30_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(x0 - x1), half(-0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5), half(x0 + x1));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(x6 - x7), half(-0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5), half(-x6 - x7));
}

kernel void wb_spinor_polar_pack_cl30_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* sum_sq_buf [[buffer(2)]],
    constant WbPolarPackParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.R, C = p.C;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float fnorm = sqrt(4.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = inv_f * float(src[0UL * plane + pos]);
  const float x1 = inv_f * float(src[1UL * plane + pos]);
  const float x2 = inv_f * float(src[2UL * plane + pos]);
  const float x3 = inv_f * float(src[3UL * plane + pos]);
  const float x4 = inv_f * float(src[4UL * plane + pos]);
  const float x5 = inv_f * float(src[5UL * plane + pos]);
  const float x6 = inv_f * float(src[6UL * plane + pos]);
  const float x7 = inv_f * float(src[7UL * plane + pos]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(x0 - x1), float(-0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5), float(x0 + x1));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(x6 - x7), float(-0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5), float(-x6 - x7));
}

// ============================================================================
// Algebra: R[D4] (dim=8, sig=R + R + R + R + M_2(R), STABLE=12M, MIN_MUL=12M)
// ============================================================================

kernel void wb_wbpack_d4_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 - 0.353553391f * x4 + 0.353553391f * x5 - 0.353553391f * x6 + 0.353553391f * x7);
  dst[1UL * plane + pos] = half(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 + 0.353553391f * x4 + 0.353553391f * x5 + 0.353553391f * x6 + 0.353553391f * x7);
  dst[2UL * plane + pos] = half(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 + 0.353553391f * x4 - 0.353553391f * x5 + 0.353553391f * x6 - 0.353553391f * x7);
  dst[3UL * plane + pos] = half(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 - 0.353553391f * x4 - 0.353553391f * x5 - 0.353553391f * x6 - 0.353553391f * x7);
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.5f * x0 - 0.5f * x2 - 0.332182725f * x4 + 0.373703943f * x5 + 0.332182725f * x6 - 0.373703943f * x7), half(0.5f * x1 - 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7), half(0.5f * x0 - 0.5f * x2 + 0.332182725f * x4 - 0.373703943f * x5 - 0.332182725f * x6 + 0.373703943f * x7));
}

kernel void wb_wbpack_d4_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = float(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 - 0.353553391f * x4 + 0.353553391f * x5 - 0.353553391f * x6 + 0.353553391f * x7);
  dst[1UL * plane + pos] = float(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 + 0.353553391f * x4 + 0.353553391f * x5 + 0.353553391f * x6 + 0.353553391f * x7);
  dst[2UL * plane + pos] = float(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 + 0.353553391f * x4 - 0.353553391f * x5 + 0.353553391f * x6 - 0.353553391f * x7);
  dst[3UL * plane + pos] = float(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 - 0.353553391f * x4 - 0.353553391f * x5 - 0.353553391f * x6 - 0.353553391f * x7);
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.5f * x0 - 0.5f * x2 - 0.332182725f * x4 + 0.373703943f * x5 + 0.332182725f * x6 - 0.373703943f * x7), float(0.5f * x1 - 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.5f * x1 + 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7), float(0.5f * x0 - 0.5f * x2 + 0.332182725f * x4 - 0.373703943f * x5 - 0.332182725f * x6 + 0.373703943f * x7));
}

kernel void wb_wbpack_d4_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],  // (rows, cols)
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 - 0.353553391f * x4 + 0.353553391f * x5 - 0.353553391f * x6 + 0.353553391f * x7);
  dst[1UL * plane + pos] = half(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 + 0.353553391f * x4 + 0.353553391f * x5 + 0.353553391f * x6 + 0.353553391f * x7);
  dst[2UL * plane + pos] = half(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 + 0.353553391f * x4 - 0.353553391f * x5 + 0.353553391f * x6 - 0.353553391f * x7);
  dst[3UL * plane + pos] = half(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 - 0.353553391f * x4 - 0.353553391f * x5 - 0.353553391f * x6 - 0.353553391f * x7);
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.5f * x0 - 0.5f * x2 - 0.332182725f * x4 + 0.373703943f * x5 + 0.332182725f * x6 - 0.373703943f * x7), half(0.5f * x1 - 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7), half(0.5f * x0 - 0.5f * x2 + 0.332182725f * x4 - 0.373703943f * x5 - 0.332182725f * x6 + 0.373703943f * x7));
}

kernel void wb_rm_to_wb_d4_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong rm_base = ulong(r) * (ulong(C) * 8UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  const float x2 = float(src[rm_base + 2UL * ulong(C)]);
  const float x3 = float(src[rm_base + 3UL * ulong(C)]);
  const float x4 = float(src[rm_base + 4UL * ulong(C)]);
  const float x5 = float(src[rm_base + 5UL * ulong(C)]);
  const float x6 = float(src[rm_base + 6UL * ulong(C)]);
  const float x7 = float(src[rm_base + 7UL * ulong(C)]);
  dst[0UL * plane + pos] = half(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 - 0.353553391f * x4 + 0.353553391f * x5 - 0.353553391f * x6 + 0.353553391f * x7);
  dst[1UL * plane + pos] = half(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 + 0.353553391f * x4 + 0.353553391f * x5 + 0.353553391f * x6 + 0.353553391f * x7);
  dst[2UL * plane + pos] = half(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 + 0.353553391f * x4 - 0.353553391f * x5 + 0.353553391f * x6 - 0.353553391f * x7);
  dst[3UL * plane + pos] = half(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 - 0.353553391f * x4 - 0.353553391f * x5 - 0.353553391f * x6 - 0.353553391f * x7);
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.5f * x0 - 0.5f * x2 - 0.332182725f * x4 + 0.373703943f * x5 + 0.332182725f * x6 - 0.373703943f * x7), half(0.5f * x1 - 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7), half(0.5f * x0 - 0.5f * x2 + 0.332182725f * x4 - 0.373703943f * x5 - 0.332182725f * x6 + 0.373703943f * x7));
}

kernel void wb_rm_to_wb_d4_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong rm_base = ulong(r) * (ulong(C) * 8UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  const float x2 = float(src[rm_base + 2UL * ulong(C)]);
  const float x3 = float(src[rm_base + 3UL * ulong(C)]);
  const float x4 = float(src[rm_base + 4UL * ulong(C)]);
  const float x5 = float(src[rm_base + 5UL * ulong(C)]);
  const float x6 = float(src[rm_base + 6UL * ulong(C)]);
  const float x7 = float(src[rm_base + 7UL * ulong(C)]);
  dst[0UL * plane + pos] = float(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 - 0.353553391f * x4 + 0.353553391f * x5 - 0.353553391f * x6 + 0.353553391f * x7);
  dst[1UL * plane + pos] = float(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 + 0.353553391f * x4 + 0.353553391f * x5 + 0.353553391f * x6 + 0.353553391f * x7);
  dst[2UL * plane + pos] = float(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 + 0.353553391f * x4 - 0.353553391f * x5 + 0.353553391f * x6 - 0.353553391f * x7);
  dst[3UL * plane + pos] = float(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 - 0.353553391f * x4 - 0.353553391f * x5 - 0.353553391f * x6 - 0.353553391f * x7);
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.5f * x0 - 0.5f * x2 - 0.332182725f * x4 + 0.373703943f * x5 + 0.332182725f * x6 - 0.373703943f * x7), float(0.5f * x1 - 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.5f * x1 + 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7), float(0.5f * x0 - 0.5f * x2 + 0.332182725f * x4 - 0.373703943f * x5 - 0.332182725f * x6 + 0.373703943f * x7));
}

kernel void wb_aos_to_wb_d4_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 8UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  const float x2 = float(src[aos_base + 2UL]);
  const float x3 = float(src[aos_base + 3UL]);
  const float x4 = float(src[aos_base + 4UL]);
  const float x5 = float(src[aos_base + 5UL]);
  const float x6 = float(src[aos_base + 6UL]);
  const float x7 = float(src[aos_base + 7UL]);
  dst[0UL * plane + pos] = half(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 - 0.353553391f * x4 + 0.353553391f * x5 - 0.353553391f * x6 + 0.353553391f * x7);
  dst[1UL * plane + pos] = half(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 + 0.353553391f * x4 + 0.353553391f * x5 + 0.353553391f * x6 + 0.353553391f * x7);
  dst[2UL * plane + pos] = half(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 + 0.353553391f * x4 - 0.353553391f * x5 + 0.353553391f * x6 - 0.353553391f * x7);
  dst[3UL * plane + pos] = half(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 - 0.353553391f * x4 - 0.353553391f * x5 - 0.353553391f * x6 - 0.353553391f * x7);
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.5f * x0 - 0.5f * x2 - 0.332182725f * x4 + 0.373703943f * x5 + 0.332182725f * x6 - 0.373703943f * x7), half(0.5f * x1 - 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7), half(0.5f * x0 - 0.5f * x2 + 0.332182725f * x4 - 0.373703943f * x5 - 0.332182725f * x6 + 0.373703943f * x7));
}

kernel void wb_aos_to_wb_d4_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 8UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  const float x2 = float(src[aos_base + 2UL]);
  const float x3 = float(src[aos_base + 3UL]);
  const float x4 = float(src[aos_base + 4UL]);
  const float x5 = float(src[aos_base + 5UL]);
  const float x6 = float(src[aos_base + 6UL]);
  const float x7 = float(src[aos_base + 7UL]);
  dst[0UL * plane + pos] = float(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 - 0.353553391f * x4 + 0.353553391f * x5 - 0.353553391f * x6 + 0.353553391f * x7);
  dst[1UL * plane + pos] = float(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 + 0.353553391f * x4 + 0.353553391f * x5 + 0.353553391f * x6 + 0.353553391f * x7);
  dst[2UL * plane + pos] = float(0.353553391f * x0 - 0.353553391f * x1 + 0.353553391f * x2 - 0.353553391f * x3 + 0.353553391f * x4 - 0.353553391f * x5 + 0.353553391f * x6 - 0.353553391f * x7);
  dst[3UL * plane + pos] = float(0.353553391f * x0 + 0.353553391f * x1 + 0.353553391f * x2 + 0.353553391f * x3 - 0.353553391f * x4 - 0.353553391f * x5 - 0.353553391f * x6 - 0.353553391f * x7);
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.5f * x0 - 0.5f * x2 - 0.332182725f * x4 + 0.373703943f * x5 + 0.332182725f * x6 - 0.373703943f * x7), float(0.5f * x1 - 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.5f * x1 + 0.5f * x3 - 0.373703943f * x4 - 0.332182725f * x5 + 0.373703943f * x6 + 0.332182725f * x7), float(0.5f * x0 - 0.5f * x2 + 0.332182725f * x4 - 0.373703943f * x5 - 0.332182725f * x6 + 0.373703943f * x7));
}

kernel void wb_wbunpack_d4_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const float y2 = src[2UL * plane + pos];
  const float y3 = src[3UL * plane + pos];
  const float2 v_4 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y4 = v_4.x, y5 = v_4.y;
  const float2 v_6 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y6 = v_6.x, y7 = v_6.y;
  {
    const ulong off = 0UL * plane + pos;
    const float v = y0 + y1 + y2 + y3 + y4 + y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = -y0 + y1 - y2 + y3 + y5 - y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = y0 + y1 + y2 + y3 - y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = -y0 + y1 - y2 + y3 - y5 + y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = -y0 + y1 + y2 - y3 - 0.66436545f * y4 - 0.747407886f * y5 - 0.747407886f * y6 + 0.66436545f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = y0 + y1 - y2 - y3 + 0.747407886f * y4 - 0.66436545f * y5 - 0.66436545f * y6 - 0.747407886f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = -y0 + y1 + y2 - y3 + 0.66436545f * y4 + 0.747407886f * y5 + 0.747407886f * y6 - 0.66436545f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = y0 + y1 - y2 - y3 - 0.747407886f * y4 + 0.66436545f * y5 + 0.66436545f * y6 + 0.747407886f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_rm_d4_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const float y2 = src[2UL * plane + pos];
  const float y3 = src[3UL * plane + pos];
  const float2 v_4 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y4 = v_4.x, y5 = v_4.y;
  const float2 v_6 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y6 = v_6.x, y7 = v_6.y;
  const ulong rm_base = ulong(r) * (ulong(C) * 8UL) + ulong(c);
  {
    const ulong off = rm_base + 0UL * ulong(C);
    const float v = y0 + y1 + y2 + y3 + y4 + y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 1UL * ulong(C);
    const float v = -y0 + y1 - y2 + y3 + y5 - y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 2UL * ulong(C);
    const float v = y0 + y1 + y2 + y3 - y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 3UL * ulong(C);
    const float v = -y0 + y1 - y2 + y3 - y5 + y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 4UL * ulong(C);
    const float v = -y0 + y1 + y2 - y3 - 0.66436545f * y4 - 0.747407886f * y5 - 0.747407886f * y6 + 0.66436545f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 5UL * ulong(C);
    const float v = y0 + y1 - y2 - y3 + 0.747407886f * y4 - 0.66436545f * y5 - 0.66436545f * y6 - 0.747407886f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 6UL * ulong(C);
    const float v = -y0 + y1 + y2 - y3 + 0.66436545f * y4 + 0.747407886f * y5 + 0.747407886f * y6 - 0.66436545f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 7UL * ulong(C);
    const float v = y0 + y1 - y2 - y3 - 0.747407886f * y4 + 0.66436545f * y5 + 0.66436545f * y6 + 0.747407886f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_aos_d4_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const float y2 = src[2UL * plane + pos];
  const float y3 = src[3UL * plane + pos];
  const float2 v_4 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y4 = v_4.x, y5 = v_4.y;
  const float2 v_6 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y6 = v_6.x, y7 = v_6.y;
  const ulong aos_base = pos * 8UL;
  {
    const ulong off = aos_base + 0UL;
    const float v = y0 + y1 + y2 + y3 + y4 + y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 1UL;
    const float v = -y0 + y1 - y2 + y3 + y5 - y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 2UL;
    const float v = y0 + y1 + y2 + y3 - y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 3UL;
    const float v = -y0 + y1 - y2 + y3 - y5 + y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 4UL;
    const float v = -y0 + y1 + y2 - y3 - 0.66436545f * y4 - 0.747407886f * y5 - 0.747407886f * y6 + 0.66436545f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 5UL;
    const float v = y0 + y1 - y2 - y3 + 0.747407886f * y4 - 0.66436545f * y5 - 0.66436545f * y6 - 0.747407886f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 6UL;
    const float v = -y0 + y1 + y2 - y3 + 0.66436545f * y4 + 0.747407886f * y5 + 0.747407886f * y6 - 0.66436545f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 7UL;
    const float v = y0 + y1 - y2 - y3 - 0.747407886f * y4 + 0.66436545f * y5 + 0.66436545f * y6 + 0.747407886f * y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_polar_pack_d4_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* sum_sq_buf [[buffer(2)]],
    constant WbPolarPackParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.R, C = p.C;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float fnorm = sqrt(8.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = inv_f * float(src[0UL * plane + pos]);
  const float x1 = inv_f * float(src[1UL * plane + pos]);
  const float x2 = inv_f * float(src[2UL * plane + pos]);
  const float x3 = inv_f * float(src[3UL * plane + pos]);
  const float x4 = inv_f * float(src[4UL * plane + pos]);
  const float x5 = inv_f * float(src[5UL * plane + pos]);
  const float x6 = inv_f * float(src[6UL * plane + pos]);
  const float x7 = inv_f * float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = float(x0 - x1 + x2 - x3 - x4 + x5 - x6 + x7);
  dst[1UL * plane + pos] = float(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7);
  dst[2UL * plane + pos] = float(x0 - x1 + x2 - x3 + x4 - x5 + x6 - x7);
  dst[3UL * plane + pos] = float(x0 + x1 + x2 + x3 - x4 - x5 - x6 - x7);
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(x0 - x2 - 0.66436545f * x4 + 0.747407886f * x5 + 0.66436545f * x6 - 0.747407886f * x7), float(x1 - x3 - 0.747407886f * x4 - 0.66436545f * x5 + 0.747407886f * x6 + 0.66436545f * x7));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-x1 + x3 - 0.747407886f * x4 - 0.66436545f * x5 + 0.747407886f * x6 + 0.66436545f * x7), float(x0 - x2 + 0.66436545f * x4 - 0.747407886f * x5 - 0.66436545f * x6 + 0.747407886f * x7));
}

kernel void wb_polar_unpack_d4_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + pos];
  const float y1 = src[1UL * plane + pos];
  const float y2 = src[2UL * plane + pos];
  const float y3 = src[3UL * plane + pos];
  const float2 v_4 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float y4 = v_4.x, y5 = v_4.y;
  const float2 v_6 = ((device const float2*)(src + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float y6 = v_6.x, y7 = v_6.y;
  {
    const ulong off = 0UL * plane + pos;
    const float v = 0.125f * y0 + 0.125f * y1 + 0.125f * y2 + 0.125f * y3 + 0.25f * y4 + 0.25f * y7;
    dst[off] = v;
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = -0.125f * y0 + 0.125f * y1 - 0.125f * y2 + 0.125f * y3 + 0.25f * y5 - 0.25f * y6;
    dst[off] = v;
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = 0.125f * y0 + 0.125f * y1 + 0.125f * y2 + 0.125f * y3 - 0.25f * y4 - 0.25f * y7;
    dst[off] = v;
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = -0.125f * y0 + 0.125f * y1 - 0.125f * y2 + 0.125f * y3 - 0.25f * y5 + 0.25f * y6;
    dst[off] = v;
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = -0.125f * y0 + 0.125f * y1 + 0.125f * y2 - 0.125f * y3 - 0.166091363f * y4 - 0.186851972f * y5 - 0.186851972f * y6 + 0.166091363f * y7;
    dst[off] = v;
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = 0.125f * y0 + 0.125f * y1 - 0.125f * y2 - 0.125f * y3 + 0.186851972f * y4 - 0.166091363f * y5 - 0.166091363f * y6 - 0.186851972f * y7;
    dst[off] = v;
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = -0.125f * y0 + 0.125f * y1 + 0.125f * y2 - 0.125f * y3 + 0.166091363f * y4 + 0.186851972f * y5 + 0.186851972f * y6 - 0.166091363f * y7;
    dst[off] = v;
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = 0.125f * y0 + 0.125f * y1 - 0.125f * y2 - 0.125f * y3 - 0.186851972f * y4 + 0.166091363f * y5 + 0.166091363f * y6 + 0.186851972f * y7;
    dst[off] = v;
  }
}


#if __METAL_VERSION__ >= 400
// ============================================================================
// Non-Semisimple Radical Algebra: Dual(eps^2=0) (dim=2, S=R, rad=1, tau=I)
// ============================================================================

kernel void wb_rad_pack0_dual_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0);
}

kernel void wb_rad_pack1_dual_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = half(x1);
}

kernel void wb_rad_pack0_dual_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0);
}

kernel void wb_rad_pack1_dual_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = half(x1);
}

kernel void wb_rad_pack0_dual_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = float(x0);
}

kernel void wb_rad_pack1_dual_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  dst[0UL * plane + pos] = float(x1);
}

kernel void wb_rad_unpack_dual_f32(
    device const float* c0 [[buffer(0)]],
    device const float* c1 [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float a0 = c0[0UL * plane + pos];
  const float b0 = c1[0UL * plane + pos];
  {
    const ulong off = 0UL * plane + pos;
    const float v = (a0) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = (0.0f) + (b0);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

// ============================================================================
// Non-Semisimple Radical Algebra: DH(SE3) (dim=8, S=H, rad=4, tau=I)
// ============================================================================

kernel void wb_rad_pack0_dh_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(0.897426134f * x2 + 0.441164747f * x3);
  dst[2UL * plane + pos] = half(x1);
  dst[3UL * plane + pos] = half(0.441164747f * x2 - 0.897426134f * x3);
}

kernel void wb_rad_pack1_dh_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x4);
  dst[1UL * plane + pos] = half(0.897426134f * x6 + 0.441164747f * x7);
  dst[2UL * plane + pos] = half(x5);
  dst[3UL * plane + pos] = half(0.441164747f * x6 - 0.897426134f * x7);
}

kernel void wb_rad_pack0_dh_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0);
  dst[1UL * plane + pos] = half(0.897426134f * x2 + 0.441164747f * x3);
  dst[2UL * plane + pos] = half(x1);
  dst[3UL * plane + pos] = half(0.441164747f * x2 - 0.897426134f * x3);
}

kernel void wb_rad_pack1_dh_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x4);
  dst[1UL * plane + pos] = half(0.897426134f * x6 + 0.441164747f * x7);
  dst[2UL * plane + pos] = half(x5);
  dst[3UL * plane + pos] = half(0.441164747f * x6 - 0.897426134f * x7);
}

kernel void wb_rad_pack0_dh_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = float(x0);
  dst[1UL * plane + pos] = float(0.897426134f * x2 + 0.441164747f * x3);
  dst[2UL * plane + pos] = float(x1);
  dst[3UL * plane + pos] = float(0.441164747f * x2 - 0.897426134f * x3);
}

kernel void wb_rad_pack1_dh_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = float(x4);
  dst[1UL * plane + pos] = float(0.897426134f * x6 + 0.441164747f * x7);
  dst[2UL * plane + pos] = float(x5);
  dst[3UL * plane + pos] = float(0.441164747f * x6 - 0.897426134f * x7);
}

kernel void wb_rad_unpack_dh_f32(
    device const float* c0 [[buffer(0)]],
    device const float* c1 [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float a0 = c0[0UL * plane + pos];
  const float a1 = c0[1UL * plane + pos];
  const float a2 = c0[2UL * plane + pos];
  const float a3 = c0[3UL * plane + pos];
  const float b0 = c1[0UL * plane + pos];
  const float b1 = c1[1UL * plane + pos];
  const float b2 = c1[2UL * plane + pos];
  const float b3 = c1[3UL * plane + pos];
  {
    const ulong off = 0UL * plane + pos;
    const float v = (a0) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = (a2) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = (0.897426134f * a1 + 0.441164747f * a3) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = (0.441164747f * a1 - 0.897426134f * a3) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = (0.0f) + (b0);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = (0.0f) + (b2);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = (0.0f) + (0.897426134f * b1 + 0.441164747f * b3);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = (0.0f) + (0.441164747f * b1 - 0.897426134f * b3);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_rad_pack0_minmul_U_dh_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[1UL * plane + pos] = half(-x1 + 0.441164747f * x2 - 0.897426134f * x3);
  dst[2UL * plane + pos] = half(-x0 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[3UL * plane + pos] = half(x1 + 0.441164747f * x2 - 0.897426134f * x3);
  dst[4UL * plane + pos] = half(1.33859088f * x2 - 0.456261388f * x3);
  dst[5UL * plane + pos] = half(0.456261388f * x2 + 1.33859088f * x3);
  dst[6UL * plane + pos] = half(x0 + x1);
  dst[7UL * plane + pos] = half(x0 - x1);
}

kernel void wb_rad_pack1_minmul_U_dh_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x4 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[1UL * plane + pos] = half(-x5 + 0.441164747f * x6 - 0.897426134f * x7);
  dst[2UL * plane + pos] = half(-x4 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[3UL * plane + pos] = half(x5 + 0.441164747f * x6 - 0.897426134f * x7);
  dst[4UL * plane + pos] = half(1.33859088f * x6 - 0.456261388f * x7);
  dst[5UL * plane + pos] = half(0.456261388f * x6 + 1.33859088f * x7);
  dst[6UL * plane + pos] = half(x4 + x5);
  dst[7UL * plane + pos] = half(x4 - x5);
}

kernel void wb_rad_pack0_minmul_V_dh_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[1UL * plane + pos] = half(x1 - 0.441164747f * x2 + 0.897426134f * x3);
  dst[2UL * plane + pos] = half(x1 + 0.441164747f * x2 - 0.897426134f * x3);
  dst[3UL * plane + pos] = half(-x0 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[4UL * plane + pos] = half(x1 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[5UL * plane + pos] = half(-x1 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[6UL * plane + pos] = half(x0 - 0.441164747f * x2 + 0.897426134f * x3);
  dst[7UL * plane + pos] = half(x0 + 0.441164747f * x2 - 0.897426134f * x3);
}

kernel void wb_rad_pack1_minmul_V_dh_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x4 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[1UL * plane + pos] = half(x5 - 0.441164747f * x6 + 0.897426134f * x7);
  dst[2UL * plane + pos] = half(x5 + 0.441164747f * x6 - 0.897426134f * x7);
  dst[3UL * plane + pos] = half(-x4 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[4UL * plane + pos] = half(x5 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[5UL * plane + pos] = half(-x5 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[6UL * plane + pos] = half(x4 - 0.441164747f * x6 + 0.897426134f * x7);
  dst[7UL * plane + pos] = half(x4 + 0.441164747f * x6 - 0.897426134f * x7);
}

kernel void wb_rad_pack0_minmul_V_dh_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x0 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[1UL * plane + pos] = half(x1 - 0.441164747f * x2 + 0.897426134f * x3);
  dst[2UL * plane + pos] = half(x1 + 0.441164747f * x2 - 0.897426134f * x3);
  dst[3UL * plane + pos] = half(-x0 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[4UL * plane + pos] = half(x1 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[5UL * plane + pos] = half(-x1 + 0.897426134f * x2 + 0.441164747f * x3);
  dst[6UL * plane + pos] = half(x0 - 0.441164747f * x2 + 0.897426134f * x3);
  dst[7UL * plane + pos] = half(x0 + 0.441164747f * x2 - 0.897426134f * x3);
}

kernel void wb_rad_pack1_minmul_V_dh_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  dst[0UL * plane + pos] = half(x4 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[1UL * plane + pos] = half(x5 - 0.441164747f * x6 + 0.897426134f * x7);
  dst[2UL * plane + pos] = half(x5 + 0.441164747f * x6 - 0.897426134f * x7);
  dst[3UL * plane + pos] = half(-x4 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[4UL * plane + pos] = half(x5 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[5UL * plane + pos] = half(-x5 + 0.897426134f * x6 + 0.441164747f * x7);
  dst[6UL * plane + pos] = half(x4 - 0.441164747f * x6 + 0.897426134f * x7);
  dst[7UL * plane + pos] = half(x4 + 0.441164747f * x6 - 0.897426134f * x7);
}

// ============================================================================
// Non-Semisimple Radical Algebra: Cl(3,0,1) (dim=16, S=M_2(C), rad=8, tau=skew)
// ============================================================================

kernel void wb_rad_pack0_pga3d_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x0 - 0.707106781f * x1), half(-0.699369067f * x2 + 0.699369067f * x3 - 0.104321178f * x4 + 0.104321178f * x5));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.699369067f * x2 - 0.699369067f * x3 - 0.104321178f * x4 - 0.104321178f * x5), half(0.707106781f * x0 + 0.707106781f * x1));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.707106781f * x6 + 0.707106781f * x7), half(0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5), half(0.707106781f * x6 + 0.707106781f * x7));
}

kernel void wb_rad_pack1_pga3d_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x8 + 0.707106781f * x9), half(0.699369067f * x10 + 0.699369067f * x11 + 0.104321178f * x12 + 0.104321178f * x13));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.699369067f * x10 - 0.699369067f * x11 + 0.104321178f * x12 - 0.104321178f * x13), half(0.707106781f * x8 - 0.707106781f * x9));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.707106781f * x14 - 0.707106781f * x15), half(-0.104321178f * x10 - 0.104321178f * x11 + 0.699369067f * x12 + 0.699369067f * x13));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.104321178f * x10 - 0.104321178f * x11 - 0.699369067f * x12 + 0.699369067f * x13), half(0.707106781f * x14 - 0.707106781f * x15));
}

kernel void wb_rad_pack0_pga3d_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x0 - 0.707106781f * x1), half(-0.699369067f * x2 + 0.699369067f * x3 - 0.104321178f * x4 + 0.104321178f * x5));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.699369067f * x2 - 0.699369067f * x3 - 0.104321178f * x4 - 0.104321178f * x5), half(0.707106781f * x0 + 0.707106781f * x1));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.707106781f * x6 + 0.707106781f * x7), half(0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5), half(0.707106781f * x6 + 0.707106781f * x7));
}

kernel void wb_rad_pack1_pga3d_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x8 + 0.707106781f * x9), half(0.699369067f * x10 + 0.699369067f * x11 + 0.104321178f * x12 + 0.104321178f * x13));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.699369067f * x10 - 0.699369067f * x11 + 0.104321178f * x12 - 0.104321178f * x13), half(0.707106781f * x8 - 0.707106781f * x9));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.707106781f * x14 - 0.707106781f * x15), half(-0.104321178f * x10 - 0.104321178f * x11 + 0.699369067f * x12 + 0.699369067f * x13));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.104321178f * x10 - 0.104321178f * x11 - 0.699369067f * x12 + 0.699369067f * x13), half(0.707106781f * x14 - 0.707106781f * x15));
}

kernel void wb_rad_pack0_pga3d_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x0 - 0.707106781f * x1), float(-0.699369067f * x2 + 0.699369067f * x3 - 0.104321178f * x4 + 0.104321178f * x5));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.699369067f * x2 - 0.699369067f * x3 - 0.104321178f * x4 - 0.104321178f * x5), float(0.707106781f * x0 + 0.707106781f * x1));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.707106781f * x6 + 0.707106781f * x7), float(0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5), float(0.707106781f * x6 + 0.707106781f * x7));
}

kernel void wb_rad_pack1_pga3d_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x8 + 0.707106781f * x9), float(0.699369067f * x10 + 0.699369067f * x11 + 0.104321178f * x12 + 0.104321178f * x13));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.699369067f * x10 - 0.699369067f * x11 + 0.104321178f * x12 - 0.104321178f * x13), float(0.707106781f * x8 - 0.707106781f * x9));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.707106781f * x14 - 0.707106781f * x15), float(-0.104321178f * x10 - 0.104321178f * x11 + 0.699369067f * x12 + 0.699369067f * x13));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.104321178f * x10 - 0.104321178f * x11 - 0.699369067f * x12 + 0.699369067f * x13), float(0.707106781f * x14 - 0.707106781f * x15));
}

kernel void wb_rad_packT_pga3d_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.707106781f * x0 + 0.707106781f * x1), half(0.699369067f * x2 + 0.699369067f * x3 + 0.104321178f * x4 + 0.104321178f * x5));
  ((device half2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.699369067f * x2 - 0.699369067f * x3 + 0.104321178f * x4 - 0.104321178f * x5), half(0.707106781f * x0 - 0.707106781f * x1));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.707106781f * x6 - 0.707106781f * x7), half(-0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5), half(0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_rad_packT_pga3d_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float x0 = float(src[0UL * plane + pos]);
  const float x1 = float(src[1UL * plane + pos]);
  const float x2 = float(src[2UL * plane + pos]);
  const float x3 = float(src[3UL * plane + pos]);
  const float x4 = float(src[4UL * plane + pos]);
  const float x5 = float(src[5UL * plane + pos]);
  const float x6 = float(src[6UL * plane + pos]);
  const float x7 = float(src[7UL * plane + pos]);
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.707106781f * x0 + 0.707106781f * x1), float(0.699369067f * x2 + 0.699369067f * x3 + 0.104321178f * x4 + 0.104321178f * x5));
  ((device float2*)(dst + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.699369067f * x2 - 0.699369067f * x3 + 0.104321178f * x4 - 0.104321178f * x5), float(0.707106781f * x0 - 0.707106781f * x1));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.707106781f * x6 - 0.707106781f * x7), float(-0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5), float(0.707106781f * x6 - 0.707106781f * x7));
}

kernel void wb_rad_unpack_dA_pga3d_f32(
    device const float* c0 [[buffer(0)]],
    device const float* c1 [[buffer(1)]],
    device const float* ct [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant WbGemmParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float2 va0 = ((device const float2*)(c0 + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float a0 = va0.x, a1 = va0.y;
  const float2 va2 = ((device const float2*)(c0 + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float a2 = va2.x, a3 = va2.y;
  const float2 va4 = ((device const float2*)(c0 + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float a4 = va4.x, a5 = va4.y;
  const float2 va6 = ((device const float2*)(c0 + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float a6 = va6.x, a7 = va6.y;
  const float2 vb0 = ((device const float2*)(c1 + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float b0 = vb0.x, b1 = vb0.y;
  const float2 vb2 = ((device const float2*)(c1 + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float b2 = vb2.x, b3 = vb2.y;
  const float2 vb4 = ((device const float2*)(c1 + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float b4 = vb4.x, b5 = vb4.y;
  const float2 vb6 = ((device const float2*)(c1 + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float b6 = vb6.x, b7 = vb6.y;
  const float2 vt0 = ((device const float2*)(ct + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float t0 = vt0.x, t1 = vt0.y;
  const float2 vt2 = ((device const float2*)(ct + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float t2 = vt2.x, t3 = vt2.y;
  const float2 vt4 = ((device const float2*)(ct + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float t4 = vt4.x, t5 = vt4.y;
  const float2 vt6 = ((device const float2*)(ct + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float t6 = vt6.x, t7 = vt6.y;
  {
    const ulong off = 0UL * plane + pos;
    const float v = (a0 + a3) + (0.0f) + (t0 + t3);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = (-a0 + a3) + (0.0f) + (t0 - t3);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = (-0.98905722f * a1 - 0.98905722f * a2 + 0.147532425f * a5 - 0.147532425f * a6) + (0.0f) + (0.98905722f * t1 + 0.98905722f * t2 - 0.147532425f * t5 + 0.147532425f * t6);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = (0.98905722f * a1 - 0.98905722f * a2 - 0.147532425f * a5 - 0.147532425f * a6) + (0.0f) + (0.98905722f * t1 - 0.98905722f * t2 - 0.147532425f * t5 - 0.147532425f * t6);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = (-0.147532425f * a1 - 0.147532425f * a2 - 0.98905722f * a5 + 0.98905722f * a6) + (0.0f) + (0.147532425f * t1 + 0.147532425f * t2 + 0.98905722f * t5 - 0.98905722f * t6);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = (0.147532425f * a1 - 0.147532425f * a2 + 0.98905722f * a5 + 0.98905722f * a6) + (0.0f) + (0.147532425f * t1 - 0.147532425f * t2 + 0.98905722f * t5 + 0.98905722f * t6);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = (-a4 + a7) + (0.0f) + (-t4 + t7);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = (a4 + a7) + (0.0f) + (-t4 - t7);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 8UL * plane + pos;
    const float v = (0.0f) + (b0 + b3) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 9UL * plane + pos;
    const float v = (0.0f) + (b0 - b3) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 10UL * plane + pos;
    const float v = (0.0f) + (0.98905722f * b1 + 0.98905722f * b2 - 0.147532425f * b5 + 0.147532425f * b6) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 11UL * plane + pos;
    const float v = (0.0f) + (0.98905722f * b1 - 0.98905722f * b2 - 0.147532425f * b5 - 0.147532425f * b6) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 12UL * plane + pos;
    const float v = (0.0f) + (0.147532425f * b1 + 0.147532425f * b2 + 0.98905722f * b5 - 0.98905722f * b6) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 13UL * plane + pos;
    const float v = (0.0f) + (0.147532425f * b1 - 0.147532425f * b2 + 0.98905722f * b5 + 0.98905722f * b6) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 14UL * plane + pos;
    const float v = (0.0f) + (-b4 + b7) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 15UL * plane + pos;
    const float v = (0.0f) + (-b4 - b7) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_rad_unpack_pga3d_f32(
    device const float* c0 [[buffer(0)]],
    device const float* c1 [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float2 va0 = ((device const float2*)(c0 + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float a0 = va0.x, a1 = va0.y;
  const float2 va2 = ((device const float2*)(c0 + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float a2 = va2.x, a3 = va2.y;
  const float2 va4 = ((device const float2*)(c0 + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float a4 = va4.x, a5 = va4.y;
  const float2 va6 = ((device const float2*)(c0 + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float a6 = va6.x, a7 = va6.y;
  const float2 vb0 = ((device const float2*)(c1 + 0UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float b0 = vb0.x, b1 = vb0.y;
  const float2 vb2 = ((device const float2*)(c1 + 0UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float b2 = vb2.x, b3 = vb2.y;
  const float2 vb4 = ((device const float2*)(c1 + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float b4 = vb4.x, b5 = vb4.y;
  const float2 vb6 = ((device const float2*)(c1 + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float b6 = vb6.x, b7 = vb6.y;
  {
    const ulong off = 0UL * plane + pos;
    const float v = (a0 + a3) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = (-a0 + a3) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = (-0.98905722f * a1 - 0.98905722f * a2 + 0.147532425f * a5 - 0.147532425f * a6) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = (0.98905722f * a1 - 0.98905722f * a2 - 0.147532425f * a5 - 0.147532425f * a6) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = (-0.147532425f * a1 - 0.147532425f * a2 - 0.98905722f * a5 + 0.98905722f * a6) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = (0.147532425f * a1 - 0.147532425f * a2 + 0.98905722f * a5 + 0.98905722f * a6) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = (-a4 + a7) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = (a4 + a7) + (0.0f);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 8UL * plane + pos;
    const float v = (0.0f) + (b0 + b3);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 9UL * plane + pos;
    const float v = (0.0f) + (b0 - b3);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 10UL * plane + pos;
    const float v = (0.0f) + (0.98905722f * b1 + 0.98905722f * b2 - 0.147532425f * b5 + 0.147532425f * b6);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 11UL * plane + pos;
    const float v = (0.0f) + (0.98905722f * b1 - 0.98905722f * b2 - 0.147532425f * b5 - 0.147532425f * b6);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 12UL * plane + pos;
    const float v = (0.0f) + (0.147532425f * b1 + 0.147532425f * b2 + 0.98905722f * b5 - 0.98905722f * b6);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 13UL * plane + pos;
    const float v = (0.0f) + (0.147532425f * b1 - 0.147532425f * b2 + 0.98905722f * b5 + 0.98905722f * b6);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 14UL * plane + pos;
    const float v = (0.0f) + (-b4 + b7);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 15UL * plane + pos;
    const float v = (0.0f) + (-b4 - b7);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

#endif  // __METAL_VERSION__ >= 400
