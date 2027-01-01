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

// Phase 8 (v0.8) + Phase 11 (v0.11): Parameterized Polar Express / HERK / AOL / Soft Musec ABI
struct WbPolarStepParams {
  uint32_t M;      // output rows (G for HERK/HERSQ/polar_b; Ka for polar_x)
  uint32_t N;      // output cols (G for HERK/HERSQ/polar_b; Na for polar_x)
  uint32_t K;      // reduction dim (Na for wide HERK, Ka for tall HERK; G for HERSQ/polar_b/polar_x)
  uint32_t tall;   // 0 = wide (Ka <= Na, A=X*X*, Xn=aX+BX); 1 = tall (Ka > Na, A=X^*X, Xn=aX+XB)
  float    a_t;    // linear coeff a_t
  float    b_t;    // quadratic coeff b_t
  float    c_t;    // quartic coeff c_t
  float    safety; // AOL safety divisor (default 1.01f) or init safety
#if defined(__METAL_VERSION__)
  float    diag_shift;        // Phase 11 (v0.11): Soft Musec diagonal shift (+d^2 I) in HERK
#else
  float    diag_shift = 0.0f; // Phase 11 (v0.11): Soft Musec diagonal shift (+d^2 I) in HERK (0 = v0.10 bit-exact)
#endif
};


// Phase 9 (v0.9): Sub-Byte GEMM Params (Shared C++20 / MSL / CUDA)
struct WbSubbyteGemmParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t K_pad;       // padded K (multiple of 32 for NF4_G32, 16 for NF3_G16 / NVFP4_G16)
  float    alpha;
  float    beta;
  float    tensor_scale;// macro scale for NVFP4_G16 (1.0f for NF4_G32)
  uint32_t flags;       // reserved (0)
};


// Phase 11 (v0.11): In-Pack NF4_G32 / NF3_G16 STE QAT Weight-Pack ABI (C++20 / MSL / CUDA)
enum WbQatMode : uint32_t {
  WB_QAT_OFF     = 0U, // bit-identical to v0.10 FP32->FP16/BF16 8M pack
  WB_QAT_NF4_G32 = 1U, // exact v0.9 NF4_G32 in-pack STE fake-quant
  WB_QAT_NF3_G16 = 2U  // exact v0.9 NF3_G16_U8 in-pack STE fake-quant
};

struct WbQatPackParams {
  uint32_t Ka;       // algebra input rows (group axis K)
  uint32_t Na;       // algebra output cols (N)
  uint32_t qat_mode; // 0 = off, 1 = NF4_G32 STE, 2 = NF3_G16 STE
  uint32_t flags;    // reserved (0)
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

// Phase 6B: Gauss 3M Spinor Bridges (RM [M, 4*K_s] <-> 3M Complex Planes [3, M, 2*K_s])
// Cuts Spinor (Cl(3,0)->C^2) FLOPs by 25% (3 batched real GEMMs instead of 4M)!
kernel void wb_spinor_rm_to_3m_U_f16(device const float* src [[buffer(0)]],
                                     device half2* dst [[buffer(1)]],
                                     constant WbBridgeParams& p [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);
  const float r0 = src[base + 0UL * p.K_a], i0 = src[base + 1UL * p.K_a];
  const float r1 = src[base + 2UL * p.K_a], i1 = src[base + 3UL * p.K_a];
  dst[0UL * plane2 + idx] = half2(half(r0), half(r1));
  dst[1UL * plane2 + idx] = half2(half(i0), half(i1));
  dst[2UL * plane2 + idx] = half2(half(r0 + i0), half(r1 + i1));
}

kernel void wb_spinor_rm_to_3m_W_f16(device const float* src [[buffer(0)]],
                                     device half2* dst [[buffer(1)]],
                                     constant WbBridgeParams& p [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);
  const float r0 = src[base + 0UL * p.K_a], i0 = src[base + 1UL * p.K_a];
  const float r1 = src[base + 2UL * p.K_a], i1 = src[base + 3UL * p.K_a];
  dst[0UL * plane2 + idx] = half2(half(r0 - i0), half(r1 - i1));
  dst[1UL * plane2 + idx] = half2(half(-r0 - i0), half(-r1 - i1));
  dst[2UL * plane2 + idx] = half2(half(i0), half(i1));
}

kernel void wb_spinor_rm_to_3m_U_f32(device const float* src [[buffer(0)]],
                                     device float2* dst [[buffer(1)]],
                                     constant WbBridgeParams& p [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);
  const float r0 = src[base + 0UL * p.K_a], i0 = src[base + 1UL * p.K_a];
  const float r1 = src[base + 2UL * p.K_a], i1 = src[base + 3UL * p.K_a];
  dst[0UL * plane2 + idx] = float2(r0, r1);
  dst[1UL * plane2 + idx] = float2(i0, i1);
  dst[2UL * plane2 + idx] = float2(r0 + i0, r1 + i1);
}

kernel void wb_spinor_rm_to_3m_W_f32(device const float* src [[buffer(0)]],
                                     device float2* dst [[buffer(1)]],
                                     constant WbBridgeParams& p [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);
  const float r0 = src[base + 0UL * p.K_a], i0 = src[base + 1UL * p.K_a];
  const float r1 = src[base + 2UL * p.K_a], i1 = src[base + 3UL * p.K_a];
  dst[0UL * plane2 + idx] = float2(r0 - i0, r1 - i1);
  dst[1UL * plane2 + idx] = float2(-r0 - i0, -r1 - i1);
  dst[2UL * plane2 + idx] = float2(i0, i1);
}

kernel void wb_spinor_3m_W_to_rm_f32(device const float2* Q3 [[buffer(0)]],
                                     device float* dst [[buffer(1)]],
                                     constant WbBridgeParams& p [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const float2 q0 = Q3[0UL * plane2 + idx], q1 = Q3[1UL * plane2 + idx], q2 = Q3[2UL * plane2 + idx];
  const float2 re = q0 - q1, im = q2 - q0 - q1;
  const ulong base = ulong(r) * (ulong(p.K_a) * 4UL) + ulong(k);
  const float vals[4] = {re.x, im.x, re.y, im.y};
  for (uint c = 0; c < 4u; ++c) {
    const ulong off = base + ulong(c) * ulong(p.K_a);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);
  }
}

kernel void wb_spinor_3m_U_to_rm_f32(device const float2* Q3 [[buffer(0)]],
                                     device float* dst [[buffer(1)]],
                                     constant WbBridgeParams& p [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  const uint k = gid.x, r = gid.y;
  if (r >= p.M || k >= p.K_a) return;
  const ulong plane2 = ulong(p.M) * ulong(p.K_a);
  const ulong idx = ulong(r) * ulong(p.K_a) + ulong(k);
  const float2 q0 = Q3[0UL * plane2 + idx], q1 = Q3[1UL * plane2 + idx], q2 = Q3[2UL * plane2 + idx];
  const float2 re = q0 + q2, im = q1 + q2;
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

kernel void wb_spinor_gemm_fwd_3m_rm_m4_fp16(
    device half* A_3m [[buffer(0)]],
    device half* B_3m [[buffer(1)]],
    device float* C_rm [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],  // M, N=2*N_s, K=2*K_s
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N2 = int(p.N), K2 = int(p.K);
  const int Ns = N2 >> 1;
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM, col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N2) return;
  const ulong sA = ulong(M) * ulong(K2), sB = ulong(K2) * ulong(N2);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_3m + ulong(comp) * sA, dextents<int32_t, 2>(K2, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B_3m + ulong(comp) * sB, dextents<int32_t, 2>(N2, K2));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto q  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  op.run(sA0, sB0, c0);
  { auto sA1 = mkA(1), sB1 = mkB(1); op.run(sA1, sB1, q); }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < q.get_capacity(); ++i) if (q.is_valid_element(i)) {
    const float v0 = c0[i], v1 = q[i]; c0[i] = v0 - v1; c1[i] = -v0 - v1;
  }
  { auto sA2 = mkA(2), sB2 = mkB(2); op.run(sA2, sB2, q); }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < q.get_capacity(); ++i) if (q.is_valid_element(i)) c1[i] += q[i];
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  const int k0_s = col0 >> 1;
  const bool vec4_ok = ((Ns & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    device float4* C4 = (device float4*)C_rm;
    const ulong vNs = ulong(Ns) >> 2;
    const int vk0 = k0_s >> 2;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int vidx = tid + step * 128;  // 256 spinor-quads (32 rows x 8 quads/row)
      const int lr = vidx >> 3, vlc = vidx & 7;
      const int gr = row0 + lr, vgk = vk0 + vlc;
      if (gr < M && (vgk << 2) < Ns) {
        const int b = lr * 64 + vlc * 8;
        const float4 va = float4(sTile[b+0], sTile[b+2], sTile[b+4], sTile[b+6]);
        const float4 vb = float4(sTile[b+1], sTile[b+3], sTile[b+5], sTile[b+7]);
        const ulong offA = ulong(gr) * (vNs * 4UL) + 0UL * vNs + ulong(vgk);
        const ulong offB = ulong(gr) * (vNs * 4UL) + 2UL * vNs + ulong(vgk);
        C4[offA] = (p.beta == 0.0f) ? (p.alpha * va) : (p.alpha * va + p.beta * C4[offA]);
        C4[offB] = (p.beta == 0.0f) ? (p.alpha * vb) : (p.alpha * vb + p.beta * C4[offB]);
      }
    }
  } else {
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int idx2 = tid + step * 128;  // 1024 float2 pairs
      const int lr = idx2 >> 5, lk = idx2 & 31;
      const int gr = row0 + lr, gk = k0_s + lk;
      if (gr < M && gk < Ns) {
        const float va = sTile[idx2 * 2 + 0], vb = sTile[idx2 * 2 + 1];
        const ulong base = ulong(gr) * (ulong(Ns) * 4UL) + ulong(gk);
        const ulong offA = base + 0UL * ulong(Ns);
        const ulong offB = base + 2UL * ulong(Ns);
        C_rm[offA] = (p.beta == 0.0f) ? (p.alpha * va) : (p.alpha * va + p.beta * C_rm[offA]);
        C_rm[offB] = (p.beta == 0.0f) ? (p.alpha * vb) : (p.alpha * vb + p.beta * C_rm[offB]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    device float4* C4 = (device float4*)C_rm;
    const ulong vNs = ulong(Ns) >> 2;
    const int vk0 = k0_s >> 2;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int vidx = tid + step * 128;  // 256 spinor-quads (32 rows x 8 quads/row)
      const int lr = vidx >> 3, vlc = vidx & 7;
      const int gr = row0 + lr, vgk = vk0 + vlc;
      if (gr < M && (vgk << 2) < Ns) {
        const int b = lr * 64 + vlc * 8;
        const float4 va = float4(sTile[b+0], sTile[b+2], sTile[b+4], sTile[b+6]);
        const float4 vb = float4(sTile[b+1], sTile[b+3], sTile[b+5], sTile[b+7]);
        const ulong offA = ulong(gr) * (vNs * 4UL) + 1UL * vNs + ulong(vgk);
        const ulong offB = ulong(gr) * (vNs * 4UL) + 3UL * vNs + ulong(vgk);
        C4[offA] = (p.beta == 0.0f) ? (p.alpha * va) : (p.alpha * va + p.beta * C4[offA]);
        C4[offB] = (p.beta == 0.0f) ? (p.alpha * vb) : (p.alpha * vb + p.beta * C4[offB]);
      }
    }
  } else {
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int idx2 = tid + step * 128;  // 1024 float2 pairs
      const int lr = idx2 >> 5, lk = idx2 & 31;
      const int gr = row0 + lr, gk = k0_s + lk;
      if (gr < M && gk < Ns) {
        const float va = sTile[idx2 * 2 + 0], vb = sTile[idx2 * 2 + 1];
        const ulong base = ulong(gr) * (ulong(Ns) * 4UL) + ulong(gk);
        const ulong offA = base + 1UL * ulong(Ns);
        const ulong offB = base + 3UL * ulong(Ns);
        C_rm[offA] = (p.beta == 0.0f) ? (p.alpha * va) : (p.alpha * va + p.beta * C_rm[offA]);
        C_rm[offB] = (p.beta == 0.0f) ? (p.alpha * vb) : (p.alpha * vb + p.beta * C_rm[offB]);
      }
    }
  }
}

kernel void wb_spinor_gemm_bwd_dX_3m_rm_m4_fp16(
    device half* A_3m [[buffer(0)]],
    device half* B_3m [[buffer(1)]],
    device float* C_rm [[buffer(2)]],
    constant WbGemmParams& p [[buffer(3)]],  // M, N=2*N_s, K=2*K_s
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N2 = int(p.N), K2 = int(p.K);
  const int Ns = N2 >> 1;
  const int row0 = int(tgid.y) * WB_M4_FUSED_BM, col0 = int(tgid.x) * WB_M4_FUSED_BN;
  if (row0 >= M || col0 >= N2) return;
  const ulong sA = ulong(M) * ulong(K2), sB = ulong(K2) * ulong(N2);
  constexpr auto desc = matmul2d_descriptor(
      WB_M4_FUSED_BM, WB_M4_FUSED_BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_3m + ulong(comp) * sA, dextents<int32_t, 2>(K2, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B_3m + ulong(comp) * sB, dextents<int32_t, 2>(K2, N2));
    return t.slice(0, col0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto q  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  op.run(sA0, sB0, c0);
  { auto sA1 = mkA(1), sB1 = mkB(1); op.run(sA1, sB1, c1); }
  { auto sA2 = mkA(2), sB2 = mkB(2); op.run(sA2, sB2, q); }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < q.get_capacity(); ++i) if (q.is_valid_element(i)) {
    const float v2 = q[i]; c0[i] += v2; c1[i] += v2;
  }
  threadgroup float sTile[WB_M4_FUSED_BM * WB_M4_FUSED_BN];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sTile, dextents<int32_t, 2>(WB_M4_FUSED_BN, WB_M4_FUSED_BM));
  const int tid = int(sg_id) * 32 + int(lane);
  const int k0_s = col0 >> 1;
  const bool vec4_ok = ((Ns & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    device float4* C4 = (device float4*)C_rm;
    const ulong vNs = ulong(Ns) >> 2;
    const int vk0 = k0_s >> 2;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int vidx = tid + step * 128;  // 256 spinor-quads (32 rows x 8 quads/row)
      const int lr = vidx >> 3, vlc = vidx & 7;
      const int gr = row0 + lr, vgk = vk0 + vlc;
      if (gr < M && (vgk << 2) < Ns) {
        const int b = lr * 64 + vlc * 8;
        const float4 va = float4(sTile[b+0], sTile[b+2], sTile[b+4], sTile[b+6]);
        const float4 vb = float4(sTile[b+1], sTile[b+3], sTile[b+5], sTile[b+7]);
        const ulong offA = ulong(gr) * (vNs * 4UL) + 0UL * vNs + ulong(vgk);
        const ulong offB = ulong(gr) * (vNs * 4UL) + 2UL * vNs + ulong(vgk);
        C4[offA] = (p.beta == 0.0f) ? (p.alpha * va) : (p.alpha * va + p.beta * C4[offA]);
        C4[offB] = (p.beta == 0.0f) ? (p.alpha * vb) : (p.alpha * vb + p.beta * C4[offB]);
      }
    }
  } else {
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int idx2 = tid + step * 128;  // 1024 float2 pairs
      const int lr = idx2 >> 5, lk = idx2 & 31;
      const int gr = row0 + lr, gk = k0_s + lk;
      if (gr < M && gk < Ns) {
        const float va = sTile[idx2 * 2 + 0], vb = sTile[idx2 * 2 + 1];
        const ulong base = ulong(gr) * (ulong(Ns) * 4UL) + ulong(gk);
        const ulong offA = base + 0UL * ulong(Ns);
        const ulong offB = base + 2UL * ulong(Ns);
        C_rm[offA] = (p.beta == 0.0f) ? (p.alpha * va) : (p.alpha * va + p.beta * C_rm[offA]);
        C_rm[offB] = (p.beta == 0.0f) ? (p.alpha * vb) : (p.alpha * vb + p.beta * C_rm[offB]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    device float4* C4 = (device float4*)C_rm;
    const ulong vNs = ulong(Ns) >> 2;
    const int vk0 = k0_s >> 2;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int vidx = tid + step * 128;  // 256 spinor-quads (32 rows x 8 quads/row)
      const int lr = vidx >> 3, vlc = vidx & 7;
      const int gr = row0 + lr, vgk = vk0 + vlc;
      if (gr < M && (vgk << 2) < Ns) {
        const int b = lr * 64 + vlc * 8;
        const float4 va = float4(sTile[b+0], sTile[b+2], sTile[b+4], sTile[b+6]);
        const float4 vb = float4(sTile[b+1], sTile[b+3], sTile[b+5], sTile[b+7]);
        const ulong offA = ulong(gr) * (vNs * 4UL) + 1UL * vNs + ulong(vgk);
        const ulong offB = ulong(gr) * (vNs * 4UL) + 3UL * vNs + ulong(vgk);
        C4[offA] = (p.beta == 0.0f) ? (p.alpha * va) : (p.alpha * va + p.beta * C4[offA]);
        C4[offB] = (p.beta == 0.0f) ? (p.alpha * vb) : (p.alpha * vb + p.beta * C4[offB]);
      }
    }
  } else {
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int idx2 = tid + step * 128;  // 1024 float2 pairs
      const int lr = idx2 >> 5, lk = idx2 & 31;
      const int gr = row0 + lr, gk = k0_s + lk;
      if (gr < M && gk < Ns) {
        const float va = sTile[idx2 * 2 + 0], vb = sTile[idx2 * 2 + 1];
        const ulong base = ulong(gr) * (ulong(Ns) * 4UL) + ulong(gk);
        const ulong offA = base + 1UL * ulong(Ns);
        const ulong offB = base + 3UL * ulong(Ns);
        C_rm[offA] = (p.beta == 0.0f) ? (p.alpha * va) : (p.alpha * va + p.beta * C_rm[offA]);
        C_rm[offB] = (p.beta == 0.0f) ? (p.alpha * vb) : (p.alpha * vb + p.beta * C_rm[offB]);
      }
    }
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
  const bool vec4_ok = ((N & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 2UL) + 0UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 2UL) + 1UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  const bool vec4_ok = ((N & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 2UL) + 0UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 2UL) + 1UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  const bool vec4_ok = ((N & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 2UL) + 0UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 2UL) + 1UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  const bool vec4_ok = ((N & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 2UL) + 0UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 2UL) + 1UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
}

#endif  // __METAL_VERSION__ >= 400

// ============================================================================
// Phase 8 (v0.8): HERK / HERSQ / AOL / Fused Polar Express for `c` (d=2)
// ============================================================================

kernel void wb_polar_init_c_f32_f16(
    device const float* W [[buffer(0)]],
    device const float* sum_sq_buf [[buffer(1)]],
    device float* X_f [[buffer(2)]],
    device half* X_h [[buffer(3)]],
    constant WbPolarStepParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = 2UL * ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= total) return;
  const float fnorm = sqrt(2.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  X_h[gid] = half(v);
}

kernel void wb_polar_init_c_f32(
    device const float* W [[buffer(0)]],
    device const float* sum_sq_buf [[buffer(1)]],
    device float* X_f [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = 2UL * ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= total) return;
  const float fnorm = sqrt(2.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  X_f[gid] = W[gid] * inv_f;
}

kernel void wb_polar_aol_scales_c_f32(
    device const float* A0 [[buffer(0)]],
    device float* s_out [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint G = p.M;
  const uint row = tgid;
  if (row >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  const ulong row_base = ulong(row) * ulong(G);
  float acc = 0.0f;
  for (uint j = tid; j < G; j += 256u) {
    const ulong off = row_base + ulong(j);
    float n2 = 0.0f;
    { const float v = A0[0UL * strideA + off]; n2 += v * v; }
    { const float v = A0[1UL * strideA + off]; n2 += v * v; }
    acc += sqrt(n2);
  }
  threadgroup float sh[256];
  sh[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const float r_i = sh[0];
    s_out[row] = (r_i > 1e-12f) ? (rsqrt(r_i) / p.safety) : 0.0f;
  }
}

kernel void wb_polar_aol_apply_a_c_f32(
    device float* A_f [[buffer(0)]],
    device const float* s [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const ulong strideA = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  { const ulong off = 0UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; }
  { const ulong off = 1UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; }
}

kernel void wb_polar_aol_apply_x_c_f32(
    device float* X_f [[buffer(0)]],
    device const float* s [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0u) ? s[r] : s[c];
  const ulong strideX = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  { const ulong off = 0UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; }
  { const ulong off = 1UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; }
}

kernel void wb_polar_aol_apply_a_c_f32_f16(
    device float* A_f [[buffer(0)]],
    device half* A_h [[buffer(1)]],
    device const float* s [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const ulong strideA = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  { const ulong off = 0UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; A_h[off] = half(v); }
  { const ulong off = 1UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; A_h[off] = half(v); }
}

kernel void wb_polar_aol_apply_x_c_f32_f16(
    device float* X_f [[buffer(0)]],
    device half* X_h [[buffer(1)]],
    device const float* s [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0u) ? s[r] : s[c];
  const ulong strideX = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  { const ulong off = 0UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; X_h[off] = half(v); }
  { const ulong off = 1UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; X_h[off] = half(v); }
}

#if __METAL_VERSION__ >= 400

kernel void wb_herk_c_fp32(
    device float* X [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideX = ulong(G) * ulong(K);
  const ulong strideA = ulong(G) * ulong(G);
  if (p.tall == 0u) {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, row0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, col0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
      }
    }
  }
  } else {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(row0, 0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(col0, 0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
      }
    }
  }
  }
}

kernel void wb_hersq_c_fp32(
    device float* A [[buffer(0)]],
    device float* A2_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  if (has_neg) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A2_f[off_u] = v;
        A2_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A2_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_b_c_fp32(
    device float* A_f [[buffer(0)]],
    device float* B_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  auto tAf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
  auto cA = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  cA.load(tAf.slice(col0, row0));
  const float b_t = p.b_t, c_t = p.c_t;
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float a2 = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = b_t * cA[i] + c_t * a2;
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        B_f[off_u] = v;
        B_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        B_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_x_c_fp32(
    device float* B_f [[buffer(0)]],
    device float* X_fi [[buffer(1)]],
    device float* X_fo [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const ulong strideX = ulong(M) * ulong(N);
  const ulong strideB = ulong(K) * ulong(K);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  const bool is_tall = (p.tall != 0u);
  device float* L_buf = is_tall ? X_fi : B_f;
  device float* R_buf = is_tall ? B_f : X_fi;
  const ulong strideL = is_tall ? strideX : strideB;
  const ulong strideR = is_tall ? strideB : strideX;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(L_buf + ulong(comp) * strideL, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(R_buf + ulong(comp) * strideR, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  auto tXfo = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fo + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  const float a_t = p.a_t;
  auto cX = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (a_t != 0.0f) {
    auto tXfi = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fi + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
    cX.load(tXfi.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float bx = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (a_t == 0.0f) ? bx : (a_t * cX[i] + bx);
    }
  }
  c_pos.store(tXfo.slice(col0, row0));
}

kernel void wb_herk_c_m4_fp16(
    device half* X [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    device half* A_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideX = ulong(G) * ulong(K);
  const ulong strideA = ulong(G) * ulong(G);
  if (p.tall == 0u) {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, row0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, col0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
        A_h[off_u] = half(v);
        A_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
        A_h[off_d] = half(v);
      }
    }
  }
  } else {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(row0, 0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(col0, 0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
        A_h[off_u] = half(v);
        A_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
        A_h[off_d] = half(v);
      }
    }
  }
  }
}

kernel void wb_hersq_c_m4_fp16(
    device half* A [[buffer(0)]],
    device float* A2_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  if (has_neg) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A2_f[off_u] = v;
        A2_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A2_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_b_c_m4_fp16(
    device half* A_h [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    device half* B_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_h + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_h + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  auto tAf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
  auto cA = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  cA.load(tAf.slice(col0, row0));
  const float b_t = p.b_t, c_t = p.c_t;
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float a2 = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = b_t * cA[i] + c_t * a2;
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        B_h[off_u] = half(v);
        B_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        B_h[off_d] = half(v);
      }
    }
  }
}

kernel void wb_polar_x_c_m4_fp16(
    device half* B_h [[buffer(0)]],
    device half* X_hi [[buffer(1)]],
    device float* X_fi [[buffer(2)]],
    device float* X_fo [[buffer(3)]],
    device half* X_ho [[buffer(4)]],
    constant WbPolarStepParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const ulong strideX = ulong(M) * ulong(N);
  const ulong strideB = ulong(K) * ulong(K);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  const bool is_tall = (p.tall != 0u);
  device half* L_buf = is_tall ? X_hi : B_h;
  device half* R_buf = is_tall ? B_h : X_hi;
  const ulong strideL = is_tall ? strideX : strideB;
  const ulong strideR = is_tall ? strideB : strideX;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(L_buf + ulong(comp) * strideL, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(R_buf + ulong(comp) * strideR, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  auto tXfo = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fo + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  const float a_t = p.a_t;
  auto cX = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (a_t != 0.0f) {
    auto tXfi = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fi + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
    cX.load(tXfi.slice(col0, row0));
  }
  auto tXho = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X_ho + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  auto cXh = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), half>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float bx = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      const float v = (a_t == 0.0f) ? bx : (a_t * cX[i] + bx);
      c_pos[i] = v;
      cXh[i] = half(v);
    }
  }
  c_pos.store(tXfo.slice(col0, row0));
  cXh.store(tXho.slice(col0, row0));
}

#endif  // __METAL_VERSION__ >= 400

// ============================================================================
// Phase 12 (v0.12): Gram Newton-Schulz Kernels for `c` (d=2)
// ============================================================================

kernel void wb_polar_add_eye_c_f32(
    device const float* Z_f [[buffer(0)]],
    device float* Q_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const ulong strideG = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const ulong off = 0UL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; }
  { const ulong off = 1UL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; }
}

kernel void wb_polar_add_eye_c_f32_f16(
    device const float* Z_f [[buffer(0)]],
    device float* Q_f [[buffer(1)]],
    device half* Q_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const ulong strideG = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const ulong off = 0UL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; Q_h[off] = half(v); }
  { const ulong off = 1UL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; Q_h[off] = half(v); }
}

#if __METAL_VERSION__ >= 400

kernel void wb_polar_sym_mm_add_c_fp32(
    device float* P_in [[buffer(0)]],
    device float* Q_in [[buffer(1)]],
    device float* C_f [[buffer(2)]],
    device float* Out_f [[buffer(3)]],
    constant WbPolarStepParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(P_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Q_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  const float b_t = p.b_t, c_t = p.c_t;
  auto cC = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (b_t != 0.0f) {
    auto tCf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
    cC.load(tCf.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float pq = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (b_t == 0.0f) ? (c_t * pq) : (b_t * cC[i] + c_t * pq);
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        Out_f[off_u] = v;
        Out_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        Out_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_sym_mm_add_c_m4_fp16(
    device half* P_in [[buffer(0)]],
    device half* Q_in [[buffer(1)]],
    device float* C_f [[buffer(2)]],
    device float* Out_f [[buffer(3)]],
    device half* Out_h [[buffer(4)]],
    constant WbPolarStepParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(P_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  const float b_t = p.b_t, c_t = p.c_t;
  auto cC = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (b_t != 0.0f) {
    auto tCf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
    cC.load(tCf.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float pq = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (b_t == 0.0f) ? (c_t * pq) : (b_t * cC[i] + c_t * pq);
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        Out_f[off_u] = v;
        Out_f[off_l] = mv;
        Out_h[off_u] = half(v);
        Out_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        Out_f[off_d] = v;
        Out_h[off_d] = half(v);
      }
    }
  }
}

#endif  // __METAL_VERSION__ >= 400

#if __METAL_VERSION__ >= 400
constant half WB_NF4_LUT_c[16] = {
  half(-1.0h), half(-0.6961928h), half(-0.5250731h), half(-0.3949175h),
  half(-0.2844414h), half(-0.1847734h), half(-0.0910500h), half(0.0h),
  half(0.0795803h), half(0.1609302h), half(0.2461123h), half(0.3379152h),
  half(0.4407098h), half(0.5626170h), half(0.7229568h), half(1.0h)
};

// Phase 9 (v0.9): Metal 4 In-Register NF4_G32 Tile-Unpack Algebraic GEMM (`c`, 0 B dequant buffer)
// W_qs: [d, N, (K_pad/32)*16] uchar (split-half nibble); W_scales: [d, N, K_pad/32] half
kernel void wb_gemm_fwd_nf4_c_m4_fp16(
    device half* A [[buffer(0)]],
    device const uchar* W_qs [[buffer(1)]],
    device const half* W_scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant WbSubbyteGemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), K_pad = int(p.K_pad);
  const int plane_out = int(tgid.z);
  if (plane_out >= 2) return;
  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const int ng = K_pad >> 5;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideC = ulong(M) * ulong(N);
  const ulong strideQ = ulong(N) * ulong(ng) * 16UL;
  const ulong strideS = ulong(N) * ulong(ng);
  const int tid = int(sg_id) * 32 + int(lane);
  const int rn = tid >> 1, hk = tid & 1;

  threadgroup half sA[64 * 32];
  threadgroup half sB[64 * 32];  // transposed [N_tile=64, K_tile=32] unpacked in registers!
  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sA, dextents<int32_t, 2>(32, 64));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(32, 64));
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  bool has_neg = false;

  auto run_nf4_pair = [&](int a_pl, int b_pl, bool is_neg, bool first_in_acc) {
    device const half* Ap = A + ulong(a_pl) * strideA;
    device const uchar* Qp = W_qs + ulong(b_pl) * strideQ;
    device const half* Sp = W_scales + ulong(b_pl) * strideS;
    for (int g = 0; g < ng; ++g) {
      const int k0 = g << 5;
      // Load 64x32 A tile (16 halves per thread)
      const int gm = row0 + rn;
      const int k_base = hk << 4;
      if (gm < M) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) {
          const int gk = k0 + k_base + j;
          sA[rn * 32 + k_base + j] = (gk < K) ? Ap[ulong(gm) * ulong(K) + ulong(gk)] : half(0.0h);
        }
      } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) sA[rn * 32 + k_base + j] = half(0.0h);
      }
      // Unpack 64x32 NF4_G32 W tile in registers -> sB[64, 32] (8 bytes = 16 weights/thread)
      const int gn = col0 + rn;
      if (gn < N) {
        const half sc = Sp[ulong(gn) * ulong(ng) + ulong(g)];
        device const uchar* qg = Qp + (ulong(gn) * ulong(ng) + ulong(g)) * 16UL + ulong(hk * 8);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
          const uchar b = qg[j];
          const int idx_lo = hk * 8 + j;
          const int idx_hi = 16 + idx_lo;
          sB[rn * 32 + idx_lo] = (k0 + idx_lo < K) ? (WB_NF4_LUT_c[b & 0x0Fu] * sc) : half(0.0h);
          sB[rn * 32 + idx_hi] = (k0 + idx_hi < K) ? (WB_NF4_LUT_c[b >> 4] * sc) : half(0.0h);
        }
      } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
          sB[rn * 32 + hk * 8 + j] = half(0.0h);
          sB[rn * 32 + 16 + hk * 8 + j] = half(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!is_neg) {
        if (first_in_acc && g == 0) op_mul.run(tA, tB, c_pos);
        else                        op_acc.run(tA, tB, c_pos);
      } else {
        if (first_in_acc && g == 0) op_mul.run(tA, tB, c_neg);
        else                        op_acc.run(tA, tB, c_neg);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  };

  switch (plane_out) {
    case 0: {
      run_nf4_pair(0, 0, false, true);
      has_neg = true;
      run_nf4_pair(1, 1, true, true);
      break;
    }
    case 1: {
      run_nf4_pair(0, 1, false, true);
      run_nf4_pair(1, 0, false, false);
      break;
    }
  }
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);
  if (p.beta == 0.0f) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] = p.alpha * (has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i]);
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] = p.alpha * (has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i]) + p.beta * c_old[i];
  }
  c_pos.store(sC);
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
  const bool vec4_ok = ((N & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 0UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 1UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c2.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 2UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c3.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 3UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  const bool vec4_ok = ((N & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 0UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 1UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c2.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 2UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c3.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 3UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  const bool vec4_ok = ((N & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 0UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 1UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c2.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 2UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c3.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 3UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  const bool vec4_ok = ((N & 3) == 0);
  c0.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 0UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c1.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 1UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c2.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 2UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  c3.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (vec4_ok) {
    threadgroup const float4* sTile4 = (threadgroup const float4*)sTile;
    device float4* C4 = (device float4*)C;
    const ulong vN = ulong(N) >> 2;
    const int vcol0 = col0 >> 2;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int vidx = tid + step * 128;
      const int lr = vidx >> 4, vlc = vidx & 15;
      const int gr = row0 + lr, vgc = vcol0 + vlc;
      if (gr < M && (vgc << 2) < N) {
        const ulong voff = ulong(gr) * (vN * 4UL) + 3UL * vN + ulong(vgc);
        const float4 v = sTile4[vidx];
        C4[voff] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * C4[voff]);
      }
    }
  } else {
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
}

#endif  // __METAL_VERSION__ >= 400

// ============================================================================
// Phase 8 (v0.8): HERK / HERSQ / AOL / Fused Polar Express for `h` (d=4)
// ============================================================================

kernel void wb_polar_init_h_f32_f16(
    device const float* W [[buffer(0)]],
    device const float* sum_sq_buf [[buffer(1)]],
    device float* X_f [[buffer(2)]],
    device half* X_h [[buffer(3)]],
    constant WbPolarStepParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = 4UL * ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= total) return;
  const float fnorm = sqrt(4.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  X_h[gid] = half(v);
}

kernel void wb_polar_init_h_f32(
    device const float* W [[buffer(0)]],
    device const float* sum_sq_buf [[buffer(1)]],
    device float* X_f [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = 4UL * ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= total) return;
  const float fnorm = sqrt(4.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  X_f[gid] = W[gid] * inv_f;
}

kernel void wb_polar_aol_scales_h_f32(
    device const float* A0 [[buffer(0)]],
    device float* s_out [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint G = p.M;
  const uint row = tgid;
  if (row >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  const ulong row_base = ulong(row) * ulong(G);
  float acc = 0.0f;
  for (uint j = tid; j < G; j += 256u) {
    const ulong off = row_base + ulong(j);
    float n2 = 0.0f;
    { const float v = A0[0UL * strideA + off]; n2 += v * v; }
    { const float v = A0[1UL * strideA + off]; n2 += v * v; }
    { const float v = A0[2UL * strideA + off]; n2 += v * v; }
    { const float v = A0[3UL * strideA + off]; n2 += v * v; }
    acc += sqrt(n2);
  }
  threadgroup float sh[256];
  sh[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const float r_i = sh[0];
    s_out[row] = (r_i > 1e-12f) ? (rsqrt(r_i) / p.safety) : 0.0f;
  }
}

kernel void wb_polar_aol_apply_a_h_f32(
    device float* A_f [[buffer(0)]],
    device const float* s [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const ulong strideA = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  { const ulong off = 0UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; }
  { const ulong off = 1UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; }
  { const ulong off = 2UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; }
  { const ulong off = 3UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; }
}

kernel void wb_polar_aol_apply_x_h_f32(
    device float* X_f [[buffer(0)]],
    device const float* s [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0u) ? s[r] : s[c];
  const ulong strideX = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  { const ulong off = 0UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; }
  { const ulong off = 1UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; }
  { const ulong off = 2UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; }
  { const ulong off = 3UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; }
}

kernel void wb_polar_aol_apply_a_h_f32_f16(
    device float* A_f [[buffer(0)]],
    device half* A_h [[buffer(1)]],
    device const float* s [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const ulong strideA = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  { const ulong off = 0UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; A_h[off] = half(v); }
  { const ulong off = 1UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; A_h[off] = half(v); }
  { const ulong off = 2UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; A_h[off] = half(v); }
  { const ulong off = 3UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; A_h[off] = half(v); }
}

kernel void wb_polar_aol_apply_x_h_f32_f16(
    device float* X_f [[buffer(0)]],
    device half* X_h [[buffer(1)]],
    device const float* s [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0u) ? s[r] : s[c];
  const ulong strideX = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  { const ulong off = 0UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; X_h[off] = half(v); }
  { const ulong off = 1UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; X_h[off] = half(v); }
  { const ulong off = 2UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; X_h[off] = half(v); }
  { const ulong off = 3UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; X_h[off] = half(v); }
}

#if __METAL_VERSION__ >= 400

kernel void wb_herk_h_fp32(
    device float* X [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideX = ulong(G) * ulong(K);
  const ulong strideA = ulong(G) * ulong(G);
  if (p.tall == 0u) {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, row0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, col0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
      }
    }
  }
  } else {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(row0, 0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(col0, 0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
      }
    }
  }
  }
}

kernel void wb_hersq_h_fp32(
    device float* A [[buffer(0)]],
    device float* A2_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  if (has_neg) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A2_f[off_u] = v;
        A2_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A2_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_b_h_fp32(
    device float* A_f [[buffer(0)]],
    device float* B_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  auto tAf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
  auto cA = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  cA.load(tAf.slice(col0, row0));
  const float b_t = p.b_t, c_t = p.c_t;
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float a2 = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = b_t * cA[i] + c_t * a2;
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        B_f[off_u] = v;
        B_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        B_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_x_h_fp32(
    device float* B_f [[buffer(0)]],
    device float* X_fi [[buffer(1)]],
    device float* X_fo [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const ulong strideX = ulong(M) * ulong(N);
  const ulong strideB = ulong(K) * ulong(K);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  const bool is_tall = (p.tall != 0u);
  device float* L_buf = is_tall ? X_fi : B_f;
  device float* R_buf = is_tall ? B_f : X_fi;
  const ulong strideL = is_tall ? strideX : strideB;
  const ulong strideR = is_tall ? strideB : strideX;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(L_buf + ulong(comp) * strideL, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(R_buf + ulong(comp) * strideR, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  auto tXfo = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fo + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  const float a_t = p.a_t;
  auto cX = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (a_t != 0.0f) {
    auto tXfi = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fi + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
    cX.load(tXfi.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float bx = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (a_t == 0.0f) ? bx : (a_t * cX[i] + bx);
    }
  }
  c_pos.store(tXfo.slice(col0, row0));
}

kernel void wb_herk_h_m4_fp16(
    device half* X [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    device half* A_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideX = ulong(G) * ulong(K);
  const ulong strideA = ulong(G) * ulong(G);
  if (p.tall == 0u) {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, row0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, col0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
        A_h[off_u] = half(v);
        A_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
        A_h[off_d] = half(v);
      }
    }
  }
  } else {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(row0, 0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(col0, 0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
        A_h[off_u] = half(v);
        A_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
        A_h[off_d] = half(v);
      }
    }
  }
  }
}

kernel void wb_hersq_h_m4_fp16(
    device half* A [[buffer(0)]],
    device float* A2_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  if (has_neg) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A2_f[off_u] = v;
        A2_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A2_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_b_h_m4_fp16(
    device half* A_h [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    device half* B_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_h + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_h + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  auto tAf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
  auto cA = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  cA.load(tAf.slice(col0, row0));
  const float b_t = p.b_t, c_t = p.c_t;
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float a2 = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = b_t * cA[i] + c_t * a2;
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        B_h[off_u] = half(v);
        B_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        B_h[off_d] = half(v);
      }
    }
  }
}

kernel void wb_polar_x_h_m4_fp16(
    device half* B_h [[buffer(0)]],
    device half* X_hi [[buffer(1)]],
    device float* X_fi [[buffer(2)]],
    device float* X_fo [[buffer(3)]],
    device half* X_ho [[buffer(4)]],
    constant WbPolarStepParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const ulong strideX = ulong(M) * ulong(N);
  const ulong strideB = ulong(K) * ulong(K);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  const bool is_tall = (p.tall != 0u);
  device half* L_buf = is_tall ? X_hi : B_h;
  device half* R_buf = is_tall ? B_h : X_hi;
  const ulong strideL = is_tall ? strideX : strideB;
  const ulong strideR = is_tall ? strideB : strideX;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(L_buf + ulong(comp) * strideL, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(R_buf + ulong(comp) * strideR, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  auto tXfo = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fo + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  const float a_t = p.a_t;
  auto cX = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (a_t != 0.0f) {
    auto tXfi = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fi + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
    cX.load(tXfi.slice(col0, row0));
  }
  auto tXho = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X_ho + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  auto cXh = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), half>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float bx = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      const float v = (a_t == 0.0f) ? bx : (a_t * cX[i] + bx);
      c_pos[i] = v;
      cXh[i] = half(v);
    }
  }
  c_pos.store(tXfo.slice(col0, row0));
  cXh.store(tXho.slice(col0, row0));
}

#endif  // __METAL_VERSION__ >= 400

// ============================================================================
// Phase 12 (v0.12): Gram Newton-Schulz Kernels for `h` (d=4)
// ============================================================================

kernel void wb_polar_add_eye_h_f32(
    device const float* Z_f [[buffer(0)]],
    device float* Q_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const ulong strideG = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const ulong off = 0UL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; }
  { const ulong off = 1UL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; }
  { const ulong off = 2UL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; }
  { const ulong off = 3UL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; }
}

kernel void wb_polar_add_eye_h_f32_f16(
    device const float* Z_f [[buffer(0)]],
    device float* Q_f [[buffer(1)]],
    device half* Q_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const ulong strideG = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const ulong off = 0UL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; Q_h[off] = half(v); }
  { const ulong off = 1UL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; Q_h[off] = half(v); }
  { const ulong off = 2UL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; Q_h[off] = half(v); }
  { const ulong off = 3UL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; Q_h[off] = half(v); }
}

#if __METAL_VERSION__ >= 400

kernel void wb_polar_sym_mm_add_h_fp32(
    device float* P_in [[buffer(0)]],
    device float* Q_in [[buffer(1)]],
    device float* C_f [[buffer(2)]],
    device float* Out_f [[buffer(3)]],
    constant WbPolarStepParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(P_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Q_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  const float b_t = p.b_t, c_t = p.c_t;
  auto cC = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (b_t != 0.0f) {
    auto tCf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
    cC.load(tCf.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float pq = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (b_t == 0.0f) ? (c_t * pq) : (b_t * cC[i] + c_t * pq);
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        Out_f[off_u] = v;
        Out_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        Out_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_sym_mm_add_h_m4_fp16(
    device half* P_in [[buffer(0)]],
    device half* Q_in [[buffer(1)]],
    device float* C_f [[buffer(2)]],
    device float* Out_f [[buffer(3)]],
    device half* Out_h [[buffer(4)]],
    constant WbPolarStepParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(P_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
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
  const float b_t = p.b_t, c_t = p.c_t;
  auto cC = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (b_t != 0.0f) {
    auto tCf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
    cC.load(tCf.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float pq = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (b_t == 0.0f) ? (c_t * pq) : (b_t * cC[i] + c_t * pq);
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        Out_f[off_u] = v;
        Out_f[off_l] = mv;
        Out_h[off_u] = half(v);
        Out_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        Out_f[off_d] = v;
        Out_h[off_d] = half(v);
      }
    }
  }
}

#endif  // __METAL_VERSION__ >= 400

#if __METAL_VERSION__ >= 400
constant half WB_NF4_LUT_h[16] = {
  half(-1.0h), half(-0.6961928h), half(-0.5250731h), half(-0.3949175h),
  half(-0.2844414h), half(-0.1847734h), half(-0.0910500h), half(0.0h),
  half(0.0795803h), half(0.1609302h), half(0.2461123h), half(0.3379152h),
  half(0.4407098h), half(0.5626170h), half(0.7229568h), half(1.0h)
};

// Phase 9 (v0.9): Metal 4 In-Register NF4_G32 Tile-Unpack Algebraic GEMM (`h`, 0 B dequant buffer)
// W_qs: [d, N, (K_pad/32)*16] uchar (split-half nibble); W_scales: [d, N, K_pad/32] half
kernel void wb_gemm_fwd_nf4_h_m4_fp16(
    device half* A [[buffer(0)]],
    device const uchar* W_qs [[buffer(1)]],
    device const half* W_scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant WbSubbyteGemmParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), K_pad = int(p.K_pad);
  const int plane_out = int(tgid.z);
  if (plane_out >= 4) return;
  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const int ng = K_pad >> 5;
  const ulong strideA = ulong(M) * ulong(K);
  const ulong strideC = ulong(M) * ulong(N);
  const ulong strideQ = ulong(N) * ulong(ng) * 16UL;
  const ulong strideS = ulong(N) * ulong(ng);
  const int tid = int(sg_id) * 32 + int(lane);
  const int rn = tid >> 1, hk = tid & 1;

  threadgroup half sA[64 * 32];
  threadgroup half sB[64 * 32];  // transposed [N_tile=64, K_tile=32] unpacked in registers!
  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sA, dextents<int32_t, 2>(32, 64));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sB, dextents<int32_t, 2>(32, 64));
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  bool has_neg = false;

  auto run_nf4_pair = [&](int a_pl, int b_pl, bool is_neg, bool first_in_acc) {
    device const half* Ap = A + ulong(a_pl) * strideA;
    device const uchar* Qp = W_qs + ulong(b_pl) * strideQ;
    device const half* Sp = W_scales + ulong(b_pl) * strideS;
    for (int g = 0; g < ng; ++g) {
      const int k0 = g << 5;
      // Load 64x32 A tile (16 halves per thread)
      const int gm = row0 + rn;
      const int k_base = hk << 4;
      if (gm < M) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) {
          const int gk = k0 + k_base + j;
          sA[rn * 32 + k_base + j] = (gk < K) ? Ap[ulong(gm) * ulong(K) + ulong(gk)] : half(0.0h);
        }
      } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; ++j) sA[rn * 32 + k_base + j] = half(0.0h);
      }
      // Unpack 64x32 NF4_G32 W tile in registers -> sB[64, 32] (8 bytes = 16 weights/thread)
      const int gn = col0 + rn;
      if (gn < N) {
        const half sc = Sp[ulong(gn) * ulong(ng) + ulong(g)];
        device const uchar* qg = Qp + (ulong(gn) * ulong(ng) + ulong(g)) * 16UL + ulong(hk * 8);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
          const uchar b = qg[j];
          const int idx_lo = hk * 8 + j;
          const int idx_hi = 16 + idx_lo;
          sB[rn * 32 + idx_lo] = (k0 + idx_lo < K) ? (WB_NF4_LUT_h[b & 0x0Fu] * sc) : half(0.0h);
          sB[rn * 32 + idx_hi] = (k0 + idx_hi < K) ? (WB_NF4_LUT_h[b >> 4] * sc) : half(0.0h);
        }
      } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
          sB[rn * 32 + hk * 8 + j] = half(0.0h);
          sB[rn * 32 + 16 + hk * 8 + j] = half(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!is_neg) {
        if (first_in_acc && g == 0) op_mul.run(tA, tB, c_pos);
        else                        op_acc.run(tA, tB, c_pos);
      } else {
        if (first_in_acc && g == 0) op_mul.run(tA, tB, c_neg);
        else                        op_acc.run(tA, tB, c_neg);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  };

  switch (plane_out) {
    case 0: {
      run_nf4_pair(0, 0, false, true);
      has_neg = true;
      run_nf4_pair(1, 1, true, true);
      run_nf4_pair(2, 2, true, false);
      run_nf4_pair(3, 3, true, false);
      break;
    }
    case 1: {
      run_nf4_pair(0, 1, false, true);
      run_nf4_pair(1, 0, false, false);
      run_nf4_pair(2, 3, false, false);
      has_neg = true;
      run_nf4_pair(3, 2, true, true);
      break;
    }
    case 2: {
      run_nf4_pair(0, 2, false, true);
      run_nf4_pair(2, 0, false, false);
      run_nf4_pair(3, 1, false, false);
      has_neg = true;
      run_nf4_pair(1, 3, true, true);
      break;
    }
    case 3: {
      run_nf4_pair(0, 3, false, true);
      run_nf4_pair(1, 2, false, false);
      run_nf4_pair(3, 0, false, false);
      has_neg = true;
      run_nf4_pair(2, 1, true, true);
      break;
    }
  }
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C + ulong(plane_out) * strideC, dextents<int32_t, 2>(N, M));
  auto sC = tC.slice(col0, row0);
  if (p.beta == 0.0f) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] = p.alpha * (has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i]);
  } else {
    auto c_old = op_mul.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    c_old.load(sC);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] = p.alpha * (has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i]) + p.beta * c_old[i];
  }
  c_pos.store(sC);
}
#endif  // __METAL_VERSION__ >= 400


// ============================================================================
// Phase 11 (v0.11): In-Pack NF4_G32 & NF3_G16 STE Fake-Quant QAT in QuatH 8M Pack
//   - qat_mode == 0 (WB_QAT_OFF):     bit-identical to v0.10 wb_soa_to_minmul_V_h_*
//   - qat_mode == 1 (WB_QAT_NF4_G32): bit-exact match to v0.9 CPU wb_quantize_nf4_h
//   - qat_mode == 2 (WB_QAT_NF3_G16): bit-exact match to v0.9 CPU wb_quantize_nf3_h
//   - 0 extra kernel dispatches, 0 extra global DRAM passes!
// ============================================================================
inline float wb_v11_round_f16_scale(float f) {
  const uint u = as_type<uint>(f);
  const uint sign = (u >> 16) & 0x8000u;
  const int exp = int((u >> 23) & 0xFFu) - 127;
  uint mant = u & 0x7FFFFFu;
  uint h = 0u;
  if (exp == 128) {
    h = sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u);
  } else if (exp > 15) {
    h = sign | 0x7BFFu;
  } else if (exp < -14) {
    if (exp < -24) {
      h = sign;
    } else {
      mant |= 0x800000u;
      const uint sh = uint(-14 - exp + 13);
      const uint hm = (mant + (1u << (sh - 1u))) >> sh;
      h = sign | (hm & 0x3FFu);
    }
  } else {
    const uint he = uint(exp + 15) << 10;
    const uint hm = (mant + 0x1000u) >> 13;
    h = (hm >= 0x400u) ? (sign | (he + 0x400u)) : (sign | he | hm);
  }
  const uint hs = (h & 0x8000u) << 16;
  const uint hexp = (h >> 10) & 0x1Fu;
  const uint hmant = h & 0x3FFu;
  uint out_u = 0u;
  if (hexp == 0u) {
    if (hmant == 0u) {
      out_u = hs;
    } else {
      uint m = hmant;
      int e = -14;
      while ((m & 0x400u) == 0u) { m <<= 1; --e; }
      m &= 0x3FFu;
      out_u = hs | (uint(e + 127) << 23) | (m << 13);
    }
  } else if (hexp == 31u) {
    out_u = hs | 0x7F800000u | (hmant << 13);
  } else {
    out_u = hs | ((hexp + 112u) << 23) | (hmant << 13);
  }
  return as_type<float>(out_u);
}

constant float kWbV11NF4Cb[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
     0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
     0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};

constant float kWbV11NF3Cb[8] = {
    -1.0f, -0.6245087f, -0.3513123f, -0.1138941f,
     0.1138941f, 0.3513123f, 0.6245087f, 1.0f};

// Mathematically exact IEEE-754 RNE positive division immune to Metal fastMathEnabled=YES!
// Markstein 2-FMA puts q within <=1 ULP; exact Sterbenz residual precise::fma(-cand, b, a)
// selects the exact IEEE-754 RNE quotient across 100% of positive normal FP32 inputs (0 ULP!).
inline float wb_v11_ieee_div(float a, float b) {
  if (a == 0.0f) return 0.0f;
  float y = fast::divide(1.0f, b);
  y = precise::fma(precise::fma(-b, y, 1.0f), y, y);
  float q = a * y;
  q = precise::fma(precise::fma(-q, b, a), y, q);
  const uint uq = as_type<uint>(q);
  const float q_lo = as_type<float>(uq - 1u);
  const float q_hi = as_type<float>(uq + 1u);
  const float e_mid = fabs(precise::fma(-q,    b, a));
  const float e_lo  = fabs(precise::fma(-q_lo, b, a));
  const float e_hi  = fabs(precise::fma(-q_hi, b, a));
  float best_q = q;
  float best_e = e_mid;
  if (e_lo < best_e || (e_lo == best_e && ((uq - 1u) & 1u) == 0u)) { best_q = q_lo; best_e = e_lo; }
  if (e_hi < best_e || (e_hi == best_e && ((uq + 1u) & 1u) == 0u)) { best_q = q_hi; }
  return best_q;
}

inline float wb_v11_fake_quant_nf4(float w, float sc, float inv_sc) {
  if (sc <= 0.0f) return 0.0f;
  // precise::fma(..., 0.0f) prevents Metal fastMath FP-contract from fusing (w * inv_sc - cb[i])!
  const float v = precise::fma(w, inv_sc, 0.0f);
  uint best = 7u;
  float best_d = fabs(v);
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 16u; ++i) {
    const float d = fabs(v - kWbV11NF4Cb[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return sc * kWbV11NF4Cb[best];
}

inline float wb_v11_fake_quant_nf3(float w, float gsc, float inv_gsc) {
  if (gsc <= 0.0f) return 0.0f;
  const float v = precise::fma(w, inv_gsc, 0.0f);
  uint best = 0u;
  float best_d = fabs(v - kWbV11NF3Cb[0]);
  #pragma clang loop unroll(full)
  for (uint i = 1u; i < 8u; ++i) {
    const float d = fabs(v - kWbV11NF3Cb[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return gsc * kWbV11NF3Cb[best];
}

kernel void wb_wbpack_h_8m_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbQatPackParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]]) {
  const uint Ka = p.Ka, Na = p.Na;
  const uint n = tgid.x * 32u + tid.x;
  const ulong stride = ulong(Ka) * ulong(Na);
  if (p.qat_mode == WB_QAT_OFF) {
    if (n >= Na) return;
    const uint k0 = tgid.y * 32u;
    const uint k1 = min(k0 + 32u, Ka);
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      const float s0 = src[0UL * stride + pos];
      const float s1 = src[1UL * stride + pos];
      const float s2 = src[2UL * stride + pos];
      const float s3 = src[3UL * stride + pos];
      dst[0UL * stride + pos] = s0 + s1;
      dst[1UL * stride + pos] = s2 - s3;
      dst[2UL * stride + pos] = s2 + s3;
      dst[3UL * stride + pos] = -s0 + s1;
      dst[4UL * stride + pos] = s1 + s2;
      dst[5UL * stride + pos] = s1 - s2;
      dst[6UL * stride + pos] = s0 - s3;
      dst[7UL * stride + pos] = s0 + s3;
    }
    return;
  }
  if (p.qat_mode == WB_QAT_NF4_G32) {
    if (n >= Na) return;
    const uint k0 = tgid.y * 32u;
    const uint k1 = min(k0 + 32u, Ka);
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      am0 = max(am0, fabs(src[0UL * stride + pos]));
      am1 = max(am1, fabs(src[1UL * stride + pos]));
      am2 = max(am2, fabs(src[2UL * stride + pos]));
      am3 = max(am3, fabs(src[3UL * stride + pos]));
    }
    const float sc0 = wb_v11_round_f16_scale(am0), inv0 = (sc0 > 0.0f) ? wb_v11_ieee_div(1.0f, sc0) : 0.0f;
    const float sc1 = wb_v11_round_f16_scale(am1), inv1 = (sc1 > 0.0f) ? wb_v11_ieee_div(1.0f, sc1) : 0.0f;
    const float sc2 = wb_v11_round_f16_scale(am2), inv2 = (sc2 > 0.0f) ? wb_v11_ieee_div(1.0f, sc2) : 0.0f;
    const float sc3 = wb_v11_round_f16_scale(am3), inv3 = (sc3 > 0.0f) ? wb_v11_ieee_div(1.0f, sc3) : 0.0f;
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      const float s0 = wb_v11_fake_quant_nf4(src[0UL * stride + pos], sc0, inv0);
      const float s1 = wb_v11_fake_quant_nf4(src[1UL * stride + pos], sc1, inv1);
      const float s2 = wb_v11_fake_quant_nf4(src[2UL * stride + pos], sc2, inv2);
      const float s3 = wb_v11_fake_quant_nf4(src[3UL * stride + pos], sc3, inv3);
      dst[0UL * stride + pos] = s0 + s1;
      dst[1UL * stride + pos] = s2 - s3;
      dst[2UL * stride + pos] = s2 + s3;
      dst[3UL * stride + pos] = -s0 + s1;
      dst[4UL * stride + pos] = s1 + s2;
      dst[5UL * stride + pos] = s1 - s2;
      dst[6UL * stride + pos] = s0 - s3;
      dst[7UL * stride + pos] = s0 + s3;
    }
    return;
  }
  // WB_QAT_NF3_G16: 4 threads along tid.y cooperate on full-col FP16 macro scale,
  // then each processes strided g=16 groups with exact u8 sub-scales (0 extra passes!)
  threadgroup float sh_max[4][4][32];  // [plane][ty][lane]
  float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;
  if (n < Na) {
    for (uint k = tid.y; k < Ka; k += 4u) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      rm0 = max(rm0, fabs(src[0UL * stride + pos]));
      rm1 = max(rm1, fabs(src[1UL * stride + pos]));
      rm2 = max(rm2, fabs(src[2UL * stride + pos]));
      rm3 = max(rm3, fabs(src[3UL * stride + pos]));
    }
  }
  sh_max[0][tid.y][tid.x] = rm0;
  sh_max[1][tid.y][tid.x] = rm1;
  sh_max[2][tid.y][tid.x] = rm2;
  sh_max[3][tid.y][tid.x] = rm3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (n >= Na) return;
  const float msc0 = wb_v11_round_f16_scale(max(max(sh_max[0][0][tid.x], sh_max[0][1][tid.x]), max(sh_max[0][2][tid.x], sh_max[0][3][tid.x])));
  const float msc1 = wb_v11_round_f16_scale(max(max(sh_max[1][0][tid.x], sh_max[1][1][tid.x]), max(sh_max[1][2][tid.x], sh_max[1][3][tid.x])));
  const float msc2 = wb_v11_round_f16_scale(max(max(sh_max[2][0][tid.x], sh_max[2][1][tid.x]), max(sh_max[2][2][tid.x], sh_max[2][3][tid.x])));
  const float msc3 = wb_v11_round_f16_scale(max(max(sh_max[3][0][tid.x], sh_max[3][1][tid.x]), max(sh_max[3][2][tid.x], sh_max[3][3][tid.x])));
  const float c255 = float(255u + (p.flags & 1u));
  const uint n_groups = (Ka + 15u) / 16u;
  for (uint g = tid.y; g < n_groups; g += 4u) {
    const uint k0 = g * 16u;
    const uint k1 = min(k0 + 16u, Ka);
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      am0 = max(am0, fabs(src[0UL * stride + pos]));
      am1 = max(am1, fabs(src[1UL * stride + pos]));
      am2 = max(am2, fabs(src[2UL * stride + pos]));
      am3 = max(am3, fabs(src[3UL * stride + pos]));
    }
    const float r0 = (msc0 > 0.0f) ? (wb_v11_ieee_div(am0, msc0) * 255.0f) : 0.0f;
    const float r1 = (msc1 > 0.0f) ? (wb_v11_ieee_div(am1, msc1) * 255.0f) : 0.0f;
    const float r2 = (msc2 > 0.0f) ? (wb_v11_ieee_div(am2, msc2) * 255.0f) : 0.0f;
    const float r3 = (msc3 > 0.0f) ? (wb_v11_ieee_div(am3, msc3) * 255.0f) : 0.0f;
    const float gs0 = (msc0 > 0.0f) ? (msc0 * wb_v11_ieee_div(float(clamp(int(rint(r0)), 0, 255)), c255)) : 0.0f;
    const float gs1 = (msc1 > 0.0f) ? (msc1 * wb_v11_ieee_div(float(clamp(int(rint(r1)), 0, 255)), c255)) : 0.0f;
    const float gs2 = (msc2 > 0.0f) ? (msc2 * wb_v11_ieee_div(float(clamp(int(rint(r2)), 0, 255)), c255)) : 0.0f;
    const float gs3 = (msc3 > 0.0f) ? (msc3 * wb_v11_ieee_div(float(clamp(int(rint(r3)), 0, 255)), c255)) : 0.0f;
    const float ig0 = (gs0 > 0.0f) ? wb_v11_ieee_div(1.0f, gs0) : 0.0f;
    const float ig1 = (gs1 > 0.0f) ? wb_v11_ieee_div(1.0f, gs1) : 0.0f;
    const float ig2 = (gs2 > 0.0f) ? wb_v11_ieee_div(1.0f, gs2) : 0.0f;
    const float ig3 = (gs3 > 0.0f) ? wb_v11_ieee_div(1.0f, gs3) : 0.0f;
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      const float s0 = wb_v11_fake_quant_nf3(src[0UL * stride + pos], gs0, ig0);
      const float s1 = wb_v11_fake_quant_nf3(src[1UL * stride + pos], gs1, ig1);
      const float s2 = wb_v11_fake_quant_nf3(src[2UL * stride + pos], gs2, ig2);
      const float s3 = wb_v11_fake_quant_nf3(src[3UL * stride + pos], gs3, ig3);
      dst[0UL * stride + pos] = s0 + s1;
      dst[1UL * stride + pos] = s2 - s3;
      dst[2UL * stride + pos] = s2 + s3;
      dst[3UL * stride + pos] = -s0 + s1;
      dst[4UL * stride + pos] = s1 + s2;
      dst[5UL * stride + pos] = s1 - s2;
      dst[6UL * stride + pos] = s0 - s3;
      dst[7UL * stride + pos] = s0 + s3;
    }
  }
}

kernel void wb_wbpack_h_8m_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbQatPackParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]]) {
  const uint Ka = p.Ka, Na = p.Na;
  const uint n = tgid.x * 32u + tid.x;
  const ulong stride = ulong(Ka) * ulong(Na);
  if (p.qat_mode == WB_QAT_OFF) {
    if (n >= Na) return;
    const uint k0 = tgid.y * 32u;
    const uint k1 = min(k0 + 32u, Ka);
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      const float s0 = src[0UL * stride + pos];
      const float s1 = src[1UL * stride + pos];
      const float s2 = src[2UL * stride + pos];
      const float s3 = src[3UL * stride + pos];
      dst[0UL * stride + pos] = half(s0 + s1);
      dst[1UL * stride + pos] = half(s2 - s3);
      dst[2UL * stride + pos] = half(s2 + s3);
      dst[3UL * stride + pos] = half(-s0 + s1);
      dst[4UL * stride + pos] = half(s1 + s2);
      dst[5UL * stride + pos] = half(s1 - s2);
      dst[6UL * stride + pos] = half(s0 - s3);
      dst[7UL * stride + pos] = half(s0 + s3);
    }
    return;
  }
  if (p.qat_mode == WB_QAT_NF4_G32) {
    if (n >= Na) return;
    const uint k0 = tgid.y * 32u;
    const uint k1 = min(k0 + 32u, Ka);
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      am0 = max(am0, fabs(src[0UL * stride + pos]));
      am1 = max(am1, fabs(src[1UL * stride + pos]));
      am2 = max(am2, fabs(src[2UL * stride + pos]));
      am3 = max(am3, fabs(src[3UL * stride + pos]));
    }
    const float sc0 = wb_v11_round_f16_scale(am0), inv0 = (sc0 > 0.0f) ? wb_v11_ieee_div(1.0f, sc0) : 0.0f;
    const float sc1 = wb_v11_round_f16_scale(am1), inv1 = (sc1 > 0.0f) ? wb_v11_ieee_div(1.0f, sc1) : 0.0f;
    const float sc2 = wb_v11_round_f16_scale(am2), inv2 = (sc2 > 0.0f) ? wb_v11_ieee_div(1.0f, sc2) : 0.0f;
    const float sc3 = wb_v11_round_f16_scale(am3), inv3 = (sc3 > 0.0f) ? wb_v11_ieee_div(1.0f, sc3) : 0.0f;
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      const float s0 = wb_v11_fake_quant_nf4(src[0UL * stride + pos], sc0, inv0);
      const float s1 = wb_v11_fake_quant_nf4(src[1UL * stride + pos], sc1, inv1);
      const float s2 = wb_v11_fake_quant_nf4(src[2UL * stride + pos], sc2, inv2);
      const float s3 = wb_v11_fake_quant_nf4(src[3UL * stride + pos], sc3, inv3);
      dst[0UL * stride + pos] = half(s0 + s1);
      dst[1UL * stride + pos] = half(s2 - s3);
      dst[2UL * stride + pos] = half(s2 + s3);
      dst[3UL * stride + pos] = half(-s0 + s1);
      dst[4UL * stride + pos] = half(s1 + s2);
      dst[5UL * stride + pos] = half(s1 - s2);
      dst[6UL * stride + pos] = half(s0 - s3);
      dst[7UL * stride + pos] = half(s0 + s3);
    }
    return;
  }
  // WB_QAT_NF3_G16: 4 threads along tid.y cooperate on full-col FP16 macro scale,
  // then each processes strided g=16 groups with exact u8 sub-scales (0 extra passes!)
  threadgroup float sh_max[4][4][32];  // [plane][ty][lane]
  float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;
  if (n < Na) {
    for (uint k = tid.y; k < Ka; k += 4u) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      rm0 = max(rm0, fabs(src[0UL * stride + pos]));
      rm1 = max(rm1, fabs(src[1UL * stride + pos]));
      rm2 = max(rm2, fabs(src[2UL * stride + pos]));
      rm3 = max(rm3, fabs(src[3UL * stride + pos]));
    }
  }
  sh_max[0][tid.y][tid.x] = rm0;
  sh_max[1][tid.y][tid.x] = rm1;
  sh_max[2][tid.y][tid.x] = rm2;
  sh_max[3][tid.y][tid.x] = rm3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (n >= Na) return;
  const float msc0 = wb_v11_round_f16_scale(max(max(sh_max[0][0][tid.x], sh_max[0][1][tid.x]), max(sh_max[0][2][tid.x], sh_max[0][3][tid.x])));
  const float msc1 = wb_v11_round_f16_scale(max(max(sh_max[1][0][tid.x], sh_max[1][1][tid.x]), max(sh_max[1][2][tid.x], sh_max[1][3][tid.x])));
  const float msc2 = wb_v11_round_f16_scale(max(max(sh_max[2][0][tid.x], sh_max[2][1][tid.x]), max(sh_max[2][2][tid.x], sh_max[2][3][tid.x])));
  const float msc3 = wb_v11_round_f16_scale(max(max(sh_max[3][0][tid.x], sh_max[3][1][tid.x]), max(sh_max[3][2][tid.x], sh_max[3][3][tid.x])));
  const float c255 = float(255u + (p.flags & 1u));
  const uint n_groups = (Ka + 15u) / 16u;
  for (uint g = tid.y; g < n_groups; g += 4u) {
    const uint k0 = g * 16u;
    const uint k1 = min(k0 + 16u, Ka);
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      am0 = max(am0, fabs(src[0UL * stride + pos]));
      am1 = max(am1, fabs(src[1UL * stride + pos]));
      am2 = max(am2, fabs(src[2UL * stride + pos]));
      am3 = max(am3, fabs(src[3UL * stride + pos]));
    }
    const float r0 = (msc0 > 0.0f) ? (wb_v11_ieee_div(am0, msc0) * 255.0f) : 0.0f;
    const float r1 = (msc1 > 0.0f) ? (wb_v11_ieee_div(am1, msc1) * 255.0f) : 0.0f;
    const float r2 = (msc2 > 0.0f) ? (wb_v11_ieee_div(am2, msc2) * 255.0f) : 0.0f;
    const float r3 = (msc3 > 0.0f) ? (wb_v11_ieee_div(am3, msc3) * 255.0f) : 0.0f;
    const float gs0 = (msc0 > 0.0f) ? (msc0 * wb_v11_ieee_div(float(clamp(int(rint(r0)), 0, 255)), c255)) : 0.0f;
    const float gs1 = (msc1 > 0.0f) ? (msc1 * wb_v11_ieee_div(float(clamp(int(rint(r1)), 0, 255)), c255)) : 0.0f;
    const float gs2 = (msc2 > 0.0f) ? (msc2 * wb_v11_ieee_div(float(clamp(int(rint(r2)), 0, 255)), c255)) : 0.0f;
    const float gs3 = (msc3 > 0.0f) ? (msc3 * wb_v11_ieee_div(float(clamp(int(rint(r3)), 0, 255)), c255)) : 0.0f;
    const float ig0 = (gs0 > 0.0f) ? wb_v11_ieee_div(1.0f, gs0) : 0.0f;
    const float ig1 = (gs1 > 0.0f) ? wb_v11_ieee_div(1.0f, gs1) : 0.0f;
    const float ig2 = (gs2 > 0.0f) ? wb_v11_ieee_div(1.0f, gs2) : 0.0f;
    const float ig3 = (gs3 > 0.0f) ? wb_v11_ieee_div(1.0f, gs3) : 0.0f;
    for (uint k = k0; k < k1; ++k) {
      const ulong pos = ulong(k) * ulong(Na) + ulong(n);
      const float s0 = wb_v11_fake_quant_nf3(src[0UL * stride + pos], gs0, ig0);
      const float s1 = wb_v11_fake_quant_nf3(src[1UL * stride + pos], gs1, ig1);
      const float s2 = wb_v11_fake_quant_nf3(src[2UL * stride + pos], gs2, ig2);
      const float s3 = wb_v11_fake_quant_nf3(src[3UL * stride + pos], gs3, ig3);
      dst[0UL * stride + pos] = half(s0 + s1);
      dst[1UL * stride + pos] = half(s2 - s3);
      dst[2UL * stride + pos] = half(s2 + s3);
      dst[3UL * stride + pos] = half(-s0 + s1);
      dst[4UL * stride + pos] = half(s1 + s2);
      dst[5UL * stride + pos] = half(s1 - s2);
      dst[6UL * stride + pos] = half(s0 - s3);
      dst[7UL * stride + pos] = half(s0 + s3);
    }
  }
}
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

kernel void wb_phi_pack_3m_cl30_f32_to_f16(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]], constant uint2& dims [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C), pos = ulong(r) * ulong(C) + ulong(c);
  const ulong cplane = 4UL * plane;
  const float x0 = src[0UL * plane + pos];
  const float x1 = src[1UL * plane + pos];
  const float x2 = src[2UL * plane + pos];
  const float x3 = src[3UL * plane + pos];
  const float x4 = src[4UL * plane + pos];
  const float x5 = src[5UL * plane + pos];
  const float x6 = src[6UL * plane + pos];
  const float x7 = src[7UL * plane + pos];
  const float m0 = x0 - x1;
  const float m1 = -0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5;
  const float m2 = -0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5;
  const float m3 = x0 + x1;
  const float m4 = x6 - x7;
  const float m5 = -0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5;
  const float m6 = 0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5;
  const float m7 = -x6 - x7;
  ((device half2*)(dst + 0UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(m0), half(m1));
  ((device half2*)(dst + 1UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(m4), half(m5));
  ((device half2*)(dst + 2UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(m0 + m4), half(m1 + m5));
  ((device half2*)(dst + 0UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(m2), half(m3));
  ((device half2*)(dst + 1UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(m6), half(m7));
  ((device half2*)(dst + 2UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(m2 + m6), half(m3 + m7));
}

kernel void wb_phi_pack_3m_cl30_f32(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint2& dims [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C), pos = ulong(r) * ulong(C) + ulong(c);
  const ulong cplane = 4UL * plane;
  const float x0 = src[0UL * plane + pos];
  const float x1 = src[1UL * plane + pos];
  const float x2 = src[2UL * plane + pos];
  const float x3 = src[3UL * plane + pos];
  const float x4 = src[4UL * plane + pos];
  const float x5 = src[5UL * plane + pos];
  const float x6 = src[6UL * plane + pos];
  const float x7 = src[7UL * plane + pos];
  const float m0 = x0 - x1;
  const float m1 = -0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5;
  const float m2 = -0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5;
  const float m3 = x0 + x1;
  const float m4 = x6 - x7;
  const float m5 = -0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5;
  const float m6 = 0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5;
  const float m7 = -x6 - x7;
  ((device float2*)(dst + 0UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(m0), float(m1));
  ((device float2*)(dst + 1UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(m4), float(m5));
  ((device float2*)(dst + 2UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(m0 + m4), float(m1 + m5));
  ((device float2*)(dst + 0UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(m2), float(m3));
  ((device float2*)(dst + 1UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(m6), float(m7));
  ((device float2*)(dst + 2UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(m2 + m6), float(m3 + m7));
}

kernel void wb_wbpack_3m_U_cl30_f32_to_f16(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]], constant uint2& dims [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C), pos = ulong(r) * ulong(C) + ulong(c);
  const ulong cplane = 4UL * plane;
  const float x0 = src[0UL * plane + pos];
  const float x1 = src[1UL * plane + pos];
  const float x2 = src[2UL * plane + pos];
  const float x3 = src[3UL * plane + pos];
  const float x4 = src[4UL * plane + pos];
  const float x5 = src[5UL * plane + pos];
  const float x6 = src[6UL * plane + pos];
  const float x7 = src[7UL * plane + pos];
  const float m0 = 0.707106781f * x0 - 0.707106781f * x1;
  const float m1 = -0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5;
  const float m2 = -0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5;
  const float m3 = 0.707106781f * x0 + 0.707106781f * x1;
  const float m4 = 0.707106781f * x6 - 0.707106781f * x7;
  const float m5 = -0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5;
  const float m6 = 0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5;
  const float m7 = -0.707106781f * x6 - 0.707106781f * x7;
  ((device half2*)(dst + 0UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(m0), half(m1));
  ((device half2*)(dst + 1UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(m4), half(m5));
  ((device half2*)(dst + 2UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(m0 + m4), half(m1 + m5));
  ((device half2*)(dst + 0UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(m2), half(m3));
  ((device half2*)(dst + 1UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(m6), half(m7));
  ((device half2*)(dst + 2UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(m2 + m6), half(m3 + m7));
}

kernel void wb_wbpack_3m_W_cl30_f32_to_f16(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]], constant uint2& dims [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint R = dims.x, C = dims.y, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C), pos = ulong(r) * ulong(C) + ulong(c);
  const ulong cplane = 4UL * plane;
  const float x0 = src[0UL * plane + pos];
  const float x1 = src[1UL * plane + pos];
  const float x2 = src[2UL * plane + pos];
  const float x3 = src[3UL * plane + pos];
  const float x4 = src[4UL * plane + pos];
  const float x5 = src[5UL * plane + pos];
  const float x6 = src[6UL * plane + pos];
  const float x7 = src[7UL * plane + pos];
  const float m0 = 0.707106781f * x0 - 0.707106781f * x1;
  const float m1 = -0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5;
  const float m2 = -0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5;
  const float m3 = 0.707106781f * x0 + 0.707106781f * x1;
  const float m4 = 0.707106781f * x6 - 0.707106781f * x7;
  const float m5 = -0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5;
  const float m6 = 0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5;
  const float m7 = -0.707106781f * x6 - 0.707106781f * x7;
  ((device half2*)(dst + 0UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(m0 - m4), half(m1 - m5));
  ((device half2*)(dst + 1UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(-m0 - m4), half(-m1 - m5));
  ((device half2*)(dst + 2UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(m4), half(m5));
  ((device half2*)(dst + 0UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(m2 - m6), half(m3 - m7));
  ((device half2*)(dst + 1UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-m2 - m6), half(-m3 - m7));
  ((device half2*)(dst + 2UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(m6), half(m7));
}

kernel void wb_wbunpack_3m_W_cl30_f32(device const float* Q3 [[buffer(0)]], device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C), pos = ulong(r) * ulong(C) + ulong(c);
  const ulong cplane = 4UL * plane;
  const float2 q0_0 = ((device const float2*)(Q3 + 0UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float2 q1_0 = ((device const float2*)(Q3 + 1UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float2 q2_0 = ((device const float2*)(Q3 + 2UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float2 re_0 = q0_0 - q1_0;
  const float2 im_0 = q2_0 - q0_0 - q1_0;
  const float y0 = re_0.x, y1 = re_0.y;
  const float y4 = im_0.x, y5 = im_0.y;
  const float2 q0_1 = ((device const float2*)(Q3 + 0UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float2 q1_1 = ((device const float2*)(Q3 + 1UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float2 q2_1 = ((device const float2*)(Q3 + 2UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float2 re_1 = q0_1 - q1_1;
  const float2 im_1 = q2_1 - q0_1 - q1_1;
  const float y2 = re_1.x, y3 = re_1.y;
  const float y6 = im_1.x, y7 = im_1.y;
  { const ulong off = 0UL * plane + pos; const float v = y0 + y3; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 1UL * plane + pos; const float v = -y0 + y3; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 2UL * plane + pos; const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 3UL * plane + pos; const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 4UL * plane + pos; const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 5UL * plane + pos; const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 6UL * plane + pos; const float v = y4 - y7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 7UL * plane + pos; const float v = -y4 - y7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

kernel void wb_wbunpack_3m_UV_cl30_f32(device const float* Q3 [[buffer(0)]], device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C), pos = ulong(r) * ulong(C) + ulong(c);
  const ulong cplane = 4UL * plane;
  const float2 q0_0 = ((device const float2*)(Q3 + 0UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float2 q1_0 = ((device const float2*)(Q3 + 1UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float2 q2_0 = ((device const float2*)(Q3 + 2UL * cplane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c];
  const float2 re_0 = q0_0 + q2_0;
  const float2 im_0 = q1_0 + q2_0;
  const float y0 = re_0.x, y1 = re_0.y;
  const float y4 = im_0.x, y5 = im_0.y;
  const float2 q0_1 = ((device const float2*)(Q3 + 0UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float2 q1_1 = ((device const float2*)(Q3 + 1UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float2 q2_1 = ((device const float2*)(Q3 + 2UL * cplane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c];
  const float2 re_1 = q0_1 + q2_1;
  const float2 im_1 = q1_1 + q2_1;
  const float y2 = re_1.x, y3 = re_1.y;
  const float y6 = im_1.x, y7 = im_1.y;
  { const ulong off = 0UL * plane + pos; const float v = y0 + y3; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 1UL * plane + pos; const float v = -y0 + y3; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 2UL * plane + pos; const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 3UL * plane + pos; const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 4UL * plane + pos; const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 5UL * plane + pos; const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 6UL * plane + pos; const float v = y4 - y7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const ulong off = 7UL * plane + pos; const float v = -y4 - y7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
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
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0UL * plane + pos] = half(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1UL * plane + pos] = half(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2UL * plane + pos] = half(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3UL * plane + pos] = half(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5), half(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5), half(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5));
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
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0UL * plane + pos] = float(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1UL * plane + pos] = float(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2UL * plane + pos] = float(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3UL * plane + pos] = float(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5), float(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5), float(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5));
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
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0UL * plane + pos] = half(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1UL * plane + pos] = half(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2UL * plane + pos] = half(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3UL * plane + pos] = half(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5), half(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5), half(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5));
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
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0UL * plane + pos] = half(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1UL * plane + pos] = half(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2UL * plane + pos] = half(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3UL * plane + pos] = half(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5), half(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5), half(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5));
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
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0UL * plane + pos] = float(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1UL * plane + pos] = float(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2UL * plane + pos] = float(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3UL * plane + pos] = float(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5), float(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5), float(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5));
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
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0UL * plane + pos] = half(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1UL * plane + pos] = half(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2UL * plane + pos] = half(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3UL * plane + pos] = half(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = half2(half(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5), half(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5));
  ((device half2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = half2(half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5), half(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5));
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
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0UL * plane + pos] = float(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1UL * plane + pos] = float(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2UL * plane + pos] = float(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3UL * plane + pos] = float(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5), float(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5), float(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5));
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
  const float bt_0 = y0 + y1;
  const float bt_1 = y2 + y3;
  const float bt_2 = y0 - y1;
  const float bt_3 = y2 - y3;
  const float bt_4 = y4 - y7;
  const float bt_5 = y5 + y6;
  {
    const ulong off = 0UL * plane + pos;
    const float v = bt_0 + bt_1 + y4 + y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = -bt_2 - bt_3 + y5 - y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = bt_0 + bt_1 - y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = -bt_2 - bt_3 - y5 + y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = -bt_2 + bt_3 - 0.66436545f * bt_4 - 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = bt_0 - bt_1 + 0.747407886f * bt_4 - 0.66436545f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = -bt_2 + bt_3 + 0.66436545f * bt_4 + 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = bt_0 - bt_1 - 0.747407886f * bt_4 + 0.66436545f * bt_5;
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
  const float bt_0 = y0 + y1;
  const float bt_1 = y2 + y3;
  const float bt_2 = y0 - y1;
  const float bt_3 = y2 - y3;
  const float bt_4 = y4 - y7;
  const float bt_5 = y5 + y6;
  const ulong rm_base = ulong(r) * (ulong(C) * 8UL) + ulong(c);
  {
    const ulong off = rm_base + 0UL * ulong(C);
    const float v = bt_0 + bt_1 + y4 + y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 1UL * ulong(C);
    const float v = -bt_2 - bt_3 + y5 - y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 2UL * ulong(C);
    const float v = bt_0 + bt_1 - y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 3UL * ulong(C);
    const float v = -bt_2 - bt_3 - y5 + y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 4UL * ulong(C);
    const float v = -bt_2 + bt_3 - 0.66436545f * bt_4 - 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 5UL * ulong(C);
    const float v = bt_0 - bt_1 + 0.747407886f * bt_4 - 0.66436545f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 6UL * ulong(C);
    const float v = -bt_2 + bt_3 + 0.66436545f * bt_4 + 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 7UL * ulong(C);
    const float v = bt_0 - bt_1 - 0.747407886f * bt_4 + 0.66436545f * bt_5;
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
  const float bt_0 = y0 + y1;
  const float bt_1 = y2 + y3;
  const float bt_2 = y0 - y1;
  const float bt_3 = y2 - y3;
  const float bt_4 = y4 - y7;
  const float bt_5 = y5 + y6;
  const ulong aos_base = pos * 8UL;
  {
    const ulong off = aos_base + 0UL;
    const float v = bt_0 + bt_1 + y4 + y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 1UL;
    const float v = -bt_2 - bt_3 + y5 - y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 2UL;
    const float v = bt_0 + bt_1 - y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 3UL;
    const float v = -bt_2 - bt_3 - y5 + y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 4UL;
    const float v = -bt_2 + bt_3 - 0.66436545f * bt_4 - 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 5UL;
    const float v = bt_0 - bt_1 + 0.747407886f * bt_4 - 0.66436545f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 6UL;
    const float v = -bt_2 + bt_3 + 0.66436545f * bt_4 + 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 7UL;
    const float v = bt_0 - bt_1 - 0.747407886f * bt_4 + 0.66436545f * bt_5;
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
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0UL * plane + pos] = float(bt_0 - bt_1 - bt_2 + bt_3);
  dst[1UL * plane + pos] = float(bt_0 + bt_1 + bt_2 + bt_3);
  dst[2UL * plane + pos] = float(bt_0 - bt_1 + bt_2 - bt_3);
  dst[3UL * plane + pos] = float(bt_0 + bt_1 - bt_2 - bt_3);
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 0UL) * (ulong(C) * 2UL)))[c] = float2(float(x0 - x2 - 0.66436545f * bt_4 + 0.747407886f * bt_5), float(x1 - x3 - 0.747407886f * bt_4 - 0.66436545f * bt_5));
  ((device float2*)(dst + 4UL * plane + (ulong(r) * 2UL + 1UL) * (ulong(C) * 2UL)))[c] = float2(float(-x1 + x3 - 0.747407886f * bt_4 - 0.66436545f * bt_5), float(x0 - x2 + 0.66436545f * bt_4 - 0.747407886f * bt_5));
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
  const float bt_0 = y0 + y1;
  const float bt_1 = y2 + y3;
  const float bt_2 = y0 - y1;
  const float bt_3 = y2 - y3;
  const float bt_4 = y4 - y7;
  const float bt_5 = y5 + y6;
  {
    const ulong off = 0UL * plane + pos;
    const float v = 0.125f * bt_0 + 0.125f * bt_1 + 0.25f * y4 + 0.25f * y7;
    dst[off] = v;
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = -0.125f * bt_2 - 0.125f * bt_3 + 0.25f * y5 - 0.25f * y6;
    dst[off] = v;
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = 0.125f * bt_0 + 0.125f * bt_1 - 0.25f * y4 - 0.25f * y7;
    dst[off] = v;
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = -0.125f * bt_2 - 0.125f * bt_3 - 0.25f * y5 + 0.25f * y6;
    dst[off] = v;
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = -0.125f * bt_2 + 0.125f * bt_3 - 0.166091363f * bt_4 - 0.186851972f * bt_5;
    dst[off] = v;
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = 0.125f * bt_0 - 0.125f * bt_1 + 0.186851972f * bt_4 - 0.166091363f * bt_5;
    dst[off] = v;
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = -0.125f * bt_2 + 0.125f * bt_3 + 0.166091363f * bt_4 + 0.186851972f * bt_5;
    dst[off] = v;
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = 0.125f * bt_0 - 0.125f * bt_1 - 0.186851972f * bt_4 + 0.166091363f * bt_5;
    dst[off] = v;
  }
}

// ============================================================================
// Algebra: Cl(3,1) (dim=16, sig=M_4(R), STABLE=64M, MIN_MUL=64M)
// ============================================================================

kernel void wb_wbpack_cl31_f16(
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
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

kernel void wb_wbpack_cl31_f32(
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
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

kernel void wb_wbpack_cl31_f32_to_f16(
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
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

kernel void wb_rm_to_wb_cl31_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong rm_base = ulong(r) * (ulong(C) * 16UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  const float x2 = float(src[rm_base + 2UL * ulong(C)]);
  const float x3 = float(src[rm_base + 3UL * ulong(C)]);
  const float x4 = float(src[rm_base + 4UL * ulong(C)]);
  const float x5 = float(src[rm_base + 5UL * ulong(C)]);
  const float x6 = float(src[rm_base + 6UL * ulong(C)]);
  const float x7 = float(src[rm_base + 7UL * ulong(C)]);
  const float x8 = float(src[rm_base + 8UL * ulong(C)]);
  const float x9 = float(src[rm_base + 9UL * ulong(C)]);
  const float x10 = float(src[rm_base + 10UL * ulong(C)]);
  const float x11 = float(src[rm_base + 11UL * ulong(C)]);
  const float x12 = float(src[rm_base + 12UL * ulong(C)]);
  const float x13 = float(src[rm_base + 13UL * ulong(C)]);
  const float x14 = float(src[rm_base + 14UL * ulong(C)]);
  const float x15 = float(src[rm_base + 15UL * ulong(C)]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

kernel void wb_rm_to_wb_cl31_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong rm_base = ulong(r) * (ulong(C) * 16UL) + ulong(c);
  const float x0 = float(src[rm_base + 0UL * ulong(C)]);
  const float x1 = float(src[rm_base + 1UL * ulong(C)]);
  const float x2 = float(src[rm_base + 2UL * ulong(C)]);
  const float x3 = float(src[rm_base + 3UL * ulong(C)]);
  const float x4 = float(src[rm_base + 4UL * ulong(C)]);
  const float x5 = float(src[rm_base + 5UL * ulong(C)]);
  const float x6 = float(src[rm_base + 6UL * ulong(C)]);
  const float x7 = float(src[rm_base + 7UL * ulong(C)]);
  const float x8 = float(src[rm_base + 8UL * ulong(C)]);
  const float x9 = float(src[rm_base + 9UL * ulong(C)]);
  const float x10 = float(src[rm_base + 10UL * ulong(C)]);
  const float x11 = float(src[rm_base + 11UL * ulong(C)]);
  const float x12 = float(src[rm_base + 12UL * ulong(C)]);
  const float x13 = float(src[rm_base + 13UL * ulong(C)]);
  const float x14 = float(src[rm_base + 14UL * ulong(C)]);
  const float x15 = float(src[rm_base + 15UL * ulong(C)]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

kernel void wb_aos_to_wb_cl31_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 16UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  const float x2 = float(src[aos_base + 2UL]);
  const float x3 = float(src[aos_base + 3UL]);
  const float x4 = float(src[aos_base + 4UL]);
  const float x5 = float(src[aos_base + 5UL]);
  const float x6 = float(src[aos_base + 6UL]);
  const float x7 = float(src[aos_base + 7UL]);
  const float x8 = float(src[aos_base + 8UL]);
  const float x9 = float(src[aos_base + 9UL]);
  const float x10 = float(src[aos_base + 10UL]);
  const float x11 = float(src[aos_base + 11UL]);
  const float x12 = float(src[aos_base + 12UL]);
  const float x13 = float(src[aos_base + 13UL]);
  const float x14 = float(src[aos_base + 14UL]);
  const float x15 = float(src[aos_base + 15UL]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

kernel void wb_aos_to_wb_cl31_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const ulong aos_base = pos * 16UL;
  const float x0 = float(src[aos_base + 0UL]);
  const float x1 = float(src[aos_base + 1UL]);
  const float x2 = float(src[aos_base + 2UL]);
  const float x3 = float(src[aos_base + 3UL]);
  const float x4 = float(src[aos_base + 4UL]);
  const float x5 = float(src[aos_base + 5UL]);
  const float x6 = float(src[aos_base + 6UL]);
  const float x7 = float(src[aos_base + 7UL]);
  const float x8 = float(src[aos_base + 8UL]);
  const float x9 = float(src[aos_base + 9UL]);
  const float x10 = float(src[aos_base + 10UL]);
  const float x11 = float(src[aos_base + 11UL]);
  const float x12 = float(src[aos_base + 12UL]);
  const float x13 = float(src[aos_base + 13UL]);
  const float x14 = float(src[aos_base + 14UL]);
  const float x15 = float(src[aos_base + 15UL]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

kernel void wb_wbunpack_cl31_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y1 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y2 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y3 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y4 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y5 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y6 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y7 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y8 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y9 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y10 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y11 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y12 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y13 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y14 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y15 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float bt_0 = y1 + y4;
  const float bt_1 = y2 + y8;
  const float bt_2 = y3 + y12;
  const float bt_3 = y6 + y9;
  const float bt_4 = y7 + y13;
  const float bt_5 = y11 + y14;
  const float bt_6 = y1 - y4;
  const float bt_7 = y2 - y8;
  const float bt_8 = y3 - y12;
  const float bt_9 = y6 - y9;
  const float bt_10 = y7 - y13;
  const float bt_11 = y11 - y14;
  const float bt_12 = bt_6 + bt_11;
  const float bt_13 = bt_7 - bt_10;
  const float bt_14 = bt_8 + bt_9;
  const float bt_15 = bt_6 - bt_11;
  const float bt_16 = bt_7 + bt_10;
  const float bt_17 = bt_8 - bt_9;
  {
    const ulong off = 0UL * plane + pos;
    const float v = y0 + y5 + y10 + y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = 0.331456824f * y0 + 0.209869082f * bt_0 + 0.332512907f * bt_1 + 0.857628421f * bt_2 + 0.931708073f * y5 - 0.168871534f * bt_3 - 0.243633824f * bt_4 - 0.891169112f * y10 + 0.258331543f * bt_5 - 0.371995786f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = 0.929003835f * y0 - 0.175809724f * bt_0 - 0.235790566f * bt_1 - 0.224601033f * bt_2 - 0.0524327384f * y5 - 0.936938903f * bt_3 + 0.297468051f * bt_4 + 0.0149114801f * y10 - 0.257538248f * bt_5 - 0.891482577f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = -0.125704566f * bt_12 - 0.490702761f * bt_13 - 0.862211785f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = -0.164585077f * y0 - 0.569707595f * bt_0 - 0.661279078f * bt_1 + 0.459407216f * bt_2 + 0.359403499f * y5 + 0.301089721f * bt_3 + 0.674986934f * bt_4 - 0.453426137f * y10 - 0.516197345f * bt_5 + 0.258607715f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = 0.565598409f * bt_12 - 0.749471597f * bt_13 + 0.344079592f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = -0.815044049f * bt_12 - 0.444413238f * bt_13 + 0.371752703f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = -0.774905908f * bt_15 + 0.629720539f * bt_16 - 0.0545240974f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 8UL * plane + pos;
    const float v = 0.632074891f * bt_15 + 0.772216215f * bt_16 - 0.0645247932f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 9UL * plane + pos;
    const float v = -0.334086539f * y0 - 0.474224364f * bt_0 + 0.811583485f * bt_1 - 0.0694959344f * bt_2 + 0.331687368f * y5 + 0.0681877556f * bt_3 + 0.812677779f * bt_4 + 0.409160339f * y10 + 0.411424956f * bt_5 - 0.406761168f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 10UL * plane + pos;
    const float v = 0.278713875f * y0 + 0.775854895f * bt_0 + 0.564083066f * bt_1 - 0.0466696036f * bt_2 - 0.280378776f * y5 + 0.0488757551f * bt_3 + 0.56307023f * bt_4 - 0.405320548f * y10 - 0.717730248f * bt_5 + 0.406985448f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 11UL * plane + pos;
    const float v = 0.402749292f * y0 + 0.697476416f * bt_0 - 0.553093481f * bt_1 + 0.21308979f * bt_2 - 0.243839892f * y5 + 0.407231999f * bt_3 + 0.536871359f * bt_4 + 0.355107966f * y10 + 0.634151427f * bt_5 - 0.514017366f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 12UL * plane + pos;
    const float v = 0.900391449f * y0 - 0.4161229f * bt_0 + 0.126524236f * bt_1 - 0.0113397236f * bt_2 - 0.900761474f * y5 + 0.00989528643f * bt_3 + 0.123986221f * bt_4 - 0.817498055f * y10 + 0.561774537f * bt_5 + 0.81786808f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 13UL * plane + pos;
    const float v = 0.243455232f * y0 - 0.21734434f * bt_0 + 0.253979191f * bt_1 + 0.910486441f * bt_2 - 0.958456337f * y5 + 0.0369579152f * bt_3 - 0.18098895f * bt_4 + 0.914053008f * y10 - 0.31406334f * bt_5 - 0.199051903f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 14UL * plane + pos;
    const float v = 0.882339253f * y0 - 0.258397793f * bt_0 + 0.182385f * bt_1 - 0.348487782f * bt_2 + 0.147998504f * y5 + 0.91029268f * bt_3 - 0.287566098f * bt_4 - 0.195973036f * y10 - 0.315749137f * bt_5 - 0.834364721f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = 15UL * plane + pos;
    const float v = 0.00147180456f * bt_15 - 0.0844639564f * bt_16 - 0.996425448f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_rm_cl31_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const float y0 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y1 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y2 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y3 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y4 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y5 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y6 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y7 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y8 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y9 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y10 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y11 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y12 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y13 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y14 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y15 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float bt_0 = y1 + y4;
  const float bt_1 = y2 + y8;
  const float bt_2 = y3 + y12;
  const float bt_3 = y6 + y9;
  const float bt_4 = y7 + y13;
  const float bt_5 = y11 + y14;
  const float bt_6 = y1 - y4;
  const float bt_7 = y2 - y8;
  const float bt_8 = y3 - y12;
  const float bt_9 = y6 - y9;
  const float bt_10 = y7 - y13;
  const float bt_11 = y11 - y14;
  const float bt_12 = bt_6 + bt_11;
  const float bt_13 = bt_7 - bt_10;
  const float bt_14 = bt_8 + bt_9;
  const float bt_15 = bt_6 - bt_11;
  const float bt_16 = bt_7 + bt_10;
  const float bt_17 = bt_8 - bt_9;
  const ulong rm_base = ulong(r) * (ulong(C) * 16UL) + ulong(c);
  {
    const ulong off = rm_base + 0UL * ulong(C);
    const float v = y0 + y5 + y10 + y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 1UL * ulong(C);
    const float v = 0.331456824f * y0 + 0.209869082f * bt_0 + 0.332512907f * bt_1 + 0.857628421f * bt_2 + 0.931708073f * y5 - 0.168871534f * bt_3 - 0.243633824f * bt_4 - 0.891169112f * y10 + 0.258331543f * bt_5 - 0.371995786f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 2UL * ulong(C);
    const float v = 0.929003835f * y0 - 0.175809724f * bt_0 - 0.235790566f * bt_1 - 0.224601033f * bt_2 - 0.0524327384f * y5 - 0.936938903f * bt_3 + 0.297468051f * bt_4 + 0.0149114801f * y10 - 0.257538248f * bt_5 - 0.891482577f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 3UL * ulong(C);
    const float v = -0.125704566f * bt_12 - 0.490702761f * bt_13 - 0.862211785f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 4UL * ulong(C);
    const float v = -0.164585077f * y0 - 0.569707595f * bt_0 - 0.661279078f * bt_1 + 0.459407216f * bt_2 + 0.359403499f * y5 + 0.301089721f * bt_3 + 0.674986934f * bt_4 - 0.453426137f * y10 - 0.516197345f * bt_5 + 0.258607715f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 5UL * ulong(C);
    const float v = 0.565598409f * bt_12 - 0.749471597f * bt_13 + 0.344079592f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 6UL * ulong(C);
    const float v = -0.815044049f * bt_12 - 0.444413238f * bt_13 + 0.371752703f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 7UL * ulong(C);
    const float v = -0.774905908f * bt_15 + 0.629720539f * bt_16 - 0.0545240974f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 8UL * ulong(C);
    const float v = 0.632074891f * bt_15 + 0.772216215f * bt_16 - 0.0645247932f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 9UL * ulong(C);
    const float v = -0.334086539f * y0 - 0.474224364f * bt_0 + 0.811583485f * bt_1 - 0.0694959344f * bt_2 + 0.331687368f * y5 + 0.0681877556f * bt_3 + 0.812677779f * bt_4 + 0.409160339f * y10 + 0.411424956f * bt_5 - 0.406761168f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 10UL * ulong(C);
    const float v = 0.278713875f * y0 + 0.775854895f * bt_0 + 0.564083066f * bt_1 - 0.0466696036f * bt_2 - 0.280378776f * y5 + 0.0488757551f * bt_3 + 0.56307023f * bt_4 - 0.405320548f * y10 - 0.717730248f * bt_5 + 0.406985448f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 11UL * ulong(C);
    const float v = 0.402749292f * y0 + 0.697476416f * bt_0 - 0.553093481f * bt_1 + 0.21308979f * bt_2 - 0.243839892f * y5 + 0.407231999f * bt_3 + 0.536871359f * bt_4 + 0.355107966f * y10 + 0.634151427f * bt_5 - 0.514017366f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 12UL * ulong(C);
    const float v = 0.900391449f * y0 - 0.4161229f * bt_0 + 0.126524236f * bt_1 - 0.0113397236f * bt_2 - 0.900761474f * y5 + 0.00989528643f * bt_3 + 0.123986221f * bt_4 - 0.817498055f * y10 + 0.561774537f * bt_5 + 0.81786808f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 13UL * ulong(C);
    const float v = 0.243455232f * y0 - 0.21734434f * bt_0 + 0.253979191f * bt_1 + 0.910486441f * bt_2 - 0.958456337f * y5 + 0.0369579152f * bt_3 - 0.18098895f * bt_4 + 0.914053008f * y10 - 0.31406334f * bt_5 - 0.199051903f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 14UL * ulong(C);
    const float v = 0.882339253f * y0 - 0.258397793f * bt_0 + 0.182385f * bt_1 - 0.348487782f * bt_2 + 0.147998504f * y5 + 0.91029268f * bt_3 - 0.287566098f * bt_4 - 0.195973036f * y10 - 0.315749137f * bt_5 - 0.834364721f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = rm_base + 15UL * ulong(C);
    const float v = 0.00147180456f * bt_15 - 0.0844639564f * bt_16 - 0.996425448f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_wb_to_aos_cl31_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbBridgeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.K_a;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y1 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y2 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y3 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y4 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y5 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y6 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y7 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y8 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y9 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y10 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y11 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y12 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y13 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y14 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y15 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float bt_0 = y1 + y4;
  const float bt_1 = y2 + y8;
  const float bt_2 = y3 + y12;
  const float bt_3 = y6 + y9;
  const float bt_4 = y7 + y13;
  const float bt_5 = y11 + y14;
  const float bt_6 = y1 - y4;
  const float bt_7 = y2 - y8;
  const float bt_8 = y3 - y12;
  const float bt_9 = y6 - y9;
  const float bt_10 = y7 - y13;
  const float bt_11 = y11 - y14;
  const float bt_12 = bt_6 + bt_11;
  const float bt_13 = bt_7 - bt_10;
  const float bt_14 = bt_8 + bt_9;
  const float bt_15 = bt_6 - bt_11;
  const float bt_16 = bt_7 + bt_10;
  const float bt_17 = bt_8 - bt_9;
  const ulong aos_base = pos * 16UL;
  {
    const ulong off = aos_base + 0UL;
    const float v = y0 + y5 + y10 + y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 1UL;
    const float v = 0.331456824f * y0 + 0.209869082f * bt_0 + 0.332512907f * bt_1 + 0.857628421f * bt_2 + 0.931708073f * y5 - 0.168871534f * bt_3 - 0.243633824f * bt_4 - 0.891169112f * y10 + 0.258331543f * bt_5 - 0.371995786f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 2UL;
    const float v = 0.929003835f * y0 - 0.175809724f * bt_0 - 0.235790566f * bt_1 - 0.224601033f * bt_2 - 0.0524327384f * y5 - 0.936938903f * bt_3 + 0.297468051f * bt_4 + 0.0149114801f * y10 - 0.257538248f * bt_5 - 0.891482577f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 3UL;
    const float v = -0.125704566f * bt_12 - 0.490702761f * bt_13 - 0.862211785f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 4UL;
    const float v = -0.164585077f * y0 - 0.569707595f * bt_0 - 0.661279078f * bt_1 + 0.459407216f * bt_2 + 0.359403499f * y5 + 0.301089721f * bt_3 + 0.674986934f * bt_4 - 0.453426137f * y10 - 0.516197345f * bt_5 + 0.258607715f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 5UL;
    const float v = 0.565598409f * bt_12 - 0.749471597f * bt_13 + 0.344079592f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 6UL;
    const float v = -0.815044049f * bt_12 - 0.444413238f * bt_13 + 0.371752703f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 7UL;
    const float v = -0.774905908f * bt_15 + 0.629720539f * bt_16 - 0.0545240974f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 8UL;
    const float v = 0.632074891f * bt_15 + 0.772216215f * bt_16 - 0.0645247932f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 9UL;
    const float v = -0.334086539f * y0 - 0.474224364f * bt_0 + 0.811583485f * bt_1 - 0.0694959344f * bt_2 + 0.331687368f * y5 + 0.0681877556f * bt_3 + 0.812677779f * bt_4 + 0.409160339f * y10 + 0.411424956f * bt_5 - 0.406761168f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 10UL;
    const float v = 0.278713875f * y0 + 0.775854895f * bt_0 + 0.564083066f * bt_1 - 0.0466696036f * bt_2 - 0.280378776f * y5 + 0.0488757551f * bt_3 + 0.56307023f * bt_4 - 0.405320548f * y10 - 0.717730248f * bt_5 + 0.406985448f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 11UL;
    const float v = 0.402749292f * y0 + 0.697476416f * bt_0 - 0.553093481f * bt_1 + 0.21308979f * bt_2 - 0.243839892f * y5 + 0.407231999f * bt_3 + 0.536871359f * bt_4 + 0.355107966f * y10 + 0.634151427f * bt_5 - 0.514017366f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 12UL;
    const float v = 0.900391449f * y0 - 0.4161229f * bt_0 + 0.126524236f * bt_1 - 0.0113397236f * bt_2 - 0.900761474f * y5 + 0.00989528643f * bt_3 + 0.123986221f * bt_4 - 0.817498055f * y10 + 0.561774537f * bt_5 + 0.81786808f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 13UL;
    const float v = 0.243455232f * y0 - 0.21734434f * bt_0 + 0.253979191f * bt_1 + 0.910486441f * bt_2 - 0.958456337f * y5 + 0.0369579152f * bt_3 - 0.18098895f * bt_4 + 0.914053008f * y10 - 0.31406334f * bt_5 - 0.199051903f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 14UL;
    const float v = 0.882339253f * y0 - 0.258397793f * bt_0 + 0.182385f * bt_1 - 0.348487782f * bt_2 + 0.147998504f * y5 + 0.91029268f * bt_3 - 0.287566098f * bt_4 - 0.195973036f * y10 - 0.315749137f * bt_5 - 0.834364721f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const ulong off = aos_base + 15UL;
    const float v = 0.00147180456f * bt_15 - 0.0844639564f * bt_16 - 0.996425448f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

kernel void wb_polar_pack_cl31_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* sum_sq_buf [[buffer(2)]],
    constant WbPolarPackParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.R, C = p.C;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float fnorm = sqrt(16.0f * max(sum_sq_buf[0], 0.0f));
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
  const float x8 = inv_f * float(src[8UL * plane + pos]);
  const float x9 = inv_f * float(src[9UL * plane + pos]);
  const float x10 = inv_f * float(src[10UL * plane + pos]);
  const float x11 = inv_f * float(src[11UL * plane + pos]);
  const float x12 = inv_f * float(src[12UL * plane + pos]);
  const float x13 = inv_f * float(src[13UL * plane + pos]);
  const float x14 = inv_f * float(src[14UL * plane + pos]);
  const float x15 = inv_f * float(src[15UL * plane + pos]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(-0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(-0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14);
}

kernel void wb_polar_unpack_cl31_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WbGemmParams& p [[buffer(2)]],  // M=rows, N=cols, alpha, beta
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N;
  const uint r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const ulong plane = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  const float y0 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y1 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y2 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y3 = src[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y4 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y5 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y6 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y7 = src[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y8 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y9 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y10 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y11 = src[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float y12 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)];
  const float y13 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)];
  const float y14 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)];
  const float y15 = src[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)];
  const float bt_0 = y1 + y4;
  const float bt_1 = y2 + y8;
  const float bt_2 = y3 + y12;
  const float bt_3 = y6 + y9;
  const float bt_4 = y7 + y13;
  const float bt_5 = y11 + y14;
  const float bt_6 = y1 - y4;
  const float bt_7 = y2 - y8;
  const float bt_8 = y3 - y12;
  const float bt_9 = y6 - y9;
  const float bt_10 = y7 - y13;
  const float bt_11 = y11 - y14;
  const float bt_12 = bt_6 + bt_11;
  const float bt_13 = bt_7 - bt_10;
  const float bt_14 = bt_8 + bt_9;
  const float bt_15 = bt_6 - bt_11;
  const float bt_16 = bt_7 + bt_10;
  const float bt_17 = bt_8 - bt_9;
  {
    const ulong off = 0UL * plane + pos;
    const float v = 0.25f * y0 + 0.25f * y5 + 0.25f * y10 + 0.25f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 1UL * plane + pos;
    const float v = 0.0828642061f * y0 + 0.0524672704f * bt_0 + 0.0831282267f * bt_1 + 0.214407105f * bt_2 + 0.232927018f * y5 - 0.0422178835f * bt_3 - 0.0609084561f * bt_4 - 0.222792278f * y10 + 0.0645828857f * bt_5 - 0.0929989464f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 2UL * plane + pos;
    const float v = 0.232250959f * y0 - 0.0439524309f * bt_0 - 0.0589476414f * bt_1 - 0.0561502583f * bt_2 - 0.0131081846f * y5 - 0.234234726f * bt_3 + 0.0743670128f * bt_4 + 0.00372787002f * y10 - 0.0643845621f * bt_5 - 0.222870644f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 3UL * plane + pos;
    const float v = -0.0314261415f * bt_12 - 0.12267569f * bt_13 - 0.215552946f * bt_14;
    dst[off] = v;
  }
  {
    const ulong off = 4UL * plane + pos;
    const float v = -0.0411462692f * y0 - 0.142426899f * bt_0 - 0.16531977f * bt_1 + 0.114851804f * bt_2 + 0.0898508747f * y5 + 0.0752724303f * bt_3 + 0.168746734f * bt_4 - 0.113356534f * y10 - 0.129049336f * bt_5 + 0.0646519289f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 5UL * plane + pos;
    const float v = 0.141399602f * bt_12 - 0.187367899f * bt_13 + 0.086019898f * bt_14;
    dst[off] = v;
  }
  {
    const ulong off = 6UL * plane + pos;
    const float v = -0.203761012f * bt_12 - 0.111103309f * bt_13 + 0.0929381757f * bt_14;
    dst[off] = v;
  }
  {
    const ulong off = 7UL * plane + pos;
    const float v = -0.193726477f * bt_15 + 0.157430135f * bt_16 - 0.0136310243f * bt_17;
    dst[off] = v;
  }
  {
    const ulong off = 8UL * plane + pos;
    const float v = 0.158018723f * bt_15 + 0.193054054f * bt_16 - 0.0161311983f * bt_17;
    dst[off] = v;
  }
  {
    const ulong off = 9UL * plane + pos;
    const float v = -0.0835216347f * y0 - 0.118556091f * bt_0 + 0.202895871f * bt_1 - 0.0173739836f * bt_2 + 0.0829218419f * y5 + 0.0170469389f * bt_3 + 0.203169445f * bt_4 + 0.102290085f * y10 + 0.102856239f * bt_5 - 0.101690292f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 10UL * plane + pos;
    const float v = 0.0696784687f * y0 + 0.193963724f * bt_0 + 0.141020767f * bt_1 - 0.0116674009f * bt_2 - 0.0700946939f * y5 + 0.0122189388f * bt_3 + 0.140767558f * bt_4 - 0.101330137f * y10 - 0.179432562f * bt_5 + 0.101746362f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 11UL * plane + pos;
    const float v = 0.100687323f * y0 + 0.174369104f * bt_0 - 0.13827337f * bt_1 + 0.0532724475f * bt_2 - 0.0609599729f * y5 + 0.101808f * bt_3 + 0.13421784f * bt_4 + 0.0887769915f * y10 + 0.158537857f * bt_5 - 0.128504341f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 12UL * plane + pos;
    const float v = 0.225097862f * y0 - 0.104030725f * bt_0 + 0.031631059f * bt_1 - 0.00283493089f * bt_2 - 0.225190368f * y5 + 0.00247382161f * bt_3 + 0.0309965554f * bt_4 - 0.204374514f * y10 + 0.140443634f * bt_5 + 0.20446702f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 13UL * plane + pos;
    const float v = 0.0608638079f * y0 - 0.0543360851f * bt_0 + 0.0634947977f * bt_1 + 0.22762161f * bt_2 - 0.239614084f * y5 + 0.0092394788f * bt_3 - 0.0452472375f * bt_4 + 0.228513252f * y10 - 0.078515835f * bt_5 - 0.0497629757f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 14UL * plane + pos;
    const float v = 0.220584813f * y0 - 0.0645994482f * bt_0 + 0.0455962501f * bt_1 - 0.0871219455f * bt_2 + 0.0369996259f * y5 + 0.22757317f * bt_3 - 0.0718915245f * bt_4 - 0.048993259f * y10 - 0.0789372844f * bt_5 - 0.20859118f * y15;
    dst[off] = v;
  }
  {
    const ulong off = 15UL * plane + pos;
    const float v = 0.00036795114f * bt_15 - 0.0211159891f * bt_16 - 0.249106362f * bt_17;
    dst[off] = v;
  }
}

kernel void wb_phi_pack_cl31_f32(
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
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(-0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(-0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14);
}

kernel void wb_phi_pack_cl31_f32_to_f16(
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
  const float x8 = float(src[8UL * plane + pos]);
  const float x9 = float(src[9UL * plane + pos]);
  const float x10 = float(src[10UL * plane + pos]);
  const float x11 = float(src[11UL * plane + pos]);
  const float x12 = float(src[12UL * plane + pos]);
  const float x13 = float(src[13UL * plane + pos]);
  const float x14 = float(src[14UL * plane + pos]);
  const float x15 = float(src[15UL * plane + pos]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(-0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(-0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = half(0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = half(-0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = half(0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = half(x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14);
}

kernel void wb_spinor_polar_pack_cl31_f32(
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
  const float x8 = inv_f * float(src[8UL * plane + pos]);
  const float x9 = inv_f * float(src[9UL * plane + pos]);
  const float x10 = inv_f * float(src[10UL * plane + pos]);
  const float x11 = inv_f * float(src[11UL * plane + pos]);
  const float x12 = inv_f * float(src[12UL * plane + pos]);
  const float x13 = inv_f * float(src[13UL * plane + pos]);
  const float x14 = inv_f * float(src[14UL * plane + pos]);
  const float x15 = inv_f * float(src[15UL * plane + pos]);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 0UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(-0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 1UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(-0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14);
  dst[0UL * plane + (ulong(r) * 4UL + 2UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 0UL)] = float(0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 1UL)] = float(-0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 2UL)] = float(0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15);
  dst[0UL * plane + (ulong(r) * 4UL + 3UL) * (ulong(C) * 4UL) + (ulong(c) * 4UL + 3UL)] = float(x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14);
}

// ============================================================================
// Phase 8 (v0.8): HERK / HERSQ / AOL / Fused Polar Express for `r` (d=1)
// ============================================================================

kernel void wb_polar_init_r_f32_f16(
    device const float* W [[buffer(0)]],
    device const float* sum_sq_buf [[buffer(1)]],
    device float* X_f [[buffer(2)]],
    device half* X_h [[buffer(3)]],
    constant WbPolarStepParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = 1UL * ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= total) return;
  const float fnorm = sqrt(1.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-7f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  X_h[gid] = half(v);
}

kernel void wb_polar_init_r_f32(
    device const float* W [[buffer(0)]],
    device const float* sum_sq_buf [[buffer(1)]],
    device float* X_f [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = 1UL * ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= total) return;
  const float fnorm = sqrt(1.0f * max(sum_sq_buf[0], 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-7f));
  X_f[gid] = W[gid] * inv_f;
}

kernel void wb_polar_aol_scales_r_f32(
    device const float* A0 [[buffer(0)]],
    device float* s_out [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint G = p.M;
  const uint row = tgid;
  if (row >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  const ulong row_base = ulong(row) * ulong(G);
  float acc = 0.0f;
  for (uint j = tid; j < G; j += 256u) {
    const ulong off = row_base + ulong(j);
    float n2 = 0.0f;
    { const float v = A0[0UL * strideA + off]; n2 += v * v; }
    acc += sqrt(n2);
  }
  threadgroup float sh[256];
  sh[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const float r_i = sh[0];
    s_out[row] = (r_i > 1e-12f) ? (rsqrt(r_i) / p.safety) : 0.0f;
  }
}

kernel void wb_polar_aol_apply_a_r_f32(
    device float* A_f [[buffer(0)]],
    device const float* s [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const ulong strideA = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  { const ulong off = 0UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; }
}

kernel void wb_polar_aol_apply_x_r_f32(
    device float* X_f [[buffer(0)]],
    device const float* s [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0u) ? s[r] : s[c];
  const ulong strideX = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  { const ulong off = 0UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; }
}

kernel void wb_polar_aol_apply_a_r_f32_f16(
    device float* A_f [[buffer(0)]],
    device half* A_h [[buffer(1)]],
    device const float* s [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const ulong strideA = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  { const ulong off = 0UL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; A_h[off] = half(v); }
}

kernel void wb_polar_aol_apply_x_r_f32_f16(
    device float* X_f [[buffer(0)]],
    device half* X_h [[buffer(1)]],
    device const float* s [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint R = p.M, C = p.N, r = gid.y, c = gid.x;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0u) ? s[r] : s[c];
  const ulong strideX = ulong(R) * ulong(C);
  const ulong pos = ulong(r) * ulong(C) + ulong(c);
  { const ulong off = 0UL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; X_h[off] = half(v); }
}

#if __METAL_VERSION__ >= 400

kernel void wb_syrk_r_fp32(
    device float* X [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideX = ulong(G) * ulong(K);
  const ulong strideA = ulong(G) * ulong(G);
  if (p.tall == 0u) {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, row0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, col0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    bool has_neg = false;
    switch (plane_out) {
      case 0: {
        { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
        break;
      }
    }
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
      }
    }
  }
  } else {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(row0, 0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(col0, 0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    bool has_neg = false;
    switch (plane_out) {
      case 0: {
        { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
        break;
      }
    }
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
      }
    }
  }
  }
}

kernel void wb_hersq_r_fp32(
    device float* A [[buffer(0)]],
    device float* A2_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  bool has_neg = false;
  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      break;
    }
  }
  if (has_neg) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A2_f[off_u] = v;
        A2_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A2_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_b_r_fp32(
    device float* A_f [[buffer(0)]],
    device float* B_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  bool has_neg = false;
  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      break;
    }
  }
  auto tAf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
  auto cA = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  cA.load(tAf.slice(col0, row0));
  const float b_t = p.b_t, c_t = p.c_t;
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float a2 = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = b_t * cA[i] + c_t * a2;
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        B_f[off_u] = v;
        B_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        B_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_x_r_fp32(
    device float* B_f [[buffer(0)]],
    device float* X_fi [[buffer(1)]],
    device float* X_fo [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const ulong strideX = ulong(M) * ulong(N);
  const ulong strideB = ulong(K) * ulong(K);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  const bool is_tall = (p.tall != 0u);
  device float* L_buf = is_tall ? X_fi : B_f;
  device float* R_buf = is_tall ? B_f : X_fi;
  const ulong strideL = is_tall ? strideX : strideB;
  const ulong strideR = is_tall ? strideB : strideX;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(L_buf + ulong(comp) * strideL, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(R_buf + ulong(comp) * strideR, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  bool has_neg = false;
  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      break;
    }
  }
  auto tXfo = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fo + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  const float a_t = p.a_t;
  auto cX = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (a_t != 0.0f) {
    auto tXfi = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fi + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
    cX.load(tXfi.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float bx = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (a_t == 0.0f) ? bx : (a_t * cX[i] + bx);
    }
  }
  c_pos.store(tXfo.slice(col0, row0));
}

kernel void wb_syrk_r_m4_fp16(
    device half* X [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    device half* A_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideX = ulong(G) * ulong(K);
  const ulong strideA = ulong(G) * ulong(G);
  if (p.tall == 0u) {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, row0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(K, G));
      return t.slice(0, col0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    bool has_neg = false;
    switch (plane_out) {
      case 0: {
        { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
        break;
      }
    }
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
        A_h[off_u] = half(v);
        A_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
        A_h[off_d] = half(v);
      }
    }
  }
  } else {
    constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
    auto mkA = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(row0, 0);
    };
    auto mkB = [&](int comp) {
      auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X + ulong(comp) * strideX, dextents<int32_t, 2>(G, K));
      return t.slice(col0, 0);
    };
    auto sA0 = mkA(0), sB0 = mkB(0);
    auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    bool has_neg = false;
    switch (plane_out) {
      case 0: {
        { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
        break;
      }
    }
    if (has_neg) {
      #pragma clang loop unroll(full)
      for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
        if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
    }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A_f[off_u] = v;
        A_f[off_l] = mv;
        A_h[off_u] = half(v);
        A_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A_f[off_d] = v;
        A_h[off_d] = half(v);
      }
    }
  }
  }
}

kernel void wb_hersq_r_m4_fp16(
    device half* A [[buffer(0)]],
    device float* A2_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  bool has_neg = false;
  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      break;
    }
  }
  if (has_neg) {
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_pos.get_capacity(); ++i)
      if (c_pos.is_valid_element(i)) c_pos[i] -= c_neg[i];
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        A2_f[off_u] = v;
        A2_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        A2_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_b_r_m4_fp16(
    device half* A_h [[buffer(0)]],
    device float* A_f [[buffer(1)]],
    device half* B_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_h + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_h + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  bool has_neg = false;
  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      break;
    }
  }
  auto tAf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
  auto cA = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  cA.load(tAf.slice(col0, row0));
  const float b_t = p.b_t, c_t = p.c_t;
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float a2 = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = b_t * cA[i] + c_t * a2;
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        B_h[off_u] = half(v);
        B_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx]) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        B_h[off_d] = half(v);
      }
    }
  }
}

kernel void wb_polar_x_r_m4_fp16(
    device half* B_h [[buffer(0)]],
    device half* X_hi [[buffer(1)]],
    device float* X_fi [[buffer(2)]],
    device float* X_fo [[buffer(3)]],
    device half* X_ho [[buffer(4)]],
    constant WbPolarStepParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const int row0 = int(tgid.y) * 64, col0 = int(tgid.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const ulong strideX = ulong(M) * ulong(N);
  const ulong strideB = ulong(K) * ulong(K);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  const bool is_tall = (p.tall != 0u);
  device half* L_buf = is_tall ? X_hi : B_h;
  device half* R_buf = is_tall ? B_h : X_hi;
  const ulong strideL = is_tall ? strideX : strideB;
  const ulong strideR = is_tall ? strideB : strideX;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(L_buf + ulong(comp) * strideL, dextents<int32_t, 2>(K, M));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(R_buf + ulong(comp) * strideR, dextents<int32_t, 2>(N, K));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  bool has_neg = false;
  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      break;
    }
  }
  auto tXfo = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fo + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  const float a_t = p.a_t;
  auto cX = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (a_t != 0.0f) {
    auto tXfi = tensor<device float, dextents<int32_t, 2>, tensor_inline>(X_fi + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
    cX.load(tXfi.slice(col0, row0));
  }
  auto tXho = tensor<device half, dextents<int32_t, 2>, tensor_inline>(X_ho + ulong(plane_out) * strideX, dextents<int32_t, 2>(N, M));
  auto cXh = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), half>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float bx = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      const float v = (a_t == 0.0f) ? bx : (a_t * cX[i] + bx);
      c_pos[i] = v;
      cXh[i] = half(v);
    }
  }
  c_pos.store(tXfo.slice(col0, row0));
  cXh.store(tXho.slice(col0, row0));
}

#endif  // __METAL_VERSION__ >= 400

// ============================================================================
// Phase 12 (v0.12): Gram Newton-Schulz Kernels for `r` (d=1)
// ============================================================================

kernel void wb_polar_add_eye_r_f32(
    device const float* Z_f [[buffer(0)]],
    device float* Q_f [[buffer(1)]],
    constant WbPolarStepParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const ulong strideG = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const ulong off = 0UL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; }
}

kernel void wb_polar_add_eye_r_f32_f16(
    device const float* Z_f [[buffer(0)]],
    device float* Q_f [[buffer(1)]],
    device half* Q_h [[buffer(2)]],
    constant WbPolarStepParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint G = p.M, r = gid.y, c = gid.x;
  if (r >= G || c >= G) return;
  const ulong strideG = ulong(G) * ulong(G);
  const ulong pos = ulong(r) * ulong(G) + ulong(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const ulong off = 0UL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; Q_h[off] = half(v); }
}

#if __METAL_VERSION__ >= 400

kernel void wb_polar_sym_mm_add_r_fp32(
    device float* P_in [[buffer(0)]],
    device float* Q_in [[buffer(1)]],
    device float* C_f [[buffer(2)]],
    device float* Out_f [[buffer(3)]],
    constant WbPolarStepParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(P_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Q_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  bool has_neg = false;
  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      break;
    }
  }
  const float b_t = p.b_t, c_t = p.c_t;
  auto cC = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (b_t != 0.0f) {
    auto tCf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
    cC.load(tCf.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float pq = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (b_t == 0.0f) ? (c_t * pq) : (b_t * cC[i] + c_t * pq);
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        Out_f[off_u] = v;
        Out_f[off_l] = mv;
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        Out_f[off_d] = v;
      }
    }
  }
}

kernel void wb_polar_sym_mm_add_r_m4_fp16(
    device half* P_in [[buffer(0)]],
    device half* Q_in [[buffer(1)]],
    device float* C_f [[buffer(2)]],
    device float* Out_f [[buffer(3)]],
    device half* Out_h [[buffer(4)]],
    constant WbPolarStepParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int G = int(p.M);
  const int plane_out = int(tgid.z);
  if (plane_out >= 1) return;
  const uint nt = uint((G + 63) / 64);
  uint ty = 0u, rem = tgid.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= G || col0 >= G) return;
  const ulong strideA = ulong(G) * ulong(G);
  constexpr auto desc_mul = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_acc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroups<4>> op_mul;
  matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
  auto mkA = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(P_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(0, row0);
  };
  auto mkB = [&](int comp) {
    auto t = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_in + ulong(comp) * strideA, dextents<int32_t, 2>(G, G));
    return t.slice(col0, 0);
  };
  auto sA0 = mkA(0), sB0 = mkB(0);
  auto c_pos = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  auto c_neg = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  bool has_neg = false;
  switch (plane_out) {
    case 0: {
      { auto sA = mkA(0); auto sB = mkB(0); op_mul.run(sA, sB, c_pos); }
      break;
    }
  }
  const float b_t = p.b_t, c_t = p.c_t;
  auto cC = op_mul.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  if (b_t != 0.0f) {
    auto tCf = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C_f + ulong(plane_out) * strideA, dextents<int32_t, 2>(G, G));
    cC.load(tCf.slice(col0, row0));
  }
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < c_pos.get_capacity(); ++i) {
    if (c_pos.is_valid_element(i)) {
      const float pq = has_neg ? (c_pos[i] - c_neg[i]) : c_pos[i];
      c_pos[i] = (b_t == 0.0f) ? (c_t * pq) : (b_t * cC[i] + c_t * pq);
    }
  }
  threadgroup float sTile[64 * 64];
  auto tTile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      sTile, dextents<int32_t, 2>(64, 64));
  c_pos.store(tTile);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tid = int(sg_id) * 32 + int(lane);
  const ulong base_p = ulong(plane_out) * strideA;
  #pragma clang loop unroll(full)
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < G && gc < G) {
      if (tx > ty || gr < gc) {
        const float v = sTile[idx];
        const float mv = (plane_out == 0) ? v : -v;
        const ulong off_u = base_p + ulong(gr) * ulong(G) + ulong(gc);
        const ulong off_l = base_p + ulong(gc) * ulong(G) + ulong(gr);
        Out_f[off_u] = v;
        Out_f[off_l] = mv;
        Out_h[off_u] = half(v);
        Out_h[off_l] = half(mv);
      } else if (gr == gc) {
        const float v = (plane_out == 0) ? (sTile[idx] + p.diag_shift) : 0.0f;
        const ulong off_d = base_p + ulong(gr) * ulong(G) + ulong(gr);
        Out_f[off_d] = v;
        Out_h[off_d] = half(v);
      }
    }
  }
}

#endif  // __METAL_VERSION__ >= 400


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
