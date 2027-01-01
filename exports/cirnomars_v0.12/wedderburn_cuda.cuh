#pragma once
// ============================================================================
// wedderburn-gemm — Generated Zero-Dependency Portable NVIDIA CUDA Kernels
// Contract Version: v0.5-cuda (sm_70..sm_120: T4 / A100 / L4 / 4090 / H100 / B200)
// Zero external libraries (pure CUDA C++20: <cuda_runtime.h>, <cuda_fp16.h>, <mma.h>)
// ============================================================================

#include "wedderburn_abi.h"
#if !defined(WB_CUDA_HOST_MOCK)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(WB_CUDA_HOST_MOCK)
#if defined(WB_CUDA_HOST_MOCK_HAS_BF16)
#define WB_HAS_CUDA_BF16 1
#else
#define WB_HAS_CUDA_BF16 0
#endif
#elif !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
#define WB_HAS_CUDA_BF16 1
#else
#define WB_HAS_CUDA_BF16 0
#endif

// 128-bit aligned vector load/store (compiles to LDG.E.128 / STS.128 on nvcc; UB-free on host mock!)
#if defined(__CUDA_ARCH__)
__device__ __forceinline__ void wb_cu_ld128(__half* dst8, const __half* src8) {
  *reinterpret_cast<uint4*>(dst8) = *reinterpret_cast<const uint4*>(src8);
}
#if WB_HAS_CUDA_BF16
__device__ __forceinline__ void wb_cu_ld128(__nv_bfloat16* dst8, const __nv_bfloat16* src8) {
  *reinterpret_cast<uint4*>(dst8) = *reinterpret_cast<const uint4*>(src8);
}
#endif
#else
inline void wb_cu_ld128(__half* dst8, const __half* src8) {
  std::memcpy(dst8, src8, 16);
}
#if WB_HAS_CUDA_BF16
inline void wb_cu_ld128(__nv_bfloat16* dst8, const __nv_bfloat16* src8) {
  std::memcpy(dst8, src8, 16);
}
#endif
#endif

// CUDA Launch-Grid Helpers (prevents CTA/warp mismatch)
inline dim3 wb_cuda_grid_wmma(uint32_t M, uint32_t N, uint32_t z = 1U) {
  return dim3(wb_ceil_div(N, 64U), wb_ceil_div(M, 64U), z);
}
inline dim3 wb_cuda_block_wmma() { return dim3(128U, 1U, 1U); }  // 4 warps
inline dim3 wb_cuda_grid_fp32(uint32_t M, uint32_t N, uint32_t z = 1U) {
  return dim3(wb_ceil_div(N, 32U), wb_ceil_div(M, 32U), z);
}
inline dim3 wb_cuda_block_fp32() { return dim3(16U, 16U, 1U); }  // 256 threads
inline dim3 wb_cuda_grid_2d(uint32_t cols, uint32_t rows) {
  return dim3(wb_ceil_div(cols, 32U), wb_ceil_div(rows, 8U), 1U);
}
inline dim3 wb_cuda_block_2d() { return dim3(32U, 8U, 1U); }
inline dim3 wb_cuda_grid_1d(uint32_t count) {
  return dim3(wb_ceil_div(count, 256U), 1U, 1U);
}
inline dim3 wb_cuda_block_1d() { return dim3(256U, 1U, 1U); }
inline dim3 wb_cuda_grid_herk_wmma(uint32_t G, uint32_t planes) {
  return dim3(wb_herk_tri_tiles(G, 64U), 1U, planes);
}
inline dim3 wb_cuda_grid_herk_fp32(uint32_t G, uint32_t planes) {
  return dim3(wb_herk_tri_tiles(G, 32U), 1U, planes);
}
inline dim3 wb_cuda_grid_aol_scales(uint32_t G) {
  return dim3(G, 1U, 1U);
}
inline dim3 wb_cuda_grid_nvfp4(uint32_t M, uint32_t N, uint32_t planes) {
  return wb_cuda_grid_fp32(M, N, planes);
}


// ============================================================================
// Phase 9 (v0.9): Blackwell sm_120a Native NVFP4_G16 (E2M1 + UE4M3, g=16 = 9 B/16)
//   - Guarded #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) public PTX ISA 8.7
//     mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//   - Bit-exact portable C++ fallback on pre-Blackwell & host-mock (0 silent no-ops!)
// ============================================================================
#if defined(__CUDACC__)
#define WB_CU_HD  __host__ __device__ __forceinline__
#define WB_CU_DEV __device__ __forceinline__
#else
#define WB_CU_HD  inline
#define WB_CU_DEV inline
#endif

WB_CU_HD float wb_e2m1_decode(uint8_t code) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = kMag[code & 7U];
  return (code & 8U) ? -m : m;
}

WB_CU_HD uint8_t wb_e2m1_encode(float v) {
  const uint8_t sign = (v < 0.0f) ? 8U : 0U;
  const float av = (v < 0.0f) ? -v : v;
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  uint8_t best = 0U;
  float bd = av;
  for (uint8_t i = 1U; i < 8U; ++i) {
    const float d = (av > kMag[i]) ? (av - kMag[i]) : (kMag[i] - av);
    if (d < bd) { bd = d; best = i; }
  }
  return uint8_t(sign | best);
}

// Unsigned E4M3FN (UE4M3): 4 exponent bits (bias 7), 3 mantissa bits, max 448.0, 0x7F = NaN
WB_CU_HD float wb_ue4m3_decode(uint8_t bits) {
  const uint32_t u = uint32_t(bits & 0x7FU);
  if (u == 0U || u == 0x7FU) return 0.0f;
  const uint32_t exp = (u >> 3) & 0xFU;
  const uint32_t mant = u & 7U;
  if (exp == 0U) return float(mant) * (1.0f / 512.0f);  // mant * 2^-9
  const float base = 1.0f + float(mant) * 0.125f;
  const int32_t e = int32_t(exp) - 7;
  // Exact power of two via IEEE-754 bit construction (zero ldexp dependency on device)
  const uint32_t p2_bits = uint32_t(e + 127) << 23;
  float p2 = 1.0f;
  std::memcpy(&p2, &p2_bits, 4);
  return base * p2;
}

WB_CU_HD uint8_t wb_ue4m3_encode(float v) {
  if (!(v > 0.0f)) return 0U;
  if (v >= 448.0f) return 0x7EU;  // max finite UE4M3 = 1.75 * 2^8 = 448.0
  uint8_t best = 0U;
  float bd = v;
  for (uint32_t u = 1U; u < 0x7FU; ++u) {
    const float dec = wb_ue4m3_decode(uint8_t(u));
    const float d = (v > dec) ? (v - dec) : (dec - v);
    if (d < bd) { bd = d; best = uint8_t(u); }
  }
  return best;
}

// Host NVFP4_G16 quantizer: packs [K, N] -> transposed [N, K_pad/2] E2M1 nibbles + [N, K_pad/16] UE4M3 scales
// Exact 9 bytes per 16 weights + 1 FP32 tensor macro scale!
inline float wb_nvfp4_quantize_matrix(const float* W_kn, size_t K, size_t N,
                                      uint8_t* out_qs, uint8_t* out_scales, size_t K_pad) {
  const size_t ng = K_pad / 16U;
  float gmax = 0.0f;
  for (size_t i = 0; i < K * N; ++i) {
    const float av = (W_kn[i] < 0.0f) ? -W_kn[i] : W_kn[i];
    if (av > gmax) gmax = av;
  }
  if (gmax == 0.0f) {
    std::memset(out_qs, 0, N * (K_pad / 2U));
    std::memset(out_scales, 0, N * ng);
    return 0.0f;
  }
  // Map global max to ~240.0 * 6.0 so every group scale lives cleanly in normal UE4M3 range
  const float tensor_scale = gmax / (240.0f * 6.0f);
  const float inv_ts = 1.0f / tensor_scale;
  for (size_t n = 0; n < N; ++n) {
    for (size_t g = 0; g < ng; ++g) {
      const size_t k0 = g * 16U;
      float am = 0.0f;
      for (size_t j = 0; j < 16U; ++j) {
        if (k0 + j < K) {
          const float av = std::abs(W_kn[(k0 + j) * N + n]);
          if (av > am) am = av;
        }
      }
      const uint8_t s_u8 = wb_ue4m3_encode((am * inv_ts) / 6.0f);
      out_scales[n * ng + g] = s_u8;
      const float gsc = wb_ue4m3_decode(s_u8) * tensor_scale;
      uint8_t* dst = out_qs + (n * ng + g) * 8U;
      if (gsc > 0.0f) {
        const float inv_g = 1.0f / gsc;
        for (size_t j = 0; j < 8U; ++j) {
          const size_t k0_e = k0 + 2U * j;
          const size_t k1_e = k0_e + 1U;
          const uint8_t lo = (k0_e < K) ? wb_e2m1_encode(W_kn[k0_e * N + n] * inv_g) : 0U;
          const uint8_t hi = (k1_e < K) ? wb_e2m1_encode(W_kn[k1_e * N + n] * inv_g) : 0U;
          dst[j] = uint8_t(lo | (hi << 4));
        }
      } else {
        std::memset(dst, 0, 8);
      }
    }
  }
  return tensor_scale;
}

inline void wb_nvfp4_dequantize_fp64(const uint8_t* qs, const uint8_t* scales, float tensor_scale,
                                     size_t K, size_t N, size_t K_pad, double* W_kn_out) {
  const size_t ng = K_pad / 16U;
  for (size_t n = 0; n < N; ++n) {
    for (size_t g = 0; g < ng; ++g) {
      const double gsc = double(wb_ue4m3_decode(scales[n * ng + g])) * double(tensor_scale);
      const uint8_t* src = qs + (n * ng + g) * 8U;
      const size_t k0 = g * 16U;
      for (size_t j = 0; j < 8U; ++j) {
        const uint8_t b = src[j];
        if (k0 + 2U * j < K)      W_kn_out[(k0 + 2U * j) * N + n]      = gsc * double(wb_e2m1_decode(b & 0x0FU));
        if (k0 + 2U * j + 1U < K) W_kn_out[(k0 + 2U * j + 1U) * N + n] = gsc * double(wb_e2m1_decode(b >> 4));
      }
    }
  }
}

// Guarded Blackwell sm_120a PTX mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 primitive
// with bit-exact portable C++ fallback on pre-Blackwell / host-mock (ZERO silent no-ops!)
WB_CU_DEV void wb_ptx_mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint16_t bidA, uint16_t tidA,
    uint32_t sfb, uint16_t bidB, uint16_t tidB) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "%14, {%15, %16}, %17, {%18, %19};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3),
        "r"(sfa), "h"(bidA), "h"(tidA),
        "r"(sfb), "h"(bidB), "h"(tidB));
#else
  // Bit-exact portable dot product across 2 packed 8-element E2M1 chunks (16 weights) using UE4M3 scales
  (void)bidA; (void)tidA; (void)bidB; (void)tidB;
  const float sa0 = wb_ue4m3_decode(uint8_t(sfa & 0xFFU));
  const float sa1 = wb_ue4m3_decode(uint8_t((sfa >> 8) & 0xFFU));
  const float sb0 = wb_ue4m3_decode(uint8_t(sfb & 0xFFU));
  const float sb1 = wb_ue4m3_decode(uint8_t((sfb >> 8) & 0xFFU));
  auto dot8 = [](uint32_t pa, uint32_t pb) {
    float s = 0.0f;
    for (int i = 0; i < 8; ++i) {
      s += wb_e2m1_decode(uint8_t((pa >> (4 * i)) & 0xFU)) * wb_e2m1_decode(uint8_t((pb >> (4 * i)) & 0xFU));
    }
    return s;
  };
  d0 = c0 + sa0 * sb0 * dot8(a0, b0) + sa1 * sb1 * dot8(a1, b1);
  d1 = c1 + sa0 * sb0 * dot8(a2, b0) + sa1 * sb1 * dot8(a3, b1);
  d2 = c2; d3 = c3;
#endif
}

__global__ void wb_cuda_cast_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, uint32_t count) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = __float2half(src[i]);
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_cast_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, uint32_t count) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16(src[i]);
}

__global__ void wb_cuda_rm_to_soa_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, WbBridgeParams p) {
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  const uint32_t D = p.n * p.K_a;
  if (r >= p.M || col >= D) return;
  const uint32_t comp = col / p.K_a, k = col - comp * p.K_a;
  dst[size_t(comp) * size_t(p.M) * size_t(p.K_a) + size_t(r) * size_t(p.K_a) + size_t(k)] = __float2bfloat16(src[size_t(r) * size_t(D) + size_t(col)]);
}
#endif

__global__ void wb_cuda_axpby_f32(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ dst, WbAxpbyParams p) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < p.count) dst[i] = p.a * x[i] + p.b * y[i];
}

__global__ void wb_cuda_sum_sq_part_f32(const float* __restrict__ src, float* __restrict__ partial, uint32_t count) {
  __shared__ float sdata[256];
  const uint32_t tid = threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  float acc = 0.0f;
  for (uint32_t i = blockIdx.x * blockDim.x + tid; i < count; i += stride) {
    const float v = src[i]; acc += v * v;
  }
  sdata[tid] = acc;
  __syncthreads();
  for (uint32_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0U) partial[blockIdx.x] = sdata[0];
}

__global__ void wb_cuda_sum_sq_final_f32(const float* __restrict__ partial, float* __restrict__ out_sum, uint32_t num_parts) {
  __shared__ float sdata[256];
  const uint32_t tid = threadIdx.x;
  sdata[tid] = (tid < num_parts) ? partial[tid] : 0.0f;
  __syncthreads();
  for (uint32_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0U) out_sum[0] = sdata[0];
}

__global__ void wb_cuda_rm_to_soa_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  const uint32_t D = p.n * p.K_a;
  if (r >= p.M || col >= D) return;
  const uint32_t comp = col / p.K_a, k = col - comp * p.K_a;
  dst[size_t(comp) * size_t(p.M) * size_t(p.K_a) + size_t(r) * size_t(p.K_a) + size_t(k)] = __float2half(src[size_t(r) * size_t(D) + size_t(col)]);
}

__global__ void wb_cuda_rm_to_soa_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  const uint32_t D = p.n * p.K_a;
  if (r >= p.M || col >= D) return;
  const uint32_t comp = col / p.K_a, k = col - comp * p.K_a;
  dst[size_t(comp) * size_t(p.M) * size_t(p.K_a) + size_t(r) * size_t(p.K_a) + size_t(k)] = src[size_t(r) * size_t(D) + size_t(col)];
}

__global__ void wb_cuda_soa_to_rm_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  const uint32_t D = p.n * p.K_a;
  if (r >= p.M || col >= D) return;
  const uint32_t comp = col / p.K_a, k = col - comp * p.K_a;
  const float v = src[size_t(comp) * size_t(p.M) * size_t(p.K_a) + size_t(r) * size_t(p.K_a) + size_t(k)];
  const size_t off = size_t(r) * size_t(D) + size_t(col);
  dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
}

__global__ void wb_cuda_spinor_rm_to_c2_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || k >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;
  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;
  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);
  dst[idx2 + 0] = __float2half(src[base + 0ULL * p.K_a]);
  dst[idx2 + 1] = __float2half(src[base + 2ULL * p.K_a]);
  dst[plane + idx2 + 0] = __float2half(src[base + 1ULL * p.K_a]);
  dst[plane + idx2 + 1] = __float2half(src[base + 3ULL * p.K_a]);
}

__global__ void wb_cuda_spinor_rm_to_c2_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || k >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;
  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;
  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);
  dst[idx2 + 0] = src[base + 0ULL * p.K_a];
  dst[idx2 + 1] = src[base + 2ULL * p.K_a];
  dst[plane + idx2 + 0] = src[base + 1ULL * p.K_a];
  dst[plane + idx2 + 1] = src[base + 3ULL * p.K_a];
}

__global__ void wb_cuda_c2_to_spinor_rm_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || k >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;
  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;
  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);
  const float vals[4] = {src[idx2 + 0], src[plane + idx2 + 0], src[idx2 + 1], src[plane + idx2 + 1]};
  for (uint32_t c = 0; c < 4U; ++c) {
    const size_t off = base + size_t(c) * size_t(p.K_a);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);
  }
}

// Phase 6B: CUDA Gauss 3M Spinor Bridges (RM [M, 4*K_s] <-> 3M [3, M, 2*K_s])
__global__ void wb_cuda_spinor_rm_to_3m_U_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || k >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;
  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;
  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);
  const float r0 = src[base + 0ULL * p.K_a], i0 = src[base + 1ULL * p.K_a];
  const float r1 = src[base + 2ULL * p.K_a], i1 = src[base + 3ULL * p.K_a];
  dst[0ULL * plane + idx2 + 0] = __float2half(r0); dst[0ULL * plane + idx2 + 1] = __float2half(r1);
  dst[1ULL * plane + idx2 + 0] = __float2half(i0); dst[1ULL * plane + idx2 + 1] = __float2half(i1);
  dst[2ULL * plane + idx2 + 0] = __float2half(r0 + i0); dst[2ULL * plane + idx2 + 1] = __float2half(r1 + i1);
}

__global__ void wb_cuda_spinor_rm_to_3m_W_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || k >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;
  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;
  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);
  const float r0 = src[base + 0ULL * p.K_a], i0 = src[base + 1ULL * p.K_a];
  const float r1 = src[base + 2ULL * p.K_a], i1 = src[base + 3ULL * p.K_a];
  dst[0ULL * plane + idx2 + 0] = __float2half(r0 - i0); dst[0ULL * plane + idx2 + 1] = __float2half(r1 - i1);
  dst[1ULL * plane + idx2 + 0] = __float2half(-r0 - i0); dst[1ULL * plane + idx2 + 1] = __float2half(-r1 - i1);
  dst[2ULL * plane + idx2 + 0] = __float2half(i0); dst[2ULL * plane + idx2 + 1] = __float2half(i1);
}

__global__ void wb_cuda_spinor_3m_W_to_rm_f32(const float* __restrict__ Q3, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || k >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;
  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;
  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);
  const float q0a = Q3[0ULL*plane + idx2 + 0], q0b = Q3[0ULL*plane + idx2 + 1];
  const float q1a = Q3[1ULL*plane + idx2 + 0], q1b = Q3[1ULL*plane + idx2 + 1];
  const float q2a = Q3[2ULL*plane + idx2 + 0], q2b = Q3[2ULL*plane + idx2 + 1];
  const float vals[4] = {q0a - q1a, q2a - q0a - q1a, q0b - q1b, q2b - q0b - q1b};
  for (uint32_t c = 0; c < 4U; ++c) {
    const size_t off = base + size_t(c) * size_t(p.K_a);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_spinor_3m_U_to_rm_f32(const float* __restrict__ Q3, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || k >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a) * 2ULL;
  const size_t idx2 = (size_t(r) * size_t(p.K_a) + size_t(k)) * 2ULL;
  const size_t base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(k);
  const float q0a = Q3[0ULL*plane + idx2 + 0], q0b = Q3[0ULL*plane + idx2 + 1];
  const float q1a = Q3[1ULL*plane + idx2 + 0], q1b = Q3[1ULL*plane + idx2 + 1];
  const float q2a = Q3[2ULL*plane + idx2 + 0], q2b = Q3[2ULL*plane + idx2 + 1];
  const float vals[4] = {q0a + q2a, q1a + q2a, q0b + q2b, q1b + q2b};
  for (uint32_t c = 0; c < 4U; ++c) {
    const size_t off = base + size_t(c) * size_t(p.K_a);
    dst[off] = (p.beta == 0.0f) ? (p.alpha * vals[c]) : (p.alpha * vals[c] + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_batch_gemm_nn_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32;
  const int col0 = int(blockIdx.x) * 32;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const float* Ap = A + b * size_t(M) * size_t(K);
  const float* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  __shared__ float sA[32][33];
  __shared__ float sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);  // 16x16 = 256 threads
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  for (int k0 = 0; k0 < K; k0 += 32) {
    for (int dy = 0; dy < 32; dy += 16) {
      for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? Ap[size_t(grA) * size_t(K) + size_t(gkA)] : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : 0.0f;
      }
    }
    __syncthreads();
    for (int kk = 0; kk < 32; ++kk) {
      const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
      const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
      acc00 += a0 * b0; acc01 += a0 * b1;
      acc10 += a1 * b0; acc11 += a1 * b1;
    }
    __syncthreads();
  }
  const int rs[2] = {row0 + ty, row0 + ty + 16};
  const int cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      if (rs[i] < M && cs[j] < N) {
        const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
        const float v = vs[i * 2 + j];
        Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
      }
    }
  }
}

__global__ void wb_cuda_batch_gemm_nt_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32;
  const int col0 = int(blockIdx.x) * 32;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const float* Ap = A + b * size_t(M) * size_t(K);
  const float* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  __shared__ float sA[32][33];
  __shared__ float sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);  // 16x16 = 256 threads
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  for (int k0 = 0; k0 < K; k0 += 32) {
    for (int dy = 0; dy < 32; dy += 16) {
      for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? Ap[size_t(grA) * size_t(K) + size_t(gkA)] : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : 0.0f;
      }
    }
    __syncthreads();
    for (int kk = 0; kk < 32; ++kk) {
      const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
      const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
      acc00 += a0 * b0; acc01 += a0 * b1;
      acc10 += a1 * b0; acc11 += a1 * b1;
    }
    __syncthreads();
  }
  const int rs[2] = {row0 + ty, row0 + ty + 16};
  const int cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      if (rs[i] < M && cs[j] < N) {
        const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
        const float v = vs[i * 2 + j];
        Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
      }
    }
  }
}

__global__ void wb_cuda_batch_gemm_tn_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32;
  const int col0 = int(blockIdx.x) * 32;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const float* Ap = A + b * size_t(M) * size_t(K);
  const float* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  __shared__ float sA[32][33];
  __shared__ float sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);  // 16x16 = 256 threads
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  for (int k0 = 0; k0 < K; k0 += 32) {
    for (int dy = 0; dy < 32; dy += 16) {
      for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? Ap[size_t(gkA) * size_t(M) + size_t(grA)] : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : 0.0f;
      }
    }
    __syncthreads();
    for (int kk = 0; kk < 32; ++kk) {
      const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
      const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
      acc00 += a0 * b0; acc01 += a0 * b1;
      acc10 += a1 * b0; acc11 += a1 * b1;
    }
    __syncthreads();
  }
  const int rs[2] = {row0 + ty, row0 + ty + 16};
  const int cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      if (rs[i] < M && cs[j] < N) {
        const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
        const float v = vs[i * 2 + j];
        Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
      }
    }
  }
}

__global__ void wb_cuda_batch_gemm_nn_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64;
  const int col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const __half* Ap = A + b * size_t(M) * size_t(K);
  const __half* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);  // 128 threads = 4 warps
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  alignas(16) __shared__ __half sA[2][64][24];  // 16B aligned (stride 48B)
  alignas(16) __shared__ __half sB[2][16][72];  // 16B aligned (stride 144B)
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  const bool fast_vec = (row0 + 64 <= M) && (col0 + 64 <= N) && ((K & 7) == 0) && ((N & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(Ap) & 15U) == 0U) && ((reinterpret_cast<uintptr_t>(Bp) & 15U) == 0U);
  auto load_tile = [&](int stage, int k0) {
    if (fast_vec && (k0 + 16 <= K)) {
      const int ar = tid >> 1, ac = (tid & 1) << 3;
      wb_cu_ld128(&sA[stage][ar][ac], Ap + size_t(row0 + ar) * size_t(K) + size_t(k0 + ac));
      const int br = tid >> 3, bc = (tid & 7) << 3;
      wb_cu_ld128(&sB[stage][br][bc], Bp + size_t(k0 + br) * size_t(N) + size_t(col0 + bc));
      return;
    }
    for (int step = 0; step < 8; ++step) {
      const int idx = tid + step * 128;
      const int ar = idx >> 4, ac = idx & 15;
      const int gr = row0 + ar, gk = k0 + ac;
      sA[stage][ar][ac] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
      const int br = idx >> 6, bc = idx & 63;
      const int gkB = k0 + br, gcB = col0 + bc;
      sB[stage][br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
    }
  };
  if (K > 0) load_tile(0, 0);
  __syncthreads();
  int cur = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int nxt = cur ^ 1;
    alignas(16) __half regA[8], regB[8];
    const int kn = k0 + 16;
    const bool vec_nxt = fast_vec && (kn + 16 <= K);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(regA, Ap + size_t(row0 + ar) * size_t(K) + size_t(kn + ac));
        const int br = tid >> 3, bc = (tid & 7) << 3;
        wb_cu_ld128(regB, Bp + size_t(kn + br) * size_t(N) + size_t(col0 + bc));
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          const int ar = idx >> 4, ac = idx & 15;
          const int gr = row0 + ar, gk = kn + ac;
          regA[step] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
          const int br = idx >> 6, bc = idx & 63;
          const int gkB = kn + br, gcB = col0 + bc;
          regB[step] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
        }
      }
    }
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
    nvcuda::wmma::load_matrix_sync(a0, &sA[cur][wy +  0][0], 24);
    nvcuda::wmma::load_matrix_sync(a1, &sA[cur][wy + 16][0], 24);
    nvcuda::wmma::load_matrix_sync(b0, &sB[cur][0][wx +  0], 72);
    nvcuda::wmma::load_matrix_sync(b1, &sB[cur][0][wx + 16], 72);
    nvcuda::wmma::mma_sync(c00, a0, b0, c00);
    nvcuda::wmma::mma_sync(c01, a0, b1, c01);
    nvcuda::wmma::mma_sync(c10, a1, b0, c10);
    nvcuda::wmma::mma_sync(c11, a1, b1, c11);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(&sA[nxt][ar][ac], regA);
        const int br = tid >> 3, bc = (tid & 7) << 3;
        wb_cu_ld128(&sB[nxt][br][bc], regB);
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          sA[nxt][idx >> 4][idx & 15] = regA[step];
          sB[nxt][idx >> 6][idx & 63] = regB[step];
        }
      }
    }
    __syncthreads();
    cur = nxt;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_batch_gemm_nt_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64;
  const int col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const __half* Ap = A + b * size_t(M) * size_t(K);
  const __half* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);  // 128 threads = 4 warps
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  alignas(16) __shared__ __half sA[2][64][24];  // 16B aligned (stride 48B)
  alignas(16) __shared__ __half sB[2][16][72];  // 16B aligned (stride 144B)
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  const bool fast_vec = (row0 + 64 <= M) && (col0 + 64 <= N) && ((K & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(Ap) & 15U) == 0U) && ((reinterpret_cast<uintptr_t>(Bp) & 15U) == 0U);
  auto load_tile = [&](int stage, int k0) {
    if (fast_vec && (k0 + 16 <= K)) {
      const int ar = tid >> 1, ac = (tid & 1) << 3;
      wb_cu_ld128(&sA[stage][ar][ac], Ap + size_t(row0 + ar) * size_t(K) + size_t(k0 + ac));
      // NT: load 8 contiguous K-elements from Bp[col0+gc, k0..k0+15] via LDG.128 into registers then transpose to sB
      alignas(16) __half tmpB[8];
      const int gc = tid >> 1, gk8 = (tid & 1) << 3;
      wb_cu_ld128(tmpB, Bp + size_t(col0 + gc) * size_t(K) + size_t(k0 + gk8));
      for (int q = 0; q < 8; ++q) sB[stage][gk8 + q][gc] = tmpB[q];
      return;
    }
    for (int step = 0; step < 8; ++step) {
      const int idx = tid + step * 128;
      const int ar = idx >> 4, ac = idx & 15;
      const int gr = row0 + ar, gk = k0 + ac;
      sA[stage][ar][ac] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
      const int br = idx >> 6, bc = idx & 63;
      const int gkB = k0 + br, gcB = col0 + bc;
      sB[stage][br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : hzero;
    }
  };
  if (K > 0) load_tile(0, 0);
  __syncthreads();
  int cur = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int nxt = cur ^ 1;
    alignas(16) __half regA[8], regB[8];
    const int kn = k0 + 16;
    const bool vec_nxt = fast_vec && (kn + 16 <= K);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(regA, Ap + size_t(row0 + ar) * size_t(K) + size_t(kn + ac));
        const int gc = tid >> 1, gk8 = (tid & 1) << 3;
        wb_cu_ld128(regB, Bp + size_t(col0 + gc) * size_t(K) + size_t(kn + gk8));
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          const int ar = idx >> 4, ac = idx & 15;
          const int gr = row0 + ar, gk = kn + ac;
          regA[step] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
          const int br = idx >> 6, bc = idx & 63;
          const int gkB = kn + br, gcB = col0 + bc;
          regB[step] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : hzero;
        }
      }
    }
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
    nvcuda::wmma::load_matrix_sync(a0, &sA[cur][wy +  0][0], 24);
    nvcuda::wmma::load_matrix_sync(a1, &sA[cur][wy + 16][0], 24);
    nvcuda::wmma::load_matrix_sync(b0, &sB[cur][0][wx +  0], 72);
    nvcuda::wmma::load_matrix_sync(b1, &sB[cur][0][wx + 16], 72);
    nvcuda::wmma::mma_sync(c00, a0, b0, c00);
    nvcuda::wmma::mma_sync(c01, a0, b1, c01);
    nvcuda::wmma::mma_sync(c10, a1, b0, c10);
    nvcuda::wmma::mma_sync(c11, a1, b1, c11);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(&sA[nxt][ar][ac], regA);
        const int gc = tid >> 1, gk8 = (tid & 1) << 3;
        for (int q = 0; q < 8; ++q) sB[nxt][gk8 + q][gc] = regB[q];
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          sA[nxt][idx >> 4][idx & 15] = regA[step];
          sB[nxt][idx >> 6][idx & 63] = regB[step];
        }
      }
    }
    __syncthreads();
    cur = nxt;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_batch_gemm_tn_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64;
  const int col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const __half* Ap = A + b * size_t(M) * size_t(K);
  const __half* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);  // 128 threads = 4 warps
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  alignas(16) __shared__ __half sA[2][64][24];  // 16B aligned (stride 48B)
  alignas(16) __shared__ __half sB[2][16][72];  // 16B aligned (stride 144B)
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  const bool fast_vec = false;
  auto load_tile = [&](int stage, int k0) {
    if (fast_vec && (k0 + 16 <= K)) {
      const int ar = tid >> 1, ac = (tid & 1) << 3;
      wb_cu_ld128(&sA[stage][ar][ac], Ap + size_t(row0 + ar) * size_t(K) + size_t(k0 + ac));
      const int br = tid >> 3, bc = (tid & 7) << 3;
      wb_cu_ld128(&sB[stage][br][bc], Bp + size_t(k0 + br) * size_t(N) + size_t(col0 + bc));
      return;
    }
    for (int step = 0; step < 8; ++step) {
      const int idx = tid + step * 128;
      const int ar = idx >> 4, ac = idx & 15;
      const int gr = row0 + ar, gk = k0 + ac;
      sA[stage][ar][ac] = (gr < M && gk < K) ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : hzero;
      const int br = idx >> 6, bc = idx & 63;
      const int gkB = k0 + br, gcB = col0 + bc;
      sB[stage][br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
    }
  };
  if (K > 0) load_tile(0, 0);
  __syncthreads();
  int cur = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int nxt = cur ^ 1;
    alignas(16) __half regA[8], regB[8];
    const int kn = k0 + 16;
    const bool vec_nxt = fast_vec && (kn + 16 <= K);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(regA, Ap + size_t(row0 + ar) * size_t(K) + size_t(kn + ac));
        const int br = tid >> 3, bc = (tid & 7) << 3;
        wb_cu_ld128(regB, Bp + size_t(kn + br) * size_t(N) + size_t(col0 + bc));
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          const int ar = idx >> 4, ac = idx & 15;
          const int gr = row0 + ar, gk = kn + ac;
          regA[step] = (gr < M && gk < K) ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : hzero;
          const int br = idx >> 6, bc = idx & 63;
          const int gkB = kn + br, gcB = col0 + bc;
          regB[step] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
        }
      }
    }
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
    nvcuda::wmma::load_matrix_sync(a0, &sA[cur][wy +  0][0], 24);
    nvcuda::wmma::load_matrix_sync(a1, &sA[cur][wy + 16][0], 24);
    nvcuda::wmma::load_matrix_sync(b0, &sB[cur][0][wx +  0], 72);
    nvcuda::wmma::load_matrix_sync(b1, &sB[cur][0][wx + 16], 72);
    nvcuda::wmma::mma_sync(c00, a0, b0, c00);
    nvcuda::wmma::mma_sync(c01, a0, b1, c01);
    nvcuda::wmma::mma_sync(c10, a1, b0, c10);
    nvcuda::wmma::mma_sync(c11, a1, b1, c11);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(&sA[nxt][ar][ac], regA);
        const int br = tid >> 3, bc = (tid & 7) << 3;
        wb_cu_ld128(&sB[nxt][br][bc], regB);
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          sA[nxt][idx >> 4][idx & 15] = regA[step];
          sB[nxt][idx >> 6][idx & 63] = regB[step];
        }
      }
    }
    __syncthreads();
    cur = nxt;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_batch_gemm_nn_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64;
  const int col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const __nv_bfloat16* Ap = A + b * size_t(M) * size_t(K);
  const __nv_bfloat16* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);  // 128 threads = 4 warps
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  alignas(16) __shared__ __nv_bfloat16 sA[2][64][24];  // 16B aligned (stride 48B)
  alignas(16) __shared__ __nv_bfloat16 sB[2][16][72];  // 16B aligned (stride 144B)
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  const bool fast_vec = (row0 + 64 <= M) && (col0 + 64 <= N) && ((K & 7) == 0) && ((N & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(Ap) & 15U) == 0U) && ((reinterpret_cast<uintptr_t>(Bp) & 15U) == 0U);
  auto load_tile = [&](int stage, int k0) {
    if (fast_vec && (k0 + 16 <= K)) {
      const int ar = tid >> 1, ac = (tid & 1) << 3;
      wb_cu_ld128(&sA[stage][ar][ac], Ap + size_t(row0 + ar) * size_t(K) + size_t(k0 + ac));
      const int br = tid >> 3, bc = (tid & 7) << 3;
      wb_cu_ld128(&sB[stage][br][bc], Bp + size_t(k0 + br) * size_t(N) + size_t(col0 + bc));
      return;
    }
    for (int step = 0; step < 8; ++step) {
      const int idx = tid + step * 128;
      const int ar = idx >> 4, ac = idx & 15;
      const int gr = row0 + ar, gk = k0 + ac;
      sA[stage][ar][ac] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
      const int br = idx >> 6, bc = idx & 63;
      const int gkB = k0 + br, gcB = col0 + bc;
      sB[stage][br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
    }
  };
  if (K > 0) load_tile(0, 0);
  __syncthreads();
  int cur = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int nxt = cur ^ 1;
    alignas(16) __nv_bfloat16 regA[8], regB[8];
    const int kn = k0 + 16;
    const bool vec_nxt = fast_vec && (kn + 16 <= K);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(regA, Ap + size_t(row0 + ar) * size_t(K) + size_t(kn + ac));
        const int br = tid >> 3, bc = (tid & 7) << 3;
        wb_cu_ld128(regB, Bp + size_t(kn + br) * size_t(N) + size_t(col0 + bc));
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          const int ar = idx >> 4, ac = idx & 15;
          const int gr = row0 + ar, gk = kn + ac;
          regA[step] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
          const int br = idx >> 6, bc = idx & 63;
          const int gkB = kn + br, gcB = col0 + bc;
          regB[step] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
        }
      }
    }
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
    nvcuda::wmma::load_matrix_sync(a0, &sA[cur][wy +  0][0], 24);
    nvcuda::wmma::load_matrix_sync(a1, &sA[cur][wy + 16][0], 24);
    nvcuda::wmma::load_matrix_sync(b0, &sB[cur][0][wx +  0], 72);
    nvcuda::wmma::load_matrix_sync(b1, &sB[cur][0][wx + 16], 72);
    nvcuda::wmma::mma_sync(c00, a0, b0, c00);
    nvcuda::wmma::mma_sync(c01, a0, b1, c01);
    nvcuda::wmma::mma_sync(c10, a1, b0, c10);
    nvcuda::wmma::mma_sync(c11, a1, b1, c11);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(&sA[nxt][ar][ac], regA);
        const int br = tid >> 3, bc = (tid & 7) << 3;
        wb_cu_ld128(&sB[nxt][br][bc], regB);
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          sA[nxt][idx >> 4][idx & 15] = regA[step];
          sB[nxt][idx >> 6][idx & 63] = regB[step];
        }
      }
    }
    __syncthreads();
    cur = nxt;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_batch_gemm_nt_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64;
  const int col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const __nv_bfloat16* Ap = A + b * size_t(M) * size_t(K);
  const __nv_bfloat16* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);  // 128 threads = 4 warps
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  alignas(16) __shared__ __nv_bfloat16 sA[2][64][24];  // 16B aligned (stride 48B)
  alignas(16) __shared__ __nv_bfloat16 sB[2][16][72];  // 16B aligned (stride 144B)
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  const bool fast_vec = (row0 + 64 <= M) && (col0 + 64 <= N) && ((K & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(Ap) & 15U) == 0U) && ((reinterpret_cast<uintptr_t>(Bp) & 15U) == 0U);
  auto load_tile = [&](int stage, int k0) {
    if (fast_vec && (k0 + 16 <= K)) {
      const int ar = tid >> 1, ac = (tid & 1) << 3;
      wb_cu_ld128(&sA[stage][ar][ac], Ap + size_t(row0 + ar) * size_t(K) + size_t(k0 + ac));
      // NT: load 8 contiguous K-elements from Bp[col0+gc, k0..k0+15] via LDG.128 into registers then transpose to sB
      alignas(16) __nv_bfloat16 tmpB[8];
      const int gc = tid >> 1, gk8 = (tid & 1) << 3;
      wb_cu_ld128(tmpB, Bp + size_t(col0 + gc) * size_t(K) + size_t(k0 + gk8));
      for (int q = 0; q < 8; ++q) sB[stage][gk8 + q][gc] = tmpB[q];
      return;
    }
    for (int step = 0; step < 8; ++step) {
      const int idx = tid + step * 128;
      const int ar = idx >> 4, ac = idx & 15;
      const int gr = row0 + ar, gk = k0 + ac;
      sA[stage][ar][ac] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
      const int br = idx >> 6, bc = idx & 63;
      const int gkB = k0 + br, gcB = col0 + bc;
      sB[stage][br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : hzero;
    }
  };
  if (K > 0) load_tile(0, 0);
  __syncthreads();
  int cur = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int nxt = cur ^ 1;
    alignas(16) __nv_bfloat16 regA[8], regB[8];
    const int kn = k0 + 16;
    const bool vec_nxt = fast_vec && (kn + 16 <= K);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(regA, Ap + size_t(row0 + ar) * size_t(K) + size_t(kn + ac));
        const int gc = tid >> 1, gk8 = (tid & 1) << 3;
        wb_cu_ld128(regB, Bp + size_t(col0 + gc) * size_t(K) + size_t(kn + gk8));
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          const int ar = idx >> 4, ac = idx & 15;
          const int gr = row0 + ar, gk = kn + ac;
          regA[step] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
          const int br = idx >> 6, bc = idx & 63;
          const int gkB = kn + br, gcB = col0 + bc;
          regB[step] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : hzero;
        }
      }
    }
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
    nvcuda::wmma::load_matrix_sync(a0, &sA[cur][wy +  0][0], 24);
    nvcuda::wmma::load_matrix_sync(a1, &sA[cur][wy + 16][0], 24);
    nvcuda::wmma::load_matrix_sync(b0, &sB[cur][0][wx +  0], 72);
    nvcuda::wmma::load_matrix_sync(b1, &sB[cur][0][wx + 16], 72);
    nvcuda::wmma::mma_sync(c00, a0, b0, c00);
    nvcuda::wmma::mma_sync(c01, a0, b1, c01);
    nvcuda::wmma::mma_sync(c10, a1, b0, c10);
    nvcuda::wmma::mma_sync(c11, a1, b1, c11);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(&sA[nxt][ar][ac], regA);
        const int gc = tid >> 1, gk8 = (tid & 1) << 3;
        for (int q = 0; q < 8; ++q) sB[nxt][gk8 + q][gc] = regB[q];
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          sA[nxt][idx >> 4][idx & 15] = regA[step];
          sB[nxt][idx >> 6][idx & 63] = regB[step];
        }
      }
    }
    __syncthreads();
    cur = nxt;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_batch_gemm_tn_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64;
  const int col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t b = size_t(blockIdx.z);
  const __nv_bfloat16* Ap = A + b * size_t(M) * size_t(K);
  const __nv_bfloat16* Bp = B + b * size_t(K) * size_t(N);
  float* Cp = C + b * size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);  // 128 threads = 4 warps
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  alignas(16) __shared__ __nv_bfloat16 sA[2][64][24];  // 16B aligned (stride 48B)
  alignas(16) __shared__ __nv_bfloat16 sB[2][16][72];  // 16B aligned (stride 144B)
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  const bool fast_vec = false;
  auto load_tile = [&](int stage, int k0) {
    if (fast_vec && (k0 + 16 <= K)) {
      const int ar = tid >> 1, ac = (tid & 1) << 3;
      wb_cu_ld128(&sA[stage][ar][ac], Ap + size_t(row0 + ar) * size_t(K) + size_t(k0 + ac));
      const int br = tid >> 3, bc = (tid & 7) << 3;
      wb_cu_ld128(&sB[stage][br][bc], Bp + size_t(k0 + br) * size_t(N) + size_t(col0 + bc));
      return;
    }
    for (int step = 0; step < 8; ++step) {
      const int idx = tid + step * 128;
      const int ar = idx >> 4, ac = idx & 15;
      const int gr = row0 + ar, gk = k0 + ac;
      sA[stage][ar][ac] = (gr < M && gk < K) ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : hzero;
      const int br = idx >> 6, bc = idx & 63;
      const int gkB = k0 + br, gcB = col0 + bc;
      sB[stage][br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
    }
  };
  if (K > 0) load_tile(0, 0);
  __syncthreads();
  int cur = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int nxt = cur ^ 1;
    alignas(16) __nv_bfloat16 regA[8], regB[8];
    const int kn = k0 + 16;
    const bool vec_nxt = fast_vec && (kn + 16 <= K);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(regA, Ap + size_t(row0 + ar) * size_t(K) + size_t(kn + ac));
        const int br = tid >> 3, bc = (tid & 7) << 3;
        wb_cu_ld128(regB, Bp + size_t(kn + br) * size_t(N) + size_t(col0 + bc));
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          const int ar = idx >> 4, ac = idx & 15;
          const int gr = row0 + ar, gk = kn + ac;
          regA[step] = (gr < M && gk < K) ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : hzero;
          const int br = idx >> 6, bc = idx & 63;
          const int gkB = kn + br, gcB = col0 + bc;
          regB[step] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
        }
      }
    }
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
    nvcuda::wmma::load_matrix_sync(a0, &sA[cur][wy +  0][0], 24);
    nvcuda::wmma::load_matrix_sync(a1, &sA[cur][wy + 16][0], 24);
    nvcuda::wmma::load_matrix_sync(b0, &sB[cur][0][wx +  0], 72);
    nvcuda::wmma::load_matrix_sync(b1, &sB[cur][0][wx + 16], 72);
    nvcuda::wmma::mma_sync(c00, a0, b0, c00);
    nvcuda::wmma::mma_sync(c01, a0, b1, c01);
    nvcuda::wmma::mma_sync(c10, a1, b0, c10);
    nvcuda::wmma::mma_sync(c11, a1, b1, c11);
    if (kn < K) {
      if (vec_nxt) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        wb_cu_ld128(&sA[nxt][ar][ac], regA);
        const int br = tid >> 3, bc = (tid & 7) << 3;
        wb_cu_ld128(&sB[nxt][br][bc], regB);
      } else {
        for (int step = 0; step < 8; ++step) {
          const int idx = tid + step * 128;
          sA[nxt][idx >> 4][idx & 15] = regA[step];
          sB[nxt][idx >> 6][idx & 63] = regB[step];
        }
      }
    }
    __syncthreads();
    cur = nxt;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

// ----------------------------------------------------------------------------
// CUDA Algebra: C (dim=2, sig=C)
// ----------------------------------------------------------------------------

__global__ void wb_cuda_gemm_fwd_c_fp32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  __shared__ float sA[32][33], sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_pair = [&](int cA, int cB, float sgn) {
    const float* Ap = A + size_t(cA) * sA_p;
    const float* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 32) {
      for (int dy = 0; dy < 32; dy += 16) for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? (sgn * Ap[size_t(grA) * size_t(K) + size_t(gkA)]) : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 32; ++kk) {
        const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
        const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
        acc00 += a0 * b0; acc01 += a0 * b1; acc10 += a1 * b0; acc11 += a1 * b1;
      }
      __syncthreads();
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
  float* Cp = C + size_t(plane_out) * sC_p;
  const int rs[2] = {row0 + ty, row0 + ty + 16}, cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) if (rs[i] < M && cs[j] < N) {
    const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
    const float v = vs[i * 2 + j];
    Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
  }
}

__global__ void wb_cuda_gemm_bwd_dA_c_fp32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  __shared__ float sA[32][33], sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_pair = [&](int cA, int cB, float sgn) {
    const float* Ap = A + size_t(cA) * sA_p;
    const float* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 32) {
      for (int dy = 0; dy < 32; dy += 16) for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? (sgn * Ap[size_t(grA) * size_t(K) + size_t(gkA)]) : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 32; ++kk) {
        const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
        const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
        acc00 += a0 * b0; acc01 += a0 * b1; acc10 += a1 * b0; acc11 += a1 * b1;
      }
      __syncthreads();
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
  float* Cp = C + size_t(plane_out) * sC_p;
  const int rs[2] = {row0 + ty, row0 + ty + 16}, cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) if (rs[i] < M && cs[j] < N) {
    const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
    const float v = vs[i * 2 + j];
    Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
  }
}

__global__ void wb_cuda_gemm_bwd_dB_c_fp32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  __shared__ float sA[32][33], sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_pair = [&](int cA, int cB, float sgn) {
    const float* Ap = A + size_t(cA) * sA_p;
    const float* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 32) {
      for (int dy = 0; dy < 32; dy += 16) for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? (sgn * Ap[size_t(gkA) * size_t(M) + size_t(grA)]) : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 32; ++kk) {
        const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
        const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
        acc00 += a0 * b0; acc01 += a0 * b1; acc10 += a1 * b0; acc11 += a1 * b1;
      }
      __syncthreads();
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
  float* Cp = C + size_t(plane_out) * sC_p;
  const int rs[2] = {row0 + ty, row0 + ty + 16}, cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) if (rs[i] < M && cs[j] < N) {
    const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
    const float v = vs[i * 2 + j];
    Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
  }
}

__global__ void wb_cuda_gemm_fwd_c_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __half sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __half* Ap = A + size_t(cA) * sA_p;
    const __half* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __half va = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
        sA[ar][ac] = neg ? __float2half(-__half2float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, true);
      break;
    case 1:
      run_pair(0, 1, false);
      run_pair(1, 0, false);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_gemm_bwd_dA_c_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __half sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __half* Ap = A + size_t(cA) * sA_p;
    const __half* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __half va = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
        sA[ar][ac] = neg ? __float2half(-__half2float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, false);
      break;
    case 1:
      run_pair(0, 1, true);
      run_pair(1, 0, false);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_gemm_bwd_dB_c_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __half sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __half* Ap = A + size_t(cA) * sA_p;
    const __half* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __half va = (gr < M && gk < K) ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : hzero;
        sA[ar][ac] = neg ? __float2half(-__half2float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, false);
      break;
    case 1:
      run_pair(1, 0, true);
      run_pair(0, 1, false);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_gemm_fwd_c_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __nv_bfloat16* Ap = A + size_t(cA) * sA_p;
    const __nv_bfloat16* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __nv_bfloat16 va = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
        sA[ar][ac] = neg ? __float2bfloat16(-__bfloat162float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, true);
      break;
    case 1:
      run_pair(0, 1, false);
      run_pair(1, 0, false);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_gemm_bwd_dA_c_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __nv_bfloat16* Ap = A + size_t(cA) * sA_p;
    const __nv_bfloat16* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __nv_bfloat16 va = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
        sA[ar][ac] = neg ? __float2bfloat16(-__bfloat162float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, false);
      break;
    case 1:
      run_pair(0, 1, true);
      run_pair(1, 0, false);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_gemm_bwd_dB_c_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 2) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __nv_bfloat16* Ap = A + size_t(cA) * sA_p;
    const __nv_bfloat16* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __nv_bfloat16 va = (gr < M && gk < K) ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : hzero;
        sA[ar][ac] = neg ? __float2bfloat16(-__bfloat162float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, false);
      break;
    case 1:
      run_pair(1, 0, true);
      run_pair(0, 1, false);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

__global__ void wb_cuda_rm_to_minmul_U_c_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 2ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = __float2half(s0);
  dst[1ULL * plane + pos] = __float2half(s1);
  dst[2ULL * plane + pos] = __float2half(s0 + s1);
}

__global__ void wb_cuda_rm_to_minmul_W_c_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 2ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = __float2half(s0 - s1);
  dst[1ULL * plane + pos] = __float2half(-s0 - s1);
  dst[2ULL * plane + pos] = __float2half(s1);
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_rm_to_minmul_U_c_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 2ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = __float2bfloat16(s0);
  dst[1ULL * plane + pos] = __float2bfloat16(s1);
  dst[2ULL * plane + pos] = __float2bfloat16(s0 + s1);
}
#endif

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_rm_to_minmul_W_c_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 2ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = __float2bfloat16(s0 - s1);
  dst[1ULL * plane + pos] = __float2bfloat16(-s0 - s1);
  dst[2ULL * plane + pos] = __float2bfloat16(s1);
}
#endif

__global__ void wb_cuda_rm_to_minmul_U_c_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 2ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = s0;
  dst[1ULL * plane + pos] = s1;
  dst[2ULL * plane + pos] = s0 + s1;
}

__global__ void wb_cuda_rm_to_minmul_W_c_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 2ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = s0 - s1;
  dst[1ULL * plane + pos] = -s0 - s1;
  dst[2ULL * plane + pos] = s1;
}

__global__ void wb_cuda_soa_to_minmul_U_c_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = s0;
  dst[1ULL * stride + size_t(gid)] = s1;
  dst[2ULL * stride + size_t(gid)] = s0 + s1;
}

__global__ void wb_cuda_soa_to_minmul_V_c_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = __float2half(s0);
  dst[1ULL * stride + size_t(gid)] = __float2half(s1);
  dst[2ULL * stride + size_t(gid)] = __float2half(s0 + s1);
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_soa_to_minmul_V_c_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = __float2bfloat16(s0);
  dst[1ULL * stride + size_t(gid)] = __float2bfloat16(s1);
  dst[2ULL * stride + size_t(gid)] = __float2bfloat16(s0 + s1);
}
#endif

__global__ void wb_cuda_soa_to_minmul_V_c_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = s0;
  dst[1ULL * stride + size_t(gid)] = s1;
  dst[2ULL * stride + size_t(gid)] = s0 + s1;
}

__global__ void wb_cuda_soa_to_minmul_W_c_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = s0 - s1;
  dst[1ULL * stride + size_t(gid)] = -s0 - s1;
  dst[2ULL * stride + size_t(gid)] = s1;
}

__global__ void wb_cuda_minmul_W_to_rm_c_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 2ULL) + size_t(c);
  const float q0 = Q_hat[0ULL * plane + pos];
  const float q1 = Q_hat[1ULL * plane + pos];
  const float q2 = Q_hat[2ULL * plane + pos];
  { const size_t off = rm_base + 0ULL * size_t(p.K_a); const float v = q0 - q1; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = rm_base + 1ULL * size_t(p.K_a); const float v = -q0 - q1 + q2; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_minmul_U_to_rm_c_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 2ULL) + size_t(c);
  const float q0 = Q_hat[0ULL * plane + pos];
  const float q1 = Q_hat[1ULL * plane + pos];
  const float q2 = Q_hat[2ULL * plane + pos];
  { const size_t off = rm_base + 0ULL * size_t(p.K_a); const float v = q0 + q2; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = rm_base + 1ULL * size_t(p.K_a); const float v = q1 + q2; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_recombine_W_c_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t plane = size_t(p.M) * size_t(p.N);
  if (size_t(gid) >= plane) return;
  const float q0 = Q_hat[0ULL * plane + size_t(gid)];
  const float q1 = Q_hat[1ULL * plane + size_t(gid)];
  const float q2 = Q_hat[2ULL * plane + size_t(gid)];
  { const size_t off = 0ULL * plane + size_t(gid); const float v = q0 - q1; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + size_t(gid); const float v = -q0 - q1 + q2; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_recombine_U_c_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t plane = size_t(p.M) * size_t(p.N);
  if (size_t(gid) >= plane) return;
  const float q0 = Q_hat[0ULL * plane + size_t(gid)];
  const float q1 = Q_hat[1ULL * plane + size_t(gid)];
  const float q2 = Q_hat[2ULL * plane + size_t(gid)];
  { const size_t off = 0ULL * plane + size_t(gid); const float v = q0 + q2; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + size_t(gid); const float v = q1 + q2; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_recombine_V_c_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t plane = size_t(p.M) * size_t(p.N);
  if (size_t(gid) >= plane) return;
  const float q0 = Q_hat[0ULL * plane + size_t(gid)];
  const float q1 = Q_hat[1ULL * plane + size_t(gid)];
  const float q2 = Q_hat[2ULL * plane + size_t(gid)];
  { const size_t off = 0ULL * plane + size_t(gid); const float v = q0 + q2; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + size_t(gid); const float v = q1 + q2; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

// ----------------------------------------------------------------------------
// Phase 8 (v0.8) CUDA: HERK / HERSQ / AOL / Fused Polar Express for `c` (d=2)
// ----------------------------------------------------------------------------

__global__ void wb_cuda_polar_init_c_f32_f16(
    const float* __restrict__ W, const float* __restrict__ sum_sq_buf,
    float* __restrict__ X_f, __half* __restrict__ X_h, WbPolarStepParams p) {
  const size_t gid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  const size_t total = 2ULL * size_t(p.M) * size_t(p.N);
  if (gid >= total) return;
  const float fnorm = sqrtf(2.0f * (sum_sq_buf[0] > 0.0f ? sum_sq_buf[0] : 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  if (X_h) X_h[gid] = __float2half(v);
}

__global__ void wb_cuda_polar_aol_scales_c_f32(
    const float* __restrict__ A0, float* __restrict__ s_out, WbPolarStepParams p) {
  const uint32_t G = p.M, row = blockIdx.x, tid = threadIdx.x;
  if (row >= G) return;
  const size_t strideA = size_t(G) * size_t(G), row_base = size_t(row) * size_t(G);
  float acc = 0.0f;
  for (uint32_t j = tid; j < G; j += 256U) {
    const size_t off = row_base + size_t(j);
    float n2 = 0.0f;
    { const float v = A0[0ULL * strideA + off]; n2 += v * v; }
    { const float v = A0[1ULL * strideA + off]; n2 += v * v; }
    acc += sqrtf(n2);
  }
  __shared__ float sh[256];
  sh[tid] = acc;
  __syncthreads();
  for (uint32_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  if (tid == 0U) {
    const float r_i = sh[0];
    s_out[row] = (r_i > 1e-12f) ? (1.0f / (sqrtf(r_i) * p.safety)) : 0.0f;
  }
}

__global__ void wb_cuda_polar_aol_apply_a_c_f32_f16(
    float* __restrict__ A_f, __half* __restrict__ A_h, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const size_t strideA = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  { const size_t off = 0ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_h) A_h[off] = __float2half(v); }
  { const size_t off = 1ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_h) A_h[off] = __float2half(v); }
}

__global__ void wb_cuda_polar_aol_apply_x_c_f32_f16(
    float* __restrict__ X_f, __half* __restrict__ X_h, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t R = p.M, C = p.N, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0U) ? s[r] : s[c];
  const size_t strideX = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c);
  { const size_t off = 0ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_h) X_h[off] = __float2half(v); }
  { const size_t off = 1ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_h) X_h[off] = __float2half(v); }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_polar_init_c_f32_bf16(
    const float* __restrict__ W, const float* __restrict__ sum_sq_buf,
    float* __restrict__ X_f, __nv_bfloat16* __restrict__ X_bf, WbPolarStepParams p) {
  const size_t gid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  const size_t total = 2ULL * size_t(p.M) * size_t(p.N);
  if (gid >= total) return;
  const float fnorm = sqrtf(2.0f * (sum_sq_buf[0] > 0.0f ? sum_sq_buf[0] : 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  if (X_bf) X_bf[gid] = __float2bfloat16(v);
}

__global__ void wb_cuda_polar_aol_apply_a_c_f32_bf16(
    float* __restrict__ A_f, __nv_bfloat16* __restrict__ A_bf, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const size_t strideA = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  { const size_t off = 0ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_bf) A_bf[off] = __float2bfloat16(v); }
  { const size_t off = 1ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_bf) A_bf[off] = __float2bfloat16(v); }
}

__global__ void wb_cuda_polar_aol_apply_x_c_f32_bf16(
    float* __restrict__ X_f, __nv_bfloat16* __restrict__ X_bf, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t R = p.M, C = p.N, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0U) ? s[r] : s[c];
  const size_t strideX = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c);
  { const size_t off = 0ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_bf) X_bf[off] = __float2bfloat16(v); }
  { const size_t off = 1ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_bf) X_bf[off] = __float2bfloat16(v); }
}
#endif

__global__ void wb_cuda_herk_c_fp32(
    const float* __restrict__ X, float* __restrict__ A_f, __half* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const float* L_buf = X; const float* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const float* Ap = L_buf + size_t(ap) * strideL;
      const float* Bp = R_buf + size_t(bp) * strideR;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int t = 0; t < 2; ++t) {
          int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
          int gr = row0 + r, gk = k0 + c;
          sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
          int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
          sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) {
          float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
          float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
          acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
          acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        break;
      case 1:
        run_term(0, 1, -1.0f);
        run_term(1, 0, 1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const float* Ap = L_buf + size_t(ap) * strideL;
      const float* Bp = R_buf + size_t(bp) * strideR;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int t = 0; t < 2; ++t) {
          int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
          int gr = row0 + r, gk = k0 + c;
          sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
          int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
          sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) {
          float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
          float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
          acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
          acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        break;
      case 1:
        run_term(1, 0, -1.0f);
        run_term(0, 1, 1.0f);
        break;
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
          if (A_h) { A_h[off_u] = __float2half(raw_v); A_h[off_l] = __float2half(mv); }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
          if (A_f) A_f[off_u] = dv;
          if (A_h) A_h[off_u] = __float2half(dv);
        }
      }
    }
  }
}

__global__ void wb_cuda_hersq_c_fp32(
    const float* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = A; const float* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
          if (A2_f) A2_f[off_u] = dv;
        }
      }
    }
  }
}

__global__ void wb_cuda_polar_b_c_fp32(
    const float* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __half* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = A_in; const float* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = p.b_t * A_f[off_u] + p.c_t * vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
          if (B_h) { B_h[off_u] = __float2half(raw_v); B_h[off_l] = __float2half(mv); }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
          if (B_f) B_f[off_u] = dv;
          if (B_h) B_h[off_u] = __float2half(dv);
        }
      }
    }
  }
}

__global__ void wb_cuda_polar_x_c_fp32(
    const float* __restrict__ B_in, const float* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __half* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const float* L_buf = is_tall ? X_in : B_in;
  const float* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideX;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {
    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? vals[dr][dc] : (p.a_t * X_fi[off] + vals[dr][dc]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2half(v);
    }
  }
}

__global__ void wb_cuda_herk_c_wmma_f16(
    const __half* __restrict__ X, float* __restrict__ A_f, __half* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const __half* L_buf = X; const __half* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __half* Ap = L_buf + size_t(ap) * strideL;
      const __half* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        break;
      case 1:
        run_term(0, 1, -1.0f);
        run_term(1, 0, 1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __half* Ap = L_buf + size_t(ap) * strideL;
      const __half* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        break;
      case 1:
        run_term(1, 0, -1.0f);
        run_term(0, 1, 1.0f);
        break;
    }
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
        if (A_h) { A_h[off_u] = __float2half(raw_v); A_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (A_f) A_f[off_u] = dv;
        if (A_h) A_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_hersq_c_wmma_f16(
    const __half* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = A; const __half* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (A2_f) A2_f[off_u] = dv;
      }
    }
  }
}

__global__ void wb_cuda_polar_b_c_wmma_f16(
    const __half* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __half* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = A_in; const __half* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = p.b_t * A_f[off_u] + p.c_t * pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
        if (B_h) { B_h[off_u] = __float2half(raw_v); B_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (B_f) B_f[off_u] = dv;
        if (B_h) B_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_x_c_wmma_f16(
    const __half* __restrict__ B_in, const __half* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __half* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const __half* L_buf = is_tall ? X_in : B_in;
  const __half* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideX;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? pos_reg[step] : (p.a_t * X_fi[off] + pos_reg[step]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2half(v);
    }
  }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_herk_c_wmma_bf16(
    const __nv_bfloat16* __restrict__ X, float* __restrict__ A_f, __nv_bfloat16* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = X; const __nv_bfloat16* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
      const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        break;
      case 1:
        run_term(0, 1, -1.0f);
        run_term(1, 0, 1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
      const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        break;
      case 1:
        run_term(1, 0, -1.0f);
        run_term(0, 1, 1.0f);
        break;
    }
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
        if (A_h) { A_h[off_u] = __float2bfloat16(raw_v); A_h[off_l] = __float2bfloat16(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (A_f) A_f[off_u] = dv;
        if (A_h) A_h[off_u] = __float2bfloat16(dv);
      }
    }
  }
}

__global__ void wb_cuda_hersq_c_wmma_bf16(
    const __nv_bfloat16* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = A; const __nv_bfloat16* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (A2_f) A2_f[off_u] = dv;
      }
    }
  }
}

__global__ void wb_cuda_polar_b_c_wmma_bf16(
    const __nv_bfloat16* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __nv_bfloat16* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = A_in; const __nv_bfloat16* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = p.b_t * A_f[off_u] + p.c_t * pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
        if (B_h) { B_h[off_u] = __float2bfloat16(raw_v); B_h[off_l] = __float2bfloat16(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (B_f) B_f[off_u] = dv;
        if (B_h) B_h[off_u] = __float2bfloat16(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_x_c_wmma_bf16(
    const __nv_bfloat16* __restrict__ B_in, const __nv_bfloat16* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __nv_bfloat16* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const __nv_bfloat16* L_buf = is_tall ? X_in : B_in;
  const __nv_bfloat16* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideX;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? pos_reg[step] : (p.a_t * X_fi[off] + pos_reg[step]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2bfloat16(v);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

// ----------------------------------------------------------------------------
// Phase 12 (v0.12) CUDA: Gram Newton-Schulz Kernels for `c` (d=2)
// ----------------------------------------------------------------------------

__global__ void wb_cuda_polar_add_eye_c_f32_f16(
    const float* __restrict__ Z_f, float* __restrict__ Q_f, __half* __restrict__ Q_h, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const size_t strideG = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const size_t off = 0ULL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; if (Q_h) Q_h[off] = __float2half(v); }
  { const size_t off = 1ULL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; if (Q_h) Q_h[off] = __float2half(v); }
}

__global__ void wb_cuda_polar_sym_mm_add_c_fp32(
    const float* __restrict__ P_in, const float* __restrict__ Q_in,
    const float* __restrict__ C_f, float* __restrict__ Out_f, __half* __restrict__ Out_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = P_in; const float* R_buf = Q_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {
    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = (p.b_t == 0.0f) ? (p.c_t * vals[dr][dc]) : (p.b_t * C_f[off_u] + p.c_t * vals[dr][dc]);
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (Out_f) { Out_f[off_u] = raw_v; Out_f[off_l] = mv; }
        if (Out_h) { Out_h[off_u] = __float2half(raw_v); Out_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (Out_f) Out_f[off_u] = dv;
        if (Out_h) Out_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_sym_mm_add_c_wmma_f16(
    const __half* __restrict__ P_in, const __half* __restrict__ Q_in,
    const float* __restrict__ C_f, float* __restrict__ Out_f, __half* __restrict__ Out_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = P_in; const __half* R_buf = Q_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = (p.b_t == 0.0f) ? (p.c_t * pos_reg[step]) : (p.b_t * C_f[off_u] + p.c_t * pos_reg[step]);
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (Out_f) { Out_f[off_u] = raw_v; Out_f[off_l] = mv; }
        if (Out_h) { Out_h[off_u] = __float2half(raw_v); Out_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (Out_f) Out_f[off_u] = dv;
        if (Out_h) Out_h[off_u] = __float2half(dv);
      }
    }
  }
}

// Phase 9 (v0.9): CUDA NVFP4_G16 Algebraic GEMM (`c`, E2M1 + UE4M3, 0 B dequant buffer)
__global__ void wb_cuda_gemm_fwd_nvfp4_c(
    const float* __restrict__ A,
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_scales,
    float* __restrict__ C,
    WbSubbyteGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), ng = int(p.K_pad >> 4);
  const int plane_out = int(blockIdx.z);
  if (plane_out >= 2) return;
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  if (row0 >= M || col0 >= N) return;
  const size_t strideA = size_t(M) * size_t(K), strideC = size_t(M) * size_t(N);
  const size_t strideQ = size_t(N) * size_t(ng) * 8ULL, strideS = size_t(N) * size_t(ng);
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = A + size_t(ap) * strideA;
    const uint8_t* Qp = W_qs + size_t(bp) * strideQ;
    const uint8_t* Sp = W_scales + size_t(bp) * strideS;
    for (int g = 0; g < ng; ++g) {
      const int k0 = g << 4;
      for (int t = 0; t < 2; ++t) {
        const int ar = int(threadIdx.y) * 2 + t, ac = int(threadIdx.x);
        const int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : 0.0f;
        const int bn = int(threadIdx.x) * 2 + t, bk = int(threadIdx.y);
        const int gn = col0 + bn, gkB = k0 + bk;
        if (gn < N && gkB < K) {
          const float gsc = wb_ue4m3_decode(Sp[size_t(gn) * size_t(ng) + size_t(g)]) * p.tensor_scale;
          const uint8_t byte_q = Qp[(size_t(gn) * size_t(ng) + size_t(g)) * 8ULL + size_t(bk >> 1)];
          const uint8_t nib = (bk & 1) ? uint8_t(byte_q >> 4) : uint8_t(byte_q & 0x0FU);
          sB[bk][bn] = gsc * wb_e2m1_decode(nib);
        } else {
          sB[bk][bn] = 0.0f;
        }
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        const float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        const float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      break;
  }
  float* Cp = C + size_t(plane_out) * strideC;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {
    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * vals[dr][dc]) : (p.alpha * vals[dr][dc] + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_wbpack_c_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  dst[0ULL * plane + pos] = __float2half(x0);
  dst[1ULL * plane + pos] = __float2half(x1);
}

__global__ void wb_cuda_wbpack_c_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  dst[0ULL * plane + pos] = x0;
  dst[1ULL * plane + pos] = x1;
}

__global__ void wb_cuda_wbpack_c_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  dst[0ULL * plane + pos] = __float2half(x0);
  dst[1ULL * plane + pos] = __float2half(x1);
}

__global__ void wb_cuda_rm_to_wb_c_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(C) * 2ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  dst[0ULL * plane + pos] = __float2half(x0);
  dst[1ULL * plane + pos] = __float2half(x1);
}

__global__ void wb_cuda_rm_to_wb_c_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(C) * 2ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  dst[0ULL * plane + pos] = x0;
  dst[1ULL * plane + pos] = x1;
}

__global__ void wb_cuda_wbunpack_c_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  {
    const size_t off = 0ULL * plane + pos;
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_wb_to_rm_c_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  const size_t rm_base = size_t(r) * (size_t(C) * 2ULL) + size_t(c);
  {
    const size_t off = rm_base + 0ULL * size_t(C);
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 1ULL * size_t(C);
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_polar_pack_c_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ sum_sq_buf,
    WbPolarPackParams p) {
  const uint32_t R = p.R, C = p.C;
  const float fnorm = sqrtf(2.0f * sum_sq_buf[0]);
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = inv_f * src[0ULL * plane + pos];
  const float x1 = inv_f * src[1ULL * plane + pos];
  dst[0ULL * plane + pos] = x0;
  dst[1ULL * plane + pos] = x1;
}

__global__ void wb_cuda_polar_unpack_c_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  {
    const size_t off = 0ULL * plane + pos;
    const float v = y0;
    dst[off] = v;
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = y1;
    dst[off] = v;
  }
}

// ----------------------------------------------------------------------------
// CUDA Algebra: H (dim=4, sig=H)
// ----------------------------------------------------------------------------

__global__ void wb_cuda_gemm_fwd_h_fp32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  __shared__ float sA[32][33], sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_pair = [&](int cA, int cB, float sgn) {
    const float* Ap = A + size_t(cA) * sA_p;
    const float* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 32) {
      for (int dy = 0; dy < 32; dy += 16) for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? (sgn * Ap[size_t(grA) * size_t(K) + size_t(gkA)]) : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 32; ++kk) {
        const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
        const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
        acc00 += a0 * b0; acc01 += a0 * b1; acc10 += a1 * b0; acc11 += a1 * b1;
      }
      __syncthreads();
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
  float* Cp = C + size_t(plane_out) * sC_p;
  const int rs[2] = {row0 + ty, row0 + ty + 16}, cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) if (rs[i] < M && cs[j] < N) {
    const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
    const float v = vs[i * 2 + j];
    Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
  }
}

__global__ void wb_cuda_gemm_bwd_dA_h_fp32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  __shared__ float sA[32][33], sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_pair = [&](int cA, int cB, float sgn) {
    const float* Ap = A + size_t(cA) * sA_p;
    const float* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 32) {
      for (int dy = 0; dy < 32; dy += 16) for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? (sgn * Ap[size_t(grA) * size_t(K) + size_t(gkA)]) : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 32; ++kk) {
        const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
        const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
        acc00 += a0 * b0; acc01 += a0 * b1; acc10 += a1 * b0; acc11 += a1 * b1;
      }
      __syncthreads();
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
  float* Cp = C + size_t(plane_out) * sC_p;
  const int rs[2] = {row0 + ty, row0 + ty + 16}, cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) if (rs[i] < M && cs[j] < N) {
    const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
    const float v = vs[i * 2 + j];
    Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
  }
}

__global__ void wb_cuda_gemm_bwd_dB_h_fp32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  __shared__ float sA[32][33], sB[32][33];
  const int ty = int(threadIdx.y), tx = int(threadIdx.x);
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_pair = [&](int cA, int cB, float sgn) {
    const float* Ap = A + size_t(cA) * sA_p;
    const float* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 32) {
      for (int dy = 0; dy < 32; dy += 16) for (int dx = 0; dx < 32; dx += 16) {
        const int lr = ty + dy, lc = tx + dx;
        const int grA = row0 + lr, gkA = k0 + lc;
        sA[lr][lc] = (grA < M && gkA < K) ? (sgn * Ap[size_t(gkA) * size_t(M) + size_t(grA)]) : 0.0f;
        const int gkB = k0 + lr, gcB = col0 + lc;
        sB[lr][lc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 32; ++kk) {
        const float a0 = sA[ty][kk], a1 = sA[ty + 16][kk];
        const float b0 = sB[kk][tx], b1 = sB[kk][tx + 16];
        acc00 += a0 * b0; acc01 += a0 * b1; acc10 += a1 * b0; acc11 += a1 * b1;
      }
      __syncthreads();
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
  float* Cp = C + size_t(plane_out) * sC_p;
  const int rs[2] = {row0 + ty, row0 + ty + 16}, cs[2] = {col0 + tx, col0 + tx + 16};
  const float vs[4] = {acc00, acc01, acc10, acc11};
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) if (rs[i] < M && cs[j] < N) {
    const size_t off = size_t(rs[i]) * size_t(N) + size_t(cs[j]);
    const float v = vs[i * 2 + j];
    Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
  }
}

__global__ void wb_cuda_gemm_fwd_h_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __half sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __half* Ap = A + size_t(cA) * sA_p;
    const __half* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __half va = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
        sA[ar][ac] = neg ? __float2half(-__half2float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, true);
      run_pair(2, 2, true);
      run_pair(3, 3, true);
      break;
    case 1:
      run_pair(0, 1, false);
      run_pair(1, 0, false);
      run_pair(2, 3, false);
      run_pair(3, 2, true);
      break;
    case 2:
      run_pair(0, 2, false);
      run_pair(1, 3, true);
      run_pair(2, 0, false);
      run_pair(3, 1, false);
      break;
    case 3:
      run_pair(0, 3, false);
      run_pair(1, 2, false);
      run_pair(2, 1, true);
      run_pair(3, 0, false);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_gemm_bwd_dA_h_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __half sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __half* Ap = A + size_t(cA) * sA_p;
    const __half* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __half va = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
        sA[ar][ac] = neg ? __float2half(-__half2float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, false);
      run_pair(2, 2, false);
      run_pair(3, 3, false);
      break;
    case 1:
      run_pair(1, 0, false);
      run_pair(0, 1, true);
      run_pair(3, 2, false);
      run_pair(2, 3, true);
      break;
    case 2:
      run_pair(2, 0, false);
      run_pair(3, 1, true);
      run_pair(0, 2, true);
      run_pair(1, 3, false);
      break;
    case 3:
      run_pair(3, 0, false);
      run_pair(2, 1, false);
      run_pair(1, 2, true);
      run_pair(0, 3, true);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_gemm_bwd_dB_h_wmma_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __half sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __half hzero = __float2half(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __half* Ap = A + size_t(cA) * sA_p;
    const __half* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __half va = (gr < M && gk < K) ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : hzero;
        sA[ar][ac] = neg ? __float2half(-__half2float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, false);
      run_pair(2, 2, false);
      run_pair(3, 3, false);
      break;
    case 1:
      run_pair(0, 1, false);
      run_pair(1, 0, true);
      run_pair(2, 3, true);
      run_pair(3, 2, false);
      break;
    case 2:
      run_pair(0, 2, false);
      run_pair(1, 3, false);
      run_pair(2, 0, true);
      run_pair(3, 1, true);
      break;
    case 3:
      run_pair(0, 3, false);
      run_pair(1, 2, true);
      run_pair(2, 1, false);
      run_pair(3, 0, true);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_gemm_fwd_h_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __nv_bfloat16* Ap = A + size_t(cA) * sA_p;
    const __nv_bfloat16* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __nv_bfloat16 va = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
        sA[ar][ac] = neg ? __float2bfloat16(-__bfloat162float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, true);
      run_pair(2, 2, true);
      run_pair(3, 3, true);
      break;
    case 1:
      run_pair(0, 1, false);
      run_pair(1, 0, false);
      run_pair(2, 3, false);
      run_pair(3, 2, true);
      break;
    case 2:
      run_pair(0, 2, false);
      run_pair(1, 3, true);
      run_pair(2, 0, false);
      run_pair(3, 1, false);
      break;
    case 3:
      run_pair(0, 3, false);
      run_pair(1, 2, false);
      run_pair(2, 1, true);
      run_pair(3, 0, false);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_gemm_bwd_dA_h_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __nv_bfloat16* Ap = A + size_t(cA) * sA_p;
    const __nv_bfloat16* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __nv_bfloat16 va = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : hzero;
        sA[ar][ac] = neg ? __float2bfloat16(-__bfloat162float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gcB) * size_t(K) + size_t(gkB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, false);
      run_pair(2, 2, false);
      run_pair(3, 3, false);
      break;
    case 1:
      run_pair(1, 0, false);
      run_pair(0, 1, true);
      run_pair(3, 2, false);
      run_pair(2, 3, true);
      break;
    case 2:
      run_pair(2, 0, false);
      run_pair(3, 1, true);
      run_pair(0, 2, true);
      run_pair(1, 3, false);
      break;
    case 3:
      run_pair(3, 0, false);
      run_pair(2, 1, false);
      run_pair(1, 2, true);
      run_pair(0, 3, true);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_gemm_bwd_dB_h_wmma_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    WbGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K);
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  const int plane_out = int(blockIdx.z);
  if (row0 >= M || col0 >= N || plane_out >= 4) return;
  const size_t sA_p = size_t(M) * size_t(K), sB_p = size_t(K) * size_t(N), sC_p = size_t(M) * size_t(N);
  const int tid = int(threadIdx.x);
  const int warp_id = tid >> 5;
  const int wy = (warp_id >> 1) * 32, wx = (warp_id & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24], sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  const __nv_bfloat16 hzero = __float2bfloat16(0.0f);
  auto run_pair = [&](int cA, int cB, bool neg) {
    const __nv_bfloat16* Ap = A + size_t(cA) * sA_p;
    const __nv_bfloat16* Bp = B + size_t(cB) * sB_p;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        const int idx = tid + step * 128;
        const int ar = idx >> 4, ac = idx & 15;
        const int gr = row0 + ar, gk = k0 + ac;
        __nv_bfloat16 va = (gr < M && gk < K) ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : hzero;
        sA[ar][ac] = neg ? __float2bfloat16(-__bfloat162float(va)) : va;
        const int br = idx >> 6, bc = idx & 63;
        const int gkB = k0 + br, gcB = col0 + bc;
        sB[br][bc] = (gkB < K && gcB < N) ? Bp[size_t(gkB) * size_t(N) + size_t(gcB)] : hzero;
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> b0, b1;
      nvcuda::wmma::load_matrix_sync(a0, &sA[wy +  0][0], 24);
      nvcuda::wmma::load_matrix_sync(a1, &sA[wy + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(b0, &sB[0][wx +  0], 72);
      nvcuda::wmma::load_matrix_sync(b1, &sB[0][wx + 16], 72);
      nvcuda::wmma::mma_sync(c00, a0, b0, c00); nvcuda::wmma::mma_sync(c01, a0, b1, c01);
      nvcuda::wmma::mma_sync(c10, a1, b0, c10); nvcuda::wmma::mma_sync(c11, a1, b1, c11);
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_pair(0, 0, false);
      run_pair(1, 1, false);
      run_pair(2, 2, false);
      run_pair(3, 3, false);
      break;
    case 1:
      run_pair(0, 1, false);
      run_pair(1, 0, true);
      run_pair(2, 3, true);
      run_pair(3, 2, false);
      break;
    case 2:
      run_pair(0, 2, false);
      run_pair(1, 3, false);
      run_pair(2, 0, true);
      run_pair(3, 1, true);
      break;
    case 3:
      run_pair(0, 3, false);
      run_pair(1, 2, true);
      run_pair(2, 1, false);
      run_pair(3, 0, true);
      break;
  }
  __shared__ float sC[64][68];
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx +  0], c00, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy +  0][wx + 16], c01, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx +  0], c10, 68, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wy + 16][wx + 16], c11, 68, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float* Cp = C + size_t(plane_out) * sC_p;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      const float v = sC[lr][lc];
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * Cp[off]);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

__global__ void wb_cuda_rm_to_minmul_U_h_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  const float s2 = src[rm_base + 2ULL * size_t(p.K_a)];
  const float s3 = src[rm_base + 3ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = __float2half(s0 + s1);
  dst[1ULL * plane + pos] = __float2half(-s2 + s3);
  dst[2ULL * plane + pos] = __float2half(-s0 + s1);
  dst[3ULL * plane + pos] = __float2half(s2 + s3);
  dst[4ULL * plane + pos] = __float2half(s1 + s3);
  dst[5ULL * plane + pos] = __float2half(s1 - s3);
  dst[6ULL * plane + pos] = __float2half(s0 + s2);
  dst[7ULL * plane + pos] = __float2half(s0 - s2);
}

__global__ void wb_cuda_rm_to_minmul_W_h_f16(const float* __restrict__ src, __half* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  const float s2 = src[rm_base + 2ULL * size_t(p.K_a)];
  const float s3 = src[rm_base + 3ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = __float2half(s1);
  dst[1ULL * plane + pos] = __float2half(s0);
  dst[2ULL * plane + pos] = __float2half(-s2);
  dst[3ULL * plane + pos] = __float2half(-s3);
  dst[4ULL * plane + pos] = __float2half(-0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3);
  dst[5ULL * plane + pos] = __float2half(-0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3);
  dst[6ULL * plane + pos] = __float2half(0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3);
  dst[7ULL * plane + pos] = __float2half(0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3);
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_rm_to_minmul_U_h_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  const float s2 = src[rm_base + 2ULL * size_t(p.K_a)];
  const float s3 = src[rm_base + 3ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = __float2bfloat16(s0 + s1);
  dst[1ULL * plane + pos] = __float2bfloat16(-s2 + s3);
  dst[2ULL * plane + pos] = __float2bfloat16(-s0 + s1);
  dst[3ULL * plane + pos] = __float2bfloat16(s2 + s3);
  dst[4ULL * plane + pos] = __float2bfloat16(s1 + s3);
  dst[5ULL * plane + pos] = __float2bfloat16(s1 - s3);
  dst[6ULL * plane + pos] = __float2bfloat16(s0 + s2);
  dst[7ULL * plane + pos] = __float2bfloat16(s0 - s2);
}
#endif

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_rm_to_minmul_W_h_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  const float s2 = src[rm_base + 2ULL * size_t(p.K_a)];
  const float s3 = src[rm_base + 3ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = __float2bfloat16(s1);
  dst[1ULL * plane + pos] = __float2bfloat16(s0);
  dst[2ULL * plane + pos] = __float2bfloat16(-s2);
  dst[3ULL * plane + pos] = __float2bfloat16(-s3);
  dst[4ULL * plane + pos] = __float2bfloat16(-0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3);
  dst[5ULL * plane + pos] = __float2bfloat16(-0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3);
  dst[6ULL * plane + pos] = __float2bfloat16(0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3);
  dst[7ULL * plane + pos] = __float2bfloat16(0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3);
}
#endif

__global__ void wb_cuda_rm_to_minmul_U_h_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  const float s2 = src[rm_base + 2ULL * size_t(p.K_a)];
  const float s3 = src[rm_base + 3ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = s0 + s1;
  dst[1ULL * plane + pos] = -s2 + s3;
  dst[2ULL * plane + pos] = -s0 + s1;
  dst[3ULL * plane + pos] = s2 + s3;
  dst[4ULL * plane + pos] = s1 + s3;
  dst[5ULL * plane + pos] = s1 - s3;
  dst[6ULL * plane + pos] = s0 + s2;
  dst[7ULL * plane + pos] = s0 - s2;
}

__global__ void wb_cuda_rm_to_minmul_W_h_f32(const float* __restrict__ src, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(c);
  const float s0 = src[rm_base + 0ULL * size_t(p.K_a)];
  const float s1 = src[rm_base + 1ULL * size_t(p.K_a)];
  const float s2 = src[rm_base + 2ULL * size_t(p.K_a)];
  const float s3 = src[rm_base + 3ULL * size_t(p.K_a)];
  dst[0ULL * plane + pos] = s1;
  dst[1ULL * plane + pos] = s0;
  dst[2ULL * plane + pos] = -s2;
  dst[3ULL * plane + pos] = -s3;
  dst[4ULL * plane + pos] = -0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3;
  dst[5ULL * plane + pos] = -0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3;
  dst[6ULL * plane + pos] = 0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3;
  dst[7ULL * plane + pos] = 0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3;
}

__global__ void wb_cuda_soa_to_minmul_U_h_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  const float s2 = src[2ULL * stride + size_t(gid)];
  const float s3 = src[3ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = s0 + s1;
  dst[1ULL * stride + size_t(gid)] = -s2 + s3;
  dst[2ULL * stride + size_t(gid)] = -s0 + s1;
  dst[3ULL * stride + size_t(gid)] = s2 + s3;
  dst[4ULL * stride + size_t(gid)] = s1 + s3;
  dst[5ULL * stride + size_t(gid)] = s1 - s3;
  dst[6ULL * stride + size_t(gid)] = s0 + s2;
  dst[7ULL * stride + size_t(gid)] = s0 - s2;
}

__global__ void wb_cuda_soa_to_minmul_V_h_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  const float s2 = src[2ULL * stride + size_t(gid)];
  const float s3 = src[3ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = __float2half(s0 + s1);
  dst[1ULL * stride + size_t(gid)] = __float2half(s2 - s3);
  dst[2ULL * stride + size_t(gid)] = __float2half(s2 + s3);
  dst[3ULL * stride + size_t(gid)] = __float2half(-s0 + s1);
  dst[4ULL * stride + size_t(gid)] = __float2half(s1 + s2);
  dst[5ULL * stride + size_t(gid)] = __float2half(s1 - s2);
  dst[6ULL * stride + size_t(gid)] = __float2half(s0 - s3);
  dst[7ULL * stride + size_t(gid)] = __float2half(s0 + s3);
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_soa_to_minmul_V_h_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  const float s2 = src[2ULL * stride + size_t(gid)];
  const float s3 = src[3ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = __float2bfloat16(s0 + s1);
  dst[1ULL * stride + size_t(gid)] = __float2bfloat16(s2 - s3);
  dst[2ULL * stride + size_t(gid)] = __float2bfloat16(s2 + s3);
  dst[3ULL * stride + size_t(gid)] = __float2bfloat16(-s0 + s1);
  dst[4ULL * stride + size_t(gid)] = __float2bfloat16(s1 + s2);
  dst[5ULL * stride + size_t(gid)] = __float2bfloat16(s1 - s2);
  dst[6ULL * stride + size_t(gid)] = __float2bfloat16(s0 - s3);
  dst[7ULL * stride + size_t(gid)] = __float2bfloat16(s0 + s3);
}
#endif

__global__ void wb_cuda_soa_to_minmul_V_h_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  const float s2 = src[2ULL * stride + size_t(gid)];
  const float s3 = src[3ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = s0 + s1;
  dst[1ULL * stride + size_t(gid)] = s2 - s3;
  dst[2ULL * stride + size_t(gid)] = s2 + s3;
  dst[3ULL * stride + size_t(gid)] = -s0 + s1;
  dst[4ULL * stride + size_t(gid)] = s1 + s2;
  dst[5ULL * stride + size_t(gid)] = s1 - s2;
  dst[6ULL * stride + size_t(gid)] = s0 - s3;
  dst[7ULL * stride + size_t(gid)] = s0 + s3;
}

__global__ void wb_cuda_soa_to_minmul_W_h_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t plane_elems) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= plane_elems) return;
  const size_t stride = size_t(plane_elems);
  const float s0 = src[0ULL * stride + size_t(gid)];
  const float s1 = src[1ULL * stride + size_t(gid)];
  const float s2 = src[2ULL * stride + size_t(gid)];
  const float s3 = src[3ULL * stride + size_t(gid)];
  dst[0ULL * stride + size_t(gid)] = s1;
  dst[1ULL * stride + size_t(gid)] = s0;
  dst[2ULL * stride + size_t(gid)] = -s2;
  dst[3ULL * stride + size_t(gid)] = -s3;
  dst[4ULL * stride + size_t(gid)] = -0.5f * s0 - 0.5f * s1 + 0.5f * s2 + 0.5f * s3;
  dst[5ULL * stride + size_t(gid)] = -0.5f * s0 - 0.5f * s1 - 0.5f * s2 - 0.5f * s3;
  dst[6ULL * stride + size_t(gid)] = 0.5f * s0 - 0.5f * s1 + 0.5f * s2 - 0.5f * s3;
  dst[7ULL * stride + size_t(gid)] = 0.5f * s0 - 0.5f * s1 - 0.5f * s2 + 0.5f * s3;
}

__global__ void wb_cuda_minmul_W_to_rm_h_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(c);
  const float q0 = Q_hat[0ULL * plane + pos];
  const float q1 = Q_hat[1ULL * plane + pos];
  const float q2 = Q_hat[2ULL * plane + pos];
  const float q3 = Q_hat[3ULL * plane + pos];
  const float q4 = Q_hat[4ULL * plane + pos];
  const float q5 = Q_hat[5ULL * plane + pos];
  const float q6 = Q_hat[6ULL * plane + pos];
  const float q7 = Q_hat[7ULL * plane + pos];
  { const size_t off = rm_base + 0ULL * size_t(p.K_a); const float v = q1 - 0.5f * q4 - 0.5f * q5 + 0.5f * q6 + 0.5f * q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = rm_base + 1ULL * size_t(p.K_a); const float v = q0 - 0.5f * q4 - 0.5f * q5 - 0.5f * q6 - 0.5f * q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = rm_base + 2ULL * size_t(p.K_a); const float v = -q2 + 0.5f * q4 - 0.5f * q5 + 0.5f * q6 - 0.5f * q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = rm_base + 3ULL * size_t(p.K_a); const float v = -q3 + 0.5f * q4 - 0.5f * q5 - 0.5f * q6 + 0.5f * q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_minmul_U_to_rm_h_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbBridgeParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.K_a) return;
  const size_t plane = size_t(p.M) * size_t(p.K_a);
  const size_t pos = size_t(r) * size_t(p.K_a) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(p.K_a) * 4ULL) + size_t(c);
  const float q0 = Q_hat[0ULL * plane + pos];
  const float q1 = Q_hat[1ULL * plane + pos];
  const float q2 = Q_hat[2ULL * plane + pos];
  const float q3 = Q_hat[3ULL * plane + pos];
  const float q4 = Q_hat[4ULL * plane + pos];
  const float q5 = Q_hat[5ULL * plane + pos];
  const float q6 = Q_hat[6ULL * plane + pos];
  const float q7 = Q_hat[7ULL * plane + pos];
  { const size_t off = rm_base + 0ULL * size_t(p.K_a); const float v = q0 - q2 + q6 + q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = rm_base + 1ULL * size_t(p.K_a); const float v = q0 + q2 + q4 + q5; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = rm_base + 2ULL * size_t(p.K_a); const float v = -q1 + q3 + q6 - q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = rm_base + 3ULL * size_t(p.K_a); const float v = q1 + q3 + q4 - q5; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_recombine_W_h_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t plane = size_t(p.M) * size_t(p.N);
  if (size_t(gid) >= plane) return;
  const float q0 = Q_hat[0ULL * plane + size_t(gid)];
  const float q1 = Q_hat[1ULL * plane + size_t(gid)];
  const float q2 = Q_hat[2ULL * plane + size_t(gid)];
  const float q3 = Q_hat[3ULL * plane + size_t(gid)];
  const float q4 = Q_hat[4ULL * plane + size_t(gid)];
  const float q5 = Q_hat[5ULL * plane + size_t(gid)];
  const float q6 = Q_hat[6ULL * plane + size_t(gid)];
  const float q7 = Q_hat[7ULL * plane + size_t(gid)];
  { const size_t off = 0ULL * plane + size_t(gid); const float v = q1 - 0.5f * q4 - 0.5f * q5 + 0.5f * q6 + 0.5f * q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + size_t(gid); const float v = q0 - 0.5f * q4 - 0.5f * q5 - 0.5f * q6 - 0.5f * q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 2ULL * plane + size_t(gid); const float v = -q2 + 0.5f * q4 - 0.5f * q5 + 0.5f * q6 - 0.5f * q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 3ULL * plane + size_t(gid); const float v = -q3 + 0.5f * q4 - 0.5f * q5 - 0.5f * q6 + 0.5f * q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_recombine_U_h_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t plane = size_t(p.M) * size_t(p.N);
  if (size_t(gid) >= plane) return;
  const float q0 = Q_hat[0ULL * plane + size_t(gid)];
  const float q1 = Q_hat[1ULL * plane + size_t(gid)];
  const float q2 = Q_hat[2ULL * plane + size_t(gid)];
  const float q3 = Q_hat[3ULL * plane + size_t(gid)];
  const float q4 = Q_hat[4ULL * plane + size_t(gid)];
  const float q5 = Q_hat[5ULL * plane + size_t(gid)];
  const float q6 = Q_hat[6ULL * plane + size_t(gid)];
  const float q7 = Q_hat[7ULL * plane + size_t(gid)];
  { const size_t off = 0ULL * plane + size_t(gid); const float v = q0 - q2 + q6 + q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + size_t(gid); const float v = q0 + q2 + q4 + q5; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 2ULL * plane + size_t(gid); const float v = -q1 + q3 + q6 - q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 3ULL * plane + size_t(gid); const float v = q1 + q3 + q4 - q5; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_recombine_V_h_f32(const float* __restrict__ Q_hat, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t plane = size_t(p.M) * size_t(p.N);
  if (size_t(gid) >= plane) return;
  const float q0 = Q_hat[0ULL * plane + size_t(gid)];
  const float q1 = Q_hat[1ULL * plane + size_t(gid)];
  const float q2 = Q_hat[2ULL * plane + size_t(gid)];
  const float q3 = Q_hat[3ULL * plane + size_t(gid)];
  const float q4 = Q_hat[4ULL * plane + size_t(gid)];
  const float q5 = Q_hat[5ULL * plane + size_t(gid)];
  const float q6 = Q_hat[6ULL * plane + size_t(gid)];
  const float q7 = Q_hat[7ULL * plane + size_t(gid)];
  { const size_t off = 0ULL * plane + size_t(gid); const float v = q0 - q3 + q6 + q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + size_t(gid); const float v = q0 + q3 + q4 + q5; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 2ULL * plane + size_t(gid); const float v = q1 + q2 + q4 - q5; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 3ULL * plane + size_t(gid); const float v = -q1 + q2 - q6 + q7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}


// ----------------------------------------------------------------------------
// Phase 11 (v0.11) CUDA: In-Pack NF4_G32 & NF3_G16 STE QAT in QuatH 8M Pack
//   Supports FP32, FP16 (__half), and native BF16 (__nv_bfloat16, sm_80+)!
// ----------------------------------------------------------------------------
inline dim3 wb_cuda_grid_wbpack_h_8m(uint32_t Ka, uint32_t Na, uint32_t qat_mode) {
  if (qat_mode == WB_QAT_NF3_G16) return dim3(wb_ceil_div(Na, 32U), 1U, 1U);
  return dim3(wb_ceil_div(Na, 32U), wb_ceil_div(Ka, 32U), 1U);
}
inline dim3 wb_cuda_block_wbpack_h_8m(uint32_t qat_mode) {
  return (qat_mode == WB_QAT_NF3_G16) ? dim3(32U, 4U, 1U) : dim3(32U, 1U, 1U);
}

WB_CU_HD float wb_cu_v11_round_f16_scale(float f) {
  uint32_t u = 0U;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000U;
  const int32_t exp = int32_t((u >> 23) & 0xFFU) - 127;
  uint32_t mant = u & 0x7FFFFFU;
  uint32_t h = 0U;
  if (exp == 128) {
    h = sign | 0x7C00U | (mant != 0U ? 0x0200U : 0U);
  } else if (exp > 15) {
    h = sign | 0x7BFFU;
  } else if (exp < -14) {
    if (exp < -24) {
      h = sign;
    } else {
      mant |= 0x800000U;
      const uint32_t sh = uint32_t(-14 - exp + 13);
      const uint32_t hm = (mant + (1U << (sh - 1U))) >> sh;
      h = sign | (hm & 0x3FFU);
    }
  } else {
    const uint32_t he = uint32_t(exp + 15) << 10;
    const uint32_t hm = (mant + 0x1000U) >> 13;
    h = (hm >= 0x400U) ? (sign | (he + 0x400U)) : (sign | he | hm);
  }
  const uint32_t hs = (h & 0x8000U) << 16;
  const uint32_t hexp = (h >> 10) & 0x1FU;
  const uint32_t hmant = h & 0x3FFU;
  uint32_t out_u = 0U;
  if (hexp == 0U) {
    if (hmant == 0U) {
      out_u = hs;
    } else {
      uint32_t m = hmant;
      int32_t e = -14;
      while ((m & 0x400U) == 0U) { m <<= 1; --e; }
      m &= 0x3FFU;
      out_u = hs | (uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (hexp == 31U) {
    out_u = hs | 0x7F800000U | (hmant << 13);
  } else {
    out_u = hs | ((hexp + 112U) << 23) | (hmant << 13);
  }
  float out_f = 0.0f;
  std::memcpy(&out_f, &out_u, 4);
  return out_f;
}

WB_CU_HD float wb_cu_v11_fake_quant_nf4(float w, float sc, float inv_sc) {
  if (sc <= 0.0f) return 0.0f;
  static constexpr float cb[16] = {
      -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
      -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
       0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
       0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
  const float v = w * inv_sc;
  uint32_t best = 7U;
  float best_d = fabsf(v);
  for (uint32_t i = 0U; i < 16U; ++i) {
    const float d = fabsf(v - cb[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return sc * cb[best];
}

WB_CU_HD float wb_cu_v11_fake_quant_nf3(float w, float gsc, float inv_gsc) {
  if (gsc <= 0.0f) return 0.0f;
  static constexpr float cb[8] = {
      -1.0f, -0.6245087f, -0.3513123f, -0.1138941f,
       0.1138941f, 0.3513123f, 0.6245087f, 1.0f};
  const float v = w * inv_gsc;
  uint32_t best = 0U;
  float best_d = fabsf(v - cb[0]);
  for (uint32_t i = 1U; i < 8U; ++i) {
    const float d = fabsf(v - cb[i]);
    if (d < best_d) { best_d = d; best = i; }
  }
  return gsc * cb[best];
}
__global__ void wb_cuda_wbpack_h_8m_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbQatPackParams p) {
  const uint32_t Ka = p.Ka, Na = p.Na;
  const uint32_t n = blockIdx.x * 32U + threadIdx.x;
  const size_t stride = size_t(Ka) * size_t(Na);
  if (p.qat_mode == WB_QAT_OFF) {
    if (n >= Na) return;
    const uint32_t k0 = blockIdx.y * 32U;
    const uint32_t k1 = (k0 + 32U < Ka) ? (k0 + 32U) : Ka;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = src[0ULL * stride + pos];
      const float s1 = src[1ULL * stride + pos];
      const float s2 = src[2ULL * stride + pos];
      const float s3 = src[3ULL * stride + pos];
      dst[0ULL * stride + pos] = s0 + s1;
      dst[1ULL * stride + pos] = s2 - s3;
      dst[2ULL * stride + pos] = s2 + s3;
      dst[3ULL * stride + pos] = -s0 + s1;
      dst[4ULL * stride + pos] = s1 + s2;
      dst[5ULL * stride + pos] = s1 - s2;
      dst[6ULL * stride + pos] = s0 - s3;
      dst[7ULL * stride + pos] = s0 + s3;
    }
    return;
  }
  if (p.qat_mode == WB_QAT_NF4_G32) {
    if (n >= Na) return;
    const uint32_t k0 = blockIdx.y * 32U;
    const uint32_t k1 = (k0 + 32U < Ka) ? (k0 + 32U) : Ka;
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > am0) am0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > am1) am1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > am2) am2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > am3) am3 = v3;
    }
    const float sc0 = wb_cu_v11_round_f16_scale(am0), inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
    const float sc1 = wb_cu_v11_round_f16_scale(am1), inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
    const float sc2 = wb_cu_v11_round_f16_scale(am2), inv2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;
    const float sc3 = wb_cu_v11_round_f16_scale(am3), inv3 = (sc3 > 0.0f) ? (1.0f / sc3) : 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = wb_cu_v11_fake_quant_nf4(src[0ULL * stride + pos], sc0, inv0);
      const float s1 = wb_cu_v11_fake_quant_nf4(src[1ULL * stride + pos], sc1, inv1);
      const float s2 = wb_cu_v11_fake_quant_nf4(src[2ULL * stride + pos], sc2, inv2);
      const float s3 = wb_cu_v11_fake_quant_nf4(src[3ULL * stride + pos], sc3, inv3);
      dst[0ULL * stride + pos] = s0 + s1;
      dst[1ULL * stride + pos] = s2 - s3;
      dst[2ULL * stride + pos] = s2 + s3;
      dst[3ULL * stride + pos] = -s0 + s1;
      dst[4ULL * stride + pos] = s1 + s2;
      dst[5ULL * stride + pos] = s1 - s2;
      dst[6ULL * stride + pos] = s0 - s3;
      dst[7ULL * stride + pos] = s0 + s3;
    }
    return;
  }
  __shared__ float sh_max[4][4][32];
  float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;
  if (n < Na) {
    for (uint32_t kk = threadIdx.y; kk < Ka; kk += 4U) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > rm0) rm0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > rm1) rm1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > rm2) rm2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > rm3) rm3 = v3;
    }
  }
  sh_max[0][threadIdx.y][threadIdx.x] = rm0;
  sh_max[1][threadIdx.y][threadIdx.x] = rm1;
  sh_max[2][threadIdx.y][threadIdx.x] = rm2;
  sh_max[3][threadIdx.y][threadIdx.x] = rm3;
  __syncthreads();
  if (n >= Na) return;
  auto max4 = [&](int pl_i) {
    float a = sh_max[pl_i][0][threadIdx.x], b = sh_max[pl_i][1][threadIdx.x];
    float c = sh_max[pl_i][2][threadIdx.x], d = sh_max[pl_i][3][threadIdx.x];
    float ab = (a > b) ? a : b, cd = (c > d) ? c : d;
    return (ab > cd) ? ab : cd;
  };
  const float msc0 = wb_cu_v11_round_f16_scale(max4(0));
  const float msc1 = wb_cu_v11_round_f16_scale(max4(1));
  const float msc2 = wb_cu_v11_round_f16_scale(max4(2));
  const float msc3 = wb_cu_v11_round_f16_scale(max4(3));
  const uint32_t n_groups = (Ka + 15U) / 16U;
  auto q_sub = [](float am, float msc) -> float {
    if (msc <= 0.0f) return 0.0f;
    int u = int(rintf((am / msc) * 255.0f));
    if (u < 0) u = 0; if (u > 255) u = 255;
    return msc * (float(u) / 255.0f);
  };
  for (uint32_t g = threadIdx.y; g < n_groups; g += 4U) {
    const uint32_t k0 = g * 16U;
    const uint32_t k1 = (k0 + 16U < Ka) ? (k0 + 16U) : Ka;
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > am0) am0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > am1) am1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > am2) am2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > am3) am3 = v3;
    }
    const float gs0 = q_sub(am0, msc0), ig0 = (gs0 > 0.0f) ? (1.0f / gs0) : 0.0f;
    const float gs1 = q_sub(am1, msc1), ig1 = (gs1 > 0.0f) ? (1.0f / gs1) : 0.0f;
    const float gs2 = q_sub(am2, msc2), ig2 = (gs2 > 0.0f) ? (1.0f / gs2) : 0.0f;
    const float gs3 = q_sub(am3, msc3), ig3 = (gs3 > 0.0f) ? (1.0f / gs3) : 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = wb_cu_v11_fake_quant_nf3(src[0ULL * stride + pos], gs0, ig0);
      const float s1 = wb_cu_v11_fake_quant_nf3(src[1ULL * stride + pos], gs1, ig1);
      const float s2 = wb_cu_v11_fake_quant_nf3(src[2ULL * stride + pos], gs2, ig2);
      const float s3 = wb_cu_v11_fake_quant_nf3(src[3ULL * stride + pos], gs3, ig3);
      dst[0ULL * stride + pos] = s0 + s1;
      dst[1ULL * stride + pos] = s2 - s3;
      dst[2ULL * stride + pos] = s2 + s3;
      dst[3ULL * stride + pos] = -s0 + s1;
      dst[4ULL * stride + pos] = s1 + s2;
      dst[5ULL * stride + pos] = s1 - s2;
      dst[6ULL * stride + pos] = s0 - s3;
      dst[7ULL * stride + pos] = s0 + s3;
    }
  }
}
__global__ void wb_cuda_wbpack_h_8m_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    WbQatPackParams p) {
  const uint32_t Ka = p.Ka, Na = p.Na;
  const uint32_t n = blockIdx.x * 32U + threadIdx.x;
  const size_t stride = size_t(Ka) * size_t(Na);
  if (p.qat_mode == WB_QAT_OFF) {
    if (n >= Na) return;
    const uint32_t k0 = blockIdx.y * 32U;
    const uint32_t k1 = (k0 + 32U < Ka) ? (k0 + 32U) : Ka;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = src[0ULL * stride + pos];
      const float s1 = src[1ULL * stride + pos];
      const float s2 = src[2ULL * stride + pos];
      const float s3 = src[3ULL * stride + pos];
      dst[0ULL * stride + pos] = __float2half(s0 + s1);
      dst[1ULL * stride + pos] = __float2half(s2 - s3);
      dst[2ULL * stride + pos] = __float2half(s2 + s3);
      dst[3ULL * stride + pos] = __float2half(-s0 + s1);
      dst[4ULL * stride + pos] = __float2half(s1 + s2);
      dst[5ULL * stride + pos] = __float2half(s1 - s2);
      dst[6ULL * stride + pos] = __float2half(s0 - s3);
      dst[7ULL * stride + pos] = __float2half(s0 + s3);
    }
    return;
  }
  if (p.qat_mode == WB_QAT_NF4_G32) {
    if (n >= Na) return;
    const uint32_t k0 = blockIdx.y * 32U;
    const uint32_t k1 = (k0 + 32U < Ka) ? (k0 + 32U) : Ka;
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > am0) am0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > am1) am1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > am2) am2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > am3) am3 = v3;
    }
    const float sc0 = wb_cu_v11_round_f16_scale(am0), inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
    const float sc1 = wb_cu_v11_round_f16_scale(am1), inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
    const float sc2 = wb_cu_v11_round_f16_scale(am2), inv2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;
    const float sc3 = wb_cu_v11_round_f16_scale(am3), inv3 = (sc3 > 0.0f) ? (1.0f / sc3) : 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = wb_cu_v11_fake_quant_nf4(src[0ULL * stride + pos], sc0, inv0);
      const float s1 = wb_cu_v11_fake_quant_nf4(src[1ULL * stride + pos], sc1, inv1);
      const float s2 = wb_cu_v11_fake_quant_nf4(src[2ULL * stride + pos], sc2, inv2);
      const float s3 = wb_cu_v11_fake_quant_nf4(src[3ULL * stride + pos], sc3, inv3);
      dst[0ULL * stride + pos] = __float2half(s0 + s1);
      dst[1ULL * stride + pos] = __float2half(s2 - s3);
      dst[2ULL * stride + pos] = __float2half(s2 + s3);
      dst[3ULL * stride + pos] = __float2half(-s0 + s1);
      dst[4ULL * stride + pos] = __float2half(s1 + s2);
      dst[5ULL * stride + pos] = __float2half(s1 - s2);
      dst[6ULL * stride + pos] = __float2half(s0 - s3);
      dst[7ULL * stride + pos] = __float2half(s0 + s3);
    }
    return;
  }
  __shared__ float sh_max[4][4][32];
  float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;
  if (n < Na) {
    for (uint32_t kk = threadIdx.y; kk < Ka; kk += 4U) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > rm0) rm0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > rm1) rm1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > rm2) rm2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > rm3) rm3 = v3;
    }
  }
  sh_max[0][threadIdx.y][threadIdx.x] = rm0;
  sh_max[1][threadIdx.y][threadIdx.x] = rm1;
  sh_max[2][threadIdx.y][threadIdx.x] = rm2;
  sh_max[3][threadIdx.y][threadIdx.x] = rm3;
  __syncthreads();
  if (n >= Na) return;
  auto max4 = [&](int pl_i) {
    float a = sh_max[pl_i][0][threadIdx.x], b = sh_max[pl_i][1][threadIdx.x];
    float c = sh_max[pl_i][2][threadIdx.x], d = sh_max[pl_i][3][threadIdx.x];
    float ab = (a > b) ? a : b, cd = (c > d) ? c : d;
    return (ab > cd) ? ab : cd;
  };
  const float msc0 = wb_cu_v11_round_f16_scale(max4(0));
  const float msc1 = wb_cu_v11_round_f16_scale(max4(1));
  const float msc2 = wb_cu_v11_round_f16_scale(max4(2));
  const float msc3 = wb_cu_v11_round_f16_scale(max4(3));
  const uint32_t n_groups = (Ka + 15U) / 16U;
  auto q_sub = [](float am, float msc) -> float {
    if (msc <= 0.0f) return 0.0f;
    int u = int(rintf((am / msc) * 255.0f));
    if (u < 0) u = 0; if (u > 255) u = 255;
    return msc * (float(u) / 255.0f);
  };
  for (uint32_t g = threadIdx.y; g < n_groups; g += 4U) {
    const uint32_t k0 = g * 16U;
    const uint32_t k1 = (k0 + 16U < Ka) ? (k0 + 16U) : Ka;
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > am0) am0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > am1) am1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > am2) am2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > am3) am3 = v3;
    }
    const float gs0 = q_sub(am0, msc0), ig0 = (gs0 > 0.0f) ? (1.0f / gs0) : 0.0f;
    const float gs1 = q_sub(am1, msc1), ig1 = (gs1 > 0.0f) ? (1.0f / gs1) : 0.0f;
    const float gs2 = q_sub(am2, msc2), ig2 = (gs2 > 0.0f) ? (1.0f / gs2) : 0.0f;
    const float gs3 = q_sub(am3, msc3), ig3 = (gs3 > 0.0f) ? (1.0f / gs3) : 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = wb_cu_v11_fake_quant_nf3(src[0ULL * stride + pos], gs0, ig0);
      const float s1 = wb_cu_v11_fake_quant_nf3(src[1ULL * stride + pos], gs1, ig1);
      const float s2 = wb_cu_v11_fake_quant_nf3(src[2ULL * stride + pos], gs2, ig2);
      const float s3 = wb_cu_v11_fake_quant_nf3(src[3ULL * stride + pos], gs3, ig3);
      dst[0ULL * stride + pos] = __float2half(s0 + s1);
      dst[1ULL * stride + pos] = __float2half(s2 - s3);
      dst[2ULL * stride + pos] = __float2half(s2 + s3);
      dst[3ULL * stride + pos] = __float2half(-s0 + s1);
      dst[4ULL * stride + pos] = __float2half(s1 + s2);
      dst[5ULL * stride + pos] = __float2half(s1 - s2);
      dst[6ULL * stride + pos] = __float2half(s0 - s3);
      dst[7ULL * stride + pos] = __float2half(s0 + s3);
    }
  }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_wbpack_h_8m_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    WbQatPackParams p) {
  const uint32_t Ka = p.Ka, Na = p.Na;
  const uint32_t n = blockIdx.x * 32U + threadIdx.x;
  const size_t stride = size_t(Ka) * size_t(Na);
  if (p.qat_mode == WB_QAT_OFF) {
    if (n >= Na) return;
    const uint32_t k0 = blockIdx.y * 32U;
    const uint32_t k1 = (k0 + 32U < Ka) ? (k0 + 32U) : Ka;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = src[0ULL * stride + pos];
      const float s1 = src[1ULL * stride + pos];
      const float s2 = src[2ULL * stride + pos];
      const float s3 = src[3ULL * stride + pos];
      dst[0ULL * stride + pos] = __float2bfloat16(s0 + s1);
      dst[1ULL * stride + pos] = __float2bfloat16(s2 - s3);
      dst[2ULL * stride + pos] = __float2bfloat16(s2 + s3);
      dst[3ULL * stride + pos] = __float2bfloat16(-s0 + s1);
      dst[4ULL * stride + pos] = __float2bfloat16(s1 + s2);
      dst[5ULL * stride + pos] = __float2bfloat16(s1 - s2);
      dst[6ULL * stride + pos] = __float2bfloat16(s0 - s3);
      dst[7ULL * stride + pos] = __float2bfloat16(s0 + s3);
    }
    return;
  }
  if (p.qat_mode == WB_QAT_NF4_G32) {
    if (n >= Na) return;
    const uint32_t k0 = blockIdx.y * 32U;
    const uint32_t k1 = (k0 + 32U < Ka) ? (k0 + 32U) : Ka;
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > am0) am0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > am1) am1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > am2) am2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > am3) am3 = v3;
    }
    const float sc0 = wb_cu_v11_round_f16_scale(am0), inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
    const float sc1 = wb_cu_v11_round_f16_scale(am1), inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
    const float sc2 = wb_cu_v11_round_f16_scale(am2), inv2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;
    const float sc3 = wb_cu_v11_round_f16_scale(am3), inv3 = (sc3 > 0.0f) ? (1.0f / sc3) : 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = wb_cu_v11_fake_quant_nf4(src[0ULL * stride + pos], sc0, inv0);
      const float s1 = wb_cu_v11_fake_quant_nf4(src[1ULL * stride + pos], sc1, inv1);
      const float s2 = wb_cu_v11_fake_quant_nf4(src[2ULL * stride + pos], sc2, inv2);
      const float s3 = wb_cu_v11_fake_quant_nf4(src[3ULL * stride + pos], sc3, inv3);
      dst[0ULL * stride + pos] = __float2bfloat16(s0 + s1);
      dst[1ULL * stride + pos] = __float2bfloat16(s2 - s3);
      dst[2ULL * stride + pos] = __float2bfloat16(s2 + s3);
      dst[3ULL * stride + pos] = __float2bfloat16(-s0 + s1);
      dst[4ULL * stride + pos] = __float2bfloat16(s1 + s2);
      dst[5ULL * stride + pos] = __float2bfloat16(s1 - s2);
      dst[6ULL * stride + pos] = __float2bfloat16(s0 - s3);
      dst[7ULL * stride + pos] = __float2bfloat16(s0 + s3);
    }
    return;
  }
  __shared__ float sh_max[4][4][32];
  float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;
  if (n < Na) {
    for (uint32_t kk = threadIdx.y; kk < Ka; kk += 4U) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > rm0) rm0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > rm1) rm1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > rm2) rm2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > rm3) rm3 = v3;
    }
  }
  sh_max[0][threadIdx.y][threadIdx.x] = rm0;
  sh_max[1][threadIdx.y][threadIdx.x] = rm1;
  sh_max[2][threadIdx.y][threadIdx.x] = rm2;
  sh_max[3][threadIdx.y][threadIdx.x] = rm3;
  __syncthreads();
  if (n >= Na) return;
  auto max4 = [&](int pl_i) {
    float a = sh_max[pl_i][0][threadIdx.x], b = sh_max[pl_i][1][threadIdx.x];
    float c = sh_max[pl_i][2][threadIdx.x], d = sh_max[pl_i][3][threadIdx.x];
    float ab = (a > b) ? a : b, cd = (c > d) ? c : d;
    return (ab > cd) ? ab : cd;
  };
  const float msc0 = wb_cu_v11_round_f16_scale(max4(0));
  const float msc1 = wb_cu_v11_round_f16_scale(max4(1));
  const float msc2 = wb_cu_v11_round_f16_scale(max4(2));
  const float msc3 = wb_cu_v11_round_f16_scale(max4(3));
  const uint32_t n_groups = (Ka + 15U) / 16U;
  auto q_sub = [](float am, float msc) -> float {
    if (msc <= 0.0f) return 0.0f;
    int u = int(rintf((am / msc) * 255.0f));
    if (u < 0) u = 0; if (u > 255) u = 255;
    return msc * (float(u) / 255.0f);
  };
  for (uint32_t g = threadIdx.y; g < n_groups; g += 4U) {
    const uint32_t k0 = g * 16U;
    const uint32_t k1 = (k0 + 16U < Ka) ? (k0 + 16U) : Ka;
    float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float v0 = fabsf(src[0ULL * stride + pos]); if (v0 > am0) am0 = v0;
      const float v1 = fabsf(src[1ULL * stride + pos]); if (v1 > am1) am1 = v1;
      const float v2 = fabsf(src[2ULL * stride + pos]); if (v2 > am2) am2 = v2;
      const float v3 = fabsf(src[3ULL * stride + pos]); if (v3 > am3) am3 = v3;
    }
    const float gs0 = q_sub(am0, msc0), ig0 = (gs0 > 0.0f) ? (1.0f / gs0) : 0.0f;
    const float gs1 = q_sub(am1, msc1), ig1 = (gs1 > 0.0f) ? (1.0f / gs1) : 0.0f;
    const float gs2 = q_sub(am2, msc2), ig2 = (gs2 > 0.0f) ? (1.0f / gs2) : 0.0f;
    const float gs3 = q_sub(am3, msc3), ig3 = (gs3 > 0.0f) ? (1.0f / gs3) : 0.0f;
    for (uint32_t kk = k0; kk < k1; ++kk) {
      const size_t pos = size_t(kk) * size_t(Na) + size_t(n);
      const float s0 = wb_cu_v11_fake_quant_nf3(src[0ULL * stride + pos], gs0, ig0);
      const float s1 = wb_cu_v11_fake_quant_nf3(src[1ULL * stride + pos], gs1, ig1);
      const float s2 = wb_cu_v11_fake_quant_nf3(src[2ULL * stride + pos], gs2, ig2);
      const float s3 = wb_cu_v11_fake_quant_nf3(src[3ULL * stride + pos], gs3, ig3);
      dst[0ULL * stride + pos] = __float2bfloat16(s0 + s1);
      dst[1ULL * stride + pos] = __float2bfloat16(s2 - s3);
      dst[2ULL * stride + pos] = __float2bfloat16(s2 + s3);
      dst[3ULL * stride + pos] = __float2bfloat16(-s0 + s1);
      dst[4ULL * stride + pos] = __float2bfloat16(s1 + s2);
      dst[5ULL * stride + pos] = __float2bfloat16(s1 - s2);
      dst[6ULL * stride + pos] = __float2bfloat16(s0 - s3);
      dst[7ULL * stride + pos] = __float2bfloat16(s0 + s3);
    }
  }
}
#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800
// ----------------------------------------------------------------------------
// Phase 8 (v0.8) CUDA: HERK / HERSQ / AOL / Fused Polar Express for `h` (d=4)
// ----------------------------------------------------------------------------

__global__ void wb_cuda_polar_init_h_f32_f16(
    const float* __restrict__ W, const float* __restrict__ sum_sq_buf,
    float* __restrict__ X_f, __half* __restrict__ X_h, WbPolarStepParams p) {
  const size_t gid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  const size_t total = 4ULL * size_t(p.M) * size_t(p.N);
  if (gid >= total) return;
  const float fnorm = sqrtf(4.0f * (sum_sq_buf[0] > 0.0f ? sum_sq_buf[0] : 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  if (X_h) X_h[gid] = __float2half(v);
}

__global__ void wb_cuda_polar_aol_scales_h_f32(
    const float* __restrict__ A0, float* __restrict__ s_out, WbPolarStepParams p) {
  const uint32_t G = p.M, row = blockIdx.x, tid = threadIdx.x;
  if (row >= G) return;
  const size_t strideA = size_t(G) * size_t(G), row_base = size_t(row) * size_t(G);
  float acc = 0.0f;
  for (uint32_t j = tid; j < G; j += 256U) {
    const size_t off = row_base + size_t(j);
    float n2 = 0.0f;
    { const float v = A0[0ULL * strideA + off]; n2 += v * v; }
    { const float v = A0[1ULL * strideA + off]; n2 += v * v; }
    { const float v = A0[2ULL * strideA + off]; n2 += v * v; }
    { const float v = A0[3ULL * strideA + off]; n2 += v * v; }
    acc += sqrtf(n2);
  }
  __shared__ float sh[256];
  sh[tid] = acc;
  __syncthreads();
  for (uint32_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  if (tid == 0U) {
    const float r_i = sh[0];
    s_out[row] = (r_i > 1e-12f) ? (1.0f / (sqrtf(r_i) * p.safety)) : 0.0f;
  }
}

__global__ void wb_cuda_polar_aol_apply_a_h_f32_f16(
    float* __restrict__ A_f, __half* __restrict__ A_h, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const size_t strideA = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  { const size_t off = 0ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_h) A_h[off] = __float2half(v); }
  { const size_t off = 1ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_h) A_h[off] = __float2half(v); }
  { const size_t off = 2ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_h) A_h[off] = __float2half(v); }
  { const size_t off = 3ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_h) A_h[off] = __float2half(v); }
}

__global__ void wb_cuda_polar_aol_apply_x_h_f32_f16(
    float* __restrict__ X_f, __half* __restrict__ X_h, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t R = p.M, C = p.N, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0U) ? s[r] : s[c];
  const size_t strideX = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c);
  { const size_t off = 0ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_h) X_h[off] = __float2half(v); }
  { const size_t off = 1ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_h) X_h[off] = __float2half(v); }
  { const size_t off = 2ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_h) X_h[off] = __float2half(v); }
  { const size_t off = 3ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_h) X_h[off] = __float2half(v); }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_polar_init_h_f32_bf16(
    const float* __restrict__ W, const float* __restrict__ sum_sq_buf,
    float* __restrict__ X_f, __nv_bfloat16* __restrict__ X_bf, WbPolarStepParams p) {
  const size_t gid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  const size_t total = 4ULL * size_t(p.M) * size_t(p.N);
  if (gid >= total) return;
  const float fnorm = sqrtf(4.0f * (sum_sq_buf[0] > 0.0f ? sum_sq_buf[0] : 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  if (X_bf) X_bf[gid] = __float2bfloat16(v);
}

__global__ void wb_cuda_polar_aol_apply_a_h_f32_bf16(
    float* __restrict__ A_f, __nv_bfloat16* __restrict__ A_bf, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const size_t strideA = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  { const size_t off = 0ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_bf) A_bf[off] = __float2bfloat16(v); }
  { const size_t off = 1ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_bf) A_bf[off] = __float2bfloat16(v); }
  { const size_t off = 2ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_bf) A_bf[off] = __float2bfloat16(v); }
  { const size_t off = 3ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_bf) A_bf[off] = __float2bfloat16(v); }
}

__global__ void wb_cuda_polar_aol_apply_x_h_f32_bf16(
    float* __restrict__ X_f, __nv_bfloat16* __restrict__ X_bf, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t R = p.M, C = p.N, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0U) ? s[r] : s[c];
  const size_t strideX = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c);
  { const size_t off = 0ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_bf) X_bf[off] = __float2bfloat16(v); }
  { const size_t off = 1ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_bf) X_bf[off] = __float2bfloat16(v); }
  { const size_t off = 2ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_bf) X_bf[off] = __float2bfloat16(v); }
  { const size_t off = 3ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_bf) X_bf[off] = __float2bfloat16(v); }
}
#endif

__global__ void wb_cuda_herk_h_fp32(
    const float* __restrict__ X, float* __restrict__ A_f, __half* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const float* L_buf = X; const float* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const float* Ap = L_buf + size_t(ap) * strideL;
      const float* Bp = R_buf + size_t(bp) * strideR;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int t = 0; t < 2; ++t) {
          int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
          int gr = row0 + r, gk = k0 + c;
          sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
          int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
          sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) {
          float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
          float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
          acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
          acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        run_term(2, 2, 1.0f);
        run_term(3, 3, 1.0f);
        break;
      case 1:
        run_term(1, 0, 1.0f);
        run_term(0, 1, -1.0f);
        run_term(3, 2, 1.0f);
        run_term(2, 3, -1.0f);
        break;
      case 2:
        run_term(2, 0, 1.0f);
        run_term(3, 1, -1.0f);
        run_term(0, 2, -1.0f);
        run_term(1, 3, 1.0f);
        break;
      case 3:
        run_term(3, 0, 1.0f);
        run_term(2, 1, 1.0f);
        run_term(1, 2, -1.0f);
        run_term(0, 3, -1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const float* Ap = L_buf + size_t(ap) * strideL;
      const float* Bp = R_buf + size_t(bp) * strideR;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int t = 0; t < 2; ++t) {
          int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
          int gr = row0 + r, gk = k0 + c;
          sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
          int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
          sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) {
          float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
          float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
          acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
          acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        run_term(2, 2, 1.0f);
        run_term(3, 3, 1.0f);
        break;
      case 1:
        run_term(0, 1, 1.0f);
        run_term(1, 0, -1.0f);
        run_term(2, 3, -1.0f);
        run_term(3, 2, 1.0f);
        break;
      case 2:
        run_term(0, 2, 1.0f);
        run_term(1, 3, 1.0f);
        run_term(2, 0, -1.0f);
        run_term(3, 1, -1.0f);
        break;
      case 3:
        run_term(0, 3, 1.0f);
        run_term(1, 2, -1.0f);
        run_term(2, 1, 1.0f);
        run_term(3, 0, -1.0f);
        break;
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
          if (A_h) { A_h[off_u] = __float2half(raw_v); A_h[off_l] = __float2half(mv); }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
          if (A_f) A_f[off_u] = dv;
          if (A_h) A_h[off_u] = __float2half(dv);
        }
      }
    }
  }
}

__global__ void wb_cuda_hersq_h_fp32(
    const float* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = A; const float* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
          if (A2_f) A2_f[off_u] = dv;
        }
      }
    }
  }
}

__global__ void wb_cuda_polar_b_h_fp32(
    const float* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __half* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = A_in; const float* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = p.b_t * A_f[off_u] + p.c_t * vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
          if (B_h) { B_h[off_u] = __float2half(raw_v); B_h[off_l] = __float2half(mv); }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
          if (B_f) B_f[off_u] = dv;
          if (B_h) B_h[off_u] = __float2half(dv);
        }
      }
    }
  }
}

__global__ void wb_cuda_polar_x_h_fp32(
    const float* __restrict__ B_in, const float* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __half* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const float* L_buf = is_tall ? X_in : B_in;
  const float* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideX;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {
    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? vals[dr][dc] : (p.a_t * X_fi[off] + vals[dr][dc]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2half(v);
    }
  }
}

__global__ void wb_cuda_herk_h_wmma_f16(
    const __half* __restrict__ X, float* __restrict__ A_f, __half* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const __half* L_buf = X; const __half* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __half* Ap = L_buf + size_t(ap) * strideL;
      const __half* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        run_term(2, 2, 1.0f);
        run_term(3, 3, 1.0f);
        break;
      case 1:
        run_term(1, 0, 1.0f);
        run_term(0, 1, -1.0f);
        run_term(3, 2, 1.0f);
        run_term(2, 3, -1.0f);
        break;
      case 2:
        run_term(2, 0, 1.0f);
        run_term(3, 1, -1.0f);
        run_term(0, 2, -1.0f);
        run_term(1, 3, 1.0f);
        break;
      case 3:
        run_term(3, 0, 1.0f);
        run_term(2, 1, 1.0f);
        run_term(1, 2, -1.0f);
        run_term(0, 3, -1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __half* Ap = L_buf + size_t(ap) * strideL;
      const __half* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        run_term(2, 2, 1.0f);
        run_term(3, 3, 1.0f);
        break;
      case 1:
        run_term(0, 1, 1.0f);
        run_term(1, 0, -1.0f);
        run_term(2, 3, -1.0f);
        run_term(3, 2, 1.0f);
        break;
      case 2:
        run_term(0, 2, 1.0f);
        run_term(1, 3, 1.0f);
        run_term(2, 0, -1.0f);
        run_term(3, 1, -1.0f);
        break;
      case 3:
        run_term(0, 3, 1.0f);
        run_term(1, 2, -1.0f);
        run_term(2, 1, 1.0f);
        run_term(3, 0, -1.0f);
        break;
    }
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
        if (A_h) { A_h[off_u] = __float2half(raw_v); A_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (A_f) A_f[off_u] = dv;
        if (A_h) A_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_hersq_h_wmma_f16(
    const __half* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = A; const __half* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (A2_f) A2_f[off_u] = dv;
      }
    }
  }
}

__global__ void wb_cuda_polar_b_h_wmma_f16(
    const __half* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __half* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = A_in; const __half* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = p.b_t * A_f[off_u] + p.c_t * pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
        if (B_h) { B_h[off_u] = __float2half(raw_v); B_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (B_f) B_f[off_u] = dv;
        if (B_h) B_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_x_h_wmma_f16(
    const __half* __restrict__ B_in, const __half* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __half* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const __half* L_buf = is_tall ? X_in : B_in;
  const __half* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideX;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? pos_reg[step] : (p.a_t * X_fi[off] + pos_reg[step]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2half(v);
    }
  }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_herk_h_wmma_bf16(
    const __nv_bfloat16* __restrict__ X, float* __restrict__ A_f, __nv_bfloat16* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = X; const __nv_bfloat16* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
      const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        run_term(2, 2, 1.0f);
        run_term(3, 3, 1.0f);
        break;
      case 1:
        run_term(1, 0, 1.0f);
        run_term(0, 1, -1.0f);
        run_term(3, 2, 1.0f);
        run_term(2, 3, -1.0f);
        break;
      case 2:
        run_term(2, 0, 1.0f);
        run_term(3, 1, -1.0f);
        run_term(0, 2, -1.0f);
        run_term(1, 3, 1.0f);
        break;
      case 3:
        run_term(3, 0, 1.0f);
        run_term(2, 1, 1.0f);
        run_term(1, 2, -1.0f);
        run_term(0, 3, -1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
      const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        run_term(1, 1, 1.0f);
        run_term(2, 2, 1.0f);
        run_term(3, 3, 1.0f);
        break;
      case 1:
        run_term(0, 1, 1.0f);
        run_term(1, 0, -1.0f);
        run_term(2, 3, -1.0f);
        run_term(3, 2, 1.0f);
        break;
      case 2:
        run_term(0, 2, 1.0f);
        run_term(1, 3, 1.0f);
        run_term(2, 0, -1.0f);
        run_term(3, 1, -1.0f);
        break;
      case 3:
        run_term(0, 3, 1.0f);
        run_term(1, 2, -1.0f);
        run_term(2, 1, 1.0f);
        run_term(3, 0, -1.0f);
        break;
    }
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
        if (A_h) { A_h[off_u] = __float2bfloat16(raw_v); A_h[off_l] = __float2bfloat16(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (A_f) A_f[off_u] = dv;
        if (A_h) A_h[off_u] = __float2bfloat16(dv);
      }
    }
  }
}

__global__ void wb_cuda_hersq_h_wmma_bf16(
    const __nv_bfloat16* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = A; const __nv_bfloat16* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (A2_f) A2_f[off_u] = dv;
      }
    }
  }
}

__global__ void wb_cuda_polar_b_h_wmma_bf16(
    const __nv_bfloat16* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __nv_bfloat16* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = A_in; const __nv_bfloat16* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = p.b_t * A_f[off_u] + p.c_t * pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
        if (B_h) { B_h[off_u] = __float2bfloat16(raw_v); B_h[off_l] = __float2bfloat16(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (B_f) B_f[off_u] = dv;
        if (B_h) B_h[off_u] = __float2bfloat16(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_x_h_wmma_bf16(
    const __nv_bfloat16* __restrict__ B_in, const __nv_bfloat16* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __nv_bfloat16* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const __nv_bfloat16* L_buf = is_tall ? X_in : B_in;
  const __nv_bfloat16* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideX;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? pos_reg[step] : (p.a_t * X_fi[off] + pos_reg[step]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2bfloat16(v);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

// ----------------------------------------------------------------------------
// Phase 12 (v0.12) CUDA: Gram Newton-Schulz Kernels for `h` (d=4)
// ----------------------------------------------------------------------------

__global__ void wb_cuda_polar_add_eye_h_f32_f16(
    const float* __restrict__ Z_f, float* __restrict__ Q_f, __half* __restrict__ Q_h, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const size_t strideG = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const size_t off = 0ULL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; if (Q_h) Q_h[off] = __float2half(v); }
  { const size_t off = 1ULL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; if (Q_h) Q_h[off] = __float2half(v); }
  { const size_t off = 2ULL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; if (Q_h) Q_h[off] = __float2half(v); }
  { const size_t off = 3ULL * strideG + pos; const float v = Z_f[off]; Q_f[off] = v; if (Q_h) Q_h[off] = __float2half(v); }
}

__global__ void wb_cuda_polar_sym_mm_add_h_fp32(
    const float* __restrict__ P_in, const float* __restrict__ Q_in,
    const float* __restrict__ C_f, float* __restrict__ Out_f, __half* __restrict__ Out_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = P_in; const float* R_buf = Q_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {
    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = (p.b_t == 0.0f) ? (p.c_t * vals[dr][dc]) : (p.b_t * C_f[off_u] + p.c_t * vals[dr][dc]);
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (Out_f) { Out_f[off_u] = raw_v; Out_f[off_l] = mv; }
        if (Out_h) { Out_h[off_u] = __float2half(raw_v); Out_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (Out_f) Out_f[off_u] = dv;
        if (Out_h) Out_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_sym_mm_add_h_wmma_f16(
    const __half* __restrict__ P_in, const __half* __restrict__ Q_in,
    const float* __restrict__ C_f, float* __restrict__ Out_f, __half* __restrict__ Out_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = P_in; const __half* R_buf = Q_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = (p.b_t == 0.0f) ? (p.c_t * pos_reg[step]) : (p.b_t * C_f[off_u] + p.c_t * pos_reg[step]);
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (Out_f) { Out_f[off_u] = raw_v; Out_f[off_l] = mv; }
        if (Out_h) { Out_h[off_u] = __float2half(raw_v); Out_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (Out_f) Out_f[off_u] = dv;
        if (Out_h) Out_h[off_u] = __float2half(dv);
      }
    }
  }
}

// Phase 9 (v0.9): CUDA NVFP4_G16 Algebraic GEMM (`h`, E2M1 + UE4M3, 0 B dequant buffer)
__global__ void wb_cuda_gemm_fwd_nvfp4_h(
    const float* __restrict__ A,
    const uint8_t* __restrict__ W_qs,
    const uint8_t* __restrict__ W_scales,
    float* __restrict__ C,
    WbSubbyteGemmParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), ng = int(p.K_pad >> 4);
  const int plane_out = int(blockIdx.z);
  if (plane_out >= 4) return;
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  if (row0 >= M || col0 >= N) return;
  const size_t strideA = size_t(M) * size_t(K), strideC = size_t(M) * size_t(N);
  const size_t strideQ = size_t(N) * size_t(ng) * 8ULL, strideS = size_t(N) * size_t(ng);
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = A + size_t(ap) * strideA;
    const uint8_t* Qp = W_qs + size_t(bp) * strideQ;
    const uint8_t* Sp = W_scales + size_t(bp) * strideS;
    for (int g = 0; g < ng; ++g) {
      const int k0 = g << 4;
      for (int t = 0; t < 2; ++t) {
        const int ar = int(threadIdx.y) * 2 + t, ac = int(threadIdx.x);
        const int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? Ap[size_t(gr) * size_t(K) + size_t(gk)] : 0.0f;
        const int bn = int(threadIdx.x) * 2 + t, bk = int(threadIdx.y);
        const int gn = col0 + bn, gkB = k0 + bk;
        if (gn < N && gkB < K) {
          const float gsc = wb_ue4m3_decode(Sp[size_t(gn) * size_t(ng) + size_t(g)]) * p.tensor_scale;
          const uint8_t byte_q = Qp[(size_t(gn) * size_t(ng) + size_t(g)) * 8ULL + size_t(bk >> 1)];
          const uint8_t nib = (bk & 1) ? uint8_t(byte_q >> 4) : uint8_t(byte_q & 0x0FU);
          sB[bk][bn] = gsc * wb_e2m1_decode(nib);
        } else {
          sB[bk][bn] = 0.0f;
        }
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        const float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        const float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      run_term(1, 1, -1.0f);
      run_term(2, 2, -1.0f);
      run_term(3, 3, -1.0f);
      break;
    case 1:
      run_term(0, 1, 1.0f);
      run_term(1, 0, 1.0f);
      run_term(2, 3, 1.0f);
      run_term(3, 2, -1.0f);
      break;
    case 2:
      run_term(0, 2, 1.0f);
      run_term(1, 3, -1.0f);
      run_term(2, 0, 1.0f);
      run_term(3, 1, 1.0f);
      break;
    case 3:
      run_term(0, 3, 1.0f);
      run_term(1, 2, 1.0f);
      run_term(2, 1, -1.0f);
      run_term(3, 0, 1.0f);
      break;
  }
  float* Cp = C + size_t(plane_out) * strideC;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {
    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;
    if (gr < M && gc < N) {
      const size_t off = size_t(gr) * size_t(N) + size_t(gc);
      Cp[off] = (p.beta == 0.0f) ? (p.alpha * vals[dr][dc]) : (p.alpha * vals[dr][dc] + p.beta * Cp[off]);
    }
  }
}

__global__ void wb_cuda_wbpack_h_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  const float x2 = __half2float(src[2ULL * plane + pos]);
  const float x3 = __half2float(src[3ULL * plane + pos]);
  dst[0ULL * plane + pos] = __float2half(x0);
  dst[1ULL * plane + pos] = __float2half(x1);
  dst[2ULL * plane + pos] = __float2half(x2);
  dst[3ULL * plane + pos] = __float2half(x3);
}

__global__ void wb_cuda_wbpack_h_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  dst[0ULL * plane + pos] = x0;
  dst[1ULL * plane + pos] = x1;
  dst[2ULL * plane + pos] = x2;
  dst[3ULL * plane + pos] = x3;
}

__global__ void wb_cuda_wbpack_h_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  dst[0ULL * plane + pos] = __float2half(x0);
  dst[1ULL * plane + pos] = __float2half(x1);
  dst[2ULL * plane + pos] = __float2half(x2);
  dst[3ULL * plane + pos] = __float2half(x3);
}

__global__ void wb_cuda_rm_to_wb_h_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(C) * 4ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  const float x2 = src[rm_base + 2ULL * size_t(C)];
  const float x3 = src[rm_base + 3ULL * size_t(C)];
  dst[0ULL * plane + pos] = __float2half(x0);
  dst[1ULL * plane + pos] = __float2half(x1);
  dst[2ULL * plane + pos] = __float2half(x2);
  dst[3ULL * plane + pos] = __float2half(x3);
}

__global__ void wb_cuda_rm_to_wb_h_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(C) * 4ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  const float x2 = src[rm_base + 2ULL * size_t(C)];
  const float x3 = src[rm_base + 3ULL * size_t(C)];
  dst[0ULL * plane + pos] = x0;
  dst[1ULL * plane + pos] = x1;
  dst[2ULL * plane + pos] = x2;
  dst[3ULL * plane + pos] = x3;
}

__global__ void wb_cuda_wbunpack_h_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  const float y2 = src[2ULL * plane + pos];
  const float y3 = src[3ULL * plane + pos];
  {
    const size_t off = 0ULL * plane + pos;
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 2ULL * plane + pos;
    const float v = y2;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 3ULL * plane + pos;
    const float v = y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_wb_to_rm_h_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  const float y2 = src[2ULL * plane + pos];
  const float y3 = src[3ULL * plane + pos];
  const size_t rm_base = size_t(r) * (size_t(C) * 4ULL) + size_t(c);
  {
    const size_t off = rm_base + 0ULL * size_t(C);
    const float v = y0;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 1ULL * size_t(C);
    const float v = y1;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 2ULL * size_t(C);
    const float v = y2;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 3ULL * size_t(C);
    const float v = y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_polar_pack_h_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ sum_sq_buf,
    WbPolarPackParams p) {
  const uint32_t R = p.R, C = p.C;
  const float fnorm = sqrtf(4.0f * sum_sq_buf[0]);
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = inv_f * src[0ULL * plane + pos];
  const float x1 = inv_f * src[1ULL * plane + pos];
  const float x2 = inv_f * src[2ULL * plane + pos];
  const float x3 = inv_f * src[3ULL * plane + pos];
  dst[0ULL * plane + pos] = x0;
  dst[1ULL * plane + pos] = x1;
  dst[2ULL * plane + pos] = x2;
  dst[3ULL * plane + pos] = x3;
}

__global__ void wb_cuda_polar_unpack_h_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  const float y2 = src[2ULL * plane + pos];
  const float y3 = src[3ULL * plane + pos];
  {
    const size_t off = 0ULL * plane + pos;
    const float v = y0;
    dst[off] = v;
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = y1;
    dst[off] = v;
  }
  {
    const size_t off = 2ULL * plane + pos;
    const float v = y2;
    dst[off] = v;
  }
  {
    const size_t off = 3ULL * plane + pos;
    const float v = y3;
    dst[off] = v;
  }
}

// ----------------------------------------------------------------------------
// CUDA Algebra: Cl(3,0) (dim=8, sig=M_2(C))
// ----------------------------------------------------------------------------

__global__ void wb_cuda_wbpack_cl30_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  const float x2 = __half2float(src[2ULL * plane + pos]);
  const float x3 = __half2float(src[3ULL * plane + pos]);
  const float x4 = __half2float(src[4ULL * plane + pos]);
  const float x5 = __half2float(src[5ULL * plane + pos]);
  const float x6 = __half2float(src[6ULL * plane + pos]);
  const float x7 = __half2float(src[7ULL * plane + pos]);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x0 - 0.707106781f * x1);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x0 + 0.707106781f * x1);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x6 - 0.707106781f * x7);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.707106781f * x6 - 0.707106781f * x7);
}

__global__ void wb_cuda_wbpack_cl30_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.707106781f * x0 - 0.707106781f * x1;
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.707106781f * x0 + 0.707106781f * x1;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.707106781f * x6 - 0.707106781f * x7;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.707106781f * x6 - 0.707106781f * x7;
}

__global__ void wb_cuda_wbpack_cl30_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x0 - 0.707106781f * x1);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x0 + 0.707106781f * x1);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x6 - 0.707106781f * x7);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.707106781f * x6 - 0.707106781f * x7);
}

__global__ void wb_cuda_rm_to_wb_cl30_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t rm_base = size_t(r) * (size_t(C) * 8ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  const float x2 = src[rm_base + 2ULL * size_t(C)];
  const float x3 = src[rm_base + 3ULL * size_t(C)];
  const float x4 = src[rm_base + 4ULL * size_t(C)];
  const float x5 = src[rm_base + 5ULL * size_t(C)];
  const float x6 = src[rm_base + 6ULL * size_t(C)];
  const float x7 = src[rm_base + 7ULL * size_t(C)];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x0 - 0.707106781f * x1);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x0 + 0.707106781f * x1);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x6 - 0.707106781f * x7);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.707106781f * x6 - 0.707106781f * x7);
}

__global__ void wb_cuda_rm_to_wb_cl30_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t rm_base = size_t(r) * (size_t(C) * 8ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  const float x2 = src[rm_base + 2ULL * size_t(C)];
  const float x3 = src[rm_base + 3ULL * size_t(C)];
  const float x4 = src[rm_base + 4ULL * size_t(C)];
  const float x5 = src[rm_base + 5ULL * size_t(C)];
  const float x6 = src[rm_base + 6ULL * size_t(C)];
  const float x7 = src[rm_base + 7ULL * size_t(C)];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.707106781f * x0 - 0.707106781f * x1;
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.706465149f * x2 + 0.706465149f * x3 - 0.0301163398f * x4 + 0.0301163398f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.706465149f * x2 - 0.706465149f * x3 - 0.0301163398f * x4 - 0.0301163398f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.707106781f * x0 + 0.707106781f * x1;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.707106781f * x6 - 0.707106781f * x7;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.0301163398f * x2 + 0.0301163398f * x3 + 0.706465149f * x4 - 0.706465149f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.0301163398f * x2 + 0.0301163398f * x3 - 0.706465149f * x4 - 0.706465149f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.707106781f * x6 - 0.707106781f * x7;
}

__global__ void wb_cuda_wbunpack_cl30_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y1 = src[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y2 = src[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y3 = src[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y4 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y5 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y6 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y7 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  {
    const size_t off = 0ULL * plane + pos;
    const float v = y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = -y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 2ULL * plane + pos;
    const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 3ULL * plane + pos;
    const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 4ULL * plane + pos;
    const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 5ULL * plane + pos;
    const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 6ULL * plane + pos;
    const float v = y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 7ULL * plane + pos;
    const float v = -y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_wb_to_rm_cl30_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const float y0 = src[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y1 = src[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y2 = src[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y3 = src[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y4 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y5 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y6 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y7 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const size_t rm_base = size_t(r) * (size_t(C) * 8ULL) + size_t(c);
  {
    const size_t off = rm_base + 0ULL * size_t(C);
    const float v = y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 1ULL * size_t(C);
    const float v = -y0 + y3;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 2ULL * size_t(C);
    const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 3ULL * size_t(C);
    const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 4ULL * size_t(C);
    const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 5ULL * size_t(C);
    const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 6ULL * size_t(C);
    const float v = y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 7ULL * size_t(C);
    const float v = -y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_polar_pack_cl30_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ sum_sq_buf,
    WbPolarPackParams p) {
  const uint32_t R = p.R, C = p.C;
  const float fnorm = sqrtf(8.0f * sum_sq_buf[0]);
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = inv_f * src[0ULL * plane + pos];
  const float x1 = inv_f * src[1ULL * plane + pos];
  const float x2 = inv_f * src[2ULL * plane + pos];
  const float x3 = inv_f * src[3ULL * plane + pos];
  const float x4 = inv_f * src[4ULL * plane + pos];
  const float x5 = inv_f * src[5ULL * plane + pos];
  const float x6 = inv_f * src[6ULL * plane + pos];
  const float x7 = inv_f * src[7ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = x0 - x1;
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = x0 + x1;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = x6 - x7;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -x6 - x7;
}

__global__ void wb_cuda_polar_unpack_cl30_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y1 = src[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y2 = src[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y3 = src[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y4 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y5 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y6 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y7 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  {
    const size_t off = 0ULL * plane + pos;
    const float v = 0.5f * y0 + 0.5f * y3;
    dst[off] = v;
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = -0.5f * y0 + 0.5f * y3;
    dst[off] = v;
  }
  {
    const size_t off = 2ULL * plane + pos;
    const float v = -0.499546297f * y1 - 0.499546297f * y2 - 0.0212954681f * y5 + 0.0212954681f * y6;
    dst[off] = v;
  }
  {
    const size_t off = 3ULL * plane + pos;
    const float v = 0.499546297f * y1 - 0.499546297f * y2 + 0.0212954681f * y5 + 0.0212954681f * y6;
    dst[off] = v;
  }
  {
    const size_t off = 4ULL * plane + pos;
    const float v = -0.0212954681f * y1 - 0.0212954681f * y2 + 0.499546297f * y5 - 0.499546297f * y6;
    dst[off] = v;
  }
  {
    const size_t off = 5ULL * plane + pos;
    const float v = 0.0212954681f * y1 - 0.0212954681f * y2 - 0.499546297f * y5 - 0.499546297f * y6;
    dst[off] = v;
  }
  {
    const size_t off = 6ULL * plane + pos;
    const float v = 0.5f * y4 - 0.5f * y7;
    dst[off] = v;
  }
  {
    const size_t off = 7ULL * plane + pos;
    const float v = -0.5f * y4 - 0.5f * y7;
    dst[off] = v;
  }
}

__global__ void wb_cuda_phi_pack_cl30_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = x0 - x1;
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = x0 + x1;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = x6 - x7;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -x6 - x7;
}

__global__ void wb_cuda_phi_pack_cl30_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(x0 - x1);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(x0 + x1);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(x6 - x7);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-x6 - x7);
}

__global__ void wb_cuda_spinor_polar_pack_cl30_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ sum_sq_buf,
    WbPolarPackParams p) {
  const uint32_t R = p.R, C = p.C;
  const float fnorm = sqrtf(4.0f * sum_sq_buf[0]);
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = inv_f * src[0ULL * plane + pos];
  const float x1 = inv_f * src[1ULL * plane + pos];
  const float x2 = inv_f * src[2ULL * plane + pos];
  const float x3 = inv_f * src[3ULL * plane + pos];
  const float x4 = inv_f * src[4ULL * plane + pos];
  const float x5 = inv_f * src[5ULL * plane + pos];
  const float x6 = inv_f * src[6ULL * plane + pos];
  const float x7 = inv_f * src[7ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = x0 - x1;
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = x0 + x1;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = x6 - x7;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -x6 - x7;
}

__global__ void wb_cuda_phi_pack_3m_cl30_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c), cplane = 4ULL * plane;
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  const float m0 = x0 - x1;
  const float m1 = -0.999092594f * x2 + 0.999092594f * x3 - 0.0425909362f * x4 + 0.0425909362f * x5;
  const float m2 = -0.999092594f * x2 - 0.999092594f * x3 - 0.0425909362f * x4 - 0.0425909362f * x5;
  const float m3 = x0 + x1;
  const float m4 = x6 - x7;
  const float m5 = -0.0425909362f * x2 + 0.0425909362f * x3 + 0.999092594f * x4 - 0.999092594f * x5;
  const float m6 = 0.0425909362f * x2 + 0.0425909362f * x3 - 0.999092594f * x4 - 0.999092594f * x5;
  const float m7 = -x6 - x7;
  dst[0ULL * cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(m0);
  dst[1ULL * cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(m4);
  dst[2ULL * cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(m0 + m4);
  dst[0ULL * cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(m1);
  dst[1ULL * cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(m5);
  dst[2ULL * cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(m1 + m5);
  dst[0ULL * cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(m2);
  dst[1ULL * cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(m6);
  dst[2ULL * cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(m2 + m6);
  dst[0ULL * cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(m3);
  dst[1ULL * cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(m7);
  dst[2ULL * cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(m3 + m7);
}

__global__ void wb_cuda_wbunpack_3m_UV_cl30_f32(const float* __restrict__ Q3, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.N) return;
  const size_t plane = size_t(p.M) * size_t(p.N), pos = size_t(r) * size_t(p.N) + size_t(c), cplane = 4ULL * plane;
  const float y0 = Q3[0ULL*cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] + Q3[2ULL*cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y4 = Q3[1ULL*cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] + Q3[2ULL*cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y1 = Q3[0ULL*cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] + Q3[2ULL*cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y5 = Q3[1ULL*cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] + Q3[2ULL*cplane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y2 = Q3[0ULL*cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] + Q3[2ULL*cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y6 = Q3[1ULL*cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] + Q3[2ULL*cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y3 = Q3[0ULL*cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] + Q3[2ULL*cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y7 = Q3[1ULL*cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] + Q3[2ULL*cplane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  { const size_t off = 0ULL * plane + pos; const float v = y0 + y3; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + pos; const float v = -y0 + y3; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 2ULL * plane + pos; const float v = -0.999092594f * y1 - 0.999092594f * y2 - 0.0425909362f * y5 + 0.0425909362f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 3ULL * plane + pos; const float v = 0.999092594f * y1 - 0.999092594f * y2 + 0.0425909362f * y5 + 0.0425909362f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 4ULL * plane + pos; const float v = -0.0425909362f * y1 - 0.0425909362f * y2 + 0.999092594f * y5 - 0.999092594f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 5ULL * plane + pos; const float v = 0.0425909362f * y1 - 0.0425909362f * y2 - 0.999092594f * y5 - 0.999092594f * y6; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 6ULL * plane + pos; const float v = y4 - y7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 7ULL * plane + pos; const float v = -y4 - y7; dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

// ----------------------------------------------------------------------------
// CUDA Algebra: R[D4] (dim=8, sig=R + R + R + R + M_2(R))
// ----------------------------------------------------------------------------

__global__ void wb_cuda_wbpack_d4_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  const float x2 = __half2float(src[2ULL * plane + pos]);
  const float x3 = __half2float(src[3ULL * plane + pos]);
  const float x4 = __half2float(src[4ULL * plane + pos]);
  const float x5 = __half2float(src[5ULL * plane + pos]);
  const float x6 = __half2float(src[6ULL * plane + pos]);
  const float x7 = __half2float(src[7ULL * plane + pos]);
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0ULL * plane + pos] = __float2half(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1ULL * plane + pos] = __float2half(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2ULL * plane + pos] = __float2half(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3ULL * plane + pos] = __float2half(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5);
}

__global__ void wb_cuda_wbpack_d4_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0ULL * plane + pos] = 0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3;
  dst[1ULL * plane + pos] = 0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3;
  dst[2ULL * plane + pos] = 0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3;
  dst[3ULL * plane + pos] = 0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5;
}

__global__ void wb_cuda_wbpack_d4_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0ULL * plane + pos] = __float2half(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1ULL * plane + pos] = __float2half(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2ULL * plane + pos] = __float2half(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3ULL * plane + pos] = __float2half(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5);
}

__global__ void wb_cuda_rm_to_wb_d4_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(C) * 8ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  const float x2 = src[rm_base + 2ULL * size_t(C)];
  const float x3 = src[rm_base + 3ULL * size_t(C)];
  const float x4 = src[rm_base + 4ULL * size_t(C)];
  const float x5 = src[rm_base + 5ULL * size_t(C)];
  const float x6 = src[rm_base + 6ULL * size_t(C)];
  const float x7 = src[rm_base + 7ULL * size_t(C)];
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0ULL * plane + pos] = __float2half(0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[1ULL * plane + pos] = __float2half(0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3);
  dst[2ULL * plane + pos] = __float2half(0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[3ULL * plane + pos] = __float2half(0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5);
}

__global__ void wb_cuda_rm_to_wb_d4_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const size_t rm_base = size_t(r) * (size_t(C) * 8ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  const float x2 = src[rm_base + 2ULL * size_t(C)];
  const float x3 = src[rm_base + 3ULL * size_t(C)];
  const float x4 = src[rm_base + 4ULL * size_t(C)];
  const float x5 = src[rm_base + 5ULL * size_t(C)];
  const float x6 = src[rm_base + 6ULL * size_t(C)];
  const float x7 = src[rm_base + 7ULL * size_t(C)];
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0ULL * plane + pos] = 0.353553391f * bt_0 - 0.353553391f * bt_1 - 0.353553391f * bt_2 + 0.353553391f * bt_3;
  dst[1ULL * plane + pos] = 0.353553391f * bt_0 + 0.353553391f * bt_1 + 0.353553391f * bt_2 + 0.353553391f * bt_3;
  dst[2ULL * plane + pos] = 0.353553391f * bt_0 - 0.353553391f * bt_1 + 0.353553391f * bt_2 - 0.353553391f * bt_3;
  dst[3ULL * plane + pos] = 0.353553391f * bt_0 + 0.353553391f * bt_1 - 0.353553391f * bt_2 - 0.353553391f * bt_3;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.5f * x0 - 0.5f * x2 - 0.332182725f * bt_4 + 0.373703943f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.5f * x1 - 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.5f * x1 + 0.5f * x3 - 0.373703943f * bt_4 - 0.332182725f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.5f * x0 - 0.5f * x2 + 0.332182725f * bt_4 - 0.373703943f * bt_5;
}

__global__ void wb_cuda_wbunpack_d4_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  const float y2 = src[2ULL * plane + pos];
  const float y3 = src[3ULL * plane + pos];
  const float y4 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y5 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y6 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y7 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float bt_0 = y0 + y1;
  const float bt_1 = y2 + y3;
  const float bt_2 = y0 - y1;
  const float bt_3 = y2 - y3;
  const float bt_4 = y4 - y7;
  const float bt_5 = y5 + y6;
  {
    const size_t off = 0ULL * plane + pos;
    const float v = bt_0 + bt_1 + y4 + y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = -bt_2 - bt_3 + y5 - y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 2ULL * plane + pos;
    const float v = bt_0 + bt_1 - y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 3ULL * plane + pos;
    const float v = -bt_2 - bt_3 - y5 + y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 4ULL * plane + pos;
    const float v = -bt_2 + bt_3 - 0.66436545f * bt_4 - 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 5ULL * plane + pos;
    const float v = bt_0 - bt_1 + 0.747407886f * bt_4 - 0.66436545f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 6ULL * plane + pos;
    const float v = -bt_2 + bt_3 + 0.66436545f * bt_4 + 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 7ULL * plane + pos;
    const float v = bt_0 - bt_1 - 0.747407886f * bt_4 + 0.66436545f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_wb_to_rm_d4_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  const float y2 = src[2ULL * plane + pos];
  const float y3 = src[3ULL * plane + pos];
  const float y4 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y5 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y6 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y7 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float bt_0 = y0 + y1;
  const float bt_1 = y2 + y3;
  const float bt_2 = y0 - y1;
  const float bt_3 = y2 - y3;
  const float bt_4 = y4 - y7;
  const float bt_5 = y5 + y6;
  const size_t rm_base = size_t(r) * (size_t(C) * 8ULL) + size_t(c);
  {
    const size_t off = rm_base + 0ULL * size_t(C);
    const float v = bt_0 + bt_1 + y4 + y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 1ULL * size_t(C);
    const float v = -bt_2 - bt_3 + y5 - y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 2ULL * size_t(C);
    const float v = bt_0 + bt_1 - y4 - y7;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 3ULL * size_t(C);
    const float v = -bt_2 - bt_3 - y5 + y6;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 4ULL * size_t(C);
    const float v = -bt_2 + bt_3 - 0.66436545f * bt_4 - 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 5ULL * size_t(C);
    const float v = bt_0 - bt_1 + 0.747407886f * bt_4 - 0.66436545f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 6ULL * size_t(C);
    const float v = -bt_2 + bt_3 + 0.66436545f * bt_4 + 0.747407886f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 7ULL * size_t(C);
    const float v = bt_0 - bt_1 - 0.747407886f * bt_4 + 0.66436545f * bt_5;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_polar_pack_d4_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ sum_sq_buf,
    WbPolarPackParams p) {
  const uint32_t R = p.R, C = p.C;
  const float fnorm = sqrtf(8.0f * sum_sq_buf[0]);
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = inv_f * src[0ULL * plane + pos];
  const float x1 = inv_f * src[1ULL * plane + pos];
  const float x2 = inv_f * src[2ULL * plane + pos];
  const float x3 = inv_f * src[3ULL * plane + pos];
  const float x4 = inv_f * src[4ULL * plane + pos];
  const float x5 = inv_f * src[5ULL * plane + pos];
  const float x6 = inv_f * src[6ULL * plane + pos];
  const float x7 = inv_f * src[7ULL * plane + pos];
  const float bt_0 = x0 + x2;
  const float bt_1 = x1 + x3;
  const float bt_2 = x4 + x6;
  const float bt_3 = x5 + x7;
  const float bt_4 = x4 - x6;
  const float bt_5 = x5 - x7;
  dst[0ULL * plane + pos] = bt_0 - bt_1 - bt_2 + bt_3;
  dst[1ULL * plane + pos] = bt_0 + bt_1 + bt_2 + bt_3;
  dst[2ULL * plane + pos] = bt_0 - bt_1 + bt_2 - bt_3;
  dst[3ULL * plane + pos] = bt_0 + bt_1 - bt_2 - bt_3;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = x0 - x2 - 0.66436545f * bt_4 + 0.747407886f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = x1 - x3 - 0.747407886f * bt_4 - 0.66436545f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -x1 + x3 - 0.747407886f * bt_4 - 0.66436545f * bt_5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = x0 - x2 + 0.66436545f * bt_4 - 0.747407886f * bt_5;
}

__global__ void wb_cuda_polar_unpack_d4_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + pos];
  const float y1 = src[1ULL * plane + pos];
  const float y2 = src[2ULL * plane + pos];
  const float y3 = src[3ULL * plane + pos];
  const float y4 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y5 = src[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float y6 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float y7 = src[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float bt_0 = y0 + y1;
  const float bt_1 = y2 + y3;
  const float bt_2 = y0 - y1;
  const float bt_3 = y2 - y3;
  const float bt_4 = y4 - y7;
  const float bt_5 = y5 + y6;
  {
    const size_t off = 0ULL * plane + pos;
    const float v = 0.125f * bt_0 + 0.125f * bt_1 + 0.25f * y4 + 0.25f * y7;
    dst[off] = v;
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = -0.125f * bt_2 - 0.125f * bt_3 + 0.25f * y5 - 0.25f * y6;
    dst[off] = v;
  }
  {
    const size_t off = 2ULL * plane + pos;
    const float v = 0.125f * bt_0 + 0.125f * bt_1 - 0.25f * y4 - 0.25f * y7;
    dst[off] = v;
  }
  {
    const size_t off = 3ULL * plane + pos;
    const float v = -0.125f * bt_2 - 0.125f * bt_3 - 0.25f * y5 + 0.25f * y6;
    dst[off] = v;
  }
  {
    const size_t off = 4ULL * plane + pos;
    const float v = -0.125f * bt_2 + 0.125f * bt_3 - 0.166091363f * bt_4 - 0.186851972f * bt_5;
    dst[off] = v;
  }
  {
    const size_t off = 5ULL * plane + pos;
    const float v = 0.125f * bt_0 - 0.125f * bt_1 + 0.186851972f * bt_4 - 0.166091363f * bt_5;
    dst[off] = v;
  }
  {
    const size_t off = 6ULL * plane + pos;
    const float v = -0.125f * bt_2 + 0.125f * bt_3 + 0.166091363f * bt_4 + 0.186851972f * bt_5;
    dst[off] = v;
  }
  {
    const size_t off = 7ULL * plane + pos;
    const float v = 0.125f * bt_0 - 0.125f * bt_1 - 0.186851972f * bt_4 + 0.166091363f * bt_5;
    dst[off] = v;
  }
}

// ----------------------------------------------------------------------------
// CUDA Algebra: Cl(3,1) (dim=16, sig=M_4(R))
// ----------------------------------------------------------------------------

__global__ void wb_cuda_wbpack_cl31_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  const float x2 = __half2float(src[2ULL * plane + pos]);
  const float x3 = __half2float(src[3ULL * plane + pos]);
  const float x4 = __half2float(src[4ULL * plane + pos]);
  const float x5 = __half2float(src[5ULL * plane + pos]);
  const float x6 = __half2float(src[6ULL * plane + pos]);
  const float x7 = __half2float(src[7ULL * plane + pos]);
  const float x8 = __half2float(src[8ULL * plane + pos]);
  const float x9 = __half2float(src[9ULL * plane + pos]);
  const float x10 = __half2float(src[10ULL * plane + pos]);
  const float x11 = __half2float(src[11ULL * plane + pos]);
  const float x12 = __half2float(src[12ULL * plane + pos]);
  const float x13 = __half2float(src[13ULL * plane + pos]);
  const float x14 = __half2float(src[14ULL * plane + pos]);
  const float x15 = __half2float(src[15ULL * plane + pos]);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

__global__ void wb_cuda_wbpack_cl31_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  const float x8 = src[8ULL * plane + pos];
  const float x9 = src[9ULL * plane + pos];
  const float x10 = src[10ULL * plane + pos];
  const float x11 = src[11ULL * plane + pos];
  const float x12 = src[12ULL * plane + pos];
  const float x13 = src[13ULL * plane + pos];
  const float x14 = src[14ULL * plane + pos];
  const float x15 = src[15ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = 0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = 0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = -0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = -0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14;
}

__global__ void wb_cuda_wbpack_cl31_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  const float x8 = src[8ULL * plane + pos];
  const float x9 = src[9ULL * plane + pos];
  const float x10 = src[10ULL * plane + pos];
  const float x11 = src[11ULL * plane + pos];
  const float x12 = src[12ULL * plane + pos];
  const float x13 = src[13ULL * plane + pos];
  const float x14 = src[14ULL * plane + pos];
  const float x15 = src[15ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

__global__ void wb_cuda_rm_to_wb_cl31_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t rm_base = size_t(r) * (size_t(C) * 16ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  const float x2 = src[rm_base + 2ULL * size_t(C)];
  const float x3 = src[rm_base + 3ULL * size_t(C)];
  const float x4 = src[rm_base + 4ULL * size_t(C)];
  const float x5 = src[rm_base + 5ULL * size_t(C)];
  const float x6 = src[rm_base + 6ULL * size_t(C)];
  const float x7 = src[rm_base + 7ULL * size_t(C)];
  const float x8 = src[rm_base + 8ULL * size_t(C)];
  const float x9 = src[rm_base + 9ULL * size_t(C)];
  const float x10 = src[rm_base + 10ULL * size_t(C)];
  const float x11 = src[rm_base + 11ULL * size_t(C)];
  const float x12 = src[rm_base + 12ULL * size_t(C)];
  const float x13 = src[rm_base + 13ULL * size_t(C)];
  const float x14 = src[rm_base + 14ULL * size_t(C)];
  const float x15 = src[rm_base + 15ULL * size_t(C)];
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(-0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(-0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(-0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(-0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14);
}

__global__ void wb_cuda_rm_to_wb_cl31_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t rm_base = size_t(r) * (size_t(C) * 16ULL) + size_t(c);
  const float x0 = src[rm_base + 0ULL * size_t(C)];
  const float x1 = src[rm_base + 1ULL * size_t(C)];
  const float x2 = src[rm_base + 2ULL * size_t(C)];
  const float x3 = src[rm_base + 3ULL * size_t(C)];
  const float x4 = src[rm_base + 4ULL * size_t(C)];
  const float x5 = src[rm_base + 5ULL * size_t(C)];
  const float x6 = src[rm_base + 6ULL * size_t(C)];
  const float x7 = src[rm_base + 7ULL * size_t(C)];
  const float x8 = src[rm_base + 8ULL * size_t(C)];
  const float x9 = src[rm_base + 9ULL * size_t(C)];
  const float x10 = src[rm_base + 10ULL * size_t(C)];
  const float x11 = src[rm_base + 11ULL * size_t(C)];
  const float x12 = src[rm_base + 12ULL * size_t(C)];
  const float x13 = src[rm_base + 13ULL * size_t(C)];
  const float x14 = src[rm_base + 14ULL * size_t(C)];
  const float x15 = src[rm_base + 15ULL * size_t(C)];
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.5f * x0 + 0.165728412f * x1 + 0.464501918f * x2 - 0.0822925384f * x4 - 0.167043269f * x9 + 0.139356937f * x10 + 0.201374646f * x11 + 0.450195724f * x12 + 0.121727616f * x13 + 0.441169627f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = 0.104934541f * x1 - 0.0879048618f * x2 - 0.0628522831f * x3 - 0.284853798f * x4 + 0.282799204f * x5 - 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 + 0.000735902281f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.166256453f * x1 - 0.117895283f * x2 - 0.24535138f * x3 - 0.330639539f * x4 - 0.374735798f * x5 - 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 - 0.0422319782f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.428814211f * x1 - 0.112300517f * x2 - 0.431105893f * x3 + 0.229703608f * x4 + 0.172039796f * x5 + 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 - 0.498212724f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.104934541f * x1 - 0.0879048618f * x2 + 0.0628522831f * x3 - 0.284853798f * x4 - 0.282799204f * x5 + 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 - 0.237112182f * x9 + 0.387927448f * x10 + 0.348738208f * x11 - 0.20806145f * x12 - 0.10867217f * x13 - 0.129198896f * x14 - 0.000735902281f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = 0.5f * x0 + 0.465854036f * x1 - 0.0262163692f * x2 + 0.179701749f * x4 + 0.165843684f * x9 - 0.140189388f * x10 - 0.121919946f * x11 - 0.450380737f * x12 - 0.479228169f * x13 + 0.0739992518f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = -0.0844357671f * x1 - 0.468469451f * x2 - 0.431105893f * x3 + 0.150544861f * x4 + 0.172039796f * x5 + 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 + 0.498212724f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = -0.121816912f * x1 + 0.148734026f * x2 + 0.24535138f * x3 + 0.337493467f * x4 + 0.374735798f * x5 + 0.222206619f * x6 + 0.314860269f * x7 + 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 - 0.0422319782f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.166256453f * x1 - 0.117895283f * x2 + 0.24535138f * x3 - 0.330639539f * x4 + 0.374735798f * x5 + 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.405791742f * x9 + 0.282041533f * x10 - 0.276546741f * x11 + 0.063262118f * x12 + 0.126989595f * x13 + 0.0911925002f * x14 + 0.0422319782f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.0844357671f * x1 - 0.468469451f * x2 + 0.431105893f * x3 + 0.150544861f * x4 - 0.172039796f * x5 - 0.185876351f * x6 - 0.0272620487f * x7 - 0.0322623966f * x8 + 0.0340938778f * x9 + 0.0244378775f * x10 + 0.203615999f * x11 + 0.00494764322f * x12 + 0.0184789576f * x13 + 0.45514634f * x14 - 0.498212724f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.5f * x0 - 0.445584556f * x1 + 0.00745574003f * x2 - 0.226713069f * x4 + 0.20458017f * x9 - 0.202660274f * x10 + 0.177553983f * x11 - 0.408749028f * x12 + 0.457026504f * x13 - 0.0979865181f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.129165771f * x1 - 0.128769124f * x2 - 0.0628522831f * x3 - 0.258098672f * x4 + 0.282799204f * x5 - 0.407522025f * x6 + 0.387452954f * x7 - 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 - 0.000735902281f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.428814211f * x1 - 0.112300517f * x2 + 0.431105893f * x3 + 0.229703608f * x4 - 0.172039796f * x5 - 0.185876351f * x6 + 0.0272620487f * x7 + 0.0322623966f * x8 - 0.0347479672f * x9 - 0.0233348018f * x10 + 0.106544895f * x11 - 0.00566986178f * x12 + 0.45524322f * x13 - 0.174243891f * x14 + 0.498212724f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.121816912f * x1 + 0.148734026f * x2 - 0.24535138f * x3 + 0.337493467f * x4 - 0.374735798f * x5 - 0.222206619f * x6 - 0.314860269f * x7 - 0.386108108f * x8 + 0.40633889f * x9 + 0.281535115f * x10 + 0.26843568f * x11 + 0.0619931107f * x12 - 0.0904944751f * x13 - 0.143783049f * x14 + 0.0422319782f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.129165771f * x1 - 0.128769124f * x2 + 0.0628522831f * x3 - 0.258098672f * x4 - 0.282799204f * x5 + 0.407522025f * x6 - 0.387452954f * x7 + 0.316037446f * x8 + 0.205712478f * x9 - 0.358865124f * x10 + 0.317075714f * x11 + 0.280887269f * x12 - 0.15703167f * x13 - 0.157874569f * x14 + 0.000735902281f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.5f * x0 - 0.185997893f * x1 - 0.445741288f * x2 + 0.129303858f * x4 - 0.203380584f * x9 + 0.203492724f * x10 - 0.257008683f * x11 + 0.40893404f * x12 - 0.0995259513f * x13 - 0.41718236f * x14;
}

__global__ void wb_cuda_wbunpack_cl31_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y1 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y2 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y3 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y4 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y5 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y6 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y7 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y8 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y9 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y10 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y11 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y12 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y13 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y14 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y15 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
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
    const size_t off = 0ULL * plane + pos;
    const float v = y0 + y5 + y10 + y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = 0.331456824f * y0 + 0.209869082f * bt_0 + 0.332512907f * bt_1 + 0.857628421f * bt_2 + 0.931708073f * y5 - 0.168871534f * bt_3 - 0.243633824f * bt_4 - 0.891169112f * y10 + 0.258331543f * bt_5 - 0.371995786f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 2ULL * plane + pos;
    const float v = 0.929003835f * y0 - 0.175809724f * bt_0 - 0.235790566f * bt_1 - 0.224601033f * bt_2 - 0.0524327384f * y5 - 0.936938903f * bt_3 + 0.297468051f * bt_4 + 0.0149114801f * y10 - 0.257538248f * bt_5 - 0.891482577f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 3ULL * plane + pos;
    const float v = -0.125704566f * bt_12 - 0.490702761f * bt_13 - 0.862211785f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 4ULL * plane + pos;
    const float v = -0.164585077f * y0 - 0.569707595f * bt_0 - 0.661279078f * bt_1 + 0.459407216f * bt_2 + 0.359403499f * y5 + 0.301089721f * bt_3 + 0.674986934f * bt_4 - 0.453426137f * y10 - 0.516197345f * bt_5 + 0.258607715f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 5ULL * plane + pos;
    const float v = 0.565598409f * bt_12 - 0.749471597f * bt_13 + 0.344079592f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 6ULL * plane + pos;
    const float v = -0.815044049f * bt_12 - 0.444413238f * bt_13 + 0.371752703f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 7ULL * plane + pos;
    const float v = -0.774905908f * bt_15 + 0.629720539f * bt_16 - 0.0545240974f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 8ULL * plane + pos;
    const float v = 0.632074891f * bt_15 + 0.772216215f * bt_16 - 0.0645247932f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 9ULL * plane + pos;
    const float v = -0.334086539f * y0 - 0.474224364f * bt_0 + 0.811583485f * bt_1 - 0.0694959344f * bt_2 + 0.331687368f * y5 + 0.0681877556f * bt_3 + 0.812677779f * bt_4 + 0.409160339f * y10 + 0.411424956f * bt_5 - 0.406761168f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 10ULL * plane + pos;
    const float v = 0.278713875f * y0 + 0.775854895f * bt_0 + 0.564083066f * bt_1 - 0.0466696036f * bt_2 - 0.280378776f * y5 + 0.0488757551f * bt_3 + 0.56307023f * bt_4 - 0.405320548f * y10 - 0.717730248f * bt_5 + 0.406985448f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 11ULL * plane + pos;
    const float v = 0.402749292f * y0 + 0.697476416f * bt_0 - 0.553093481f * bt_1 + 0.21308979f * bt_2 - 0.243839892f * y5 + 0.407231999f * bt_3 + 0.536871359f * bt_4 + 0.355107966f * y10 + 0.634151427f * bt_5 - 0.514017366f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 12ULL * plane + pos;
    const float v = 0.900391449f * y0 - 0.4161229f * bt_0 + 0.126524236f * bt_1 - 0.0113397236f * bt_2 - 0.900761474f * y5 + 0.00989528643f * bt_3 + 0.123986221f * bt_4 - 0.817498055f * y10 + 0.561774537f * bt_5 + 0.81786808f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 13ULL * plane + pos;
    const float v = 0.243455232f * y0 - 0.21734434f * bt_0 + 0.253979191f * bt_1 + 0.910486441f * bt_2 - 0.958456337f * y5 + 0.0369579152f * bt_3 - 0.18098895f * bt_4 + 0.914053008f * y10 - 0.31406334f * bt_5 - 0.199051903f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 14ULL * plane + pos;
    const float v = 0.882339253f * y0 - 0.258397793f * bt_0 + 0.182385f * bt_1 - 0.348487782f * bt_2 + 0.147998504f * y5 + 0.91029268f * bt_3 - 0.287566098f * bt_4 - 0.195973036f * y10 - 0.315749137f * bt_5 - 0.834364721f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = 15ULL * plane + pos;
    const float v = 0.00147180456f * bt_15 - 0.0844639564f * bt_16 - 0.996425448f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_wb_to_rm_cl31_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbBridgeParams p) {
  const uint32_t R = p.M, C = p.K_a;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const float y0 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y1 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y2 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y3 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y4 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y5 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y6 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y7 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y8 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y9 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y10 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y11 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y12 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y13 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y14 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y15 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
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
  const size_t rm_base = size_t(r) * (size_t(C) * 16ULL) + size_t(c);
  {
    const size_t off = rm_base + 0ULL * size_t(C);
    const float v = y0 + y5 + y10 + y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 1ULL * size_t(C);
    const float v = 0.331456824f * y0 + 0.209869082f * bt_0 + 0.332512907f * bt_1 + 0.857628421f * bt_2 + 0.931708073f * y5 - 0.168871534f * bt_3 - 0.243633824f * bt_4 - 0.891169112f * y10 + 0.258331543f * bt_5 - 0.371995786f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 2ULL * size_t(C);
    const float v = 0.929003835f * y0 - 0.175809724f * bt_0 - 0.235790566f * bt_1 - 0.224601033f * bt_2 - 0.0524327384f * y5 - 0.936938903f * bt_3 + 0.297468051f * bt_4 + 0.0149114801f * y10 - 0.257538248f * bt_5 - 0.891482577f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 3ULL * size_t(C);
    const float v = -0.125704566f * bt_12 - 0.490702761f * bt_13 - 0.862211785f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 4ULL * size_t(C);
    const float v = -0.164585077f * y0 - 0.569707595f * bt_0 - 0.661279078f * bt_1 + 0.459407216f * bt_2 + 0.359403499f * y5 + 0.301089721f * bt_3 + 0.674986934f * bt_4 - 0.453426137f * y10 - 0.516197345f * bt_5 + 0.258607715f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 5ULL * size_t(C);
    const float v = 0.565598409f * bt_12 - 0.749471597f * bt_13 + 0.344079592f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 6ULL * size_t(C);
    const float v = -0.815044049f * bt_12 - 0.444413238f * bt_13 + 0.371752703f * bt_14;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 7ULL * size_t(C);
    const float v = -0.774905908f * bt_15 + 0.629720539f * bt_16 - 0.0545240974f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 8ULL * size_t(C);
    const float v = 0.632074891f * bt_15 + 0.772216215f * bt_16 - 0.0645247932f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 9ULL * size_t(C);
    const float v = -0.334086539f * y0 - 0.474224364f * bt_0 + 0.811583485f * bt_1 - 0.0694959344f * bt_2 + 0.331687368f * y5 + 0.0681877556f * bt_3 + 0.812677779f * bt_4 + 0.409160339f * y10 + 0.411424956f * bt_5 - 0.406761168f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 10ULL * size_t(C);
    const float v = 0.278713875f * y0 + 0.775854895f * bt_0 + 0.564083066f * bt_1 - 0.0466696036f * bt_2 - 0.280378776f * y5 + 0.0488757551f * bt_3 + 0.56307023f * bt_4 - 0.405320548f * y10 - 0.717730248f * bt_5 + 0.406985448f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 11ULL * size_t(C);
    const float v = 0.402749292f * y0 + 0.697476416f * bt_0 - 0.553093481f * bt_1 + 0.21308979f * bt_2 - 0.243839892f * y5 + 0.407231999f * bt_3 + 0.536871359f * bt_4 + 0.355107966f * y10 + 0.634151427f * bt_5 - 0.514017366f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 12ULL * size_t(C);
    const float v = 0.900391449f * y0 - 0.4161229f * bt_0 + 0.126524236f * bt_1 - 0.0113397236f * bt_2 - 0.900761474f * y5 + 0.00989528643f * bt_3 + 0.123986221f * bt_4 - 0.817498055f * y10 + 0.561774537f * bt_5 + 0.81786808f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 13ULL * size_t(C);
    const float v = 0.243455232f * y0 - 0.21734434f * bt_0 + 0.253979191f * bt_1 + 0.910486441f * bt_2 - 0.958456337f * y5 + 0.0369579152f * bt_3 - 0.18098895f * bt_4 + 0.914053008f * y10 - 0.31406334f * bt_5 - 0.199051903f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 14ULL * size_t(C);
    const float v = 0.882339253f * y0 - 0.258397793f * bt_0 + 0.182385f * bt_1 - 0.348487782f * bt_2 + 0.147998504f * y5 + 0.91029268f * bt_3 - 0.287566098f * bt_4 - 0.195973036f * y10 - 0.315749137f * bt_5 - 0.834364721f * y15;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
  {
    const size_t off = rm_base + 15ULL * size_t(C);
    const float v = 0.00147180456f * bt_15 - 0.0844639564f * bt_16 - 0.996425448f * bt_17;
    dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]);
  }
}

__global__ void wb_cuda_polar_pack_cl31_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ sum_sq_buf,
    WbPolarPackParams p) {
  const uint32_t R = p.R, C = p.C;
  const float fnorm = sqrtf(16.0f * sum_sq_buf[0]);
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = inv_f * src[0ULL * plane + pos];
  const float x1 = inv_f * src[1ULL * plane + pos];
  const float x2 = inv_f * src[2ULL * plane + pos];
  const float x3 = inv_f * src[3ULL * plane + pos];
  const float x4 = inv_f * src[4ULL * plane + pos];
  const float x5 = inv_f * src[5ULL * plane + pos];
  const float x6 = inv_f * src[6ULL * plane + pos];
  const float x7 = inv_f * src[7ULL * plane + pos];
  const float x8 = inv_f * src[8ULL * plane + pos];
  const float x9 = inv_f * src[9ULL * plane + pos];
  const float x10 = inv_f * src[10ULL * plane + pos];
  const float x11 = inv_f * src[11ULL * plane + pos];
  const float x12 = inv_f * src[12ULL * plane + pos];
  const float x13 = inv_f * src[13ULL * plane + pos];
  const float x14 = inv_f * src[14ULL * plane + pos];
  const float x15 = inv_f * src[15ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = 0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = -0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = -0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14;
}

__global__ void wb_cuda_polar_unpack_cl31_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    WbGemmParams p) {
  const uint32_t R = p.M, C = p.N;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float y0 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y1 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y2 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y3 = src[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y4 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y5 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y6 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y7 = src[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y8 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y9 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y10 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y11 = src[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
  const float y12 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)];
  const float y13 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)];
  const float y14 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)];
  const float y15 = src[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)];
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
    const size_t off = 0ULL * plane + pos;
    const float v = 0.25f * y0 + 0.25f * y5 + 0.25f * y10 + 0.25f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 1ULL * plane + pos;
    const float v = 0.0828642061f * y0 + 0.0524672704f * bt_0 + 0.0831282267f * bt_1 + 0.214407105f * bt_2 + 0.232927018f * y5 - 0.0422178835f * bt_3 - 0.0609084561f * bt_4 - 0.222792278f * y10 + 0.0645828857f * bt_5 - 0.0929989464f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 2ULL * plane + pos;
    const float v = 0.232250959f * y0 - 0.0439524309f * bt_0 - 0.0589476414f * bt_1 - 0.0561502583f * bt_2 - 0.0131081846f * y5 - 0.234234726f * bt_3 + 0.0743670128f * bt_4 + 0.00372787002f * y10 - 0.0643845621f * bt_5 - 0.222870644f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 3ULL * plane + pos;
    const float v = -0.0314261415f * bt_12 - 0.12267569f * bt_13 - 0.215552946f * bt_14;
    dst[off] = v;
  }
  {
    const size_t off = 4ULL * plane + pos;
    const float v = -0.0411462692f * y0 - 0.142426899f * bt_0 - 0.16531977f * bt_1 + 0.114851804f * bt_2 + 0.0898508747f * y5 + 0.0752724303f * bt_3 + 0.168746734f * bt_4 - 0.113356534f * y10 - 0.129049336f * bt_5 + 0.0646519289f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 5ULL * plane + pos;
    const float v = 0.141399602f * bt_12 - 0.187367899f * bt_13 + 0.086019898f * bt_14;
    dst[off] = v;
  }
  {
    const size_t off = 6ULL * plane + pos;
    const float v = -0.203761012f * bt_12 - 0.111103309f * bt_13 + 0.0929381757f * bt_14;
    dst[off] = v;
  }
  {
    const size_t off = 7ULL * plane + pos;
    const float v = -0.193726477f * bt_15 + 0.157430135f * bt_16 - 0.0136310243f * bt_17;
    dst[off] = v;
  }
  {
    const size_t off = 8ULL * plane + pos;
    const float v = 0.158018723f * bt_15 + 0.193054054f * bt_16 - 0.0161311983f * bt_17;
    dst[off] = v;
  }
  {
    const size_t off = 9ULL * plane + pos;
    const float v = -0.0835216347f * y0 - 0.118556091f * bt_0 + 0.202895871f * bt_1 - 0.0173739836f * bt_2 + 0.0829218419f * y5 + 0.0170469389f * bt_3 + 0.203169445f * bt_4 + 0.102290085f * y10 + 0.102856239f * bt_5 - 0.101690292f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 10ULL * plane + pos;
    const float v = 0.0696784687f * y0 + 0.193963724f * bt_0 + 0.141020767f * bt_1 - 0.0116674009f * bt_2 - 0.0700946939f * y5 + 0.0122189388f * bt_3 + 0.140767558f * bt_4 - 0.101330137f * y10 - 0.179432562f * bt_5 + 0.101746362f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 11ULL * plane + pos;
    const float v = 0.100687323f * y0 + 0.174369104f * bt_0 - 0.13827337f * bt_1 + 0.0532724475f * bt_2 - 0.0609599729f * y5 + 0.101808f * bt_3 + 0.13421784f * bt_4 + 0.0887769915f * y10 + 0.158537857f * bt_5 - 0.128504341f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 12ULL * plane + pos;
    const float v = 0.225097862f * y0 - 0.104030725f * bt_0 + 0.031631059f * bt_1 - 0.00283493089f * bt_2 - 0.225190368f * y5 + 0.00247382161f * bt_3 + 0.0309965554f * bt_4 - 0.204374514f * y10 + 0.140443634f * bt_5 + 0.20446702f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 13ULL * plane + pos;
    const float v = 0.0608638079f * y0 - 0.0543360851f * bt_0 + 0.0634947977f * bt_1 + 0.22762161f * bt_2 - 0.239614084f * y5 + 0.0092394788f * bt_3 - 0.0452472375f * bt_4 + 0.228513252f * y10 - 0.078515835f * bt_5 - 0.0497629757f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 14ULL * plane + pos;
    const float v = 0.220584813f * y0 - 0.0645994482f * bt_0 + 0.0455962501f * bt_1 - 0.0871219455f * bt_2 + 0.0369996259f * y5 + 0.22757317f * bt_3 - 0.0718915245f * bt_4 - 0.048993259f * y10 - 0.0789372844f * bt_5 - 0.20859118f * y15;
    dst[off] = v;
  }
  {
    const size_t off = 15ULL * plane + pos;
    const float v = 0.00036795114f * bt_15 - 0.0211159891f * bt_16 - 0.249106362f * bt_17;
    dst[off] = v;
  }
}

__global__ void wb_cuda_phi_pack_cl31_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  const float x8 = src[8ULL * plane + pos];
  const float x9 = src[9ULL * plane + pos];
  const float x10 = src[10ULL * plane + pos];
  const float x11 = src[11ULL * plane + pos];
  const float x12 = src[12ULL * plane + pos];
  const float x13 = src[13ULL * plane + pos];
  const float x14 = src[14ULL * plane + pos];
  const float x15 = src[15ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = 0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = -0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = -0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14;
}

__global__ void wb_cuda_phi_pack_cl31_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  const float x8 = src[8ULL * plane + pos];
  const float x9 = src[9ULL * plane + pos];
  const float x10 = src[10ULL * plane + pos];
  const float x11 = src[11ULL * plane + pos];
  const float x12 = src[12ULL * plane + pos];
  const float x13 = src[13ULL * plane + pos];
  const float x14 = src[14ULL * plane + pos];
  const float x15 = src[15ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(-0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(-0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(-0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14);
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = __float2half(0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = __float2half(-0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = __float2half(0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15);
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = __float2half(x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14);
}

__global__ void wb_cuda_spinor_polar_pack_cl31_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ sum_sq_buf,
    WbPolarPackParams p) {
  const uint32_t R = p.R, C = p.C;
  const float fnorm = sqrtf(4.0f * sum_sq_buf[0]);
  const float inv_f = (fnorm < p.eps_ns) ? 0.0f : (1.0f / (fnorm + p.eps_ns));
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = inv_f * src[0ULL * plane + pos];
  const float x1 = inv_f * src[1ULL * plane + pos];
  const float x2 = inv_f * src[2ULL * plane + pos];
  const float x3 = inv_f * src[3ULL * plane + pos];
  const float x4 = inv_f * src[4ULL * plane + pos];
  const float x5 = inv_f * src[5ULL * plane + pos];
  const float x6 = inv_f * src[6ULL * plane + pos];
  const float x7 = inv_f * src[7ULL * plane + pos];
  const float x8 = inv_f * src[8ULL * plane + pos];
  const float x9 = inv_f * src[9ULL * plane + pos];
  const float x10 = inv_f * src[10ULL * plane + pos];
  const float x11 = inv_f * src[11ULL * plane + pos];
  const float x12 = inv_f * src[12ULL * plane + pos];
  const float x13 = inv_f * src[13ULL * plane + pos];
  const float x14 = inv_f * src[14ULL * plane + pos];
  const float x15 = inv_f * src[15ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = x0 + 0.331456824f * x1 + 0.929003835f * x2 - 0.164585077f * x4 - 0.334086539f * x9 + 0.278713875f * x10 + 0.402749292f * x11 + 0.900391449f * x12 + 0.243455232f * x13 + 0.882339253f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = 0.209869082f * x1 - 0.175809724f * x2 - 0.125704566f * x3 - 0.569707595f * x4 + 0.565598409f * x5 - 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 + 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.332512907f * x1 - 0.235790566f * x2 - 0.490702761f * x3 - 0.661279078f * x4 - 0.749471597f * x5 - 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 - 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 0ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.857628421f * x1 - 0.224601033f * x2 - 0.862211785f * x3 + 0.459407216f * x4 + 0.344079592f * x5 + 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 - 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.209869082f * x1 - 0.175809724f * x2 + 0.125704566f * x3 - 0.569707595f * x4 - 0.565598409f * x5 + 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 - 0.474224364f * x9 + 0.775854895f * x10 + 0.697476416f * x11 - 0.4161229f * x12 - 0.21734434f * x13 - 0.258397793f * x14 - 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = x0 + 0.931708073f * x1 - 0.0524327384f * x2 + 0.359403499f * x4 + 0.331687368f * x9 - 0.280378776f * x10 - 0.243839892f * x11 - 0.900761474f * x12 - 0.958456337f * x13 + 0.147998504f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = -0.168871534f * x1 - 0.936938903f * x2 - 0.862211785f * x3 + 0.301089721f * x4 + 0.344079592f * x5 + 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 + 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 1ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = -0.243633824f * x1 + 0.297468051f * x2 + 0.490702761f * x3 + 0.674986934f * x4 + 0.749471597f * x5 + 0.444413238f * x6 + 0.629720539f * x7 + 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 - 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.332512907f * x1 - 0.235790566f * x2 + 0.490702761f * x3 - 0.661279078f * x4 + 0.749471597f * x5 + 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.811583485f * x9 + 0.564083066f * x10 - 0.553093481f * x11 + 0.126524236f * x12 + 0.253979191f * x13 + 0.182385f * x14 + 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.168871534f * x1 - 0.936938903f * x2 + 0.862211785f * x3 + 0.301089721f * x4 - 0.344079592f * x5 - 0.371752703f * x6 - 0.0545240974f * x7 - 0.0645247932f * x8 + 0.0681877556f * x9 + 0.0488757551f * x10 + 0.407231999f * x11 + 0.00989528643f * x12 + 0.0369579152f * x13 + 0.91029268f * x14 - 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = x0 - 0.891169112f * x1 + 0.0149114801f * x2 - 0.453426137f * x4 + 0.409160339f * x9 - 0.405320548f * x10 + 0.355107966f * x11 - 0.817498055f * x12 + 0.914053008f * x13 - 0.195973036f * x14;
  dst[0ULL * plane + (size_t(r) * 4ULL + 2ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = 0.258331543f * x1 - 0.257538248f * x2 - 0.125704566f * x3 - 0.516197345f * x4 + 0.565598409f * x5 - 0.815044049f * x6 + 0.774905908f * x7 - 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 - 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 0ULL)] = 0.857628421f * x1 - 0.224601033f * x2 + 0.862211785f * x3 + 0.459407216f * x4 - 0.344079592f * x5 - 0.371752703f * x6 + 0.0545240974f * x7 + 0.0645247932f * x8 - 0.0694959344f * x9 - 0.0466696036f * x10 + 0.21308979f * x11 - 0.0113397236f * x12 + 0.910486441f * x13 - 0.348487782f * x14 + 0.996425448f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 1ULL)] = -0.243633824f * x1 + 0.297468051f * x2 - 0.490702761f * x3 + 0.674986934f * x4 - 0.749471597f * x5 - 0.444413238f * x6 - 0.629720539f * x7 - 0.772216215f * x8 + 0.812677779f * x9 + 0.56307023f * x10 + 0.536871359f * x11 + 0.123986221f * x12 - 0.18098895f * x13 - 0.287566098f * x14 + 0.0844639564f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 2ULL)] = 0.258331543f * x1 - 0.257538248f * x2 + 0.125704566f * x3 - 0.516197345f * x4 - 0.565598409f * x5 + 0.815044049f * x6 - 0.774905908f * x7 + 0.632074891f * x8 + 0.411424956f * x9 - 0.717730248f * x10 + 0.634151427f * x11 + 0.561774537f * x12 - 0.31406334f * x13 - 0.315749137f * x14 + 0.00147180456f * x15;
  dst[0ULL * plane + (size_t(r) * 4ULL + 3ULL) * (size_t(C) * 4ULL) + (size_t(c) * 4ULL + 3ULL)] = x0 - 0.371995786f * x1 - 0.891482577f * x2 + 0.258607715f * x4 - 0.406761168f * x9 + 0.406985448f * x10 - 0.514017366f * x11 + 0.81786808f * x12 - 0.199051903f * x13 - 0.834364721f * x14;
}

// ----------------------------------------------------------------------------
// Phase 8 (v0.8) CUDA: HERK / HERSQ / AOL / Fused Polar Express for `r` (d=1)
// ----------------------------------------------------------------------------

__global__ void wb_cuda_polar_init_r_f32_f16(
    const float* __restrict__ W, const float* __restrict__ sum_sq_buf,
    float* __restrict__ X_f, __half* __restrict__ X_h, WbPolarStepParams p) {
  const size_t gid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  const size_t total = 1ULL * size_t(p.M) * size_t(p.N);
  if (gid >= total) return;
  const float fnorm = sqrtf(1.0f * (sum_sq_buf[0] > 0.0f ? sum_sq_buf[0] : 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-7f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  if (X_h) X_h[gid] = __float2half(v);
}

__global__ void wb_cuda_polar_aol_scales_r_f32(
    const float* __restrict__ A0, float* __restrict__ s_out, WbPolarStepParams p) {
  const uint32_t G = p.M, row = blockIdx.x, tid = threadIdx.x;
  if (row >= G) return;
  const size_t strideA = size_t(G) * size_t(G), row_base = size_t(row) * size_t(G);
  float acc = 0.0f;
  for (uint32_t j = tid; j < G; j += 256U) {
    const size_t off = row_base + size_t(j);
    float n2 = 0.0f;
    { const float v = A0[0ULL * strideA + off]; n2 += v * v; }
    acc += sqrtf(n2);
  }
  __shared__ float sh[256];
  sh[tid] = acc;
  __syncthreads();
  for (uint32_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) sh[tid] += sh[tid + s];
    __syncthreads();
  }
  if (tid == 0U) {
    const float r_i = sh[0];
    s_out[row] = (r_i > 1e-12f) ? (1.0f / (sqrtf(r_i) * p.safety)) : 0.0f;
  }
}

__global__ void wb_cuda_polar_aol_apply_a_r_f32_f16(
    float* __restrict__ A_f, __half* __restrict__ A_h, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const size_t strideA = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  { const size_t off = 0ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_h) A_h[off] = __float2half(v); }
}

__global__ void wb_cuda_polar_aol_apply_x_r_f32_f16(
    float* __restrict__ X_f, __half* __restrict__ X_h, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t R = p.M, C = p.N, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0U) ? s[r] : s[c];
  const size_t strideX = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c);
  { const size_t off = 0ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_h) X_h[off] = __float2half(v); }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_polar_init_r_f32_bf16(
    const float* __restrict__ W, const float* __restrict__ sum_sq_buf,
    float* __restrict__ X_f, __nv_bfloat16* __restrict__ X_bf, WbPolarStepParams p) {
  const size_t gid = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  const size_t total = 1ULL * size_t(p.M) * size_t(p.N);
  if (gid >= total) return;
  const float fnorm = sqrtf(1.0f * (sum_sq_buf[0] > 0.0f ? sum_sq_buf[0] : 0.0f));
  const float inv_f = (fnorm < 1e-12f) ? 0.0f : (1.0f / (fnorm * p.safety + 1e-12f));
  const float v = W[gid] * inv_f;
  X_f[gid] = v;
  if (X_bf) X_bf[gid] = __float2bfloat16(v);
}

__global__ void wb_cuda_polar_aol_apply_a_r_f32_bf16(
    float* __restrict__ A_f, __nv_bfloat16* __restrict__ A_bf, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const float sc = s[r] * s[c];
  const size_t strideA = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  { const size_t off = 0ULL * strideA + pos; const float v = A_f[off] * sc; A_f[off] = v; if (A_bf) A_bf[off] = __float2bfloat16(v); }
}

__global__ void wb_cuda_polar_aol_apply_x_r_f32_bf16(
    float* __restrict__ X_f, __nv_bfloat16* __restrict__ X_bf, const float* __restrict__ s, WbPolarStepParams p) {
  const uint32_t R = p.M, C = p.N, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const float sc = (p.tall == 0U) ? s[r] : s[c];
  const size_t strideX = size_t(R) * size_t(C), pos = size_t(r) * size_t(C) + size_t(c);
  { const size_t off = 0ULL * strideX + pos; const float v = X_f[off] * sc; X_f[off] = v; if (X_bf) X_bf[off] = __float2bfloat16(v); }
}
#endif

__global__ void wb_cuda_syrk_r_fp32(
    const float* __restrict__ X, float* __restrict__ A_f, __half* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const float* L_buf = X; const float* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const float* Ap = L_buf + size_t(ap) * strideL;
      const float* Bp = R_buf + size_t(bp) * strideR;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int t = 0; t < 2; ++t) {
          int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
          int gr = row0 + r, gk = k0 + c;
          sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
          int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
          sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) {
          float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
          float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
          acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
          acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const float* Ap = L_buf + size_t(ap) * strideL;
      const float* Bp = R_buf + size_t(bp) * strideR;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int t = 0; t < 2; ++t) {
          int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
          int gr = row0 + r, gk = k0 + c;
          sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
          int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
          sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < 16; ++kk) {
          float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
          float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
          acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
          acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        break;
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
          if (A_h) { A_h[off_u] = __float2half(raw_v); A_h[off_l] = __float2half(mv); }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
          if (A_f) A_f[off_u] = dv;
          if (A_h) A_h[off_u] = __float2half(dv);
        }
      }
    }
  }
}

__global__ void wb_cuda_hersq_r_fp32(
    const float* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = A; const float* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
          if (A2_f) A2_f[off_u] = dv;
        }
      }
    }
  }
}

__global__ void wb_cuda_polar_b_r_fp32(
    const float* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __half* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = A_in; const float* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) {
    for (int dc = 0; dc < 2; ++dc) {
      const int gr = row0 + int(threadIdx.y) * 2 + dr;
      const int gc = col0 + int(threadIdx.x) * 2 + dc;
      if (gr < int(G) && gc < int(G)) {
        const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
        const float raw_v = p.b_t * A_f[off_u] + p.c_t * vals[dr][dc];
        if (tx > ty || gr < gc) {
          const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
          const float mv = (plane_out == 0) ? raw_v : -raw_v;
          if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
          if (B_h) { B_h[off_u] = __float2half(raw_v); B_h[off_l] = __float2half(mv); }
        } else if (gr == gc) {
          const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
          if (B_f) B_f[off_u] = dv;
          if (B_h) B_h[off_u] = __float2half(dv);
        }
      }
    }
  }
}

__global__ void wb_cuda_polar_x_r_fp32(
    const float* __restrict__ B_in, const float* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __half* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const int row0 = int(blockIdx.y) * 32, col0 = int(blockIdx.x) * 32;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const float* L_buf = is_tall ? X_in : B_in;
  const float* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideX;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {
    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? vals[dr][dc] : (p.a_t * X_fi[off] + vals[dr][dc]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2half(v);
    }
  }
}

__global__ void wb_cuda_syrk_r_wmma_f16(
    const __half* __restrict__ X, float* __restrict__ A_f, __half* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const __half* L_buf = X; const __half* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __half* Ap = L_buf + size_t(ap) * strideL;
      const __half* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __half* Ap = L_buf + size_t(ap) * strideL;
      const __half* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        break;
    }
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
        if (A_h) { A_h[off_u] = __float2half(raw_v); A_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (A_f) A_f[off_u] = dv;
        if (A_h) A_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_hersq_r_wmma_f16(
    const __half* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = A; const __half* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (A2_f) A2_f[off_u] = dv;
      }
    }
  }
}

__global__ void wb_cuda_polar_b_r_wmma_f16(
    const __half* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __half* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = A_in; const __half* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = p.b_t * A_f[off_u] + p.c_t * pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
        if (B_h) { B_h[off_u] = __float2half(raw_v); B_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (B_f) B_f[off_u] = dv;
        if (B_h) B_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_x_r_wmma_f16(
    const __half* __restrict__ B_in, const __half* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __half* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const __half* L_buf = is_tall ? X_in : B_in;
  const __half* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideX;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? pos_reg[step] : (p.a_t * X_fi[off] + pos_reg[step]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2half(v);
    }
  }
}

#if WB_HAS_CUDA_BF16
__global__ void wb_cuda_syrk_r_wmma_bf16(
    const __nv_bfloat16* __restrict__ X, float* __restrict__ A_f, __nv_bfloat16* __restrict__ A_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideX = size_t(G) * size_t(K), strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = X; const __nv_bfloat16* R_buf = X;
  const size_t strideL = strideX, strideR = strideX;
  const bool tA = (p.tall != 0U), tB = (p.tall == 0U);
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  if (p.tall == 0U) {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
      const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        break;
    }
  } else {
    auto run_term = [&](int ap, int bp, float sgn) {
      const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
      const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
      const bool is_neg = (sgn < 0.0f);
      if (is_neg) has_neg = true;
      for (int k0 = 0; k0 < K; k0 += 16) {
        for (int step = 0; step < 8; ++step) {
          int idx = tid + step * 128;
          int ar = idx >> 4, ac = idx & 15;
          int gr = row0 + ar, gk = k0 + ac;
          sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
          int br = idx >> 6, bc = idx & 63;
          int bk = k0 + br, gn = col0 + bc;
          sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
        }
        __syncthreads();
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
        nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
        nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
        nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
        nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
        if (!is_neg) {
          nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
          nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
        } else {
          nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
          nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
        }
        __syncthreads();
      }
    };
    switch (plane_out) {
      case 0:
        run_term(0, 0, 1.0f);
        break;
    }
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A_f) { A_f[off_u] = raw_v; A_f[off_l] = mv; }
        if (A_h) { A_h[off_u] = __float2bfloat16(raw_v); A_h[off_l] = __float2bfloat16(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (A_f) A_f[off_u] = dv;
        if (A_h) A_h[off_u] = __float2bfloat16(dv);
      }
    }
  }
}

__global__ void wb_cuda_hersq_r_wmma_bf16(
    const __nv_bfloat16* __restrict__ A, float* __restrict__ A2_f, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = A; const __nv_bfloat16* R_buf = A;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (A2_f) { A2_f[off_u] = raw_v; A2_f[off_l] = mv; }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (A2_f) A2_f[off_u] = dv;
      }
    }
  }
}

__global__ void wb_cuda_polar_b_r_wmma_bf16(
    const __nv_bfloat16* __restrict__ A_in, const float* __restrict__ A_f,
    float* __restrict__ B_f, __nv_bfloat16* __restrict__ B_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __nv_bfloat16* L_buf = A_in; const __nv_bfloat16* R_buf = A_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = p.b_t * A_f[off_u] + p.c_t * pos_reg[step];
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (B_f) { B_f[off_u] = raw_v; B_f[off_l] = mv; }
        if (B_h) { B_h[off_u] = __float2bfloat16(raw_v); B_h[off_l] = __float2bfloat16(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v) : 0.0f;
        if (B_f) B_f[off_u] = dv;
        if (B_h) B_h[off_u] = __float2bfloat16(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_x_r_wmma_bf16(
    const __nv_bfloat16* __restrict__ B_in, const __nv_bfloat16* __restrict__ X_in,
    const float* __restrict__ X_fi, float* __restrict__ X_fo, __nv_bfloat16* __restrict__ X_ho, WbPolarStepParams p) {
  const int M = int(p.M), N = int(p.N), K = int(p.K), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const int row0 = int(blockIdx.y) * 64, col0 = int(blockIdx.x) * 64;
  if (row0 >= M || col0 >= N) return;
  const size_t strideX = size_t(M) * size_t(N), strideB = size_t(K) * size_t(K);
  const bool is_tall = (p.tall != 0U);
  const __nv_bfloat16* L_buf = is_tall ? X_in : B_in;
  const __nv_bfloat16* R_buf = is_tall ? B_in : X_in;
  const size_t strideL = is_tall ? strideX : strideB;
  const size_t strideR = is_tall ? strideB : strideX;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __nv_bfloat16 sA[64][24];
  __shared__ __nv_bfloat16 sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __nv_bfloat16* Ap = L_buf + size_t(ap) * strideL;
    const __nv_bfloat16* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2bfloat16(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2bfloat16(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideX;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < M && gc < N) {
      const size_t off = base_p + size_t(gr) * size_t(N) + size_t(gc);
      const float v = (p.a_t == 0.0f) ? pos_reg[step] : (p.a_t * X_fi[off] + pos_reg[step]);
      X_fo[off] = v;
      if (X_ho) X_ho[off] = __float2bfloat16(v);
    }
  }
}

#endif  // WB_CUDA_HOST_MOCK || !__CUDA_ARCH__ || __CUDA_ARCH__ >= 800

// ----------------------------------------------------------------------------
// Phase 12 (v0.12) CUDA: Gram Newton-Schulz Kernels for `r` (d=1)
// ----------------------------------------------------------------------------

__global__ void wb_cuda_polar_add_eye_r_f32_f16(
    const float* __restrict__ Z_f, float* __restrict__ Q_f, __half* __restrict__ Q_h, WbPolarStepParams p) {
  const uint32_t G = p.M, c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= G || c >= G) return;
  const size_t strideG = size_t(G) * size_t(G), pos = size_t(r) * size_t(G) + size_t(c);
  const float add_d = (r == c) ? p.a_t : 0.0f;
  { const size_t off = 0ULL * strideG + pos; const float v = Z_f[off] + add_d; Q_f[off] = v; if (Q_h) Q_h[off] = __float2half(v); }
}

__global__ void wb_cuda_polar_sym_mm_add_r_fp32(
    const float* __restrict__ P_in, const float* __restrict__ Q_in,
    const float* __restrict__ C_f, float* __restrict__ Out_f, __half* __restrict__ Out_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 31U) / 32U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 32, col0 = int(tx) * 32;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const float* L_buf = P_in; const float* R_buf = Q_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  __shared__ float sA[32][17];
  __shared__ float sB[16][33];
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
  auto run_term = [&](int ap, int bp, float sgn) {
    const float* Ap = L_buf + size_t(ap) * strideL;
    const float* Bp = R_buf + size_t(bp) * strideR;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int t = 0; t < 2; ++t) {
        int r = int(threadIdx.y) * 2 + t, c = int(threadIdx.x);
        int gr = row0 + r, gk = k0 + c;
        sA[r][c] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : 0.0f;
        int br = k0 + int(threadIdx.y), bc = col0 + int(threadIdx.x) * 2 + t;
        sB[int(threadIdx.y)][int(threadIdx.x) * 2 + t] = (br < K && bc < N) ? (tB ? Bp[size_t(bc) * size_t(K) + size_t(br)] : Bp[size_t(br) * size_t(N) + size_t(bc)]) : 0.0f;
      }
      __syncthreads();
      for (int kk = 0; kk < 16; ++kk) {
        float a0 = sA[int(threadIdx.y) * 2 + 0][kk], a1 = sA[int(threadIdx.y) * 2 + 1][kk];
        float b0 = sB[kk][int(threadIdx.x) * 2 + 0], b1 = sB[kk][int(threadIdx.x) * 2 + 1];
        acc00 += sgn * a0 * b0; acc01 += sgn * a0 * b1;
        acc10 += sgn * a1 * b0; acc11 += sgn * a1 * b1;
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  const size_t base_p = size_t(plane_out) * strideA;
  const float vals[2][2] = {{acc00, acc01}, {acc10, acc11}};
  for (int dr = 0; dr < 2; ++dr) for (int dc = 0; dc < 2; ++dc) {
    const int gr = row0 + int(threadIdx.y) * 2 + dr, gc = col0 + int(threadIdx.x) * 2 + dc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = (p.b_t == 0.0f) ? (p.c_t * vals[dr][dc]) : (p.b_t * C_f[off_u] + p.c_t * vals[dr][dc]);
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (Out_f) { Out_f[off_u] = raw_v; Out_f[off_l] = mv; }
        if (Out_h) { Out_h[off_u] = __float2half(raw_v); Out_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (Out_f) Out_f[off_u] = dv;
        if (Out_h) Out_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_polar_sym_mm_add_r_wmma_f16(
    const __half* __restrict__ P_in, const __half* __restrict__ Q_in,
    const float* __restrict__ C_f, float* __restrict__ Out_f, __half* __restrict__ Out_h, WbPolarStepParams p) {
  const uint32_t G = p.M;
  const int M = int(G), N = int(G), K = int(G), plane_out = int(blockIdx.z);
  if (plane_out >= 1) return;
  const uint32_t nt = (G + 63U) / 64U;
  uint32_t ty = 0U, rem = blockIdx.x, row_len = nt;
  while (rem >= row_len) { rem -= row_len; ++ty; --row_len; }
  const uint32_t tx = ty + rem;
  const int row0 = int(ty) * 64, col0 = int(tx) * 64;
  if (row0 >= int(G) || col0 >= int(G)) return;
  const size_t strideA = size_t(G) * size_t(G);
  const __half* L_buf = P_in; const __half* R_buf = Q_in;
  const size_t strideL = strideA, strideR = strideA;
  const bool tA = false, tB = false;
  const int tid = int(threadIdx.x);
  const int wid = tid >> 5;
  const int wr = (wid >> 1) * 32, wc = (wid & 1) * 32;
  __shared__ __half sA[64][24];
  __shared__ __half sB[16][72];
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11, n00, n01, n10, n11;
  nvcuda::wmma::fill_fragment(c00, 0.0f); nvcuda::wmma::fill_fragment(c01, 0.0f);
  nvcuda::wmma::fill_fragment(c10, 0.0f); nvcuda::wmma::fill_fragment(c11, 0.0f);
  nvcuda::wmma::fill_fragment(n00, 0.0f); nvcuda::wmma::fill_fragment(n01, 0.0f);
  nvcuda::wmma::fill_fragment(n10, 0.0f); nvcuda::wmma::fill_fragment(n11, 0.0f);
  bool has_neg = false;
  auto run_term = [&](int ap, int bp, float sgn) {
    const __half* Ap = L_buf + size_t(ap) * strideL;
    const __half* Bp = R_buf + size_t(bp) * strideR;
    const bool is_neg = (sgn < 0.0f);
    if (is_neg) has_neg = true;
    for (int k0 = 0; k0 < K; k0 += 16) {
      for (int step = 0; step < 8; ++step) {
        int idx = tid + step * 128;
        int ar = idx >> 4, ac = idx & 15;
        int gr = row0 + ar, gk = k0 + ac;
        sA[ar][ac] = (gr < M && gk < K) ? (tA ? Ap[size_t(gk) * size_t(M) + size_t(gr)] : Ap[size_t(gr) * size_t(K) + size_t(gk)]) : __float2half(0.0f);
        int br = idx >> 6, bc = idx & 63;
        int bk = k0 + br, gn = col0 + bc;
        sB[br][bc] = (bk < K && gn < N) ? (tB ? Bp[size_t(gn) * size_t(K) + size_t(bk)] : Bp[size_t(bk) * size_t(N) + size_t(gn)]) : __float2half(0.0f);
      }
      __syncthreads();
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa0, fa1;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> fb0, fb1;
      nvcuda::wmma::load_matrix_sync(fa0, &sA[wr + 0][0], 24);
      nvcuda::wmma::load_matrix_sync(fa1, &sA[wr + 16][0], 24);
      nvcuda::wmma::load_matrix_sync(fb0, &sB[0][wc + 0], 72);
      nvcuda::wmma::load_matrix_sync(fb1, &sB[0][wc + 16], 72);
      if (!is_neg) {
        nvcuda::wmma::mma_sync(c00, fa0, fb0, c00); nvcuda::wmma::mma_sync(c01, fa0, fb1, c01);
        nvcuda::wmma::mma_sync(c10, fa1, fb0, c10); nvcuda::wmma::mma_sync(c11, fa1, fb1, c11);
      } else {
        nvcuda::wmma::mma_sync(n00, fa0, fb0, n00); nvcuda::wmma::mma_sync(n01, fa0, fb1, n01);
        nvcuda::wmma::mma_sync(n10, fa1, fb0, n10); nvcuda::wmma::mma_sync(n11, fa1, fb1, n11);
      }
      __syncthreads();
    }
  };
  switch (plane_out) {
    case 0:
      run_term(0, 0, 1.0f);
      break;
  }
  __shared__ float sC[64][64];
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], c00, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], c01, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], c10, 64, nvcuda::wmma::mem_row_major);
  nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], c11, 64, nvcuda::wmma::mem_row_major);
  __syncthreads();
  float pos_reg[32];
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    pos_reg[step] = sC[idx >> 6][idx & 63];
  }
  if (has_neg) {
    __syncthreads();
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 0], n00, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 0][wc + 16], n01, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 0], n10, 64, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(&sC[wr + 16][wc + 16], n11, 64, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (int step = 0; step < 32; ++step) {
      const int idx = tid + step * 128;
      pos_reg[step] -= sC[idx >> 6][idx & 63];
    }
  }
  const size_t base_p = size_t(plane_out) * strideA;
  for (int step = 0; step < 32; ++step) {
    const int idx = tid + step * 128;
    const int lr = idx >> 6, lc = idx & 63;
    const int gr = row0 + lr, gc = col0 + lc;
    if (gr < int(G) && gc < int(G)) {
      const size_t off_u = base_p + size_t(gr) * size_t(G) + size_t(gc);
      const float raw_v = (p.b_t == 0.0f) ? (p.c_t * pos_reg[step]) : (p.b_t * C_f[off_u] + p.c_t * pos_reg[step]);
      if (tx > ty || gr < gc) {
        const size_t off_l = base_p + size_t(gc) * size_t(G) + size_t(gr);
        const float mv = (plane_out == 0) ? raw_v : -raw_v;
        if (Out_f) { Out_f[off_u] = raw_v; Out_f[off_l] = mv; }
        if (Out_h) { Out_h[off_u] = __float2half(raw_v); Out_h[off_l] = __float2half(mv); }
      } else if (gr == gc) {
        const float dv = (plane_out == 0) ? (raw_v + p.diag_shift) : 0.0f;
        if (Out_f) Out_f[off_u] = dv;
        if (Out_h) Out_h[off_u] = __float2half(dv);
      }
    }
  }
}

__global__ void wb_cuda_rad_pack0_dual_f16(const __half* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  dst[0ULL * plane + pos] = __float2half(x0);
}

__global__ void wb_cuda_rad_pack1_dual_f16(const __half* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  dst[0ULL * plane + pos] = __float2half(x1);
}

__global__ void wb_cuda_rad_pack0_dual_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  dst[0ULL * plane + pos] = x0;
}

__global__ void wb_cuda_rad_pack1_dual_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x1 = src[1ULL * plane + pos];
  dst[0ULL * plane + pos] = x1;
}

__global__ void wb_cuda_rad_unpack_dual_f32(const float* __restrict__ c0, const float* __restrict__ c1, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.N) return;
  const size_t plane = size_t(p.M) * size_t(p.N), pos = size_t(r) * size_t(p.N) + size_t(c);
  const float a0 = c0[0ULL * plane + pos];
  const float b0 = c1[0ULL * plane + pos];
  { const size_t off = 0ULL * plane + pos; const float v = (a0) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + pos; const float v = (0.0f) + (b0); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_rad_pack0_dh_f16(const __half* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  const float x2 = __half2float(src[2ULL * plane + pos]);
  const float x3 = __half2float(src[3ULL * plane + pos]);
  dst[0ULL * plane + pos] = __float2half(x0);
  dst[1ULL * plane + pos] = __float2half(0.897426134f * x2 + 0.441164747f * x3);
  dst[2ULL * plane + pos] = __float2half(x1);
  dst[3ULL * plane + pos] = __float2half(0.441164747f * x2 - 0.897426134f * x3);
}

__global__ void wb_cuda_rad_pack1_dh_f16(const __half* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x4 = __half2float(src[4ULL * plane + pos]);
  const float x5 = __half2float(src[5ULL * plane + pos]);
  const float x6 = __half2float(src[6ULL * plane + pos]);
  const float x7 = __half2float(src[7ULL * plane + pos]);
  dst[0ULL * plane + pos] = __float2half(x4);
  dst[1ULL * plane + pos] = __float2half(0.897426134f * x6 + 0.441164747f * x7);
  dst[2ULL * plane + pos] = __float2half(x5);
  dst[3ULL * plane + pos] = __float2half(0.441164747f * x6 - 0.897426134f * x7);
}

__global__ void wb_cuda_rad_pack0_dh_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  dst[0ULL * plane + pos] = x0;
  dst[1ULL * plane + pos] = 0.897426134f * x2 + 0.441164747f * x3;
  dst[2ULL * plane + pos] = x1;
  dst[3ULL * plane + pos] = 0.441164747f * x2 - 0.897426134f * x3;
}

__global__ void wb_cuda_rad_pack1_dh_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  dst[0ULL * plane + pos] = x4;
  dst[1ULL * plane + pos] = 0.897426134f * x6 + 0.441164747f * x7;
  dst[2ULL * plane + pos] = x5;
  dst[3ULL * plane + pos] = 0.441164747f * x6 - 0.897426134f * x7;
}

__global__ void wb_cuda_rad_unpack_dh_f32(const float* __restrict__ c0, const float* __restrict__ c1, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.N) return;
  const size_t plane = size_t(p.M) * size_t(p.N), pos = size_t(r) * size_t(p.N) + size_t(c);
  const float a0 = c0[0ULL * plane + pos];
  const float a1 = c0[1ULL * plane + pos];
  const float a2 = c0[2ULL * plane + pos];
  const float a3 = c0[3ULL * plane + pos];
  const float b0 = c1[0ULL * plane + pos];
  const float b1 = c1[1ULL * plane + pos];
  const float b2 = c1[2ULL * plane + pos];
  const float b3 = c1[3ULL * plane + pos];
  { const size_t off = 0ULL * plane + pos; const float v = (a0) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + pos; const float v = (a2) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 2ULL * plane + pos; const float v = (0.897426134f * a1 + 0.441164747f * a3) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 3ULL * plane + pos; const float v = (0.441164747f * a1 - 0.897426134f * a3) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 4ULL * plane + pos; const float v = (0.0f) + (b0); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 5ULL * plane + pos; const float v = (0.0f) + (b2); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 6ULL * plane + pos; const float v = (0.0f) + (0.897426134f * b1 + 0.441164747f * b3); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 7ULL * plane + pos; const float v = (0.0f) + (0.441164747f * b1 - 0.897426134f * b3); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_rad_pack0_pga3d_f16(const __half* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  const float x2 = __half2float(src[2ULL * plane + pos]);
  const float x3 = __half2float(src[3ULL * plane + pos]);
  const float x4 = __half2float(src[4ULL * plane + pos]);
  const float x5 = __half2float(src[5ULL * plane + pos]);
  const float x6 = __half2float(src[6ULL * plane + pos]);
  const float x7 = __half2float(src[7ULL * plane + pos]);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x0 - 0.707106781f * x1);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.699369067f * x2 + 0.699369067f * x3 - 0.104321178f * x4 + 0.104321178f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.699369067f * x2 - 0.699369067f * x3 - 0.104321178f * x4 - 0.104321178f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x0 + 0.707106781f * x1);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.707106781f * x6 + 0.707106781f * x7);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x6 + 0.707106781f * x7);
}

__global__ void wb_cuda_rad_pack1_pga3d_f16(const __half* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x8 = __half2float(src[8ULL * plane + pos]);
  const float x9 = __half2float(src[9ULL * plane + pos]);
  const float x10 = __half2float(src[10ULL * plane + pos]);
  const float x11 = __half2float(src[11ULL * plane + pos]);
  const float x12 = __half2float(src[12ULL * plane + pos]);
  const float x13 = __half2float(src[13ULL * plane + pos]);
  const float x14 = __half2float(src[14ULL * plane + pos]);
  const float x15 = __half2float(src[15ULL * plane + pos]);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x8 + 0.707106781f * x9);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.699369067f * x10 + 0.699369067f * x11 + 0.104321178f * x12 + 0.104321178f * x13);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.699369067f * x10 - 0.699369067f * x11 + 0.104321178f * x12 - 0.104321178f * x13);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x8 - 0.707106781f * x9);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.707106781f * x14 - 0.707106781f * x15);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.104321178f * x10 - 0.104321178f * x11 + 0.699369067f * x12 + 0.699369067f * x13);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.104321178f * x10 - 0.104321178f * x11 - 0.699369067f * x12 + 0.699369067f * x13);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x14 - 0.707106781f * x15);
}

__global__ void wb_cuda_rad_pack0_pga3d_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.707106781f * x0 - 0.707106781f * x1;
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.699369067f * x2 + 0.699369067f * x3 - 0.104321178f * x4 + 0.104321178f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.699369067f * x2 - 0.699369067f * x3 - 0.104321178f * x4 - 0.104321178f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.707106781f * x0 + 0.707106781f * x1;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.707106781f * x6 + 0.707106781f * x7;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.707106781f * x6 + 0.707106781f * x7;
}

__global__ void wb_cuda_rad_pack1_pga3d_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x8 = src[8ULL * plane + pos];
  const float x9 = src[9ULL * plane + pos];
  const float x10 = src[10ULL * plane + pos];
  const float x11 = src[11ULL * plane + pos];
  const float x12 = src[12ULL * plane + pos];
  const float x13 = src[13ULL * plane + pos];
  const float x14 = src[14ULL * plane + pos];
  const float x15 = src[15ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.707106781f * x8 + 0.707106781f * x9;
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.699369067f * x10 + 0.699369067f * x11 + 0.104321178f * x12 + 0.104321178f * x13;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.699369067f * x10 - 0.699369067f * x11 + 0.104321178f * x12 - 0.104321178f * x13;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.707106781f * x8 - 0.707106781f * x9;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.707106781f * x14 - 0.707106781f * x15;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.104321178f * x10 - 0.104321178f * x11 + 0.699369067f * x12 + 0.699369067f * x13;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.104321178f * x10 - 0.104321178f * x11 - 0.699369067f * x12 + 0.699369067f * x13;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.707106781f * x14 - 0.707106781f * x15;
}

__global__ void wb_cuda_rad_packT_pga3d_f16(const __half* __restrict__ src, __half* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = __half2float(src[0ULL * plane + pos]);
  const float x1 = __half2float(src[1ULL * plane + pos]);
  const float x2 = __half2float(src[2ULL * plane + pos]);
  const float x3 = __half2float(src[3ULL * plane + pos]);
  const float x4 = __half2float(src[4ULL * plane + pos]);
  const float x5 = __half2float(src[5ULL * plane + pos]);
  const float x6 = __half2float(src[6ULL * plane + pos]);
  const float x7 = __half2float(src[7ULL * plane + pos]);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.707106781f * x0 + 0.707106781f * x1);
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.699369067f * x2 + 0.699369067f * x3 + 0.104321178f * x4 + 0.104321178f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.699369067f * x2 - 0.699369067f * x3 + 0.104321178f * x4 - 0.104321178f * x5);
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x0 - 0.707106781f * x1);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(-0.707106781f * x6 - 0.707106781f * x7);
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(-0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = __float2half(0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5);
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = __float2half(0.707106781f * x6 - 0.707106781f * x7);
}

__global__ void wb_cuda_rad_packT_pga3d_f32(const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= R || c >= C) return;
  const size_t plane = size_t(R) * size_t(C);
  const size_t pos = size_t(r) * size_t(C) + size_t(c);
  const float x0 = src[0ULL * plane + pos];
  const float x1 = src[1ULL * plane + pos];
  const float x2 = src[2ULL * plane + pos];
  const float x3 = src[3ULL * plane + pos];
  const float x4 = src[4ULL * plane + pos];
  const float x5 = src[5ULL * plane + pos];
  const float x6 = src[6ULL * plane + pos];
  const float x7 = src[7ULL * plane + pos];
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.707106781f * x0 + 0.707106781f * x1;
  dst[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.699369067f * x2 + 0.699369067f * x3 + 0.104321178f * x4 + 0.104321178f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.699369067f * x2 - 0.699369067f * x3 + 0.104321178f * x4 - 0.104321178f * x5;
  dst[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.707106781f * x0 - 0.707106781f * x1;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = -0.707106781f * x6 - 0.707106781f * x7;
  dst[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = -0.104321178f * x2 - 0.104321178f * x3 + 0.699369067f * x4 + 0.699369067f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 0ULL)] = 0.104321178f * x2 - 0.104321178f * x3 - 0.699369067f * x4 + 0.699369067f * x5;
  dst[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(C) * 2ULL) + (size_t(c) * 2ULL + 1ULL)] = 0.707106781f * x6 - 0.707106781f * x7;
}

__global__ void wb_cuda_rad_unpack_dA_pga3d_f32(const float* __restrict__ c0, const float* __restrict__ c1, const float* __restrict__ ct, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.N) return;
  const size_t plane = size_t(p.M) * size_t(p.N), pos = size_t(r) * size_t(p.N) + size_t(c);
  const float a0 = c0[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float a1 = c0[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float a2 = c0[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float a3 = c0[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float a4 = c0[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float a5 = c0[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float a6 = c0[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float a7 = c0[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float b0 = c1[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float b1 = c1[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float b2 = c1[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float b3 = c1[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float b4 = c1[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float b5 = c1[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float b6 = c1[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float b7 = c1[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float t0 = ct[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float t1 = ct[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float t2 = ct[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float t3 = ct[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float t4 = ct[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float t5 = ct[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float t6 = ct[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float t7 = ct[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  { const size_t off = 0ULL * plane + pos; const float v = (a0 + a3) + (0.0f) + (t0 + t3); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + pos; const float v = (-a0 + a3) + (0.0f) + (t0 - t3); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 2ULL * plane + pos; const float v = (-0.98905722f * a1 - 0.98905722f * a2 + 0.147532425f * a5 - 0.147532425f * a6) + (0.0f) + (0.98905722f * t1 + 0.98905722f * t2 - 0.147532425f * t5 + 0.147532425f * t6); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 3ULL * plane + pos; const float v = (0.98905722f * a1 - 0.98905722f * a2 - 0.147532425f * a5 - 0.147532425f * a6) + (0.0f) + (0.98905722f * t1 - 0.98905722f * t2 - 0.147532425f * t5 - 0.147532425f * t6); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 4ULL * plane + pos; const float v = (-0.147532425f * a1 - 0.147532425f * a2 - 0.98905722f * a5 + 0.98905722f * a6) + (0.0f) + (0.147532425f * t1 + 0.147532425f * t2 + 0.98905722f * t5 - 0.98905722f * t6); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 5ULL * plane + pos; const float v = (0.147532425f * a1 - 0.147532425f * a2 + 0.98905722f * a5 + 0.98905722f * a6) + (0.0f) + (0.147532425f * t1 - 0.147532425f * t2 + 0.98905722f * t5 + 0.98905722f * t6); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 6ULL * plane + pos; const float v = (-a4 + a7) + (0.0f) + (-t4 + t7); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 7ULL * plane + pos; const float v = (a4 + a7) + (0.0f) + (-t4 - t7); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 8ULL * plane + pos; const float v = (0.0f) + (b0 + b3) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 9ULL * plane + pos; const float v = (0.0f) + (b0 - b3) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 10ULL * plane + pos; const float v = (0.0f) + (0.98905722f * b1 + 0.98905722f * b2 - 0.147532425f * b5 + 0.147532425f * b6) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 11ULL * plane + pos; const float v = (0.0f) + (0.98905722f * b1 - 0.98905722f * b2 - 0.147532425f * b5 - 0.147532425f * b6) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 12ULL * plane + pos; const float v = (0.0f) + (0.147532425f * b1 + 0.147532425f * b2 + 0.98905722f * b5 - 0.98905722f * b6) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 13ULL * plane + pos; const float v = (0.0f) + (0.147532425f * b1 - 0.147532425f * b2 + 0.98905722f * b5 + 0.98905722f * b6) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 14ULL * plane + pos; const float v = (0.0f) + (-b4 + b7) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 15ULL * plane + pos; const float v = (0.0f) + (-b4 - b7) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

__global__ void wb_cuda_rad_unpack_pga3d_f32(const float* __restrict__ c0, const float* __restrict__ c1, float* __restrict__ dst, WbGemmParams p) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= p.M || c >= p.N) return;
  const size_t plane = size_t(p.M) * size_t(p.N), pos = size_t(r) * size_t(p.N) + size_t(c);
  const float a0 = c0[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float a1 = c0[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float a2 = c0[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float a3 = c0[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float a4 = c0[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float a5 = c0[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float a6 = c0[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float a7 = c0[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float b0 = c1[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float b1 = c1[0ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float b2 = c1[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float b3 = c1[0ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float b4 = c1[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float b5 = c1[4ULL * plane + (size_t(r) * 2ULL + 0ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  const float b6 = c1[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 0ULL)];
  const float b7 = c1[4ULL * plane + (size_t(r) * 2ULL + 1ULL) * (size_t(p.N) * 2ULL) + (size_t(c) * 2ULL + 1ULL)];
  { const size_t off = 0ULL * plane + pos; const float v = (a0 + a3) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 1ULL * plane + pos; const float v = (-a0 + a3) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 2ULL * plane + pos; const float v = (-0.98905722f * a1 - 0.98905722f * a2 + 0.147532425f * a5 - 0.147532425f * a6) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 3ULL * plane + pos; const float v = (0.98905722f * a1 - 0.98905722f * a2 - 0.147532425f * a5 - 0.147532425f * a6) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 4ULL * plane + pos; const float v = (-0.147532425f * a1 - 0.147532425f * a2 - 0.98905722f * a5 + 0.98905722f * a6) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 5ULL * plane + pos; const float v = (0.147532425f * a1 - 0.147532425f * a2 + 0.98905722f * a5 + 0.98905722f * a6) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 6ULL * plane + pos; const float v = (-a4 + a7) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 7ULL * plane + pos; const float v = (a4 + a7) + (0.0f); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 8ULL * plane + pos; const float v = (0.0f) + (b0 + b3); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 9ULL * plane + pos; const float v = (0.0f) + (b0 - b3); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 10ULL * plane + pos; const float v = (0.0f) + (0.98905722f * b1 + 0.98905722f * b2 - 0.147532425f * b5 + 0.147532425f * b6); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 11ULL * plane + pos; const float v = (0.0f) + (0.98905722f * b1 - 0.98905722f * b2 - 0.147532425f * b5 - 0.147532425f * b6); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 12ULL * plane + pos; const float v = (0.0f) + (0.147532425f * b1 + 0.147532425f * b2 + 0.98905722f * b5 - 0.98905722f * b6); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 13ULL * plane + pos; const float v = (0.0f) + (0.147532425f * b1 - 0.147532425f * b2 + 0.98905722f * b5 + 0.98905722f * b6); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 14ULL * plane + pos; const float v = (0.0f) + (-b4 + b7); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
  { const size_t off = 15ULL * plane + pos; const float v = (0.0f) + (-b4 - b7); dst[off] = (p.beta == 0.0f) ? (p.alpha * v) : (p.alpha * v + p.beta * dst[off]); }
}

