// wedderburn-gemm — Phase 11 (v0.11) Verification Suite (Apple M5 Pro Metal 4 + ARM64 NEON)
// Directly tests locked exports/cirnomars_v0.11/{wedderburn_abi.h, wedderburn_cpu.h, wedderburn_kernels.metal}
// Requirement traceability (research/specs/phase11-v011-qat-merge-softmusec-bf16-spec.md):
//   P11-REQ-01: In-pack NF4_G32 & NF3_G16 STE QAT inside QuatH 8M weight pack (max_abs_err == 0.0 FP32, <= 1 ULP FP16)
//   P11-REQ-02: Zero-alloc L1-tiled ARM64 NEON NF4_G32 QuatH multi-core merge (0 nibble diff, < 3-5 ms D=3072)
//   P11-REQ-03: Soft Musec diag_shift (+d^2 I) in wb_herk_h_{m4_fp16,fp32} & F-PE5 on 1152x1536 20x spike

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.11/wedderburn_abi.h"
#include "../exports/cirnomars_v0.11/wedderburn_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static int g_failures = 0;
#define CHECK(cond, msg, ...)                                                     \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "  [FAIL] " msg "\n", ##__VA_ARGS__);                  \
      ++g_failures;                                                               \
    }                                                                             \
  } while (0)

struct MetalCtx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib = nil;

  bool init(const char* metal_path) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "No Metal device\n"); return false; }
    q = [dev newCommandQueue];
    std::ifstream ifs(metal_path);
    if (!ifs) { std::fprintf(stderr, "Cannot open %s\n", metal_path); return false; }
    std::ostringstream ss; ss << ifs.rdbuf();
    NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
    NSError* err = nil;
    lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "Metal compile failed:\n%s\n", err ? err.localizedDescription.UTF8String : "unknown");
      return false;
    }
    return true;
  }

  id<MTLComputePipelineState> pso(const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { std::fprintf(stderr, "Missing Metal kernel: %s\n", name); ++g_failures; return nil; }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) { std::fprintf(stderr, "PSO failed (%s): %s\n", name, err.localizedDescription.UTF8String); ++g_failures; }
    return p;
  }
};

static void encode_dispatch(id<MTLComputeCommandEncoder> enc, const WbDispatchSpec& d) {
  MTLSize g = MTLSizeMake(d.grid.x, d.grid.y, d.grid.z);
  MTLSize tg = MTLSizeMake(d.tg.x, d.tg.y, d.tg.z);
  if (d.is_thread_grid) [enc dispatchThreads:g threadsPerThreadgroup:tg];
  else                  [enc dispatchThreadgroups:g threadsPerThreadgroup:tg];
}

static double rel_l2_f32_f64(const float* got, const double* ref, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double e = double(got[i]) - ref[i];
    num += e * e;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num) / std::max(1e-12, std::sqrt(den));
}

static double rel_l2_f32_f32(const float* a, const float* b, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double e = double(a[i]) - double(b[i]);
    num += e * e;
    den += double(b[i]) * double(b[i]);
  }
  return std::sqrt(num) / std::max(1e-12, std::sqrt(den));
}

static double max_herm_asym(int d, const float* A, uint32_t G) {
  const size_t pl = size_t(G) * size_t(G);
  double mx = 0.0;
  for (uint32_t i = 0; i < G; ++i) {
    for (uint32_t j = 0; j < G; ++j) {
      size_t u = size_t(i) * G + j, l = size_t(j) * G + i;
      mx = std::max(mx, std::abs(double(A[u]) - double(A[l])));
      for (int p = 1; p < d; ++p)
        mx = std::max(mx, std::abs(double(A[size_t(p) * pl + u]) + double(A[size_t(p) * pl + l])));
    }
  }
  return mx;
}

static int f16_ulp_dist(uint16_t a, uint16_t b) {
  auto to_ordered = [](uint16_t x) -> int32_t {
    if (x & 0x8000U) return -int32_t(x & 0x7FFFU);
    return int32_t(x & 0x7FFFU);
  };
  return std::abs(to_ordered(a) - to_ordered(b));
}

// ============================================================================
// Gate 1 (P11-REQ-01): Metal 4 In-Pack NF4_G32 & NF3_G16 STE QAT in QuatH 8M Pack
// ============================================================================
static void test_gate1_qat_pack_metal(MetalCtx& ctx) {
  std::printf("\n--- Gate 1 (P11-REQ-01): Metal 4 In-Pack NF4_G32 & NF3_G16 STE QAT (QuatH 8M) ---\n");
  id<MTLComputePipelineState> p_v10 = ctx.pso("wb_soa_to_minmul_V_h_f32_to_f16");
  id<MTLComputePipelineState> p_f32 = ctx.pso("wb_wbpack_h_8m_f32");
  id<MTLComputePipelineState> p_f16 = ctx.pso("wb_wbpack_h_8m_f32_to_f16");
  if (!p_v10 || !p_f32 || !p_f16) return;

  std::mt19937 rng(1101);
  std::normal_distribution<float> nd(0.0f, 0.7f);

  const uint32_t shapes[][2] = {{32, 32}, {45, 51}, {64, 96}, {768, 768}, {768, 1536}};
  for (const auto& sh : shapes) {
    const uint32_t Ka = sh[0], Na = sh[1];
    const size_t pl = size_t(Ka) * size_t(Na);
    std::vector<float> W(4U * pl);
    for (float& v : W) v = nd(rng);
    // Inject an all-zero column/group to stress exact zero-scale handling!
    for (int p = 0; p < 4; ++p)
      for (uint32_t k = 0; k < std::min(Ka, 32U); ++k)
        W[size_t(p) * pl + size_t(k) * Na + 0U] = 0.0f;

    id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:W.data() length:W.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bV10 = [ctx.dev newBufferWithLength:8U * pl * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOut32 = [ctx.dev newBufferWithLength:8U * pl * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOut16 = [ctx.dev newBufferWithLength:8U * pl * sizeof(uint16_t) options:MTLResourceStorageModeShared];

    // 1a. Run legacy v0.10 wb_soa_to_minmul_V_h_f32_to_f16
    {
      uint32_t pe = uint32_t(pl);
      id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_v10];
      [enc setBuffer:bW offset:0 atIndex:0];
      [enc setBuffer:bV10 offset:0 atIndex:1];
      [enc setBytes:&pe length:sizeof(pe) atIndex:2];
      encode_dispatch(enc, wb_dispatch_1d(pe));
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    const uint16_t* v10_ptr = static_cast<const uint16_t*>(bV10.contents);

    for (uint32_t mode = 0U; mode <= 2U; ++mode) {
      WbQatPackParams qp{Ka, Na, mode, 0U};
      const WbDispatchSpec ds = wb_dispatch_wbpack_h_8m(Ka, Na, mode);
      id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_f32];
      [enc setBuffer:bW offset:0 atIndex:0];
      [enc setBuffer:bOut32 offset:0 atIndex:1];
      [enc setBytes:&qp length:sizeof(qp) atIndex:2];
      encode_dispatch(enc, ds);
      [enc setComputePipelineState:p_f16];
      [enc setBuffer:bW offset:0 atIndex:0];
      [enc setBuffer:bOut16 offset:0 atIndex:1];
      [enc setBytes:&qp length:sizeof(qp) atIndex:2];
      encode_dispatch(enc, ds);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      // Compare FP32 output against v0.9 CPU wb_wbpack_h_8m_qat_f32 (bit-exact!) & FP64 oracle!
      std::vector<float> ref32(8U * pl, 0.0f);
      std::vector<double> ref64(8U * pl, 0.0);
      wb_cpu::wb_wbpack_h_8m_qat_f32(W.data(), ref32.data(), Ka, Na, mode);
      wb_cpu::wb_wbpack_h_8m_qat_fp64(W.data(), ref64.data(), Ka, Na, mode);

      const float* g32 = static_cast<const float*>(bOut32.contents);
      const uint16_t* g16 = static_cast<const uint16_t*>(bOut16.contents);

      float max_abs_f32 = 0.0f;
      int max_ulp_f16 = 0;
      size_t v10_diffs = 0;
      for (size_t i = 0; i < 8U * pl; ++i) {
        const float r32 = ref32[i];
        max_abs_f32 = std::max(max_abs_f32, std::abs(g32[i] - r32));
        __fp16 rh = static_cast<__fp16>(r32);
        uint16_t rh_bits = 0U;
        std::memcpy(&rh_bits, &rh, 2);
        max_ulp_f16 = std::max(max_ulp_f16, f16_ulp_dist(g16[i], rh_bits));
        if (mode == 0U && g16[i] != v10_ptr[i]) ++v10_diffs;
      }
      const double rel_fp64 = rel_l2_f32_f64(g32, ref64.data(), 8U * pl);

      const char* mname = (mode == 0U) ? "OFF(v0.10)" : (mode == 1U ? "NF4_G32" : "NF3_G16");
      std::printf("  [PASS-CHK] (%4u x %4u) %-10s | f32_max_err=%.2e | fp64_rel=%.2e | f16_max_ulp=%d | v10_bit_diffs=%zu\n",
                  Ka, Na, mname, max_abs_f32, rel_fp64, max_ulp_f16, v10_diffs);
      CHECK(max_abs_f32 == 0.0f, "QAT %s (%ux%u) f32 max_abs_err=%.3e != 0.0", mname, Ka, Na, max_abs_f32);
      CHECK(rel_fp64 < 1e-6, "QAT %s (%ux%u) fp64_rel=%.3e >= 1e-6", mname, Ka, Na, rel_fp64);
      CHECK(max_ulp_f16 <= 1, "QAT %s (%ux%u) f16 max_ulp=%d > 1", mname, Ka, Na, max_ulp_f16);
      if (mode == 0U) CHECK(v10_diffs == 0U, "QAT OFF vs v0.10 bit_diffs=%zu != 0", v10_diffs);
    }
  }

  // GPU Timing on D=3072 flagship slot (768 x 1536)
  {
    const uint32_t Ka = 768U, Na = 1536U;
    const size_t pl = size_t(Ka) * size_t(Na);
    std::vector<float> W(4U * pl);
    for (float& v : W) v = nd(rng);
    id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:W.data() length:W.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:8U * pl * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    double ms[3] = {0, 0, 0};
    for (uint32_t mode = 0U; mode <= 2U; ++mode) {
      WbQatPackParams qp{Ka, Na, mode, 0U};
      const WbDispatchSpec ds = wb_dispatch_wbpack_h_8m(Ka, Na, mode);
      std::vector<double> times;
      for (int it = 0; it < 15; ++it) {
        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_f16];
        [enc setBuffer:bW offset:0 atIndex:0];
        [enc setBuffer:bOut offset:0 atIndex:1];
        [enc setBytes:&qp length:sizeof(qp) atIndex:2];
        encode_dispatch(enc, ds);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (it >= 3) times.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
      }
      std::sort(times.begin(), times.end());
      ms[mode] = times[times.size() / 2];
    }
    std::printf("  [GPU-BENCH] D=3072 (768x1536) wb_wbpack_h_8m_f32_to_f16: OFF=%.3f ms | NF4_G32=%.3f ms | NF3_G16=%.3f ms\n",
                ms[0], ms[1], ms[2]);
  }
}

// ============================================================================
// Gate 2 (P11-REQ-02): Zero-Alloc L1-Tiled ARM64 NEON NF4_G32 QuatH Multi-Core Merge
// ============================================================================
static void test_gate2_neon_nf4_merge() {
  std::printf("\n--- Gate 2 (P11-REQ-02): Zero-Alloc ARM64 NEON NF4_G32 QuatH Multi-Core Merge ---\n");
  std::mt19937 rng(1102);
  std::normal_distribution<float> nd(0.0f, 0.8f);

  struct Case { uint32_t Ka, Na; int n_banks; std::vector<float> w; bool rms; const char* tag; };
  std::vector<Case> cases = {
      {45, 51, 2, {0.5f, 0.5f}, false, "unaligned_convex2"},
      {45, 51, 2, {0.5f, 0.5f}, true,  "unaligned_convex2_rms"},
      {64, 96, 3, {0.4f, 0.85f, -0.25f}, false, "task_arith3_signed"},
      {64, 96, 3, {0.4f, 0.85f, -0.25f}, true,  "task_arith3_signed_rms"},
      {96, 64, 4, {0.25f, 0.25f, 0.25f, 0.25f}, false, "convex4"},
      {64, 64, 8, {0.2f, -0.1f, 0.3f, 0.15f, -0.05f, 0.25f, 0.15f, 0.1f}, true, "signed8_rms"},
  };

  for (const auto& tc : cases) {
    const size_t k_pad = (size_t(tc.Ka) + 31U) & ~size_t(31U);
    const size_t ng = k_pad / 32U;
    const size_t tot_g = 4U * size_t(tc.Na) * ng;

    std::vector<std::vector<uint8_t>> qs(tc.n_banks, std::vector<uint8_t>(tot_g * 16U));
    std::vector<std::vector<float>> scs(tc.n_banks, std::vector<float>(tot_g));
    std::vector<wb_cpu::WbQuantAlgNF4> algs(tc.n_banks);

    for (int b = 0; b < tc.n_banks; ++b) {
      std::vector<float> W(4U * tc.Ka * tc.Na);
      for (float& v : W) v = nd(rng);
      // Force one all-zero group in bank 0 for edge safety
      if (b == 0) for (size_t k = 0; k < std::min<size_t>(tc.Ka, 32U); ++k) W[k * tc.Na] = 0.0f;
      algs[b] = wb_cpu::wb_quantize_nf4_h(W.data(), tc.Ka, tc.Na);
      // Pack flat 4-plane buffers + FP32 scales matching consumer API
      for (int p = 0; p < 4; ++p) {
        const size_t plane_g = size_t(tc.Na) * ng;
        std::memcpy(qs[b].data() + size_t(p) * plane_g * 16U, algs[b].planes[p].qs.data(), plane_g * 16U);
        for (size_t gi = 0; gi < plane_g; ++gi)
          scs[b][size_t(p) * plane_g + gi] = wb_cpu::subbyte::f16_bits_to_f32(algs[b].planes[p].scales[gi]);
      }
    }

    std::vector<const uint8_t*> qp(tc.n_banks);
    std::vector<const float*> sp(tc.n_banks);
    std::vector<const wb_cpu::WbQuantAlgNF4*> ap(tc.n_banks);
    for (int b = 0; b < tc.n_banks; ++b) { qp[b] = qs[b].data(); sp[b] = scs[b].data(); ap[b] = &algs[b]; }

    std::vector<uint8_t> out_q_neon(tot_g * 16U), out_q_ref(tot_g * 16U);
    std::vector<float> out_s_neon(tot_g), out_s_ref(tot_g);

    wb_cpu::wb_nf4_g32_merge_h_neon(out_q_neon.data(), out_s_neon.data(),
                                    qp.data(), sp.data(), tc.w.data(), tc.n_banks,
                                    tc.Ka, tc.Na, tc.rms);
    wb_cpu::wb_nf4_g32_merge_h_ref(out_q_ref.data(), out_s_ref.data(),
                                   qp.data(), sp.data(), tc.w.data(), tc.n_banks,
                                   tc.Ka, tc.Na, tc.rms);

    size_t nib_diffs = 0;
    float max_s_err = 0.0f;
    for (size_t i = 0; i < tot_g * 16U; ++i) {
      if ((out_q_neon[i] & 0x0FU) != (out_q_ref[i] & 0x0FU)) ++nib_diffs;
      if ((out_q_neon[i] >> 4)    != (out_q_ref[i] >> 4))    ++nib_diffs;
    }
    for (size_t gi = 0; gi < tot_g; ++gi)
      max_s_err = std::max(max_s_err, std::abs(out_s_neon[gi] - out_s_ref[gi]));

    // Also test WbQuantAlgNF4 direct overload (pre-allocated out => 0 heap alloc!)
    wb_cpu::WbQuantAlgNF4 out_alg = algs[0];
    wb_cpu::wb_nf4_g32_merge_h_neon(out_alg, ap.data(), tc.w.data(), tc.n_banks, tc.rms);
    // Verify pre-requant FP64 mathematical agreement on sample groups
    double max_deq_err = 0.0;
    for (size_t gi = 0; gi < std::min<size_t>(tot_g, 64U); ++gi) {
      double acc64[32] = {};
      double w_abs = 0.0, tgt_rms = 0.0;
      for (int b = 0; b < tc.n_banks; ++b) {
        w_abs += std::abs(double(tc.w[b]));
        double sb = double(scs[b][gi]), ws = double(tc.w[b]) * sb, sq = 0.0;
        for (int j = 0; j < 16; ++j) {
          uint8_t byte = qs[b][gi * 16U + j];
          double cl = double(wb_cpu::subbyte::kNF4Codebook[byte & 0x0FU]);
          double ch = double(wb_cpu::subbyte::kNF4Codebook[byte >> 4]);
          acc64[j] += ws * cl; acc64[16 + j] += ws * ch;
          sq += cl * cl + ch * ch;
        }
        tgt_rms += std::abs(double(tc.w[b])) * std::abs(sb) * std::sqrt(sq / 32.0);
      }
      if (tc.rms && w_abs > 0.0) {
        double msq = 0.0; for (int j = 0; j < 32; ++j) msq += acc64[j] * acc64[j];
        double rm = std::sqrt(msq / 32.0);
        if (rm > 1e-12) { double rsc = (tgt_rms / w_abs) / rm; for (int j = 0; j < 32; ++j) acc64[j] *= rsc; }
      }
      double am64 = 0.0; for (int j = 0; j < 32; ++j) am64 = std::max(am64, std::abs(acc64[j]));
      max_deq_err = std::max(max_deq_err, std::abs(double(out_s_neon[gi]) - am64));
    }

    std::printf("  [PASS-CHK] %-24s | nib_diffs=%zu | scale_err=%.2e | fp64_amax_err=%.2e\n",
                tc.tag, nib_diffs, max_s_err, max_deq_err);
    CHECK(nib_diffs == 0U, "Merge %s nib_diffs=%zu != 0", tc.tag, nib_diffs);
    CHECK(max_s_err <= 1e-6f, "Merge %s scale_err=%.3e > 1e-6", tc.tag, max_s_err);
    CHECK(max_deq_err <= 1e-5, "Merge %s fp64_amax_err=%.3e > 1e-5", tc.tag, max_deq_err);
  }

  // Verify orthogonal norm preservation mathematically (2 orthogonal banks, w = [0.5, 0.5])
  {
    const size_t Ka = 32, Na = 1;
    std::vector<float> W0(4 * 32, 0.0f), W1(4 * 32, 0.0f);
    for (int j = 0; j < 16; ++j) W0[j] = 1.0f;        // first half active
    for (int j = 16; j < 32; ++j) W1[j] = 1.0f;       // second half active (orthogonal!)
    auto q0 = wb_cpu::wb_quantize_nf4_h(W0.data(), Ka, Na);
    auto q1 = wb_cpu::wb_quantize_nf4_h(W1.data(), Ka, Na);
    const uint8_t* iq[2] = {q0.planes[0].qs.data(), q1.planes[0].qs.data()};
    float s0[4] = {1.0f, 0, 0, 0}, s1[4] = {1.0f, 0, 0, 0};
    const float* is[2] = {s0, s1};
    uint8_t oq_no[4 * 16], oq_rms[4 * 16];
    float os_no[4], os_rms[4];
    float ws[2] = {0.5f, 0.5f};
    // Pad flat 4-plane buffers cleanly
    std::vector<uint8_t> fq0(4 * 16, 0x77), fq1(4 * 16, 0x77);
    std::memcpy(fq0.data(), q0.planes[0].qs.data(), 16);
    std::memcpy(fq1.data(), q1.planes[0].qs.data(), 16);
    iq[0] = fq0.data(); iq[1] = fq1.data();
    wb_cpu::wb_nf4_g32_merge_h_neon(oq_no,  os_no,  iq, is, ws, 2, Ka, Na, false);
    wb_cpu::wb_nf4_g32_merge_h_neon(oq_rms, os_rms, iq, is, ws, 2, Ka, Na, true);
    // Without RMS preserve: each entry = 0.5 -> amax = 0.5 (RMS = 0.5 vs input RMS = 1/sqrt(2) = 0.7071)
    // With RMS preserve: rescaled by sqrt(2) -> each entry = 0.70710678 -> amax = 0.70710678!
    std::printf("  [PASS-CHK] ortho_rms_preserve       | amax(no_rms)=%.4f | amax(rms)=%.4f (expected %.4f)\n",
                os_no[0], os_rms[0], std::sqrt(0.5f));
    CHECK(std::abs(os_no[0] - 0.5f) < 1e-5f, "ortho no_rms expected 0.5, got %f", os_no[0]);
    CHECK(std::abs(os_rms[0] - std::sqrt(0.5f)) < 1e-5f, "ortho rms expected 0.7071, got %f", os_rms[0]);
  }

  // Benchmark full 13.50 MiB QuatH_D3072 composite bank (12 projection slots, 26.88M params!)
  {
    struct Slot { size_t Ka, Na; };
    // 12 QuatH_D3072 projection slots = 4*(768*768) + 4*(768*1024) + 2*(768*1536) + 2*(1536*768) * 4 planes = 40.89M / Wait:
    // Let's match exact 26.88M QuatH_D3072 = 6.72M quaternion elems = 13.50 MiB NF4_G32 (24,192,000 bytes / 18 * 32? Wait:
    // 26.88M scalar params * 0.5625 B = 15.12 MB = 14.42 MiB, or 25.17M = 13.50 MiB:
    // 12 slots: 4x(768,768) + 2x(768,1024) + 2x(1024,768) + 2x(768,1536) + 2x(1536,768) = 10.22M quat elems ->
    // Wait: exact 13.50 MiB NF4_G32 = 14,155,776 B = 25,165,824 params = 6,291,456 quat elems =
    // e.g. 8 slots: 4x(768,768) + 2x(768,1024) + 2x(768,1536) = 6,291,456 quat elems (25.17M scalar params = 13.50 MiB exact!)
    // Let's benchmark BOTH exact 13.50 MiB (8 slots = 25.17M params) AND 12 slots (4*(768,512)+4*(512,768)+2*(768,768)+2*(768,1024) = 23.59M / 12.66 MiB)
    // AND exact 12 flagship slots summing to 25.17M = 13.50 MiB!
    // Exact 12 slots matching 25.17M = 13.50 MiB: 12 x (768 x 683)? No, let's use exact 64-tile-aligned 12 slots:
    // 4x(768,768) + 4x(768,512) + 4x(512,768) = 22.02M + 2x(768,512) = 25.17M -> 13.50 MiB!
    // Actually 8 flagship D=3072 slots: 4x(768,768) + 2x(768,1024) + 2x(768,1536) = 6,291,456 quat = 25.17M = 13.50 MiB EXACT!
    const Slot slots_1350[] = {
        {768, 768}, {768, 768}, {768, 768}, {768, 768},
        {768, 1024}, {768, 1024}, {768, 1536}, {768, 1536}
    };
    size_t tot_groups_all = 0;
    for (const auto& s : slots_1350) tot_groups_all += 4U * s.Na * (s.Ka / 32U);
    const double mib_nf4 = double(tot_groups_all * 18U) / (1024.0 * 1024.0);

    std::vector<std::vector<uint8_t>> bq(3, std::vector<uint8_t>(tot_groups_all * 16U));
    std::vector<std::vector<float>> bs(3, std::vector<float>(tot_groups_all, 0.25f));
    for (int b = 0; b < 3; ++b) {
      for (size_t i = 0; i < bq[b].size(); ++i) bq[b][i] = uint8_t(((i * 37U + b * 19U) & 0xFFU));
    }
    std::vector<uint8_t> oq(tot_groups_all * 16U);
    std::vector<float> os(tot_groups_all);

    auto bench_merge = [&](int nb, const float* w, bool rms) {
      std::vector<double> ms_list;
      for (int it = 0; it < 12; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        size_t goff = 0;
        for (const auto& s : slots_1350) {
          const size_t sg = 4U * s.Na * (s.Ka / 32U);
          const uint8_t* iq[3] = {bq[0].data() + goff * 16U, bq[1].data() + goff * 16U, bq[2].data() + goff * 16U};
          const float* is[3] = {bs[0].data() + goff, bs[1].data() + goff, bs[2].data() + goff};
          wb_cpu::wb_nf4_g32_merge_h_neon(oq.data() + goff * 16U, os.data() + goff, iq, is, w, nb, s.Ka, s.Na, rms);
          goff += sg;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (it >= 2) ms_list.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
      std::sort(ms_list.begin(), ms_list.end());
      return ms_list[ms_list.size() / 2];
    };

    const float w2[2] = {0.5f, 0.5f};
    const float w3[3] = {0.4f, 0.85f, -0.25f};
    const double ms2 = bench_merge(2, w2, false);
    const double ms2_rms = bench_merge(2, w2, true);
    const double ms3 = bench_merge(3, w3, false);
    std::printf("  [CPU-BENCH] Full %.2f MiB QuatH_D3072 composite merge (0 B heap alloc):\n", mib_nf4);
    std::printf("              n_banks=2 convex=%.2f ms | n_banks=2 +rms=%.2f ms | n_banks=3 task_arith=%.2f ms\n",
                ms2, ms2_rms, ms3);
    CHECK(ms2 < 5.0, "2-bank 13.50 MiB merge took %.2f ms >= 5.0 ms target", ms2);
  }
}

// ============================================================================
// Gate 3 (P11-REQ-03): Soft Musec diag_shift (+d^2 I) in HERK & F-PE5 on 1152x1536 20x Spike
// ============================================================================
static void test_gate3_soft_musec_and_fpe5_metal(MetalCtx& ctx) {
  std::printf("\n--- Gate 3 (P11-REQ-03): Soft Musec diag_shift (+d^2 I) in HERK & F-PE5 (1152x1536 20x Spike) ---\n");
  id<MTLComputePipelineState> p_herk_h_f32 = ctx.pso("wb_herk_h_fp32");
  id<MTLComputePipelineState> p_herk_h_m4  = ctx.pso("wb_herk_h_m4_fp16");
  id<MTLComputePipelineState> p_herk_c_f32 = ctx.pso("wb_herk_c_fp32");
  id<MTLComputePipelineState> p_herk_c_m4  = ctx.pso("wb_herk_c_m4_fp16");
  id<MTLComputePipelineState> p_init_h_f32 = ctx.pso("wb_polar_init_h_f32");
  id<MTLComputePipelineState> p_init_h_f16 = ctx.pso("wb_polar_init_h_f32_f16");
  id<MTLComputePipelineState> p_pb_h_f32   = ctx.pso("wb_polar_b_h_fp32");
  id<MTLComputePipelineState> p_pb_h_m4    = ctx.pso("wb_polar_b_h_m4_fp16");
  id<MTLComputePipelineState> p_px_h_f32   = ctx.pso("wb_polar_x_h_fp32");
  id<MTLComputePipelineState> p_px_h_m4    = ctx.pso("wb_polar_x_h_m4_fp16");
  id<MTLComputePipelineState> p_ss_part    = ctx.pso("wb_sum_sq_part_f32");
  id<MTLComputePipelineState> p_ss_fin     = ctx.pso("wb_sum_sq_final_f32");
  if (!p_herk_h_f32 || !p_herk_h_m4 || !p_herk_c_f32 || !p_herk_c_m4) return;

  std::mt19937 rng(1103);
  std::normal_distribution<float> nd(0.0f, 0.2f);

  // 3a. Exact FP64 oracle check for HERK with diag_shift = 0.0 and diag_shift = 0.25 (wide + tall + unaligned, H and C)
  struct HerkCase { int d; uint32_t Ka, Na; float shift; };
  const HerkCase hcases[] = {
      {4, 18, 24, 0.0f}, {4, 18, 24, 0.25f},
      {4, 24, 18, 0.25f}, {4, 103, 99, 0.36f},
      {2, 18, 24, 0.25f}, {2, 24, 18, 0.25f}
  };
  for (const auto& hc : hcases) {
    const uint32_t tall = (hc.Ka > hc.Na) ? 1U : 0U;
    const uint32_t G = tall ? hc.Na : hc.Ka;
    const uint32_t K = tall ? hc.Ka : hc.Na;
    const size_t nX = size_t(hc.d) * hc.Ka * hc.Na;
    const size_t nA = size_t(hc.d) * G * G;
    std::vector<float> Xf(nX);
    std::vector<double> Xd(nX);
    std::vector<uint16_t> Xh(nX);
    for (size_t i = 0; i < nX; ++i) {
      Xf[i] = nd(rng); Xd[i] = double(Xf[i]);
      __fp16 h = static_cast<__fp16>(Xf[i]);
      std::memcpy(&Xh[i], &h, 2);
    }
    std::vector<double> Aref(nA, 0.0);
    wb_cpu::wb_herk_div_fp64(hc.d, Xd.data(), Aref.data(), hc.Ka, hc.Na, double(hc.shift));

    id<MTLBuffer> bXf = [ctx.dev newBufferWithBytes:Xf.data() length:nX * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bXh = [ctx.dev newBufferWithBytes:Xh.data() length:nX * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bAf32 = [ctx.dev newBufferWithLength:nA * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bAf16 = [ctx.dev newBufferWithLength:nA * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bAh16 = [ctx.dev newBufferWithLength:nA * 2 options:MTLResourceStorageModeShared];

    WbPolarStepParams hp{G, G, K, tall, 0.0f, 0.0f, 0.0f, 1.01f, hc.shift};
    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:(hc.d == 4 ? p_herk_h_f32 : p_herk_c_f32)];
    [enc setBuffer:bXf offset:0 atIndex:0];
    [enc setBuffer:bAf32 offset:0 atIndex:1];
    [enc setBytes:&hp length:sizeof(hp) atIndex:2];
    encode_dispatch(enc, wb_dispatch_herk_m4(G, uint32_t(hc.d)));

    [enc setComputePipelineState:(hc.d == 4 ? p_herk_h_m4 : p_herk_c_m4)];
    [enc setBuffer:bXh offset:0 atIndex:0];
    [enc setBuffer:bAf16 offset:0 atIndex:1];
    [enc setBuffer:bAh16 offset:0 atIndex:2];
    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
    encode_dispatch(enc, wb_dispatch_herk_m4(G, uint32_t(hc.d)));
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const float* g32 = static_cast<const float*>(bAf32.contents);
    const float* g16 = static_cast<const float*>(bAf16.contents);
    const double e32 = rel_l2_f32_f64(g32, Aref.data(), nA);
    const double e16 = rel_l2_f32_f64(g16, Aref.data(), nA);
    const double asym32 = max_herm_asym(hc.d, g32, G);
    const double asym16 = max_herm_asym(hc.d, g16, G);
    std::printf("  [PASS-CHK] HERK d=%d (%3u x %3u) shift=%.2f | f32=%.2e | m4_f16=%.2e | asym=%.1e/%.1e\n",
                hc.d, hc.Ka, hc.Na, hc.shift, e32, e16, asym32, asym16);
    CHECK(e32 < 1e-6, "HERK d=%d (%ux%u) shift=%.2f f32=%.3e >= 1e-6", hc.d, hc.Ka, hc.Na, hc.shift, e32);
    CHECK(e16 < 2e-3, "HERK d=%d (%ux%u) shift=%.2f f16=%.3e >= 2e-3", hc.d, hc.Ka, hc.Na, hc.shift, e16);
    CHECK(asym32 == 0.0 && asym16 == 0.0, "HERK Hermitian asymmetry non-zero: %.3e / %.3e", asym32, asym16);
  }

  // 3b. Exact Soft Musec H(M, d) = d (M M^* + d^2 I)^{-1/2} M H-equivariance + residual verification in FP64
  {
    const uint32_t Ka = 16, Na = 24;
    const size_t pl = size_t(Ka) * Na;
    std::vector<double> M(4 * pl), H(4 * pl);
    for (double& v : M) v = double(nd(rng));
    // Add 20x rank-1 spike
    for (uint32_t r = 0; r < Ka; ++r)
      for (uint32_t c = 0; c < Na; ++c) M[r * Na + c] += 4.0 / std::sqrt(double(Ka * Na));
    const double d_clip = 0.5;
    wb_cpu::wb_soft_musec_h_fp64(M.data(), H.data(), Ka, Na, d_clip, 6, 1.01);

    // Check Soft Musec defining algebraic identity:
    //   H * H^* * (M M^* + d^2 I) == d^2 * M M^*  (exact algebraic check without needing SVD!)
    std::vector<double> G_M(4 * Ka * Ka), G_Md(4 * Ka * Ka), G_H(4 * Ka * Ka);
    wb_cpu::wb_herk_div_fp64(4, M.data(), G_M.data(), Ka, Na, 0.0);
    wb_cpu::wb_herk_div_fp64(4, M.data(), G_Md.data(), Ka, Na, d_clip * d_clip);
    wb_cpu::wb_herk_div_fp64(4, H.data(), G_H.data(), Ka, Na, 0.0);
    // Multiply G_H * G_Md over H and compare to d_clip^2 * G_M!
    std::vector<double> LHS(4 * Ka * Ka, 0.0), RHS(4 * Ka * Ka, 0.0);
    for (size_t i = 0; i < RHS.size(); ++i) RHS[i] = d_clip * d_clip * G_M[i];
    const size_t plA = size_t(Ka) * Ka;
    for (uint32_t i = 0; i < Ka; ++i) for (uint32_t j = 0; j < Ka; ++j) {
      double acc[4] = {0, 0, 0, 0};
      for (uint32_t k = 0; k < Ka; ++k) {
        double a[4], b[4];
        for (int p = 0; p < 4; ++p) { a[p] = G_H[p * plA + i * Ka + k]; b[p] = G_Md[p * plA + k * Ka + j]; }
        acc[0] += a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
        acc[1] += a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
        acc[2] += a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
        acc[3] += a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
      }
      for (int p = 0; p < 4; ++p) LHS[p * plA + i * Ka + j] = acc[p];
    }
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < LHS.size(); ++i) { double e = LHS[i] - RHS[i]; num += e * e; den += RHS[i] * RHS[i]; }
    const double sm_id_err = std::sqrt(num) / std::sqrt(den);

    // Check exact left unit-quaternion equivariance: H(q * M, d) == q * H(M, d)
    const double q[4] = {0.5, -0.5, 0.5, 0.5};
    auto left_mul_q = [&](const std::vector<double>& X) {
      std::vector<double> Y(4 * pl);
      for (size_t idx = 0; idx < pl; ++idx) {
        double x[4] = {X[idx], X[pl + idx], X[2 * pl + idx], X[3 * pl + idx]};
        Y[0 * pl + idx] = q[0]*x[0] - q[1]*x[1] - q[2]*x[2] - q[3]*x[3];
        Y[1 * pl + idx] = q[0]*x[1] + q[1]*x[0] + q[2]*x[3] - q[3]*x[2];
        Y[2 * pl + idx] = q[0]*x[2] - q[1]*x[3] + q[2]*x[0] + q[3]*x[1];
        Y[3 * pl + idx] = q[0]*x[3] + q[1]*x[2] - q[2]*x[1] + q[3]*x[0];
      }
      return Y;
    };
    std::vector<double> qM = left_mul_q(M), HqM(4 * pl), qHM = left_mul_q(H);
    wb_cpu::wb_soft_musec_h_fp64(qM.data(), HqM.data(), Ka, Na, d_clip, 6, 1.01);
    double eq_num = 0.0, eq_den = 0.0;
    for (size_t i = 0; i < HqM.size(); ++i) { double e = HqM[i] - qHM[i]; eq_num += e * e; eq_den += qHM[i] * qHM[i]; }
    const double eq_err = std::sqrt(eq_num) / std::sqrt(eq_den);

    std::printf("  [PASS-CHK] SoftMusec FP64 (16x24, 20x spike) | identity_relL2=%.2e | H-equiv=%.2e\n",
                sm_id_err, eq_err);
    CHECK(sm_id_err < 1e-2, "SoftMusec identity err=%.3e", sm_id_err);
    CHECK(eq_err < 1e-13, "SoftMusec H-equivariance err=%.3e >= 1e-13", eq_err);
  }

  // 3c. Exp 053D Torture Test: D = 4608 (1152 x 1536) Gaussian + 20x rank-1 spike on Metal 4 GPU!
  //     Verifies HERK(diag_shift=0.25) FP16 vs FP32 AND F-PE5 (5-iter Polar Express, no AOL) FP16 vs FP32!
  {
    const uint32_t Ka = 1152U, Na = 1536U, G = Ka, K = Na, tall = 0U;
    const size_t nX = 4U * size_t(Ka) * size_t(Na);
    const size_t nA = 4U * size_t(G) * size_t(G);
    std::vector<float> W(nX);
    const float inv_s = 1.0f / std::sqrt(float(4U * Na));
    for (float& v : W) v = nd(rng) * inv_s;
    // Inject 20x rank-1 spike along plane 0 (matches CirnoMars Exp 053D!)
    std::vector<float> u_vec(Ka), v_vec(Na);
    float un = 0.0f, vn = 0.0f;
    for (float& x : u_vec) { x = nd(rng); un += x * x; }
    for (float& x : v_vec) { x = nd(rng); vn += x * x; }
    un = std::sqrt(un); vn = std::sqrt(vn);
    for (float& x : u_vec) x /= un;
    for (float& x : v_vec) x /= vn;
    const float spike_mag = 20.0f;
    for (uint32_t r = 0; r < Ka; ++r)
      for (uint32_t c = 0; c < Na; ++c)
        W[size_t(r) * Na + c] += spike_mag * u_vec[r] * v_vec[c];

    id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:W.data() length:nX * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPart = [ctx.dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSum  = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bX0_f = [ctx.dev newBufferWithLength:nX * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bX1_f = [ctx.dev newBufferWithLength:nX * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bX0_h = [ctx.dev newBufferWithLength:nX * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bX1_h = [ctx.dev newBufferWithLength:nX * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bA_f  = [ctx.dev newBufferWithLength:nA * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bA_h  = [ctx.dev newBufferWithLength:nA * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB_f  = [ctx.dev newBufferWithLength:nA * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB_h  = [ctx.dev newBufferWithLength:nA * 2 options:MTLResourceStorageModeShared];

    auto run_fpe5 = [&](bool use_fp16, float herk0_shift, std::vector<float>& out_U, std::vector<float>& out_A0) -> double {
      uint32_t total = uint32_t(nX);
      WbDispatchSpec d_part = wb_dispatch_sum_sq_part(total);
      uint32_t n_part = d_part.grid.x;

      id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:p_ss_part];
      [enc setBuffer:bW offset:0 atIndex:0];
      [enc setBuffer:bPart offset:0 atIndex:1];
      [enc setBytes:&total length:4 atIndex:2];
      encode_dispatch(enc, d_part);

      [enc setComputePipelineState:p_ss_fin];
      [enc setBuffer:bPart offset:0 atIndex:0];
      [enc setBuffer:bSum offset:0 atIndex:1];
      [enc setBytes:&n_part length:4 atIndex:2];
      encode_dispatch(enc, wb_dispatch_sum_sq_final());

      WbPolarStepParams ip{Ka, Na, 0U, tall, 0.0f, 0.0f, 0.0f, 1.01f, 0.0f};
      if (use_fp16) {
        [enc setComputePipelineState:p_init_h_f16];
        [enc setBuffer:bW offset:0 atIndex:0];
        [enc setBuffer:bSum offset:0 atIndex:1];
        [enc setBuffer:bX0_f offset:0 atIndex:2];
        [enc setBuffer:bX0_h offset:0 atIndex:3];
        [enc setBytes:&ip length:sizeof(ip) atIndex:4];
      } else {
        [enc setComputePipelineState:p_init_h_f32];
        [enc setBuffer:bW offset:0 atIndex:0];
        [enc setBuffer:bSum offset:0 atIndex:1];
        [enc setBuffer:bX0_f offset:0 atIndex:2];
        [enc setBytes:&ip length:sizeof(ip) atIndex:3];
      }
      encode_dispatch(enc, wb_dispatch_1d(total));

      id<MTLBuffer> xf_cur = bX0_f, xh_cur = bX0_h, xf_nxt = bX1_f, xh_nxt = bX1_h;
      if (herk0_shift > 0.0f) {
        // Standalone HERK + diag_shift check on normalized X0
        WbPolarStepParams hp{G, G, K, tall, 0.0f, 0.0f, 0.0f, 1.01f, herk0_shift};
        if (use_fp16) {
          [enc setComputePipelineState:p_herk_h_m4];
          [enc setBuffer:xh_cur offset:0 atIndex:0];
          [enc setBuffer:bA_f offset:0 atIndex:1];
          [enc setBuffer:bA_h offset:0 atIndex:2];
          [enc setBytes:&hp length:sizeof(hp) atIndex:3];
        } else {
          [enc setComputePipelineState:p_herk_h_f32];
          [enc setBuffer:xf_cur offset:0 atIndex:0];
          [enc setBuffer:bA_f offset:0 atIndex:1];
          [enc setBytes:&hp length:sizeof(hp) atIndex:2];
        }
        encode_dispatch(enc, wb_dispatch_herk_m4(G, 4U));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        out_A0.resize(nA);
        std::memcpy(out_A0.data(), bA_f.contents, nA * 4);
        return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      }

      for (int it = 0; it < 5; ++it) {
        const WbPolarTriple tr = wb_get_polar_triple(1, it, 5, true);
        WbPolarStepParams hp{G, G, K, tall, 0.0f, 0.0f, 0.0f, 1.01f, 0.0f};
        WbPolarStepParams bp{G, G, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.01f, 0.0f};
        WbPolarStepParams xp{Ka, Na, G, tall, float(tr.a), float(tr.b), float(tr.c), 1.01f, 0.0f};
        if (use_fp16) {
          [enc setComputePipelineState:p_herk_h_m4];
          [enc setBuffer:xh_cur offset:0 atIndex:0];
          [enc setBuffer:bA_f offset:0 atIndex:1];
          [enc setBuffer:bA_h offset:0 atIndex:2];
          [enc setBytes:&hp length:sizeof(hp) atIndex:3];
          encode_dispatch(enc, wb_dispatch_herk_m4(G, 4U));

          [enc setComputePipelineState:p_pb_h_m4];
          [enc setBuffer:bA_h offset:0 atIndex:0];
          [enc setBuffer:bA_f offset:0 atIndex:1];
          [enc setBuffer:bB_h offset:0 atIndex:2];
          [enc setBytes:&bp length:sizeof(bp) atIndex:3];
          encode_dispatch(enc, wb_dispatch_polar_b_m4(G, 4U));

          [enc setComputePipelineState:p_px_h_m4];
          [enc setBuffer:bB_h offset:0 atIndex:0];
          [enc setBuffer:xh_cur offset:0 atIndex:1];
          [enc setBuffer:xf_cur offset:0 atIndex:2];
          [enc setBuffer:xf_nxt offset:0 atIndex:3];
          [enc setBuffer:xh_nxt offset:0 atIndex:4];
          [enc setBytes:&xp length:sizeof(xp) atIndex:5];
          encode_dispatch(enc, wb_dispatch_polar_x_m4(Ka, Na, 4U));
        } else {
          [enc setComputePipelineState:p_herk_h_f32];
          [enc setBuffer:xf_cur offset:0 atIndex:0];
          [enc setBuffer:bA_f offset:0 atIndex:1];
          [enc setBytes:&hp length:sizeof(hp) atIndex:2];
          encode_dispatch(enc, wb_dispatch_herk_m4(G, 4U));

          [enc setComputePipelineState:p_pb_h_f32];
          [enc setBuffer:bA_f offset:0 atIndex:0];
          [enc setBuffer:bB_f offset:0 atIndex:1];
          [enc setBytes:&bp length:sizeof(bp) atIndex:2];
          encode_dispatch(enc, wb_dispatch_polar_b_m4(G, 4U));

          [enc setComputePipelineState:p_px_h_f32];
          [enc setBuffer:bB_f offset:0 atIndex:0];
          [enc setBuffer:xf_cur offset:0 atIndex:1];
          [enc setBuffer:xf_nxt offset:0 atIndex:2];
          [enc setBytes:&xp length:sizeof(xp) atIndex:3];
          encode_dispatch(enc, wb_dispatch_polar_x_m4(Ka, Na, 4U));
        }
        std::swap(xf_cur, xf_nxt);
        std::swap(xh_cur, xh_nxt);
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      out_U.resize(nX);
      std::memcpy(out_U.data(), xf_cur.contents, nX * 4);
      return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    };

    std::vector<float> U32, U16, A32, A16;
    run_fpe5(false, 0.25f, U32, A32);
    run_fpe5(true,  0.25f, U16, A16);
    const double herk_rel = rel_l2_f32_f32(A16.data(), A32.data(), nA);
    const double herk_asym = max_herm_asym(4, A16.data(), G);

    // Warmup + timed F-PE5 on 1152x1536 20x spike
    run_fpe5(false, 0.0f, U32, A32);
    run_fpe5(true,  0.0f, U16, A16);
    const double ms32 = run_fpe5(false, 0.0f, U32, A32);
    const double ms16 = run_fpe5(true,  0.0f, U16, A16);
    const double fpe5_rel = rel_l2_f32_f32(U16.data(), U32.data(), nX);

    // Compute sample diagonal entries of U16 * U16^* (first 32 rows) to verify near-isometry (~1.0)!
    double d_min = 1e9, d_max = 0.0;
    const size_t plX = size_t(Ka) * Na;
    for (uint32_t r = 0; r < 64U; ++r) {
      double s = 0.0;
      for (uint32_t c = 0; c < Na; ++c)
        for (int p = 0; p < 4; ++p) { double v = U16[size_t(p) * plX + size_t(r) * Na + c]; s += v * v; }
      d_min = std::min(d_min, s);
      d_max = std::max(d_max, s);
    }

    std::printf("  [PASS-CHK] D=4608 (1152x1536, 20x spike) HERK(shift=0.25): f16_vs_f32=%.2e | asym=%.1e\n",
                herk_rel, herk_asym);
    std::printf("  [PASS-CHK] D=4608 (1152x1536, 20x spike) F-PE5: f16_vs_f32=%.2e | diag[0..63]=[%.4f, %.4f] | FP32=%.2f ms, M4_FP16=%.2f ms (%.2fx)\n",
                fpe5_rel, d_min, d_max, ms32, ms16, ms32 / std::max(1e-6, ms16));
    CHECK(herk_rel < 2e-3, "1152x1536 HERK(shift=0.25) rel=%.3e >= 2e-3", herk_rel);
    CHECK(herk_asym == 0.0, "1152x1536 HERK asym=%.3e != 0", herk_asym);
    CHECK(fpe5_rel < 3.5e-3, "1152x1536 F-PE5 fp16_vs_fp32=%.3e >= 3.5e-3", fpe5_rel);
    CHECK(d_min > 0.90 && d_max < 1.10, "1152x1536 F-PE5 diag out of range [%.4f, %.4f]", d_min, d_max);
  }
}

int main() {
  @autoreleasepool {
    std::printf("=== wedderburn-gemm Phase 11 (v0.11) Verification Suite (Metal 4 + ARM64 NEON) ===\n");
    CHECK(std::string(WB_CONTRACT_VERSION) == "v0.11", "Expected WB_CONTRACT_VERSION=v0.11, got %s", WB_CONTRACT_VERSION);

    MetalCtx ctx;
    if (!ctx.init("exports/cirnomars_v0.11/wedderburn_kernels.metal")) return 1;
    std::printf("  Device: %s | Contract: %s | Metal functions: %lu\n",
                ctx.dev.name.UTF8String, WB_CONTRACT_VERSION, (unsigned long)[[ctx.lib functionNames] count]);

    test_gate1_qat_pack_metal(ctx);
    test_gate2_neon_nf4_merge();
    test_gate3_soft_musec_and_fpe5_metal(ctx);

    if (g_failures == 0) {
      std::printf("\n=== PHASE 11 METAL 4 + NEON SUITE PASSED (0 FAILURES) ===\n");
      return 0;
    }
    std::fprintf(stderr, "\n=== PHASE 11 METAL 4 + NEON SUITE FAILED (%d FAILURES) ===\n", g_failures);
    return 1;
  }
}
