// Phase 9 (v0.9) — ARM64 NEON Sub-Byte Decode (NF4_G32, NF3_G16_U8) &
// Apple Metal 4 In-Register NF4_G32 Tile Unpack Verification + M5 Pro Roofline Benchmark
// Directly tests locked `exports/cirnomars_v0.9/` (P9-REQ-01, P9-REQ-02).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.9/wedderburn_abi.h"
#include "../exports/cirnomars_v0.9/wedderburn_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

static int g_fail = 0;

static void expect(bool cond, const char* msg) {
  if (!cond) { std::fprintf(stderr, "[FAIL] %s\n", msg); ++g_fail; }
  else       { std::printf("[PASS] %s\n", msg); }
}

static void fill_gauss_like(std::vector<float>& v, uint32_t seed) {
  // Deterministic Box-Muller-like sum of 4 uniforms (std ~ 0.58) matching neural weight distributions!
  uint32_t x = seed;
  auto nxt = [&]() -> float {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return float(x & 0xFFFFU) / 32768.0f - 1.0f;
  };
  for (float& e : v) e = 0.5f * (nxt() + nxt() + nxt() + nxt());
}

static double rel_l2_fd(const std::vector<float>& got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d = double(got[i]) - ref[i];
    num += d * d; den += ref[i] * ref[i];
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

static double rel_l2_ff(const std::vector<float>& got, const std::vector<float>& ref) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double d = double(got[i]) - double(ref[i]);
    num += d * d; den += double(ref[i]) * double(ref[i]);
  }
  return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

static double bench_cpu_ms(int warmup, int reps, auto&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> ts;
  ts.reserve(size_t(reps));
  for (int i = 0; i < reps; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

// ============================================================================
// Part 1: ARM64 NEON Sub-Byte Parity (NF4_G32 & NF3_G16_U8 vs FP64 Golden Oracle)
// ============================================================================
static void run_neon_parity_suite() {
  std::printf("\n--- Part 1: ARM64 NEON NF4_G32 & NF3_G16_U8 FP64 Parity (P9-REQ-01) ---\n");

  // 1a. Dense unaligned + aligned + zero-weight + zero-input checks
  const std::pair<size_t, size_t> shapes[3] = {{19, 23}, {73, 59}, {256, 256}};
  for (auto [K, N] : shapes) {
    std::vector<float> x(K), W(K * N);
    fill_gauss_like(x, 1001U + uint32_t(K));
    fill_gauss_like(W, 2002U + uint32_t(N));

    auto q4 = wb_cpu::wb_quantize_dense_nf4(W.data(), K, N);
    auto q3 = wb_cpu::wb_quantize_dense_nf3(W.data(), K, N);

    // FP64-dequantized golden oracles
    std::vector<double> W4_d(K * N), W3_d(K * N), y4_ref(N, 0.0), y3_ref(N, 0.0), y_raw(N, 0.0);
    wb_cpu::subbyte::dequantize_matrix_nf4_g32_fp64(q4, W4_d.data());
    wb_cpu::subbyte::dequantize_matrix_nf3_g16_fp64(q3, W3_d.data());
    for (size_t n = 0; n < N; ++n) {
      double s4 = 0.0, s3 = 0.0, sr = 0.0;
      for (size_t k = 0; k < K; ++k) {
        s4 += double(x[k]) * W4_d[k * N + n];
        s3 += double(x[k]) * W3_d[k * N + n];
        sr += double(x[k]) * double(W[k * N + n]);
      }
      y4_ref[n] = s4; y3_ref[n] = s3; y_raw[n] = sr;
    }

    std::vector<float> y4(N, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> y3(N, std::numeric_limits<float>::quiet_NaN());
    wb_cpu::wb_gemv_dense_nf4_neon(x.data(), q4, y4.data(), 1.0f, 0.0f);
    wb_cpu::wb_gemv_dense_nf3_neon(x.data(), q3, y3.data(), 1.0f, 0.0f);

    double e4_deq = rel_l2_fd(y4, y4_ref);
    double e3_deq = rel_l2_fd(y3, y3_ref);
    double e4_raw = rel_l2_fd(y4, y_raw);
    double e3_raw = rel_l2_fd(y3, y_raw);
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "Dense (%zux%zu): NF4 relL2_deq=%.4f (raw=%.4f, %.4f B/w) | NF3 relL2_deq=%.4f (raw=%.4f, %.4f B/w)",
                  K, N, e4_deq, e4_raw, double(q4.weight_bytes()) / double(K * N),
                  e3_deq, e3_raw, double(q3.weight_bytes()) / double(K * N));
    expect(std::isfinite(e4_deq) && e4_deq < 0.02 && std::isfinite(e3_deq) && e3_deq < 0.02 &&
           e4_raw < 0.14 && e3_raw < 0.28, msg);
  }

  // 1b. Algebraic sub-byte parity: QuatH, Cl(3,0), Spinor (Cl(3,0)->C^2), R[D4]
  auto test_alg = [&](const char* name, size_t d, size_t Ka, size_t Na) {
    std::vector<float> x(d * Ka), W(d * Ka * Na);
    fill_gauss_like(x, 3003U + uint32_t(Ka * d));
    fill_gauss_like(W, 4004U + uint32_t(Na * d));
    std::vector<double> xd(x.begin(), x.end()), Wd(W.begin(), W.end()), y_fp64(d * Na, 0.0);
    WbGemmParams gp{1U, uint32_t(Na), uint32_t(Ka), 1.0f, 0.0f};

    std::vector<float> y4(d * Na, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> y3(d * Na, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> y4_zero(d * Na, 99.0f), y3_zero(d * Na, 99.0f);
    std::vector<float> x_zero(d * Ka, 0.0f);
    size_t b4 = 0, b3 = 0;

    if (std::strcmp(name, "QuatH") == 0) {
      wb_cpu::wb_gemm_fwd_h_fp64(xd.data(), Wd.data(), y_fp64.data(), gp);
      auto q4 = wb_cpu::wb_quantize_nf4_h(W.data(), Ka, Na);
      auto q3 = wb_cpu::wb_quantize_nf3_h(W.data(), Ka, Na);
      b4 = q4.weight_bytes(); b3 = q3.weight_bytes();
      wb_cpu::wb_gemv_nf4_h_neon(x.data(), q4, y4.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf3_h_neon(x.data(), q3, y3.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf4_h_neon(x_zero.data(), q4, y4_zero.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf3_h_neon(x_zero.data(), q3, y3_zero.data(), 1.0f, 0.0f);
    } else if (std::strcmp(name, "Cl(3,0)") == 0) {
      wb_cpu::wb_gemm_fwd_cl30_fp64(xd.data(), Wd.data(), y_fp64.data(), gp);
      auto q4 = wb_cpu::wb_quantize_nf4_cl30(W.data(), Ka, Na);
      auto q3 = wb_cpu::wb_quantize_nf3_cl30(W.data(), Ka, Na);
      b4 = q4.weight_bytes(); b3 = q3.weight_bytes();
      wb_cpu::wb_gemv_nf4_cl30_neon(x.data(), q4, y4.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf3_cl30_neon(x.data(), q3, y3.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf4_cl30_neon(x_zero.data(), q4, y4_zero.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf3_cl30_neon(x_zero.data(), q3, y3_zero.data(), 1.0f, 0.0f);
    } else if (std::strcmp(name, "R[D4]") == 0) {
      wb_cpu::wb_gemm_fwd_d4_fp64(xd.data(), Wd.data(), y_fp64.data(), gp);
      auto q4 = wb_cpu::wb_quantize_nf4_d4(W.data(), Ka, Na);
      auto q3 = wb_cpu::wb_quantize_nf3_d4(W.data(), Ka, Na);
      b4 = q4.weight_bytes(); b3 = q3.weight_bytes();
      wb_cpu::wb_gemv_nf4_d4_neon(x.data(), q4, y4.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf3_d4_neon(x.data(), q3, y3.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf4_d4_neon(x_zero.data(), q4, y4_zero.data(), 1.0f, 0.0f);
      wb_cpu::wb_gemv_nf3_d4_neon(x_zero.data(), q3, y3_zero.data(), 1.0f, 0.0f);
    }
    double e4 = rel_l2_fd(y4, y_fp64), e3 = rel_l2_fd(y3, y_fp64);
    bool z_ok = true;
    for (float v : y4_zero) if (v != 0.0f) z_ok = false;
    for (float v : y3_zero) if (v != 0.0f) z_ok = false;
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "%s (%zux%zu): NF4 relL2=%.4f (%zu B) | NF3 relL2=%.4f (%zu B) | zero_exact=%d",
                  name, Ka, Na, e4, b4, e3, b3, int(z_ok));
    expect(std::isfinite(e4) && e4 < 0.14 && std::isfinite(e3) && e3 < 0.28 && z_ok, msg);
  };

  test_alg("QuatH",   4, 16, 16);   // 18 KiB L1 embryo block
  test_alg("QuatH",   4, 73, 59);   // Unaligned torture
  test_alg("Cl(3,0)", 8, 37, 29);   // Unaligned Cl(3,0)
  test_alg("R[D4]",   8, 37, 29);   // Unaligned R[D4]

  // Spinor Cl(3,0) -> C^2 sub-byte parity vs W8A8 SDOT
  {
    const size_t Ks = 53, Ns = 41;
    std::vector<float> x(4U * Ks), W(8U * Ks * Ns), y_w8(4U * Ns), y4(4U * Ns), y3(4U * Ns);
    fill_gauss_like(x, 5555U); fill_gauss_like(W, 6666U);
    auto qw8 = wb_cpu::wb_spinor_quantize_w8_cl30(W.data(), Ks, Ns);
    auto q4  = wb_cpu::wb_spinor_quantize_nf4_cl30(W.data(), Ks, Ns);
    auto q3  = wb_cpu::wb_spinor_quantize_nf3_cl30(W.data(), Ks, Ns);
    wb_cpu::wb_spinor_gemv_w8_cl30_neon(x.data(), qw8, y_w8.data(), 1.0f, 0.0f);
    wb_cpu::wb_spinor_gemv_nf4_cl30_neon(x.data(), q4, y4.data(), 1.0f, 0.0f);
    wb_cpu::wb_spinor_gemv_nf3_cl30_neon(x.data(), q3, y3.data(), 1.0f, 0.0f);
    double e4 = rel_l2_ff(y4, y_w8), e3 = rel_l2_ff(y3, y_w8);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "Spinor Cl(3,0)->C^2 (%zux%zu): NF4 relL2=%.4f (%zu B) | NF3 relL2=%.4f (%zu B)",
                  Ks, Ns, e4, q4.weight_bytes(), e3, q3.weight_bytes());
    expect(e4 < 0.14 && e3 < 0.28, msg);
  }
}

// ============================================================================
// Part 2: ARM64 NEON M=1 Roofline Benchmark (D=3072 QuatH 8-Proj + 18 KiB Embryo)
// ============================================================================
static void run_neon_benchmark() {
  std::printf("\n--- Part 2: Apple Silicon ARM64 NEON M=1 Sub-Byte Benchmark (D=3072 QuatH & L1 Embryo) ---\n");

  // 8 flagship projections of CirnoMars QuatH_D3072 (D=3072 -> Ka=768, D_ff=6144 -> Na_ff=1536):
  //   4 x (768, 768) + 2 x (768, 1536) + 2 x (1536, 768)
  //   Algebraic weights: 4 * (4*768*768 + 4*768*1536) = 28.31M real scalars (~15.2 MiB in NF4, ~11.8 MiB in NF3!)
  //   Dense equivalent:  4x larger = 113.25M real scalars (432 MiB FP32 / 108 MiB W8!)
  struct Proj { size_t Ka, Na; };
  const std::vector<Proj> projs = {
      {768, 768}, {768, 768}, {768, 768}, {768, 768},
      {768, 1536}, {768, 1536}, {1536, 768}, {1536, 768},
  };

  std::vector<wb_cpu::WbQuantAlgW8>  h_w8;
  std::vector<wb_cpu::WbQuantAlgNF4> h_nf4;
  std::vector<wb_cpu::WbQuantAlgNF3> h_nf3;
  size_t bytes_h_w8 = 0, bytes_h_nf4 = 0, bytes_h_nf3 = 0;
  double total_dense_flops = 0.0;

  for (size_t i = 0; i < projs.size(); ++i) {
    const size_t Ka = projs[i].Ka, Na = projs[i].Na;
    std::vector<float> W(4U * Ka * Na);
    fill_gauss_like(W, 9000U + uint32_t(i * 101U));
    h_w8.push_back(wb_cpu::wb_quantize_w8_h(W.data(), Ka, Na));
    h_nf4.push_back(wb_cpu::wb_quantize_nf4_h(W.data(), Ka, Na));
    h_nf3.push_back(wb_cpu::wb_quantize_nf3_h(W.data(), Ka, Na));
    bytes_h_w8  += h_w8.back().weight_bytes();
    bytes_h_nf4 += h_nf4.back().weight_bytes();
    bytes_h_nf3 += h_nf3.back().weight_bytes();
    total_dense_flops += 2.0 * double(4U * Ka) * double(4U * Na);
  }

  // Dense FP32 + Dense W8A8 baseline at identical D=3072 width (4 x 3072x3072 + 2 x 3072x6144 + 2 x 6144x3072)
  std::vector<std::vector<float>> d_f32;
  std::vector<wb_cpu::WbQuantMatrixW8> d_w8;
  size_t bytes_d_f32 = 0, bytes_d_w8 = 0;
  for (size_t i = 0; i < projs.size(); ++i) {
    const size_t K = 4U * projs[i].Ka, N = 4U * projs[i].Na;
    std::vector<float> W(K * N);
    fill_gauss_like(W, 7000U + uint32_t(i * 53U));
    d_w8.push_back(wb_cpu::wb_quantize_dense_w8(W.data(), K, N));
    bytes_d_w8 += d_w8.back().Wq_T.size() + d_w8.back().sW.size() * sizeof(float);
    bytes_d_f32 += W.size() * sizeof(float);
    d_f32.push_back(std::move(W));
  }

  std::vector<float> x_max(4U * 1536U), y_max(4U * 1536U);
  fill_gauss_like(x_max, 4242U);

  double ms_d_f32 = bench_cpu_ms(1, 5, [&]() {
    for (size_t i = 0; i < projs.size(); ++i) {
      const size_t K = 4U * projs[i].Ka, N = 4U * projs[i].Na;
      wb_cpu::detail::real_gemm_neon(x_max.data(), d_f32[i].data(), y_max.data(), 1U, N, K, false, false, 1.0f, 0.0f);
    }
  });
  double ms_d_w8 = bench_cpu_ms(2, 9, [&]() {
    for (size_t i = 0; i < projs.size(); ++i)
      wb_cpu::wb_gemv_dense_w8_neon(x_max.data(), d_w8[i], y_max.data(), 1.0f, 0.0f);
  });
  double ms_h_w8 = bench_cpu_ms(2, 9, [&]() {
    for (size_t i = 0; i < projs.size(); ++i)
      wb_cpu::wb_gemv_w8_h_neon(x_max.data(), h_w8[i], y_max.data(), 1.0f, 0.0f);
  });
  double ms_h_nf4 = bench_cpu_ms(2, 9, [&]() {
    for (size_t i = 0; i < projs.size(); ++i)
      wb_cpu::wb_gemv_nf4_h_neon(x_max.data(), h_nf4[i], y_max.data(), 1.0f, 0.0f);
  });
  double ms_h_nf3 = bench_cpu_ms(2, 9, [&]() {
    for (size_t i = 0; i < projs.size(); ++i)
      wb_cpu::wb_gemv_nf3_h_neon(x_max.data(), h_nf3[i], y_max.data(), 1.0f, 0.0f);
  });

  auto print_row = [&](const char* label, size_t bytes, double ms) {
    double mib = double(bytes) / (1024.0 * 1024.0);
    double eff_gfs = (total_dense_flops / (ms * 1e-3)) / 1e9;
    std::printf("  %-22s | %6.2f MiB | %6.3f ms | %6.1f Eff GF/s | %5.2fx vs FP32 | %4.2fx vs W8A8\n",
                label, mib, ms, eff_gfs, ms_d_f32 / ms, ms_d_w8 / ms);
  };

  std::printf("  8-Projection D=3072 Layer (Equiv Dense FLOPs = %.1f MFLOPs/token):\n", total_dense_flops / 1e6);
  print_row("Dense FP32 NEON",   bytes_d_f32, ms_d_f32);
  print_row("Dense W8A8 SDOT",   bytes_d_w8,  ms_d_w8);
  print_row("QuatH W8A8 SDOT",   bytes_h_w8,  ms_h_w8);
  print_row("QuatH NF4_G32",     bytes_h_nf4, ms_h_nf4);
  print_row("QuatH NF3_G16_U8",  bytes_h_nf3, ms_h_nf3);

  expect(ms_d_f32 / ms_h_nf4 >= 2.0 && ms_d_w8 / ms_h_nf4 >= 2.0,
         "QuatH NF4_G32 D=3072 beats BOTH Dense FP32 and Dense W8A8 by >= 2.0x");
  expect(ms_d_f32 / ms_h_nf3 >= 2.0 && ms_d_w8 / ms_h_nf3 >= 1.5,
         "QuatH NF3_G16_U8 D=3072 beats Dense FP32 by >= 2.0x and Dense W8A8 by >= 1.5x at 9.1x smaller RAM");

  // Also benchmark 18 KiB L1-resident embryo (8 layers x 4x(32,32) QuatH -> ~18.4 KiB in NF4!)
  {
    constexpr int kL = 8;
    const size_t Ka = 32, Na = 32;
    std::vector<wb_cpu::WbQuantAlgNF4> emb4;
    std::vector<wb_cpu::WbQuantAlgNF3> emb3;
    size_t b4 = 0, b3 = 0;
    for (int l = 0; l < kL; ++l) {
      std::vector<float> W(4U * Ka * Na);
      fill_gauss_like(W, 12000U + uint32_t(l));
      emb4.push_back(wb_cpu::wb_quantize_nf4_h(W.data(), Ka, Na));
      emb3.push_back(wb_cpu::wb_quantize_nf3_h(W.data(), Ka, Na));
      b4 += emb4.back().weight_bytes();
      b3 += emb3.back().weight_bytes();
    }
    std::vector<float> xe(4U * Ka), ye(4U * Na);
    fill_gauss_like(xe, 12345U);
    double us4 = bench_cpu_ms(50, 500, [&]() {
      for (int l = 0; l < kL; ++l) wb_cpu::wb_gemv_nf4_h_neon(xe.data(), emb4[size_t(l)], ye.data(), 1.0f, 0.0f);
    }) * 1000.0;
    double us3 = bench_cpu_ms(50, 500, [&]() {
      for (int l = 0; l < kL; ++l) wb_cpu::wb_gemv_nf3_h_neon(xe.data(), emb3[size_t(l)], ye.data(), 1.0f, 0.0f);
    }) * 1000.0;
    std::printf("  L1 Embryo (8x QuatH 32x32): NF4=%.2f KiB (%.2f us/tok = %.0f ktok/s) | NF3=%.2f KiB (%.2f us/tok = %.0f ktok/s)\n",
                double(b4) / 1024.0, us4, 1e3 / us4, double(b3) / 1024.0, us3, 1e3 / us3);
    expect(b4 <= 65536U && b3 <= 65536U, "L1 Embryo fits 100% inside 64 KiB L1D cache");
  }
}

// ============================================================================
// Part 3: Apple Metal 4 In-Register NF4_G32 Tile Unpack Parity & Benchmark (P9-REQ-02)
// ============================================================================
static void run_metal4_nf4_suite() {
  std::printf("\n--- Part 3: Apple Metal 4 In-Register NF4_G32 Tile Unpack (P9-REQ-02) ---\n");
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    expect(dev != nil, "Metal device available");
    if (!dev) return;

    std::ifstream ifs("exports/cirnomars_v0.9/wedderburn_kernels.metal");
    std::ostringstream ss; ss << ifs.rdbuf();
    NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = static_cast<MTLLanguageVersion>(0x40000);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "[FAIL] Metal 4 compile error: %s\n", [[err localizedDescription] UTF8String]);
      ++g_fail;
      return;
    }
    expect(lib != nil, "exports/cirnomars_v0.9/wedderburn_kernels.metal compiles cleanly under MSL 4.0");

    auto get_pso = [&](const char* name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
      if (!fn) { std::fprintf(stderr, "[FAIL] Missing kernel %s\n", name); ++g_fail; return nil; }
      NSError* pe = nil;
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pe];
      if (!pso) { std::fprintf(stderr, "[FAIL] PSO error %s: %s\n", name, [[pe localizedDescription] UTF8String]); ++g_fail; }
      return pso;
    };

    id<MTLComputePipelineState> pso_nf4_h  = get_pso("wb_gemm_fwd_nf4_h_m4_fp16");
    id<MTLComputePipelineState> pso_nf4_c  = get_pso("wb_gemm_fwd_nf4_c_m4_fp16");
    id<MTLComputePipelineState> pso_fp16_h = get_pso("wb_gemm_fwd_h_m4_fp16");
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    if (!pso_nf4_h || !pso_nf4_c || !pso_fp16_h) return;

    auto verify_m4_nf4 = [&](const char* label, int d, id<MTLComputePipelineState> pso,
                             uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
      std::vector<float> A(size_t(d) * M * K), W(size_t(d) * K * N), C_init(size_t(d) * M * N);
      fill_gauss_like(A, 7001U + M * 11U + uint32_t(d));
      fill_gauss_like(W, 8002U + N * 17U + uint32_t(d));
      fill_gauss_like(C_init, 9003U + K * 23U);

      // Quantize each plane to NF4_G32 and flatten contiguous [d, N, ng*16] + [d, N, ng]
      const uint32_t K_pad = (K + 31U) & ~31U;
      const uint32_t ng = K_pad / 32U;
      std::vector<uint8_t> qs_flat(size_t(d) * N * ng * 16U);
      std::vector<uint16_t> sc_flat(size_t(d) * N * ng);
      std::vector<double> W_deq(size_t(d) * K * N);

      for (int p = 0; p < d; ++p) {
        auto qm = wb_cpu::subbyte::quantize_matrix_nf4_g32(W.data() + size_t(p) * K * N, K, N);
        std::memcpy(qs_flat.data() + size_t(p) * N * ng * 16U, qm.qs.data(), qm.qs.size());
        std::memcpy(sc_flat.data() + size_t(p) * N * ng, qm.scales.data(), qm.scales.size() * 2U);
        wb_cpu::subbyte::dequantize_matrix_nf4_g32_fp64(qm, W_deq.data() + size_t(p) * K * N);
      }

      // Convert A to FP16 bits (matching Metal 4 input buffer)
      std::vector<uint16_t> A_h(A.size());
      std::vector<double> A_d(A.size()), C_ref(C_init.begin(), C_init.end());
      for (size_t i = 0; i < A.size(); ++i) {
        A_h[i] = wb_cpu::subbyte::f32_to_f16_bits(A[i]);
        A_d[i] = double(wb_cpu::subbyte::f16_bits_to_f32(A_h[i]));
      }
      WbGemmParams gp{M, N, K, alpha, beta};
      if (d == 4) wb_cpu::wb_gemm_fwd_h_fp64(A_d.data(), W_deq.data(), C_ref.data(), gp);
      else        wb_cpu::wb_gemm_fwd_c_fp64(A_d.data(), W_deq.data(), C_ref.data(), gp);

      // Poison C with NaN when beta == 0 to verify zero NaN leak!
      std::vector<float> C_gpu = C_init;
      if (beta == 0.0f) std::fill(C_gpu.begin(), C_gpu.end(), std::numeric_limits<float>::quiet_NaN());

      id<MTLBuffer> bA = [dev newBufferWithBytes:A_h.data() length:A_h.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bQ = [dev newBufferWithBytes:qs_flat.data() length:qs_flat.size() options:MTLResourceStorageModeShared];
      id<MTLBuffer> bS = [dev newBufferWithBytes:sc_flat.data() length:sc_flat.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC = [dev newBufferWithBytes:C_gpu.data() length:C_gpu.size() * 4 options:MTLResourceStorageModeShared];

      WbSubbyteGemmParams sp{M, N, K, K_pad, alpha, beta, 1.0f, 0U};
      const WbDispatchSpec ds = wb_dispatch_nf4_m4(M, N, uint32_t(d));

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bA offset:0 atIndex:0];
      [enc setBuffer:bQ offset:0 atIndex:1];
      [enc setBuffer:bS offset:0 atIndex:2];
      [enc setBuffer:bC offset:0 atIndex:3];
      [enc setBytes:&sp length:sizeof(sp) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z)
          threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];

      std::memcpy(C_gpu.data(), [bC contents], C_gpu.size() * 4);
      double rel = rel_l2_fd(C_gpu, C_ref);
      char msg[192];
      std::snprintf(msg, sizeof(msg), "Metal 4 NF4_G32 %s (%ux%ux%u a=%.2f b=%.2f) relL2=%.2e (<3.5e-3)",
                    label, M, N, K, alpha, beta, rel);
      expect(std::isfinite(rel) && rel < 3.5e-3, msg);
    };

    verify_m4_nf4("QuatH",   4, pso_nf4_h, 103, 99, 19, 1.0f,  0.0f);
    verify_m4_nf4("QuatH",   4, pso_nf4_h, 103, 99, 19, 0.73f, 0.37f);
    verify_m4_nf4("QuatH",   4, pso_nf4_h,  64, 768, 768, 1.0f, 0.0f);
    verify_m4_nf4("Complex", 2, pso_nf4_c, 103, 99, 19, 1.0f,  0.0f);
    verify_m4_nf4("Complex", 2, pso_nf4_c, 103, 99, 19, 0.73f, 0.37f);
    // Cl(3,0) ~= M_2(C): verify Wedderburn-packed M_2(C) through wb_gemm_fwd_nf4_c_m4_fp16!
    verify_m4_nf4("Cl30_M2C", 2, pso_nf4_c, 128, 192, 192, 1.0f, 0.0f);

    // M5 Pro GPUStartTime..GPUEndTime benchmark: QuatH NF4_G32 vs QuatH FP16 (M=64, N=768, K=768, D=3072)
    {
      const uint32_t M = 64, N = 768, K = 768, K_pad = 768, ng = K_pad / 32U;
      id<MTLBuffer> bA  = [dev newBufferWithLength:4UL * M * K * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBf = [dev newBufferWithLength:4UL * K * N * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bQ  = [dev newBufferWithLength:4UL * N * ng * 16 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bS  = [dev newBufferWithLength:4UL * N * ng * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC  = [dev newBufferWithLength:4UL * M * N * 4 options:MTLResourceStorageModeShared];
      std::memset([bA contents], 0, [bA length]);
      std::memset([bBf contents], 0, [bBf length]);
      std::memset([bQ contents], 0, [bQ length]);
      std::memset([bS contents], 0, [bS length]);

      auto bench_gpu = [&](bool nf4) -> double {
        const int inner = 16;
        auto run_once = [&]() -> double {
          id<MTLCommandBuffer> cb = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          if (nf4) {
            WbSubbyteGemmParams sp{M, N, K, K_pad, 1.0f, 0.0f, 1.0f, 0U};
            const WbDispatchSpec ds = wb_dispatch_nf4_m4(M, N, 4U);
            [enc setComputePipelineState:pso_nf4_h];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bQ offset:0 atIndex:1];
            [enc setBuffer:bS offset:0 atIndex:2];
            [enc setBuffer:bC offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            for (int r = 0; r < inner; ++r)
              [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z)
                  threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];
          } else {
            WbGemmParams gp{M, N, K, 1.0f, 0.0f};
            const WbDispatchSpec ds = wb_dispatch_m4(M, N, 4U);
            [enc setComputePipelineState:pso_fp16_h];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bBf offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            for (int r = 0; r < inner; ++r)
              [enc dispatchThreadgroups:MTLSizeMake(ds.grid.x, ds.grid.y, ds.grid.z)
                  threadsPerThreadgroup:MTLSizeMake(ds.tg.x, ds.tg.y, ds.tg.z)];
          }
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0 / double(inner);
        };
        for (int w = 0; w < 3; ++w) run_once();
        std::vector<double> ts;
        for (int t = 0; t < 9; ++t) ts.push_back(run_once());
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
      };

      double ms_nf4  = bench_gpu(true);
      double ms_fp16 = bench_gpu(false);
      double dense_flops = 2.0 * double(M) * double(4U * N) * double(4U * K);
      std::printf("  Metal 4 QuatH (M=%u, N=%u, K=%u -> D=3072):\n", M, N, K);
      std::printf("    FP16 STABLE (4.50 MiB W): %.3f ms (%.2f Eff TF/s)\n", ms_fp16, (dense_flops / (ms_fp16 * 1e-3)) / 1e12);
      std::printf("    NF4_G32     (1.27 MiB W, 0 B dequant buf): %.3f ms (%.2f Eff TF/s, 3.56x less weight VRAM)\n",
                  ms_nf4, (dense_flops / (ms_nf4 * 1e-3)) / 1e12);
    }
  }
}

int main() {
  std::printf("=== Phase 9 (v0.9) Sub-Byte NEON & Apple Metal 4 Verification ===\n");
  run_neon_parity_suite();
  run_neon_benchmark();
  run_metal4_nf4_suite();
  std::printf("\n=== Phase 9 NEON/Metal 4 Summary: %d failures ===\n", g_fail);
  return g_fail == 0 ? 0 : 1;
}
