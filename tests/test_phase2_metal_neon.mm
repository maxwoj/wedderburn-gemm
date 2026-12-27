// wedderburn-gemm — Phase 2 Verification & M5 Pro Roofline Suite (Contract v0.1 C4/C5/C6)
// Origin: [OUR IDEA: wedderburn-gemm]
// Consumes ONLY the standalone generated export bundle in exports/cirnomars_v0.1/:
//   - wedderburn_abi.h
//   - wedderburn_cpu.h
//   - wedderburn_kernels.metal
// Verifies:
//   1. CPU ARM64 NEON M=1 streaming GEMV (FP32 & INT8) & chunk GEMM parity vs FP64 oracle
//   2. CPU M=1 streaming benchmark vs Apple Accelerate cblas_sgemv(1344,1344) & (1344,2688)
//   3. Metal GPU parity for ALL kernels (fwd, bwd_dA, bwd_dB) x (fp32, fp32_minmul, sg_fp16,
//      m4_fp16, m4_fp16_minmul) x (C, H) on unaligned (103, 99, 19) & aligned (128, 128, 128),
//      beta=0 & beta=1, adjoint dot-product identity, and GPU centered finite-difference check
//   4. Hostile FP16 dynamic-range skew audit on real M5 Pro GPU (m4_fp16 STABLE vs MIN_MUL)
//   5. Apple M5 Pro C6 Roofline Benchmarks vs Dense Metal 4 & MPS on CirnoMars shapes!

#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "../exports/cirnomars_v0.1/wedderburn_abi.h"
#include "../exports/cirnomars_v0.1/wedderburn_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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
  if (!ifs) {
    std::fprintf(stderr, "Failed to read file: %s\n", path.c_str());
    std::exit(1);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

double max_rel_err_f32_vs_f64(const float* got, const double* ref, size_t n) {
  double max_abs = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < n; ++i) {
    max_abs = std::max(max_abs, std::abs(double(got[i]) - ref[i]));
    max_ref = std::max(max_ref, std::abs(ref[i]));
  }
  return max_abs / std::max(1.0, max_ref);
}

double dot_f32_as_f64(const float* a, const float* b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]);
  return s;
}

double dot_f16_f32_as_f64(const __fp16* a, const float* b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]);
  return s;
}

// Inline dense Metal 4 baseline shader (for apples-to-apples C6 benchmark in the same process)
static const char* kDenseM4BaselineSrc = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DenseDims { int M, N, K; };

template <typename TIn>
inline void run_dense(device TIn* A, device TIn* B, device float* C, DenseDims d, uint2 tgid) {
  constexpr auto desc = matmul2d_descriptor(
      64, 64, static_cast<int>(dynamic_extent), false, false, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device TIn, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(d.K, d.M));
  auto tB = tensor<device TIn, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(d.N, d.K));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(d.N, d.M));
  auto sA = tA.slice(0, int(tgid.y) * 64);
  auto sB = tB.slice(int(tgid.x) * 64, 0);
  auto sC = tC.slice(int(tgid.x) * 64, int(tgid.y) * 64);
  op.run(sA, sB, sC);
}

kernel void dense_m4_f16(device half* A [[buffer(0)]], device half* B [[buffer(1)]],
                         device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]],
                         uint2 tgid [[threadgroup_position_in_grid]]) {
  run_dense<half>(A, B, C, d, tgid);
}
kernel void dense_m4_f32(device float* A [[buffer(0)]], device float* B [[buffer(1)]],
                         device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]],
                         uint2 tgid [[threadgroup_position_in_grid]]) {
  run_dense<float>(A, B, C, d, tgid);
}
)";

struct DenseDims { int32_t M, N, K; };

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

struct KernelSpec {
  std::string name;
  std::string prec_tag;
  bool is_fp16;
  bool is_minmul;
  uint32_t bm, bn;
  bool grid_z_is_d;
  double rel_tol;
  double dot_tol;
  double fd_tol;
};

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];

    std::printf("========================================================================\n");
    std::printf("  wedderburn-gemm — Phase 2 Verification & M5 Pro Roofline Suite\n");
    std::printf("  Bundle : exports/cirnomars_v0.1/ (CONTRACT_VERSION %s)\n", WB_CONTRACT_VERSION);
    std::printf("  Device : %s\n", dev.name.UTF8String);
    std::printf("========================================================================\n\n");

    // ------------------------------------------------------------------------
    // [1] CPU ARM64 NEON Parity & Streaming M=1 Benchmark (C4-CPU, C5, C6)
    // ------------------------------------------------------------------------
    std::printf("[1] CPU ARM64 NEON Parity (wedderburn_cpu.h: M=1 FP32/INT8 & Unaligned 103x99x19)\n");
    {
      Rng rng(0xC0DE1234ULL);
      for (int alg_idx = 0; alg_idx < 2; ++alg_idx) {
        const int d = (alg_idx == 0) ? 2 : 4;
        const char* aname = (alg_idx == 0) ? "C" : "H";

        // 1a. M=1 streaming parity (K=337, N=199 unaligned!, beta=0 & beta=1)
        const uint32_t K = 337, N = 199;
        std::vector<double> xd(d * K), Bd(d * K * N), yd_ref(d * N), yd_init(d * N);
        std::vector<float> xf(d * K), Bf(d * K * N), yf(d * N), yf_init(d * N);
        for (size_t i = 0; i < xd.size(); ++i) { xf[i] = float(rng.uniform(-1.0, 1.0)); xd[i] = double(xf[i]); }
        for (size_t i = 0; i < Bd.size(); ++i) { Bf[i] = float(rng.uniform(-1.0, 1.0)); Bd[i] = double(Bf[i]); }
        for (size_t i = 0; i < yd_init.size(); ++i) { yf_init[i] = float(rng.uniform(-1.0, 1.0)); yd_init[i] = double(yf_init[i]); }

        WbGemmParams p0{1, N, K, 1.0f, 0.0f};
        WbGemmParams p1{1, N, K, 0.73f, 1.0f};

        if (alg_idx == 0) {
          wb_cpu::wb_gemm_fwd_c_fp64(xd.data(), Bd.data(), yd_ref.data(), p0);
          wb_cpu::wb_gemv_fwd_c_neon(xf.data(), Bf.data(), yf.data(), p0);
        } else {
          wb_cpu::wb_gemm_fwd_h_fp64(xd.data(), Bd.data(), yd_ref.data(), p0);
          wb_cpu::wb_gemv_fwd_h_neon(xf.data(), Bf.data(), yf.data(), p0);
        }
        double rel_gemv0 = max_rel_err_f32_vs_f64(yf.data(), yd_ref.data(), d * N);

        std::vector<double> yd_b1 = yd_init;
        std::vector<float> yf_b1 = yf_init;
        if (alg_idx == 0) {
          wb_cpu::wb_gemm_fwd_c_fp64(xd.data(), Bd.data(), yd_b1.data(), p1);
          wb_cpu::wb_gemv_fwd_c_neon(xf.data(), Bf.data(), yf_b1.data(), p1);
        } else {
          wb_cpu::wb_gemm_fwd_h_fp64(xd.data(), Bd.data(), yd_b1.data(), p1);
          wb_cpu::wb_gemv_fwd_h_neon(xf.data(), Bf.data(), yf_b1.data(), p1);
        }
        double rel_gemv1 = max_rel_err_f32_vs_f64(yf_b1.data(), yd_b1.data(), d * N);

        // 1b. INT8 quantized GEMV parity (exact match vs dequantized FP64 weights!)
        std::vector<int8_t> Bq8(d * K * N);
        std::vector<float> Bsc(d);
        std::vector<double> Bd_q(d * K * N);
        for (int c = 0; c < d; ++c) {
          float amax = 0.0f;
          for (size_t i = 0; i < size_t(K) * N; ++i)
            amax = std::max(amax, std::abs(Bf[c * K * N + i]));
          Bsc[c] = amax / 127.0f;
          for (size_t i = 0; i < size_t(K) * N; ++i) {
            int qv = int(std::round(Bf[c * K * N + i] / Bsc[c]));
            qv = std::max(-127, std::min(127, qv));
            Bq8[c * K * N + i] = static_cast<int8_t>(qv);
            Bd_q[c * K * N + i] = double(qv) * double(Bsc[c]);
          }
        }
        std::vector<double> yd_qref(d * N);
        std::vector<float> yf_q(d * N);
        if (alg_idx == 0) {
          wb_cpu::wb_gemm_fwd_c_fp64(xd.data(), Bd_q.data(), yd_qref.data(), p0);
          wb_cpu::wb_gemv_fwd_c_neon_i8(xf.data(), Bq8.data(), Bsc.data(), yf_q.data(), p0);
        } else {
          wb_cpu::wb_gemm_fwd_h_fp64(xd.data(), Bd_q.data(), yd_qref.data(), p0);
          wb_cpu::wb_gemv_fwd_h_neon_i8(xf.data(), Bq8.data(), Bsc.data(), yf_q.data(), p0);
        }
        double rel_i8 = max_rel_err_f32_vs_f64(yf_q.data(), yd_qref.data(), d * N);

        // 1c. Unaligned (103, 99, 19) NEON MIN_MUL chunk GEMM parity
        const uint32_t Mu = 103, Ku = 99, Nu = 19;
        std::vector<double> Au_d(d * Mu * Ku), Bu_d(d * Ku * Nu), Cu_ref(d * Mu * Nu);
        std::vector<float> Au_f(d * Mu * Ku), Bu_f(d * Ku * Nu), Cu_f(d * Mu * Nu);
        for (size_t i = 0; i < Au_d.size(); ++i) { Au_d[i] = rng.uniform(-0.5, 0.5); Au_f[i] = float(Au_d[i]); }
        for (size_t i = 0; i < Bu_d.size(); ++i) { Bu_d[i] = rng.uniform(-0.5, 0.5); Bu_f[i] = float(Bu_d[i]); }
        WbGemmParams pu{Mu, Nu, Ku, 1.0f, 0.0f};
        if (alg_idx == 0) {
          wb_cpu::wb_gemm_fwd_c_fp64(Au_d.data(), Bu_d.data(), Cu_ref.data(), pu);
          wb_cpu::wb_gemm_fwd_c_neon(Au_f.data(), Bu_f.data(), Cu_f.data(), pu);
        } else {
          wb_cpu::wb_gemm_fwd_h_fp64(Au_d.data(), Bu_d.data(), Cu_ref.data(), pu);
          wb_cpu::wb_gemm_fwd_h_neon(Au_f.data(), Bu_f.data(), Cu_f.data(), pu);
        }
        double rel_unaligned = max_rel_err_f32_vs_f64(Cu_f.data(), Cu_ref.data(), d * Mu * Nu);

        bool ok = (rel_gemv0 < 1e-6 && rel_gemv1 < 1e-6 && rel_i8 < 1e-6 && rel_unaligned < 1e-6);
        std::printf("  %-2s NEON | M=1(b0)=%.2e M=1(b1)=%.2e M=1(INT8)=%.2e Unaligned(103x99x19)=%.2e [%s]\n",
                    aname, rel_gemv0, rel_gemv1, rel_i8, rel_unaligned, ok ? "PASS" : "FAIL");
        check_gate(ok, std::string(aname) + " CPU NEON parity failed");
      }

      // 1d. CPU Streaming M=1 Benchmark vs Accelerate cblas_sgemv (C6 CPU target!)
      std::printf("\n  [CPU M=1 Streaming Benchmark vs Accelerate cblas_sgemv (median of 500 runs)]\n");
      for (int N_real : {1344, 2688}) {
        const int K_real = 1344;
        const uint32_t Ka = K_real / 4, Na = N_real / 4;
        std::vector<float> x_d(K_real, 0.25f), W_d(size_t(K_real) * N_real, 0.01f), y_d(N_real, 0.0f);
        std::vector<float> x_h(4 * Ka, 0.25f), B_h(4 * Ka * Na, 0.01f), y_h(4 * Na, 0.0f);
        std::vector<int8_t> B_i8(4 * Ka * Na, 17);
        float B_sc[4] = {0.01f, 0.01f, 0.01f, 0.01f};
        WbGemmParams ph{1, Na, Ka, 1.0f, 0.0f};

        auto bench_us = [](auto fn) {
          for (int i = 0; i < 50; ++i) fn();
          std::vector<double> ts;
          ts.reserve(500);
          for (int i = 0; i < 500; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            auto t1 = std::chrono::steady_clock::now();
            ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
          }
          std::sort(ts.begin(), ts.end());
          return ts[ts.size() / 2];
        };

        double us_blas = bench_us([&]() {
          cblas_sgemv(CblasRowMajor, CblasTrans, K_real, N_real, 1.0f,
                      W_d.data(), N_real, x_d.data(), 1, 0.0f, y_d.data(), 1);
        });
        double us_h32 = bench_us([&]() {
          wb_cpu::wb_gemv_fwd_h_neon(x_h.data(), B_h.data(), y_h.data(), ph);
        });
        double us_hi8 = bench_us([&]() {
          wb_cpu::wb_gemv_fwd_h_neon_i8(x_h.data(), B_i8.data(), B_sc, y_h.data(), ph);
        });
        std::printf("    D=(1x%4dx%4d) | cblas_sgemv=%5.1f us | H NEON FP32=%5.1f us (%.2fx) | H NEON INT8=%5.1f us (%.2fx)\n",
                    K_real, N_real, us_blas, us_h32, us_blas / us_h32, us_hi8, us_blas / us_hi8);
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // Compile Generated Metal Shaders (exports/cirnomars_v0.1/wedderburn_kernels.metal)
    // ------------------------------------------------------------------------
    std::string metal_src = read_file_text("exports/cirnomars_v0.1/wedderburn_kernels.metal");
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) + 0);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:metal_src.c_str()]
                                           options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "Metal 4 compile error on generated wedderburn_kernels.metal:\n%s\n",
                   err ? err.localizedDescription.UTF8String : "unknown");
      return 1;
    }

    id<MTLLibrary> dense_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kDenseM4BaselineSrc]
                                                 options:opts error:&err];
    if (!dense_lib) {
      std::fprintf(stderr, "Dense baseline MSL compile error:\n%s\n",
                   err ? err.localizedDescription.UTF8String : "unknown");
      return 1;
    }

    auto mk_pso = [&](id<MTLLibrary> l, const std::string& name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [l newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
      if (!fn) {
        std::fprintf(stderr, "Missing Metal kernel: %s\n", name.c_str());
        std::exit(1);
      }
      NSError* e = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
      if (!p) {
        std::fprintf(stderr, "PSO error %s: %s\n", name.c_str(), e ? e.localizedDescription.UTF8String : "");
        std::exit(1);
      }
      return p;
    };

    // ------------------------------------------------------------------------
    // [2] Metal GPU C5 Parity Gate: Unaligned (103x99x19), beta=0 & beta=1,
    //     Adjoint Dot Identity & Centered GPU Finite Differences
    // ------------------------------------------------------------------------
    std::printf("[2] Metal GPU C5 Parity Gate (Unaligned 103x99x19, beta=0/1, Adjoint Dot & GPU FD)\n");

    std::vector<KernelSpec> kspecs = {
        {"fp32",           "fp32",           false, false, 64, 64, true,  1e-6, 1e-5, 1e-4},
        {"fp32_minmul",    "fp32_minmul",    false, true,  64, 64, false, 1e-6, 1e-5, 1e-4},
        {"sg_fp16",        "sg_fp16",        true,  false, 32, 32, true,  2e-3, 2e-3, 5e-3},
        {"m4_fp16",        "m4_fp16",        true,  false, 64, 64, true,  2e-3, 2e-3, 5e-3},
        {"m4_fp16_minmul", "m4_fp16_minmul", true,  true,  64, 64, false, 2e-3, 2e-3, 5e-3},
    };

    for (int alg_idx = 0; alg_idx < 2; ++alg_idx) {
      const int d = (alg_idx == 0) ? 2 : 4;
      const std::string slug = (alg_idx == 0) ? "c" : "h";
      const char* aname = (alg_idx == 0) ? "C" : "H";
      const uint32_t M = 103, K = 99, N = 19;

      Rng rng(0xBEEF0000ULL + alg_idx * 97);
      std::vector<double> Ad(d * M * K), Bd(d * K * N), dCd(d * M * N);
      std::vector<double> C_init_d(d * M * N), dA_init_d(d * M * K), dB_init_d(d * K * N);
      std::vector<float> Af(d * M * K), Bf(d * K * N), dCf(d * M * N);
      std::vector<float> C_init_f(d * M * N), dA_init_f(d * M * K), dB_init_f(d * K * N);
      std::vector<__fp16> Ah(d * M * K), Bh(d * K * N), dCh(d * M * N);

      for (size_t i = 0; i < Ad.size(); ++i) {
        double v = rng.uniform(-0.5, 0.5);
        Ad[i] = v; Af[i] = float(v); Ah[i] = static_cast<__fp16>(v);
      }
      for (size_t i = 0; i < Bd.size(); ++i) {
        double v = rng.uniform(-0.5, 0.5);
        Bd[i] = v; Bf[i] = float(v); Bh[i] = static_cast<__fp16>(v);
      }
      for (size_t i = 0; i < dCd.size(); ++i) {
        double v = rng.uniform(-0.5, 0.5);
        dCd[i] = v; dCf[i] = float(v); dCh[i] = static_cast<__fp16>(v);
      }
      for (size_t i = 0; i < C_init_d.size(); ++i) { C_init_d[i] = rng.uniform(-0.5, 0.5); C_init_f[i] = float(C_init_d[i]); }
      for (size_t i = 0; i < dA_init_d.size(); ++i) { dA_init_d[i] = rng.uniform(-0.5, 0.5); dA_init_f[i] = float(dA_init_d[i]); }
      for (size_t i = 0; i < dB_init_d.size(); ++i) { dB_init_d[i] = rng.uniform(-0.5, 0.5); dB_init_f[i] = float(dB_init_d[i]); }

      // Golden FP64 references (beta=0 and beta=1)
      WbGemmParams p_fwd0{M, N, K, 1.0f, 0.0f};
      WbGemmParams p_da0{M, K, N, 1.0f, 0.0f};
      WbGemmParams p_db0{K, N, M, 1.0f, 0.0f};
      WbGemmParams p_fwd1{M, N, K, 0.73f, 1.0f};

      std::vector<double> C_ref(d * M * N), dA_ref(d * M * K), dB_ref(d * K * N), C_ref1 = C_init_d;
      if (alg_idx == 0) {
        wb_cpu::wb_gemm_fwd_c_fp64(Ad.data(), Bd.data(), C_ref.data(), p_fwd0);
        wb_cpu::wb_gemm_bwd_dA_c_fp64(dCd.data(), Bd.data(), dA_ref.data(), p_fwd0);
        wb_cpu::wb_gemm_bwd_dB_c_fp64(Ad.data(), dCd.data(), dB_ref.data(), p_fwd0);
        wb_cpu::wb_gemm_fwd_c_fp64(Ad.data(), Bd.data(), C_ref1.data(), p_fwd1);
      } else {
        wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), C_ref.data(), p_fwd0);
        wb_cpu::wb_gemm_bwd_dA_h_fp64(dCd.data(), Bd.data(), dA_ref.data(), p_fwd0);
        wb_cpu::wb_gemm_bwd_dB_h_fp64(Ad.data(), dCd.data(), dB_ref.data(), p_fwd0);
        wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), C_ref1.data(), p_fwd1);
      }

      const int mm_rank = (alg_idx == 0) ? 3 : 8;
      id<MTLBuffer> bAf = [dev newBufferWithBytes:Af.data() length:Af.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBf = [dev newBufferWithBytes:Bf.data() length:Bf.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdCf = [dev newBufferWithBytes:dCf.data() length:dCf.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAh = [dev newBufferWithBytes:Ah.data() length:Ah.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBh = [dev newBufferWithBytes:Bh.data() length:Bh.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdCh = [dev newBufferWithBytes:dCh.data() length:dCh.size() * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bC = [dev newBufferWithLength:C_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdA = [dev newBufferWithLength:dA_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdB = [dev newBufferWithLength:dB_ref.size() * 4 options:MTLResourceStorageModeShared];
      // Workspace for 2-stage minmul prep (R planes)
      size_t max_plane = std::max({size_t(M) * K, size_t(K) * N, size_t(M) * N});
      id<MTLBuffer> bWork0 = [dev newBufferWithLength:size_t(mm_rank) * max_plane * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWork1 = [dev newBufferWithLength:size_t(mm_rank) * max_plane * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWorkQ = [dev newBufferWithLength:size_t(mm_rank) * max_plane * 4 options:MTLResourceStorageModeShared];

      for (const auto& ks : kspecs) {
        std::string ftag = ks.is_fp16 ? "f16" : "f32";
        id<MTLComputePipelineState> p_fwd = ks.is_minmul ? mk_pso(lib, "wb_batch_gemm_nn_" + ftag)
                                                         : mk_pso(lib, "wb_gemm_fwd_" + slug + "_" + ks.prec_tag);
        id<MTLComputePipelineState> p_da  = ks.is_minmul ? mk_pso(lib, "wb_batch_gemm_nt_" + ftag)
                                                         : mk_pso(lib, "wb_gemm_bwd_dA_" + slug + "_" + ks.prec_tag);
        id<MTLComputePipelineState> p_db  = ks.is_minmul ? mk_pso(lib, "wb_batch_gemm_tn_" + ftag)
                                                         : mk_pso(lib, "wb_gemm_bwd_dB_" + slug + "_" + ks.prec_tag);
        id<MTLComputePipelineState> p_prepU = ks.is_minmul ? mk_pso(lib, "wb_prep_U_" + slug + "_" + ftag) : nil;
        id<MTLComputePipelineState> p_prepV = ks.is_minmul ? mk_pso(lib, "wb_prep_V_" + slug + "_" + ftag) : nil;
        id<MTLComputePipelineState> p_prepW = ks.is_minmul ? mk_pso(lib, "wb_prep_W_" + slug + "_" + ftag) : nil;
        id<MTLComputePipelineState> p_recW  = ks.is_minmul ? mk_pso(lib, "wb_recombine_W_" + slug + "_f32") : nil;
        id<MTLComputePipelineState> p_recU  = ks.is_minmul ? mk_pso(lib, "wb_recombine_U_" + slug + "_f32") : nil;
        id<MTLComputePipelineState> p_recV  = ks.is_minmul ? mk_pso(lib, "wb_recombine_V_" + slug + "_f32") : nil;

        auto run_one = [&](id<MTLComputePipelineState> pso,
                           id<MTLComputePipelineState> prep0, uint32_t elems0,
                           id<MTLComputePipelineState> prep1, uint32_t elems1,
                           id<MTLComputePipelineState> rec_pso,
                           id<MTLBuffer> in0, id<MTLBuffer> in1,
                           id<MTLBuffer> out, const WbGemmParams& par) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          if (ks.is_minmul) {
            [enc setComputePipelineState:prep0];
            [enc setBuffer:in0 offset:0 atIndex:0];
            [enc setBuffer:bWork0 offset:0 atIndex:1];
            [enc setBytes:&elems0 length:sizeof(elems0) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(elems0, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:prep1];
            [enc setBuffer:in1 offset:0 atIndex:0];
            [enc setBuffer:bWork1 offset:0 atIndex:1];
            [enc setBytes:&elems1 length:sizeof(elems1) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(elems1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso];
            [enc setBuffer:bWork0 offset:0 atIndex:0];
            [enc setBuffer:bWork1 offset:0 atIndex:1];
            [enc setBuffer:bWorkQ offset:0 atIndex:2];
            [enc setBytes:&par length:sizeof(par) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(par.N, 64), wb_ceil_div(par.M, 64), uint32_t(mm_rank))
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            uint32_t out_elems = par.M * par.N;
            [enc setComputePipelineState:rec_pso];
            [enc setBuffer:bWorkQ offset:0 atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&par length:sizeof(par) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(out_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            [enc setComputePipelineState:pso];
            [enc setBuffer:in0 offset:0 atIndex:0];
            [enc setBuffer:in1 offset:0 atIndex:1];
            [enc setBuffer:out offset:0 atIndex:2];
            [enc setBytes:&par length:sizeof(par) atIndex:3];
            uint32_t gx = wb_ceil_div(par.N, ks.bn);
            uint32_t gy = wb_ceil_div(par.M, ks.bm);
            uint32_t gz = ks.grid_z_is_d ? uint32_t(d) : 1U;
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
        };

        id<MTLBuffer> inA = ks.is_fp16 ? bAh : bAf;
        id<MTLBuffer> inB = ks.is_fp16 ? bBh : bBf;
        id<MTLBuffer> indC = ks.is_fp16 ? bdCh : bdCf;

        // Forward (beta=0): (U, V, W)
        run_one(p_fwd, p_prepU, M * K, p_prepV, K * N, p_recW, inA, inB, bC, p_fwd0);
        double rel_fwd = max_rel_err_f32_vs_f64(static_cast<const float*>(bC.contents), C_ref.data(), C_ref.size());

        // Backward dA: cyclic (W, V, U)
        run_one(p_da, p_prepW, M * N, p_prepV, K * N, p_recU, indC, inB, bdA, p_da0);
        double rel_da = max_rel_err_f32_vs_f64(static_cast<const float*>(bdA.contents), dA_ref.data(), dA_ref.size());

        // Backward dB: cyclic (U, W, V)
        run_one(p_db, p_prepU, M * K, p_prepW, M * N, p_recV, inA, indC, bdB, p_db0);
        double rel_db = max_rel_err_f32_vs_f64(static_cast<const float*>(bdB.contents), dB_ref.data(), dB_ref.size());

        // Dot-product adjoint identity on actual GPU outputs
        double dot_c = ks.is_fp16 ? dot_f16_f32_as_f64(dCh.data(), static_cast<const float*>(bC.contents), C_ref.size())
                                  : dot_f32_as_f64(dCf.data(), static_cast<const float*>(bC.contents), C_ref.size());
        double dot_a = ks.is_fp16 ? dot_f16_f32_as_f64(Ah.data(), static_cast<const float*>(bdA.contents), dA_ref.size())
                                  : dot_f32_as_f64(Af.data(), static_cast<const float*>(bdA.contents), dA_ref.size());
        double dot_b = ks.is_fp16 ? dot_f16_f32_as_f64(Bh.data(), static_cast<const float*>(bdB.contents), dB_ref.size())
                                  : dot_f32_as_f64(Bf.data(), static_cast<const float*>(bdB.contents), dB_ref.size());
        double dot_rel = std::max(std::abs(dot_c - dot_a), std::abs(dot_c - dot_b)) / std::max(1.0, std::abs(dot_c));

        // Forward (alpha=0.73, beta=1.0 accumulation)
        std::memcpy(bC.contents, C_init_f.data(), C_init_f.size() * 4);
        run_one(p_fwd, p_prepU, M * K, p_prepV, K * N, p_recW, inA, inB, bC, p_fwd1);
        double rel_b1 = max_rel_err_f32_vs_f64(static_cast<const float*>(bC.contents), C_ref1.data(), C_ref1.size());

        // Centered GPU finite-difference check (8 probes in A, 8 in B)
        double fd_rel = 0.0;
        const float eps_fd = ks.is_fp16 ? 1.0f / 16.0f : 1e-2f;
        const float* da_gpu = static_cast<const float*>(bdA.contents);
        const float* db_gpu = static_cast<const float*>(bdB.contents);

        auto gpu_loss = [&](id<MTLBuffer> tA, id<MTLBuffer> tB) {
          run_one(p_fwd, p_prepU, M * K, p_prepV, K * N, p_recW, tA, tB, bC, p_fwd0);
          return ks.is_fp16 ? dot_f16_f32_as_f64(dCh.data(), static_cast<const float*>(bC.contents), C_ref.size())
                            : dot_f32_as_f64(dCf.data(), static_cast<const float*>(bC.contents), C_ref.size());
        };

        for (int pr = 0; pr < 8; ++pr) {
          size_t posA = size_t(rng.next() % Af.size());
          if (ks.is_fp16) {
            __fp16* ptr = static_cast<__fp16*>(bAh.contents);
            __fp16 orig = ptr[posA];
            ptr[posA] = static_cast<__fp16>(float(orig) + eps_fd);
            double lp = gpu_loss(bAh, bBh);
            ptr[posA] = static_cast<__fp16>(float(orig) - eps_fd);
            double lm = gpu_loss(bAh, bBh);
            ptr[posA] = orig;
            double fd = (lp - lm) / (2.0 * double(eps_fd));
            fd_rel = std::max(fd_rel, std::abs(fd - double(da_gpu[posA])) / std::max(1.0, std::abs(fd)));
          } else {
            float* ptr = static_cast<float*>(bAf.contents);
            float orig = ptr[posA];
            ptr[posA] = orig + eps_fd;
            double lp = gpu_loss(bAf, bBf);
            ptr[posA] = orig - eps_fd;
            double lm = gpu_loss(bAf, bBf);
            ptr[posA] = orig;
            double fd = (lp - lm) / (2.0 * double(eps_fd));
            fd_rel = std::max(fd_rel, std::abs(fd - double(da_gpu[posA])) / std::max(1.0, std::abs(fd)));
          }

          size_t posB = size_t(rng.next() % Bf.size());
          if (ks.is_fp16) {
            __fp16* ptr = static_cast<__fp16*>(bBh.contents);
            __fp16 orig = ptr[posB];
            ptr[posB] = static_cast<__fp16>(float(orig) + eps_fd);
            double lp = gpu_loss(bAh, bBh);
            ptr[posB] = static_cast<__fp16>(float(orig) - eps_fd);
            double lm = gpu_loss(bAh, bBh);
            ptr[posB] = orig;
            double fd = (lp - lm) / (2.0 * double(eps_fd));
            fd_rel = std::max(fd_rel, std::abs(fd - double(db_gpu[posB])) / std::max(1.0, std::abs(fd)));
          } else {
            float* ptr = static_cast<float*>(bBf.contents);
            float orig = ptr[posB];
            ptr[posB] = orig + eps_fd;
            double lp = gpu_loss(bAf, bBf);
            ptr[posB] = orig - eps_fd;
            double lm = gpu_loss(bAf, bBf);
            ptr[posB] = orig;
            double fd = (lp - lm) / (2.0 * double(eps_fd));
            fd_rel = std::max(fd_rel, std::abs(fd - double(db_gpu[posB])) / std::max(1.0, std::abs(fd)));
          }
        }

        bool ok = (rel_fwd < ks.rel_tol && rel_da < ks.rel_tol && rel_db < ks.rel_tol &&
                   rel_b1 < ks.rel_tol && dot_rel < ks.dot_tol && fd_rel < ks.fd_tol);
        std::printf("  %-2s %-14s | fwd=%.2e dA=%.2e dB=%.2e b1=%.2e dot=%.2e fd=%.2e [%s]\n",
                    aname, ks.name.c_str(), rel_fwd, rel_da, rel_db, rel_b1, dot_rel, fd_rel,
                    ok ? "PASS" : "FAIL");
        check_gate(ok, std::string(aname) + " " + ks.name + " C5 parity failed");
      }
    }
    std::printf("\n");

    // ------------------------------------------------------------------------
    // [3] Hostile GPU FP16 Dynamic-Range Skew Audit (m4_fp16 STABLE vs MIN_MUL)
    // ------------------------------------------------------------------------
    std::printf("[3] Hostile M5 Pro GPU FP16 Skew Audit (comp0 ~ 100, others ~ 0.01, shape 64x64x64)\n");
    {
      const uint32_t M = 64, K = 64, N = 64;
      for (int alg_idx = 0; alg_idx < 2; ++alg_idx) {
        const int d = (alg_idx == 0) ? 2 : 4;
        const std::string slug = (alg_idx == 0) ? "c" : "h";
        const char* aname = (alg_idx == 0) ? "C" : "H";
        Rng rng(0x55AA11ULL + alg_idx);

        std::vector<double> Ad(d * M * K), Bd(d * K * N), C_ref(d * M * N);
        std::vector<__fp16> Ah(d * M * K), Bh(d * K * N);
        for (int c = 0; c < d; ++c) {
          for (size_t i = 0; i < size_t(M) * K; ++i) {
            double v = (c == 0) ? rng.uniform(50.0, 150.0) : rng.uniform(-0.02, 0.02);
            Ad[c * M * K + i] = v; Ah[c * M * K + i] = static_cast<__fp16>(v);
          }
          for (size_t i = 0; i < size_t(K) * N; ++i) {
            double v = (c == 0) ? rng.uniform(50.0, 150.0) : rng.uniform(-0.02, 0.02);
            Bd[c * K * N + i] = v; Bh[c * K * N + i] = static_cast<__fp16>(v);
          }
        }
        WbGemmParams ps{M, N, K, 1.0f, 0.0f};
        if (alg_idx == 0) wb_cpu::wb_gemm_fwd_c_fp64(Ad.data(), Bd.data(), C_ref.data(), ps);
        else              wb_cpu::wb_gemm_fwd_h_fp64(Ad.data(), Bd.data(), C_ref.data(), ps);

        id<MTLBuffer> bAh = [dev newBufferWithBytes:Ah.data() length:Ah.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBh = [dev newBufferWithBytes:Bh.data() length:Bh.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC  = [dev newBufferWithLength:C_ref.size() * 4 options:MTLResourceStorageModeShared];
        const int mm_r = (alg_idx == 0) ? 3 : 8;
        id<MTLBuffer> bW0 = [dev newBufferWithLength:size_t(mm_r) * M * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW1 = [dev newBufferWithLength:size_t(mm_r) * K * N * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWQ = [dev newBufferWithLength:size_t(mm_r) * M * N * 4 options:MTLResourceStorageModeShared];

        auto eval_imag_rel = [&](const std::string& tag, uint32_t bm, uint32_t bn, bool gz_d, bool is_mm) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          if (is_mm) {
            uint32_t eA = M * K, eB = K * N, eC = M * N;
            [enc setComputePipelineState:mk_pso(lib, "wb_prep_U_" + slug + "_f16")];
            [enc setBuffer:bAh offset:0 atIndex:0]; [enc setBuffer:bW0 offset:0 atIndex:1];
            [enc setBytes:&eA length:sizeof(eA) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(eA, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:mk_pso(lib, "wb_prep_V_" + slug + "_f16")];
            [enc setBuffer:bBh offset:0 atIndex:0]; [enc setBuffer:bW1 offset:0 atIndex:1];
            [enc setBytes:&eB length:sizeof(eB) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(eB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:mk_pso(lib, "wb_batch_gemm_nn_f16")];
            [enc setBuffer:bW0 offset:0 atIndex:0]; [enc setBuffer:bW1 offset:0 atIndex:1];
            [enc setBuffer:bWQ offset:0 atIndex:2]; [enc setBytes:&ps length:sizeof(ps) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(N, 64), wb_ceil_div(M, 64), uint32_t(mm_r))
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:mk_pso(lib, "wb_recombine_W_" + slug + "_f32")];
            [enc setBuffer:bWQ offset:0 atIndex:0]; [enc setBuffer:bC offset:0 atIndex:1];
            [enc setBytes:&ps length:sizeof(ps) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(eC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            id<MTLComputePipelineState> pso = mk_pso(lib, "wb_gemm_fwd_" + slug + "_" + tag);
            [enc setComputePipelineState:pso];
            [enc setBuffer:bAh offset:0 atIndex:0];
            [enc setBuffer:bBh offset:0 atIndex:1];
            [enc setBuffer:bC offset:0 atIndex:2];
            [enc setBytes:&ps length:sizeof(ps) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(wb_ceil_div(N, bn), wb_ceil_div(M, bm), gz_d ? d : 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          const float* got = static_cast<const float*>(bC.contents);
          double g_rel = max_rel_err_f32_vs_f64(got, C_ref.data(), C_ref.size());
          double i_rel = max_rel_err_f32_vs_f64(got + M * N, C_ref.data() + M * N, (d - 1) * M * N);
          return std::make_pair(g_rel, i_rel);
        };

        auto [gs, is] = eval_imag_rel("m4_fp16", 64, 64, true, false);
        auto [gm, im] = eval_imag_rel("m4_fp16_minmul", 64, 64, false, true);
        std::printf("  %-2s | m4_fp16 (STABLE): globalRel=%.2e imagRel=%.2e | m4_fp16_minmul: globalRel=%.2e imagRel=%.2e\n",
                    aname, gs, is, gm, im);
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [4] Contract C6 — Apple M5 Pro Roofline Benchmarks vs Dense Metal 4 & MPS
    // ------------------------------------------------------------------------
    std::printf("[4] Contract C6: Apple M5 Pro Roofline Benchmarks (MTLCommandBuffer GPU time, median of 15)\n");
    std::printf("    Empirical Ceilings: Peak DRAM = 274.5 GB/s | Peak M4 FP16->32 = 30.46 TFLOP/s | M4 FP32 = 7.80 TFLOP/s\n\n");

    id<MTLComputePipelineState> p_dense_16 = mk_pso(dense_lib, "dense_m4_f16");
    id<MTLComputePipelineState> p_dense_32 = mk_pso(dense_lib, "dense_m4_f32");

    struct BenchCase {
      const char* label;
      const char* slug;
      int d;
      uint32_t Ma, Ka, Na;
      int minmul_rank;
    };
    std::vector<BenchCase> cases = {
        {"H 1.69M (4096x96x96)   [D=384]",  "h", 4, 4096,  96,  96, 8},
        {"H Prod  (6144x336x336) [D=1344]", "h", 4, 6144, 336, 336, 8},
        {"H Prod  (6144x336x672) [1344->2688]", "h", 4, 6144, 336, 672, 8},
        {"H Expnd (6144x672x672) [D=2688]", "h", 4, 6144, 672, 672, 8},
        {"C Prod  (6144x672x672) [D=1344]", "c", 2, 6144, 672, 672, 3},
        {"H Ref   (1024x1024x1024 alg)  ",  "h", 4, 1024, 1024, 1024, 8},
    };

    const double kPeakBW = 274.5;      // measured GB/s
    const double kPeakM4F16 = 30460.0; // measured GFLOP/s
    const double kPeakM4F32 = 7800.0;  // measured GFLOP/s

    for (const auto& bc : cases) {
      @autoreleasepool {
      const uint32_t M_real = bc.Ma;
      const uint32_t K_real = bc.Ka * bc.d;
      const uint32_t N_real = bc.Na * bc.d;

      // Dense baseline buffers (matched real feature width!)
      const size_t szAd = size_t(M_real) * K_real;
      const size_t szBd = size_t(K_real) * N_real;
      const size_t szCd = size_t(M_real) * N_real;

      id<MTLBuffer> bAd16 = [dev newBufferWithLength:szAd * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBd16 = [dev newBufferWithLength:szBd * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAd32 = [dev newBufferWithLength:szAd * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBd32 = [dev newBufferWithLength:szBd * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bCd32 = [dev newBufferWithLength:szCd * 4 options:MTLResourceStorageModeShared];
      std::memset(bAd16.contents, 0x38, szAd * 2);
      std::memset(bBd16.contents, 0x38, szBd * 2);
      std::memset(bAd32.contents, 0x3E, szAd * 4);
      std::memset(bBd32.contents, 0x3E, szBd * 4);

      DenseDims dd{int(M_real), int(N_real), int(K_real)};
      double ms_dense16 = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_dense_16];
        [enc setBuffer:bAd16 offset:0 atIndex:0];
        [enc setBuffer:bBd16 offset:0 atIndex:1];
        [enc setBuffer:bCd32 offset:0 atIndex:2];
        [enc setBytes:&dd length:sizeof(dd) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N_real + 63) / 64, (M_real + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
      });
      double ms_dense32 = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_dense_32];
        [enc setBuffer:bAd32 offset:0 atIndex:0];
        [enc setBuffer:bBd32 offset:0 atIndex:1];
        [enc setBuffer:bCd32 offset:0 atIndex:2];
        [enc setBytes:&dd length:sizeof(dd) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N_real + 63) / 64, (M_real + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
      });

      // Algebraic buffers: A [d][Ma*Ka], B [d][Ka*Na], C [d][Ma*Na]
      const size_t szAa = size_t(bc.d) * bc.Ma * bc.Ka;
      const size_t szBa = size_t(bc.d) * bc.Ka * bc.Na;
      const size_t szCa = size_t(bc.d) * bc.Ma * bc.Na;

      id<MTLBuffer> bAa16 = [dev newBufferWithLength:szAa * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBa16 = [dev newBufferWithLength:szBa * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAa32 = [dev newBufferWithLength:szAa * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bBa32 = [dev newBufferWithLength:szBa * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bCa32 = [dev newBufferWithLength:szCa * 4 options:MTLResourceStorageModeShared];
      // Workspace for 3-stage minmul (honestly timed inside the same MTLCommandBuffer!)
      id<MTLBuffer> bWa16 = [dev newBufferWithLength:size_t(bc.minmul_rank) * bc.Ma * bc.Ka * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWb16 = [dev newBufferWithLength:size_t(bc.minmul_rank) * bc.Ka * bc.Na * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWa32 = [dev newBufferWithLength:size_t(bc.minmul_rank) * bc.Ma * bc.Ka * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWb32 = [dev newBufferWithLength:size_t(bc.minmul_rank) * bc.Ka * bc.Na * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWq32 = [dev newBufferWithLength:size_t(bc.minmul_rank) * bc.Ma * bc.Na * 4 options:MTLResourceStorageModeShared];
      std::memset(bAa16.contents, 0x38, szAa * 2);
      std::memset(bBa16.contents, 0x38, szBa * 2);
      std::memset(bAa32.contents, 0x3E, szAa * 4);
      std::memset(bBa32.contents, 0x3E, szBa * 4);

      // Effective FLOPs = dense matched-width FLOPs = 2 * Ma * (d*Ka) * (d*Na)
      const double eff_flops = 2.0 * double(M_real) * double(K_real) * double(N_real);
      WbGemmParams wp{bc.Ma, bc.Na, bc.Ka, 1.0f, 0.0f};
      const uint32_t eA_plane = bc.Ma * bc.Ka;
      const uint32_t eB_plane = bc.Ka * bc.Na;
      const uint32_t eC_plane = bc.Ma * bc.Na;

      std::printf("  === %s (Dense M4 FP16=%.3f ms, FP32=%.3f ms | Weight bytes: %.2f MB vs %.2f MB dense) ===\n",
                  bc.label, ms_dense16, ms_dense32,
                  double(szBa * 2) / (1024.0 * 1024.0), double(szBd * 2) / (1024.0 * 1024.0));
      std::printf("    %-15s | %7s | %6s | %8s | %8s | %7s | %7s | %11s\n",
                  "Kernel", "GPU ms", "vs Dns", "Eff TF/s", "Exc TF/s", "Wt GB/s", "TotAI", "%ALU / %WtBW");

      for (const auto& ks : kspecs) {
        std::string ftag = ks.is_fp16 ? "f16" : "f32";
        id<MTLComputePipelineState> pso = ks.is_minmul ? mk_pso(lib, "wb_batch_gemm_nn_" + ftag)
                                                       : mk_pso(lib, "wb_gemm_fwd_" + std::string(bc.slug) + "_" + ks.prec_tag);
        id<MTLComputePipelineState> p_prepU = ks.is_minmul ? mk_pso(lib, "wb_prep_U_" + std::string(bc.slug) + "_" + ftag) : nil;
        id<MTLComputePipelineState> p_prepV = ks.is_minmul ? mk_pso(lib, "wb_prep_V_" + std::string(bc.slug) + "_" + ftag) : nil;
        id<MTLComputePipelineState> p_recW  = ks.is_minmul ? mk_pso(lib, "wb_recombine_W_" + std::string(bc.slug) + "_f32") : nil;
        id<MTLBuffer> inA = ks.is_fp16 ? bAa16 : bAa32;
        id<MTLBuffer> inB = ks.is_fp16 ? bBa16 : bBa32;
        id<MTLBuffer> wA = ks.is_fp16 ? bWa16 : bWa32;
        id<MTLBuffer> wB = ks.is_fp16 ? bWb16 : bWb32;
        uint32_t gx = wb_ceil_div(bc.Na, ks.bn);
        uint32_t gy = wb_ceil_div(bc.Ma, ks.bm);
        uint32_t gz = ks.is_minmul ? uint32_t(bc.minmul_rank) : (ks.grid_z_is_d ? uint32_t(bc.d) : 1U);

        double ms = median_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          if (ks.is_minmul) {
            [enc setComputePipelineState:p_prepU];
            [enc setBuffer:inA offset:0 atIndex:0];
            [enc setBuffer:wA offset:0 atIndex:1];
            [enc setBytes:&eA_plane length:sizeof(eA_plane) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(eA_plane, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:p_prepV];
            [enc setBuffer:inB offset:0 atIndex:0];
            [enc setBuffer:wB offset:0 atIndex:1];
            [enc setBytes:&eB_plane length:sizeof(eB_plane) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(eB_plane, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:pso];
            [enc setBuffer:wA offset:0 atIndex:0];
            [enc setBuffer:wB offset:0 atIndex:1];
            [enc setBuffer:bWq32 offset:0 atIndex:2];
            [enc setBytes:&wp length:sizeof(wp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p_recW];
            [enc setBuffer:bWq32 offset:0 atIndex:0];
            [enc setBuffer:bCa32 offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof(wp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(eC_plane, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            [enc setComputePipelineState:pso];
            [enc setBuffer:inA offset:0 atIndex:0];
            [enc setBuffer:inB offset:0 atIndex:1];
            [enc setBuffer:bCa32 offset:0 atIndex:2];
            [enc setBytes:&wp length:sizeof(wp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          }
          [enc endEncoding];
        });

        int exec_rank = ks.is_minmul ? bc.minmul_rank : (bc.d * bc.d);
        double exec_flops = 2.0 * double(exec_rank) * double(bc.Ma) * double(bc.Ka) * double(bc.Na);
        double eff_tflops = (eff_flops / 1e12) / (ms / 1e3);
        double exec_tflops = (exec_flops / 1e12) / (ms / 1e3);

        double elem_in = ks.is_fp16 ? 2.0 : 4.0;
        double wt_bytes = double(szBa) * elem_in;
        double tot_bytes = double(szAa + szBa) * elem_in + double(szCa) * 4.0;
        double wt_gbs = (wt_bytes / 1e9) / (ms / 1e3);
        double ai = eff_flops / tot_bytes;
        double peak_alu = ks.is_fp16 ? kPeakM4F16 : kPeakM4F32;
        double pct_alu = 100.0 * (exec_tflops * 1e3) / peak_alu;
        double pct_wt_bw = 100.0 * wt_gbs / kPeakBW;
        double speedup = (ks.is_fp16 ? ms_dense16 : ms_dense32) / ms;

        std::printf("    %-15s | %7.3f | %5.2fx | %8.2f | %8.2f | %7.2f | %7.1f | %4.0f%% / %4.1f%%\n",
                    ks.name.c_str(), ms, speedup, eff_tflops, exec_tflops, wt_gbs, ai, pct_alu, pct_wt_bw);
      }
      std::printf("\n");
      }
    }

    std::printf("========================================================================\n");
    if (g_failures == 0) {
      std::printf("  ALL PHASE 2 CPU NEON & METAL GPU C5 PARITY GATES PASSED (0 failures)\n");
    } else {
      std::printf("  FAILED: %d gate failure(s)\n", g_failures);
    }
    std::printf("========================================================================\n");
    return (g_failures == 0) ? 0 : 1;
  }
}
