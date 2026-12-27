// wedderburn-gemm — Phase 4A (v0.4) Minimal Left Spinor-Module Action Verification & Benchmark
// Origin: [OUR IDEA: wedderburn-gemm]
// Verifies automatic Maehara-Murota minimal left spinor-module lowering:
//   Cl(3,0) ~= M_2(C) acting on 4D Pauli / S^3 ~= SU(2) spinors C^2 ~= R^4!
//   [1] Exact FP64 real-matrix equivalence L_spinor(W), adjoint dot & centered FD gradcheck
//   [2] Multi-Core NEON + Metal 4 GPU (fp32, m4_fp16, fp32_minmul) parity across C^2 SoA,
//       coalesced float4 AoS S^3 [M, Ks, 4], and RM [M, 4*Ks] bridges (unaligned 103x99x19)
//   [3] Blind O(8)-scrambled Cl(3,0)_rot -> C^2 end-to-end GPU proof (zero hand-coding!)
//   [4] C4-POLAR-SPINOR PolarNS5 parity (Sq/Tl/Wd/Zero) vs dense FP64 PolarNS5(L_spinor(W))
//   [5] Complete S^3 (D=4H) Expressivity-vs-Speed Benchmark Ladder on CirnoMars shapes

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../exports/cirnomars_v0.4/wedderburn_abi.h"
#include "../exports/cirnomars_v0.4/wedderburn_cpu.h"
#include "../src/algebra_spec.hpp"
#include "../src/bilinear_plan.hpp"
#include "../src/codegen.hpp"
#include "../src/maehara_murota.hpp"
#include "../src/polar_ns5.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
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

struct LocalRng {
  uint64_t s;
  explicit LocalRng(uint64_t seed) : s(seed) {}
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
  if (!ifs) { std::fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
  std::ostringstream oss; oss << ifs.rdbuf();
  return oss.str();
}

double max_rel(const float* got, const double* ref, size_t n) {
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

double max_rel_dd(const double* got, const double* ref, size_t n) {
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    ma = std::max(ma, std::abs(got[i] - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}

double rel_l2(const float* got, const double* ref, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = double(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return (den == 0.0) ? std::sqrt(num) : std::sqrt(num / den);
}

double dot_dd(const double* a, const double* b, size_t n) {
  double s = 0.0; for (size_t i = 0; i < n; ++i) s += a[i] * b[i]; return s;
}

inline void apply_disp(id<MTLComputeCommandEncoder> enc, const WbDispatchSpec& sp) {
  if (sp.is_thread_grid) {
    [enc dispatchThreads:MTLSizeMake(sp.grid.x, sp.grid.y, sp.grid.z)
        threadsPerThreadgroup:MTLSizeMake(sp.tg.x, sp.tg.y, sp.tg.z)];
  } else {
    [enc dispatchThreadgroups:MTLSizeMake(sp.grid.x, sp.grid.y, sp.grid.z)
        threadsPerThreadgroup:MTLSizeMake(sp.tg.x, sp.tg.y, sp.tg.z)];
  }
}

// Materialize exact real spinor operator L_spinor(W) in R^{(4*Ks) x (4*Ns)} from Phi(W) in C^{(2*Ks) x (2*Ns)}
// Acting on real spinor row vector [Re(psi) | Im(psi)] in R^{4*Ks} via right multiplication:
//   [Re(Y) | Im(Y)] = [Re(X) | Im(X)] * [ Re(Phi)   Im(Phi) ]
//                                       [ -Im(Phi)  Re(Phi) ]
wb::Mat materialize_c2_spinor_matrix(const std::vector<double>& W_phi, size_t Ks, size_t Ns) {
  const size_t nK = 2 * Ks, nN = 2 * Ns, pl = nK * nN;
  wb::Mat L(int(4 * Ks), int(4 * Ns), 0.0);
  for (size_t i = 0; i < nK; ++i) {
    for (size_t j = 0; j < nN; ++j) {
      double re = W_phi[i * nN + j];
      double im = W_phi[pl + i * nN + j];
      L(int(i), int(j)) = re;
      L(int(i), int(nN + j)) = im;
      L(int(nK + i), int(j)) = -im;
      L(int(nK + i), int(nN + j)) = re;
    }
  }
  return L;
}

// Project transformed real spinor matrix Y_real in R^{(4*Ks) x (4*Ns)} back to Cl(3,0) W_alg[8, Ks, Ns]
// via Phi^-1 = F^T * diag(1 / alpha_lambda)
std::vector<double> project_c2_spinor_to_cl30(const wb::WedderburnDecomposition& dec,
                                              const wb::Mat& Y_real, size_t Ks, size_t Ns) {
  const size_t nK = 2 * Ks, nN = 2 * Ns, plane = Ks * Ns;
  std::vector<double> U(8 * plane, 0.0);
  for (size_t r = 0; r < Ks; ++r) {
    for (size_t c = 0; c < Ns; ++c) {
      double phi[8];
      for (int p = 0; p < 2; ++p)
        for (int q = 0; q < 2; ++q) {
          size_t ri = 2 * r + p, ci = 2 * c + q;
          // Average top-left & bottom-right (Re) and top-right & -bottom-left (Im)
          phi[p * 2 + q] = 0.5 * (Y_real(int(ri), int(ci)) + Y_real(int(nK + ri), int(nN + ci)));
          phi[4 + p * 2 + q] = 0.5 * (Y_real(int(ri), int(nN + ci)) - Y_real(int(nK + ri), int(ci)));
        }
      for (int i = 0; i < 8; ++i) {
        double s = 0.0;
        for (int row = 0; row < 8; ++row) s += dec.Phi_inv(i, row) * phi[row];
        U[i * plane + r * Ns + c] = s;
      }
    }
  }
  return U;
}

static const char* kDenseSrc = R"(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct DenseDims { int M, N, K; };
kernel void dense_m4_f16(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(d.K, d.M));
  auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(d.N, d.K));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(d.N, d.M));
  auto sA = tA.slice(0, int(tgid.y) * 64);
  auto sB = tB.slice(int(tgid.x) * 64, 0);
  auto sC = tC.slice(int(tgid.x) * 64, int(tgid.y) * 64);
  op.run(sA, sB, sC);
}
kernel void dense_m4_f32(device float* A [[buffer(0)]], device float* B [[buffer(1)]], device float* C [[buffer(2)]], constant DenseDims& d [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tA = tensor<device float, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(d.K, d.M));
  auto tB = tensor<device float, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(d.N, d.K));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(d.N, d.M));
  auto sA = tA.slice(0, int(tgid.y) * 64);
  auto sB = tB.slice(int(tgid.x) * 64, 0);
  auto sC = tC.slice(int(tgid.x) * 64, int(tgid.y) * 64);
  op.run(sA, sB, sC);
}
)";
struct DenseDims { int32_t M, N, K; };

double med_gpu_ms(id<MTLCommandQueue> q, int warm, int iters, void (^fn)(id<MTLCommandBuffer>)) {
  for (int i = 0; i < warm; ++i) { @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; } }
  std::vector<double> ts; ts.reserve(iters);
  for (int i = 0; i < iters; ++i) { @autoreleasepool { id<MTLCommandBuffer> cb = [q commandBuffer]; fn(cb); [cb commit]; [cb waitUntilCompleted]; ts.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e3); } }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

}  // namespace

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) + 0);
    NSError* err = nil;
    std::string msrc = read_file_text("exports/cirnomars_v0.4/wedderburn_kernels.metal");
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msrc.c_str()] options:opts error:&err];
    if (!lib) { std::fprintf(stderr, "Metal 4 compile error:\n%s\n", err ? err.localizedDescription.UTF8String : ""); return 1; }
    id<MTLLibrary> dlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kDenseSrc] options:opts error:&err];
    if (!dlib) { std::fprintf(stderr, "Dense MSL error\n"); return 1; }

    std::map<std::string, id<MTLComputePipelineState>> psos;
    auto pso = [&](const std::string& name) {
      auto it = psos.find(name);
      if (it != psos.end()) return it->second;
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
      if (!fn) { std::fprintf(stderr, "Missing fn: %s\n", name.c_str()); std::exit(1); }
      NSError* e = nil;
      id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
      if (!p) { std::fprintf(stderr, "PSO fail: %s\n", name.c_str()); std::exit(1); }
      psos[name] = p;
      return p;
    };
    id<MTLComputePipelineState> p_d16 = [dev newComputePipelineStateWithFunction:[dlib newFunctionWithName:@"dense_m4_f16"] error:&err];
    id<MTLComputePipelineState> p_d32 = [dev newComputePipelineStateWithFunction:[dlib newFunctionWithName:@"dense_m4_f32"] error:&err];

    const WbAlgDesc& cl30 = WB_ALGEBRAS[2];
    auto cl30_spec = wb::make_cl30();
    auto cl30_dec = wb::decompose_wedderburn_orthogonal(cl30_spec);

    std::printf("==================================================================================\n");
    std::printf("  wedderburn-gemm — Phase 4A (v0.4) Minimal Left Spinor-Module Action Cl(3,0) -> C^2\n");
    std::printf("  Bundle : exports/cirnomars_v0.4/ (CONTRACT_VERSION %s, spinor_dim=%u, phi=%.4f)\n",
                WB_CONTRACT_VERSION, cl30.spinor.spinor_real_dim, cl30.spinor.phi_scale);
    std::printf("  Device : %s\n", dev.name.UTF8String);
    std::printf("==================================================================================\n\n");

    // ------------------------------------------------------------------------
    // [1] FP64 Real-Matrix Equivalence, Adjoint Dot & Centered FD Gradcheck
    // ------------------------------------------------------------------------
    std::printf("[1] FP64 Real-Matrix L_spinor(W) Equivalence, Adjoint Dot & Centered FD (13x11x9)\n");
    {
      const uint32_t M = 13, Ks = 11, Ns = 9;
      LocalRng rng(0x400101ULL);
      std::vector<double> X(4 * M * Ks), W(8 * Ks * Ns), dY(4 * M * Ns), Y0(4 * M * Ns), dW0(8 * Ks * Ns);
      for (double& v : X) v = rng.uniform(-0.4, 0.4);
      for (double& v : W) v = rng.uniform(-0.4, 0.4);
      for (double& v : dY) v = rng.uniform(-0.4, 0.4);
      for (double& v : Y0) v = rng.uniform(-0.4, 0.4);
      for (double& v : dW0) v = rng.uniform(-0.4, 0.4);

      std::vector<double> Y(4 * M * Ns), Y1 = Y0, dX(4 * M * Ks), dW(8 * Ks * Ns), dW1 = dW0;
      wb_cpu::wb_spinor_fwd_cl30_fp64(X.data(), W.data(), Y.data(), {M, Ns, Ks, 1.0f, 0.0f});
      wb_cpu::wb_spinor_fwd_cl30_fp64(X.data(), W.data(), Y1.data(), {M, Ns, Ks, 0.73f, 1.0f});
      wb_cpu::wb_spinor_bwd_dX_cl30_fp64(dY.data(), W.data(), dX.data(), {M, Ns, Ks, 1.0f, 0.0f});
      wb_cpu::wb_spinor_bwd_dW_cl30_fp64(X.data(), dY.data(), dW.data(), {M, Ns, Ks, 1.0f, 0.0f});
      wb_cpu::wb_spinor_bwd_dW_cl30_fp64(X.data(), dY.data(), dW1.data(), {M, Ns, Ks, 0.85f, 1.0f});

      // Compare against explicit real matrix multiplication X_real * L_spinor(W)
      std::vector<double> Wp(8 * Ks * Ns);
      wb_cpu::wb_spinor_pack_phi_cl30_fp64(W.data(), Wp.data(), Ks, Ns);
      wb::Mat L_sp = materialize_c2_spinor_matrix(Wp, Ks, Ns);
      wb::Mat X_r(int(M), int(4 * Ks), 0.0);
      for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < 2 * Ks; ++j) {
          X_r(int(m), int(j)) = X[m * (2 * Ks) + j];
          X_r(int(m), int(2 * Ks + j)) = X[size_t(M) * (2 * Ks) + m * (2 * Ks) + j];
        }
      wb::Mat Y_r = wb::matmul(X_r, L_sp);
      std::vector<double> Y_mat(4 * M * Ns);
      for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < 2 * Ns; ++j) {
          Y_mat[m * (2 * Ns) + j] = Y_r(int(m), int(j));
          Y_mat[size_t(M) * (2 * Ns) + m * (2 * Ns) + j] = Y_r(int(m), int(2 * Ns + j));
        }
      double e_mat = max_rel_dd(Y.data(), Y_mat.data(), Y.size());

      double dot_y = dot_dd(dY.data(), Y.data(), Y.size());
      double dot_x = dot_dd(X.data(), dX.data(), X.size());
      double dot_w = dot_dd(W.data(), dW.data(), W.size());
      double e_dot = std::max(std::abs(dot_y - dot_x), std::abs(dot_y - dot_w)) / std::max(1.0, std::abs(dot_y));

      // Centered FD gradcheck on BOTH X and W (12 probes each)
      double e_fd = 0.0;
      const double eps = 1e-4;
      auto eval_loss = [&]() {
        std::vector<double> tmp(4 * M * Ns);
        wb_cpu::wb_spinor_fwd_cl30_fp64(X.data(), W.data(), tmp.data(), {M, Ns, Ks, 1.0f, 0.0f});
        return dot_dd(dY.data(), tmp.data(), tmp.size());
      };
      for (int pr = 0; pr < 12; ++pr) {
        size_t iX = size_t(rng.next() % X.size());
        double oX = X[iX];
        X[iX] = oX + eps; double lp = eval_loss();
        X[iX] = oX - eps; double lm = eval_loss();
        X[iX] = oX;
        e_fd = std::max(e_fd, std::abs((lp - lm) / (2.0 * eps) - dX[iX]) / std::max(1.0, std::abs(dX[iX])));

        size_t iW = size_t(rng.next() % W.size());
        double oW = W[iW];
        W[iW] = oW + eps; lp = eval_loss();
        W[iW] = oW - eps; lm = eval_loss();
        W[iW] = oW;
        e_fd = std::max(e_fd, std::abs((lp - lm) / (2.0 * eps) - dW[iW]) / std::max(1.0, std::abs(dW[iW])));
      }
      bool ok = (e_mat < 1e-13 && e_dot < 1e-13 && e_fd < 1e-10);
      std::printf("  Cl(3,0) -> C^2 FP64 | matEq=%.2e adjointDot=%.2e centeredFD=%.2e [%s]\n\n",
                  e_mat, e_dot, e_fd, ok ? "PASS" : "FAIL");
      check_gate(ok, "Spinor FP64 equivalence/FD failed");
    }

    // ------------------------------------------------------------------------
    // [2] Multi-Core NEON & Metal 4 GPU Spinor Parity (Unaligned 103x99x19)
    //     Direct C^2 SoA, Coalesced float4 AoS S^3 [M,Ks,4], and RM [M,4*Ks]
    // ------------------------------------------------------------------------
    std::printf("[2] NEON & Metal 4 GPU Spinor Parity (Unaligned 103x99x19, C^2 SoA + float4 AoS + RM)\n");
    {
      const uint32_t M = 103, Ks = 99, Ns = 19;
      LocalRng rng(0x400202ULL);
      std::vector<double> Xd(4 * M * Ks), Wd(8 * Ks * Ns), dYd(4 * M * Ns), Y0d(4 * M * Ns), dW0d(8 * Ks * Ns);
      std::vector<float> Xf(4 * M * Ks), Wf(8 * Ks * Ns), dYf(4 * M * Ns), Y0f(4 * M * Ns), dW0f(8 * Ks * Ns);
      for (size_t i = 0; i < Xd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Xd[i] = v; Xf[i] = float(v); }
      for (size_t i = 0; i < Wd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Wd[i] = v; Wf[i] = float(v); }
      for (size_t i = 0; i < dYd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); dYd[i] = v; dYf[i] = float(v); }
      for (size_t i = 0; i < Y0d.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Y0d[i] = v; Y0f[i] = float(v); }
      for (size_t i = 0; i < dW0d.size(); ++i) { double v = rng.uniform(-0.4, 0.4); dW0d[i] = v; dW0f[i] = float(v); }

      std::vector<double> Y_ref(4 * M * Ns), Y1_ref = Y0d, dX_ref(4 * M * Ks), dW1_ref = dW0d;
      wb_cpu::wb_spinor_fwd_cl30_fp64(Xd.data(), Wd.data(), Y_ref.data(), {M, Ns, Ks, 1.0f, 0.0f});
      wb_cpu::wb_spinor_fwd_cl30_fp64(Xd.data(), Wd.data(), Y1_ref.data(), {M, Ns, Ks, 0.73f, 1.0f});
      wb_cpu::wb_spinor_bwd_dX_cl30_fp64(dYd.data(), Wd.data(), dX_ref.data(), {M, Ns, Ks, 1.0f, 0.0f});
      wb_cpu::wb_spinor_bwd_dW_cl30_fp64(Xd.data(), dYd.data(), dW1_ref.data(), {M, Ns, Ks, 0.85f, 1.0f});

      // NEON parity
      std::vector<float> Y_n(4 * M * Ns), Y1_n = Y0f, dX_n(4 * M * Ks), dW1_n = dW0f;
      wb_cpu::wb_spinor_fwd_cl30_neon(Xf.data(), Wf.data(), Y_n.data(), {M, Ns, Ks, 1.0f, 0.0f});
      wb_cpu::wb_spinor_fwd_cl30_neon(Xf.data(), Wf.data(), Y1_n.data(), {M, Ns, Ks, 0.73f, 1.0f});
      wb_cpu::wb_spinor_bwd_dX_cl30_neon(dYf.data(), Wf.data(), dX_n.data(), {M, Ks, Ns, 1.0f, 0.0f});
      wb_cpu::wb_spinor_bwd_dW_cl30_neon(Xf.data(), dYf.data(), dW1_n.data(), {Ks, Ns, M, 0.85f, 1.0f});
      double en_f = max_rel(Y_n.data(), Y_ref.data(), Y_ref.size());
      double en_1 = max_rel(Y1_n.data(), Y1_ref.data(), Y1_ref.size());
      double en_x = max_rel(dX_n.data(), dX_ref.data(), dX_ref.size());
      double en_w = max_rel(dW1_n.data(), dW1_ref.data(), dW1_ref.size());
      bool ok_n = (en_f < 1e-6 && en_1 < 1e-6 && en_x < 1e-6 && en_w < 1e-6);
      std::printf("  NEON     (C^2 SoA) | fwd=%.2e b1=%.2e dX=%.2e dW_b1=%.2e [%s]\n",
                  en_f, en_1, en_x, en_w, ok_n ? "PASS" : "FAIL");
      check_gate(ok_n, "Spinor NEON parity failed");

      // Pack X/Y0/dY into interleaved AoS [M, Ks, 4] (re0, im0, re1, im1) and RM [M, 4*Ks] ([re0|im0|re1|im1])
      auto c2_to_aos = [](const auto& c2, uint32_t R, uint32_t C) {
        using T = typename std::decay<decltype(c2[0])>::type;
        std::vector<T> aos(4 * R * C);
        size_t pl = size_t(R) * 2 * C;
        for (uint32_t r = 0; r < R; ++r)
          for (uint32_t k = 0; k < C; ++k) {
            size_t i = size_t(r) * C + k;
            aos[4 * i + 0] = c2[size_t(r) * 2 * C + 2 * k + 0];
            aos[4 * i + 1] = c2[pl + size_t(r) * 2 * C + 2 * k + 0];
            aos[4 * i + 2] = c2[size_t(r) * 2 * C + 2 * k + 1];
            aos[4 * i + 3] = c2[pl + size_t(r) * 2 * C + 2 * k + 1];
          }
        return aos;
      };
      auto c2_to_rm = [](const auto& c2, uint32_t R, uint32_t C) {
        using T = typename std::decay<decltype(c2[0])>::type;
        std::vector<T> rm(4 * R * C);
        size_t pl = size_t(R) * 2 * C;
        for (uint32_t r = 0; r < R; ++r)
          for (uint32_t k = 0; k < C; ++k) {
            size_t b = size_t(r) * 4 * C + k;
            rm[b + 0 * C] = c2[size_t(r) * 2 * C + 2 * k + 0];
            rm[b + 1 * C] = c2[pl + size_t(r) * 2 * C + 2 * k + 0];
            rm[b + 2 * C] = c2[size_t(r) * 2 * C + 2 * k + 1];
            rm[b + 3 * C] = c2[pl + size_t(r) * 2 * C + 2 * k + 1];
          }
        return rm;
      };

      auto X_aos = c2_to_aos(Xf, M, Ks), Y0_aos = c2_to_aos(Y0f, M, Ns), dY_aos = c2_to_aos(dYf, M, Ns);
      auto Y_aos_ref = c2_to_aos(Y_ref, M, Ns), Y1_aos_ref = c2_to_aos(Y1_ref, M, Ns), dX_aos_ref = c2_to_aos(dX_ref, M, Ks);
      auto X_rm = c2_to_rm(Xf, M, Ks);
      auto Y_rm_ref = c2_to_rm(Y_ref, M, Ns);

      id<MTLBuffer> bXaos = [dev newBufferWithBytes:X_aos.data() length:X_aos.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bXrm  = [dev newBufferWithBytes:X_rm.data() length:X_rm.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdYaos = [dev newBufferWithBytes:dY_aos.data() length:dY_aos.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW    = [dev newBufferWithBytes:Wf.data() length:Wf.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bYaos = [dev newBufferWithLength:Y_aos_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bYrm  = [dev newBufferWithLength:Y_rm_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdXaos = [dev newBufferWithLength:dX_aos_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdW   = [dev newBufferWithLength:dW1_ref.size() * 4 options:MTLResourceStorageModeShared];

      size_t max_sp = std::max({size_t(M) * Ks, size_t(M) * Ns, size_t(Ks) * Ns}) * 4;
      id<MTLBuffer> bXC = [dev newBufferWithLength:max_sp * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdYC = [dev newBufferWithLength:max_sp * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bYC = [dev newBufferWithLength:max_sp * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWphi = [dev newBufferWithLength:8 * Ks * Ns * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdWwb = [dev newBufferWithLength:8 * Ks * Ns * 4 options:MTLResourceStorageModeShared];

      for (int prec = 0; prec < 2; ++prec) {
        const bool fp16 = (prec == 1);
        const std::string ftag = fp16 ? "f16" : "f32";
        const std::string ptag = fp16 ? "m4_fp16" : "fp32";
        const std::string phi_fn = fp16 ? "wb_phi_pack_cl30_f32_to_f16" : "wb_phi_pack_cl30_f32";

        auto run_aos_fwd = [&](float alpha, float beta) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          WbBridgeParams bpX{M, Ks, 4u, 1.0f, 0.0f}, bpY{M, Ns, 4u, alpha, beta};
          uint32_t dW_sz[2] = {Ks, Ns};
          [enc setComputePipelineState:pso("wb_spinor_aos_to_c2_" + ftag)];
          [enc setBuffer:bXaos offset:0 atIndex:0]; [enc setBuffer:bXC offset:0 atIndex:1]; [enc setBytes:&bpX length:sizeof(bpX) atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ks, M));
          [enc setComputePipelineState:pso(phi_fn)];
          [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bWphi offset:0 atIndex:1]; [enc setBytes:dW_sz length:8 atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ns, Ks));
          WbGemmParams gp{M, 2 * Ns, 2 * Ks, 1.0f, 0.0f};
          [enc setComputePipelineState:pso("wb_gemm_fwd_c_" + ptag)];
          [enc setBuffer:bXC offset:0 atIndex:0]; [enc setBuffer:bWphi offset:0 atIndex:1]; [enc setBuffer:bYC offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
          apply_disp(enc, wb_dispatch_spinor_m4(cl30, M, Ns));
          [enc setComputePipelineState:pso("wb_c2_to_spinor_aos_f32")];
          [enc setBuffer:bYC offset:0 atIndex:0]; [enc setBuffer:bYaos offset:0 atIndex:1]; [enc setBytes:&bpY length:sizeof(bpY) atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ns, M));
          [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        };

        run_aos_fwd(1.0f, 0.0f);
        double ef = max_rel(static_cast<const float*>(bYaos.contents), Y_aos_ref.data(), Y_aos_ref.size());
        std::memcpy(bYaos.contents, Y0_aos.data(), Y0_aos.size() * 4);
        run_aos_fwd(0.73f, 1.0f);
        double eb1 = max_rel(static_cast<const float*>(bYaos.contents), Y1_aos_ref.data(), Y1_aos_ref.size());

        // RM bridge check + Bwd dX + Bwd dW (beta=1)
        std::memcpy(bdW.contents, dW0f.data(), dW0f.size() * 4);
        {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          WbBridgeParams bpX{M, Ks, 4u, 1.0f, 0.0f}, bpY{M, Ns, 4u, 1.0f, 0.0f};
          uint32_t dW_sz[2] = {Ks, Ns};
          [enc setComputePipelineState:pso("wb_spinor_rm_to_c2_" + ftag)];
          [enc setBuffer:bXrm offset:0 atIndex:0]; [enc setBuffer:bXC offset:0 atIndex:1]; [enc setBytes:&bpX length:sizeof(bpX) atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ks, M));
          [enc setComputePipelineState:pso(phi_fn)];
          [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bWphi offset:0 atIndex:1]; [enc setBytes:dW_sz length:8 atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ns, Ks));
          WbGemmParams gpf{M, 2 * Ns, 2 * Ks, 1.0f, 0.0f};
          [enc setComputePipelineState:pso("wb_gemm_fwd_c_" + ptag)];
          [enc setBuffer:bXC offset:0 atIndex:0]; [enc setBuffer:bWphi offset:0 atIndex:1]; [enc setBuffer:bYC offset:0 atIndex:2]; [enc setBytes:&gpf length:sizeof(gpf) atIndex:3];
          apply_disp(enc, wb_dispatch_spinor_m4(cl30, M, Ns));
          [enc setComputePipelineState:pso("wb_c2_to_spinor_rm_f32")];
          [enc setBuffer:bYC offset:0 atIndex:0]; [enc setBuffer:bYrm offset:0 atIndex:1]; [enc setBytes:&bpY length:sizeof(bpY) atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ns, M));

          // Bwd dX & Bwd dW
          [enc setComputePipelineState:pso("wb_spinor_aos_to_c2_" + ftag)];
          [enc setBuffer:bdYaos offset:0 atIndex:0]; [enc setBuffer:bdYC offset:0 atIndex:1]; [enc setBytes:&bpY length:sizeof(bpY) atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ns, M));
          WbGemmParams gpx{M, 2 * Ks, 2 * Ns, 1.0f, 0.0f};
          [enc setComputePipelineState:pso("wb_gemm_bwd_dA_c_" + ptag)];
          [enc setBuffer:bdYC offset:0 atIndex:0]; [enc setBuffer:bWphi offset:0 atIndex:1]; [enc setBuffer:bYC offset:0 atIndex:2]; [enc setBytes:&gpx length:sizeof(gpx) atIndex:3];
          apply_disp(enc, wb_dispatch_spinor_m4(cl30, M, Ks));
          [enc setComputePipelineState:pso("wb_c2_to_spinor_aos_f32")];
          [enc setBuffer:bYC offset:0 atIndex:0]; [enc setBuffer:bdXaos offset:0 atIndex:1]; [enc setBytes:&bpX length:sizeof(bpX) atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ks, M));

          WbGemmParams gpw{2 * Ks, 2 * Ns, M, 1.0f, 0.0f};
          [enc setComputePipelineState:pso("wb_gemm_bwd_dB_c_" + ptag)];
          [enc setBuffer:bXC offset:0 atIndex:0]; [enc setBuffer:bdYC offset:0 atIndex:1]; [enc setBuffer:bdWwb offset:0 atIndex:2]; [enc setBytes:&gpw length:sizeof(gpw) atIndex:3];
          apply_disp(enc, wb_dispatch_spinor_dW_m4(cl30, Ks, Ns));
          WbGemmParams upw{Ks, Ns, 0u, 0.85f, 1.0f};
          [enc setComputePipelineState:pso("wb_wbunpack_cl30_f32")];
          [enc setBuffer:bdWwb offset:0 atIndex:0]; [enc setBuffer:bdW offset:0 atIndex:1]; [enc setBytes:&upw length:sizeof(upw) atIndex:2];
          apply_disp(enc, wb_dispatch_2d(Ns, Ks));
          [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        double erm = max_rel(static_cast<const float*>(bYrm.contents), Y_rm_ref.data(), Y_rm_ref.size());
        double edx = max_rel(static_cast<const float*>(bdXaos.contents), dX_aos_ref.data(), dX_aos_ref.size());
        double edw = max_rel(static_cast<const float*>(bdW.contents), dW1_ref.data(), dW1_ref.size());
        double tol = fp16 ? 2e-3 : 1e-6;
        bool ok = (ef < tol && eb1 < tol && erm < tol && edx < tol && edw < tol);
        std::printf("  Metal 4 %-7s | AoS_fwd=%.2e b1=%.2e RM_fwd=%.2e dX=%.2e dW_b1=%.2e [%s]\n",
                    ptag.c_str(), ef, eb1, erm, edx, edw, ok ? "PASS" : "FAIL");
        check_gate(ok, "Spinor Metal 4 parity failed");
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [3] Blind O(8)-Scrambled Cl(3,0)_rot -> C^2 End-to-End GPU Proof
    // ------------------------------------------------------------------------
    std::printf("[3] Blind O(8)-Scrambled Cl(3,0)_rot -> C^2 End-to-End Metal 4 Proof (103x99x19)\n");
    {
      wb::AlgebraSpec c_sp = wb::make_complex();
      wb::AlgebraSpec rot_sp = wb::rotate_basis(wb::make_cl30(), wb::random_orthogonal(8, 0x5C8A0404ULL));
      auto c_dec = wb::decompose_wedderburn_orthogonal(c_sp);
      auto r_dec = wb::decompose_wedderburn_orthogonal(rot_sp);
      std::vector<wb::CodegenTarget> jts = {
          {"c", c_sp, c_dec, wb::compile_bilinear_plan(c_sp, c_dec, wb::LoweringMode::STABLE), wb::compile_bilinear_plan(c_sp, c_dec, wb::LoweringMode::MIN_MUL)},
          {"cl_rot", rot_sp, r_dec, wb::compile_bilinear_plan(rot_sp, r_dec, wb::LoweringMode::STABLE), wb::compile_bilinear_plan(rot_sp, r_dec, wb::LoweringMode::MIN_MUL)},
      };
      std::string jmsl = wb::emit_wedderburn_kernels_metal(jts);
      id<MTLLibrary> jlib = [dev newLibraryWithSource:[NSString stringWithUTF8String:jmsl.c_str()] options:opts error:&err];
      if (!jlib) { std::fprintf(stderr, "Scrambled JIT error: %s\n", err ? err.localizedDescription.UTF8String : ""); return 1; }
      auto jpso = [&](const std::string& nm) {
        return [dev newComputePipelineStateWithFunction:[jlib newFunctionWithName:[NSString stringWithUTF8String:nm.c_str()]] error:nil];
      };

      const uint32_t M = 103, Ks = 99, Ns = 19;
      LocalRng rng(0x400303ULL);
      std::vector<double> Xd(4 * M * Ks), Wd(8 * Ks * Ns), dYd(4 * M * Ns);
      std::vector<float> Xf(4 * M * Ks), Wf(8 * Ks * Ns), dYf(4 * M * Ns);
      for (size_t i = 0; i < Xd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Xd[i] = v; Xf[i] = float(v); }
      for (size_t i = 0; i < Wd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); Wd[i] = v; Wf[i] = float(v); }
      for (size_t i = 0; i < dYd.size(); ++i) { double v = rng.uniform(-0.4, 0.4); dYd[i] = v; dYf[i] = float(v); }

      // Reference Phi(W) = alpha * F * W in FP64 directly from r_dec
      const size_t plW = size_t(Ks) * Ns;
      std::vector<double> Wphi_d(8 * plW, 0.0);
      for (uint32_t r = 0; r < Ks; ++r)
        for (uint32_t c = 0; c < Ns; ++c) {
          for (int comp = 0; comp < 2; ++comp)
            for (int p = 0; p < 2; ++p)
              for (int q = 0; q < 2; ++q) {
                int row = comp * 4 + p * 2 + q;
                double s = 0.0;
                for (int i = 0; i < 8; ++i) s += r_dec.blocks[0].scale_alpha * r_dec.F(row, i) * Wd[i * plW + r * Ns + c];
                Wphi_d[comp * 4 * plW + (2 * r + p) * (2 * Ns) + (2 * c + q)] = s;
              }
        }
      std::vector<double> Y_ref(4 * M * Ns), dX_ref(4 * M * Ks), dWphi_ref(8 * plW), dW_ref(8 * plW, 0.0);
      wb_cpu::wb_gemm_fwd_c_fp64(Xd.data(), Wphi_d.data(), Y_ref.data(), {M, 2 * Ns, 2 * Ks, 1.0f, 0.0f});
      wb_cpu::wb_gemm_bwd_dA_c_fp64(dYd.data(), Wphi_d.data(), dX_ref.data(), {M, 2 * Ns, 2 * Ks, 1.0f, 0.0f});
      wb_cpu::wb_gemm_bwd_dB_c_fp64(Xd.data(), dYd.data(), dWphi_ref.data(), {M, 2 * Ns, 2 * Ks, 1.0f, 0.0f});
      for (uint32_t r = 0; r < Ks; ++r)
        for (uint32_t c = 0; c < Ns; ++c)
          for (int i = 0; i < 8; ++i) {
            double s = 0.0;
            for (int comp = 0; comp < 2; ++comp)
              for (int p = 0; p < 2; ++p)
                for (int q = 0; q < 2; ++q) {
                  int row = comp * 4 + p * 2 + q;
                  s += r_dec.blocks[0].scale_alpha * r_dec.F(row, i) * dWphi_ref[comp * 4 * plW + (2 * r + p) * (2 * Ns) + (2 * c + q)];
                }
            dW_ref[i * plW + r * Ns + c] = s;
          }

      id<MTLBuffer> bX = [dev newBufferWithBytes:Xf.data() length:Xf.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdY = [dev newBufferWithBytes:dYf.data() length:dYf.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW = [dev newBufferWithBytes:Wf.data() length:Wf.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWphi = [dev newBufferWithLength:8 * plW * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bY = [dev newBufferWithLength:Y_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdX = [dev newBufferWithLength:dX_ref.size() * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdWwb = [dev newBufferWithLength:8 * plW * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bdW = [dev newBufferWithLength:8 * plW * 4 options:MTLResourceStorageModeShared];
      {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t dW_sz[2] = {Ks, Ns};
        [enc setComputePipelineState:jpso("wb_phi_pack_cl_rot_f32")];
        [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bWphi offset:0 atIndex:1]; [enc setBytes:dW_sz length:8 atIndex:2];
        apply_disp(enc, wb_dispatch_2d(Ns, Ks));
        WbGemmParams gpf{M, 2 * Ns, 2 * Ks, 1.0f, 0.0f}, gpx{M, 2 * Ks, 2 * Ns, 1.0f, 0.0f}, gpw{2 * Ks, 2 * Ns, M, 1.0f, 0.0f}, upw{Ks, Ns, 0u, 1.0f, 0.0f};
        [enc setComputePipelineState:jpso("wb_gemm_fwd_c_fp32")];
        [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bWphi offset:0 atIndex:1]; [enc setBuffer:bY offset:0 atIndex:2]; [enc setBytes:&gpf length:sizeof(gpf) atIndex:3];
        apply_disp(enc, wb_dispatch_m4(M, 2 * Ns, 2));
        [enc setComputePipelineState:jpso("wb_gemm_bwd_dA_c_fp32")];
        [enc setBuffer:bdY offset:0 atIndex:0]; [enc setBuffer:bWphi offset:0 atIndex:1]; [enc setBuffer:bdX offset:0 atIndex:2]; [enc setBytes:&gpx length:sizeof(gpx) atIndex:3];
        apply_disp(enc, wb_dispatch_m4(M, 2 * Ks, 2));
        [enc setComputePipelineState:jpso("wb_gemm_bwd_dB_c_fp32")];
        [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bdY offset:0 atIndex:1]; [enc setBuffer:bdWwb offset:0 atIndex:2]; [enc setBytes:&gpw length:sizeof(gpw) atIndex:3];
        apply_disp(enc, wb_dispatch_m4(2 * Ks, 2 * Ns, 2));
        [enc setComputePipelineState:jpso("wb_wbunpack_cl_rot_f32")];
        [enc setBuffer:bdWwb offset:0 atIndex:0]; [enc setBuffer:bdW offset:0 atIndex:1]; [enc setBytes:&upw length:sizeof(upw) atIndex:2];
        apply_disp(enc, wb_dispatch_2d(Ns, Ks));
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
      }
      double ef = max_rel(static_cast<const float*>(bY.contents), Y_ref.data(), Y_ref.size());
      double ex = max_rel(static_cast<const float*>(bdX.contents), dX_ref.data(), dX_ref.size());
      double ew = max_rel(static_cast<const float*>(bdW.contents), dW_ref.data(), dW_ref.size());
      bool ok = (ef < 1e-6 && ex < 1e-6 && ew < 1e-6);
      std::printf("  Cl(3,0)_rot -> C^2 (sig=%s) | fwd=%.2e dX=%.2e dW=%.2e [%s]\n\n",
                  r_dec.signature().c_str(), ef, ex, ew, ok ? "PASS" : "FAIL");
      check_gate(ok, "Scrambled Cl(3,0)_rot spinor GPU failed");
    }

    // ------------------------------------------------------------------------
    // [4] C4-POLAR-SPINOR Parity (Sq/Tl/Wd/Zero) vs Dense FP64 PolarNS5(L_spinor(W))
    // ------------------------------------------------------------------------
    std::printf("[4] C4-POLAR-SPINOR Parity (Cl(3,0) -> C^2, s_0 = 2||W||_F) vs Dense FP64 PolarNS5(L_spinor)\n");
    {
      struct PS { const char* name; uint32_t Ks, Ns; bool is_zero; };
      std::vector<PS> pshapes = {{"Sq(17x17)", 17, 17, false}, {"Tl(23x13)", 23, 13, false}, {"Wd(13x23)", 13, 23, false}, {"Zero(9x9)", 9, 9, true}};
      LocalRng rng(0x400404ULL);
      for (const auto& ps : pshapes) {
        const size_t total = 8UL * ps.Ks * ps.Ns;
        const uint32_t r = std::min(ps.Ks, ps.Ns);
        const size_t rr = 8UL * r * r;
        std::vector<float> Wf(total, 0.0f);
        std::vector<double> Wd(total, 0.0);
        if (!ps.is_zero) for (size_t i = 0; i < total; ++i) { Wf[i] = float(rng.uniform(-0.35, 0.35)); Wd[i] = Wf[i]; }

        std::vector<double> Wphi_d(total);
        wb_cpu::wb_spinor_pack_phi_cl30_fp64(Wd.data(), Wphi_d.data(), ps.Ks, ps.Ns);
        wb::Mat L_sp = materialize_c2_spinor_matrix(Wphi_d, ps.Ks, ps.Ns);
        wb::Mat Y_dense = wb::polar_ns5_dense(L_sp, 1e-7);
        std::vector<double> U_ref = project_c2_spinor_to_cl30(cl30_dec, Y_dense, ps.Ks, ps.Ns);

        std::vector<float> U_neon(total, 0.0f);
        wb_cpu::wb_spinor_polar_ns5_cl30_f32(Wf.data(), U_neon.data(), ps.Ks, ps.Ns);
        double e_neon = rel_l2(U_neon.data(), U_ref.data(), total);

        id<MTLBuffer> bW = [dev newBufferWithBytes:Wf.data() length:total * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bU = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPart = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSumSq = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXn = [dev newBufferWithLength:total * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA2 = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM = [dev newBufferWithLength:rr * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bX16 = [dev newBufferWithLength:total * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA16 = [dev newBufferWithLength:rr * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bM16 = [dev newBufferWithLength:rr * 2 options:MTLResourceStorageModeShared];

        auto run_sp_polar = [&](bool use_fp16) {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          uint32_t tot32 = uint32_t(total), rr32 = uint32_t(rr);
          WbDispatchSpec sp_p = wb_dispatch_sum_sq_part(tot32);
          uint32_t n_part = sp_p.grid.x;
          [e setComputePipelineState:pso("wb_sum_sq_part_f32")];
          [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bPart offset:0 atIndex:1]; [e setBytes:&tot32 length:4 atIndex:2];
          apply_disp(e, sp_p);
          [e setComputePipelineState:pso("wb_sum_sq_final_f32")];
          [e setBuffer:bPart offset:0 atIndex:0]; [e setBuffer:bSumSq offset:0 atIndex:1]; [e setBytes:&n_part length:4 atIndex:2];
          apply_disp(e, wb_dispatch_sum_sq_final());
          WbPolarPackParams pp{ps.Ks, ps.Ns, 1e-7f};
          [e setComputePipelineState:pso("wb_spinor_polar_pack_cl30_f32")];
          [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1]; [e setBuffer:bSumSq offset:0 atIndex:2]; [e setBytes:&pp length:sizeof(pp) atIndex:3];
          apply_disp(e, wb_dispatch_2d(ps.Ns, ps.Ks));

          const std::string ptag = use_fp16 ? "m4_fp16" : "fp32";
          const uint32_t bK = 2 * ps.Ks, bN = 2 * ps.Ns, br = 2 * r;
          for (int it = 0; it < 5; ++it) {
            id<MTLBuffer> curX = (it % 2 == 0) ? bX : bXn;
            id<MTLBuffer> nxtX = (it % 2 == 0) ? bXn : bX;
            if (use_fp16) {
              [e setComputePipelineState:pso("wb_cast_f32_to_f16")];
              [e setBuffer:curX offset:0 atIndex:0]; [e setBuffer:bX16 offset:0 atIndex:1]; [e setBytes:&tot32 length:4 atIndex:2];
              apply_disp(e, wb_dispatch_1d(tot32));
            }
            id<MTLBuffer> xIn = use_fp16 ? bX16 : curX;
            if (bK <= bN) {
              WbGemmParams gp{bK, bK, bN, 1.0f, 0.0f};
              [e setComputePipelineState:pso("wb_gemm_bwd_dA_c_" + ptag)];
              [e setBuffer:xIn offset:0 atIndex:0]; [e setBuffer:xIn offset:0 atIndex:1]; [e setBuffer:bA offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
              apply_disp(e, wb_dispatch_m4(bK, bK, 2));
            } else {
              WbGemmParams gp{bN, bN, bK, 1.0f, 0.0f};
              [e setComputePipelineState:pso("wb_gemm_bwd_dB_c_" + ptag)];
              [e setBuffer:xIn offset:0 atIndex:0]; [e setBuffer:xIn offset:0 atIndex:1]; [e setBuffer:bA offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
              apply_disp(e, wb_dispatch_m4(bN, bN, 2));
            }
            if (use_fp16) {
              [e setComputePipelineState:pso("wb_cast_f32_to_f16")];
              [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bA16 offset:0 atIndex:1]; [e setBytes:&rr32 length:4 atIndex:2];
              apply_disp(e, wb_dispatch_1d(rr32));
            }
            id<MTLBuffer> aIn = use_fp16 ? bA16 : bA;
            WbGemmParams gp2{br, br, br, 1.0f, 0.0f};
            [e setComputePipelineState:pso("wb_gemm_fwd_c_" + ptag)];
            [e setBuffer:aIn offset:0 atIndex:0]; [e setBuffer:aIn offset:0 atIndex:1]; [e setBuffer:bA2 offset:0 atIndex:2]; [e setBytes:&gp2 length:sizeof(gp2) atIndex:3];
            apply_disp(e, wb_dispatch_m4(br, br, 2));
            WbAxpbyParams ap{rr32, -4.7750f, 2.0315f}, cp{tot32, 3.4445f, 0.0f};
            [e setComputePipelineState:pso("wb_axpby_f32")];
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bA2 offset:0 atIndex:1]; [e setBuffer:bM offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
            apply_disp(e, wb_dispatch_1d(rr32));
            if (use_fp16) {
              [e setComputePipelineState:pso("wb_cast_f32_to_f16")];
              [e setBuffer:bM offset:0 atIndex:0]; [e setBuffer:bM16 offset:0 atIndex:1]; [e setBytes:&rr32 length:4 atIndex:2];
              apply_disp(e, wb_dispatch_1d(rr32));
            }
            id<MTLBuffer> mIn = use_fp16 ? bM16 : bM;
            [e setComputePipelineState:pso("wb_axpby_f32")];
            [e setBuffer:curX offset:0 atIndex:0]; [e setBuffer:curX offset:0 atIndex:1]; [e setBuffer:nxtX offset:0 atIndex:2]; [e setBytes:&cp length:sizeof(cp) atIndex:3];
            apply_disp(e, wb_dispatch_1d(tot32));
            if (bK <= bN) {
              WbGemmParams gp3{bK, bN, bK, 1.0f, 1.0f};
              [e setComputePipelineState:pso("wb_gemm_fwd_c_" + ptag)];
              [e setBuffer:mIn offset:0 atIndex:0]; [e setBuffer:xIn offset:0 atIndex:1]; [e setBuffer:nxtX offset:0 atIndex:2]; [e setBytes:&gp3 length:sizeof(gp3) atIndex:3];
              apply_disp(e, wb_dispatch_m4(bK, bN, 2));
            } else {
              WbGemmParams gp3{bK, bN, bN, 1.0f, 1.0f};
              [e setComputePipelineState:pso("wb_gemm_fwd_c_" + ptag)];
              [e setBuffer:xIn offset:0 atIndex:0]; [e setBuffer:mIn offset:0 atIndex:1]; [e setBuffer:nxtX offset:0 atIndex:2]; [e setBytes:&gp3 length:sizeof(gp3) atIndex:3];
              apply_disp(e, wb_dispatch_m4(bK, bN, 2));
            }
          }
          WbGemmParams up{ps.Ks, ps.Ns, 0u, 1.0f, 0.0f};
          [e setComputePipelineState:pso("wb_polar_unpack_cl30_f32")];
          [e setBuffer:bXn offset:0 atIndex:0]; [e setBuffer:bU offset:0 atIndex:1]; [e setBytes:&up length:sizeof(up) atIndex:2];
          apply_disp(e, wb_dispatch_2d(ps.Ns, ps.Ks));
          [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
          return rel_l2(static_cast<const float*>(bU.contents), U_ref.data(), total);
        };

        double e_g32 = run_sp_polar(false);
        double e_g16 = run_sp_polar(true);
        // Exact GPU_FP32/NEON relL2 < 1e-5; pure 5-step FP16 relL2 < 5e-3 (same intrinsic quintic FP16 floor as Exp 004)
        bool ok = (e_neon < 1e-5 && e_g32 < 1e-5 && e_g16 < 5e-3);
        std::printf("  Cl30->C^2 %-9s | relL2: NEON=%.2e | GPU_FP32=%.2e | GPU_FP16=%.2e [%s]\n",
                    ps.name, e_neon, e_g32, e_g16, ok ? "PASS" : "FAIL");
        check_gate(ok, std::string("Spinor PolarNS5 failed: ") + ps.name);
      }
      std::printf("\n");
    }

    // ------------------------------------------------------------------------
    // [5] Complete S^3 (D=4H) Expressivity-vs-Speed Benchmark Ladder (BT=6144)
    //     Dense (1x) vs Cl(3,0)->C^2 (2x, GL(2,C)) vs H (4x, SU(2)) vs Regular Cl(3,0) (8x)
    // ------------------------------------------------------------------------
    std::printf("[5] Complete S^3 (D=4H) Expressivity-vs-Speed Ladder (BT=6144, Metal 4 FP16 & FP32)\n");
    {
      for (uint32_t D : {1344U, 2688U}) {
        @autoreleasepool {
        const uint32_t BT = 6144;
        const uint32_t Ks = D / 4;  // S^3 spinor count
        const uint32_t Ka8 = D / 8; // Regular Cl(3,0) count
        id<MTLBuffer> bAd16 = [dev newBufferWithLength:size_t(BT) * D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBd16 = [dev newBufferWithLength:size_t(D) * D * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bAd32 = [dev newBufferWithLength:size_t(BT) * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBd32 = [dev newBufferWithLength:size_t(D) * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCd32 = [dev newBufferWithLength:size_t(BT) * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXaos = [dev newBufferWithLength:size_t(BT) * D * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bYaos = [dev newBufferWithLength:size_t(BT) * D * 4 options:MTLResourceStorageModeShared];
        std::memset(bAd16.contents, 0x38, size_t(BT) * D * 2);
        std::memset(bBd16.contents, 0x38, size_t(D) * D * 2);
        std::memset(bAd32.contents, 0x3E, size_t(BT) * D * 4);
        std::memset(bBd32.contents, 0x3E, size_t(D) * D * 4);
        std::memset(bXaos.contents, 0x3E, size_t(BT) * D * 4);

        DenseDims dd{int(BT), int(D), int(D)};
        double ms_d16 = med_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:p_d16];
          [e setBuffer:bAd16 offset:0 atIndex:0]; [e setBuffer:bBd16 offset:0 atIndex:1]; [e setBuffer:bCd32 offset:0 atIndex:2]; [e setBytes:&dd length:sizeof(dd) atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake((D+63)/64, (BT+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [e endEncoding];
        });
        double ms_d32 = med_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:p_d32];
          [e setBuffer:bAd32 offset:0 atIndex:0]; [e setBuffer:bBd32 offset:0 atIndex:1]; [e setBuffer:bCd32 offset:0 atIndex:2]; [e setBytes:&dd length:sizeof(dd) atIndex:3];
          [e dispatchThreadgroups:MTLSizeMake((D+63)/64, (BT+63)/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          [e endEncoding];
        });

        // Cl(3,0) -> C^2 (Persistent C^2 SoA + float4 AoS bridge)
        id<MTLComputePipelineState> p_cf16 = pso("wb_gemm_fwd_c_m4_fp16");
        id<MTLComputePipelineState> p_cf32 = pso("wb_gemm_fwd_c_fp32");
        id<MTLComputePipelineState> p_hf16 = pso("wb_gemm_fwd_h_m4_fp16");
        id<MTLComputePipelineState> p_a2c  = pso("wb_spinor_aos_to_c2_f16");
        id<MTLComputePipelineState> p_c2a  = pso("wb_c2_to_spinor_aos_f32");

        double ms_c2_persist16 = med_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          WbGemmParams gp{BT, 2 * Ks, 2 * Ks, 1.0f, 0.0f};
          [e setComputePipelineState:p_cf16];
          [e setBuffer:bAd16 offset:0 atIndex:0]; [e setBuffer:bBd16 offset:0 atIndex:1]; [e setBuffer:bCd32 offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
          apply_disp(e, wb_dispatch_m4(BT, 2 * Ks, 2));
          [e endEncoding];
        });
        double ms_c2_aos16 = med_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          WbBridgeParams bp{BT, Ks, 4u, 1.0f, 0.0f};
          WbGemmParams gp{BT, 2 * Ks, 2 * Ks, 1.0f, 0.0f};
          [e setComputePipelineState:p_a2c];
          [e setBuffer:bXaos offset:0 atIndex:0]; [e setBuffer:bAd16 offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
          apply_disp(e, wb_dispatch_2d(Ks, BT));
          [e setComputePipelineState:p_cf16];
          [e setBuffer:bAd16 offset:0 atIndex:0]; [e setBuffer:bBd16 offset:0 atIndex:1]; [e setBuffer:bCd32 offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
          apply_disp(e, wb_dispatch_m4(BT, 2 * Ks, 2));
          [e setComputePipelineState:p_c2a];
          [e setBuffer:bCd32 offset:0 atIndex:0]; [e setBuffer:bYaos offset:0 atIndex:1]; [e setBytes:&bp length:sizeof(bp) atIndex:2];
          apply_disp(e, wb_dispatch_2d(Ks, BT));
          [e endEncoding];
        });
        double ms_c2_persist32 = med_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          WbGemmParams gp{BT, 2 * Ks, 2 * Ks, 1.0f, 0.0f};
          [e setComputePipelineState:p_cf32];
          [e setBuffer:bAd32 offset:0 atIndex:0]; [e setBuffer:bBd32 offset:0 atIndex:1]; [e setBuffer:bCd32 offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
          apply_disp(e, wb_dispatch_m4(BT, 2 * Ks, 2));
          [e endEncoding];
        });
        double ms_h_persist16 = med_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          WbGemmParams gp{BT, Ks, Ks, 1.0f, 0.0f};
          [e setComputePipelineState:p_hf16];
          [e setBuffer:bAd16 offset:0 atIndex:0]; [e setBuffer:bBd16 offset:0 atIndex:1]; [e setBuffer:bCd32 offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
          apply_disp(e, wb_dispatch_m4(BT, Ks, 4));
          [e endEncoding];
        });
        double ms_cl8_persist16 = med_gpu_ms(q, 5, 15, ^(id<MTLCommandBuffer> cb) {
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          WbGemmParams gp{2 * BT, 2 * Ka8, 2 * Ka8, 1.0f, 0.0f};
          [e setComputePipelineState:p_cf16];
          [e setBuffer:bAd16 offset:0 atIndex:0]; [e setBuffer:bBd16 offset:0 atIndex:1]; [e setBuffer:bCd32 offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
          apply_disp(e, wb_dispatch_m4(2 * BT, 2 * Ka8, 2));
          [e endEncoding];
        });

        double wt_dense_mb = double(size_t(D) * D) / (1024.0 * 1024.0);
        std::printf("  --- Width D=%u (BT=%u, %u S^3 spinors, Dense INT8 Wt=%.2f MiB) ---\n", D, BT, Ks, wt_dense_mb);
        std::printf("    Dense Real      (1x Wt, %.2f MiB) | M4 FP16=%.3f ms (1.00x) | M4 FP32=%.3f ms\n", wt_dense_mb, ms_d16, ms_d32);
        std::printf("    Cl(3,0)->C^2    (2x Wt, %.2f MiB) | Persist=%.3f ms (%.2fx) | AoS-Bridge=%.3f ms (%.2fx) | FP32=%.3f ms (%.2fx)\n",
                    wt_dense_mb / 2.0, ms_c2_persist16, ms_d16 / ms_c2_persist16, ms_c2_aos16, ms_d16 / ms_c2_aos16, ms_c2_persist32, ms_d32 / ms_c2_persist32);
        std::printf("    Quaternion H    (4x Wt, %.2f MiB) | Persist=%.3f ms (%.2fx)\n", wt_dense_mb / 4.0, ms_h_persist16, ms_d16 / ms_h_persist16);
        std::printf("    Regular Cl(3,0) (8x Wt, %.2f MiB) | Persist=%.3f ms (%.2fx)\n", wt_dense_mb / 8.0, ms_cl8_persist16, ms_d16 / ms_cl8_persist16);
        }
      }
    }

    std::printf("\n==================================================================================\n");
    if (g_failures == 0) {
      std::printf("  ALL PHASE 4A (v0.4) MINIMAL LEFT SPINOR-MODULE GATES PASSED (0 failures)\n");
    } else {
      std::printf("  FAILED: %d gate failure(s)\n", g_failures);
    }
    std::printf("==================================================================================\n");
    return (g_failures == 0) ? 0 : 1;
  }
}
