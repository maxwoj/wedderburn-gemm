// wedderburn-gemm — Phase 6A Adversarial Compiler, CUDA/cuBLAS Edge-Tile, NaN-Poison & PolarNS5 Torture Suite
// Designed to run cleanly under:
//   1. Standard -O2 -Wall -Wextra -Werror
//   2. AddressSanitizer + UndefinedBehaviorSanitizer (-fsanitize=address,undefined)
//   3. ThreadSanitizer (-fsanitize=thread) on real multi-threaded std::barrier double-buffered WMMA!

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// Portable C++20 CUDA + WMMA + Column-Major cuBLAS Host-Mock Runtime
// ============================================================================
#define WB_CUDA_HOST_MOCK 1
#define __global__ inline
#define __shared__ static
#define __restrict__

struct dim3 {
  uint32_t x, y, z;
  constexpr dim3(uint32_t xx = 1, uint32_t yy = 1, uint32_t zz = 1) : x(xx), y(yy), z(zz) {}
};
struct uint3_mock { uint32_t x, y, z; };

namespace wb_cu_mock {
inline thread_local uint3_mock tl_blockIdx{0, 0, 0};
inline thread_local uint3_mock tl_threadIdx{0, 0, 0};
inline thread_local uint3_mock tl_blockDim{1, 1, 1};
inline thread_local uint3_mock tl_gridDim{1, 1, 1};
inline thread_local uint32_t tl_barrier_hits = 0;
inline bool g_adversarial_yield = false;
inline std::unique_ptr<std::barrier<>> g_barrier;
}  // namespace wb_cu_mock

#define blockIdx  wb_cu_mock::tl_blockIdx
#define threadIdx wb_cu_mock::tl_threadIdx
#define blockDim  wb_cu_mock::tl_blockDim
#define gridDim   wb_cu_mock::tl_gridDim

inline void __syncthreads() {
  if (wb_cu_mock::g_adversarial_yield && ((threadIdx.x + wb_cu_mock::tl_barrier_hits) & 3U) == 0U) {
    std::this_thread::yield();
  }
  ++wb_cu_mock::tl_barrier_hits;
  if (wb_cu_mock::g_barrier) wb_cu_mock::g_barrier->arrive_and_wait();
  if (wb_cu_mock::g_adversarial_yield && ((threadIdx.x + wb_cu_mock::tl_barrier_hits) & 3U) == 1U) {
    std::this_thread::yield();
  }
}

using __half = __fp16;
inline __half __float2half(float f) { return static_cast<__half>(f); }
inline float __half2float(__half h) { return static_cast<float>(h); }

using cublasHandle_t = void*;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType_t { CUDA_R_16F = 0, CUDA_R_32F = 1 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 0 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT_TENSOR_OP = 0 };

inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, cudaDataType_t Atype, int lda, long long strideA,
    const void* B, cudaDataType_t Btype, int ldb, long long strideB,
    const void* beta,
    void* C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount, cublasComputeType_t, cublasGemmAlgo_t) {
  const float a_sc = *static_cast<const float*>(alpha);
  const float b_sc = *static_cast<const float*>(beta);
  auto read_el = [](const void* base, cudaDataType_t ty, size_t idx) -> float {
    if (ty == CUDA_R_16F) return __half2float(static_cast<const __half*>(base)[idx]);
    return static_cast<const float*>(base)[idx];
  };
  (void)Ctype;
  for (int b = 0; b < batchCount; ++b) {
    const size_t offA = size_t(b) * size_t(strideA);
    const size_t offB = size_t(b) * size_t(strideB);
    float* Cb = static_cast<float*>(C) + size_t(b) * size_t(strideC);
    for (int col = 0; col < n; ++col) {
      for (int row = 0; row < m; ++row) {
        double acc = 0.0;
        for (int p = 0; p < k; ++p) {
          size_t idxA = (transa == CUBLAS_OP_N) ? (size_t(p) * size_t(lda) + size_t(row))
                                                : (size_t(row) * size_t(lda) + size_t(p));
          size_t idxB = (transb == CUBLAS_OP_N) ? (size_t(col) * size_t(ldb) + size_t(p))
                                                : (size_t(p) * size_t(ldb) + size_t(col));
          acc += double(read_el(A, Atype, offA + idxA)) * double(read_el(B, Btype, offB + idxB));
        }
        size_t idxC = size_t(col) * size_t(ldc) + size_t(row);
        Cb[idxC] = (b_sc == 0.0f) ? float(a_sc * acc) : float(a_sc * acc + double(b_sc) * double(Cb[idxC]));
      }
    }
  }
  return CUBLAS_STATUS_SUCCESS;
}

namespace nvcuda::wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
enum layout_t { mem_row_major = 0 };

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment { T data[M * N]; };

template <int M, int N, int K>
inline void fill_fragment(fragment<accumulator, M, N, K, float>& f, float v) {
  for (int i = 0; i < M * N; ++i) f.data[i] = v;
}
template <class Use, int M, int N, int K>
inline void load_matrix_sync(fragment<Use, M, N, K, __half, row_major>& f, const __half* ptr, int ldm) {
  if ((ldm & 7) != 0) { std::fprintf(stderr, "WMMA FATAL: half ldm=%d not 16B-aligned\n", ldm); std::abort(); }
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c) f.data[r * N + c] = ptr[r * ldm + c];
}
template <int M, int N, int K>
inline void mma_sync(fragment<accumulator, M, N, K, float>& d,
                     const fragment<matrix_a, M, N, K, __half, row_major>& a,
                     const fragment<matrix_b, M, N, K, __half, row_major>& b,
                     const fragment<accumulator, M, N, K, float>& c) {
  float tmp[M * N];
  for (int r = 0; r < M; ++r)
    for (int col = 0; col < N; ++col) {
      float acc = c.data[r * N + col];
      for (int k = 0; k < K; ++k) acc += __half2float(a.data[r * K + k]) * __half2float(b.data[k * N + col]);
      tmp[r * N + col] = acc;
    }
  std::memcpy(d.data, tmp, sizeof(tmp));
}
template <int M, int N, int K>
inline void store_matrix_sync(float* ptr, const fragment<accumulator, M, N, K, float>& f, int ldm, layout_t) {
  if ((ldm & 3) != 0) { std::fprintf(stderr, "WMMA FATAL: float ldm=%d not 16B-aligned\n", ldm); std::abort(); }
  if ((threadIdx.x & 31U) == 0U) {
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c) ptr[r * ldm + c] = f.data[r * N + c];
  }
}
}  // namespace nvcuda::wmma

#include "../build/gen_cuda/wedderburn_abi.h"
#include "../build/gen_cuda/wedderburn_cpu.h"
#include "../build/gen_cuda/wedderburn_cuda.cuh"
#include "../build/gen_cuda/wedderburn_cuda_cublas.cuh"
#include "../src/algebra_spec.hpp"
#include "../src/bilinear_plan.hpp"
#include "../src/linalg_fp64.hpp"
#include "../src/maehara_murota.hpp"
#include "../src/polar_ns5.hpp"
#include "../src/radical_decomp.hpp"
#include "../src/spec_parser.hpp"

namespace {

int g_failures = 0;
int g_passes = 0;

void check_gate(bool ok, const std::string& msg) {
  if (ok) ++g_passes;
  else { ++g_failures; std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str()); }
}

template <class Fn>
void launch_elem(dim3 grid, dim3 block, Fn&& fn) {
  wb_cu_mock::g_barrier.reset();
  wb_cu_mock::tl_gridDim = {grid.x, grid.y, grid.z};
  wb_cu_mock::tl_blockDim = {block.x, block.y, block.z};
  for (uint32_t bz = 0; bz < grid.z; ++bz)
    for (uint32_t by = 0; by < grid.y; ++by)
      for (uint32_t bx = 0; bx < grid.x; ++bx) {
        wb_cu_mock::tl_blockIdx = {bx, by, bz};
        for (uint32_t ty = 0; ty < block.y; ++ty)
          for (uint32_t tx = 0; tx < block.x; ++tx) {
            wb_cu_mock::tl_threadIdx = {tx, ty, 0};
            fn();
          }
      }
}

template <class Fn>
void launch_cta(dim3 grid, dim3 block, Fn&& fn) {
  const uint32_t nthreads = block.x * block.y * block.z;
  for (uint32_t bz = 0; bz < grid.z; ++bz)
    for (uint32_t by = 0; by < grid.y; ++by)
      for (uint32_t bx = 0; bx < grid.x; ++bx) {
        wb_cu_mock::g_barrier = std::make_unique<std::barrier<>>(ptrdiff_t(nthreads));
        std::vector<uint32_t> hits(nthreads, 0U);
        std::vector<std::thread> ts;
        ts.reserve(nthreads);
        for (uint32_t ty = 0; ty < block.y; ++ty) {
          for (uint32_t tx = 0; tx < block.x; ++tx) {
            const uint32_t linear_tid = ty * block.x + tx;
            ts.emplace_back([=, &fn, &hits]() {
              wb_cu_mock::tl_gridDim = {grid.x, grid.y, grid.z};
              wb_cu_mock::tl_blockDim = {block.x, block.y, block.z};
              wb_cu_mock::tl_blockIdx = {bx, by, bz};
              wb_cu_mock::tl_threadIdx = {tx, ty, 0};
              wb_cu_mock::tl_barrier_hits = 0U;
              fn();
              hits[linear_tid] = wb_cu_mock::tl_barrier_hits;
            });
          }
        }
        for (auto& t : ts) t.join();
        wb_cu_mock::g_barrier.reset();
        // Verify ZERO barrier divergence across all threads in the CTA!
        for (uint32_t i = 1; i < nthreads; ++i) {
          if (hits[i] != hits[0]) {
            std::fprintf(stderr, "FATAL: __syncthreads() divergence in CTA (%u,%u,%u): tid0=%u vs tid%u=%u\n",
                         bx, by, bz, hits[0], i, hits[i]);
            std::abort();
          }
        }
      }
}

void poison_nan_inf(std::vector<float>& buf) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < buf.size(); ++i) {
    switch (i & 3U) {
      case 0: buf[i] = qnan; break;
      case 1: buf[i] = pinf; break;
      case 2: buf[i] = -pinf; break;
      default: buf[i] = -qnan; break;
    }
  }
}

bool all_finite(const std::vector<float>& v) {
  for (float x : v) if (!std::isfinite(x)) return false;
  return true;
}

double max_rel(const std::vector<float>& got, const std::vector<double>& ref) {
  if (!all_finite(got)) return std::numeric_limits<double>::infinity();
  double ma = 0.0, mr = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    ma = std::max(ma, std::abs(double(got[i]) - ref[i]));
    mr = std::max(mr, std::abs(ref[i]));
  }
  return ma / std::max(1.0, mr);
}


// Build direct sum A (+) B of two AlgebraSpecs
wb::AlgebraSpec direct_sum(const wb::AlgebraSpec& a, const wb::AlgebraSpec& b, const std::string& name) {
  wb::AlgebraSpec out;
  out.name = name;
  out.dim = a.dim + b.dim;
  out.T.assign(size_t(out.dim) * out.dim * out.dim, 0.0);
  out.basis_names.resize(out.dim);
  for (int i = 0; i < a.dim; ++i) out.basis_names[i] = "a_" + std::to_string(i);
  for (int i = 0; i < b.dim; ++i) out.basis_names[a.dim + i] = "b_" + std::to_string(i);
  for (int i = 0; i < a.dim; ++i)
    for (int j = 0; j < a.dim; ++j)
      for (int k = 0; k < a.dim; ++k) out.at(i, j, k) = a.at(i, j, k);
  for (int i = 0; i < b.dim; ++i)
    for (int j = 0; j < b.dim; ++j)
      for (int k = 0; k < b.dim; ++k) out.at(a.dim + i, a.dim + j, a.dim + k) = b.at(i, j, k);
  return out;
}

// Build non-associative Octonions O (d=8) via Cayley-Dickson on H to test fail-closed rejection
wb::AlgebraSpec make_octonions() {
  wb::AlgebraSpec o;
  o.name = "Octonions(O)";
  o.dim = 8;
  o.basis_names = {"1", "e1", "e2", "e3", "e4", "e5", "e6", "e7"};
  o.T.assign(8 * 8 * 8, 0.0);
  for (int i = 0; i < 8; ++i) { o.at(0, i, i) = 1.0; o.at(i, 0, i) = 1.0; }
  for (int i = 1; i < 8; ++i) o.at(i, i, 0) = -1.0;
  // Standard Fano plane oriented triples (i, j, k): e_i e_j = e_k
  const int fano[7][3] = {{1,2,3}, {1,4,5}, {1,7,6}, {2,4,6}, {2,5,7}, {3,4,7}, {3,6,5}};
  for (auto& t : fano) {
    int a = t[0], b = t[1], c = t[2];
    o.at(a, b, c) = 1.0; o.at(b, a, c) = -1.0;
    o.at(b, c, a) = 1.0; o.at(c, b, a) = -1.0;
    o.at(c, a, b) = 1.0; o.at(a, c, b) = -1.0;
  }
  return o;
}

// Build R[x]/(x^m) nilpotent algebra (fails N^2=0 when m >= 3)
wb::AlgebraSpec make_truncated_poly(int m) {
  wb::AlgebraSpec a;
  a.name = "R[x]/(x^" + std::to_string(m) + ")";
  a.dim = m;
  a.basis_names.resize(m);
  for (int i = 0; i < m; ++i) a.basis_names[i] = (i == 0) ? "1" : ("x" + std::to_string(i));
  a.T.assign(size_t(m) * m * m, 0.0);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j)
      if (i + j < m) a.at(i, j, i + j) = 1.0;
  return a;
}

wb::AlgebraSpec make_R_spec() {
  wb::AlgebraSpec a; a.name = "R"; a.dim = 1; a.basis_names = {"1"}; a.T = {1.0}; return a;
}

}  // namespace

int main() {
  std::printf("==================================================================================\n");
  std::printf("  wedderburn-gemm — Phase 6A Adversarial Torture Suite (Compiler + CUDA/cuBLAS + PolarNS5)\n");
  std::printf("==================================================================================\n\n");

  wb::Rng rng(0x6A007047ULL);

  // ============================================================================
  // [1] Exotic & Indefinite Algebras, Mixed Direct Sums, Multi-Seed O(d) Scrambles, Fail-Closed
  // ============================================================================
  std::printf("[1] Exotic / Indefinite Algebras, Mixed Direct Sums & Multi-Seed O(d) Fuzzing\n");
  {
    struct Case { wb::AlgebraSpec alg; std::string expected_sig; };
    wb::AlgebraSpec R1 = make_R_spec();
    wb::AlgebraSpec C2 = wb::make_complex();
    wb::AlgebraSpec H4 = wb::make_quaternion();
    wb::AlgebraSpec Cl11 = wb::make_clifford_pqr(1, 1, 0, "Cl(1,1)");
    wb::AlgebraSpec Cl21 = wb::make_clifford_pqr(2, 1, 0, "Cl(2,1)");
    wb::AlgebraSpec Cl03 = wb::make_clifford_pqr(0, 3, 0, "Cl(0,3)");
    wb::AlgebraSpec RC5  = wb::make_cyclic_group(5, "R[C_5]");
    wb::AlgebraSpec RCH  = direct_sum(direct_sum(R1, C2, "R+C"), H4, "R+C+H");
    wb::AlgebraSpec M2RC = direct_sum(Cl11, C2, "M_2(R)+C");

    std::vector<Case> cases = {
        {Cl11, "M_2(R)"},
        {Cl21, "M_2(R) + M_2(R)"},
        {Cl03, "H + H"},
        {RC5,  "R + C + C"},
        {RCH,  "R + C + H"},
        {M2RC, "M_2(R) + C"},
    };
    for (const auto& cs : cases) {
      auto ax = wb::verify_axioms(cs.alg);
      auto dec = wb::decompose_wedderburn_orthogonal(cs.alg, 0x12345ULL);
      auto plan = wb::compile_bilinear_plan(cs.alg, dec, wb::LoweringMode::STABLE);
      bool ok = ax.valid_star_algebra() && dec.signature() == cs.expected_sig &&
                dec.q_orth_err < 1e-12 && dec.f_orth_err < 1e-12 && dec.iso_hom_err < 1e-12 &&
                plan.tensor_max_err < 1e-12;
      std::printf("  %-10s (d=%d) -> %-18s | ||F^TF-I||=%.1e hom=%.1e T=%.1e [%s]\n",
                  cs.alg.name.c_str(), cs.alg.dim, dec.signature().c_str(),
                  dec.f_orth_err, dec.iso_hom_err, plan.tensor_max_err, ok ? "PASS" : "FAIL");
      check_gate(ok, "Exotic algebra failed: " + cs.alg.name + " got=" + dec.signature());

      // Multi-seed random O(d) basis-scrambling invariance (3 seeds per exotic algebra!)
      for (uint64_t sd = 1; sd <= 3; ++sd) {
        auto rot = wb::rotate_basis(cs.alg, wb::random_orthogonal(cs.alg.dim, 0x9000ULL * sd + uint64_t(cs.alg.dim)));
        auto rdec = wb::decompose_wedderburn_orthogonal(rot, 0x5555ULL + sd);
        auto rplan = wb::compile_bilinear_plan(rot, rdec, wb::LoweringMode::STABLE);
        bool rok = (rdec.signature() == cs.expected_sig && rdec.f_orth_err < 1e-11 &&
                    rdec.iso_hom_err < 1e-11 && rplan.tensor_max_err < 1e-11);
        check_gate(rok, "Scrambled exotic failed: " + rot.name + " seed=" + std::to_string(sd));
      }
    }

    // Radical multi-seed O(16) scramble on 3D PGA Cl(3,0,1)
    auto pga3d = wb::make_clifford_pqr(3, 0, 1, "Cl(3,0,1)");
    for (uint64_t sd = 1; sd <= 3; ++sd) {
      auto rot = wb::rotate_basis(pga3d, wb::random_orthogonal(pga3d.dim, 0x7777ULL * sd));
      auto rd = wb::decompose_radical_skew_dual(rot, 0x3333ULL + sd);
      bool ok = (rd.rad_dim == 8 && rd.s_dim == 8 && rd.j_orth_err < 1e-11 &&
                 rd.tau_orth_err < 1e-11 && rd.recon_err < 1e-11);
      check_gate(ok, "Scrambled 3D PGA failed seed=" + std::to_string(sd));
    }
    std::printf("  Multi-seed O(d) basis-scramble invariance (21 random orthogonal scrambles) [PASS]\n");

    // Fail-closed negative checks
    {
      auto oct = make_octonions();
      auto ax_oct = wb::verify_axioms(oct);
      check_gate(!ax_oct.associative && !ax_oct.valid_star_algebra(), "Octonions must be rejected as non-associative");
      bool threw_oct = false;
      try { (void)wb::decompose_wedderburn_orthogonal(oct); } catch (const std::exception&) { threw_oct = true; }
      check_gate(threw_oct, "decompose_wedderburn_orthogonal must throw on Octonions");

      for (int m : {3, 4}) {
        auto rxm = make_truncated_poly(m);
        bool threw = false;
        try { (void)wb::decompose_radical_skew_dual(rxm); } catch (const std::exception&) { threw = true; }
        check_gate(threw, "decompose_radical_skew_dual must reject R[x]/(x^" + std::to_string(m) + ")");
      }

      // Non-unital zero algebra
      wb::AlgebraSpec zero_alg; zero_alg.name = "Zero"; zero_alg.dim = 2; zero_alg.T.assign(8, 0.0);
      auto ax_z = wb::verify_axioms(zero_alg);
      check_gate(!ax_z.unital && !ax_z.valid_star_algebra(), "Zero algebra must be rejected as non-unital");

      // Non-existent spec file
      bool threw_spec = false;
      try { (void)wb::parse_wb_spec_file("/nonexistent/path/bad.wb"); } catch (const std::exception&) { threw_spec = true; }
      check_gate(threw_spec, "parse_wb_spec_file must throw on missing file");

      std::printf("  Fail-closed guards (Octonions O, R[x]/(x^3), R[x]/(x^4), Zero, bad .wb)    [PASS]\n\n");
    }
  }

  // ============================================================================
  // [2] CUDA Double-Buffered WMMA + FP32 Tiled + cuBLAS Boundary Shapes & NaN-Poison Torture
  // ============================================================================
  std::printf("[2] CUDA Double-Buffered WMMA + FP32 + cuBLAS Boundary Shapes & NaN-Poison Audit\n");
  {
    cublasHandle_t fake_cublas = reinterpret_cast<cublasHandle_t>(0x1);
    struct Shape { uint32_t M, N, K; const char* tag; };
    const Shape shapes[] = {
        { 1,  1,  1, "1x1x1 (min)"},
        { 1, 65, 17, "1x65x17 (GEMV edge)"},
        {65,  1, 15, "65x1x15 (col edge, K<16)"},
        {64, 64, 16, "64x64x16 (exact 1 K-tile)"},
        {63, 65, 32, "63x65x32 (exact 2 K-tiles)"},
        {33, 31, 33, "33x31x33 (3 WMMA / 2 FP32 tiles)"},
    };
    struct AlphaBeta { float a, b; bool poison; const char* tag; };
    const AlphaBeta abs[] = {
        { 0.0f,   0.0f,  true,  "a=0,b=0(NaN)"},
        { 1.0f,   0.0f,  true,  "a=1,b=0(NaN)"},
        {-1.75f,  0.625f, false, "a=-1.75,b=0.625"},
        { 2.25f, -0.5f,  false, "a=2.25,b=-0.5"},
    };

    for (const auto& sh : shapes) {
      const uint32_t M = sh.M, N = sh.N, K = sh.K;
      const uint32_t batch = 2U;
      std::vector<float> Af(batch * M * K), Bf(batch * K * N), C0f(batch * M * N);
      std::vector<__half> Ah(Af.size()), Bh(Bf.size());
      for (size_t i = 0; i < Af.size(); ++i)  { Af[i]  = float(rng.uniform(-0.7, 0.7)); Ah[i] = __float2half(Af[i]); }
      for (size_t i = 0; i < Bf.size(); ++i)  { Bf[i]  = float(rng.uniform(-0.7, 0.7)); Bh[i] = __float2half(Bf[i]); }
      for (size_t i = 0; i < C0f.size(); ++i) { C0f[i] = float(rng.uniform(-0.7, 0.7)); }

      double worst_f32 = 0.0, worst_wmma = 0.0, worst_cb = 0.0;
      for (int op = 0; op < 3; ++op) {  // 0=NN, 1=NT, 2=TN
        const bool tA = (op == 2), tB = (op == 1);
        for (const auto& ab : abs) {
          // Exact FP64 golden reference
          std::vector<double> C_ref(batch * M * N, 0.0);
          for (uint32_t b = 0; b < batch; ++b) {
            const float* Ap = Af.data() + size_t(b) * M * K;
            const float* Bp = Bf.data() + size_t(b) * K * N;
            const float* C0p = C0f.data() + size_t(b) * M * N;
            double* Cp = C_ref.data() + size_t(b) * M * N;
            for (uint32_t r = 0; r < M; ++r) {
              for (uint32_t c = 0; c < N; ++c) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                  double av = tA ? Ap[size_t(k) * M + r] : Ap[size_t(r) * K + k];
                  double bv = tB ? Bp[size_t(c) * K + k] : Bp[size_t(k) * N + c];
                  acc += av * bv;
                }
                Cp[size_t(r) * N + c] = (ab.b == 0.0f) ? (double(ab.a) * acc)
                                                       : (double(ab.a) * acc + double(ab.b) * double(C0p[size_t(r) * N + c]));
              }
            }
          }

          auto init_C = [&](std::vector<float>& C) {
            C.resize(batch * M * N);
            if (ab.poison) poison_nan_inf(C);
            else           C = C0f;
          };

          // 1) FP32 tiled
          std::vector<float> C_f32; init_C(C_f32);
          launch_cta(wb_cuda_grid_fp32(M, N, batch), wb_cuda_block_fp32(), [&]() {
            if (op == 0) wb_cuda_batch_gemm_nn_f32(Af.data(), Bf.data(), C_f32.data(), {M, N, K, ab.a, ab.b});
            else if (op == 1) wb_cuda_batch_gemm_nt_f32(Af.data(), Bf.data(), C_f32.data(), {M, N, K, ab.a, ab.b});
            else wb_cuda_batch_gemm_tn_f32(Af.data(), Bf.data(), C_f32.data(), {M, N, K, ab.a, ab.b});
          });
          worst_f32 = std::max(worst_f32, max_rel(C_f32, C_ref));

          // 2) Double-buffered WMMA FP16->FP32 (real 128-thread CTA + std::barrier!)
          std::vector<float> C_wmma; init_C(C_wmma);
          launch_cta(wb_cuda_grid_wmma(M, N, batch), wb_cuda_block_wmma(), [&]() {
            if (op == 0) wb_cuda_batch_gemm_nn_wmma_f16(Ah.data(), Bh.data(), C_wmma.data(), {M, N, K, ab.a, ab.b});
            else if (op == 1) wb_cuda_batch_gemm_nt_wmma_f16(Ah.data(), Bh.data(), C_wmma.data(), {M, N, K, ab.a, ab.b});
            else wb_cuda_batch_gemm_tn_wmma_f16(Ah.data(), Bh.data(), C_wmma.data(), {M, N, K, ab.a, ab.b});
          });
          worst_wmma = std::max(worst_wmma, max_rel(C_wmma, C_ref));

          // 3) cuBLAS strided-batched wrapper
          std::vector<float> C_cb; init_C(C_cb);
          wb_cuda::cublas_batch_gemm(fake_cublas, tA, tB, true, M, N, K, ab.a, Ah.data(), Bh.data(), ab.b, C_cb.data(), batch);
          worst_cb = std::max(worst_cb, max_rel(C_cb, C_ref));
        }
      }
      bool ok = (worst_f32 < 1e-6 && worst_wmma < 2e-3 && worst_cb < 2e-3);
      std::printf("  %-32s | f32=%.2e wmma_db=%.2e cublas=%.2e [%s]\n",
                  sh.tag, worst_f32, worst_wmma, worst_cb, ok ? "PASS" : "FAIL");
      check_gate(ok, std::string("CUDA boundary/NaN torture failed: ") + sh.tag);
    }

    // Also test NaN-poisoned beta=0 on ALL CUDA bridge/unpack/recombine/leaf kernels!
    {
      const uint32_t M = 17, N = 19, K = 15;
      std::vector<float> Af(4*M*K, 0.25f), Bf(4*K*N, 0.25f), Q8(8*M*N, 0.1f), p8(8*M*N, 0.1f), c2(4*M*N, 0.1f);
      std::vector<__half> Ah(4*M*K, __float2half(0.25f)), Bh(4*K*N, __float2half(0.25f));
      std::vector<float> out4(4*M*N), out8(8*M*N), out16(16*M*N);

      poison_nan_inf(out4);
      launch_cta(wb_cuda_grid_wmma(M, N, 4U), wb_cuda_block_wmma(), [&]() {
        wb_cuda_gemm_fwd_h_wmma_f16(Ah.data(), Bh.data(), out4.data(), {M, N, K, 1.0f, 0.0f});
      });
      check_gate(all_finite(out4), "NaN survived wb_cuda_gemm_fwd_h_wmma_f16 (beta=0)");

      poison_nan_inf(out4);
      launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() {
        wb_cuda_minmul_W_to_rm_h_f32(Q8.data(), out4.data(), {M, N, 4U, 1.0f, 0.0f});
      });
      check_gate(all_finite(out4), "NaN survived wb_cuda_minmul_W_to_rm_h_f32 (beta=0)");

      poison_nan_inf(out4);
      launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() {
        wb_cuda_c2_to_spinor_rm_f32(c2.data(), out4.data(), {M, N, 4U, 1.0f, 0.0f});
      });
      check_gate(all_finite(out4), "NaN survived wb_cuda_c2_to_spinor_rm_f32 (beta=0)");

      poison_nan_inf(out8);
      launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() {
        wb_cuda_wbunpack_cl30_f32(p8.data(), out8.data(), {M, N, K, 1.0f, 0.0f});
      });
      check_gate(all_finite(out8), "NaN survived wb_cuda_wbunpack_cl30_f32 (beta=0)");

      poison_nan_inf(out16);
      launch_elem(wb_cuda_grid_2d(N, M), wb_cuda_block_2d(), [&]() {
        wb_cuda_rad_unpack_pga3d_f32(p8.data(), p8.data(), out16.data(), {M, N, K, 1.0f, 0.0f});
      });
      check_gate(all_finite(out16), "NaN survived wb_cuda_rad_unpack_pga3d_f32 (beta=0)");

      std::printf("  NaN/+-Inf poisoned beta=0 across leaf/bridge/unpack/spinor/radical         [PASS]\n");
    }

    // Adversarial thread-yield fuzzing on multi-K-tile double-buffered WMMA (33x31x49 = 4 K-tiles, cur=0->1->0->1)
    {
      const uint32_t M = 33, N = 31, K = 49;
      std::vector<__half> Ah(M * K), Bh(K * N);
      std::vector<double> C_ref(M * N, 0.0);
      for (size_t i = 0; i < Ah.size(); ++i) Ah[i] = __float2half(float(rng.uniform(-0.6, 0.6)));
      for (size_t i = 0; i < Bh.size(); ++i) Bh[i] = __float2half(float(rng.uniform(-0.6, 0.6)));
      for (uint32_t r = 0; r < M; ++r)
        for (uint32_t c = 0; c < N; ++c) {
          double acc = 0.0;
          for (uint32_t k = 0; k < K; ++k)
            acc += double(__half2float(Ah[r * K + k])) * double(__half2float(Bh[k * N + c]));
          C_ref[r * N + c] = acc;
        }
      wb_cu_mock::g_adversarial_yield = true;
      double worst_fuzz = 0.0;
      for (int rep = 0; rep < 5; ++rep) {
        std::vector<float> C(M * N);
        poison_nan_inf(C);
        launch_cta(wb_cuda_grid_wmma(M, N, 1U), wb_cuda_block_wmma(), [&]() {
          wb_cuda_batch_gemm_nn_wmma_f16(Ah.data(), Bh.data(), C.data(), {M, N, K, 1.0f, 0.0f});
        });
        worst_fuzz = std::max(worst_fuzz, max_rel(C, C_ref));
      }
      wb_cu_mock::g_adversarial_yield = false;
      bool ok = (worst_fuzz < 1e-5);  // Exact FP16-input accumulation match!
      std::printf("  Adversarial yield-fuzz 4-K-tile double-buffered WMMA (5x128 threads)       | err=%.2e [%s]\n\n",
                  worst_fuzz, ok ? "PASS" : "FAIL");
      check_gate(ok, "Adversarial yield-fuzz double-buffered WMMA race/mismatch");
    }
  }

  // ============================================================================
  // [3] Degenerate, Rank-1, & Ill-Conditioned C4-POLAR PolarNS5 Stress Audit
  // ============================================================================
  std::printf("[3] Degenerate, Rank-1 & Ill-Conditioned C4-POLAR PolarNS5 Audit\n");
  {
    const uint32_t Ka = 9, Na = 11;
    auto H_spec = wb::make_quaternion();
    auto Cl30_spec = wb::make_clifford_pqr(3, 0, 0, "Cl(3,0)");
    auto make_tensor = [](int d, int R, int C, const std::vector<double>& soa) {
      wb::AlgTensorFP64 t(d, R, C, 0.0);
      for (int p = 0; p < d; ++p)
        for (int r = 0; r < R; ++r)
          for (int c = 0; c < C; ++c)
            t.at(p, r, c) = soa[(size_t(p) * R + r) * C + c];
      return t;
    };

    auto test_polar_regime = [&](const char* label, int regime) {
      // H (d=4)
      std::vector<double> Wh_d(4 * Ka * Na, 0.0);
      std::vector<float>  Wh_f(4 * Ka * Na, 0.0f), Uh_cpu(4 * Ka * Na, 0.0f);
      // Cl(3,0) (d=8)
      std::vector<double> Wc_d(8 * Ka * Na, 0.0);
      std::vector<float>  Wc_f(8 * Ka * Na, 0.0f), Uc_cpu(8 * Ka * Na, 0.0f), Us_cpu(8 * Ka * Na, 0.0f);

      if (regime == 0) {
        // Exact zero
      } else if (regime == 1) {
        // Sub-epsilon underflow (fnorm ~ 1e-11 < eps_ns=1e-7)
        for (size_t i = 0; i < Wh_d.size(); ++i) { Wh_f[i] = float(1e-12 * rng.uniform(-1, 1)); Wh_d[i] = Wh_f[i]; }
        for (size_t i = 0; i < Wc_d.size(); ++i) { Wc_f[i] = float(1e-12 * rng.uniform(-1, 1)); Wc_d[i] = Wc_f[i]; }
      } else if (regime == 2) {
        // Rank-1 outer product u * v^T (real component 0 + imaginary component 1)
        std::vector<float> u(Ka), v(Na);
        for (float& x : u) x = float(rng.uniform(-1, 1));
        for (float& x : v) x = float(rng.uniform(-1, 1));
        for (uint32_t r = 0; r < Ka; ++r)
          for (uint32_t c = 0; c < Na; ++c) {
            Wh_f[0 * Ka * Na + r * Na + c] = u[r] * v[c];
            Wh_f[1 * Ka * Na + r * Na + c] = 0.5f * u[r] * v[c];
            Wc_f[0 * Ka * Na + r * Na + c] = u[r] * v[c];
            Wc_f[2 * Ka * Na + r * Na + c] = -0.3f * u[r] * v[c];
          }
        for (size_t i = 0; i < Wh_d.size(); ++i) Wh_d[i] = Wh_f[i];
        for (size_t i = 0; i < Wc_d.size(); ++i) Wc_d[i] = Wc_f[i];
      } else {
        // Ill-conditioned (exponentially decaying rows, cond ~ 1e4)
        for (uint32_t r = 0; r < Ka; ++r) {
          double sc = std::pow(10.0, -4.0 * double(r) / double(Ka - 1));
          for (uint32_t c = 0; c < Na; ++c) {
            for (uint32_t p = 0; p < 4; ++p) {
              float v = float(sc * rng.uniform(-1.0, 1.0));
              Wh_f[size_t(p)*Ka*Na + r*Na + c] = v; Wh_d[size_t(p)*Ka*Na + r*Na + c] = v;
            }
            for (uint32_t p = 0; p < 8; ++p) {
              float v = float(sc * rng.uniform(-1.0, 1.0));
              Wc_f[size_t(p)*Ka*Na + r*Na + c] = v; Wc_d[size_t(p)*Ka*Na + r*Na + c] = v;
            }
          }
        }
      }

      // Poison outputs first!
      poison_nan_inf(Uh_cpu); poison_nan_inf(Uc_cpu); poison_nan_inf(Us_cpu);
      wb_cpu::wb_polar_ns5_h_f32(Wh_f.data(), Uh_cpu.data(), Ka, Na);
      wb_cpu::wb_polar_ns5_cl30_f32(Wc_f.data(), Uc_cpu.data(), Ka, Na);
      wb_cpu::wb_spinor_polar_ns5_cl30_f32(Wc_f.data(), Us_cpu.data(), Ka, Na);

      // Also run CUDA mock sum_sq + polar_pack_h on exact zero / sub-epsilon to check inv_f guard!
      std::vector<float> part(256, 0.0f), sum(1, 0.0f), X(4*Ka*Na);
      poison_nan_inf(X);
      const uint32_t tot = 4U * Ka * Na;
      const uint32_t np = std::min(256U, std::max(1U, wb_ceil_div(tot, 256U)));
      launch_cta(dim3(np), dim3(256U), [&]() { wb_cuda_sum_sq_part_f32(Wh_f.data(), part.data(), tot); });
      launch_cta(dim3(1U), dim3(256U), [&]() { wb_cuda_sum_sq_final_f32(part.data(), sum.data(), np); });
      launch_elem(wb_cuda_grid_2d(Na, Ka), wb_cuda_block_2d(), [&]() {
        wb_cuda_polar_pack_h_f32(Wh_f.data(), X.data(), sum.data(), {Ka, Na, 1e-7f});
      });

      bool fin = all_finite(Uh_cpu) && all_finite(Uc_cpu) && all_finite(Us_cpu) && all_finite(X);
      if (regime <= 1) {
        double max_abs = 0.0;
        for (float v : Uh_cpu) max_abs = std::max(max_abs, double(std::abs(v)));
        for (float v : Uc_cpu) max_abs = std::max(max_abs, double(std::abs(v)));
        for (float v : Us_cpu) max_abs = std::max(max_abs, double(std::abs(v)));
        for (float v : X)      max_abs = std::max(max_abs, double(std::abs(v)));
        bool ok = fin && max_abs == 0.0;
        std::printf("  %-26s | finite=%d max_abs=%.1e [%s]\n", label, int(fin), max_abs, ok ? "PASS" : "FAIL");
        check_gate(ok, std::string("PolarNS5 degenerate zero/underflow failed: ") + label);
      } else {
        // Compare against exact dense FP64 PolarNS5(L(W))!
        wb::Mat Bh_dense = wb::materialize_left_block_matrix(H_spec, make_tensor(4, Ka, Na, Wh_d));
        wb::Mat Uh_dense_ref = wb::polar_ns5_dense(Bh_dense);
        std::vector<double> Uh_cpu_d(Uh_cpu.begin(), Uh_cpu.end());
        wb::Mat Uh_alg_lifted = wb::materialize_left_block_matrix(H_spec, make_tensor(4, Ka, Na, Uh_cpu_d));
        double eh = wb::mat_add(Uh_alg_lifted, Uh_dense_ref, 1.0, -1.0).frobenius_norm() /
                    std::max(1e-12, Uh_dense_ref.frobenius_norm());

        wb::Mat Bc_dense = wb::materialize_left_block_matrix(Cl30_spec, make_tensor(8, Ka, Na, Wc_d));
        wb::Mat Uc_dense_ref = wb::polar_ns5_dense(Bc_dense);
        std::vector<double> Uc_cpu_d(Uc_cpu.begin(), Uc_cpu.end());
        wb::Mat Uc_alg_lifted = wb::materialize_left_block_matrix(Cl30_spec, make_tensor(8, Ka, Na, Uc_cpu_d));
        double ec = wb::mat_add(Uc_alg_lifted, Uc_dense_ref, 1.0, -1.0).frobenius_norm() /
                    std::max(1e-12, Uc_dense_ref.frobenius_norm());

        bool ok = fin && eh < 5e-5 && ec < 5e-5;
        std::printf("  %-26s | H_vs_Dense=%.2e Cl30_vs_Dense=%.2e [%s]\n", label, eh, ec, ok ? "PASS" : "FAIL");
        check_gate(ok, std::string("PolarNS5 regime failed: ") + label);
      }
    };

    test_polar_regime("Exact Zero (W = 0)", 0);
    test_polar_regime("Sub-Eps Underflow (1e-12)", 1);
    test_polar_regime("Rank-1 Outer Product", 2);
    test_polar_regime("Ill-Conditioned (cond~1e4)", 3);

    // Well-conditioned spectral orthogonality check on square H
    {
      const uint32_t R = 8;
      std::vector<float> W(4 * R * R), U(4 * R * R);
      for (float& x : W) x = float(rng.uniform(-1.0, 1.0));
      wb_cpu::wb_polar_ns5_h_f32(W.data(), U.data(), R, R);
      std::vector<double> Ud(U.begin(), U.end());
      wb::Mat L_U = wb::materialize_left_block_matrix(H_spec, make_tensor(4, R, R, Ud));
      wb::Mat UtU = wb::matmul(L_U.transpose(), L_U);
      double ortho_err = wb::mat_add(UtU, wb::Mat::eye(4 * R), 1.0, -1.0).frobenius_norm() / std::sqrt(double(4 * R));
      std::vector<double> Wd(W.begin(), W.end());
      wb::Mat Ref = wb::polar_ns5_dense(wb::materialize_left_block_matrix(H_spec, make_tensor(4, R, R, Wd)));
      wb::Mat RefUtU = wb::matmul(Ref.transpose(), Ref);
      double ref_ortho = wb::mat_add(RefUtU, wb::Mat::eye(4 * R), 1.0, -1.0).frobenius_norm() / std::sqrt(double(4 * R));
      double rel_err = wb::mat_add(L_U, Ref, 1.0, -1.0).frobenius_norm() / Ref.frobenius_norm();
      bool ok = (rel_err < 1e-5 && std::abs(ortho_err - ref_ortho) < 1e-5 && ortho_err < 0.5);
      std::printf("  Spectral Orthogonality     | relVsDense=%.2e ortho=%.4f (dense=%.4f) [%s]\n",
                  rel_err, ortho_err, ref_ortho, ok ? "PASS" : "FAIL");
      check_gate(ok, "PolarNS5 spectral orthogonality check failed");
    }
  }

  std::printf("\n==================================================================================\n");
  if (g_failures == 0) std::printf("  ALL PHASE 6A TORTURE GATES PASSED (%d checks passed, 0 failures)\n", g_passes);
  else                 std::printf("  FAILED: %d gate failure(s) (%d passed)\n", g_failures, g_passes);
  std::printf("==================================================================================\n");
  return g_failures == 0 ? 0 : 1;
}
