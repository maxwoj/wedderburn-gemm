#pragma once
/* ============================================================================
 * wedderburn-gemm — Flat extern "C" Graph-Compiler C ABI Wrapper (v0.9)
 * Origin: [OUR IDEA: wedderburn-gemm] — 100% Clean-Room, Zero-Dependency
 * Pure C11 header; define WB_C_API_IMPLEMENTATION in ONE C++20 translation unit
 * (compiles cleanly under -fno-exceptions -fno-rtti and MSVC /EHs-c- /GR-).
 * ============================================================================ */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WbCSupportDiagnostic {
  uint32_t    supported;
  uint32_t    code;
  uint32_t    recommended_regime;
  uint32_t    tile_m;
  uint32_t    tile_n;
  uint32_t    tile_k;
  uint32_t    smem_bytes;
  uint32_t    est_regs;
  const char* reason;
} WbCSupportDiagnostic;

/* Return codes: 0 = OK, non-zero = WbSupportCode error */
int wb_c_diagnose_support(const char* alg_slug, const char* backend, const char* prec,
                          const char* op, uint32_t M, uint32_t N, uint32_t K,
                          WbCSupportDiagnostic* out_diag);

int wb_c_gemm_fwd(const char* alg_slug, const float* A, const float* B, float* C,
                  uint32_t M, uint32_t N, uint32_t K, float alpha, float beta);

void*  wb_c_quantize_w8_create(const char* alg_slug, const float* W, size_t Ka, size_t Na);
void   wb_c_quantize_w8_destroy(void* handle);
size_t wb_c_quantize_w8_bytes(const void* handle);
int    wb_c_gemv_sdot(const char* alg_slug, const float* x, const void* w8_handle,
                      float* y, float alpha, float beta);

void*  wb_c_quantize_nf4_create(const char* alg_slug, const float* W, size_t Ka, size_t Na);
void   wb_c_quantize_nf4_destroy(void* handle);
size_t wb_c_quantize_nf4_bytes(const void* handle);
int    wb_c_gemv_nf4(const char* alg_slug, const float* x, const void* nf4_handle,
                     float* y, float alpha, float beta);

void*  wb_c_quantize_nf3_create(const char* alg_slug, const float* W, size_t Ka, size_t Na);
void   wb_c_quantize_nf3_destroy(void* handle);
size_t wb_c_quantize_nf3_bytes(const void* handle);
int    wb_c_gemv_nf3(const char* alg_slug, const float* x, const void* nf3_handle,
                     float* y, float alpha, float beta);

/* Phase 11 (v0.11): Zero-allocation L1-tiled ARM64 NEON NF4_G32 QuatH multi-core merge */
int    wb_c_nf4_g32_merge_h(uint8_t* out_q, float* out_scales,
                            const uint8_t* const* in_q, const float* const* in_scales,
                            const float* weights, int n_banks,
                            size_t Ka, size_t Na, int preserve_group_rms);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#if defined(WB_C_API_IMPLEMENTATION) && defined(__cplusplus)
#include "wedderburn_abi.h"
#include "wedderburn_cpu.h"
#include <cstdlib>
#include <new>

namespace {
struct WbCW8Box  { int kind; wb_cpu::WbQuantMatrixW8 dense; wb_cpu::WbQuantAlgW8 alg; };
struct WbCNF4Box { int kind; wb_cpu::WbQuantMatrixNF4 dense; wb_cpu::WbQuantAlgNF4 alg; };
struct WbCNF3Box { int kind; wb_cpu::WbQuantMatrixNF3 dense; wb_cpu::WbQuantAlgNF3 alg; };
// kind: 0=dense, 1=h, 2=cl30, 3=spinor, 4=d4
inline int wb_c_parse_qkind(const char* s) {
  if (wb_streq_local(s, "dense"))  return 0;
  if (wb_streq_local(s, "h"))      return 1;
  if (wb_streq_local(s, "cl30"))   return 2;
  if (wb_streq_local(s, "spinor")) return 3;
  if (wb_streq_local(s, "d4"))     return 4;
  return -1;
}
}  // namespace

extern "C" {

int wb_c_diagnose_support(const char* alg_slug, const char* backend, const char* prec,
                          const char* op, uint32_t M, uint32_t N, uint32_t K,
                          WbCSupportDiagnostic* out_diag) {
  if (!out_diag) return WB_SUPPORT_ERR_ZERO_DIM;
  const WbSupportDiagnostic d = wb_diagnose_support(alg_slug, backend, prec, op, M, N, K);
  out_diag->supported = d.supported;
  out_diag->code = d.code;
  out_diag->recommended_regime = d.recommended_regime;
  out_diag->tile_m = d.tile_m;
  out_diag->tile_n = d.tile_n;
  out_diag->tile_k = d.tile_k;
  out_diag->smem_bytes = d.smem_bytes;
  out_diag->est_regs = d.est_regs;
  out_diag->reason = d.reason;
  return int(d.code);
}

int wb_c_gemm_fwd(const char* alg_slug, const float* A, const float* B, float* C,
                  uint32_t M, uint32_t N, uint32_t K, float alpha, float beta) {
  if (!A || !B || !C || M == 0U || N == 0U || K == 0U) return WB_SUPPORT_ERR_ZERO_DIM;
  WbGemmParams p{M, N, K, alpha, beta};
  if (wb_streq_local(alg_slug, "c"))    { wb_cpu::wb_gemm_fwd_c_neon(A, B, C, p); return 0; }
  if (wb_streq_local(alg_slug, "h"))    { wb_cpu::wb_gemm_fwd_h_neon(A, B, C, p); return 0; }
  if (wb_streq_local(alg_slug, "cl30")) { wb_cpu::wb_gemm_fwd_cl30_neon(A, B, C, p); return 0; }
  if (wb_streq_local(alg_slug, "d4"))   { wb_cpu::wb_gemm_fwd_d4_neon(A, B, C, p); return 0; }
  if (wb_streq_local(alg_slug, "cl31")) { wb_cpu::wb_gemm_fwd_cl31_neon(A, B, C, p); return 0; }
  return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
}

void* wb_c_quantize_w8_create(const char* alg_slug, const float* W, size_t Ka, size_t Na) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !W || Ka == 0U || Na == 0U) return nullptr;
  WbCW8Box* b = new (std::nothrow) WbCW8Box();
  if (!b) return nullptr;
  b->kind = k;
  if (k == 0)      b->dense = wb_cpu::wb_quantize_dense_w8(W, Ka, Na);
  else if (k == 1) b->alg   = wb_cpu::wb_quantize_w8_h(W, Ka, Na);
  else if (k == 2) b->alg   = wb_cpu::wb_quantize_w8_cl30(W, Ka, Na);
  else if (k == 3) b->alg   = wb_cpu::wb_spinor_quantize_w8_cl30(W, Ka, Na);
  else             b->alg   = wb_cpu::wb_quantize_w8_d4(W, Ka, Na);
  return b;
}
void wb_c_quantize_w8_destroy(void* handle) { delete static_cast<WbCW8Box*>(handle); }
size_t wb_c_quantize_w8_bytes(const void* handle) {
  if (!handle) return 0U;
  const WbCW8Box* b = static_cast<const WbCW8Box*>(handle);
  return (b->kind == 0) ? (b->dense.Wq_T.size() + b->dense.sW.size() * sizeof(float)) : b->alg.weight_bytes();
}
int wb_c_gemv_sdot(const char* alg_slug, const float* x, const void* w8_handle, float* y, float alpha, float beta) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !x || !w8_handle || !y) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  const WbCW8Box* b = static_cast<const WbCW8Box*>(w8_handle);
  if (b->kind != k) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  if (k == 0)      wb_cpu::wb_gemv_dense_w8_neon(x, b->dense, y, alpha, beta);
  else if (k == 1) wb_cpu::wb_gemv_w8_h_neon(x, b->alg, y, alpha, beta);
  else if (k == 2) wb_cpu::wb_gemv_w8_cl30_neon(x, b->alg, y, alpha, beta);
  else if (k == 3) wb_cpu::wb_spinor_gemv_w8_cl30_neon(x, b->alg, y, alpha, beta);
  else             wb_cpu::wb_gemv_w8_d4_neon(x, b->alg, y, alpha, beta);
  return 0;
}

void* wb_c_quantize_nf4_create(const char* alg_slug, const float* W, size_t Ka, size_t Na) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !W || Ka == 0U || Na == 0U) return nullptr;
  WbCNF4Box* b = new (std::nothrow) WbCNF4Box();
  if (!b) return nullptr;
  b->kind = k;
  if (k == 0)      b->dense = wb_cpu::wb_quantize_dense_nf4(W, Ka, Na);
  else if (k == 1) b->alg   = wb_cpu::wb_quantize_nf4_h(W, Ka, Na);
  else if (k == 2) b->alg   = wb_cpu::wb_quantize_nf4_cl30(W, Ka, Na);
  else if (k == 3) b->alg   = wb_cpu::wb_spinor_quantize_nf4_cl30(W, Ka, Na);
  else             b->alg   = wb_cpu::wb_quantize_nf4_d4(W, Ka, Na);
  return b;
}
void wb_c_quantize_nf4_destroy(void* handle) { delete static_cast<WbCNF4Box*>(handle); }
size_t wb_c_quantize_nf4_bytes(const void* handle) {
  if (!handle) return 0U;
  const WbCNF4Box* b = static_cast<const WbCNF4Box*>(handle);
  return (b->kind == 0) ? b->dense.weight_bytes() : b->alg.weight_bytes();
}
int wb_c_gemv_nf4(const char* alg_slug, const float* x, const void* nf4_handle, float* y, float alpha, float beta) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !x || !nf4_handle || !y) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  const WbCNF4Box* b = static_cast<const WbCNF4Box*>(nf4_handle);
  if (b->kind != k) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  if (k == 0)      wb_cpu::wb_gemv_dense_nf4_neon(x, b->dense, y, alpha, beta);
  else if (k == 1) wb_cpu::wb_gemv_nf4_h_neon(x, b->alg, y, alpha, beta);
  else if (k == 2) wb_cpu::wb_gemv_nf4_cl30_neon(x, b->alg, y, alpha, beta);
  else if (k == 3) wb_cpu::wb_spinor_gemv_nf4_cl30_neon(x, b->alg, y, alpha, beta);
  else             wb_cpu::wb_gemv_nf4_d4_neon(x, b->alg, y, alpha, beta);
  return 0;
}

void* wb_c_quantize_nf3_create(const char* alg_slug, const float* W, size_t Ka, size_t Na) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !W || Ka == 0U || Na == 0U) return nullptr;
  WbCNF3Box* b = new (std::nothrow) WbCNF3Box();
  if (!b) return nullptr;
  b->kind = k;
  if (k == 0)      b->dense = wb_cpu::wb_quantize_dense_nf3(W, Ka, Na);
  else if (k == 1) b->alg   = wb_cpu::wb_quantize_nf3_h(W, Ka, Na);
  else if (k == 2) b->alg   = wb_cpu::wb_quantize_nf3_cl30(W, Ka, Na);
  else if (k == 3) b->alg   = wb_cpu::wb_spinor_quantize_nf3_cl30(W, Ka, Na);
  else             b->alg   = wb_cpu::wb_quantize_nf3_d4(W, Ka, Na);
  return b;
}
void wb_c_quantize_nf3_destroy(void* handle) { delete static_cast<WbCNF3Box*>(handle); }
size_t wb_c_quantize_nf3_bytes(const void* handle) {
  if (!handle) return 0U;
  const WbCNF3Box* b = static_cast<const WbCNF3Box*>(handle);
  return (b->kind == 0) ? b->dense.weight_bytes() : b->alg.weight_bytes();
}
int wb_c_gemv_nf3(const char* alg_slug, const float* x, const void* nf3_handle, float* y, float alpha, float beta) {
  const int k = wb_c_parse_qkind(alg_slug);
  if (k < 0 || !x || !nf3_handle || !y) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  const WbCNF3Box* b = static_cast<const WbCNF3Box*>(nf3_handle);
  if (b->kind != k) return WB_SUPPORT_ERR_UNKNOWN_ALGEBRA;
  if (k == 0)      wb_cpu::wb_gemv_dense_nf3_neon(x, b->dense, y, alpha, beta);
  else if (k == 1) wb_cpu::wb_gemv_nf3_h_neon(x, b->alg, y, alpha, beta);
  else if (k == 2) wb_cpu::wb_gemv_nf3_cl30_neon(x, b->alg, y, alpha, beta);
  else if (k == 3) wb_cpu::wb_spinor_gemv_nf3_cl30_neon(x, b->alg, y, alpha, beta);
  else             wb_cpu::wb_gemv_nf3_d4_neon(x, b->alg, y, alpha, beta);
  return 0;
}

int wb_c_nf4_g32_merge_h(uint8_t* out_q, float* out_scales,
                         const uint8_t* const* in_q, const float* const* in_scales,
                         const float* weights, int n_banks,
                         size_t Ka, size_t Na, int preserve_group_rms) {
  if (!out_q || !out_scales || !in_q || !in_scales || !weights ||
      n_banks < 1 || n_banks > 8 || Ka == 0U || Na == 0U) {
    return WB_SUPPORT_ERR_ZERO_DIM;
  }
  wb_cpu::wb_nf4_g32_merge_h_neon(out_q, out_scales, in_q, in_scales,
                                  weights, n_banks, Ka, Na, preserve_group_rms != 0);
  return 0;
}

}  // extern "C"
#endif  /* WB_C_API_IMPLEMENTATION && __cplusplus */
