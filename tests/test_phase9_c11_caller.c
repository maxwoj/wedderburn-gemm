/* Phase 9 (v0.9) — Pure C11 Consumer Verification Suite (P9-REQ-05)
 * Compiled with `clang -std=c11 -O2 -Wall -Wextra -Werror` and linked against
 * C++20 `-fno-exceptions -fno-rtti` object `test_phase9_c_api_impl.o`. */

#include "../exports/cirnomars_v0.9/wedderburn_c_api.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

static void check(int cond, const char* msg) {
  if (!cond) {
    fprintf(stderr, "[FAIL] %s\n", msg);
    g_failures++;
  } else {
    printf("[PASS] %s\n", msg);
  }
}

static void fill_det(float* buf, size_t n, uint32_t seed) {
  uint32_t x = seed;
  for (size_t i = 0; i < n; ++i) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    float u = (float)(x & 0xFFFFU) / 32768.0f - 1.0f;
    buf[i] = u * 0.6f;
  }
}

static float vec_l2(const float* a, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += (double)a[i] * (double)a[i];
  return (float)sqrt(s);
}

static float vec_rel_l2(const float* a, const float* b, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  return (den > 0.0) ? (float)sqrt(num / den) : (float)sqrt(num);
}

int main(void) {
  printf("=== Phase 9 (v0.9) Pure C11 Graph-Compiler ABI & Diagnostics Verification ===\n");

  /* 1. Structured wb_c_diagnose_support tests */
  WbCSupportDiagnostic d;
  memset(&d, 0, sizeof(d));

  check(wb_c_diagnose_support("h", "metal4", "nf4_g32", "gemm", 64, 768, 768, &d) == 0 &&
        d.supported == 1 && d.tile_m == 64 && d.tile_k == 32 && d.reason != NULL,
        "diag: metal4/h/nf4_g32 supported");

  check(wb_c_diagnose_support("h", "neon", "nf3_g16_u8", "gemv", 1, 768, 768, &d) == 0 &&
        d.supported == 1 && d.tile_m == 1 && d.est_regs <= 32,
        "diag: neon/h/nf3_g16_u8 supported (<=32 NEON regs)");

  check(wb_c_diagnose_support("cl30", "cuda_sm120a", "nvfp4_g16", "gemm", 256, 768, 768, &d) == 0 &&
        d.supported == 1 && d.tile_k == 64 && d.est_regs <= 128,
        "diag: cuda_sm120a/cl30/nvfp4_g16 supported (<=128 regs)");

  check(wb_c_diagnose_support("o", "metal4", "fp16", "polar", 64, 64, 64, &d) == 3 &&
        d.supported == 0 && d.reason != NULL,
        "diag: non-associative octonion C4-POLAR rejected fail-closed (code=3)");

  check(wb_c_diagnose_support("dual", "metal4", "fp16", "polar", 64, 64, 64, &d) == 3 &&
        d.supported == 0,
        "diag: non-semisimple dual C4-POLAR rejected fail-closed (code=3)");

  check(wb_c_diagnose_support("h", "metal4", "fp16", "gemm", 0, 64, 64, &d) == 2 &&
        d.supported == 0,
        "diag: zero dimension M=0 rejected (code=2)");

  check(wb_c_diagnose_support("bogus_alg", "metal4", "fp16", "gemm", 64, 64, 64, &d) == 1 &&
        d.supported == 0,
        "diag: unknown algebra rejected (code=1)");

  check(wb_c_diagnose_support("h", "neon", "nvfp4_g16", "gemv", 1, 64, 64, &d) == 4 &&
        d.supported == 0,
        "diag: nvfp4_g16 on NEON rejected (code=4)");

  /* 2. Flat C ABI GEMM + SDOT + NF4 + NF3 end-to-end across algebras */
  const uint32_t K = 64, N = 48;
  const char* algs[4] = {"h", "cl30", "d4", "dense"};
  const size_t dims[4] = {4, 8, 8, 1};

  for (int ai = 0; ai < 4; ++ai) {
    const char* slug = algs[ai];
    const size_t dim = dims[ai];
    float* x = (float*)calloc(dim * K, sizeof(float));
    float* W = (float*)calloc(dim * K * N, sizeof(float));
    float* y_fp32 = (float*)calloc(dim * N, sizeof(float));
    float* y_w8   = (float*)calloc(dim * N, sizeof(float));
    float* y_nf4  = (float*)calloc(dim * N, sizeof(float));
    float* y_nf3  = (float*)calloc(dim * N, sizeof(float));
    float* x_zero = (float*)calloc(dim * K, sizeof(float));
    float* y_zero = (float*)calloc(dim * N, sizeof(float));

    fill_det(x, dim * K, (uint32_t)(101 + ai * 37));
    fill_det(W, dim * K * N, (uint32_t)(901 + ai * 53));

    void* h_w8  = wb_c_quantize_w8_create(slug, W, K, N);
    void* h_nf4 = wb_c_quantize_nf4_create(slug, W, K, N);
    void* h_nf3 = wb_c_quantize_nf3_create(slug, W, K, N);
    check(h_w8 != NULL && h_nf4 != NULL && h_nf3 != NULL, "C11 quantize handles created");

    const size_t b_w8  = wb_c_quantize_w8_bytes(h_w8);
    const size_t b_nf4 = wb_c_quantize_nf4_bytes(h_nf4);
    const size_t b_nf3 = wb_c_quantize_nf3_bytes(h_nf3);
    check(b_nf3 < b_nf4 && b_nf4 < b_w8, "C11 byte footprint strict ordering: NF3 < NF4 < W8");

    check(wb_c_gemv_sdot(slug, x, h_w8, y_w8, 1.0f, 0.0f) == 0, "C11 wb_c_gemv_sdot rc=0");
    check(wb_c_gemv_nf4(slug, x, h_nf4, y_nf4, 1.0f, 0.0f) == 0, "C11 wb_c_gemv_nf4 rc=0");
    check(wb_c_gemv_nf3(slug, x, h_nf3, y_nf3, 1.0f, 0.0f) == 0, "C11 wb_c_gemv_nf3 rc=0");

    if (ai < 3) {
      check(wb_c_gemm_fwd(slug, x, W, y_fp32, 1, N, K, 1.0f, 0.0f) == 0, "C11 wb_c_gemm_fwd rc=0");
      float err_w8  = vec_rel_l2(y_w8, y_fp32, dim * N);
      float err_nf4 = vec_rel_l2(y_nf4, y_fp32, dim * N);
      float err_nf3 = vec_rel_l2(y_nf3, y_fp32, dim * N);
      printf("  [%s] bytes W8=%zu NF4=%zu NF3=%zu | relL2 vs FP32: W8=%.4f NF4=%.4f NF3=%.4f\n",
             slug, b_w8, b_nf4, b_nf3, err_w8, err_nf4, err_nf3);
      check(err_w8 < 0.03f && err_nf4 < 0.14f && err_nf3 < 0.28f, "C11 GEMV accuracy within quant noise floor");
    } else {
      float err_nf4 = vec_rel_l2(y_nf4, y_w8, dim * N);
      float err_nf3 = vec_rel_l2(y_nf3, y_w8, dim * N);
      printf("  [%s] bytes W8=%zu NF4=%zu NF3=%zu | relL2 vs W8: NF4=%.4f NF3=%.4f\n",
             slug, b_w8, b_nf4, b_nf3, err_nf4, err_nf3);
      check(err_nf4 < 0.14f && err_nf3 < 0.28f, "C11 dense NF4/NF3 accuracy within quant noise floor");
    }

    /* Zero-input exactness */
    for (size_t i = 0; i < dim * N; ++i) y_zero[i] = 123.0f;
    check(wb_c_gemv_nf4(slug, x_zero, h_nf4, y_zero, 1.0f, 0.0f) == 0 && vec_l2(y_zero, dim * N) == 0.0f,
          "C11 NF4 exact 0.0 on zero input");
    for (size_t i = 0; i < dim * N; ++i) y_zero[i] = 123.0f;
    check(wb_c_gemv_nf3(slug, x_zero, h_nf3, y_zero, 1.0f, 0.0f) == 0 && vec_l2(y_zero, dim * N) == 0.0f,
          "C11 NF3 exact 0.0 on zero input");

    wb_c_quantize_w8_destroy(h_w8);
    wb_c_quantize_nf4_destroy(h_nf4);
    wb_c_quantize_nf3_destroy(h_nf3);
    free(x); free(W); free(y_fp32); free(y_w8); free(y_nf4); free(y_nf3); free(x_zero); free(y_zero);
  }

  /* Verify Spinor C ABI too */
  {
    const size_t Ks = 32, Ns = 32;
    float* x = (float*)calloc(4 * Ks, sizeof(float));
    float* W = (float*)calloc(8 * Ks * Ns, sizeof(float));
    float* y_w8 = (float*)calloc(4 * Ns, sizeof(float));
    float* y_nf4 = (float*)calloc(4 * Ns, sizeof(float));
    float* y_nf3 = (float*)calloc(4 * Ns, sizeof(float));
    fill_det(x, 4 * Ks, 777);
    fill_det(W, 8 * Ks * Ns, 888);
    void* h_w8 = wb_c_quantize_w8_create("spinor", W, Ks, Ns);
    void* h_nf4 = wb_c_quantize_nf4_create("spinor", W, Ks, Ns);
    void* h_nf3 = wb_c_quantize_nf3_create("spinor", W, Ks, Ns);
    check(h_w8 && h_nf4 && h_nf3, "C11 spinor quantize handles created");
    check(wb_c_gemv_sdot("spinor", x, h_w8, y_w8, 1.0f, 0.0f) == 0 &&
          wb_c_gemv_nf4("spinor", x, h_nf4, y_nf4, 1.0f, 0.0f) == 0 &&
          wb_c_gemv_nf3("spinor", x, h_nf3, y_nf3, 1.0f, 0.0f) == 0,
          "C11 spinor GEMV sdot/nf4/nf3 rc=0");
    float e4 = vec_rel_l2(y_nf4, y_w8, 4 * Ns);
    float e3 = vec_rel_l2(y_nf3, y_w8, 4 * Ns);
    printf("  [spinor] relL2 vs W8: NF4=%.4f NF3=%.4f\n", e4, e3);
    check(e4 < 0.14f && e3 < 0.28f, "C11 spinor NF4/NF3 accuracy within quant noise floor");
    wb_c_quantize_w8_destroy(h_w8);
    wb_c_quantize_nf4_destroy(h_nf4);
    wb_c_quantize_nf3_destroy(h_nf3);
    free(x); free(W); free(y_w8); free(y_nf4); free(y_nf3);
  }

  printf("=== C11 ABI Suite Summary: %d failures ===\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
