/* Phase 11 (v0.11): Pure C11 (-std=c11 -Wall -Wextra -Werror) caller test for v0.11 C ABI */
#include "../exports/cirnomars_v0.11/wedderburn_c_api.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  WbCSupportDiagnostic d;
  if (wb_c_diagnose_support("h", "cuda_sm120a", "bf16", "gemm", 64u, 768u, 768u, &d) != 0 || d.supported != 1u) {
    fprintf(stderr, "[FAIL] C11 wb_c_diagnose_support bf16 failed\n");
    return 1;
  }
  /* Test wb_c_nf4_g32_merge_h from pure C11 (2 banks, 1 group per plane) */
  uint8_t q0[4 * 16], q1[4 * 16], oq[4 * 16];
  float s0[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float s1[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float os[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  memset(q0, 0xFF, sizeof(q0)); /* all +1.0 */
  memset(q1, 0x00, sizeof(q1)); /* all -1.0 */
  const uint8_t* iq[2] = {q0, q1};
  const float* is[2] = {s0, s1};
  const float w[2] = {0.75f, 0.25f}; /* 0.75*(+1) + 0.25*(-1) = +0.5 */
  if (wb_c_nf4_g32_merge_h(oq, os, iq, is, w, 2, 32u, 1u, 0) != 0) {
    fprintf(stderr, "[FAIL] C11 wb_c_nf4_g32_merge_h returned non-zero\n");
    return 1;
  }
  for (int p = 0; p < 4; ++p) {
    if (fabsf(os[p] - 0.5f) > 1e-6f) {
      fprintf(stderr, "[FAIL] C11 merge scale[%d]=%f != 0.5\n", p, os[p]);
      return 1;
    }
  }
  for (size_t i = 0; i < sizeof(oq); ++i) {
    if (oq[i] != 0xFFu) {
      fprintf(stderr, "[FAIL] C11 merge byte[%zu]=0x%02x != 0xFF\n", i, oq[i]);
      return 1;
    }
  }
  printf("[PASS] Phase 11 pure C11 (-std=c11, -fno-exceptions -fno-rtti) ABI & merge gate PASSED!\n");
  return 0;
}
