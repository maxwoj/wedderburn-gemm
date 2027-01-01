# Phase 11 (`v0.11`) Specification — In-Pack `NF4`/`NF3` STE QAT, L1-Tiled NEON `NF4_G32` Multi-Core Merge, `Soft Musec` `HERK` Damping + `F-PE5`, & Native CUDA `BF16` WMMA

- **Subsystem:** `wedderburn-gemm` Phase 11 (`CONTRACT_VERSION = v0.11`, locked superset bundle `exports/cirnomars_v0.11/`)
- **Provenance:**
  - **`[OUR IDEA: wedderburn-gemm]`** — In-register/L1 in-pack `NF4_G32`/`NF3_G16` STE QAT inside `QuatH 8M` weight packing (`wb_wbpack_h_8m_f32_to_{f16,bf16}`), zero-allocation L1-tiled ARM64 NEON `NF4_G32` multi-core merge (`wb_nf4_g32_merge_h_neon`), `diag_shift` diagonal damping in Hermitian `HERK`, and portable zero-dependency CUDA/WMMA `BF16` `QuatH 8M` + `Polar Express` (`F-PE5` / `AOL+PE4`).
  - **`[THIRD-PARTY → ADAPTED: wedderburn-gemm]`** — Dettmers et al. (2023) `NF4` (`g=32`) & symmetric Lloyd–Max $\mathcal{N}(0,1)$ `NF3` (`g=16`, `u8` sub-scales + FP16 row macro scale) codebooks from `v0.9`; `Soft Musec` spectral clipping operator $H(M, d) = d\,(M M^* + d^2 I)^{-1/2} M$ (`arXiv:2609.11655`, ICLR 2027); `Polar Express` (`arXiv:2505.16932`, ICLR 2026) `F-PE5` (`5`-iter high-spike-immunity path).
  - **Hard License Firewall:** 100% clean-room implementation from public specifications only (`MITNC-1.0`). Zero code copied from external repositories.
- **Consumer Motivation:** `CirnoMars` `Exp 051`, `Exp 053A/B/D`, `Exp 056M`, and cloud `B200` `Exp 030c`.
- **Epistemic Status:** **`[PROVEN]`** (Apple M5 Pro Metal 4 + ARM64 NEON + Pure C11 + CUDA `BF16` Host-Mock + Strict Sanitizers, [Exp 016](../experiments/016-phase11-v011-qat-merge-softmusec-bf16.md)) / **`[HYPOTHESIS]`** (Native `nvcc` & physical NVIDIA `B200` `sm_120a` silicon timings).

---

## 1. Backward Compatibility & Non-Goals

- **`v0.9`/`v0.10` ABI Preservation:** Every existing symbol in `exports/cirnomars_v0.9/` and `v0.10` remains 100% ABI-compatible.
  - Default `qat_mode = 0` (`WB_QAT_OFF`) produces **bit-identical** outputs to `v0.10` `wb_soa_to_minmul_V_h_f32_to_f16`.
  - Default `diag_shift = 0.0f` in `WbPolarStepParams` (default-initialized in C++20 so existing 8-field aggregate initializers compile with zero warnings under `-Wall -Wextra -Werror -pedantic`) produces **bit-identical** outputs to `v0.10` `wb_herk_*`.
  - Locked historical bundles `exports/cirnomars_v0.1/`–`v0.9/` are NEVER modified.
- **Explicit Non-Goals:**
  - No exotic new algebra families beyond the 9-algebra catalog + Phase 10 abelian butterflies.
  - No unbounded-scalar $O(n\sqrt{\log n})$ exact-$\mathbb{C}$ DFT kernels (`[QUARANTINED]` per Morgenstern 1973).
  - No persistent single-threadgroup ODE/MCTS kernels for `18.31 KiB` L1 embryos.

---

## 2. Numbered Requirements

### `P11-REQ-01` — In-Pack `NF4_G32` & `NF3_G16` STE Fake-Quant QAT in `QuatH 8M` Weight Packing (`[PROVEN]` — `Exp 016`)

1. **Shared ABI (`wedderburn_abi.h`, C++20 / MSL / CUDA, `-fno-exceptions -fno-rtti` safe):**
   ```cpp
   enum WbQatMode : uint32_t {
     WB_QAT_OFF     = 0U,
     WB_QAT_NF4_G32 = 1U,
     WB_QAT_NF3_G16 = 2U
   };
   struct WbQatPackParams {
     uint32_t Ka;       // algebra input rows (group axis K)
     uint32_t Na;       // algebra output cols (N)
     uint32_t qat_mode; // 0 = off, 1 = NF4_G32 STE, 2 = NF3_G16 STE
     uint32_t flags;    // reserved (0)
   };
   ```
   Plus inline dispatch helpers `wb_dispatch_wbpack_h_8m(Ka, Na, qat_mode)` (Metal) and `wb_cuda_grid_wbpack_h_8m` / `wb_cuda_block_wbpack_h_8m` (CUDA).

2. **Exact Quantize-Dequantize Contract (Matching `v0.9` CPU `wb_quantize_nf4_h` / `wb_quantize_nf3_h`):**
   - Input `W_soa` has layout `[4][Ka][Na]`, element `(p, k, n)` at `p * Ka * Na + k * Na + n`.
   - For each plane $p \in \{0,1,2,3\}$ and output column $n \in [0, N_a)$:
     - **`WB_QAT_OFF (0)`:** $\hat{w}_{p,k,n} = w_{p,k,n}$ (bit-identical to `wb_soa_to_minmul_V_h_*`).
     - **`WB_QAT_NF4_G32 (1)`:** Group along $K_a$ in contiguous blocks of `32` (`k0 = 32g`, truncated at `Ka`).
       - `amax = max_{j=0..31, k0+j < Ka} |w[p, k0+j, n]|`
       - `sc = wb_f16_bits_to_f32(wb_f32_to_f16_bits(amax))` (bit-exact match to `v0.9` `subbyte::f32_to_f16_bits`!)
       - If `sc > 0`: `code = nearest_nf4(w / sc)` (using exact `kNF4Codebook[16]` and identical tie-breaking to `v0.9`), $\hat{w} = \text{sc} \cdot \text{kNF4Codebook}[\text{code}]$; else $\hat{w} = 0$.
     - **`WB_QAT_NF3_G16 (2)`:** Group along $K_a$ in contiguous blocks of `16` (`k0 = 16g`, truncated at `Ka`) with per-column FP16 macro scale + per-group `u8` sub-scale matching `v0.9` `quantize_matrix_nf3_g16`:
       - `row_max = max_{k < Ka} |w[p, k, n]|`, `msc = wb_f16_bits_to_f32(wb_f32_to_f16_bits(row_max))`
       - `g_amax = max_{j=0..15, k0+j < Ka} |w[p, k0+j, n]|`
       - `sub = clamp(int(rint((g_amax / msc) * 255.0f)), 0, 255)` (if `msc > 0`, else `0`)
       - `gsc = msc * (float(sub) / 255.0f)`
       - If `gsc > 0`: `code = nearest_nf3(w / gsc)` (exact `kNF3Codebook[8]`), $\hat{w} = \text{gsc} \cdot \text{kNF3Codebook}[\text{code}]$; else $\hat{w} = 0$.
   - Apply exact Howell–Lafon `8M` `V_hat` linear transform in-register to $(\hat{w}_0, \hat{w}_1, \hat{w}_2, \hat{w}_3)$ and write all 8 output planes `dst[0..7, k*Na + n]` (`0` extra kernel dispatches, `0` extra global DRAM passes).
   - **Backward STE:** `dW` flows straight through unmodified backward GEMMs to FP32 master weights (`0` changes to `bwd_dB`).

3. **Emitted Kernels:**
   - Metal (`wedderburn_kernels.metal`): `wb_wbpack_h_8m_f32_to_f16`, `wb_wbpack_h_8m_f32`.
   - CUDA (`wedderburn_cuda.cuh`): `wb_cuda_wbpack_h_8m_f32_to_f16`, `wb_cuda_wbpack_h_8m_f32_to_bf16`, `wb_cuda_wbpack_h_8m_f32`.
   - CPU FP64 Oracle (`wedderburn_cpu.h`): `wb_cpu::wb_wbpack_h_8m_qat_fp64`.

4. **Verification Gate:**
   - Across `(32, 32)`, `(64, 96)`, `(768, 768)`, `(768, 1536)` and unaligned `(45, 51)` (plus all-zero groups & exact midpoint stress cases):
     - FP32 output vs. `v0.9` CPU `wb_quantize_nf4_h` / `wb_quantize_nf3_h` dequantized + `8M` `V_hat`: **`max_abs_err == 0.0f`** (bit-exact in FP32!).
     - FP16 output vs. `half(fp32_ref)`: **`<= 1 ULP`** (`0` mismatches!).
     - `qat_mode = 0` vs. `v0.10` `wb_soa_to_minmul_V_h_f32_to_f16`: **bit-exact `0` diff**.

---

### `P11-REQ-02` — Zero-Allocation L1-Tiled ARM64 NEON `NF4_G32` `QuatH` Multi-Core Merge (`[PROVEN]` — `Exp 016`)

1. **Public API (`wedderburn_cpu.h`, `-fno-exceptions -fno-rtti` safe, `0 B` heap allocation inside merge kernel):**
   ```cpp
   // Exact consumer signature (flat 4-plane NF4_G32 nibbles + FP32 group scales):
   void wb_nf4_g32_merge_h_neon(
       uint8_t* out_q, float* out_scales,
       const uint8_t* const* in_q, const float* const* in_scales,
       const float* weights, int n_banks,
       size_t Ka, size_t Na,
       bool preserve_group_rms = false);

   // Native v0.9 FP16-scale flat overload & WbQuantAlgNF4 convenience overload:
   void wb_nf4_g32_merge_h_f16s_neon(
       uint8_t* out_q, uint16_t* out_scales,
       const uint8_t* const* in_q, const uint16_t* const* in_scales,
       const float* weights, int n_banks,
       size_t Ka, size_t Na,
       bool preserve_group_rms = false);

   void wb_nf4_g32_merge_h_neon(
       WbQuantAlgNF4& out,
       const WbQuantAlgNF4* const* in_banks,
       const float* weights, int n_banks,
       bool preserve_group_rms = false);
   ```
   Plus flat `extern "C"` wrapper `wb_c_nf4_g32_merge_h(...)` in `wedderburn_c_api.h` and scalar FP64/FP32 oracle `wb_nf4_g32_merge_h_ref(...)`.

2. **Exact Mathematical & Memory Semantics:**
   - Supports `n_banks ∈ [1, 8]` (rejects `n_banks < 1` or `n_banks > 8` fail-closed without UB) with arbitrary signed `weights[b]` (covers both convex merges $\sum \alpha_b = 1$ and task-arithmetic $W_0 + \alpha(W_A - W_0) + \beta(W_B - W_0)$ via $[1 - \alpha - \beta, \alpha, \beta]$).
   - Flat buffer layout matches `v0.9` `NF4_G32` split-half nibbles across 4 planes:
     - `K_pad = (Ka + 31) & ~31`, `n_groups = K_pad / 32`, total groups `G_tot = 4 * Na * n_groups`.
     - Group `idx ∈ [0, G_tot)`: `q_ptr = buf_q + idx * 16`, `scale = buf_scales[idx]`.
     - Byte `j ∈ [0..15]`: `lo = q_ptr[j] & 0xF` (element `j`), `hi = q_ptr[j] >> 4` (element `16 + j`).
   - Dequantize each bank using exact FP32 `kNF4Codebook[16]` (via 4-plane NEON `vqtbl1q_u8` byte-plane lookup + `vzip`, `0` int8 approximation error!), accumulate $m_j = \sum_{b=0}^{n-1} (w_b s_b) \cdot \text{kNF4Codebook}[c_{b,j}]$ in 8 NEON `float32x4_t` registers (`acc[0..7]`).
   - When `preserve_group_rms == true`:
     - Let $\text{rms}_b = \sqrt{\frac{1}{32}\sum_{j=0}^{31} (v^{(b)}_j)^2}$, $W_{\text{abs}} = \sum_{b=0}^{n-1} |w_b|$, $\text{rms}_{\text{tgt}} = (W_{\text{abs}} > 0) ? (\sum_b |w_b| \text{rms}_b / W_{\text{abs}}) : 0$.
     - If $\text{rms}_m = \sqrt{\frac{1}{32}\sum_{j=0}^{31} m_j^2} > 10^{-12}$, rescale $m \leftarrow m \cdot (\text{rms}_{\text{tgt}} / \text{rms}_m)$.
   - Compute `amax = max_j |m_j|`, store `out_scales[idx] = amax` (or `f32_to_f16_bits(amax)` for FP16-scale overload), and quantize `m / amax` via branchless 15-threshold NEON `vcgtq_f32`/`vcgeq_f32` matching `nearest_nf4` bit-for-bit!
   - **Zero Heap Allocation:** All temporaries reside exclusively in NEON registers / stack (`0` `malloc`/`new`/`std::vector` calls inside the merge!).

3. **Verification & Latency Gate:**
   - Pre-requant merged floats match scalar FP64 reference to `max_err <= 1e-6`, and output nibbles match scalar FP32 reference **100% bit-for-bit** (`0` nibble mismatches across convex, signed task-arithmetic, zero-bank, `n_banks ∈ {2,3,4,8}`, `preserve_group_rms ∈ {false, true}`).
   - Full `13.50 MiB` `QuatH_D3072` composite bank (`12` projection slots) synthesizes in **`< 3–5 ms`** on Apple M5 Pro CPU.

---

### `P11-REQ-03` — `Soft Musec` Diagonal Damping (`+ d²I`) in `HERK` & First-Class `F-PE5` Path (`[PROVEN]` — `Exp 016`)

1. **ABI Extension (`WbPolarStepParams` in `wedderburn_abi.h`):**
   - Append `float diag_shift` (default-initialized to `0.0f` in C++20) to `WbPolarStepParams` (`sizeof == 36` across C++20, MSL, CUDA).
   - Existing 8-field aggregate initializers remain valid and default `diag_shift = 0.0f`.
2. **In-Register Diagonal Shift in `HERK`:**
   - In `wb_herk_{h,c}_{m4_fp16,fp32}` (Metal 4) and `wb_cuda_herk_{h,c}_{fp32,wmma_f16,wmma_bf16}` (CUDA):
     - On diagonal entries (`gr == gc`): `plane_out == 0` writes `val + p.diag_shift`; `plane_out > 0` writes `0.0f`.
     - Zero extra kernel dispatches, exact bitwise Hermitian symmetry (`||A - A^*||_max == 0.0`), bit-identical to `v0.10` when `diag_shift == 0.0f`.
3. **First-Class `F-PE5` & `Soft Musec` Oracle/Drivers:**
   - Expose FP64 CPU reference `wb_cpu::wb_herk_div_fp64(..., double diag_shift = 0.0)` and `wb_cpu::wb_soft_musec_h_fp64` / `wb_cpu::wb_soft_musec_c_fp64` computing $H(M, d) = d\,(M M^* + d^2 I)^{-1/2} M$ (wide) or $d\,M\,(M^* M + d^2 I)^{-1/2}$ (tall) via `HERK(diag_shift)` + `F-PE5` coupled iteration.
   - Verify `F-PE5` (`aol_precond = false`, `iters = 5`) and `Soft Musec` (`diag_shift = d² > 0`) on `1152 × 1536` (`D = 4608`) Gaussian + `20×` rank-1 spike matrices on Apple M5 Pro Metal 4:
     - `wb_herk_h_{fp32,m4_fp16}` with `diag_shift > 0`: `relL2 < 1e-6` (FP32) / `< 2e-3` (FP16) vs. FP64 $M M^* + d^2 I$, `||A - A^*||_max == 0.0`, exact $\mathbb{H}$-linearity (`C4-POLAR` closure).
     - `F-PE5` on `1152 × 1536` `20×` rank-1 spike: FP16 matches FP32 polar factor within `<= 2e-3` `relL2` and reproduces sharp near-isometry (confirming `CirnoMars Exp 053D`).

---

### `P11-REQ-04` — Native CUDA/WMMA `BF16` Path for `QuatH 8M` & Polar Express (`[PROVEN]` Host-Mock / `[HYPOTHESIS]` `B200` — `Exp 016`)

1. **Zero-Dependency CUDA `BF16` Kernels (`wedderburn_cuda.cuh`, `sm_80..sm_120a` guarded cleanly):**
   - Utility & bridges: `wb_cuda_cast_f32_to_bf16`, `wb_cuda_rm_to_soa_bf16`, `wb_cuda_rm_to_minmul_{U,W}_{h,c}_bf16`, `wb_cuda_soa_to_minmul_V_{h,c}_f32_to_bf16`, `wb_cuda_wbpack_h_8m_f32_to_bf16` (with `qat_mode ∈ {0,1,2}`!).
   - Batched real WMMA `BF16 -> FP32`: `wb_cuda_batch_gemm_{nn,nt,tn}_wmma_bf16` (drives `QuatH 8M` & `Complex 3M` with FP32 accumulation!).
   - Direct leaf STABLE WMMA `BF16 -> FP32`: `wb_cuda_gemm_{fwd,bwd_dA,bwd_dB}_{h,c}_wmma_bf16`.
   - Polar Express / `F-PE5` / `AOL+PE4` / `Soft Musec` `HERK` `BF16`: `wb_cuda_polar_init_{h,c}_f32_bf16`, `wb_cuda_polar_aol_apply_{a,x}_{h,c}_f32_bf16`, `wb_cuda_herk_{h,c}_wmma_bf16` (with `p.diag_shift`!), `wb_cuda_hersq_{h,c}_wmma_bf16`, `wb_cuda_polar_b_{h,c}_wmma_bf16`, `wb_cuda_polar_x_{h,c}_wmma_bf16`.
   - `wedderburn_cuda_cublas.cuh`: `cublas_batch_gemm_bf16` (`CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`) and `wb_cuda::polar_express_h_wmma_bf16(...)` (supporting `F-PE5`, `AOL+PE4`, and `diag_shift`).
   - Update `wb_diagnose_support(...)` in `wedderburn_abi.h` to accept `"bf16"` on `cuda_sm80/89/90/120a`.
2. **Verification Gate:**
   - Full C++20 `-Wall -Wextra -Werror` + `UBSan/BoundsSan` software-emulated `BF16` IEEE-754 RNE CUDA/WMMA host-mock suite verifying:
     - `QuatH 8M` `fwd` / `bwd_dA` / `bwd_dB` (including `qat_mode ∈ {0,1,2}` in-pack QAT!) vs. FP64 (`relL2 <= 1.5e-2` BF16 quant floor; `max_abs_err == 0.0f` for FP32 QAT pack).
     - `HERK` (`diag_shift = 0` & `diag_shift = d² > 0`), `F-PE5`, and `AOL+PE4` in `BF16` vs. FP64 (exact bitwise `||A - A^*||_max == 0.0`, zero overflow on large `> 1e5` scale inputs where `FP16` overflows `65,504`!).
   - Native `nvcc` compilation on physical `B200` (`sm_120a`) remains tagged `[HYPOTHESIS]` until cloud GPU execution (`Exp 030c`).

---

### `P11-REQ-05` — Locked Superset Export Bundle `exports/cirnomars_v0.11/` (`[PROVEN]` — `Exp 016`)
- Generated via `make generate-v011` (`WB_CONTRACT_VERSION = "v0.11"`).
- Contains all 10 files from `v0.9` updated cleanly as a 100% backward-compatible superset + `MANIFEST.md` with SHA-256 checksums + `tools/check_clean_release.sh` verifying `exports/cirnomars_v0.11/MANIFEST.md` (and `v0.9` intact) with `0` PII / `0` path leaks.

---

### `P11-REQ-06` — Zero Regressions, Sanitizers, & `-fno-exceptions -fno-rtti` Gate (`[PROVEN]` — `Exp 016`)
- All existing test suites (`make test`: Phases 0–10 + Phase 11) pass with `0` failures.
- All sanitizer binaries (`make test-sanitizers`: `-Wall -Wextra -Werror -fsanitize=undefined,bounds -fno-sanitize-recover=all -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_DEBUG` + `MallocGuardEdges=1 MallocScribble=1`) pass with `0` errors.
- `wedderburn_abi.h`, `wedderburn_cpu.h`, `wedderburn_c_api.h` compile cleanly under `-fno-exceptions -fno-rtti -Wall -Wextra -Werror` and link cleanly from pure C11 (`clang -std=c11`).
