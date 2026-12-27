# `wedderburn-gemm` Export Bundle — `cirnomars_v0.5` (`Fused RM ↔ Howell–Lafon 8M / Gauss 3M` Superset)

- **Generated:** `2026-12-27`
- **Contract Version:** `v0.5` (100% backward-compatible superset of `v0.1`–`v0.4` — drop-in replacement for `prototypes/phase5/generated_wb/`)
- **Epistemic Status:** **`[PROVEN]`** (`Exp 007` — `8/8` unaligned `103×99×19` parity gates PASS, `0` warnings, `0` failures; Higham `CirnoMars S^11 x PolarH` `relL2 = 4.12e-04`; **`1.48×` faster `QuatH_D2496` `F+B`** than `v0.4` `16M`, beating `Dense_D2496` outright with `4×` fewer weights!)
- **Provenance:** `[THIRD-PARTY -> ADAPTED: wedderburn-gemm]` (Howell & Lafon 1975 `8M`, Bürgisser–Clausen–Shokrollahi 1997 cyclic-transpose duality) + `[OUR IDEA: wedderburn-gemm]` (vectorized `float4`/`half4` `RM ↔ 8M` bridges, zero-`Q_hat` `32×64` epilogue-fused Metal 4 `8M` Direct-RM kernels, Hybrid `Hyb8M` schedule)

---

## 1. Files & SHA-256 Checksums

| File | Lines | SHA-256 |
| :--- | :---: | :--- |
| `wedderburn_abi.h` | `151` | `f4e7fa3e40c2de1f7db5d306a18bd3b7bc14df0df1bf7734e74c3a9a9c23536f` |
| `wedderburn_cpu.h` | `1693` | `54dc839a69f2c48f1d0bc9136cc307e113d0fb4548a26d9e2fc0d175bb3b1f59` |
| `wedderburn_kernels.metal` | `7948` | `199f6431ea4f5098137fcb66fb12f4bf5fa513c6743468da215a45f5841ef4f2` |

---

## 2. What's New in `v0.5` (Additive Over `v0.4`)

1. **Vectorized Single-Pass `RM_Split ↔ MIN_MUL` Bridges (`float4`/`half4` fast path + exact unaligned scalar tail):**
   - `wb_rm_to_minmul_{U,W}_{c,h}_{f16,f32}` (dispatch with `wb_dispatch_rm_minmul(K_a, BT)`)
   - `wb_soa_to_minmul_V_{c,h}_f32_to_f16` (dispatch with `wb_dispatch_1d(K_a * N_a)` — **run ONCE per step** in `PackWeightsToCache` to populate persistent `V_hat[8, K_a, N_a]`, shared by BOTH `fwd` and `bwd_dA`!)
   - `wb_minmul_{W,U}_to_rm_{c,h}_f32` (dispatch with `wb_dispatch_rm_minmul(N_a, BT)`)
2. **ZERO-`Q_hat` Epilogue-Fused Metal 4 `MIN_MUL` Kernels (`32×64` tile, 4 simdgroups = 128 threads, ZERO register spill!):**
   - `wb_gemm_{fwd,bwd_dA}_{c,h}_minmul_rm_{m4_fp16,fp32}` — writes **directly to Row-Major `Y` / `dX`** with `alpha/beta` (ZERO intermediate `Q_hat`, ZERO `SoA`, ZERO `wb_soa_to_rm`!)
   - `wb_gemm_{fwd,bwd_dA,bwd_dB}_{c,h}_minmul_{m4_fp16,fp32}` — writes directly to SoA `[d, M, N]` with `alpha/beta`.
   - Dispatch with inline `wb_dispatch_minmul_fused_m4(M, N)` and `wb_dispatch_minmul_batch_m4(WB_ALGEBRAS[1], M, N)` in `wedderburn_abi.h`.

---

## 3. Recommended Drop-In Schedule for `CirnoMars` `QuatH` (`Hyb8M`, `1.48×` Faster than `v0.4`)

For `QuatH` (`WB_ALGEBRAS[1]`, `rank = 8`, `d = 4`):
1. **`PackWeightsToCache` (ONCE per step, `8×` reuse across `K=4` F+B ticks):**
   - `wb_soa_to_minmul_V_h_f32_to_f16` (`W[4, Ka, Na] -> V_hat[8, Ka, Na]` in `buf_wb_W_cache`; `2×` weight cache bytes = `~7.5 MiB` for `QuatH_D2496`).
2. **`EncodeProjFwd` (`2` kernels instead of `3`, ZERO `Q_hat`, ZERO `wb_soa_to_rm`!):**
   - If `!reuse_A`: `wb_rm_to_minmul_U_h_f16` (`X -> U_hat[8, BT, Ka]`, `wb_dispatch_rm_minmul(Ka, BT)`)
   - `wb_gemm_fwd_h_minmul_rm_m4_fp16` (`(U_hat, V_hat) -> Y (RM)`, `wb_dispatch_minmul_fused_m4(BT, Na)`)
3. **`EncodeProjBwd` (`4` kernels instead of `5`, only tiny `8*Ka*Na` `Q_dB` scratch!):**
   - If `!reuse_A`: `wb_rm_to_minmul_U_h_f16` (`X -> U_hat[8, BT, Ka]`, `wb_dispatch_rm_minmul(Ka, BT)`)
   - `wb_rm_to_minmul_W_h_f16` (`dY -> W_hat[8, BT, Na]`, `wb_dispatch_rm_minmul(Na, BT)`)
   - `wb_batch_gemm_tn_f16` (`(U_hat, W_hat) -> Q_dB[8, Ka, Na]`, `wb_dispatch_minmul_batch_m4(WB_ALGEBRAS[1], Ka, Na)`) + `wb_recombine_V_h_f32` (`Q_dB -> dW[4, Ka, Na]`, `beta=1.0f`)
   - `wb_gemm_bwd_dA_h_minmul_rm_m4_fp16` (`(W_hat, V_hat) -> dX (RM)`, `wb_dispatch_minmul_fused_m4(BT, Ka)`)
4. **Higham Safety Note:** Verified `relL2 = 4.12e-04` (`imag = 4.10e-04`) on `CirnoMars` unit-$S^{11} \times \mathrm{PolarNS5}(\mathbb{H})$ distributions (nearly identical to `16M`'s `2.95e-04`). Keep `16M` (`wb_gemm_*_h_m4_fp16`) available as a runtime fallback if any layer develops `> 100×` inter-component quaternion skew.
