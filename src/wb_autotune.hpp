#pragma once
// ============================================================================
// wedderburn-gemm — Phase 9 (v0.9): Pure-C++20 Multi-Objective Zero-Spill
// Analytical Schedule Autotuner (`wb_autotune`)
// Origin: [OUR IDEA: wedderburn-gemm] — 100% Clean-Room, Zero-Dependency
// Strictly -fno-exceptions -fno-rtti compatible (GCC/Clang/MSVC).
//
// Sweeps codegen-wired schedule knobs:
//   (tile_m, tile_n, tile_k, smem_swizzle, in_reg_dequant, l1_k_blk)
// across 6 target architectures:
//   M5_PRO_METAL4, ARM64_NEON_M5, CUDA_SM80, CUDA_SM89, CUDA_SM90, CUDA_SM120A
// Enforces hard zero-spill feasibility bounds:
//   - SMEM <= target smem_optin
//   - GPU regs/thread <= 128, ARM64 NEON SIMD regs <= 32
// Emits deterministic 3D Pareto frontier (est_latency_us, smem_bytes, dram_bytes)
// and machine-readable JSON lockfiles consumable by `wb_compile --autotune-lock`.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace wb::autotune {

enum class TargetArch : uint32_t {
  M5_PRO_METAL4 = 0,
  ARM64_NEON_M5 = 1,
  CUDA_SM80     = 2,
  CUDA_SM89     = 3,
  CUDA_SM90     = 4,
  CUDA_SM120A   = 5,
};

struct ArchSpec {
  TargetArch  arch;
  const char* name;
  uint32_t    smem_optin_bytes;
  uint32_t    max_regs;       // 128 for GPU, 32 for ARM64 NEON
  double      peak_fp16_tflops;
  double      peak_fp4_tflops;
  double      peak_bw_gbps;
  uint32_t    warp_or_sg;     // 32 for Metal/CUDA, 1 for NEON
  bool        is_cpu;
};

inline ArchSpec get_arch_spec(TargetArch a) {
  switch (a) {
    case TargetArch::M5_PRO_METAL4:
      return {a, "metal4", 32768U, 128U, 32.0, 32.0, 273.0, 32U, false};
    case TargetArch::ARM64_NEON_M5:
      return {a, "neon", 65536U, 32U, 1.6, 1.6, 200.0, 1U, true};
    case TargetArch::CUDA_SM80:
      return {a, "cuda_sm80", 167936U, 128U, 312.0, 312.0, 2039.0, 32U, false};
    case TargetArch::CUDA_SM89:
      return {a, "cuda_sm89", 101376U, 128U, 165.0, 165.0, 1008.0, 32U, false};
    case TargetArch::CUDA_SM90:
      return {a, "cuda_sm90", 232448U, 128U, 989.0, 989.0, 3350.0, 32U, false};
    case TargetArch::CUDA_SM120A:
      return {a, "cuda_sm120a", 232448U, 128U, 2250.0, 4500.0, 8000.0, 32U, false};
  }
  return {TargetArch::M5_PRO_METAL4, "metal4", 32768U, 128U, 32.0, 32.0, 273.0, 32U, false};
}

inline bool parse_arch_name(const char* s, TargetArch& out) {
  if (!s) return false;
  if (std::strcmp(s, "metal4") == 0 || std::strcmp(s, "m5_pro_metal4") == 0) { out = TargetArch::M5_PRO_METAL4; return true; }
  if (std::strcmp(s, "neon") == 0 || std::strcmp(s, "arm64_neon") == 0)      { out = TargetArch::ARM64_NEON_M5; return true; }
  if (std::strcmp(s, "cuda_sm80") == 0 || std::strcmp(s, "sm80") == 0)      { out = TargetArch::CUDA_SM80; return true; }
  if (std::strcmp(s, "cuda_sm89") == 0 || std::strcmp(s, "sm89") == 0)      { out = TargetArch::CUDA_SM89; return true; }
  if (std::strcmp(s, "cuda_sm90") == 0 || std::strcmp(s, "sm90") == 0)      { out = TargetArch::CUDA_SM90; return true; }
  if (std::strcmp(s, "cuda_sm120a") == 0 || std::strcmp(s, "sm120a") == 0)  { out = TargetArch::CUDA_SM120A; return true; }
  return false;
}

struct AlgebraCostInfo {
  const char* slug;
  uint32_t    dim;
  uint32_t    real_gemms;    // e.g. 8 for H MIN_MUL, 3 for C/Spinor, 16 for Cl(3,1) M4(R), 8 for R[D4]
  uint32_t    weight_planes; // unique algebraic weight planes read
};

inline bool get_algebra_cost_info(const char* slug, AlgebraCostInfo& out) {
  if (!slug) return false;
  if (std::strcmp(slug, "c") == 0)      { out = {"c", 2U, 3U, 2U}; return true; }
  if (std::strcmp(slug, "h") == 0)      { out = {"h", 4U, 8U, 4U}; return true; }
  if (std::strcmp(slug, "cl30") == 0)   { out = {"cl30", 8U, 12U, 8U}; return true; }
  if (std::strcmp(slug, "spinor") == 0) { out = {"spinor", 4U, 3U, 8U}; return true; }
  if (std::strcmp(slug, "d4") == 0)     { out = {"d4", 8U, 8U, 8U}; return true; }
  if (std::strcmp(slug, "cl31") == 0)   { out = {"cl31", 16U, 16U, 16U}; return true; }
  return false;
}

struct ScheduleKnobs {
  uint32_t tile_m = 64U;
  uint32_t tile_n = 64U;
  uint32_t tile_k = 32U;
  uint32_t smem_swizzle = 1U;
  uint32_t in_reg_dequant = 1U;
  uint32_t l1_k_blk = 32U;
};

struct ScheduleEval {
  ScheduleKnobs knobs;
  uint32_t      smem_bytes = 0U;
  uint32_t      est_regs = 0U;
  uint64_t      dram_bytes = 0ULL;
  double        est_latency_us = 0.0;
  bool          feasible = false;
};

struct AutotuneQuery {
  TargetArch  arch = TargetArch::M5_PRO_METAL4;
  std::string alg_slug = "h";
  std::string prec = "fp16";  // fp32, fp16, w8, nf4_g32, nf3_g16_u8, nvfp4_g16
  uint32_t    M = 64U;
  uint32_t    N = 768U;
  uint32_t    K = 768U;
};

struct AutotuneResult {
  AutotuneQuery             query;
  bool                      ok = false;
  uint32_t                  evaluated_count = 0U;
  uint32_t                  feasible_count = 0U;
  uint32_t                  rejected_spill_count = 0U;
  ScheduleEval              best;
  std::vector<ScheduleEval> pareto;
};

inline double weight_bytes_per_elem(const std::string& prec) {
  if (prec == "fp32")       return 4.0;
  if (prec == "fp16")       return 2.0;
  if (prec == "w8")         return 1.0 + 4.0 / 256.0;
  if (prec == "nf4_g32")    return 18.0 / 32.0;  // 0.5625 B/w
  if (prec == "nf3_g16_u8") return 7.0 / 16.0;   // 0.4375 B/w
  if (prec == "nvfp4_g16")  return 9.0 / 16.0;   // 0.5625 B/w
  return 2.0;
}

inline double act_bytes_per_elem(const std::string& prec) {
  if (prec == "fp32") return 4.0;
  if (prec == "w8" || prec == "nf4_g32" || prec == "nf3_g16_u8") return 1.0;
  if (prec == "nvfp4_g16") return 0.5625;
  return 2.0;
}

inline bool prec_compatible(const ArchSpec& spec, const std::string& prec) {
  if (spec.is_cpu) {
    return prec == "fp32" || prec == "w8" || prec == "nf4_g32" || prec == "nf3_g16_u8";
  }
  if (spec.arch == TargetArch::M5_PRO_METAL4) {
    return prec == "fp32" || prec == "fp16" || prec == "nf4_g32";
  }
  // CUDA architectures
  return prec == "fp32" || prec == "fp16" || prec == "nvfp4_g16";
}

inline ScheduleEval evaluate_schedule(const ArchSpec& spec,
                                      const AlgebraCostInfo& alg,
                                      const AutotuneQuery& q,
                                      const ScheduleKnobs& k) {
  ScheduleEval ev;
  ev.knobs = k;
  const bool is_subbyte = (q.prec == "nf4_g32" || q.prec == "nf3_g16_u8" || q.prec == "nvfp4_g16");
  const double wb = weight_bytes_per_elem(q.prec);
  const double ab = act_bytes_per_elem(q.prec);

  if (spec.is_cpu) {
    // ARM64 NEON M=1 / streaming decode model
    if (k.tile_m != 1U) return ev;
    if (q.prec == "nf4_g32" && (k.tile_k % 32U) != 0U) return ev;
    if (q.prec == "nf3_g16_u8" && (k.tile_k % 16U) != 0U) return ev;
    if (k.l1_k_blk < k.tile_k) return ev;

    // NEON SIMD register budget (hard bound <= 32 v0..v31 registers!):
    //   - 1 register per output accumulator lane group (tile_n / 4 * planes_active)
    //   - LUT + mask + scale + x_vec + w_vec registers
    const uint32_t acc_regs = (k.tile_n / 4U) * (alg.dim <= 4U ? alg.dim : 4U);
    const uint32_t lut_regs = is_subbyte ? (k.in_reg_dequant ? 5U : 2U) : 2U;
    const uint32_t work_regs = 6U + (k.l1_k_blk >= 64U ? 4U : 0U);
    ev.est_regs = acc_regs + lut_regs + work_regs;

    // L1D working-set footprint (zero full-weight dequant buffer when in_reg_dequant==1)
    const uint32_t x_tile_bytes = uint32_t(double(alg.dim) * double(k.l1_k_blk) * ab);
    const uint32_t w_tile_bytes = uint32_t(double(k.tile_n) * double(k.l1_k_blk) * (k.in_reg_dequant ? wb : 4.0));
    ev.smem_bytes = x_tile_bytes + w_tile_bytes;

    if (ev.est_regs > spec.max_regs || ev.smem_bytes > spec.smem_optin_bytes) {
      ev.feasible = false;
      return ev;
    }
    ev.feasible = true;

    const double w_bytes = double(alg.weight_planes) * double(q.K) * double(q.N) * (k.in_reg_dequant ? wb : 4.0);
    const double x_bytes = double(alg.dim) * double(q.M) * double(q.K) * ab;
    const double y_bytes = double(alg.dim) * double(q.M) * double(q.N) * 4.0;
    const double extra_dequant_traffic = (is_subbyte && !k.in_reg_dequant)
        ? (double(alg.weight_planes) * double(q.K) * double(q.N) * 4.0)
        : 0.0;
    ev.dram_bytes = uint64_t(w_bytes + x_bytes + y_bytes + extra_dequant_traffic);

    const double flops = 2.0 * double(alg.real_gemms) * double(q.M) * double(q.N) * double(q.K);
    const double tile_waste = double(((q.N + k.tile_n - 1U) / k.tile_n) * k.tile_n) / double(q.N);
    const double bw_eff = (k.l1_k_blk == 32U ? 0.88 : (k.l1_k_blk == 64U ? 0.82 : 0.78));
    const double mem_us = (double(ev.dram_bytes) / (spec.peak_bw_gbps * bw_eff * 1e9)) * 1e6;
    const double cmp_us = (flops * tile_waste / (spec.peak_fp16_tflops * 1e12)) * 1e6;
    const double dequant_overhead = (is_subbyte && k.in_reg_dequant) ? 1.04 : 1.0;
    ev.est_latency_us = std::max(mem_us, cmp_us) * dequant_overhead;
    return ev;
  }

  // GPU (Apple Metal 4 or NVIDIA CUDA sm_80/89/90/120a)
  if (k.tile_m < 32U || k.tile_n < 32U || k.tile_k < 16U) return ev;
  if (q.prec == "nf4_g32" && k.tile_k != 32U) return ev;
  if (q.prec == "nvfp4_g16" && (k.tile_k % 16U) != 0U) return ev;
  if (k.l1_k_blk < k.tile_k) return ev;

  const uint32_t elem_smem_bytes = (q.prec == "fp32") ? 4U : 2U;  // FP16/FP32 staged tiles
  const uint32_t pad = k.smem_swizzle ? 8U : 0U;
  const uint32_t stages = (spec.arch == TargetArch::M5_PRO_METAL4) ? 1U : 2U;
  const uint32_t sA_bytes = stages * k.tile_m * (k.tile_k + pad) * elem_smem_bytes;
  const uint32_t sB_bytes = stages * k.tile_k * (k.tile_n + pad) * elem_smem_bytes;
  // Epilogue staging tile (reuses SMEM or sits alongside on CUDA)
  const uint32_t sC_bytes = k.tile_m * (k.tile_n + (k.smem_swizzle ? 4U : 0U)) * 4U;
  ev.smem_bytes = std::max(sA_bytes + sB_bytes, sC_bytes);
  if (spec.arch != TargetArch::M5_PRO_METAL4) {
    // Double-buffered CUDA WMMA keeps sA+sB and sC cleanly accounted in conservative budget
    ev.smem_bytes = sA_bytes + sB_bytes + sC_bytes;
  }

  // Register pressure per thread (4 warps/simdgroups = 128 threads/CTA):
  //   accumulators = (tile_m * tile_n) / 128 * (2 if dual-plane fused else 1)
  const uint32_t acc_per_thread = (k.tile_m * k.tile_n) / 128U;
  const uint32_t frag_regs = ((k.tile_m + k.tile_n) * k.tile_k) / 128U;
  const uint32_t dequant_regs = (is_subbyte && k.in_reg_dequant) ? 14U : 4U;
  const uint32_t base_regs = 18U + (k.l1_k_blk >= 64U ? 6U : 0U);
  ev.est_regs = acc_per_thread * 2U + frag_regs + dequant_regs + base_regs;

  if (ev.smem_bytes > spec.smem_optin_bytes || ev.est_regs > spec.max_regs) {
    ev.feasible = false;
    return ev;
  }
  ev.feasible = true;

  const uint32_t tiles_m = (q.M + k.tile_m - 1U) / k.tile_m;
  const uint32_t tiles_n = (q.N + k.tile_n - 1U) / k.tile_n;
  const double a_traffic = double(tiles_n) * double(alg.dim) * double(q.M) * double(q.K) * ab;
  const double b_eff_bytes = (is_subbyte && !k.in_reg_dequant) ? 2.0 : wb;
  const double b_traffic = double(tiles_m) * double(alg.weight_planes) * double(q.K) * double(q.N) * b_eff_bytes;
  const double c_traffic = double(alg.dim) * double(q.M) * double(q.N) * 4.0;
  const double dequant_spill = (is_subbyte && !k.in_reg_dequant)
      ? (2.0 * double(alg.weight_planes) * double(q.K) * double(q.N) * 2.0)  // write+read FP16 dequant scratch
      : 0.0;
  ev.dram_bytes = uint64_t(a_traffic + b_traffic + c_traffic + dequant_spill);

  const double eff_tflops = (q.prec == "nvfp4_g16" && spec.arch == TargetArch::CUDA_SM120A)
      ? spec.peak_fp4_tflops
      : (q.prec == "fp32" ? spec.peak_fp16_tflops * 0.25 : spec.peak_fp16_tflops);

  const double padded_m = double(tiles_m * k.tile_m);
  const double padded_n = double(tiles_n * k.tile_n);
  const double padded_k = double(((q.K + k.tile_k - 1U) / k.tile_k) * k.tile_k);
  const double flops = 2.0 * double(alg.real_gemms) * padded_m * padded_n * padded_k;

  const double swizzle_penalty = k.smem_swizzle ? 1.0 : 1.14;  // shared-memory bank conflict penalty
  const double occupancy_factor = (ev.est_regs <= 64U) ? 1.0 : ((ev.est_regs <= 96U) ? 1.06 : 1.15);
  const double cmp_us = (flops / (eff_tflops * 0.72 * 1e12)) * 1e6 * swizzle_penalty * occupancy_factor;
  const double mem_us = (double(ev.dram_bytes) / (spec.peak_bw_gbps * 0.80 * 1e9)) * 1e6;
  ev.est_latency_us = std::max(cmp_us, mem_us);
  return ev;
}

inline bool dominates(const ScheduleEval& a, const ScheduleEval& b) {
  const bool le = (a.est_latency_us <= b.est_latency_us + 1e-12) &&
                  (a.smem_bytes <= b.smem_bytes) &&
                  (a.dram_bytes <= b.dram_bytes);
  const bool lt = (a.est_latency_us + 1e-12 < b.est_latency_us) ||
                  (a.smem_bytes < b.smem_bytes) ||
                  (a.dram_bytes < b.dram_bytes);
  return le && lt;
}

inline bool canonical_less(const ScheduleEval& a, const ScheduleEval& b) {
  if (std::abs(a.est_latency_us - b.est_latency_us) > 1e-12) return a.est_latency_us < b.est_latency_us;
  if (a.smem_bytes != b.smem_bytes) return a.smem_bytes < b.smem_bytes;
  if (a.dram_bytes != b.dram_bytes) return a.dram_bytes < b.dram_bytes;
  if (a.knobs.tile_m != b.knobs.tile_m) return a.knobs.tile_m < b.knobs.tile_m;
  if (a.knobs.tile_n != b.knobs.tile_n) return a.knobs.tile_n < b.knobs.tile_n;
  if (a.knobs.tile_k != b.knobs.tile_k) return a.knobs.tile_k < b.knobs.tile_k;
  if (a.knobs.smem_swizzle != b.knobs.smem_swizzle) return a.knobs.smem_swizzle < b.knobs.smem_swizzle;
  if (a.knobs.in_reg_dequant != b.knobs.in_reg_dequant) return a.knobs.in_reg_dequant < b.knobs.in_reg_dequant;
  return a.knobs.l1_k_blk < b.knobs.l1_k_blk;
}

inline AutotuneResult run_autotune(const AutotuneQuery& q) {
  AutotuneResult res;
  res.query = q;
  if (q.M == 0U || q.N == 0U || q.K == 0U) return res;
  const ArchSpec spec = get_arch_spec(q.arch);
  AlgebraCostInfo alg{};
  if (!get_algebra_cost_info(q.alg_slug.c_str(), alg)) return res;
  if (!prec_compatible(spec, q.prec)) return res;

  const uint32_t ms_gpu[3] = {32U, 64U, 128U};
  const uint32_t ms_cpu[1] = {1U};
  const uint32_t ns[4]     = {16U, 32U, 64U, 128U};
  const uint32_t ks[3]     = {16U, 32U, 64U};
  const uint32_t l1s[3]    = {16U, 32U, 64U};

  std::vector<ScheduleEval> feas;
  const uint32_t* m_ptr = spec.is_cpu ? ms_cpu : ms_gpu;
  const size_t m_cnt = spec.is_cpu ? 1U : 3U;

  for (size_t im = 0; im < m_cnt; ++im) {
    for (uint32_t tn : ns) {
      for (uint32_t tk : ks) {
        for (uint32_t sw = 0U; sw <= 1U; ++sw) {
          if (spec.is_cpu && sw == 1U) continue;  // SMEM swizzle N/A on CPU
          for (uint32_t dq = 0U; dq <= 1U; ++dq) {
            for (uint32_t lk : l1s) {
              ScheduleKnobs kn{m_ptr[im], tn, tk, sw, dq, lk};
              res.evaluated_count++;
              const ScheduleEval ev = evaluate_schedule(spec, alg, q, kn);
              if (ev.feasible) {
                res.feasible_count++;
                feas.push_back(ev);
              } else {
                res.rejected_spill_count++;
              }
            }
          }
        }
      }
    }
  }
  if (feas.empty()) return res;

  // Exact deterministic 3D Pareto frontier extraction
  for (size_t i = 0; i < feas.size(); ++i) {
    bool is_dom = false;
    for (size_t j = 0; j < feas.size(); ++j) {
      if (i != j && dominates(feas[j], feas[i])) { is_dom = true; break; }
    }
    if (!is_dom) res.pareto.push_back(feas[i]);
  }
  std::sort(res.pareto.begin(), res.pareto.end(), canonical_less);
  res.best = res.pareto[0];
  res.ok = true;
  return res;
}

// Format a deterministic JSON lockfile for a batch of AutotuneResults (zero locale drift!)
inline std::string format_lockfile_json(const std::vector<AutotuneResult>& results) {
  std::string s;
  s.reserve(results.size() * 512U + 256U);
  s += "{\n";
  s += "  \"schema_version\": \"wb_schedule_lock_v0.9\",\n";
  s += "  \"zero_spill_enforced\": true,\n";
  s += "  \"entries\": [\n";
  char buf[512];
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    const auto spec = get_arch_spec(r.query.arch);
    s += "    {\n";
    std::snprintf(buf, sizeof(buf),
                  "      \"arch\": \"%s\",\n"
                  "      \"alg\": \"%s\",\n"
                  "      \"prec\": \"%s\",\n"
                  "      \"shape\": [%u, %u, %u],\n"
                  "      \"evaluated\": %u,\n"
                  "      \"feasible\": %u,\n"
                  "      \"rejected_spill\": %u,\n",
                  spec.name, r.query.alg_slug.c_str(), r.query.prec.c_str(),
                  r.query.M, r.query.N, r.query.K,
                  r.evaluated_count, r.feasible_count, r.rejected_spill_count);
    s += buf;
    const auto& b = r.best;
    std::snprintf(buf, sizeof(buf),
                  "      \"selected\": {\"tile_m\": %u, \"tile_n\": %u, \"tile_k\": %u, "
                  "\"smem_swizzle\": %u, \"in_reg_dequant\": %u, \"l1_k_blk\": %u, "
                  "\"smem_bytes\": %u, \"est_regs\": %u, \"dram_bytes\": %llu, \"est_latency_us\": %.4f},\n",
                  b.knobs.tile_m, b.knobs.tile_n, b.knobs.tile_k,
                  b.knobs.smem_swizzle, b.knobs.in_reg_dequant, b.knobs.l1_k_blk,
                  b.smem_bytes, b.est_regs,
                  static_cast<unsigned long long>(b.dram_bytes), b.est_latency_us);
    s += buf;
    s += "      \"pareto_frontier\": [\n";
    for (size_t j = 0; j < r.pareto.size(); ++j) {
      const auto& p = r.pareto[j];
      std::snprintf(buf, sizeof(buf),
                    "        {\"tile_m\": %u, \"tile_n\": %u, \"tile_k\": %u, "
                    "\"smem_swizzle\": %u, \"in_reg_dequant\": %u, \"l1_k_blk\": %u, "
                    "\"smem_bytes\": %u, \"est_regs\": %u, \"dram_bytes\": %llu, \"est_latency_us\": %.4f}%s\n",
                    p.knobs.tile_m, p.knobs.tile_n, p.knobs.tile_k,
                    p.knobs.smem_swizzle, p.knobs.in_reg_dequant, p.knobs.l1_k_blk,
                    p.smem_bytes, p.est_regs,
                    static_cast<unsigned long long>(p.dram_bytes), p.est_latency_us,
                    (j + 1U < r.pareto.size()) ? "," : "");
      s += buf;
    }
    s += "      ]\n";
    s += (i + 1U < results.size()) ? "    },\n" : "    }\n";
  }
  s += "  ]\n";
  s += "}\n";
  return s;
}

// Lightweight zero-exception lockfile parser (reads selected entries from wb_schedule_lock.json)
struct LockEntry {
  std::string   arch;
  std::string   alg;
  std::string   prec;
  uint32_t      M = 0U, N = 0U, K = 0U;
  ScheduleKnobs knobs;
  uint32_t      smem_bytes = 0U;
  uint32_t      est_regs = 0U;
};

namespace detail_json {
inline bool find_str_field(const std::string& blk, const char* key, std::string& out) {
  std::string pat = std::string("\"") + key + "\": \"";
  size_t pos = blk.find(pat);
  if (pos == std::string::npos) return false;
  pos += pat.size();
  size_t end = blk.find('"', pos);
  if (end == std::string::npos) return false;
  out = blk.substr(pos, end - pos);
  return true;
}
inline bool find_u32_field(const std::string& blk, const char* key, uint32_t& out) {
  std::string pat = std::string("\"") + key + "\": ";
  size_t pos = blk.find(pat);
  if (pos == std::string::npos) return false;
  pos += pat.size();
  char* endp = nullptr;
  unsigned long v = std::strtoul(blk.c_str() + pos, &endp, 10);
  if (endp == blk.c_str() + pos) return false;
  out = uint32_t(v);
  return true;
}
}  // namespace detail_json

inline bool parse_lockfile_json(const std::string& json, std::vector<LockEntry>& out_entries) {
  out_entries.clear();
  if (json.find("\"wb_schedule_lock_v0.9\"") == std::string::npos) return false;
  size_t pos = 0;
  while (true) {
    size_t a_pos = json.find("\"arch\": \"", pos);
    if (a_pos == std::string::npos) break;
    size_t sel_pos = json.find("\"selected\": {", a_pos);
    if (sel_pos == std::string::npos) return false;
    size_t sel_end = json.find('}', sel_pos);
    if (sel_end == std::string::npos) return false;
    const std::string head = json.substr(a_pos, sel_pos - a_pos);
    const std::string sel  = json.substr(sel_pos, sel_end - sel_pos + 1U);
    LockEntry e;
    if (!detail_json::find_str_field(head, "arch", e.arch)) return false;
    if (!detail_json::find_str_field(head, "alg", e.alg)) return false;
    if (!detail_json::find_str_field(head, "prec", e.prec)) return false;
    size_t sh = head.find("\"shape\": [");
    if (sh != std::string::npos) {
      unsigned m = 0, n = 0, k = 0;
      if (std::sscanf(head.c_str() + sh, "\"shape\": [%u, %u, %u]", &m, &n, &k) == 3) {
        e.M = m; e.N = n; e.K = k;
      }
    }
    if (!detail_json::find_u32_field(sel, "tile_m", e.knobs.tile_m)) return false;
    if (!detail_json::find_u32_field(sel, "tile_n", e.knobs.tile_n)) return false;
    if (!detail_json::find_u32_field(sel, "tile_k", e.knobs.tile_k)) return false;
    if (!detail_json::find_u32_field(sel, "smem_swizzle", e.knobs.smem_swizzle)) return false;
    if (!detail_json::find_u32_field(sel, "in_reg_dequant", e.knobs.in_reg_dequant)) return false;
    if (!detail_json::find_u32_field(sel, "l1_k_blk", e.knobs.l1_k_blk)) return false;
    if (!detail_json::find_u32_field(sel, "smem_bytes", e.smem_bytes)) return false;
    if (!detail_json::find_u32_field(sel, "est_regs", e.est_regs)) return false;
    // Enforce zero-spill invariant on loaded lockfile!
    TargetArch ta;
    if (!parse_arch_name(e.arch.c_str(), ta)) return false;
    const ArchSpec sp = get_arch_spec(ta);
    if (e.smem_bytes > sp.smem_optin_bytes || e.est_regs > sp.max_regs) return false;
    out_entries.push_back(e);
    pos = sel_end + 1U;
  }
  return !out_entries.empty();
}

// Default flagship CirnoMars + SpinorFlow sweep matrix across all 6 architectures
inline std::vector<AutotuneResult> run_default_flagship_sweep() {
  const std::vector<AutotuneQuery> queries = {
      {TargetArch::M5_PRO_METAL4, "h",      "fp16",      64U,  768U,  768U},
      {TargetArch::M5_PRO_METAL4, "h",      "nf4_g32",   64U,  768U,  768U},
      {TargetArch::M5_PRO_METAL4, "cl30",   "nf4_g32",   64U,  768U,  768U},
      {TargetArch::ARM64_NEON_M5, "h",      "nf4_g32",    1U,  768U,  768U},
      {TargetArch::ARM64_NEON_M5, "h",      "nf3_g16_u8", 1U,  768U,  768U},
      {TargetArch::ARM64_NEON_M5, "cl30",   "nf4_g32",    1U,  384U,  384U},
      {TargetArch::ARM64_NEON_M5, "d4",     "nf3_g16_u8", 1U,  384U,  384U},
      {TargetArch::CUDA_SM80,     "h",      "fp16",     256U,  768U,  768U},
      {TargetArch::CUDA_SM89,     "h",      "fp16",     256U,  768U,  768U},
      {TargetArch::CUDA_SM90,     "h",      "fp16",     256U,  768U,  768U},
      {TargetArch::CUDA_SM120A,   "h",      "nvfp4_g16",256U,  768U,  768U},
      {TargetArch::CUDA_SM120A,   "cl30",   "nvfp4_g16",256U,  768U,  768U},
  };
  std::vector<AutotuneResult> out;
  out.reserve(queries.size());
  for (const auto& q : queries) {
    out.push_back(run_autotune(q));
  }
  return out;
}

}  // namespace wb::autotune
