// Phase 9 (v0.9) — Pure-C++20 Multi-Objective Zero-Spill Autotuner Verification (P9-REQ-04)
// Compiles cleanly under `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror -pedantic`

#include "../src/wb_autotune.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static int g_fail = 0;

static void expect(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_fail;
  } else {
    std::printf("[PASS] %s\n", msg);
  }
}

int main() {
  std::printf("=== Phase 9 (v0.9) Zero-Spill Multi-Objective Schedule Autotuner Verification ===\n");

  // 1. Run default flagship sweep twice and verify byte-identical deterministic JSON!
  const auto r1 = wb::autotune::run_default_flagship_sweep();
  const auto r2 = wb::autotune::run_default_flagship_sweep();
  const std::string j1 = wb::autotune::format_lockfile_json(r1);
  const std::string j2 = wb::autotune::format_lockfile_json(r2);

  expect(r1.size() == 12U, "default sweep covers all 12 flagship (arch, alg, prec) queries");
  expect(j1 == j2, "deterministic byte-identical JSON across repeated sweeps");

  // 2. Verify every architecture's Pareto frontier obeys hard zero-spill bounds & non-dominance!
  bool all_zero_spill = true;
  bool all_nondominated = true;
  uint32_t total_evaluated = 0U, total_feasible = 0U, total_rejected = 0U;

  for (const auto& r : r1) {
    if (!r.ok || r.pareto.empty()) { all_zero_spill = false; continue; }
    const auto spec = wb::autotune::get_arch_spec(r.query.arch);
    total_evaluated += r.evaluated_count;
    total_feasible += r.feasible_count;
    total_rejected += r.rejected_spill_count;

    std::printf("  %-11s | %-6s | %-10s | eval=%3u feas=%3u rej=%3u pareto=%2zu | best=(%ux%ux%u sw=%u dq=%u l1k=%u smem=%uB regs=%u lat=%.2fus)\n",
                spec.name, r.query.alg_slug.c_str(), r.query.prec.c_str(),
                r.evaluated_count, r.feasible_count, r.rejected_spill_count, r.pareto.size(),
                r.best.knobs.tile_m, r.best.knobs.tile_n, r.best.knobs.tile_k,
                r.best.knobs.smem_swizzle, r.best.knobs.in_reg_dequant, r.best.knobs.l1_k_blk,
                r.best.smem_bytes, r.best.est_regs, r.best.est_latency_us);

    for (size_t i = 0; i < r.pareto.size(); ++i) {
      const auto& p = r.pareto[i];
      if (!p.feasible || p.smem_bytes > spec.smem_optin_bytes || p.est_regs > spec.max_regs) {
        all_zero_spill = false;
      }
      for (size_t j = 0; j < r.pareto.size(); ++j) {
        if (i != j && wb::autotune::dominates(r.pareto[j], p)) all_nondominated = false;
      }
    }
  }

  expect(all_zero_spill, "zero spill violations across all 6 target architectures (SMEM <= optin, regs <= 128 GPU / <= 32 NEON)");
  expect(all_nondominated, "every Pareto frontier is strictly non-dominated in (latency, smem, dram)");
  expect(total_rejected > 0U && total_feasible > 0U, "autotuner actively filters spill-violating tiles");

  // 3. Verify lockfile round-trip parsing AND fail-closed rejection of tampered spill-violating lockfiles!
  std::vector<wb::autotune::LockEntry> parsed;
  expect(wb::autotune::parse_lockfile_json(j1, parsed) && parsed.size() == r1.size(),
         "parse_lockfile_json round-trips all 12 entries cleanly");

  // Tamper est_regs to 200 (exceeds 128 GPU reg cap!) -> must be rejected!
  std::string tampered_regs = j1;
  const size_t pos_r = tampered_regs.find("\"est_regs\": ");
  if (pos_r != std::string::npos) {
    tampered_regs.replace(pos_r, 15, "\"est_regs\": 200");
  }
  std::vector<wb::autotune::LockEntry> bad_out;
  expect(!wb::autotune::parse_lockfile_json(tampered_regs, bad_out),
         "parse_lockfile_json rejects tampered lockfile exceeding register spill bound");

  // Verify incompatible precision/arch is rejected cleanly
  wb::autotune::AutotuneQuery bad_q{wb::autotune::TargetArch::ARM64_NEON_M5, "h", "nvfp4_g16", 1U, 768U, 768U};
  expect(!wb::autotune::run_autotune(bad_q).ok, "rejects nvfp4_g16 on ARM64 NEON");

  // Verify exported v0.9 lockfile on disk parses cleanly
  FILE* fp = std::fopen("exports/cirnomars_v0.9/wb_schedule_lock.json", "rb");
  expect(fp != nullptr, "exports/cirnomars_v0.9/wb_schedule_lock.json exists");
  if (fp) {
    std::string disk_json;
    char buf[4096];
    size_t nread = 0;
    while ((nread = std::fread(buf, 1, sizeof(buf), fp)) > 0) disk_json.append(buf, nread);
    std::fclose(fp);
    std::vector<wb::autotune::LockEntry> disk_entries;
    expect(wb::autotune::parse_lockfile_json(disk_json, disk_entries) && disk_entries.size() == 12U,
           "exported v0.9 wb_schedule_lock.json validates cleanly (12 zero-spill entries)");
    expect(disk_json == j1, "exported v0.9 wb_schedule_lock.json is byte-identical to fresh sweep");
  }

  std::printf("=== Autotuner Verification Summary: evaluated=%u feasible=%u rejected=%u | %d failures ===\n",
              total_evaluated, total_feasible, total_rejected, g_fail);
  return g_fail == 0 ? 0 : 1;
}
