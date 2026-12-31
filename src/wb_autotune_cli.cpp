// ============================================================================
// wedderburn-gemm — Standalone Zero-Spill Schedule Autotuner CLI (`wb_autotune`)
// Compiles cleanly under `-std=c++20 -O3 -fno-exceptions -fno-rtti -Wall -Wextra -Werror`
// Usage:
//   ./build/wb_autotune --default-sweep --out <lock.json>
//   ./build/wb_autotune --arch <metal4|neon|cuda_sm80|cuda_sm89|cuda_sm90|cuda_sm120a>
//                       --alg <c|h|cl30|spinor|d4|cl31> --prec <fp32|fp16|w8|nf4_g32|nf3_g16_u8|nvfp4_g16>
//                       --M <m> --N <n> --K <k> [--out <lock.json>]
// ============================================================================

#include "wb_autotune.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
  std::printf(
      "Usage: %s [--default-sweep] [--arch <a1>] [--alg <slug>] [--prec <p>] [--M m --N n --K k] [--out <file.json>]\n",
      prog);
}

int main(int argc, char** argv) {
  bool default_sweep = false;
  wb::autotune::AutotuneQuery q;
  std::string out_path;

  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
      print_usage(argv[0]);
      return 0;
    } else if (std::strcmp(a, "--default-sweep") == 0) {
      default_sweep = true;
    } else if (std::strcmp(a, "--arch") == 0 && i + 1 < argc) {
      if (!wb::autotune::parse_arch_name(argv[++i], q.arch)) {
        std::fprintf(stderr, "[wb_autotune] Unknown --arch: %s\n", argv[i]);
        return 1;
      }
    } else if (std::strcmp(a, "--alg") == 0 && i + 1 < argc) {
      q.alg_slug = argv[++i];
    } else if (std::strcmp(a, "--prec") == 0 && i + 1 < argc) {
      q.prec = argv[++i];
    } else if (std::strcmp(a, "--M") == 0 && i + 1 < argc) {
      q.M = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(a, "--N") == 0 && i + 1 < argc) {
      q.N = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(a, "--K") == 0 && i + 1 < argc) {
      q.K = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(a, "--out") == 0 && i + 1 < argc) {
      out_path = argv[++i];
    } else {
      std::fprintf(stderr, "[wb_autotune] Unknown/incomplete option: %s\n", a);
      return 1;
    }
  }

  std::vector<wb::autotune::AutotuneResult> results;
  if (default_sweep || argc == 1) {
    results = wb::autotune::run_default_flagship_sweep();
  } else {
    auto r = wb::autotune::run_autotune(q);
    if (!r.ok) {
      std::fprintf(stderr, "[wb_autotune] No feasible zero-spill schedule for (%s, %s, %ux%ux%u)\n",
                   q.alg_slug.c_str(), q.prec.c_str(), q.M, q.N, q.K);
      return 1;
    }
    results.push_back(r);
  }

  const std::string json = wb::autotune::format_lockfile_json(results);
  if (out_path.empty()) {
    std::fwrite(json.data(), 1, json.size(), stdout);
  } else {
    FILE* fp = std::fopen(out_path.c_str(), "wb");
    if (!fp) {
      std::fprintf(stderr, "[wb_autotune] Failed to open output path: %s\n", out_path.c_str());
      return 1;
    }
    const size_t nw = std::fwrite(json.data(), 1, json.size(), fp);
    std::fclose(fp);
    if (nw != json.size()) {
      std::fprintf(stderr, "[wb_autotune] Short write to %s\n", out_path.c_str());
      return 1;
    }
    std::printf("[wb_autotune] Wrote %zu zero-spill Pareto lock entries -> %s\n",
                results.size(), out_path.c_str());
  }
  return 0;
}
