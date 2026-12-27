// wedderburn-gemm — Standalone Zero-Dependency Compiler Driver (Stage 0 -> Stage 4 Export)
// Origin: [OUR IDEA: wedderburn-gemm]
// Compiles finite-dimensional real matrix *-algebras via Maehara-Murota orthogonal
// Wedderburn-Artin decomposition and emits standalone C++20/NEON/Metal artifacts:
//   - wedderburn_abi.h
//   - wedderburn_cpu.h
//   - wedderburn_kernels.metal
// Usage: ./build/wb_compile [out_dir] [--mvp | --all]

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"
#include "codegen.hpp"
#include "maehara_murota.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void write_text(const fs::path& p, const std::string& content) {
  std::ofstream ofs(p, std::ios::binary);
  if (!ofs) throw std::runtime_error("Failed to open output file: " + p.string());
  ofs << content;
  if (!ofs) throw std::runtime_error("Failed writing file: " + p.string());
}

int main(int argc, char** argv) {
  std::string out_dir = (argc >= 2) ? argv[1] : "exports/cirnomars_v0.2";
  bool mvp_only = (argc >= 3 && std::string(argv[2]) == "--mvp");
  fs::create_directories(out_dir);

  std::vector<std::pair<std::string, wb::AlgebraSpec>> specs = {
      {"c", wb::make_complex()},
      {"h", wb::make_quaternion()},
  };
  if (!mvp_only) {
    specs.emplace_back("cl30", wb::make_cl30());
    specs.emplace_back("d4", wb::make_dihedral_d4());
  }

  std::vector<wb::CodegenTarget> targets;
  for (auto& [slug, spec] : specs) {
    auto ax = wb::verify_axioms(spec);
    if (!ax.valid_star_algebra()) {
      std::fprintf(stderr, "Stage 0 axiom failure for %s\n", spec.name.c_str());
      return 1;
    }
    auto dec = wb::decompose_wedderburn_orthogonal(spec);
    auto sp = wb::compile_bilinear_plan(spec, dec, wb::LoweringMode::STABLE);
    auto mp = wb::compile_bilinear_plan(spec, dec, wb::LoweringMode::MIN_MUL);
    if (dec.q_orth_err > 1e-12 || dec.f_orth_err > 1e-12 ||
        sp.tensor_max_err > 1e-12 || mp.tensor_max_err > 1e-12) {
      std::fprintf(stderr, "Verification gate failed during compile of %s\n", spec.name.c_str());
      return 1;
    }
    // Count nonzero entries of F (to report Stage 1.5 butterfly sparsity!)
    int f_nnz = 0;
    for (double v : dec.F.data) if (std::abs(v) > 1e-11) ++f_nnz;
    std::printf("[wb_compile] %-7s -> %-24s | ||F^TF-I||=%.2e | F_nnz=%2d/%2d | STABLE=%2dM | MIN_MUL=%2dM (%s)\n",
                spec.name.c_str(), dec.signature().c_str(), dec.f_orth_err,
                f_nnz, spec.dim * spec.dim,
                dec.stable_real_gemms(), dec.min_mul_real_gemms(),
                wb::is_direct_division_leaf(dec) ? "direct-leaf" : "packed-wedderburn");
    targets.push_back({slug, std::move(spec), std::move(dec), std::move(sp), std::move(mp)});
  }

  write_text(fs::path(out_dir) / "wedderburn_abi.h", wb::emit_wedderburn_abi_h(targets));
  write_text(fs::path(out_dir) / "wedderburn_cpu.h", wb::emit_wedderburn_cpu_h(targets));
  write_text(fs::path(out_dir) / "wedderburn_kernels.metal", wb::emit_wedderburn_kernels_metal(targets));

  std::printf("[wb_compile] Emitted standalone bundle (%zu algebras) -> %s/\n",
              targets.size(), out_dir.c_str());
  return 0;
}
