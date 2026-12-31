// wedderburn-gemm — Standalone Zero-Dependency General Algebra Compiler Driver
// Origin: [OUR IDEA: wedderburn-gemm]
// Automatically classifies and compiles arbitrary finite-dimensional real associative algebras:
//   - Semisimple *-algebras -> Stage 1 Maehara-Murota orthogonal Wedderburn-Artin (kappa_2 = 1)
//   - Non-semisimple square-zero free-module radical algebras -> Stage 1B Bremner radical quotient
//   - Emits standalone C++20/NEON/Metal 3 & 4 artifacts:
//       wedderburn_abi.h, wedderburn_cpu.h, wedderburn_kernels.metal
//
// Usage:
//   ./build/wb_compile <out_dir> [--mvp | --all] [--with-radical] [--spec <file.wb> ...]
//   ./build/wb_compile --help

#include "algebra_spec.hpp"
#include "bilinear_plan.hpp"
#include "codegen.hpp"
#include "cuda_codegen.hpp"
#include "fused1d_codegen.hpp"
#include "maehara_murota.hpp"
#include "octonion_plan.hpp"
#include "radical_decomp.hpp"
#include "spec_parser.hpp"
#include "subbyte_v09_codegen.hpp"
#include "wb_autotune.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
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

static void print_usage(const char* prog) {
  std::printf(
      "Usage: %s <out_dir> [--mvp | --all] [--with-radical] [--cuda] [--phase7] [--phase9] [--autotune-lock <json>] [--spec <file.wb> ...]\n"
      "Options:\n"
      "  --mvp                 Built-in division leaves only (C, H)\n"
      "  --all                 All 4 built-in semisimple algebras (C, H, Cl(3,0), R[D4]) [default if no --spec]\n"
      "  --with-radical        Also compile built-in radical algebras (Dual, DH(SE3), 3D PGA Cl(3,0,1))\n"
      "  --cuda                Also emit portable zero-dependency NVIDIA CUDA header (wedderburn_cuda.cuh)\n"
      "  --phase7              Also include Spacetime Cl(3,1) + emit wedderburn_fused1d.metal, wedderburn_octonion.h, wedderburn_mps.h\n"
      "  --phase9              Emit flat extern \"C\" wrapper (wedderburn_c_api.h) + default zero-spill schedule lockfile (wb_schedule_lock.json)\n"
      "  --autotune-lock <f>   Load and validate a wb_autotune JSON lockfile and embed selected tile metadata into wedderburn_abi.h\n"
      "  --spec <file>         Parse & auto-classify a custom .wb algebra spec (repeatable)\n"
      "  --help                Show this message\n",
      prog);
}

int main(int argc, char** argv) {
  std::string out_dir;
  bool mvp_only = false;
  bool explicit_all = false;
  bool with_radical = false;
  bool with_cuda = false;
  bool with_phase7 = false;
  bool with_phase9 = false;
  std::string autotune_lock_path;
  std::vector<std::string> spec_files;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
    else if (a == "--mvp") mvp_only = true;
    else if (a == "--all") explicit_all = true;
    else if (a == "--with-radical") with_radical = true;
    else if (a == "--cuda") with_cuda = true;
    else if (a == "--phase7") with_phase7 = true;
    else if (a == "--phase9") with_phase9 = true;
    else if (a == "--autotune-lock") {
      if (i + 1 >= argc) { std::fprintf(stderr, "Missing file after --autotune-lock\n"); return 1; }
      autotune_lock_path = argv[++i];
    } else if (a == "--spec") {
      if (i + 1 >= argc) { std::fprintf(stderr, "Missing file after --spec\n"); return 1; }
      spec_files.push_back(argv[++i]);
    } else if (!a.empty() && a[0] == '-') {
      std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
      return 1;
    } else if (out_dir.empty()) {
      out_dir = a;
    } else {
      std::fprintf(stderr, "Unexpected positional argument: %s\n", a.c_str());
      return 1;
    }
  }
  if (out_dir.empty()) out_dir = "exports/cirnomars_v0.5";

  std::vector<std::pair<std::string, wb::AlgebraSpec>> inputs;
  const bool include_builtins = spec_files.empty() || mvp_only || explicit_all;
  if (include_builtins) {
    inputs.emplace_back("c", wb::make_complex());
    inputs.emplace_back("h", wb::make_quaternion());
    if (!mvp_only) {
      inputs.emplace_back("cl30", wb::make_cl30());
      inputs.emplace_back("d4", wb::make_dihedral_d4());
      if (with_phase7) inputs.emplace_back("cl31", wb::make_spacetime_cl31());
    }
  } else {
    // Always include C & H leaf kernels when compiling custom specs so M_n(C)/M_n(H) blocks have leaf ops
    inputs.emplace_back("c", wb::make_complex());
    inputs.emplace_back("h", wb::make_quaternion());
  }
  if (with_radical) {
    inputs.emplace_back("dual", wb::make_dual_numbers());
    inputs.emplace_back("dh", wb::make_dual_quaternions());
    inputs.emplace_back("pga3d", wb::make_pga3d());
  }
  for (const auto& sf : spec_files) {
    try {
      auto parsed = wb::parse_wb_spec_file(sf);
      inputs.emplace_back(std::move(parsed.slug), std::move(parsed.spec));
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[wb_compile] Spec parse error (%s): %s\n", sf.c_str(), ex.what());
      return 1;
    }
  }

  std::set<std::string> seen_slugs;
  std::vector<wb::CodegenTarget> targets;
  std::vector<wb::radical_codegen::RadicalCodegenTarget> rtargets;

  for (auto& [slug, spec] : inputs) {
    if (!seen_slugs.insert(slug).second) {
      std::fprintf(stderr, "[wb_compile] Duplicate algebra slug: %s\n", slug.c_str());
      return 1;
    }
    auto ax = wb::verify_axioms(spec);
    if (ax.assoc_max_err > 1e-10) {
      std::fprintf(stderr, "[wb_compile] FAIL-CLOSED: %s is NOT associative (assoc_err=%.2e)\n",
                   spec.name.c_str(), ax.assoc_max_err);
      return 1;
    }

    if (ax.valid_star_algebra()) {
      // Semisimple *-algebra -> Stage 1 Maehara-Murota orthogonal Wedderburn-Artin
      auto dec = wb::decompose_wedderburn_orthogonal(spec);
      auto sp = wb::compile_bilinear_plan(spec, dec, wb::LoweringMode::STABLE);
      auto mp = wb::compile_bilinear_plan(spec, dec, wb::LoweringMode::MIN_MUL);
      if (dec.q_orth_err > 1e-12 || dec.f_orth_err > 1e-12 ||
          sp.tensor_max_err > 1e-12 || mp.tensor_max_err > 1e-12) {
        std::fprintf(stderr, "[wb_compile] Verification gate failed during compile of %s\n", spec.name.c_str());
        return 1;
      }
      int f_nnz = 0;
      for (double v : dec.F.data) if (std::abs(v) > 1e-11) ++f_nnz;
      std::printf("[wb_compile] %-12s -> %-24s | ||F^TF-I||=%.2e | F_nnz=%2d/%2d | STABLE=%2dM | MIN_MUL=%2dM (%s)\n",
                  spec.name.c_str(), dec.signature().c_str(), dec.f_orth_err,
                  f_nnz, spec.dim * spec.dim,
                  dec.stable_real_gemms(), dec.min_mul_real_gemms(),
                  wb::is_direct_division_leaf(dec) ? "direct-leaf" : "packed-wedderburn");
      targets.push_back({slug, std::move(spec), std::move(dec), std::move(sp), std::move(mp)});
    } else {
      // Non-semisimple associative algebra -> Stage 1B Bremner trace-form radical quotient!
      try {
        auto rdec = wb::decompose_radical_skew_dual(spec);
        auto sp = wb::compile_radical_bilinear_plan(spec, rdec, wb::LoweringMode::STABLE);
        auto mp = wb::compile_radical_bilinear_plan(spec, rdec, wb::LoweringMode::MIN_MUL);
        if (rdec.rad_sq_err > 1e-12 || rdec.j_orth_err > 1e-12 || rdec.tau_orth_err > 1e-12 ||
            rdec.recon_err > 1e-12 || sp.tensor_max_err > 1e-12 || mp.tensor_max_err > 1e-12) {
          std::fprintf(stderr, "[wb_compile] Stage 1B verification failed for %s\n", spec.name.c_str());
          return 1;
        }
        std::printf("[wb_compile] %-12s -> %-24s | ||J^TJ-I||=%.2e | rad=%2d/%2d | STABLE=%2dM | MIN_MUL=%2dM (radical-bremner)\n",
                    spec.name.c_str(), rdec.signature().c_str(), rdec.j_orth_err,
                    rdec.rad_dim, rdec.dim,
                    rdec.stable_real_gemms(), rdec.min_mul_real_gemms());
        rtargets.push_back({slug, std::move(spec), std::move(rdec)});
      } catch (const std::exception& ex) {
        std::fprintf(stderr, "[wb_compile] FAIL-CLOSED (%s): %s\n", spec.name.c_str(), ex.what());
        return 1;
      }
    }
  }

  std::vector<wb::autotune::LockEntry> lock_entries;
  if (!autotune_lock_path.empty()) {
    std::ifstream ifs(autotune_lock_path, std::ios::binary);
    if (!ifs) {
      std::fprintf(stderr, "[wb_compile] Failed to open --autotune-lock file: %s\n", autotune_lock_path.c_str());
      return 1;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    if (!wb::autotune::parse_lockfile_json(ss.str(), lock_entries)) {
      std::fprintf(stderr, "[wb_compile] Invalid or spill-violating --autotune-lock JSON: %s\n", autotune_lock_path.c_str());
      return 1;
    }
    std::printf("[wb_compile] Loaded %zu verified zero-spill schedules from %s\n",
                lock_entries.size(), autotune_lock_path.c_str());
  }

  fs::create_directories(out_dir);

  std::string abi_src = wb::emit_wedderburn_abi_h(targets) + wb::radical_codegen::emit_radical_abi_ext(rtargets);
  if (!lock_entries.empty()) {
    std::ostringstream lss;
    lss << "\n#if !defined(__METAL_VERSION__)\n"
        << "// Phase 9 (v0.9): Verified Zero-Spill Autotune Lock Metadata\n"
        << "struct WbAutotuneLockEntry {\n"
        << "  const char* arch; const char* alg; const char* prec;\n"
        << "  uint32_t M, N, K, tile_m, tile_n, tile_k, smem_swizzle, in_reg_dequant, l1_k_blk, smem_bytes, est_regs;\n"
        << "};\n"
        << "static constexpr uint32_t WB_AUTOTUNE_LOCK_COUNT = " << lock_entries.size() << "U;\n"
        << "static constexpr WbAutotuneLockEntry WB_AUTOTUNE_LOCK[" << lock_entries.size() << "] = {\n";
    for (const auto& e : lock_entries) {
      lss << "  {\"" << e.arch << "\", \"" << e.alg << "\", \"" << e.prec << "\", "
          << e.M << "U, " << e.N << "U, " << e.K << "U, "
          << e.knobs.tile_m << "U, " << e.knobs.tile_n << "U, " << e.knobs.tile_k << "U, "
          << e.knobs.smem_swizzle << "U, " << e.knobs.in_reg_dequant << "U, " << e.knobs.l1_k_blk << "U, "
          << e.smem_bytes << "U, " << e.est_regs << "U},\n";
    }
    lss << "};\n#endif\n";
    abi_src += lss.str();
  }
  std::string cpu_src = wb::emit_wedderburn_cpu_h(targets) + wb::radical_codegen::emit_radical_cpu_ext(rtargets);
  std::string metal_src = wb::emit_wedderburn_kernels_metal(targets);
  if (!rtargets.empty()) {
    std::ostringstream rss;
    rss << "\n#if __METAL_VERSION__ >= 400\n";
    for (const auto& rt : rtargets) {
      wb::radical_codegen::emit_radical_algebra_kernels_metal(rss, rt.slug, rt.rdec);
    }
    rss << "#endif  // __METAL_VERSION__ >= 400\n";
    metal_src += rss.str();
  }

  write_text(fs::path(out_dir) / "wedderburn_abi.h", abi_src);
  write_text(fs::path(out_dir) / "wedderburn_cpu.h", cpu_src);
  write_text(fs::path(out_dir) / "wedderburn_kernels.metal", metal_src);
  if (with_cuda) {
    write_text(fs::path(out_dir) / "wedderburn_cuda.cuh", wb::cuda_codegen::emit_wedderburn_cuda_cuh(targets, rtargets));
    write_text(fs::path(out_dir) / "wedderburn_cuda_cublas.cuh", wb::cuda_codegen::emit_wedderburn_cuda_cublas_cuh());
  }
  if (with_phase7) {
    const wb::WedderburnDecomposition *dec_cl31 = nullptr, *dec_cl30 = nullptr, *dec_d4 = nullptr;
    for (const auto& t : targets) {
      if (t.slug == "cl31") dec_cl31 = &t.dec;
      else if (t.slug == "cl30") dec_cl30 = &t.dec;
      else if (t.slug == "d4") dec_d4 = &t.dec;
    }
    if (!dec_cl31 || !dec_cl30 || !dec_d4) {
      std::fprintf(stderr, "[wb_compile] --phase7 requires --all (cl30, d4, cl31)\n");
      return 1;
    }
    auto oct_na = wb::compile_cayley_dickson_octonion(wb::make_octonion(), wb::LoweringMode::MIN_MUL);
    std::printf("[wb_compile] %-12s -> %-24s | is_assoc=0 | R=%2d/64 (-50.0%%) | tensor=%.2e (cayley-dickson)\n",
                "O", "H (+) l*H (non-assoc)", oct_na.plan.rank, oct_na.plan.tensor_max_err);
    write_text(fs::path(out_dir) / "wedderburn_fused1d.metal",
               wb::fused1d::emit_phase7_fused1d_metal_source(*dec_cl31, *dec_cl30, *dec_d4, oct_na.plan));
    write_text(fs::path(out_dir) / "wedderburn_octonion.h",
               wb::fused1d::emit_standalone_octonion_h(oct_na));
    write_text(fs::path(out_dir) / "wedderburn_mps.h",
               wb::fused1d::emit_standalone_mps_h());
  }
  if (with_phase9) {
    write_text(fs::path(out_dir) / "wedderburn_c_api.h",
               wb::subbyte_v09::emit_standalone_c_api_h());
    if (autotune_lock_path.empty()) {
      auto sweep = wb::autotune::run_default_flagship_sweep();
      write_text(fs::path(out_dir) / "wb_schedule_lock.json",
                 wb::autotune::format_lockfile_json(sweep));
    }
  }

  std::printf("[wb_compile] Emitted standalone bundle (%zu semisimple + %zu radical algebras%s%s%s) -> %s/\n",
              targets.size(), rtargets.size(),
              with_cuda ? " + CUDA" : "",
              with_phase7 ? " + Phase7(Fused1D/Oct/MPS)" : "",
              with_phase9 ? " + Phase9(SubByte/C-ABI/Autotune)" : "",
              out_dir.c_str());
  return 0;
}
