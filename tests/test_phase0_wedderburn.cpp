// wedderburn-gemm — Phase 0 / Stage 0-3 FP64 Verification Suite (C1-C5 FP64 + C4-POLAR)
// Origin: [OUR IDEA: wedderburn-gemm]
// Verifies:
//   1. Stage 0: Associativity, unitality, *-involution closure, trace metric + negative rejections
//   2. Stage 1: Zero-handcoding Maehara-Murota orthogonal Wedderburn-Artin decomposition
//               on canonical AND randomly O(d)-rotated C, H, Cl(3,0), R[D4]
//   3. Stage 2: Exact (U, V, W) bilinear plans (STABLE vs MIN_MUL), 10,000 random products,
//               and Higham (1992) dynamic-range cancellation stress test
//   4. Stage 3: Unaligned (103, 99, 19) GEMM, M=1 GEMV, alpha/beta=0 & beta=1 accumulation,
//               automatic Burgisser-Clausen-Shokrollahi cyclic-transpose adjoints (dA, dB),
//               exact dot-product identity, and centered FP64 finite-difference gradcheck
//   5. C4-POLAR: Exact orthogonal PolarNS5 block-diagonalization, algebraic closure (square,
//                tall, wide), and skewed-spectrum R[D4] global vs per-block scaling audit

#include "../src/algebra_spec.hpp"
#include "../src/bilinear_plan.hpp"
#include "../src/linalg_fp64.hpp"
#include "../src/maehara_murota.hpp"
#include "../src/polar_ns5.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace wb;

namespace {

int g_failures = 0;

void check_cond(bool ok, const std::string& msg) {
  if (!ok) {
    ++g_failures;
    std::fprintf(stderr, "  [FAIL] %s\n", msg.c_str());
  }
}

AlgTensorFP64 random_alg_tensor(int d, int rows, int cols, Rng& rng, double scale = 1.0) {
  AlgTensorFP64 T(d, rows, cols, 0.0);
  for (double& v : T.data) v = rng.normal() * scale;
  return T;
}

// Round a double to IEEE-754 binary16 (FP16) precision (10 mantissa bits, 5 exponent bits)
// for honest Higham (1992) precision-gating audit without requiring GPU hardware in Phase 0.
double round_to_fp16(double x) {
  if (!std::isfinite(x) || x == 0.0) return x;
  double ax = std::abs(x);
  if (ax > 65504.0) return (x > 0.0) ? 65504.0 : -65504.0;
  if (ax < 5.9604644775390625e-8) return 0.0;
  int exp = 0;
  double frac = std::frexp(ax, &exp);  // ax = frac * 2^exp, frac in [0.5, 1)
  if (exp < -13) {
    // Subnormal binary16: step = 2^-24
    double q = std::ldexp(std::round(std::ldexp(ax, 24)), -24);
    return (x < 0.0) ? -q : q;
  }
  // Normal binary16: 11 significant bits total -> round(frac * 2^11) * 2^(exp - 11)
  double q = std::ldexp(std::round(std::ldexp(frac, 11)), exp - 11);
  return (x < 0.0) ? -q : q;
}

// Evaluate bilinear (U, V, W) product of two single algebra elements with FP16-rounded inputs
// and FP32 accumulation (simulating simdgroup_matrix FP16->FP32 path for Higham audit).
std::vector<double> eval_plan_fp16_in_fp32_acc(const BilinearPlan& plan,
                                               const std::vector<double>& a,
                                               const std::vector<double>& b) {
  const int d = plan.dim;
  std::vector<float> c(d, 0.0f);
  for (int r = 0; r < plan.rank; ++r) {
    double u_sum = 0.0, v_sum = 0.0;
    for (int i = 0; i < d; ++i) u_sum += plan.U(r, i) * a[i];
    for (int j = 0; j < d; ++j) v_sum += plan.V(r, j) * b[j];
    float u16 = static_cast<float>(round_to_fp16(u_sum));
    float v16 = static_cast<float>(round_to_fp16(v_sum));
    float prod = u16 * v16;
    for (int k = 0; k < d; ++k) {
      c[k] += static_cast<float>(plan.W(r, k)) * prod;
    }
  }
  std::vector<double> out(d);
  for (int k = 0; k < d; ++k) out[k] = static_cast<double>(c[k]);
  return out;
}

}  // namespace

int main() {
  std::printf("========================================================================\n");
  std::printf("  wedderburn-gemm — Phase 0 / Stage 0-3 FP64 Verification Suite\n");
  std::printf("  Target Contract: CirnoMars v0.1 (C1-C5 FP64 + C4-POLAR)\n");
  std::printf("========================================================================\n\n");

  std::vector<AlgebraSpec> canonical_algs = {
      make_complex(),
      make_quaternion(),
      make_cl30(),
      make_dihedral_d4(),
  };

  std::vector<std::string> expected_sigs = {
      "C",
      "H",
      "M_2(C)",
      "R + R + R + R + M_2(R)",
  };

  // --------------------------------------------------------------------------
  // TEST 1: Stage 0 Axioms + Negative Rejection Tests
  // --------------------------------------------------------------------------
  std::printf("[1] Stage 0: Algebraic Axioms & *-Involution Closure (FP64)\n");
  std::vector<AxiomReport> canon_axioms;
  canon_axioms.reserve(canonical_algs.size());
  for (const auto& alg : canonical_algs) {
    AxiomReport ax = verify_axioms(alg);
    std::printf("  %-8s (d=%d): assoc=%.2e unit=%.2e star=%.2e antihom=%.2e trace=%.2e  [%s]\n",
                alg.name.c_str(), alg.dim,
                ax.assoc_max_err, ax.unit_max_err, ax.star_closure_err,
                ax.star_antihom_err, ax.trace_metric_err,
                ax.valid_star_algebra() ? "PASS" : "FAIL");
    check_cond(ax.valid_star_algebra(), alg.name + " failed axioms");
    check_cond(ax.assoc_max_err < 1e-14, alg.name + " assoc >= 1e-14");
    check_cond(ax.star_closure_err < 1e-14, alg.name + " star >= 1e-14");
    check_cond(ax.trace_isometric, alg.name + " trace metric not isometric");
    canon_axioms.push_back(std::move(ax));
  }

  // Negative rejection tests: non-*-closed (radical != 0) & non-associative
  {
    AlgebraSpec dual = make_dual_numbers();
    AxiomReport ax_dual = verify_axioms(dual);
    std::printf("  %-18s: assoc=%.2e star=%.2e valid=%d  [%s]\n",
                dual.name.c_str(), ax_dual.assoc_max_err, ax_dual.star_closure_err,
                ax_dual.valid_star_algebra() ? 1 : 0,
                (!ax_dual.valid_star_algebra() && ax_dual.associative && !ax_dual.star_closed)
                    ? "PASS (rejected)" : "FAIL");
    check_cond(ax_dual.associative && !ax_dual.star_closed && !ax_dual.valid_star_algebra(),
               "Dual numbers should fail *-closure");

    AlgebraSpec broken = make_broken_nonassociative();
    AxiomReport ax_brk = verify_axioms(broken);
    std::printf("  %-18s: assoc=%.2e star=%.2e valid=%d  [%s]\n",
                broken.name.c_str(), ax_brk.assoc_max_err, ax_brk.star_closure_err,
                ax_brk.valid_star_algebra() ? 1 : 0,
                (!ax_brk.associative && !ax_brk.valid_star_algebra()) ? "PASS (rejected)" : "FAIL");
    check_cond(!ax_brk.associative && !ax_brk.valid_star_algebra(),
               "BrokenH should fail associativity");
  }
  std::printf("\n");

  // --------------------------------------------------------------------------
  // TEST 2: Stage 1 Maehara-Murota Orthogonal Wedderburn-Artin Splitting
  //         (Both Canonical Bases AND Randomly O(d)-Rotated Bases!)
  // --------------------------------------------------------------------------
  std::printf("[2] Stage 1: Maehara-Murota Orthogonal Wedderburn-Artin Decomposer (FP64)\n");
  std::vector<WedderburnDecomposition> canon_decs;
  canon_decs.reserve(canonical_algs.size());

  for (size_t idx = 0; idx < canonical_algs.size(); ++idx) {
    const auto& alg = canonical_algs[idx];
    auto t0 = std::chrono::steady_clock::now();
    WedderburnDecomposition dec = decompose_wedderburn_orthogonal(alg);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::string sig = dec.signature();
    bool sig_ok = (sig == expected_sigs[idx]);
    bool num_ok = (dec.q_orth_err < 1e-12 && dec.f_orth_err < 1e-12 &&
                   std::abs(dec.f_cond2 - 1.0) < 1e-12 &&
                   dec.off_block_err < 1e-12 && dec.copy_mismatch_err < 1e-12 &&
                   dec.div_struct_err < 1e-12 && dec.iso_hom_err < 1e-12);

    std::printf("  %-8s -> %-24s | time=%5.2f ms | GEMMs: %2d->%2d (STABLE) / %2d (MIN_MUL)\n",
                alg.name.c_str(), sig.c_str(), ms,
                alg.dim * alg.dim, dec.stable_real_gemms(), dec.min_mul_real_gemms());
    std::printf("             ||Q^TQ-I||=%.2e  ||F^TF-I||=%.2e  k2(F)=%.12f\n",
                dec.q_orth_err, dec.f_orth_err, dec.f_cond2);
    std::printf("             offBlk=%.2e  copyErr=%.2e  divErr=%.2e  homErr=%.2e  [%s]\n",
                dec.off_block_err, dec.copy_mismatch_err, dec.div_struct_err, dec.iso_hom_err,
                (sig_ok && num_ok) ? "PASS" : "FAIL");

    check_cond(sig_ok, alg.name + " unexpected signature: " + sig);
    check_cond(num_ok, alg.name + " numerical decomposition error");

    // Adversarial basis-independence test: scramble structure constants by random R in O(d)!
    Mat R = random_orthogonal(alg.dim, 0xA1B2C3D4ULL + idx * 97);
    AlgebraSpec rot_alg = rotate_basis(alg, R, "_O(d)_rot");
    AxiomReport rot_ax = verify_axioms(rot_alg);
    WedderburnDecomposition rot_dec = decompose_wedderburn_orthogonal(rot_alg, 0x99887766ULL + idx);
    bool rot_ok = (rot_ax.valid_star_algebra() &&
                   rot_dec.signature() == expected_sigs[idx] &&
                   rot_dec.q_orth_err < 1e-12 && rot_dec.f_orth_err < 1e-12 &&
                   rot_dec.off_block_err < 1e-12 && rot_dec.iso_hom_err < 1e-12);
    std::printf("    + Basis-Scrambled %-18s -> %-24s | ||Q^TQ-I||=%.2e hom=%.2e [%s]\n",
                rot_alg.name.c_str(), rot_dec.signature().c_str(),
                rot_dec.q_orth_err, rot_dec.iso_hom_err,
                rot_ok ? "PASS" : "FAIL");
    check_cond(rot_ok, rot_alg.name + " failed basis-independence test");

    canon_decs.push_back(std::move(dec));
  }
  std::printf("\n");

  // --------------------------------------------------------------------------
  // TEST 3: Stage 2 Bilinear (U,V,W) Exactness + 10,000 Random Products Gate
  //         + Higham (1992) Dynamic-Range Cancellation Stress Audit
  // --------------------------------------------------------------------------
  std::printf("[3] Stage 2: Bilinear (U, V, W) Plans & 10,000 Random Products (FP64)\n");
  std::vector<BilinearPlan> stable_plans, minmul_plans;

  for (size_t idx = 0; idx < canonical_algs.size(); ++idx) {
    const auto& alg = canonical_algs[idx];
    const auto& dec = canon_decs[idx];

    for (LoweringMode mode : {LoweringMode::STABLE, LoweringMode::MIN_MUL}) {
      BilinearPlan plan = compile_bilinear_plan(alg, dec, mode);

      Rng rng(0x10000ULL + idx * 17 + (mode == LoweringMode::MIN_MUL ? 1 : 0));
      double max_abs_err = 0.0;
      std::vector<double> a(alg.dim), b(alg.dim), c_plan(alg.dim);

      for (int trial = 0; trial < 10000; ++trial) {
        for (int i = 0; i < alg.dim; ++i) {
          a[i] = rng.uniform(-2.0, 2.0);
          b[i] = rng.uniform(-2.0, 2.0);
        }
        std::vector<double> c_ref = alg.mul(a, b);
        std::fill(c_plan.begin(), c_plan.end(), 0.0);
        for (int r = 0; r < plan.rank; ++r) {
          double u_s = 0.0, v_s = 0.0;
          for (int i = 0; i < alg.dim; ++i) u_s += plan.U(r, i) * a[i];
          for (int j = 0; j < alg.dim; ++j) v_s += plan.V(r, j) * b[j];
          double pr = u_s * v_s;
          for (int k = 0; k < alg.dim; ++k) c_plan[k] += plan.W(r, k) * pr;
        }
        for (int k = 0; k < alg.dim; ++k) {
          max_abs_err = std::max(max_abs_err, std::abs(c_plan[k] - c_ref[k]));
        }
      }

      bool ok = (plan.tensor_max_err < 1e-12 && max_abs_err < 1e-12);
      std::printf("  %-8s [%-7s] rank=%2d (naive=%2d, %.2fx cut) | T_err=%.2e | 10k_max_err=%.2e [%s]\n",
                  alg.name.c_str(), lowering_mode_name(mode).c_str(),
                  plan.rank, alg.dim * alg.dim,
                  static_cast<double>(alg.dim * alg.dim) / plan.rank,
                  plan.tensor_max_err, max_abs_err, ok ? "PASS" : "FAIL");
      check_cond(ok, alg.name + " " + lowering_mode_name(mode) + " 10k product gate failed");

      if (mode == LoweringMode::STABLE) stable_plans.push_back(std::move(plan));
      else minmul_plans.push_back(std::move(plan));
    }
  }

  // Hostile Higham (1992) FP16->FP32 cancellation audit on C and H under component skew
  std::printf("\n  [Hostile Higham (1992) Skew Audit: comp0 ~ 100.0, other comps ~ 0.01 (10^4 skew), FP16->FP32]\n");
  for (int idx : {0, 1}) {  // C and H
    const auto& alg = canonical_algs[idx];
    Rng rng(0x55AA00ULL + idx);
    double max_rel_stable = 0.0, max_rel_minmul = 0.0;
    double max_imag_rel_stable = 0.0, max_imag_rel_minmul = 0.0;

    for (int trial = 0; trial < 2000; ++trial) {
      std::vector<double> a(alg.dim), b(alg.dim);
      a[0] = rng.uniform(50.0, 150.0);
      b[0] = rng.uniform(50.0, 150.0);
      for (int i = 1; i < alg.dim; ++i) {
        a[i] = rng.uniform(-0.02, 0.02);
        b[i] = rng.uniform(-0.02, 0.02);
      }
      auto ref = alg.mul(a, b);
      auto s_out = eval_plan_fp16_in_fp32_acc(stable_plans[idx], a, b);
      auto m_out = eval_plan_fp16_in_fp32_acc(minmul_plans[idx], a, b);

      double ref_norm = 0.0, imag_ref = 0.0;
      for (int k = 0; k < alg.dim; ++k) ref_norm = std::max(ref_norm, std::abs(ref[k]));
      for (int k = 1; k < alg.dim; ++k) imag_ref = std::max(imag_ref, std::abs(ref[k]));

      for (int k = 0; k < alg.dim; ++k) {
        max_rel_stable = std::max(max_rel_stable, std::abs(s_out[k] - ref[k]) / ref_norm);
        max_rel_minmul = std::max(max_rel_minmul, std::abs(m_out[k] - ref[k]) / ref_norm);
      }
      if (imag_ref > 1e-3) {
        for (int k = 1; k < alg.dim; ++k) {
          max_imag_rel_stable = std::max(max_imag_rel_stable, std::abs(s_out[k] - ref[k]) / imag_ref);
          max_imag_rel_minmul = std::max(max_imag_rel_minmul, std::abs(m_out[k] - ref[k]) / imag_ref);
        }
      }
    }
    std::printf("    %-4s | STABLE (%2dM): globalRel=%.2e imagRel=%.2e | MIN_MUL (%2dM): globalRel=%.2e imagRel=%.2e\n",
                alg.name.c_str(), stable_plans[idx].rank, max_rel_stable, max_imag_rel_stable,
                minmul_plans[idx].rank, max_rel_minmul, max_imag_rel_minmul);
  }
  std::printf("\n");

  // --------------------------------------------------------------------------
  // TEST 4: Stage 3 Unaligned GEMM (103, 99, 19), M=1 GEMV, beta=0/1 & Adjoints
  // --------------------------------------------------------------------------
  std::printf("[4] Stage 3: Unaligned GEMM (103x99x19), M=1 GEMV, beta=0/1 & Cyclic-Transpose Adjoints\n");

  for (size_t idx = 0; idx < canonical_algs.size(); ++idx) {
    const auto& alg = canonical_algs[idx];
    const int d = alg.dim;
    Rng rng(0x30000ULL + idx * 31);

    // 4a. Unaligned torture shape: M=103, K=99, N=19 (Contract C2 & C5!)
    const int M = 103, K = 99, N = 19;
    AlgTensorFP64 A = random_alg_tensor(d, M, K, rng, 0.25);
    AlgTensorFP64 B = random_alg_tensor(d, K, N, rng, 0.25);
    AlgTensorFP64 dC = random_alg_tensor(d, M, N, rng, 0.25);
    AlgTensorFP64 C_init = random_alg_tensor(d, M, N, rng, 0.25);
    AlgTensorFP64 dA_init = random_alg_tensor(d, M, K, rng, 0.25);
    AlgTensorFP64 dB_init = random_alg_tensor(d, K, N, rng, 0.25);

    AlgTensorFP64 C_ref(d, M, N), dA_ref(d, M, K), dB_ref(d, K, N);
    naive_alg_gemm_fwd(alg, A, B, C_ref, 1.0, 0.0);
    naive_alg_gemm_bwd_dA(alg, dC, B, dA_ref, 1.0, 0.0);
    naive_alg_gemm_bwd_dB(alg, A, dC, dB_ref, 1.0, 0.0);

    // Verify exact dot-product identity on naive oracle first
    double lhs_dot = alg_tensor_dot(dC, C_ref);
    double da_dot = alg_tensor_dot(dA_ref, A);
    double db_dot = alg_tensor_dot(dB_ref, B);
    double oracle_dot_err = std::max(std::abs(lhs_dot - da_dot), std::abs(lhs_dot - db_dot)) /
                            std::max(1.0, std::abs(lhs_dot));
    check_cond(oracle_dot_err < 1e-13, alg.name + " naive oracle dot-product mismatch");

    // Check beta=1 accumulation reference
    AlgTensorFP64 C_ref_b1 = C_init, dA_ref_b1 = dA_init, dB_ref_b1 = dB_init;
    const double alpha_test = 0.73;
    naive_alg_gemm_fwd(alg, A, B, C_ref_b1, alpha_test, 1.0);
    naive_alg_gemm_bwd_dA(alg, dC, B, dA_ref_b1, alpha_test, 1.0);
    naive_alg_gemm_bwd_dB(alg, A, dC, dB_ref_b1, alpha_test, 1.0);

    for (const BilinearPlan* p : {&stable_plans[idx], &minmul_plans[idx]}) {
      AlgTensorFP64 C_got(d, M, N), dA_got(d, M, K), dB_got(d, K, N);
      bilinear_gemm_fwd(*p, A, B, C_got, 1.0, 0.0);
      bilinear_gemm_bwd_dA(*p, dC, B, dA_got, 1.0, 0.0);
      bilinear_gemm_bwd_dB(*p, A, dC, dB_got, 1.0, 0.0);

      double err_fwd = alg_tensor_max_abs_diff(C_got, C_ref);
      double err_dA = alg_tensor_max_abs_diff(dA_got, dA_ref);
      double err_dB = alg_tensor_max_abs_diff(dB_got, dB_ref);

      double dot_c = alg_tensor_dot(dC, C_got);
      double dot_a = alg_tensor_dot(dA_got, A);
      double dot_b = alg_tensor_dot(dB_got, B);
      double dot_rel = std::max(std::abs(dot_c - dot_a), std::abs(dot_c - dot_b)) /
                       std::max(1.0, std::abs(dot_c));

      // beta=1 & alpha=0.73 accumulation check
      AlgTensorFP64 C_b1 = C_init, dA_b1 = dA_init, dB_b1 = dB_init;
      bilinear_gemm_fwd(*p, A, B, C_b1, alpha_test, 1.0);
      bilinear_gemm_bwd_dA(*p, dC, B, dA_b1, alpha_test, 1.0);
      bilinear_gemm_bwd_dB(*p, A, dC, dB_b1, alpha_test, 1.0);
      double err_b1 = std::max({alg_tensor_max_abs_diff(C_b1, C_ref_b1),
                                alg_tensor_max_abs_diff(dA_b1, dA_ref_b1),
                                alg_tensor_max_abs_diff(dB_b1, dB_ref_b1)});

      // Streaming M=1 GEMV check (1, 37, 29) + zero-matrix check
      AlgTensorFP64 Av = random_alg_tensor(d, 1, 37, rng, 0.5);
      AlgTensorFP64 Bv = random_alg_tensor(d, 37, 29, rng, 0.5);
      AlgTensorFP64 Cv_ref(d, 1, 29), Cv_got(d, 1, 29);
      naive_alg_gemm_fwd(alg, Av, Bv, Cv_ref, 1.0, 0.0);
      bilinear_gemm_fwd(*p, Av, Bv, Cv_got, 1.0, 0.0);
      double err_gemv = alg_tensor_max_abs_diff(Cv_got, Cv_ref);

      AlgTensorFP64 Az(d, 5, 7, 0.0), Bz(d, 7, 3, 0.0), Cz(d, 5, 3, 9.9);
      bilinear_gemm_fwd(*p, Az, Bz, Cz, 1.0, 0.0);
      double err_zero = Cz.frobenius_norm();

      bool ok = (err_fwd < 1e-12 && err_dA < 1e-12 && err_dB < 1e-12 &&
                 dot_rel < 1e-12 && err_b1 < 1e-12 && err_gemv < 1e-12 && err_zero == 0.0);
      std::printf("  %-8s [%-7s] fwd=%.2e dA=%.2e dB=%.2e dot=%.2e b1=%.2e gemv=%.2e [%s]\n",
                  alg.name.c_str(), lowering_mode_name(p->mode).c_str(),
                  err_fwd, err_dA, err_dB, dot_rel, err_b1, err_gemv,
                  ok ? "PASS" : "FAIL");
      check_cond(ok, alg.name + " " + lowering_mode_name(p->mode) + " unaligned GEMM/adjoint gate failed");
    }
  }
  std::printf("\n");

  // --------------------------------------------------------------------------
  // TEST 5: Centered FP64 Finite-Difference Backward Gradcheck (C5)
  //         Tests BOTH:
  //           (a) Bilinear loss L = <dC, A*B> (eps = 1e-3, < 1e-10 ROADMAP gate)
  //           (b) Nonlinear loss L = sum(W * tanh(A*B)) (eps = 1e-5, < 1e-9,
  //               testing true nonlinear chain-rule backprop + beta=1.0 accumulation!)
  // --------------------------------------------------------------------------
  std::printf("[5] Centered FP64 Finite-Difference Backward Parity (Bilinear + Nonlinear tanh, beta=0 & beta=1)\n");
  for (size_t idx = 0; idx < canonical_algs.size(); ++idx) {
    const auto& alg = canonical_algs[idx];
    const int d = alg.dim;
    const int M = 11, K = 9, N = 7;
    Rng rng(0x50000ULL + idx * 43);

    AlgTensorFP64 A = random_alg_tensor(d, M, K, rng, 0.35);
    AlgTensorFP64 B = random_alg_tensor(d, K, N, rng, 0.35);
    AlgTensorFP64 W_loss = random_alg_tensor(d, M, N, rng, 0.35);
    AlgTensorFP64 dA_base = random_alg_tensor(d, M, K, rng, 0.5);
    AlgTensorFP64 dB_base = random_alg_tensor(d, K, N, rng, 0.5);

    auto loss_lin = [&](const BilinearPlan& plan, const AlgTensorFP64& Ax, const AlgTensorFP64& Bx) {
      AlgTensorFP64 C(d, M, N, 0.0);
      bilinear_gemm_fwd(plan, Ax, Bx, C, 1.0, 0.0);
      return alg_tensor_dot(W_loss, C);
    };

    auto loss_nl = [&](const BilinearPlan& plan, const AlgTensorFP64& Ax, const AlgTensorFP64& Bx) {
      AlgTensorFP64 C(d, M, N, 0.0);
      bilinear_gemm_fwd(plan, Ax, Bx, C, 1.0, 0.0);
      double s = 0.0;
      for (size_t i = 0; i < C.data.size(); ++i) s += W_loss.data[i] * std::tanh(C.data[i]);
      return s;
    };

    for (const BilinearPlan* p : {&stable_plans[idx], &minmul_plans[idx]}) {
      // (a) Bilinear loss (beta = 0.0)
      AlgTensorFP64 dA(d, M, K), dB(d, K, N);
      bilinear_gemm_bwd_dA(*p, W_loss, B, dA, 1.0, 0.0);
      bilinear_gemm_bwd_dB(*p, A, W_loss, dB, 1.0, 0.0);

      // (b) Nonlinear tanh loss (with alpha = 0.73, beta = 1.0 accumulation!)
      AlgTensorFP64 C_nl(d, M, N, 0.0);
      bilinear_gemm_fwd(*p, A, B, C_nl, 1.0, 0.0);
      AlgTensorFP64 dC_nl(d, M, N, 0.0);
      for (size_t i = 0; i < C_nl.data.size(); ++i) {
        double th = std::tanh(C_nl.data[i]);
        dC_nl.data[i] = W_loss.data[i] * (1.0 - th * th);
      }
      const double alpha_nl = 0.73;
      AlgTensorFP64 dA_nl = dA_base, dB_nl = dB_base;
      bilinear_gemm_bwd_dA(*p, dC_nl, B, dA_nl, alpha_nl, 1.0);
      bilinear_gemm_bwd_dB(*p, A, dC_nl, dB_nl, alpha_nl, 1.0);

      const double eps_lin = 1e-3;
      const double eps_nl = 1e-5;
      double max_rel_lin = 0.0, max_rel_nl = 0.0;

      for (int probe = 0; probe < 32; ++probe) {
        size_t posA = static_cast<size_t>(rng.next_u64() % A.data.size());
        double origA = A.data[posA];

        A.data[posA] = origA + eps_lin;
        double lp = loss_lin(*p, A, B);
        A.data[posA] = origA - eps_lin;
        double lm = loss_lin(*p, A, B);
        double fd_lin = (lp - lm) / (2.0 * eps_lin);
        max_rel_lin = std::max(max_rel_lin, std::abs(fd_lin - dA.data[posA]) / std::max(1.0, std::abs(fd_lin)));

        A.data[posA] = origA + eps_nl;
        double lp_nl = loss_nl(*p, A, B);
        A.data[posA] = origA - eps_nl;
        double lm_nl = loss_nl(*p, A, B);
        A.data[posA] = origA;
        double fd_nl = (lp_nl - lm_nl) / (2.0 * eps_nl);
        double got_nl = (dA_nl.data[posA] - dA_base.data[posA]) / alpha_nl;
        max_rel_nl = std::max(max_rel_nl, std::abs(fd_nl - got_nl) / std::max(1.0, std::abs(fd_nl)));

        size_t posB = static_cast<size_t>(rng.next_u64() % B.data.size());
        double origB = B.data[posB];

        B.data[posB] = origB + eps_lin;
        double lpb = loss_lin(*p, A, B);
        B.data[posB] = origB - eps_lin;
        double lmb = loss_lin(*p, A, B);
        double fdb_lin = (lpb - lmb) / (2.0 * eps_lin);
        max_rel_lin = std::max(max_rel_lin, std::abs(fdb_lin - dB.data[posB]) / std::max(1.0, std::abs(fdb_lin)));

        B.data[posB] = origB + eps_nl;
        double lpb_nl = loss_nl(*p, A, B);
        B.data[posB] = origB - eps_nl;
        double lmb_nl = loss_nl(*p, A, B);
        B.data[posB] = origB;
        double fdb_nl = (lpb_nl - lmb_nl) / (2.0 * eps_nl);
        double gotb_nl = (dB_nl.data[posB] - dB_base.data[posB]) / alpha_nl;
        max_rel_nl = std::max(max_rel_nl, std::abs(fdb_nl - gotb_nl) / std::max(1.0, std::abs(fdb_nl)));
      }

      bool ok = (max_rel_lin < 1e-10 && max_rel_nl < 1e-9);
      std::printf("  %-8s [%-7s] linFD=%.2e  nlTanhFD(b=1)=%.2e  [%s]\n",
                  alg.name.c_str(), lowering_mode_name(p->mode).c_str(),
                  max_rel_lin, max_rel_nl, ok ? "PASS" : "FAIL");
      check_cond(ok, alg.name + " centered FD gradcheck failed");
    }
  }
  std::printf("\n");

  // --------------------------------------------------------------------------
  // TEST 6: Contract C4-POLAR — Exact Orthogonal PolarNS5 Block-Diagonalization
  //         & Algebraic Closure (Square, Tall, Wide + Skewed-Spectrum R[D4])
  // --------------------------------------------------------------------------
  std::printf("[6] Contract C4-POLAR: Exact Orthogonal PolarNS5 Block-Diagonalization & Closure\n");
  struct ShapeCase { const char* label; int Ka; int Na; };
  std::vector<ShapeCase> shapes = {
      {"Square(8x8)", 8, 8},
      {"Tall(11x7)", 11, 7},
      {"Wide(7x11)", 7, 11},
  };

  for (size_t idx = 0; idx < canonical_algs.size(); ++idx) {
    const auto& alg = canonical_algs[idx];
    const auto& ax = canon_axioms[idx];
    const auto& dec = canon_decs[idx];
    const auto& plan = minmul_plans[idx];
    Rng rng(0x70000ULL + idx * 59);

    for (const auto& sc : shapes) {
      AlgTensorFP64 B = random_alg_tensor(alg.dim, sc.Ka, sc.Na, rng, 0.35);
      PolarVerificationReport pr = verify_polar_ns5_theorem(alg, ax, dec, plan, B);

      bool ok = (pr.fnorm_rel_err < 1e-13 &&
                 pr.shared_scale_max_err < 1e-13 &&
                 pr.alg_gemm_polar_max_err < 1e-13 &&
                 pr.closure_residual < 1e-13);
      std::printf("  %-8s %-11s (%2dx%2d) | fRel=%.2e blkErr=%.2e algErr=%.2e cls=%.2e | cut: %.1fx/%.1fx/%.2fx [%s]\n",
                  alg.name.c_str(), sc.label,
                  alg.dim * sc.Ka, alg.dim * sc.Na,
                  pr.fnorm_rel_err, pr.shared_scale_max_err, pr.alg_gemm_polar_max_err,
                  pr.closure_residual,
                  pr.flop_speedup_real_blocks, pr.flop_speedup_stable_alg, pr.flop_speedup_minmul_alg,
                  ok ? "PASS" : "FAIL");
      check_cond(ok, alg.name + " " + sc.label + " C4-POLAR failed");
    }
  }

  // Hostile C4-POLAR Audit: Skewed-spectrum R[D4] (100x scale on M_2(R) block vs 1x on 1D blocks)
  std::printf("\n  [Hostile C4-POLAR Audit: R[D4] with 100x spectral skew between M_2(R) and R^4 blocks]\n");
  {
    const auto& alg = canonical_algs[3];  // R[D4]
    const auto& ax = canon_axioms[3];
    const auto& dec = canon_decs[3];
    const auto& plan = minmul_plans[3];
    Rng rng(0x99999ULL);
    const int Ka = 8, Na = 8;

    // Construct B directly in Wedderburn space with 100x larger M_2(R) block than R^4 blocks
    AlgTensorFP64 B(alg.dim, Ka, Na, 0.0);
    for (int p = 0; p < Ka; ++p) {
      for (int q = 0; q < Na; ++q) {
        std::vector<double> tilde(alg.dim, 0.0);
        for (const auto& blk : dec.blocks) {
          double amp = (blk.mat_n == 2) ? 100.0 : 1.0;
          for (int r = blk.f_offset; r < blk.f_offset + blk.param_dim; ++r) {
            tilde[r] = rng.normal() * amp;
          }
        }
        // Map back x = F^T * tilde
        for (int i = 0; i < alg.dim; ++i) {
          double s = 0.0;
          for (int r = 0; r < alg.dim; ++r) s += dec.F(r, i) * tilde[r];
          B.at(i, p, q) = s;
        }
      }
    }

    PolarVerificationReport pr = verify_polar_ns5_theorem(alg, ax, dec, plan, B);
    std::printf("    blkErr(vs dense)=%.2e | algErr(vs dense)=%.2e | closure=%.2e\n",
                pr.shared_scale_max_err, pr.alg_gemm_polar_max_err, pr.closure_residual);
    std::printf("    Dense/Shared-Scale 5-step PolarNS5: ||Y^T Y - I||_F=%.3f, relErr(vs exact UV^T)=%.4f\n",
                pr.svd_polar_orth_err_dense, pr.exact_polar_diff_shared);
    std::printf("    Per-Block-Scale    5-step PolarNS5: ||Y^T Y - I||_F=%.3f, relErr(vs exact UV^T)=%.4f\n",
                pr.svd_polar_orth_err_perblk, pr.exact_polar_diff_perblk);
    check_cond(pr.shared_scale_max_err < 1e-13 && pr.alg_gemm_polar_max_err < 1e-13 &&
                   pr.closure_residual < 1e-13,
               "Skewed R[D4] C4-POLAR shared-scale identity failed");
  }

  std::printf("\n========================================================================\n");
  if (g_failures == 0) {
    std::printf("  ALL PHASE 0 / STAGE 0-3 FP64 + C4-POLAR GATES PASSED (0 failures)\n");
  } else {
    std::printf("  FAILED: %d gate failure(s)\n", g_failures);
  }
  std::printf("========================================================================\n");
  return (g_failures == 0) ? 0 : 1;
}
