#pragma once
// wedderburn-gemm — Zero-Dependency General Structure-Constant Spec Parser (.wb)
// Origin: [OUR IDEA: wedderburn-gemm]
// Supports arbitrary finite-dimensional real associative algebras via:
//   - Sparse structure-constant tables: `T i j k val` (e_i * e_j += val * e_k)
//   - Clifford algebra generator shortcut: `clifford p q r` (Cl(p,q,r), dim = 2^(p+q+r))
//   - Cyclic group algebra shortcut: `cyclic n` (R[C_n], dim = n <= 256)
//   - Elementary abelian 2-group shortcut: `boolean k` / `wht k` (R[(Z/2)^k], dim = 2^k <= 256)
// Comments start with `#`. Zero external dependencies.

#include "abelian_butterfly.hpp"
#include "algebra_spec.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wb {

struct ParsedAlgebraSpec {
  std::string slug;
  AlgebraSpec spec;
};

// General Clifford algebra Cl(p, q, r): p (+1), q (-1), r (0) anticommuting generators, dim = 2^(p+q+r)
inline AlgebraSpec make_clifford_pqr(int p, int q, int r, const std::string& custom_name = "") {
  const int m = p + q + r;
  if (m < 0 || m > 5) throw std::runtime_error("Cl(p,q,r) requires 0 <= p+q+r <= 5 (dim <= 32)");
  const int d = 1 << m;
  std::vector<double> sig(m, 0.0);
  for (int i = 0; i < p; ++i) sig[i] = 1.0;
  for (int i = p; i < p + q; ++i) sig[i] = -1.0;
  for (int i = p + q; i < m; ++i) sig[i] = 0.0;

  AlgebraSpec alg;
  alg.name = custom_name.empty()
                 ? ("Cl(" + std::to_string(p) + "," + std::to_string(q) + "," + std::to_string(r) + ")")
                 : custom_name;
  alg.dim = d;
  alg.basis_names.resize(d);
  for (int mask = 0; mask < d; ++mask) {
    if (mask == 0) { alg.basis_names[mask] = "1"; continue; }
    std::string bn = "e";
    for (int bit = 0; bit < m; ++bit) if (mask & (1 << bit)) bn += std::to_string(bit);
    alg.basis_names[mask] = bn;
  }
  alg.T.assign(size_t(d) * d * d, 0.0);
  for (int a = 0; a < d; ++a) {
    for (int b = 0; b < d; ++b) {
      int swaps = 0;
      for (int j = 0; j < m; ++j) {
        if (a & (1 << j)) {
          for (int i = 0; i < j; ++i) if (b & (1 << i)) ++swaps;
        }
      }
      double coeff = (swaps & 1) ? -1.0 : 1.0;
      int overlap = a & b;
      for (int k = 0; k < m; ++k) if (overlap & (1 << k)) coeff *= sig[k];
      if (std::abs(coeff) > 1e-15) alg.at(a, b, a ^ b) = coeff;
    }
  }
  return alg;
}

// Cyclic group algebra R[C_n] (e_i * e_j = e_{(i+j) mod n})
inline AlgebraSpec make_cyclic_group(int n, const std::string& custom_name = "") {
  if (n < 1 || n > 256) throw std::runtime_error("R[C_n] requires 1 <= n <= 256");
  AlgebraSpec alg;
  alg.name = custom_name.empty() ? ("R[C_" + std::to_string(n) + "]") : custom_name;
  alg.dim = n;
  alg.basis_names.resize(n);
  for (int i = 0; i < n; ++i) alg.basis_names[i] = (i == 0) ? "1" : ("g" + std::to_string(i));
  alg.T.assign(size_t(n) * n * n, 0.0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      alg.at(i, j, (i + j) % n) = 1.0;
  return alg;
}

inline std::string sanitize_slug(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (std::isalnum(static_cast<unsigned char>(c))) out.push_back(char(std::tolower(static_cast<unsigned char>(c))));
    else if (c == '_') out.push_back('_');
  }
  if (out.empty() || std::isdigit(static_cast<unsigned char>(out[0]))) out = "alg_" + out;
  return out;
}

inline ParsedAlgebraSpec parse_wb_spec_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Cannot open algebra spec file: " + path);

  std::string name, slug;
  int dim = 0;
  bool built_shortcut = false;
  AlgebraSpec alg;
  std::vector<std::string> basis;
  struct Entry { int i, j, k; double val; };
  std::vector<Entry> entries;

  std::string line;
  int lineno = 0;
  while (std::getline(ifs, line)) {
    ++lineno;
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    std::istringstream iss(line);
    std::string kw;
    if (!(iss >> kw)) continue;

    if (kw == "name") {
      std::getline(iss, name);
      size_t p = name.find_first_not_of(" \t\r");
      name = (p == std::string::npos) ? "" : name.substr(p);
      while (!name.empty() && (name.back() == ' ' || name.back() == '\t' || name.back() == '\r')) name.pop_back();
    } else if (kw == "slug") {
      iss >> slug;
      slug = sanitize_slug(slug);
    } else if (kw == "dim") {
      if (!(iss >> dim) || dim < 1 || dim > 32) {
        throw std::runtime_error(path + ":" + std::to_string(lineno) + ": invalid dim (must be 1..32)");
      }
    } else if (kw == "basis") {
      basis.clear();
      std::string b;
      while (iss >> b) basis.push_back(b);
    } else if (kw == "T" || kw == "mul") {
      int i = 0, j = 0, k = 0;
      double v = 0.0;
      if (!(iss >> i >> j >> k >> v)) {
        throw std::runtime_error(path + ":" + std::to_string(lineno) + ": expected `T i j k val`");
      }
      entries.push_back({i, j, k, v});
    } else if (kw == "clifford") {
      int p = 0, q = 0, r = 0;
      if (!(iss >> p >> q >> r)) {
        throw std::runtime_error(path + ":" + std::to_string(lineno) + ": expected `clifford p q r`");
      }
      alg = make_clifford_pqr(p, q, r, name);
      dim = alg.dim;
      built_shortcut = true;
    } else if (kw == "cyclic") {
      int n = 0;
      if (!(iss >> n)) {
        throw std::runtime_error(path + ":" + std::to_string(lineno) + ": expected `cyclic n`");
      }
      alg = make_cyclic_group(n, name);
      dim = alg.dim;
      built_shortcut = true;
    } else if (kw == "boolean" || kw == "wht") {
      int k = 0;
      if (!(iss >> k)) {
        throw std::runtime_error(path + ":" + std::to_string(lineno) + ": expected `boolean k`");
      }
      alg = abelian::make_boolean_group(k, name);
      dim = alg.dim;
      built_shortcut = true;
    } else {
      throw std::runtime_error(path + ":" + std::to_string(lineno) + ": unknown directive `" + kw + "`");
    }
  }

  if (!built_shortcut) {
    if (dim <= 0) throw std::runtime_error(path + ": missing `dim` (or `clifford`/`cyclic`) directive");
    alg.name = name.empty() ? path : name;
    alg.dim = dim;
    alg.T.assign(size_t(dim) * dim * dim, 0.0);
    alg.basis_names.resize(dim);
    for (int i = 0; i < dim; ++i) {
      alg.basis_names[i] = (i < int(basis.size())) ? basis[i] : ("e" + std::to_string(i));
    }
  } else if (!name.empty()) {
    alg.name = name;
  }

  for (const auto& e : entries) {
    if (e.i < 0 || e.i >= alg.dim || e.j < 0 || e.j >= alg.dim || e.k < 0 || e.k >= alg.dim) {
      throw std::runtime_error(path + ": structure-constant index out of bounds for dim=" + std::to_string(alg.dim));
    }
    alg.at(e.i, e.j, e.k) += e.val;
  }

  if (slug.empty()) slug = sanitize_slug(alg.name);
  return {slug, std::move(alg)};
}

}  // namespace wb
