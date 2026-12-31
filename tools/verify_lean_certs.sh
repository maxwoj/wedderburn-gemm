#!/usr/bin/env bash
# wedderburn-gemm — Phase 10 (v0.10): 3-Layer Lean 4 Bilinear Certificate Verifier (P10-REQ-04)
# Blueprint adapted from bigospeedrun/verifier:
#   Layer 1: Frozen spec (formal/lean4/WedderburnSpec.lean)
#   Layer 2: Lean v4.34.1 kernel compilation of WedderburnCerts.lean (zero sorry)
#   Layer 3: Automated axiom audit (AxiomAudit.lean: zero sorryAx, zero native_decide/ofReduceBool)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

TOOLCHAIN="${WB_LEAN_TOOLCHAIN:-leanprover/lean4:v4.34.1}"
LEAN_DIR="$ROOT_DIR/formal/lean4"
OUT_DIR="$ROOT_DIR/build/lean4"
mkdir -p "$OUT_DIR"

echo "=== wedderburn-gemm Lean 4 Bilinear Certificate Gate ($TOOLCHAIN) ==="

if ! command -v elan >/dev/null 2>&1; then
  echo "[FAIL] elan not found on PATH"
  exit 1
fi

# Layer 0: Textual zero-sorry / zero-native_decide scan
if grep -nE '\b(sorry|admit|axiom|native_decide)\b' "$LEAN_DIR/WedderburnSpec.lean" "$LEAN_DIR/WedderburnCerts.lean" >/dev/null 2>&1; then
  echo "[FAIL] Forbidden token (sorry/admit/axiom/native_decide) found in Lean proof files!"
  grep -nE '\b(sorry|admit|axiom|native_decide)\b' "$LEAN_DIR/WedderburnSpec.lean" "$LEAN_DIR/WedderburnCerts.lean"
  exit 1
fi
echo "[PASS] Static scan: 0 sorry, 0 admit, 0 custom axiom, 0 native_decide"

# Layer 1 & 2: Compile frozen spec + certificate proofs with Lean v4.34.1 kernel
LEAN_PATH="$OUT_DIR" elan run "$TOOLCHAIN" lean -o "$OUT_DIR/WedderburnSpec.olean" "$LEAN_DIR/WedderburnSpec.lean"
echo "[PASS] Kernel built WedderburnSpec.lean (frozen spec)"

LEAN_PATH="$OUT_DIR" elan run "$TOOLCHAIN" lean -o "$OUT_DIR/WedderburnCerts.olean" "$LEAN_DIR/WedderburnCerts.lean"
echo "[PASS] Kernel verified WedderburnCerts.lean (Gauss 3M, Howell-Lafon 8M, Octonion 32M, BCS Adjoints)"

# Layer 3: Automated constructive axiom audit (strict subset of standard Lean axioms: ONLY propext / Quot.sound; NO sorryAx, NO Classical.choice, NO native_decide!)
AUDIT_OUT="$(LEAN_PATH="$OUT_DIR" elan run "$TOOLCHAIN" lean "$LEAN_DIR/AxiomAudit.lean" 2>&1)"
echo "$AUDIT_OUT"

if echo "$AUDIT_OUT" | grep -E 'sorryAx|Lean\.ofReduceBool|Lean\.trustCompiler|Classical\.choice' >/dev/null 2>&1; then
  echo "[FAIL] Forbidden axiom detected in Lean 4 axiom audit!"
  exit 1
fi

# Verify every single line reports either "does not depend on any axioms" or ONLY [propext] / [propext, Quot.sound]
VERIFIED_COUNT=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  if [[ "$line" == *"does not depend on any axioms" ]] || \
     [[ "$line" == *"depends on axioms: [propext]" ]] || \
     [[ "$line" == *"depends on axioms: [Quot.sound]" ]] || \
     [[ "$line" == *"depends on axioms: [propext, Quot.sound]" ]] || \
     [[ "$line" == *"depends on axioms: [Quot.sound, propext]" ]]; then
    VERIFIED_COUNT=$((VERIFIED_COUNT + 1))
  else
    echo "[FAIL] Non-whitelisted axiom output line: $line"
    exit 1
  fi
done <<< "$AUDIT_OUT"

if [ "$VERIFIED_COUNT" -ne 8 ]; then
  echo "[FAIL] Expected exactly 8 certified theorem audit lines (got $VERIFIED_COUNT)"
  exit 1
fi

echo "[PASS] Constructive axiom audit: all $VERIFIED_COUNT/8 theorems verified (0 sorryAx, 0 Classical.choice, 0 ofReduceBool)!"
echo "=== LEAN 4 CERTIFICATE GATE PASSED ==="
