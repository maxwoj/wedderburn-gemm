#!/usr/bin/env bash
# wedderburn-gemm — Phase 9 (v0.9): Zero-PII & Release Hygiene Gate (P9-REQ-06)
# Scans tracked files for personal paths, cloud URIs, emails, IPv4 addresses, and
# hardcoded temp directories; also verifies SHA-256 checksums in exports/cirnomars_v0.9/MANIFEST.md.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

FAIL=0

echo "=== wedderburn-gemm Clean-Release Hygiene Gate ==="

# Build list of tracked text files (excluding this script and binary images/archives)
FILES=()
while IFS= read -r f; do
  case "$f" in
    tools/check_clean_release.sh|*.png|*.jpg|*.jpeg|*.pdf|*.bin|*.metal-air) continue ;;
  esac
  if [ -f "$f" ]; then
    FILES+=("$f")
  fi
done < <(git ls-files)

if [ ${#FILES[@]} -eq 0 ]; then
  echo "[FAIL] No tracked files found!"
  exit 1
fi

check_pattern() {
  local label="$1"
  local regex="$2"
  local hits
  hits=$(grep -nE "$regex" "${FILES[@]}" 2>/dev/null || true)
  if [ -n "$hits" ]; then
    echo "[FAIL] Forbidden pattern ($label) detected:"
    echo "$hits" | head -n 30
    FAIL=1
  else
    echo "[PASS] Clean: $label"
  fi
}

# Construct regexes without putting literal personal path prefixes in clean prose
P_MAC="/Us""ers/"
P_LIN="/ho""me/"
P_WIN="C:\\\\Us""ers\\\\"
P_TMP="/t""mp/"

check_pattern "macOS user home path" "$P_MAC"
check_pattern "Linux user home path" "$P_LIN"
check_pattern "Windows user home path" "$P_WIN"
check_pattern "Cloud storage URI (gs/s3/az)" "(gs|s3|az)://"
check_pattern "Hardcoded temp directory" "$P_TMP"
check_pattern "Email address / PII" "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
check_pattern "Hardcoded private/public IPv4" "\b(10|172\.(1[6-9]|2[0-9]|3[01])|192\.168)\.[0-9]{1,3}\.[0-9]{1,3}\b"

# Verify locked export MANIFEST.md SHA-256 checksums for v0.9 and v0.11
verify_manifest() {
  local exp_dir="$1"
  local manifest="$exp_dir/MANIFEST.md"
  if [ ! -f "$manifest" ]; then return; fi
  echo "--- Verifying $manifest SHA-256 checksums ---"
  local CHECKED=0
  while IFS= read -r line; do
    local fname=""
    local expected=""
    if [[ "$line" =~ \[([A-Za-z0-9_.-]+)\]\(\./([A-Za-z0-9_.-]+)\).*([0-9a-f]{64}) ]]; then
      fname="${BASH_REMATCH[2]}"
      expected="${BASH_REMATCH[3]}"
    elif [[ "$line" =~ ([0-9a-f]{64})[[:space:]]+\`?([A-Za-z0-9_./-]+)\`? ]]; then
      expected="${BASH_REMATCH[1]}"
      fname="${BASH_REMATCH[2]}"
    fi
    if [ -n "$fname" ] && [ -n "$expected" ]; then
      local target="$exp_dir/$fname"
      if [ ! -f "$target" ]; then
        target="$fname"
      fi
      if [ ! -f "$target" ]; then
        echo "[FAIL] Manifest references missing file: $fname"
        FAIL=1
        continue
      fi
      local actual
      actual=$(shasum -a 256 "$target" | awk '{print $1}')
      if [ "$actual" != "$expected" ]; then
        echo "[FAIL] SHA-256 mismatch on $target (expected $expected, got $actual)"
        FAIL=1
      else
        CHECKED=$((CHECKED + 1))
      fi
    fi
  done < "$manifest"
  if [ "$CHECKED" -gt 0 ]; then
    echo "[PASS] Verified $CHECKED SHA-256 checksums in $manifest"
  else
    echo "[FAIL] No SHA-256 lines parsed in $manifest"
    FAIL=1
  fi
}

verify_manifest "exports/cirnomars_v0.9"
verify_manifest "exports/cirnomars_v0.11"
verify_manifest "exports/cirnomars_v0.12"

if [ "$FAIL" -ne 0 ]; then
  echo "=== CLEAN-RELEASE GATE FAILED ==="
  exit 1
fi
echo "=== CLEAN-RELEASE GATE PASSED (0 PII / 0 PATH LEAKS) ==="
