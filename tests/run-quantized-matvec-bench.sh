#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
CXX="${CXX:-c++}"
COMMON=(-std=c++17 -O3 -ffp-contract=fast -Wall -Wextra -Wpedantic -Werror)
DOT_FLAGS=()
case "$(uname -m)" in
  x86_64|amd64) DOT_FLAGS=(-mavx2) ;;
  aarch64|arm64) DOT_FLAGS=(-march=armv8.2-a+dotprod) ;;
esac
"$CXX" "${COMMON[@]}" "${DOT_FLAGS[@]}" -c "$ROOT/app/src/main/cpp/quant_dotprod.cpp" -o "$TMP/quant-dotprod.o"
"$CXX" "${COMMON[@]}" -c "$ROOT/app/src/main/cpp/quant_kernels.cpp" -o "$TMP/quant-kernels.o"
"$CXX" "${COMMON[@]}" "$ROOT/tests/quantized_matvec_bench.cpp" "$TMP/quant-kernels.o" "$TMP/quant-dotprod.o" -o "$TMP/quantized-matvec-bench"
"$TMP/quantized-matvec-bench"
