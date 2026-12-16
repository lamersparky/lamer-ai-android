#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
JAVAC="$(command -v javac)"
JHOME="$(dirname -- "$(dirname -- "$(readlink -f -- "$JAVAC")")")"
cmake -S "$ROOT/app/src/main/cpp" -B "$TMP/build" \
  -DCMAKE_CXX_FLAGS="-I$JHOME/include -I$JHOME/include/linux -Werror" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$TMP/build" --parallel 2
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror \
  "$ROOT/app/src/main/cpp/lamer_engine.cpp" "$ROOT/app/src/main/cpp/quant_kernels.cpp" "$ROOT/tests/native_engine_smoke.cpp" \
  -o "$TMP/lamer-engine-smoke"
"$TMP/lamer-engine-smoke"
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror \
  "$ROOT/app/src/main/cpp/quant_kernels.cpp" "$ROOT/tests/quantization_check.cpp" \
  -o "$TMP/quantization-check"
"$TMP/quantization-check"
