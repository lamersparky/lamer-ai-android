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
DOT_FLAGS=()
case "$(uname -m)" in
  x86_64|amd64) DOT_FLAGS=(-mavx2) ;;
esac
FLOAT_FLAGS=()
case "$(uname -m)" in
  x86_64|amd64) FLOAT_FLAGS=(-mavx2 -mfma -mf16c) ;;
esac
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror "${DOT_FLAGS[@]}" \
  -c "$ROOT/app/src/main/cpp/quant_dotprod.cpp" -o "$TMP/quant-dotprod.o"
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror "${FLOAT_FLAGS[@]}" \
  -c "$ROOT/app/src/main/cpp/float_dotprod.cpp" -o "$TMP/float-dotprod.o"
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror \
  "$ROOT/app/src/main/cpp/lamer_engine.cpp" "$ROOT/app/src/main/cpp/quant_kernels.cpp" "$TMP/quant-dotprod.o" "$TMP/float-dotprod.o" "$ROOT/tests/native_engine_smoke.cpp" \
  -pthread -o "$TMP/lamer-engine-smoke"
c++ -std=c++17 -O2 -pthread -Wall -Wextra -Wpedantic -Werror \
  "$ROOT/app/src/main/cpp/lamer_engine.cpp" "$ROOT/app/src/main/cpp/quant_kernels.cpp" "$TMP/quant-dotprod.o" "$TMP/float-dotprod.o" "$ROOT/tests/q4k_engine_smoke.cpp" \
  -o "$TMP/q4k-engine-smoke"
"$TMP/q4k-engine-smoke"
"$TMP/lamer-engine-smoke"
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror \
  "$ROOT/app/src/main/cpp/quant_kernels.cpp" "$TMP/quant-dotprod.o" "$ROOT/tests/quantization_check.cpp" \
  -o "$TMP/quantization-check"
"$TMP/quantization-check"

c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror "${FLOAT_FLAGS[@]}" \
  "$ROOT/app/src/main/cpp/float_dotprod.cpp" "$ROOT/tests/float_kernel_check.cpp" \
  -o "$TMP/float-kernel-check"
"$TMP/float-kernel-check"

c++ -std=c++17 -O2 -pthread -Wall -Wextra -Wpedantic -Werror \
  "$ROOT/tests/cpu_pool_check.cpp" -o "$TMP/cpu-pool-check"
"$TMP/cpu-pool-check"
