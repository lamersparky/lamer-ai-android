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
