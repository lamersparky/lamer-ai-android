#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror \
 "$ROOT/app/src/main/cpp/gemma4_text.cpp" "$ROOT/tests/gemma4_architecture_check.cpp" \
 -o "$TMP/gemma4-architecture-check"
"$TMP/gemma4-architecture-check"
