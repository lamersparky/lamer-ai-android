#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/llama.cpp"
REF="${LLAMA_CPP_REF:-master}"

if [[ -e "$DEST/.git" ]]; then
    printf 'llama.cpp checkout already exists: %s\n' "$DEST"
    printf 'Review upstream changes before updating it; this script will not overwrite it.\n'
    exit 0
fi
if [[ -e "$DEST" ]]; then
    printf 'Refusing to overwrite non-git path: %s\n' "$DEST" >&2
    exit 1
fi
mkdir -p "$ROOT/third_party"
git clone --depth 1 --recurse-submodules --shallow-submodules --branch "$REF" https://github.com/ggml-org/llama.cpp.git "$DEST"
REVISION="$(git -C "$DEST" rev-parse HEAD)"
printf '\nFetched llama.cpp ref %s at %s.\n' "$REF" "$REVISION"
printf 'The next Android build detects this checkout automatically.\n'
printf '\nNOTE: review upstream changes and test on-device before release.\n'
