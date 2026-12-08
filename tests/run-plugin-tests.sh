#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
kotlinc \
  "$ROOT/app/src/main/java/com/lamersparky/lamerai/plugins/KjvDocumentSplitter.kt" \
  "$ROOT/app/src/main/java/com/lamersparky/lamerai/plugins/WillStoryBatcher.kt" \
  "$ROOT/app/src/main/java/com/lamersparky/lamerai/plugins/ResumeBuilderInput.kt" \
  "$ROOT/tests/PluginUtilitiesTest.kt" \
  -include-runtime -d "$TMP/plugin-tests.jar"
java -jar "$TMP/plugin-tests.jar"
