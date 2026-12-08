#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")")"
command -v gradle >/dev/null 2>&1 || { echo "Install Gradle 9.3.1+ or use Android Studio first." >&2; exit 1; }
gradle wrapper --gradle-version 9.3.1 --distribution-type bin
