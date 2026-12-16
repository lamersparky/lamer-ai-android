#!/usr/bin/env python3
"""Keep CMake, Plasma metadata, installer, and documentation on one release."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
checks = {
    "CMake project version is 0.13": 'project(lamer-ai VERSION 0.13 LANGUAGES CXX)' in (ROOT / "CMakeLists.txt").read_text(),
    "Plasma metadata version is 0.13": '"Version": "0.13"' in (ROOT / "src/plasmoid/metadata.json").read_text(),
    "installer builds a 0.13 applet archive": 'LamerAI-0.13.plasmoid' in (ROOT / "install.sh").read_text(),
    "README identifies the 0.13 release": '# Lamer AI 0.13' in (ROOT / "README.md").read_text(),
}
for label, passed in checks.items():
    if not passed:
        raise SystemExit(f"FAIL {label}")
    print(f"PASS {label}")
print("All release-version checks passed.")
