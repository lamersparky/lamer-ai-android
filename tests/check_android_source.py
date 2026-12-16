#!/usr/bin/env python3
"""Static contract checks for the LAMER-AI Android 0.0 starter."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cmake = (ROOT / "CMakeLists.txt").read_text()
manifest = (ROOT / "android/AndroidManifest.xml").read_text()
controller_h = (ROOT / "src/chatcontroller.h").read_text()
controller_cpp = (ROOT / "src/chatcontroller.cpp").read_text()
qml = (ROOT / "qml/Main.qml").read_text()
workflow = (ROOT / ".github/workflows/android-build.yml").read_text()

checks = {
    "Android fork starts at version 0.0": "project(lamer-ai-android VERSION 0.0" in cmake,
    "Android target is ARM64-buildable Qt Quick": all(token in cmake for token in (
        "Qt6 6.9 REQUIRED COMPONENTS Core Gui Qml Quick Network",
        "qt_add_qml_module(lamer-ai-android",
        "QT_ANDROID_PACKAGE_NAME \"com.lamersparky.lamerai\"",
    )),
    "Internet permission is included through Qt manifest insertion": (
        "qt_add_android_permission(lamer-ai-android NAME android.permission.INTERNET)" in cmake
        and "%%INSERT_PERMISSIONS" in manifest
    ),
    "Custom manifest permits HTTP for local llama-server": "android:usesCleartextTraffic=\"true\"" in manifest,
    "OpenAI-compatible model and chat routes exist": (
        'QStringLiteral("/models")' in controller_cpp
        and 'QStringLiteral("/chat/completions")' in controller_cpp
    ),
    "SHOW TEXT keeps response handling separate from transcript display": (
        "m_conversation.append" in controller_cpp
        and "HiddenAssistantText" in controller_cpp
        and "showAssistantText" in controller_h
    ),
    "Mobile UI preserves editable prompt while generation is busy": (
        "enabled: !chatController.busy && promptField.text.trim().length > 0" in qml
        and "TextArea {\n                    id: promptField" in qml
        and "enabled: !chatController.busy" not in qml.split("TextArea {\n                    id: promptField", 1)[1].split("                }", 1)[0]
    ),
    "GitHub Actions builds and uploads an APK": (
        "target apk" in workflow
        and "actions/upload-artifact@v4" in workflow
        and "android_arm64_v8a" in workflow
    ),
    "Original desktop source is preserved": (ROOT / "upstream/desktop-0.13/CMakeLists.txt").exists(),
}

for label, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} {label}")

if not all(checks.values()):
    raise SystemExit(1)
print("All Android source checks passed.")
