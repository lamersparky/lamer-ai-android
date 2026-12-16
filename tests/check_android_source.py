#!/usr/bin/env python3
"""Static source-contract checks for the Kotlin/JNI LAMER-AI Android app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")

gradle = read("app/build.gradle.kts")
manifest = read("app/src/main/AndroidManifest.xml")
activity = read("app/src/main/java/com/lamersparky/lamerai/MainActivity.kt")
engine_kt = read("app/src/main/java/com/lamersparky/lamerai/core/NativeEngine.kt")
engine_cpp = read("app/src/main/cpp/native_engine.cpp")
cmake = read("app/src/main/cpp/CMakeLists.txt")
models = read("app/src/main/java/com/lamersparky/lamerai/models/ModelRepository.kt")
store = read("app/src/main/java/com/lamersparky/lamerai/data/ChatStore.kt")
attachments = read("app/src/main/java/com/lamersparky/lamerai/core/AttachmentReader.kt")

checks = {
    "Android application uses the LAMER-AI package": (
        'applicationId = "com.lamersparky.lamerai"' in gradle
        and 'namespace = "com.lamersparky.lamerai"' in gradle
    ),
    "Android 7.0/API 24 remains the minimum": "minSdk = 24" in gradle,
    "ARM64 is included in native ABI targets": '"arm64-v8a"' in gradle,
    "Debug application manifest is exported and keeps backups disabled": (
        'android:exported="true"' in manifest
        and 'android:allowBackup="false"' in manifest
    ),
    "Application uses an in-process JNI native engine": (
        'System.loadLibrary("lamerai-native")' in engine_kt
        and "Java_com_lamersparky_lamerai_core_NativeEngine_nativeGenerate" in engine_cpp
    ),
    "llama.cpp remains an explicit external dependency": (
        'add_subdirectory("${LAMER_LLAMA_DIR}" llama.cpp EXCLUDE_FROM_ALL)' in cmake
        and "llama.cpp is not present" in engine_cpp
    ),
    "GGUF models are imported into app-private storage": (
        'File(context.filesDir, "models")' in models
        and 'ACTION_OPEN_DOCUMENT' in activity
        and 'endsWith(".gguf"' in models
    ),
    "Chat transcript persists in SQLite": (
        "SQLiteOpenHelper" in store and "CREATE TABLE messages" in store
    ),
    "Text attachments enforce bounded strict UTF-8 input": (
        "MAX_BYTES = 64 * 1024" in attachments
        and "MAX_CHARS = 16_000" in attachments
        and "CodingErrorAction.REPORT" in attachments
    ),
    "Original LAMER-AI 0.13 desktop reference remains preserved": (
        (ROOT / "upstream/desktop-0.13/README.md").is_file()
        and "# Lamer AI 0.13" in read("upstream/desktop-0.13/README.md")
    ),
    "Android CI workflow builds and uploads a debug APK": (
        "gradle :app:assembleDebug" in read(".github/workflows/android-build.yml")
        and "actions/upload-artifact@v4" in read(".github/workflows/android-build.yml")
    ),
}

for label, passed in checks.items():
    print(f'{"PASS" if passed else "FAIL"} {label}')

if not all(checks.values()):
    raise SystemExit(1)

print("All Android source-contract checks passed.")
