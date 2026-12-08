# Android 7 compatibility contract

Minimum OS is Android 7.0 / API 24. The app deliberately uses platform APIs available at this level for its first milestone.

## Current implementation choices

- Native `Activity` and platform `android.widget` controls; no Compose or AppCompat dependency.
- Android Storage Access Framework (`ACTION_OPEN_DOCUMENT`) for model and text-file selection.
- App-private storage for imported GGUF files and SQLite transcript data.
- `SQLiteOpenHelper` for conversation persistence.
- JNI and C++17 for the local inference engine.
- `armeabi-v7a` and `arm64-v8a` native ABIs; `x86_64` for emulator coverage.
- No runtime storage permission, broad file-system permission, notification permission, or network permission is requested.
- No desktop Linux process, D-Bus, Plasma, PulseAudio, or Linux sensor dependency is carried into Android.

## Required device checks before release

1. Install and launch on an API 24 emulator/device.
2. Import and remove a GGUF using the system document picker.
3. Confirm the model is copied to app-private storage and remains selected after process restart.
4. Load a small quantized GGUF and generate a short response.
5. Exercise stop/cancel during prompt evaluation and token generation.
6. Test 8K first; increase context only after recording peak memory and thermal behavior.
7. Attach a UTF-8 text file, invalid UTF-8, binary file, and over-limit file.
8. Rotate the device, background/foreground the app, and verify no stale native handles remain.
9. Repeat on a current Android release and both 32-bit and 64-bit ARM devices where available.

## Known gaps

The Android SDK/NDK and an API 24 runtime are not present in the build container used for this initial source generation. Host-side Kotlin utility tests and C++ JNI syntax/build checks are not a substitute for an Android APK build or physical-device verification. The llama.cpp-enabled JNI branch is checked against the upstream C API shape but still needs compilation against the exact fetched checkout and on-device execution.
