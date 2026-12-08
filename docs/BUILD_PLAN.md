# Build plan — LAMER-AI Android

## Gate 0 — foundation
- [x] New Android application identity and API 24 minimum.
- [x] Kotlin activity/navigation foundation.
- [x] C++17 JNI/CMake boundary.
- [x] SQLite transcript persistence.
- [x] SAF GGUF import into private storage.
- [x] Bounded UTF-8 attachment reader.
- [x] Word-safe KJV splitter utility.
- [x] Resume Builder facts-only input model.
- [x] Will Storyteller source-file batching utility.
- [ ] Compile and install verification on API 24 device/emulator.

## Gate 1 — actual local inference (highest priority)
- [ ] Pin a reviewed llama.cpp revision and build it for arm64-v8a and armeabi-v7a.
- [x] JNI model lifecycle: load, unload, error propagation, cancellation hook, teardown foundation.
- [ ] Context presets and memory-aware validation.
- [x] Prompt tokenization and context-window bounds check.
- [ ] Live exact context usage counter.
- [x] Streaming generation callback with UI-safe dispatch.
- [x] Role-aware chat history prompt assembly and system prompt.
- [ ] Verify with a small GGUF on a physical device.

## Gate 2 — chat completeness
- [ ] Conversation CRUD and export.
- [ ] Attachment UI state, preview, remove, and safe prompt assembly.
- [x] Stop-generation hook and editable prompt during inference.
- [x] Persist selected model name and context preset.
- [ ] Low-memory and background lifecycle handling.

## Gate 3 — tools and plugins
- [ ] Android SAF-based Save Text to File with preview and overwrite approval.
- [ ] SAF tree-bounded List/Read/Search Source Files, no symlink traversal assumptions.
- [ ] Structured tool-call parser, max four operations per turn, strict schemas.
- [ ] KJV Scanner background job with progress, pause/resume/cancel, progressive saves.
- [ ] Will Storyteller batches with natural sorting and progressive append.
- [ ] Resume Builder form, editable result, explicit save.
- [ ] Prompt modules and KJV splitter document-provider UI.

## Gate 4 — voice and release
- [x] Android TextToSpeech controls and per-reply speak action.
- [ ] Evaluate Piper/ONNX Android packaging, ABI coverage, and voice model licensing.
- [x] About/license.
- [ ] Diagnostics and crash-safe native session recovery.
- [ ] Instrumented tests and API 24 compatibility pass.
- [ ] Release signing, APK/AAB, checksums, and reproducible build notes.
