# Build plan — LAMER-AI Android

## Gate 0 — application foundation
- [x] Independent Android application identity and API 24 minimum.
- [x] Kotlin activity/navigation foundation.
- [x] C++17 JNI/CMake boundary.
- [x] SQLite transcript persistence.
- [x] SAF model import into app-private storage.
- [x] Bounded UTF-8 attachment reader.
- [x] Word-safe KJV splitter utility.
- [x] Resume Builder facts-only input model.
- [x] Will Storyteller source-file batching utility.

## Gate 1 — independent native inference
- [x] Remove the `llama.cpp` build and runtime dependency from the Android target.
- [x] Add the LAMER-LM v1 model package reader (F32/F16 tensor storage).
- [x] Implement greedy longest-token tokenizer and model prompt framing.
- [x] Implement RMSNorm, RoPE, grouped-query causal attention, SwiGLU, and KV cache.
- [x] Implement greedy token selection, streaming JNI callback, cancellation, and unload.
- [x] Add host smoke test with a generated synthetic one-layer model.
- [ ] Build the native library with the Android NDK for ARM64.
- [ ] Install and test on an Android 7/API 24 device or emulator.
- [ ] Produce a converter for one reviewed dense decoder architecture and tokenizer.
- [ ] Verify output from a real trained model on a physical device.
- [ ] Add quantized kernels (at least Q8 and one 4-bit format) and memory-mapped weights.
- [ ] Add mobile-optimized kernels and measure tokens/second, peak RAM, and thermals.
- [ ] Add temperature/top-k/top-p/repetition-penalty sampling.

## Gate 2 — chat completeness
- [ ] Conversation CRUD and export.
- [ ] Attachment UI preview, remove, and safe prompt assembly.
- [ ] Live context usage counter.
- [ ] Low-memory and background lifecycle handling.

## Gate 3 — tools and plugins
- [ ] Android SAF-based Save Text to File with preview and overwrite approval.
- [ ] SAF tree-bounded List/Read/Search Source Files; no unrestricted shell access.
- [ ] Structured tool-call parser, maximum four operations per turn, strict schemas.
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
