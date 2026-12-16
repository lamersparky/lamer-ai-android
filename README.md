# LAMER-AI Android

**Version:** 0.1.0 (native-engine prototype)  
**Application ID:** com.lamersparky.lamerai  
**Minimum Android:** 7.0 / API 24  
**Implementation:** Kotlin + C++17 / JNI  
**Reference:** LAMER-AI desktop 0.13 source preserved under upstream/desktop-0.13

LAMER-AI Android is an independent Android application, not a Qt/KDE port. It is local-first: the user imports a model into app-private storage, and prompts are not sent to a hosted AI service.

## Inference backends

LAMER-AI Android has two model paths:

- **GGUF:** The Android APK statically embeds a pinned llama.cpp / GGML runtime. GGUF files are loaded directly from the app-private model directory, using the model's tokenizer and chat template. Inference is CPU-only in this build. The runtime is part of the APK: users do not need to install a separate llama executable, run a model server, or configure a network endpoint.
- **LAMER-LM v1 (.lmodel):** The original in-tree C++17 engine remains available for LAMER-owned packages. It implements a dense decoder-only Transformer, a greedy longest-token tokenizer, RMSNorm, RoPE, grouped-query causal attention, SwiGLU feed-forward layers, a KV cache, greedy token selection, streaming JNI callbacks, cancellation, and unload.

The GGUF backend is built from upstream llama.cpp at the pinned commit e14727229fb6b5abacc03f2e4d77e02a3f30b861. The native .lmodel backend remains independent. **This APK embeds llama.cpp as a library; it removes the need for an externally installed llama program, not the upstream runtime code itself.**

The embedded GGUF runtime provides GGUF parsing, tensor loading, quantization kernels, tokenization, and architecture-specific execution implemented by that upstream revision. GGUF model compatibility therefore follows the pinned upstream runtime and the specific model file. Gemma 4 E2B text GGUF is an intended target; actual-device inference with the user's exact checkpoint remains a required validation step. Vision/audio components are not exposed by this text-chat interface.

## Android application

- Kotlin activity, chat history, and model selection UI.
- SQLite conversation persistence.
- Storage Access Framework import into app-private files/models; GGUF split files can be selected together.
- Context presets from 2K through 32K tokens.
- Model chat templates are used when available; a plain text fallback is used when a model does not provide one.
- Bounded strict UTF-8 text attachments.
- Android TextToSpeech for per-reply listening.
- KJV Scanner, Will Storyteller, Resume Builder, and document-splitter utility foundations.
- Original desktop reference source remains unchanged in upstream/desktop-0.13.

AI file tools remain disabled until Android SAF-scoped file operations and preview/approval controls are complete. The model is never granted shell access.

## Build requirements

- Android SDK Platform 36
- Android NDK 28.2.13676358
- CMake 3.31.6
- JDK 17
- Gradle 9.3.1
- Network access during Android CMake configuration to fetch the pinned llama.cpp source

Build with: gradle :app:assembleDebug --no-daemon

The GitHub Actions workflow installs the required SDK/NDK/CMake components, runs source-contract checks, compiles the native .lmodel engine and smoke tests, runs the quantized-matrix benchmark and Gemma architecture checks, and assembles the Android APK with the GGUF runtime embedded.

## Verification status

The native .lmodel engine's host smoke test builds the JNI shared library with -Werror, writes a synthetic LAMER-LM model, loads it, exercises tokenization, a complete one-layer transformer forward pass, greedy sampling, the streaming callback, and unload. This verifies the custom runtime mechanics against a tiny synthetic model. It is **not** a quality test for a trained language model.

The Android APK build compiles the embedded GGUF backend against the pinned llama.cpp revision. Source-contract checks verify that the APK links the GGUF runtime and that the Android model repository accepts both supported extensions. A successful APK build alone does not prove output quality for every model: a real-device generation test with the exact GGUF file is still required.

For the original in-tree engine, x86-64 AVX2/FMA/F16C and ARM64 NEON/SDOT paths, K-quant integer-dot kernels, read-only weight mapping, persistent decoder scratch, and runtime CPU feature dispatch are included and covered by CI. The 10× speed target is aspirational and has not been demonstrated. See docs/PERFORMANCE_BENCHMARK.md for the fair-comparison protocol.

## Third-party notices

The embedded GGUF runtime is based on llama.cpp, distributed under the MIT License. Its license text is included in app/src/main/assets/LLAMA_CPP_LICENSE.

## Safety and storage rules

- Model files are user-selected and remain in app-private storage.
- No model download is initiated automatically.
- No shell access is granted to the model.
- Model-generated file writes require preview and explicit user approval.
- Existing user files must never be silently overwritten.
- Test on Android 7/API 24 and a modern Android version, including low-memory devices.
