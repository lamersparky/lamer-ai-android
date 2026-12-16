# LAMER-AI Android

**Version:** 0.1.0 (native-engine prototype)  
**Application ID:** `com.lamersparky.lamerai`  
**Minimum Android:** 7.0 / API 24  
**Implementation:** Kotlin + C++17 / JNI  
**Reference:** LAMER-AI desktop 0.13 source preserved under `upstream/desktop-0.13`

LAMER-AI Android is an independent Android application, not a Qt/KDE port. It is local-first: the user imports a model package into app-private storage, and prompts are not sent to a hosted AI service.

## Native inference engine

The Android app now contains an in-tree C++17 inference runtime. It does **not** call `llama.cpp`, link GGML, launch a model server, or require an external inference engine.

The first implementation is a CPU-only dense decoder-only Transformer runtime. It implements model loading, a greedy longest-token tokenizer, RMSNorm, RoPE, grouped-query causal attention, SwiGLU feed-forward layers, a KV cache, greedy token selection, streaming JNI callbacks, cancellation, and unload.

The runtime loads the first LAMER-owned model package format, **LAMER-LM v1 (`.lmodel`)**. Tensor payloads support F32, F16, Q4_K, and Q6_K; weights are memory-mapped read-only, F32/F16 matvec uses ARM64 NEON where available, large output matrices are partitioned across a persistent CPU worker pool, and Q4_K/Q6_K use Q8_K activation quantization with integer dot products. ARM devices use runtime-dispatched SDOT when supported; x86-64 devices use runtime-dispatched AVX2 when supported. The format is documented in [`docs/LMER_MODEL_FORMAT.md`](docs/LMER_MODEL_FORMAT.md).

**Important compatibility limit:** This prototype is not yet compatible with GGUF files or Gemma 4. It does not yet include a converter from Hugging Face/GGUF model weights and tokenizers. The current architecture is a dense LLaMA-style decoder; Gemma-specific layer details, MoE, multimodal inputs, and Gemma 4's mobile runtime profile are not implemented. Existing `.gguf` files cannot be used by simply renaming them to `.lmodel`.

## Gemma 4 E2B architecture work\n\nA dedicated Gemma 4 E2B architecture check is included in CI. A tested C++ architecture profile now captures Gemma 4 E2B's hybrid local/global attention schedule, partial global RoPE, shared-KV layer map, double-wide GeGLU dimensions, Q/K normalization, residual/skip scaling, and final logit softcap. This is a kernel/profile foundation only. The active loader does not yet import Gemma 4 checkpoints: tokenizer v4, PLE tables, checkpoint tensor mapping, and a converter remain required.\n\n## Android application foundation

- Kotlin activity, chat history, and model selection UI.
- SQLite conversation persistence.
- Storage Access Framework import into app-private `files/models`.
- Bounded strict UTF-8 text attachments.
- Android TextToSpeech for per-reply listening.
- KJV Scanner, Will Storyteller, Resume Builder, and document-splitter utility foundations.
- Original desktop reference source remains unchanged in `upstream/desktop-0.13`.

AI file tools remain disabled until Android SAF-scoped file operations and preview/approval controls are complete. The model is never granted shell access.

## Build requirements

- Android SDK Platform 36
- Android NDK `28.2.13676358`
- CMake `3.31.6`
- JDK 17
- Gradle 9.3.1

```bash
gradle :app:assembleDebug --no-daemon
```

The GitHub Actions workflow installs the required SDK/NDK/CMake components, runs source-contract checks, compiles the native code and smoke test, and assembles a debug APK.

The in-app status line reports prompt prefill and decode tokens per second after a generation. See [`docs/PERFORMANCE_BENCHMARK.md`](docs/PERFORMANCE_BENCHMARK.md) for the fair-comparison protocol and the conditions required to claim the 10× target.

## Verification status

The native engine's host smoke test builds the JNI shared library with `-Werror`, writes a synthetic LAMER-LM model, loads it, exercises tokenization, a complete one-layer transformer forward pass, greedy sampling, the streaming callback, and unload. This verifies the runtime mechanics against a tiny synthetic model. It is **not** a quality test for a trained language model.

x86-64 AVX2 and ARM64 NEON/SDOT kernels, K-quant integer-dot paths, read-only weight mapping, and runtime CPU feature dispatch have passed CI. A real-device benchmark against llama.cpp using identical model files, quantization, context, prompt, thread settings, and generation settings is still required; the 10× speed target is aspirational and has not been demonstrated. A real-device benchmark against llama.cpp using identical model files, quantization, context, prompt, and generation settings is still required; the 10× speed target is aspirational and has not been demonstrated. Until those gates pass, this is an engineering prototype, not a release-ready mobile LLM runtime.

## Safety and storage rules

- Model files are user-selected and remain in app-private storage.
- No model download is initiated automatically.
- No shell access is granted to the model.
- Model-generated file writes require preview and explicit user approval.
- Existing user files must never be silently overwritten.
- Test on Android 7/API 24 and a modern Android version, including low-memory devices.
