# LAMER-AI Android

**Version:** 0.1.0 (foundation build)  
**Application ID:** `com.lamersparky.lamerai`  
**Minimum Android:** 7.0 / API 24  
**Implementation:** Kotlin + C++17 / JNI  
**Reference:** LAMER-AI 0.11 desktop source supplied for this project

LAMER-AI Android is a new Android implementation, not a Qt/KDE port. It is local-first by design. Model files are selected by the user and copied into app-private storage. The application does not bundle a model or send prompts to a hosted AI service.

## Current foundation status

This first source drop establishes the Android project, API 24 manifest, native CMake/JNI boundary, local SQLite transcript, SAF-based GGUF import, bounded UTF-8 chat attachments, and initial plugin utility implementations.

**Inference integration is staged but not yet device-verified.** The JNI backend now has model load/unload, context configuration, per-model chat-template formatting, tokenization, a streaming token callback, and cancellation hooks when llama.cpp is present. The project still needs the upstream checkout, an NDK build, and a real GGUF load/generation test on API 24 hardware. The desktop's `llama-server` process model is not carried over.

AI tool switches are displayed but intentionally disabled until Android SAF-scoped file operations and preview/approval controls are complete. Plugin descriptions and utility layers are present; complete background job orchestration and pause/resume UI are still to be implemented. Android TextToSpeech supports per-reply listening and optional automatic speech; Piper/ONNX is deferred.

## Build requirements

- Android SDK Platform 36 (or update `compileSdk` to an installed platform)
- Android NDK installed through SDK Manager
- CMake 3.22.1 or newer (project currently requests 3.31.6)
- JDK 17 or newer and Gradle 9.3.1 or newer
- Android Gradle Plugin 9.1.1 with AGP built-in Kotlin support

Set `sdk.dir` in `local.properties` if Android Studio does not create it automatically. Do not commit `local.properties`.

```bash
cd lamer-ai-android
./gradlew assembleDebug
```

The wrapper JAR is not included in this source archive. Generate it once from a machine with Gradle installed, or use Android Studio's Gradle wrapper generation. On the development workstation, where Gradle 9.8 is installed:

```bash
./scripts/bootstrap-wrapper.sh
./gradlew assembleDebug
```

## Native engine dependency

`llama.cpp` is an upstream dependency and is not copied into this repository. Fetch it explicitly:

```bash
./scripts/fetch-llama.sh
```

The CMake project detects the checkout automatically on the next build. The native adapter now contains the llama.cpp model load/unload, context setup, model chat-template formatting, tokenization, and streaming sampler loop. This adapter is written against the current upstream C API; it still requires a real NDK build and device validation against the fetched revision before it can be called release-ready.

## Android storage model

- GGUF files are imported through Android's Storage Access Framework and copied to the app-private `files/models` directory.
- The app does not assume that a `content://` URI is a real filesystem path.
- Chat attachments are limited to 64 KiB and 16,000 Unicode characters, must be valid UTF-8, and reject NUL-containing/binary content.
- Model deletion, export, and long-running plugin output will use explicit user-selected document locations in later milestones.

## Feature parity roadmap

| Desktop LAMER-AI 0.11 feature | Android plan | State |
|---|---|---|
| Local GGUF / Gemma chat | llama.cpp in-process JNI backend | JNI path staged; device test pending |
| Model select/load/unload | SAF import + app-private model store | Import and JNI lifecycle implemented; NDK/device validation pending |
| 8K / 32K / 64K / 96K / 140,282 context | Native context configuration + saved preference | Presets persist and pass to JNI; memory validation pending |
| Streaming chat | JNI token callback on worker thread | UI and JNI streaming path staged; device test pending |
| Persistent transcript | SQLite | Implemented |
| Small UTF-8 attachments | SAF + bounded reader | Implemented |
| Save/list/read/search tools | SAF-scoped, root-bounded operations + approvals | Disabled pending safety layer |
| KJV Scanner | Bounded document reader, chunk queue, progressive output, pause/resume | Utility stage |
| Will Storyteller | Natural file ordering, batch queue, progressive output | Utility stage |
| Resume Builder | Form-driven facts-only prompt + editable output | Data model stage |
| KJV document splitter | Word-safe numbered UTF-8 parts | Utility implemented; SAF UI pending |
| Prompt modules | Local reusable prompt library | Planned |
| Piper voice output | Android TTS first; Piper/ONNX evaluated later | Android TTS per-reply and auto-speak controls implemented; Piper deferred |
| Linux CPU temperature / D-Bus recovery | Android-specific status; no Linux process assumptions | Replaced |

## Source-derived behavior to preserve

The supplied desktop README defines the reference limits and behavior: four opt-in tools; a maximum of four tool operations per chat turn; a 64 KiB attachment cap; 16,000-character attachment cap; a 32 MiB scan ceiling for Chat; five context presets (Android starts at 8,192 to reduce mobile memory pressure); structured `<lamer_tool_call>` JSON requests; and the KJV Scanner, Will Storyteller, Resume Builder, and KJV splitter workflows. Android implementations must preserve the safety intent while replacing Linux filesystem/process assumptions with Android document permissions and lifecycle-aware work.

## Verification performed for this source drop

- Kotlin plugin utilities compile and their splitter, natural-sort batching, and Resume Builder prompt tests pass (`tests/run-plugin-tests.sh`).
- Native JNI fallback compiles through CMake on the host (`tests/run-native-checks.sh`).
- Both JNI preprocessor branches passed host syntax checks; the llama-enabled branch was checked against an API-shaped test header, not linked to a real llama.cpp checkout.
- No Android APK build or device test has been performed in this environment because the Android SDK/NDK and API 24 runtime are not installed here.

## Engineering rules

- Do not claim inference is working until a real GGUF model loads and generates tokens on a device.
- Do not enable model-generated file writes without a user preview and explicit approval.
- Do not grant the model shell access.
- Never overwrite user files silently.
- Keep the desktop reference source unchanged.
- Test on Android 7/API 24 and a modern Android version, including low-memory behavior.

## Identity

LAMER-AI Android is a new project in the LAMER-AI family. Creator/owner: Lamer. Project lead: Hannah. The Android package and project are independent of the KDE desktop build.
