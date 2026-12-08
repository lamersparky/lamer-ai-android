# Desktop reference map

This Android project was planned from the supplied LAMER-AI 0.11 README, CMake project, main application entry point, AI tool manager header, and plugin headers. The KDE/Qt implementation itself remains untouched.

## Desktop features carried into the Android roadmap

- Local GGUF chat through llama.cpp; no hosted AI dependency and no model bundled in the app.
- Model selection, load/unload, and context presets: 8K, 32K, 64K, 96K, and 140,282 tokens.
- Streaming replies, editable prompt while inference runs, and one active conversation.
- Transcript history and clear conversation.
- Text attachments with a 64 KiB cap, 16,000-character cap, UTF-8 validation, and binary rejection. The desktop README also says Chat does not scan files larger than 32 MiB; Android's bounded reader rejects above its smaller attachment limit without scanning the full file.
- Piper speech output from local ONNX voice assets on desktop. Android starts with the system TextToSpeech engine; Piper/ONNX is a later native evaluation.
- Four opt-in tools: Save Text to File, List Source Files, Read Source File, and Search Source Code.
- Tool calls use the `<lamer_tool_call>` JSON envelope, never direct shell execution, and at most four tool operations per chat turn.
- KJV Scanner: incremental large-document sections, transformation instructions, progressive output, request spacing, pause/resume, and optional work/rest cycles.
- Will Storyteller: naturally ordered `hathwisdom*.txt` inputs, bounded batches, progressive output, pause/resume, and optional work/rest cycles.
- Resume Builder: form-only input, optional tailoring, editable result, explicit save, and a strict instruction not to invent personal facts.
- KJV document splitter: UTF-8 text split into numbered parts without splitting words, optional subfolder grouping, and no overwrite.
- Reusable prompt modules and one About/license page.

## Android-specific replacements

| Desktop mechanism | Android replacement |
|---|---|
| Qt Widgets / QML | Native Android Activity and platform widgets |
| External `llama-server` process | In-process llama.cpp through JNI |
| Linux filesystem paths | Storage Access Framework and app-private files |
| D-Bus shared state | One Android application process and local persistence |
| Linux Piper executable + `pw-play`/`paplay`/`aplay` | Android TextToSpeech initially |
| Linux CPU temperature and memory sensors | Android-specific telemetry, if useful and permitted |
| Desktop process recovery | Native session lifecycle and crash-safe app state |

## Safety constraints preserved

The Android model is not granted shell access. AI file tools remain disabled until SAF-scoped access, path-root boundaries, preview, and explicit overwrite approval are complete. Model import refuses to overwrite an existing model filename and uses a duplicate-safe name. User-selected files remain in app-private storage unless the user explicitly exports them.
