# Lamer AI 0.13

A local-first AI studio for **KDE Plasma 6**, with a native panel widget, a compact desktop workspace, dedicated local AI tools, and focused text-processing workflows. Lamer AI uses your own `llama-server` and local GGUF files. It does not bundle models or send prompts to a hosted AI service.

Project site: <https://lamersparky.github.io/let-there-be-source/>

## What changed in 0.13

- **Show Text privacy control.** The desktop studio and Plasma widget have a persistent **SHOW TEXT** switch (on by default). When disabled, new Gemma replies and tool-result details are replaced by neutral placeholders in the transcript. The full reply remains in the private conversation context and speech cache, so Listen and Story Mode remain available; the text is not copied into the visible transcript. Existing messages already on screen are not retroactively hidden.
- **Story Mode multi-reply narration.** Each Gemma reply now has an **ADD TO STORY** control beside **LISTEN**. Add up to 24 separate replies and play them sequentially in transcript order, even when you add them in a different order. Piper's existing long-reply chunking remains intact; each reply finishes before the next begins. The desktop studio and Plasma widget provide Play, Pause/Resume, Stop, Previous, Next, and Clear controls; the desktop QUEUE menu previews the ordered playlist and lets you start from any queued reply. **Stop immediately kills the audio player and Piper synthesis process, clears pending audio chunks, and preserves the queue and current reply so Play restarts that reply from its beginning.** Individual Listen still interrupts current playback without deleting the Story Mode queue.
- **Reliable widget scrolling.** Transcript replacement waits for the rich-text content height to settle before restoring the reader's position or following the newest message. Height recalculations restart the short settle timer, so longer replies and layout changes are handled without repeated manual scrolling.
- **Desktop-to-widget transcript reconciliation.** D-Bus transcript notifications still deliver changes immediately. While the widget is open, a quiet one-second snapshot check also reconciles the shared transcript revision, so messages sent from the desktop studio are not left out of the widget if a notification is missed.

## What changed in 0.11

- **Chat stays editable during inference.** The desktop prompt and widget input remain active while Gemma is generating. The Send control is disabled until the current response finishes, so the next message can be composed in advance.
- **Message-driven transcript updates.** New messages are signalled from the backend over D-Bus as they arrive. The widget scrolls to new output only when the reader was already following the bottom; when someone scrolls up to read, their position is preserved. Status refreshes do not rewrite the transcript.
- **Safer text-file attachments.** Files are scanned in bounded 64 KiB chunks before being loaded. The app counts UTF-8 characters, rejects binary files, reports the measured character and byte counts, and refuses unsafe sizes instead of reading large documents into memory. Chat attachments are limited to 64 KiB and the smaller of 16,000 characters or 1.5 times the selected context size. Files larger than 32 MiB are not scanned by Chat. Use KJV Scanner for large documents.
- **Live context usage in both interfaces.** A small counter shows tokens used against the selected context window. The local `llama-server` chat-tokenizer endpoint supplies the exact input-token count even during inference. Older server builds and long-running batch plugins use a clearly marked fallback estimate.
- **Selectable model context.** Choose 8K, 32K, 64K, 96K, or 140K tokens in the desktop studio or widget before loading a model. The selected size defaults to 140,282 tokens and is saved with your selected preset; the value is passed to `llama-server` as `--ctx-size`.
- **One standard desktop layout.** The Micro, Medium, and Full Screen presets are gone. The desktop opens at one consistent standard size, with a screen-aware adjustment only when the available display is smaller. The frameless window remains draggable.
- **Keyboard-first widget activation.** Opening or expanding the widget automatically focuses its prompt. The desktop quick-access shortcut (`Ctrl+Shift+Space`) also opens the chat and focuses the prompt.
- **Piper voice output.** Enable Speak replies in the desktop studio or the widget, or click the clearly labeled Listen control beneath an individual Gemma reply. Story Mode can queue multiple replies for continuous narration. Completed model replies are cleaned for speech, then passed to a local Piper executable and ONNX voice. Markdown decoration, code blocks, URLs, and decorative symbols are skipped; common operators are spoken naturally. Audio playback uses `pw-play`, `paplay`, or `aplay` when available. No voice or executable is downloaded by the application.
- **Original bundled artwork.** The project includes new anime-team artwork featuring Lamer working alongside twelve adult anime characters at their laptops.
- **One About page.** The desktop studio's About area remains the place for version and complete MIT license information. The widget title banner displays LAMER-AI above its original “A little space to think bigger” tagline. The redundant About/License control has been removed from the compact widget to give chat more room.

## Core features

- **Native Plasma 6 panel widget.** Add the Lamer AI brain icon to a panel. Clicking it opens a compact chat popup. The widget and desktop studio use one backend, one selected model, one transcript, and one conversation.
- **Widget model controls.** Select a local GGUF model, choose the context size, and load or unload the shared server. Model selection and context size are locked while a model is loaded.
- **Widget plugin controls.** KJV Scanner and Will Storyteller expose progress, pause/resume, and cancel controls where available. Completed plugin output is saved progressively.
- **Multiline prompt input.** Desktop prompt entry uses `QPlainTextEdit`; the widget uses a bounded, scrollable `TextArea`. Widget Enter sends and Shift+Enter inserts a newline. Prompt input has no rich-text formatting toolbar or formatting controls. The read-only transcript remains formatted for readability.
- **Local GGUF chat.** Load a model with `llama-server`, send messages, and attach small text files.
- **KJV Scanner.** Process a text source in sections, apply transformation instructions, and save results progressively. Request spacing, manual pause/resume, and optional work/rest cycles are available.
- **Will Storyteller.** Process naturally sorted `hathwisdom*.txt` source files in batches and append completed stories to an output file. Request spacing, pause/resume, and scheduled work/rest cycles are available.
- **KJV document splitter.** Split UTF-8 text into numbered parts without dividing words. Optional subfolder grouping is supported, and existing output files are not overwritten.
- **System status.** The desktop studio reports CPU temperature and memory telemetry when Linux exposes the relevant sensors. Both interfaces expose model and plugin status.
- **Reusable prompt modules.** Select reusable prompts only inside Plugins, alongside the KJV Scanner and Will Storyteller instructions. Chat stays focused on conversation.
- **Native AI tools.** Enable Save Text to File, List Source Files, Read Source File, Search Source Code, and Run Terminal Command from the chat `+ Tools` menu in either the desktop application or widget. The desktop sidebar has a separate Tools section immediately before About, where you configure the optional default output filename, shared Project directory, path completion, parent-folder creation, overwrite confirmations, content preview, size limits, extension filters, excluded folders, recursive scanning, and read limits. The terminal starts in `~/AI/LamerAI-Terminal/workspace`, but can work in any directory the current desktop user can access. Every shell command is shown in full and requires approval with a continuous three-second press-and-hold followed by release; quick clicks do nothing. Tool selection is shared between desktop and widget.


## AI Tools

Lamer AI includes a small, local tool registry that teaches the model how to request bounded actions. Tools are off by default and can be selected from the `+` menu in the desktop chat or Plasma widget. Both interfaces change the same D-Bus-backed selection. Configuration lives in the desktop Tools section.

- **Save Text to File** accepts a destination path and complete UTF-8 text. If the model does not specify a path, the configured default filename is used. Relative paths (including a filename such as `notes.txt`) resolve beneath the configured Project directory shared with the source-reader tools. Relative paths that escape the project root or pass through a parent symlink pointing outside it are rejected. Explicit absolute destinations remain available and are shown in the approval preview. The default filename may be left blank when each save request supplies its own path. Empty output, oversized output, symbolic-link targets, invalid parents, and failed writes are rejected. Missing parent directories are created only when that option is enabled. Existing files trigger an explicit confirmation when overwrite protection is enabled. Content preview is enabled by default. The writer uses `QSaveFile` with direct-write fallback disabled and reopens the saved file to verify the bytes.
- **List Source Files**, **Read Source File**, and **Search Source Code** operate only inside the configured Project directory. Paths that escape the root or resolve through symlinks outside it are rejected. The reader filters extensions, skips configured excluded directories, avoids symlinks, rejects binary data, and enforces per-file, total-scan, line-range, result-count, and output-size limits. Search queries are limited to 500 characters.
- **Run Terminal Command** accepts normal Bash commands and multi-line scripts without a command allowlist. Before execution, the user sees the exact command and working directory and must hold the Run button continuously for at least three seconds, then release it. A quick click or interrupted hold does not approve the command. Commands run directly as the current desktop user, with that account's normal filesystem permissions and access to the host environment. This is intentionally not a sandbox: approved commands can read, create, modify, or delete anything the user account can access, so inspect the complete preview before approving. The persistent terminal workspace is only the default starting directory; absolute paths and `~/` paths may access other locations. Standard input is closed, so use pipes and here-documents instead of commands that wait for keyboard input. Commands run with a ten-minute timeout and captured output is capped. Terminal output is displayed live in the approval window; Gemma should not repeat the transcript in chat, but may explain results when useful or requested.
- **Tool calls use structured llama.cpp function calling.** Lamer AI advertises only enabled tools in the chat-completions `tools` array, receives structured `message.tool_calls`, validates each request through its local dispatcher, and returns the result to Gemma. The server is launched with `--jinja` to enable llama.cpp function calling. After execution, conversation history uses the standard assistant `tool_calls` message followed by a matching `role: tool` result with the same `tool_call_id`, allowing Gemma to continue the task or request another operation. A legacy `<lamer_tool_call>` text envelope remains accepted for compatibility. A chat turn is limited to four tool operations.

To use tools, enable them from the Chat `+ Tools` menu. Tools are off by default, and only enabled functions are advertised to the model. The selected GGUF chat template must support function calling; `--jinja` enables llama.cpp's template processing but cannot add tool-calling capability to an incompatible model template. If Gemma replies with a description of a tool instead of invoking one, check that the relevant tool is enabled and inspect the llama-server log for template or request errors. File saves and terminal commands require the application's preview and approval step. The terminal requires Bash, which is normally present on Linux systems. Its default starting directory is `~/AI/LamerAI-Terminal/workspace`; commands run as the current desktop user and are not sandboxed.

The model's generated output is still model output: review the preview and destination before approving a file save, and inspect source-reading results before relying on them.

## Resume Builder plugin

The desktop Plugins workspace includes a form-driven **Resume Builder** powered by the currently loaded local Gemma model. It collects contact details, target roles and employers, work history, education and training, technical and transferable skills, certifications and licenses, projects, volunteer or leadership experience, awards and languages. Optional tailoring fields include a target job description, resume focus, single-column format preference, length, tone, ATS optimization, and a tailored cover letter.

The builder sends only the information entered in its form, not the existing chat transcript. It instructs Gemma not to invent employers, dates, credentials, skills, achievements, or numerical results. The generated document remains editable inside the plugin and is saved only when the user chooses **Save Resume**. Review every detail before using the resume.

## Recovering a model after an application crash

When LAMER-AI starts, it checks whether its previous local `llama-server` is still running. It validates the saved process ID against the Linux boot ID, process start time, executable, model path, port, and localhost binding before reconnecting to the existing server. If the saved record is unavailable, it can discover a single unambiguous local `llama-server` process. It checks the server health endpoint before marking the model ready, and does not start a duplicate server or send a new startup greeting when recovering an existing process.

If more than one possible local server is found, LAMER-AI does not guess which one to adopt. If a process is found but its health endpoint does not respond, the user can retry the connection or force-unload that verified process. The recovery identity is cleared when the server exits or is unloaded.

## Requirements

### Desktop and build requirements

- Linux with **KDE Plasma 6**.
- **Qt 6.7 or newer**, with Core, Gui, Widgets, Network, DBus, Qml, and Quick development components.
- CMake 3.21 or newer.
- A C++17 compiler and `pkg-config`.
- `kpackagetool6`, used by the installer to register the Plasma applet.
- A working session D-Bus, normally provided by the KDE desktop session.

On Ubuntu/Kubuntu, the usual build prerequisites are:

```bash
sudo apt update
sudo apt install build-essential cmake pkg-config qt6-base-dev qt6-declarative-dev kpackagetool6
```

The packages supplied by a distribution can vary. Check that Qt development files are at least version 6.7. KF6 GlobalAccel development files are optional; when found by CMake, they enable the desktop-wide quick-access shortcut.

### Model runtime requirements

Lamer AI needs an executable `llama-server` and at least one local `.gguf` model. Neither is included in this archive. The application searches common `llama.cpp` build locations, `/usr/local/bin`, `/usr/bin`, and the current `PATH`. Set `LAMER_AI_SERVER` to override the executable path.

GGUF files placed in `~/AI/models/` are listed automatically in both the widget and desktop studio. A model can also be added from the desktop Browse control; it will then be available in the widget.

### Optional Piper voice requirements

Voice output requires all of the following locally:

- A `piper` executable in `PATH`, or the `PIPER_EXECUTABLE` environment variable.
- A Piper `.onnx` voice model and its matching `.onnx.json` configuration ([Piper usage](https://tderflinger.github.io/piper-docs/guides/usage/)). The application checks common Piper voice directories and supports selecting a voice with the desktop **Voice…** control. `PIPER_VOICE` can also point to a voice model.
- One available audio player: `pw-play`, `paplay`, or `aplay`.

Piper is optional. Chat works normally when voice output is disabled. Lamer AI never downloads voices automatically.

## Install

1. Extract the source ZIP to a directory in your home folder.
2. Open a terminal in the extracted `lamer-ai-0.13` directory.
3. Run:

```bash
chmod +x install.sh uninstall.sh
./install.sh
```

The installer builds into the local `build/` directory and installs for the current user. It does not need `sudo` and does not install system-wide.

The installer:

1. Checks for CMake, `pkg-config`, `kpackagetool6`, and the required Qt 6 development components.
2. Configures and compiles the desktop application and QML/D-Bus bridge.
3. Stages the complete Plasma applet package, including QML, bridge libraries, metadata, and artwork.
4. Installs `lamer-ai` to `~/.local/bin/lamer-ai`.
5. Installs the desktop entry, icon, D-Bus activation service, and MIT license under the active XDG data directory.
6. Registers the applet with `kpackagetool6` as `com.lamersparky.lamerai` and verifies the installed package.
7. Refreshes D-Bus and KDE service caches when available. No Desktop shortcut is created; the normal application-menu entry remains available.

A standalone Plasma package is also generated at:

```text
build/LamerAI-0.13.plasmoid
```

## Context counter behavior

The desktop and Plasma widget counters use the same message builder as the real chat request. They include the system instruction, every retained user and assistant message, the current unsent draft, the same conversation-history trimming that will occur on send, and an attached text file with the exact filename and attachment delimiters that will be sent to Gemma. The counter prefers llama.cpp's chat-template-aware `/v1/chat/completions/input_tokens` endpoint ([llama.cpp server API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)). This endpoint formats and tokenizes the request without enqueuing a generation task, so exact counting continues while Gemma is generating. Older server builds fall back to `/tokenize`, marked approximate because raw-text tokenization cannot include the full chat-template overhead. During long-running batch plugins, a clearly marked local estimate keeps the interface responsive.

Desktop and widget counting requests have independent cancellation and response tracking, so typing in one interface cannot cancel or leave the other interface's counter stale. The widget retries its first count after D-Bus connection becomes available, including when it was opened before the desktop service finished starting.

The selected context size is the `--ctx-size` allocation passed to `llama-server`. Retained conversation history grows with the selected context size (up to a safety cap) while reserving room for the next reply. The counter is an input-context estimate/count, not a prediction of future output tokens.

## Keyboard and scrolling

- **Ctrl+Shift+Space:** summon the desktop chat and focus the prompt. When KF6 GlobalAccel is installed, the shortcut is registered system-wide; otherwise it is an application shortcut.
- **Widget activation:** expanding the Plasma widget focuses its prompt field automatically.
- **Transcript scrolling:** messages from either the user or Gemma arrive through the same D-Bus transcript update. The view follows new output when it was already at the bottom; manually scrolling upward preserves the reading position until the reader returns to the bottom.

## Project layout

```text
lamer-ai-0.13/
├── CMakeLists.txt
├── LICENSE
├── README.md
├── install.sh
├── uninstall.sh
├── packaging/
├── resources/
│   ├── brain-circuit.svg
│   ├── lamer-team.jpg
│   ├── lamer-observatory.jpg
│   └── resources.qrc
└── src/
    ├── assistantpopup.cpp
    ├── assistantpopup.h
    ├── assistantdbus.cpp
    ├── assistantdbus.h
    ├── main.cpp
    ├── plasmoid/
    │   ├── main.qml
    │   ├── metadata.json
    │   ├── lamerbridge.cpp
    │   └── lamerbridge.h
    └── plugins/
        ├── kjvscannerplugin.cpp
        ├── kjvscannerplugin.h
        ├── willstoryplugin.cpp
        ├── willstoryplugin.h
        ├── aitoolsmanager.cpp
        └── aitoolsmanager.h
```

## License

Lamer AI is distributed under the MIT License. See [`LICENSE`](LICENSE) for the complete terms. The desktop studio's About page displays the application version and complete MIT license text. The Plasma widget deliberately omits a second About/License button to keep the compact interface focused on chat.

## Context-counter regression check

Run the dependency-free static checks from the source root:

```bash
python3 tests/check_context_counter.py
python3 tests/check_ai_tools.py
python3 tests/check_read_aloud_button.py
python3 tests/check_read_aloud_hover.py
python3 tests/check_widget_branding.py
python3 tests/check_show_text_privacy.py
```

The checks cover the shared chat-message builder, attachment accounting, history trimming, desktop/widget request isolation, D-Bus arguments, and the widget's first-connection refresh.
