package com.lamersparky.lamerai

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.*
import com.lamersparky.lamerai.core.AttachmentReader
import com.lamersparky.lamerai.core.NativeEngine
import com.lamersparky.lamerai.data.ChatStore
import com.lamersparky.lamerai.data.ChatMessage
import com.lamersparky.lamerai.models.ModelRepository
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val engine by lazy { NativeEngine() }
    private val io = Executors.newSingleThreadExecutor()
    private lateinit var store: ChatStore
    private lateinit var models: ModelRepository
    private lateinit var root: LinearLayout
    private lateinit var transcript: LinearLayout
    private lateinit var prompt: EditText
    private lateinit var status: TextView
    private lateinit var selectedModel: TextView
    private lateinit var sendButton: Button
    private lateinit var stopButton: Button
    private var activeModel: File? = null
    private var contextTokens = 8192
    private var attachmentText = ""
    private var sending = false
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private val preferences by lazy { getSharedPreferences("lamer-ai", MODE_PRIVATE) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = ChatStore(this); models = ModelRepository(this)
        tts = TextToSpeech(this) { result ->
            ttsReady = result == TextToSpeech.SUCCESS
            if (ttsReady) tts?.setLanguage(Locale.getDefault())
        }
        contextTokens = models.contextTokens()
        activeModel = null // Native sessions are never assumed to survive process death.
        buildShell(); showChat(); refreshStatus()
    }

    private fun buildShell() {
        root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(10), dp(14), dp(8))
            setBackgroundColor(0xFF101010.toInt())
            setOnApplyWindowInsetsListener { view, insets ->
                view.setPadding(dp(14), dp(10) + insets.systemWindowInsetTop, dp(14), dp(8) + insets.systemWindowInsetBottom)
                insets
            }
        }
        val brand = TextView(this).apply {
            text = "LAMER-AI"; textSize = 24f; typeface = Typeface.DEFAULT_BOLD; setTextColor(0xFFFF5A52.toInt()); gravity = Gravity.CENTER_VERTICAL
        }
        root.addView(brand, lp(-1, dp(42)))
        status = text("Local AI • Initializing", 12f, 0xFFBDBDBD.toInt()); root.addView(status)
        selectedModel = text("No model selected", 13f, 0xFFE0E0E0.toInt()); root.addView(selectedModel, lp(-1, dp(32)))
        val nav = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        listOf("Chat", "Models", "Tools", "Plugins", "Settings").forEach { name ->
            val b = Button(this).apply { text = name; textSize = 10f; setOnClickListener { when(name) {
                "Chat" -> showChat(); "Models" -> showModels(); "Tools" -> showTools(); "Plugins" -> showPlugins(); else -> showSettings()
            } } }
            nav.addView(b, LinearLayout.LayoutParams(0, dp(46), 1f))
        }
        root.addView(nav)
        val divider = View(this).apply { setBackgroundColor(0xFF383838.toInt()) }; root.addView(divider, lp(-1, dp(1)))
        setContentView(root)
    }

    private fun clearContent() { while (root.childCount > 5) root.removeViewAt(5) }
    private fun showChat() {
        clearContent()
        val heading = TextView(this).apply { text = "Conversation"; textSize = 18f; typeface = Typeface.DEFAULT_BOLD; setTextColor(-1) }
        root.addView(heading, lp(-1, dp(40)))
        val scroll = ScrollView(this)
        transcript = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(2, 4, 2, 12) }
        scroll.addView(transcript); root.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
        store.all().forEach { addBubble(it.role, it.body) }
        val attachRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val attach = Button(this).apply { text = "Attach text"; setOnClickListener { chooseAttachment() } }
        val clear = Button(this).apply { text = "Clear"; setOnClickListener {
            if (sending) { Toast.makeText(this@MainActivity, "Stop generation before clearing the conversation.", Toast.LENGTH_SHORT).show(); return@setOnClickListener }
            AlertDialog.Builder(this@MainActivity).setMessage("Clear this conversation?").setNegativeButton("Cancel", null).setPositiveButton("Clear") { _, _ -> store.clear(); showChat() }.show()
        } }
        attachRow.addView(attach, LinearLayout.LayoutParams(0, dp(44), 1f)); attachRow.addView(clear, LinearLayout.LayoutParams(0, dp(44), 1f)); root.addView(attachRow)
        prompt = EditText(this).apply { hint = "Message LAMER-AI…"; setTextColor(-1); setHintTextColor(0xFF888888.toInt()); minLines = 2; maxLines = 5; gravity = Gravity.TOP; setBackgroundColor(0xFF252525.toInt()) }
        root.addView(prompt, lp(-1, dp(104)))
        val actionRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        sendButton = Button(this).apply { text = "SEND"; setOnClickListener { sendMessage() } }
        stopButton = Button(this).apply { text = "STOP"; isEnabled = sending; setOnClickListener { engine.nativeCancel(); status.text = "Stopping generation…" } }
        sendButton.isEnabled = !sending
        actionRow.addView(sendButton, LinearLayout.LayoutParams(0, dp(48), 1f))
        actionRow.addView(stopButton, LinearLayout.LayoutParams(0, dp(48), 1f))
        root.addView(actionRow)
        if (attachmentText.isNotBlank()) addBubble("system", "Attachment ready (${attachmentText.length} characters)")
    }

    private fun sendMessage() {
        if (sending) return
        val userText = prompt.text.toString().trim()
        if (userText.isEmpty() && attachmentText.isEmpty()) return
        val combined = if (attachmentText.isEmpty()) userText else "$userText\n\n[Attached text]\n$attachmentText"
        attachmentText = ""; prompt.setText(""); store.add("user", combined); addBubble("user", combined)
        if (activeModel == null || !engine.nativeIsModelLoaded()) {
            val message = "Your message is saved. Import and load a .gguf model or .lmodel package in Models before starting inference.\n\nBackend: ${engine.nativeBackendStatus()}"
            store.add("assistant", message); addBubble("assistant", message); return
        }
        sending = true
        sendButton.isEnabled = false; stopButton.isEnabled = true
        val reply = TextView(this).apply { text = "LAMER-AI is thinking…"; setTextColor(-1); setPadding(dp(10), dp(8), dp(10), dp(8)) }
        transcript.addView(reply)
        io.execute {
            val output = StringBuilder()
            val history = store.all().takeLast(12)
            val roles = arrayOf("system") + history.map { if (it.role == "assistant") "assistant" else "user" }
            val contents = arrayOf("You are LAMER-AI, a helpful local-first assistant. Be accurate, do not invent facts, and do not claim to perform actions that were not completed.") + history.map { it.body }
            val error = runCatching { engine.nativeGenerate(roles, contents, NativeEngine.TokenListener { piece ->
                output.append(piece); runOnUiThread { reply.text = output.toString() }
            }) }.getOrElse { "Inference error: ${it.message}" }
            val finalText = if (output.isNotEmpty()) output.toString() else error
            store.add("assistant", finalText)
            runOnUiThread {
                reply.text = finalText; sending = false; sendButton.isEnabled = true; stopButton.isEnabled = false
                status.text = engine.nativeLastPerformance()
                if (preferences.getBoolean("speak_replies", false)) speakReply(finalText)
                val listen = Button(this@MainActivity).apply { text = "LISTEN"; setOnClickListener { speakReply(finalText) } }
                transcript.addView(listen)
            }
        }
    }

    private fun addBubble(role: String, body: String) {
        val label = when(role) { "user" -> "YOU"; "assistant" -> "LAMER-AI"; else -> "SYSTEM" }
        val view = TextView(this).apply {
            text = "$label\n$body"; textSize = 14f; setTextColor(if (role == "user") 0xFFFFC7C4.toInt() else -1)
            setPadding(dp(12), dp(10), dp(12), dp(10)); setBackgroundColor(if (role == "user") 0xFF332321.toInt() else 0xFF202020.toInt())
        }
        transcript.addView(view, lp(-1, -2))
        if (role == "assistant") transcript.addView(Button(this).apply { text = "LISTEN"; setOnClickListener { speakReply(body) } })
        val gap = View(this); transcript.addView(gap, lp(1, dp(8)))
    }

    private fun showModels() {
        clearContent()

        val scroll = ScrollView(this).apply { isFillViewport = true }
        val content = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(2), dp(8), dp(2), dp(18))
        }

        content.addView(sectionTitle("MODEL LIBRARY"))
        val formatCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(12), dp(14), dp(12))
            setBackgroundColor(0xFF202020.toInt())
        }
        formatCard.addView(text("GGUF + LAMER-LM", 17f, 0xFFFF746D.toInt()).apply {
            typeface = Typeface.DEFAULT_BOLD
        })
        formatCard.addView(text(
            "GGUF (.gguf)  •  Embedded CPU runtime\nLAMER-LM (.lmodel)  •  Independent native engine\n\nModels are copied into private storage on this device.",
            14f, 0xFFE0E0E0.toInt()
        ))
        content.addView(formatCard, lp(-1, -2))

        content.addView(text(
            models.selectedModel()?.let { "SELECTED MODEL\n${it.name}" } ?: "NO MODEL SELECTED",
            14f, 0xFFE0E0E0.toInt()
        ).apply {
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(4), dp(14), dp(4), dp(8))
        })

        content.addView(Button(this).apply {
            text = "IMPORT .GGUF / .LMODEL"
            textSize = 14f
            minimumHeight = dp(56)
            setOnClickListener { chooseModelFiles() }
        }, lp(-1, dp(58)))
        content.addView(text(
            "Choose a .gguf model or a .lmodel LAMER package. Multiple GGUF shards can be selected together.",
            12f, 0xFFAAAAAA.toInt()
        ))

        content.addView(Button(this).apply {
            text = "UNLOAD MODEL"
            setOnClickListener {
                io.execute {
                    engine.nativeUnloadModel()
                    activeModel = null
                    runOnUiThread { refreshStatus(); showModels() }
                }
            }
        }, lp(-1, dp(48)))

        val modelFiles = models.list()
        if (modelFiles.isEmpty()) {
            content.addView(text(
                "No models imported yet. Use the button above to add a GGUF or LAMER-LM model.",
                14f, 0xFFBBBBBB.toInt()
            ).apply { setPadding(dp(6), dp(18), dp(6), dp(8)) })
        } else {
            content.addView(sectionTitle("IMPORTED MODELS"))
            modelFiles.forEach { file ->
                val row = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(12), dp(10), dp(12), dp(10))
                    setBackgroundColor(0xFF1B1B1B.toInt())
                }
                row.addView(text(file.name, 14f, -1).apply { typeface = Typeface.DEFAULT_BOLD })
                row.addView(text(
                    "${file.length() / (1024 * 1024)} MiB  •  ${file.extension.uppercase(Locale.ROOT)}",
                    12f, 0xFFAAAAAA.toInt()
                ))
                row.addView(Button(this).apply {
                    text = "LOAD THIS MODEL"
                    setOnClickListener { loadModel(file) }
                })
                content.addView(row, lp(-1, -2))
                content.addView(View(this).apply { setBackgroundColor(0xFF303030.toInt()) }, lp(-1, dp(1)))
            }
        }

        scroll.addView(content)
        root.addView(scroll, LinearLayout.LayoutParams(-1, 0, 1f))
    }

    private fun chooseModelFiles() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT)
            .setType("*/*")
            .addCategory(Intent.CATEGORY_OPENABLE)
            .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        startActivityForResult(intent, 100)
    }

    private fun loadModel(file: File) {
        val choices = arrayOf("2K (2,048)", "4K (4,096)", "8K (8,192)", "16K (16,384)", "32K (32,768)")
        val presetValues = intArrayOf(2048, 4096, 8192, 16384, 32768)
        val selectedPreset = presetValues.indexOf(contextTokens).coerceAtLeast(0)
        AlertDialog.Builder(this).setTitle("Context window (large values use more RAM)")
            .setSingleChoiceItems(choices, selectedPreset) { dialog, which ->
            contextTokens = presetValues[which]; models.setContextTokens(contextTokens); models.selectModel(file); dialog.dismiss()
            status.text = "Loading ${file.name}…"
            io.execute { val result = engine.nativeLoadModel(file.absolutePath, contextTokens); runOnUiThread {
                activeModel = if (result.equals("OK", true) && engine.nativeIsModelLoaded()) file else null
                AlertDialog.Builder(this).setMessage(result).setPositiveButton("OK", null).show(); refreshStatus()
            } }
        }.setNegativeButton("Cancel", null).show()
    }

    private fun showTools() {
        clearContent(); root.addView(sectionTitle("AI Tools"))
        root.addView(text("The desktop reference defines four bounded tools. Android equivalents will use Storage Access Framework permissions—never unrestricted shell access.", 13f, 0xFFBBBBBB.toInt()))
        listOf("Save Text to File", "List Source Files", "Read Source File", "Search Source Code").forEach { name ->
            root.addView(CheckBox(this).apply { text = name; setTextColor(-1); isChecked = false; isEnabled = false })
        }
        root.addView(text("Tool execution is intentionally disabled until path and overwrite approval flows are implemented and tested.", 12f, 0xFFFFC66D.toInt()))
    }

    private fun showPlugins() {
        clearContent(); root.addView(sectionTitle("Plugins"))
        val descriptions = listOf(
            "KJV Scanner" to "Large text processing in bounded sections, progressive output, pause/resume, and work/rest scheduling.",
            "Will Storyteller" to "Naturally ordered hathwisdom*.txt batches with progressive story output.",
            "Resume Builder" to "Form-driven resume drafting. Only supplied facts are sent; the model must not invent credentials or work history.",
            "KJV Document Splitter" to "Word-safe UTF-8 splitting into numbered files without overwriting existing output."
        )
        descriptions.forEach { (name, description) ->
            root.addView(text(name, 16f, 0xFFFF7770.toInt())); root.addView(text(description, 13f, -1)); root.addView(View(this).apply { setBackgroundColor(0xFF333333.toInt()) }, lp(-1, dp(1)))
        }
        root.addView(text("Plugin workflows are being ported independently of the KDE desktop UI.", 12f, 0xFFBBBBBB.toInt()))
    }

    private fun showSettings() {
        clearContent(); root.addView(sectionTitle("Settings"))
        root.addView(text("Context window default", 14f, -1))
        val spinner = Spinner(this).apply { adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, listOf("2K", "4K", "8K (default)", "16K", "32K")) }
        val presetValues = intArrayOf(2048,4096,8192,16384,32768)
        spinner.setSelection(presetValues.indexOf(contextTokens).coerceAtLeast(0)); spinner.onItemSelectedListener = object : android.widget.AdapterView.OnItemSelectedListener {
            override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
            override fun onItemSelected(parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long) { contextTokens = presetValues[position]; models.setContextTokens(contextTokens) }
        }
        root.addView(spinner, lp(-1, dp(52)))
        root.addView(text("Voice output", 14f, -1))
        root.addView(CheckBox(this).apply {
            text = "Speak completed replies automatically"; setTextColor(-1)
            isChecked = preferences.getBoolean("speak_replies", false)
            setOnCheckedChangeListener { _, checked -> preferences.edit().putBoolean("speak_replies", checked).apply() }
        })
        root.addView(text("Android TextToSpeech is the first voice target. Piper/ONNX integration is a later native milestone; no voice models are bundled.", 13f, 0xFFBBBBBB.toInt()))
        root.addView(text("About", 14f, -1)); root.addView(text("LAMER-AI Android ${BuildConfig.VERSION_NAME}\nLocal-first • GGUF + LAMER-LM • Android 7.0+\n\nA new Android implementation based on the LAMER-AI 0.11 desktop feature set.", 13f, 0xFFBBBBBB.toInt()))
        root.addView(Button(this).apply { text = "VIEW MIT LICENSE"; setOnClickListener {
            val license = assets.open("LICENSE").bufferedReader().use { it.readText() }
            AlertDialog.Builder(this@MainActivity).setTitle("MIT License").setMessage(license).setPositiveButton("Close", null).show()
        } })
        root.addView(Button(this).apply { text = "VIEW LLAMA.CPP LICENSE"; setOnClickListener {
            val license = assets.open("LLAMA_CPP_LICENSE").bufferedReader().use { it.readText() }
            AlertDialog.Builder(this@MainActivity).setTitle("llama.cpp MIT License").setMessage(license).setPositiveButton("Close", null).show()
        } })
    }

    private fun chooseAttachment() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).setType("text/*").addCategory(Intent.CATEGORY_OPENABLE)
        startActivityForResult(i, 101)
    }

    @Deprecated("Legacy callback retained for API 24 compatibility")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        val intentData = data ?: return
        if (requestCode == 100) {
            val uris = intentData.clipData?.let { clip ->
                (0 until clip.itemCount).map { index -> clip.getItemAt(index).uri }
            } ?: listOfNotNull(intentData.data)
            if (uris.isEmpty()) return
            status.text = "Importing ${uris.size} model file(s)…"
            io.execute {
                runCatching {
                    uris.map { modelUri ->
                        modelUri to (queryDisplayName(modelUri) ?: "imported-model.gguf")
                    }.sortedBy { it.second.lowercase() }
                        .map { (modelUri, name) -> models.import(modelUri, name) }
                }.onSuccess { files ->
                    runOnUiThread {
                        files.firstOrNull()?.let { models.selectModel(it) }
                        status.text = "Imported ${files.size} model file(s)"
                        refreshStatus()
                        showModels()
                    }
                }.onFailure { e ->
                    runOnUiThread {
                        AlertDialog.Builder(this).setMessage(e.message).setPositiveButton("OK", null).show()
                        refreshStatus()
                    }
                }
            }
        } else if (requestCode == 101) {
            val uri = intentData.data ?: return
            runCatching { AttachmentReader.readText(contentResolver, uri) }.onSuccess { attachmentText = it; Toast.makeText(this, "Text attachment ready", Toast.LENGTH_SHORT).show() }.onFailure { Toast.makeText(this, it.message, Toast.LENGTH_LONG).show() }
        }
    }

    private fun speakReply(value: String) {
        if (!ttsReady) { Toast.makeText(this, "Android TextToSpeech is unavailable.", Toast.LENGTH_SHORT).show(); return }
        tts?.speak(value, TextToSpeech.QUEUE_FLUSH, null, "lamer-ai-reply")
    }

    private fun queryDisplayName(uri: Uri): String? = contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c -> if (c.moveToFirst()) c.getString(0) else null }
    private fun refreshStatus() {
        status.text = "${engine.nativeBackendStatus()} • ${if (engine.nativeIsModelLoaded()) "Model loaded" else "No model loaded"}"
        selectedModel.text = models.selectedModel()?.let { "Selected: ${it.name}" } ?: "No model selected"
    }
    private fun sectionTitle(value: String) = text(value, 20f, -1).apply { typeface = Typeface.DEFAULT_BOLD; setPadding(0, dp(12), 0, dp(8)) }
    private fun text(value: String, size: Float, color: Int) = TextView(this).apply { text = value; textSize = size; setTextColor(color); setPadding(0, dp(4), 0, dp(4)) }
    private fun lp(w: Int, h: Int) = LinearLayout.LayoutParams(w, h)
    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    override fun onDestroy() { engine.nativeCancel(); io.shutdown(); tts?.stop(); tts?.shutdown(); super.onDestroy() }
}
