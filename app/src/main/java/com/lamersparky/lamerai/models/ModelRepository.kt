package com.lamersparky.lamerai.models

import android.content.Context
import android.net.Uri
import java.io.File

class ModelRepository(private val context: Context) {
    private val directory = File(context.filesDir, "models").apply { mkdirs() }
    private val preferences = context.getSharedPreferences("lamer-ai", Context.MODE_PRIVATE)

    fun selectedModel(): File? = preferences.getString("selected_model", null)?.let { File(directory, it) }?.takeIf { it.isFile }
    fun selectModel(file: File) {
        require(file.canonicalFile.parentFile == directory.canonicalFile && file.extension.equals("gguf", true))
        preferences.edit().putString("selected_model", file.name).apply()
    }
    fun contextTokens(): Int = preferences.getInt("context_tokens", 8192).takeIf { it in CONTEXT_PRESETS } ?: 8192
    fun setContextTokens(tokens: Int) {
        require(tokens in CONTEXT_PRESETS)
        preferences.edit().putInt("context_tokens", tokens).apply()
    }
    companion object { val CONTEXT_PRESETS = setOf(8192, 32768, 65536, 98304, 140282) }

    /** Copies a selected document into private app storage; SAF URIs are not filesystem paths. */
    fun import(uri: Uri, displayName: String, onProgress: (Long) -> Unit = {}): File {
        require(displayName.endsWith(".gguf", ignoreCase = true)) { "Choose a .gguf model file." }
        val safeName = displayName.substringAfterLast('/').replace(Regex("[^A-Za-z0-9._-]"), "_")
        val stem = safeName.removeSuffix(".${safeName.substringAfterLast('.', "gguf")}")
        val extension = safeName.substringAfterLast('.', "gguf")
        var target = File(directory, safeName)
        var duplicate = 2
        while (target.exists()) target = File(directory, "$stem-$duplicate.$extension").also { duplicate++ }
        val expectedSize = context.contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.SIZE), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst() && !cursor.isNull(0)) cursor.getLong(0).takeIf { it > 0L } else null
        }
        if (expectedSize != null) require(expectedSize <= directory.usableSpace) { "Not enough free device storage to import this model." }
        val partial = File(directory, "${target.name}.importing")
        try {
            context.contentResolver.openInputStream(uri)?.use { input ->
                partial.outputStream().buffered().use { output ->
                    val buffer = ByteArray(1024 * 1024)
                    var total = 0L
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        output.write(buffer, 0, count)
                        total += count
                        onProgress(total)
                    }
                }
            } ?: error("Android could not open the selected model.")
            check(partial.length() > 0L) { "The selected model is empty." }
            check(!target.exists() && partial.renameTo(target)) { "Could not finalize model import without overwriting an existing model." }
            return target
        } catch (failure: Throwable) {
            partial.delete()
            throw failure
        }
    }

    fun list(): List<File> = directory.listFiles()?.filter { it.isFile && it.extension.equals("gguf", true) }?.sortedBy { it.name.lowercase() } ?: emptyList()
    fun delete(file: File) { require(file.canonicalFile.parentFile == directory.canonicalFile); check(file.delete()) }
}
