package com.lamersparky.lamerai.core

import android.content.ContentResolver
import android.net.Uri
import java.io.ByteArrayOutputStream
import java.nio.charset.CodingErrorAction

object AttachmentReader {
    const val MAX_BYTES = 64 * 1024
    const val MAX_CHARS = 16_000

    fun readText(resolver: ContentResolver, uri: Uri): String {
        val out = ByteArrayOutputStream()
        resolver.openInputStream(uri)?.use { input ->
            val buffer = ByteArray(4096)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                require(out.size() + n <= MAX_BYTES) { "Attachment exceeds the 64 KiB chat limit. Use KJV Scanner for large documents." }
                out.write(buffer, 0, n)
            }
        } ?: error("Could not read attachment.")
        val bytes = out.toByteArray()
        val decoder = Charsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
        val text = try { decoder.decode(java.nio.ByteBuffer.wrap(bytes)).toString() }
        catch (_: java.nio.charset.CharacterCodingException) { error("Attachment is not valid UTF-8 text.") }
        require(text.none { it == '\u0000' }) { "Binary files cannot be attached to chat." }
        require(text.length <= MAX_CHARS) { "Attachment exceeds the 16,000-character chat limit." }
        return text
    }
}
