package com.lamersparky.lamerai.plugins

import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.nio.charset.CodingErrorAction

/** Streaming, word-safe UTF-8 splitter. It never loads the entire source into memory. */
object KjvDocumentSplitter {
    fun split(source: File, outputDir: File, targetCharacters: Int, chunksPerFolder: Int = 0): Int {
        require(targetCharacters >= 256) { "Chunk size must be at least 256 characters." }
        require(source.isFile) { "Source must be a file." }
        require(outputDir.isDirectory || outputDir.mkdirs()) { "Cannot create output directory." }
        var chunkNumber = 0
        var current = StringBuilder(targetCharacters + 256)
        var word = StringBuilder()

        fun writeChunk() {
            if (current.isEmpty()) return
            chunkNumber++
            val folder = if (chunksPerFolder > 0) {
                File(outputDir, "part-%03d".format((chunkNumber - 1) / chunksPerFolder + 1)).apply {
                    require(isDirectory || mkdirs()) { "Cannot create output subfolder." }
                }
            } else outputDir
            val destination = File(folder, "${source.nameWithoutExtension}-part-%04d.txt".format(chunkNumber))
            check(destination.createNewFile()) { "Refusing to overwrite ${destination.name}." }
            destination.bufferedWriter(Charsets.UTF_8).use { it.write(current.toString().trim()) ; it.newLine() }
            current = StringBuilder(targetCharacters + 256)
        }

        fun commitWord() {
            if (word.isEmpty()) return
            if (current.isNotEmpty() && current.length + word.length > targetCharacters) writeChunk()
            current.append(word)
            word = StringBuilder()
        }

        val decoder = Charsets.UTF_8.newDecoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
        InputStreamReader(source.inputStream(), decoder).buffered().use { reader: BufferedReader ->
            while (true) {
                val code = reader.read()
                if (code < 0) break
                val ch = code.toChar()
                if (ch.isWhitespace()) {
                    commitWord()
                    current.append(ch)
                    if (current.length >= targetCharacters) writeChunk()
                } else {
                    word.append(ch)
                }
            }
        }
        commitWord()
        writeChunk()
        return chunkNumber
    }
}
