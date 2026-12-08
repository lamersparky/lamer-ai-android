package com.lamersparky.lamerai.plugins

import java.io.File

/** Natural-number ordering for hathwisdom*.txt source batches (1.2 sorts before 1.10). */
object WillStoryBatcher {
    private fun compareNatural(left: String, right: String): Int {
        var i = 0
        var j = 0
        while (i < left.length && j < right.length) {
            val a = left[i]
            val b = right[j]
            if (a.isDigit() && b.isDigit()) {
                val startI = i; val startJ = j
                while (i < left.length && left[i].isDigit()) i++
                while (j < right.length && right[j].isDigit()) j++
                val numberA = left.substring(startI, i).trimStart('0').ifEmpty { "0" }.toBigInteger()
                val numberB = right.substring(startJ, j).trimStart('0').ifEmpty { "0" }.toBigInteger()
                val compared = numberA.compareTo(numberB)
                if (compared != 0) return compared
            } else {
                val compared = a.lowercaseChar().compareTo(b.lowercaseChar())
                if (compared != 0) return compared
                i++; j++
            }
        }
        return (left.length - i).compareTo(right.length - j).takeIf { it != 0 } ?: left.compareTo(right, ignoreCase = true)
    }

    fun files(directory: File, excludedOutput: File? = null): List<File> {
        require(directory.isDirectory) { "Select a source folder." }
        return directory.listFiles()?.filter {
            it.isFile && it.name.startsWith("hathwisdom", true) && it.extension.equals("txt", true) &&
                (excludedOutput == null || it.canonicalFile != excludedOutput.canonicalFile)
        }?.sortedWith { a, b -> compareNatural(a.name, b.name) } ?: emptyList()
    }

    fun batches(directory: File, maxFiles: Int, excludedOutput: File? = null): Sequence<List<File>> {
        require(maxFiles in 1..100)
        return files(directory, excludedOutput).chunked(maxFiles).asSequence()
    }
}
