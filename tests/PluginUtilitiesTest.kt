import com.lamersparky.lamerai.plugins.KjvDocumentSplitter
import com.lamersparky.lamerai.plugins.WillStoryBatcher
import com.lamersparky.lamerai.plugins.ResumeBuilderInput
import java.io.File
import java.nio.file.Files

fun main() {
    val root = Files.createTempDirectory("lamer-ai-android-test-").toFile()
    try {
        val source = File(root, "long.txt")
        source.writeText((1..120).joinToString(" ") { "word$it" }, Charsets.UTF_8)
        val output = File(root, "chunks")
        val count = KjvDocumentSplitter.split(source, output, 256)
        check(count > 1) { "splitter did not create multiple chunks" }
        val chunks = output.listFiles()!!.sortedBy { it.name }
        check(chunks.size == count)
        check(chunks.all { it.readText().isNotBlank() })
        check(chunks.first().name.endsWith("part-0001.txt"))
        check(runCatching { KjvDocumentSplitter.split(source, output, 256) }.isFailure) { "splitter overwrote output" }

        val inputs = File(root, "inputs").apply { mkdirs() }
        listOf("hathwisdom1.10.txt", "hathwisdom1.2.txt", "hathwisdom2.txt", "ignore.txt").forEach { File(inputs, it).writeText(it) }
        val ordered = WillStoryBatcher.files(inputs).map { it.name }
        check(ordered == listOf("hathwisdom1.2.txt", "hathwisdom1.10.txt", "hathwisdom2.txt")) { "natural order wrong: $ordered" }
        check(WillStoryBatcher.batches(inputs, 2).toList().map { it.size } == listOf(2, 1))

        val prompt = ResumeBuilderInput(fullName = "Example User", workExperience = "Engineer, 2020-2024").toModelPrompt()
        check(prompt.contains("Example User") && prompt.contains("Never invent"))
        check(runCatching { ResumeBuilderInput().toModelPrompt() }.isFailure)

        val invalidUtf8 = File(root, "invalid.txt")
        invalidUtf8.writeBytes(byteArrayOf(0xC3.toByte(), 0x28))
        check(runCatching { KjvDocumentSplitter.split(invalidUtf8, File(root, "bad-output"), 256) }.isFailure) {
            "splitter accepted malformed UTF-8"
        }
        println("Plugin utility tests: PASS")
    } finally {
        root.deleteRecursively()
    }
}
