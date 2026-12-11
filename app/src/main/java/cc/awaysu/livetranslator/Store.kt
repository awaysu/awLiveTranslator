package cc.awaysu.livetranslator

import android.content.Context
import org.json.JSONObject
import java.io.File

/**
 * The database: one folder per recording under files/sessions/<id>/ holding
 * audio.mp3, asr.txt, translation.txt and meta.json (same layout as AwayMeetingTranslator).
 */
object Store {
    class Meta(
        val id: String,
        var started: String = "",
        var asrModel: String = "",
        var asrLang: String = "",
        var trEngine: String = "",
        var trLang: String = "",
        var durationS: Double = 0.0,
        var segments: Int = 0,
    ) {
        fun toJson(): String = JSONObject()
            .put("id", id).put("started", started).put("asr_model", asrModel).put("asr_lang", asrLang)
            .put("tr_engine", trEngine).put("tr_lang", trLang).put("duration_s", durationS).put("segments", segments)
            .toString(2)
    }

    const val AUDIO = "audio.mp3"
    const val ASR = "asr.txt"
    const val TRANSLATION = "translation.txt"

    fun root(ctx: Context) = File(ctx.filesDir, "sessions").apply { mkdirs() }
    fun dir(ctx: Context, id: String) = File(root(ctx), id)

    fun writeMeta(dir: File, m: Meta) {
        runCatching { File(dir, "meta.json").writeText(m.toJson()) }
    }

    fun readMeta(dir: File): Meta? = runCatching {
        val j = JSONObject(File(dir, "meta.json").readText())
        Meta(
            j.optString("id", dir.name), j.optString("started"), j.optString("asr_model"), j.optString("asr_lang"),
            j.optString("tr_engine"), j.optString("tr_lang"), j.optDouble("duration_s", 0.0), j.optInt("segments", 0),
        )
    }.getOrNull()

    /** Newest first. */
    fun list(ctx: Context): List<Meta> =
        (root(ctx).listFiles() ?: emptyArray()).filter { it.isDirectory }.mapNotNull { readMeta(it) }.sortedByDescending { it.id }

    fun delete(ctx: Context, id: String) {
        dir(ctx, id).deleteRecursively()
    }

    fun appendLine(file: File, line: String) {
        runCatching { file.appendText(line + "\n") }
    }

    fun readText(ctx: Context, id: String, name: String): String =
        runCatching { File(dir(ctx, id), name).readText() }.getOrDefault("")

    /** "[00:01:23] text" lines -> plain text, one sentence per line. */
    fun stripTimes(text: String): String =
        text.lineSequence().map { it.replace(Regex("^\\[\\d+:\\d\\d:\\d\\d] "), "") }.filter { it.isNotBlank() }.joinToString("\n")

    fun hms(seconds: Double): String {
        val s = seconds.toLong().coerceAtLeast(0)
        return "%02d:%02d:%02d".format(s / 3600, s / 60 % 60, s % 60)
    }
}
