package cc.awaysu.livetranslator

import android.content.Context
import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * The models are not part of the APK: they are downloaded once into the app's private
 * storage from the public release that AwayMeetingTranslator also uses.
 */
object Models {
    class ModelFile(val name: String, val size: Long, val sha256: String)
    /** [source] is where the files are, null for the release named by [BASE]. */
    class Model(val id: String, val title: String, val license: String, val files: List<ModelFile>, val source: String? = null) {
        val totalSize get() = files.sumOf { it.size }
        fun url(f: ModelFile) = if (source != null) source + f.name else BASE + id + "--" + f.name
    }

    private const val BASE = "https://github.com/awaysu/AwayMeetingTranslator-models/releases/download/v1/"

    val COHERE_NANO = Model(
        "cohere-nano", "Cohere Nano（語音辨識）", "Apache-2.0",
        listOf(
            ModelFile("asm_meta.bin", 266_612, "bf83f5ccf72401db5f6112abf3609bf3bdd1ae03bfc3b9c542b2cdf103458e05"),
            ModelFile("model.safetensors", 912_147_414, "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"),
        )
    )
    val OPUS_EN_ZH = Model(
        "opus-mt-en-zh", "Opus-MT 英→中（翻譯）", "Apache-2.0",
        listOf(
            ModelFile("config.json", 215, "ce02c0c0d02f285d2ff34c80b0867ccb5c4a3b250a275e6d1d2884f5499a6e46"),
            ModelFile("model.bin", 155_502_615, "f24c2bb82368f7de0196882de1d8b644d2aa54ae2439c3142f263de8a64ea2a9"),
            ModelFile("shared_vocabulary.json", 1_303_887, "37314a6abb25ed8f8497498aeeb31fcea98de892bf00ff7c2e8c966b26fe0b82"),
            ModelFile("source.spm", 806_435, "5775ddc9e3ff2fae91554da56468ad35ff56edaba870fea74447bc7234bfdaa8"),
            ModelFile("target.spm", 804_600, "81dc94efa84e4025ef38d25d5d07429fe41e3eb29d44003f1db6fe98487b0052"),
        )
    )
    /** The same conversion (gaudi, CTranslate2) as the English -> Chinese model, from Hugging Face. */
    val OPUS_ZH_EN = Model(
        "opus-mt-zh-en", "Opus-MT 中→英（翻譯）", "Apache-2.0",
        listOf(
            ModelFile("config.json", 215, "ce02c0c0d02f285d2ff34c80b0867ccb5c4a3b250a275e6d1d2884f5499a6e46"),
            ModelFile("model.bin", 155_502_615, "a188bc45bce24635a1eb0cc42ad0b43afdad806b86af9beb3065bba11f3b212c"),
            ModelFile("shared_vocabulary.json", 1_303_998, "acbf13516c56af2bb78ebdb770c2e4648fd8232ddd17af75298119cbfa7ee33d"),
            ModelFile("source.spm", 804_677, "e27a3a1b539f4959ec72ea60e453f49156289f95d4e6000b29332efc45616203"),
            ModelFile("target.spm", 806_530, "6a881f4717cd7265f53fea54fd3dc689c767c05338fac7a4590f3088cb2d7855"),
        ),
        source = "https://huggingface.co/gaudi/opus-mt-zh-en-ctranslate2/resolve/main/",
    )

    fun translator(d: Settings.Direction) = if (d == Settings.Direction.ZH_EN) OPUS_ZH_EN else OPUS_EN_ZH

    /** What the given direction needs. */
    fun needed(d: Settings.Direction) = listOf(COHERE_NANO, translator(d))

    fun dir(ctx: Context, m: Model) = File(File(ctx.filesDir, "models"), m.id)

    /** Present with the right sizes (the hash is checked once, when a download finishes). */
    fun installed(ctx: Context, m: Model) = m.files.all { File(dir(ctx, m), it.name).length() == it.size }

    /** Missing for the direction chosen in the settings. */
    fun missing(ctx: Context): List<Model> {
        Settings.load(ctx)
        return needed(Settings.direction).filter { !installed(ctx, it) }
    }

    /** Bytes still to fetch for [m] (partial downloads count as done). */
    fun remaining(ctx: Context, m: Model): Long = m.files.sumOf { f ->
        val d = dir(ctx, m)
        when {
            File(d, f.name).length() == f.size -> 0L
            else -> f.size - File(d, f.name + ".part").length().coerceAtMost(f.size)
        }
    }

    class Cancelled : Exception("已取消下載")

    /**
     * Downloads what is missing of [m]; resumes partial files. [progress] gets (done, total)
     * bytes of the whole model; return false from [keepGoing] to cancel.
     */
    fun download(ctx: Context, m: Model, keepGoing: () -> Boolean, progress: (Long, Long) -> Unit) {
        val d = dir(ctx, m)
        d.mkdirs()
        val total = m.totalSize
        var doneBefore = 0L
        for (f in m.files) {
            val target = File(d, f.name)
            if (target.length() != f.size) {
                target.delete()
                fetch(m.url(f), File(d, f.name + ".part"), f, keepGoing) { progress(doneBefore + it, total) }
                if (!File(d, f.name + ".part").renameTo(target)) throw Exception("無法儲存 ${f.name}")
            }
            doneBefore += f.size
            progress(doneBefore, total)
        }
    }

    private fun fetch(url: String, part: File, f: ModelFile, keepGoing: () -> Boolean, progress: (Long) -> Unit) {
        if (part.length() > f.size) part.delete()
        var attempts = 0
        while (part.length() < f.size) {
            if (!keepGoing()) throw Cancelled()
            val have = part.length()
            try {
                val c = URL(url).openConnection() as HttpURLConnection
                c.connectTimeout = 20_000
                c.readTimeout = 30_000
                c.instanceFollowRedirects = true
                if (have > 0) c.setRequestProperty("Range", "bytes=$have-")
                val code = c.responseCode
                if (code != 200 && code != 206) throw Exception("伺服器回應 $code")
                RandomAccessFile(part, "rw").use { out ->
                    // a server that ignores Range sends the whole file again
                    if (code == 200) out.setLength(0) else out.seek(have)
                    var pos = if (code == 200) 0L else have
                    c.inputStream.use { ins ->
                        val buf = ByteArray(1 shl 16)
                        var last = 0L
                        while (true) {
                            if (!keepGoing()) throw Cancelled()
                            val n = ins.read(buf)
                            if (n < 0) break
                            out.write(buf, 0, n)
                            pos += n
                            attempts = 0
                            val now = System.currentTimeMillis()
                            if (now - last > 200) {
                                last = now
                                progress(pos)
                            }
                        }
                    }
                }
            } catch (e: Cancelled) {
                throw e
            } catch (e: Exception) {
                // dropped connections are normal on a 900 MB download: resume a few times
                if (++attempts > 5) throw Exception("下載 ${f.name} 失敗：${e.message}")
                Thread.sleep(1500)
            }
        }
        progress(f.size)
        if (sha256(part, keepGoing) != f.sha256) {
            part.delete()
            throw Exception("${f.name} 下載後檢查碼不符，請重新下載")
        }
    }

    private fun sha256(file: File, keepGoing: () -> Boolean): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { ins ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                if (!keepGoing()) throw Cancelled()
                val n = ins.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }
}
