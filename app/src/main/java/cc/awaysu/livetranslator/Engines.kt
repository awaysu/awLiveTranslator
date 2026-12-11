package cc.awaysu.livetranslator

import android.content.Context
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.Future

/**
 * Cohere Transcribe Nano. The native engine keeps global state and a thread pool whose
 * "worker 0" is the caller, so every call runs on one dedicated thread.
 */
object AsrEngine {
    private val thread = Executors.newSingleThreadExecutor { r -> Thread(r, "asr").apply { priority = Thread.MAX_PRIORITY } }
    private var handle = 0L
    private var inited = false

    private fun init(ctx: Context) {
        if (inited) return
        // the Simplified -> Traditional table ships as an asset; the native code wants a file
        val table = File(ctx.filesDir, "zh_s2tw.txt")
        if (!table.exists() || table.length() == 0L) {
            ctx.assets.open("zh_s2tw.txt").use { i -> table.outputStream().use { o -> i.copyTo(o) } }
        }
        Native.asrInit(table.absolutePath)
        inited = true
    }

    /** Loads the model if needed; throws with a readable message when it cannot. */
    fun prepare(ctx: Context) {
        thread.submit(Callable {
            init(ctx)
            if (handle == 0L) {
                handle = Native.asrLoad(Models.dir(ctx, Models.COHERE_NANO).absolutePath)
                // the first run after loading is about three times slower (cold caches, CPU still
                // clocked down): spend it on a second of silence, not on the first sentence
                runCatching { Native.asrTranscribe(handle, FloatArray(16000), 16000, "en", false) }
            }
        }).unwrap()
    }

    fun transcribe(pcm: FloatArray, lang: String): Future<String> = thread.submit(Callable {
        check(handle != 0L) { "語音辨識模型尚未載入" }
        String(Native.asrTranscribe(handle, pcm, pcm.size, lang, lang.startsWith("zh")), Charsets.UTF_8).trim()
    })

    /** Simplified -> Traditional (the table is loaded by prepare()). */
    fun s2t(text: String): String = String(Native.s2t(text.toByteArray(Charsets.UTF_8)), Charsets.UTF_8)
}

/** Opus-MT English -> Chinese or Chinese -> English (CTranslate2, INT8); one model loaded at a time. */
object Translator {
    private val thread = Executors.newSingleThreadExecutor { r -> Thread(r, "translate") }
    private var handle = 0L
    private var loaded: Models.Model? = null
    private var toZh = true
    private var reverse = false

    /** Loads the model for [d], freeing the other direction's model if that one is loaded. */
    fun prepare(ctx: Context, d: Settings.Direction) {
        val m = Models.translator(d)
        thread.submit(Callable {
            if (loaded !== m && handle != 0L) {
                Native.mtFree(handle)
                handle = 0L
            }
            if (handle == 0L) {
                handle = Native.mtLoad(Models.dir(ctx, m).absolutePath, 4)
                loaded = m
                // the first call after loading is several times slower: get it out of the way
                runCatching { Native.mtTranslate(handle, (if (d.trLang == "zh") "Hello." else "你好。").toByteArray()) }
            }
            toZh = d.trLang == "zh"
            reverse = d.asrLang == "zh"
        }).unwrap()
    }

    /** Translation with the glossary's terms forced in. */
    fun translateWithGlossary(text: String): Future<String> {
        val (src, codes) = Glossary.protect(text, reverse = reverse)
        if (codes.isEmpty()) return translate(text)
        return thread.submit(Callable {
            var out = run1(src)
            var map = codes
            if (Glossary.kept(out, codes) < codes.size) {
                val (src2, codes2) = Glossary.protect(text, brackets = true, reverse = reverse)
                val out2 = run1(src2)
                if (Glossary.kept(out2, codes2) > Glossary.kept(out, codes)) {
                    out = out2
                    map = codes2
                }
            }
            Glossary.restore(out, map)
        })
    }

    fun translate(text: String): Future<String> = thread.submit(Callable { run1(text) })

    /** One translation, on the translate thread. */
    private fun run1(text: String): String {
        check(handle != 0L) { "翻譯模型尚未載入" }
        val out = String(Native.mtTranslate(handle, text.toByteArray(Charsets.UTF_8)), Charsets.UTF_8)
        // the model may still write Simplified characters; the app's Chinese is Traditional
        return if (toZh) AsrEngine.s2t(out).trim() else out.trim()
    }
}

/** Future.get() that rethrows the task's own exception instead of ExecutionException. */
fun <T> Future<T>.unwrap(): T = try {
    get()
} catch (e: java.util.concurrent.ExecutionException) {
    throw e.cause ?: e
}
