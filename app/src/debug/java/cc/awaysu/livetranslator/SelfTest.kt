package cc.awaysu.livetranslator

import android.app.Activity
import android.app.Instrumentation
import android.content.Context
import android.os.Bundle
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch

/**
 * Debug-only check of the whole pipeline without microphone or screen (works on a locked
 * phone; a broadcast receiver would be frozen by the system in the background):
 *   adb shell am instrument -w [-e wav <name in files/>] cc.awaysu.livetranslator/.SelfTest
 * Results are printed by `am instrument` and go to logcat under the tag AwayTest.
 */
class SelfTest : Instrumentation() {
    private val out = StringBuilder()
    private var wavName = "selftest.wav"

    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        arguments?.getString("wav")?.let { wavName = it }
        arguments?.getString("mt")?.let { mtProbe = it }
        arguments?.getString("gl")?.let { glText = it }
        arguments?.getString("dir")?.let { d -> dir = Settings.Direction.entries.first { it.key == d } }
        start()
    }

    override fun onStart() {
        var ok = true
        try {
            run(targetContext.applicationContext, File(targetContext.filesDir, wavName))
        } catch (e: Throwable) {
            ok = false
            say("FAILED: " + Log.getStackTraceString(e))
        }
        finish(if (ok) Activity.RESULT_OK else Activity.RESULT_CANCELED, Bundle().apply { putString(REPORT_KEY_STREAMRESULT, out.toString()) })
    }

    private fun say(s: String) {
        Log.i(TAG, s)
        out.append(s).append('\n')
    }

    private var mtProbe: String? = null
    private var glText: String? = null
    private var dir = Settings.Direction.EN_ZH

    private fun run(ctx: Context, wav: File) {
        glText?.let { Glossary.use(it.replace("//", "\n")) }
        mtProbe?.let { probe ->
            Translator.prepare(ctx, dir)
            for (line in probe.split("||")) {
                val fixed = Glossary.fix(line)
                say("$line -> $fixed => ${Translator.translateWithGlossary(fixed).unwrap()}")
            }
            return
        }
        say("models missing: ${Models.missing(ctx).map { it.id }}")
        val b = wav.readBytes()
        val sb = ByteBuffer.wrap(b, 44, b.size - 44).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val pcm = FloatArray(sb.remaining()) { sb.get(it) / 32768f }

        var t = System.nanoTime()
        AsrEngine.prepare(ctx)
        say("asr load ${ms(t)} ms")
        repeat(3) {
            t = System.nanoTime()
            val text = AsrEngine.transcribe(pcm, dir.asrLang).unwrap()
            say("asr ${ms(t)} ms for ${"%.2f".format(pcm.size / 16000.0)} s of audio: $text")
        }
        t = System.nanoTime()
        Translator.prepare(ctx, dir)
        say("mt load ${ms(t)} ms")
        for (s in listOf(
            "I'd like a Big Mac, a large order of fries, and a Coke with no ice.",
            "Okay. Yes. We have completed the line validation for SMT. What about the firmware version 1.028 release? It ships tomorrow. Thanks.",
        )) {
            t = System.nanoTime()
            val zh = Translator.translate(s).unwrap()
            say("mt ${ms(t)} ms: $zh")
        }

        // the live pipeline with the file in place of the microphone
        val before = Store.list(ctx).map { it.id }.toSet()
        val latch = CountDownLatch(1)
        t = System.nanoTime()
        LiveSession(ctx, dir.asrLang, dir.trLang, wav) { latch.countDown() }.start()
        latch.await()
        waitForIdleSync() // let the last main-thread posts land
        say("live took ${ms(t)} ms")
        say("live asr: ${Live.asrText}")
        say("live tr : ${Live.trText}")
        for (m in Store.list(ctx).filter { it.id !in before }) {
            say("session ${m.id}: ${m.toJson().replace("\n", " ")}")
            for (f in Store.dir(ctx, m.id).listFiles().orEmpty()) say("  ${f.name} ${f.length()} bytes")
            say("  asr.txt: ${Store.readText(ctx, m.id, Store.ASR).trim()}")
            say("  translation.txt: ${Store.readText(ctx, m.id, Store.TRANSLATION).trim()}")
        }
    }

    private fun ms(t0: Long) = (System.nanoTime() - t0) / 1_000_000

    companion object {
        private const val TAG = "AwayTest"
    }
}
