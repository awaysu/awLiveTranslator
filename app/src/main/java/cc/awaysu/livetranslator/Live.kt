package cc.awaysu.livetranslator

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Future
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sqrt

/**
 * What the screen shows. It lives outside the activity so the text survives the activity
 * being recreated while the recording service keeps running. Changed and observed on the
 * main thread only.
 */
object Live {
    enum class State { IDLE, LOADING, RECORDING, STOPPING }

    interface Listener {
        fun onState() {}
        /** A finished sentence was added to [asrText] / [trText], or everything was cleared. */
        fun onText() {}
        fun onPartial() {}
        fun onLevel(level: Float) {}
        fun onError(message: String) {}
    }

    var state = State.IDLE
        private set
    var message = ""
        private set
    val asrText = StringBuilder()
    val trText = StringBuilder()
    var partial = ""
        private set
    var listener: Listener? = null

    private val main = Handler(Looper.getMainLooper())
    private fun ui(f: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) f() else main.post(f)
    }

    fun setState(s: State, msg: String = "") = ui {
        state = s
        message = msg
        if (s != State.RECORDING) listener?.onLevel(0f)
        listener?.onState()
    }

    /** Shown at once, or when the screen comes back if nobody is looking right now. */
    fun error(msg: String) = ui {
        val l = listener
        if (l != null) l.onError(msg) else pendingError = msg
    }

    /** An error that happened while no screen was attached; cleared by reading. */
    fun takePendingError(): String? = pendingError.also { pendingError = null }
    private var pendingError: String? = null

    fun clear() = ui {
        asrText.setLength(0)
        trText.setLength(0)
        partial = ""
        listener?.onText()
        listener?.onPartial()
    }

    fun addAsr(text: String) = ui {
        partial = ""
        if (text.isNotEmpty()) {
            if (asrText.isNotEmpty()) asrText.append('\n')
            asrText.append(text)
            listener?.onText()
        }
        listener?.onPartial()
    }

    fun setPartial(text: String) = ui {
        partial = text
        listener?.onPartial()
    }

    fun addTr(text: String) = ui {
        if (text.isNotEmpty()) {
            if (trText.isNotEmpty()) trText.append('\n')
            trText.append(text)
            listener?.onText()
        }
    }

    fun level(v: Float) = ui { if (state == State.RECORDING) listener?.onLevel(v) }
}

/**
 * One recording: microphone -> utterances -> ASR -> translation, shown on screen as it
 * happens and stored in the database (port of AwayMeetingTranslator's live.rs).
 */
class LiveSession(
    private val ctx: Context,
    private val asrLang: String,
    private val trLang: String,
    /** Debug self-test: a 16 kHz mono PCM16 WAV played in place of the microphone, at real-time pace. */
    private val wav: File? = null,
    private val onDone: () -> Unit,
) {
    @Volatile private var stop = false

    fun stop() {
        stop = true
    }

    fun start() {
        thread(name = "live") {
            try {
                run()
            } catch (e: Throwable) {
                Live.error(e.message ?: e.toString())
            } finally {
                Live.setState(Live.State.IDLE)
                onDone()
            }
        }
    }

    private sealed class Job {
        object Partial : Job()
        class Final(val startS: Double) : Job()
    }

    private class TrJob(val time: String, val text: String)

    @SuppressLint("MissingPermission") // RECORD_AUDIO is requested by MainActivity before the service starts
    private fun run() {
        Live.setState(Live.State.LOADING, "載入語音辨識模型…")
        AsrEngine.prepare(ctx)
        Live.setState(Live.State.LOADING, "載入翻譯模型…")
        Translator.prepare(ctx, Settings.Direction.entries.first { it.asrLang == asrLang && it.trLang == trLang })
        if (stop) return

        val now = Date()
        val id = SimpleDateFormat("yyyy-MM-dd_HH-mm-ss", Locale.US).format(now)
        val dir = Store.dir(ctx, id).apply { mkdirs() }
        val asrFile = File(dir, Store.ASR)
        val trFile = File(dir, Store.TRANSLATION)
        val meta = Store.Meta(
            id, SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(now),
            "cohere-nano", asrLang, "opus", trLang,
        )
        Store.writeMeta(dir, meta)

        val rec: AudioRecord? = if (wav != null) null else {
            val minBuf = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, max(minBuf, RATE * 2 * 2),
            ).also {
                if (it.state != AudioRecord.STATE_INITIALIZED) {
                    it.release()
                    dir.deleteRecursively()
                    throw Exception("無法開啟麥克風")
                }
            }
        }
        val mp3 = Native.mp3Open(File(dir, Store.AUDIO).absolutePath, RATE, 48)
        var samples = 0L

        // Translation runs on its own thread so a slow sentence never holds up recognition.
        val trQueue = LinkedBlockingQueue<TrJob>()
        val trEnd = TrJob("", "")
        val trThread = thread(name = "live-tr") {
            while (true) {
                val j = trQueue.take()
                if (j === trEnd) break
                try {
                    val out = Translator.translateWithGlossary(j.text).unwrap()
                    Store.appendLine(trFile, "[${j.time}] $out")
                    Live.addTr(out)
                } catch (e: Throwable) {
                    Live.addTr("（翻譯失敗：${e.message}）")
                }
            }
        }

        val audio = LinkedBlockingQueue<ShortArray>()
        val capturing = java.util.concurrent.atomic.AtomicBoolean(true)
        rec?.startRecording()
        val wavData = wav?.let { f ->
            val b = f.readBytes()
            val bb = java.nio.ByteBuffer.wrap(b, 44, b.size - 44).order(java.nio.ByteOrder.LITTLE_ENDIAN).asShortBuffer()
            // the file, then two seconds of silence so the last utterance ends by itself
            ShortArray(bb.remaining() + 2 * RATE).also { bb.get(it, 0, bb.remaining()) }
        }
        var wavPos = 0
        val capture = thread(name = "live-mic", priority = Thread.MAX_PRIORITY) {
            val buf = ShortArray(CHUNK)
            while (capturing.get()) {
                val n = if (rec != null) rec.read(buf, 0, CHUNK) else {
                    val left = wavData!!.size - wavPos
                    if (left <= 0) {
                        stop = true
                        break
                    }
                    Thread.sleep(100)
                    val k = minOf(CHUNK, left)
                    wavData.copyInto(buf, 0, wavPos, wavPos + k)
                    wavPos += k
                    k
                }
                if (n <= 0) {
                    if (n < 0) break
                    continue
                }
                var sum = 0.0
                for (i in 0 until n) sum += buf[i].toDouble() * buf[i]
                val rms = sqrt(sum / n) / 32768.0
                // -60 dBFS .. 0 dBFS -> 0 .. 1
                Live.level(((20 * log10(rms + 1e-9) + 60) / 60).toFloat().coerceIn(0f, 1f))
                audio.put(buf.copyOf(n))
            }
        }
        Live.clear()
        Live.setState(Live.State.RECORDING, "收音中…說話停頓後會顯示文字與翻譯")

        Settings.load(ctx)
        Glossary.load(ctx)
        val seg = Segmenter(Settings.pauseS, Settings.maxS)
        val finals = ArrayDeque<Segment>()
        var inflight: Pair<Future<String>, Job>? = null
        var lastPartial = 0
        var flushed = false
        var asrErrorShown = false

        fun feed(chunk: ShortArray) {
            Native.mp3Write(mp3, chunk, chunk.size)
            samples += chunk.size
            val f = FloatArray(chunk.size) { chunk[it] / 32768f }
            seg.apply(Settings.pauseS, Settings.maxS)
            for (s in seg.push(f)) {
                finals.addLast(s)
                lastPartial = 0
            }
        }

        try {
        while (true) {
            audio.poll(40, TimeUnit.MILLISECONDS)?.let { feed(it) }

            val stopping = stop
            if (stopping && !flushed) {
                flushed = true
                Live.setState(Live.State.STOPPING, "處理剩餘的語音…")
                capturing.set(false)
                runCatching { rec?.stop() }
                capture.join(2000)
                rec?.release()
                while (true) feed(audio.poll() ?: break)
                seg.flush()?.let { finals.addLast(it) }
            }

            inflight?.let { (future, job) ->
                if (!future.isDone) return@let
                inflight = null
                val res = runCatching { future.unwrap() }
                res.onFailure { e ->
                    if (!asrErrorShown) {
                        asrErrorShown = true
                        Live.error("語音辨識失敗：${e.message}")
                    }
                    if (job is Job.Final) Live.addAsr("")
                }
                res.onSuccess { raw ->
                    val text = Glossary.fix(raw)
                    when (job) {
                        is Job.Partial -> if (text.isNotEmpty() && finals.isEmpty()) Live.setPartial(text)
                        is Job.Final -> {
                            // always sent, even when empty, so the screen clears its live line
                            Live.addAsr(text)
                            if (text.isNotEmpty()) {
                                val time = Store.hms(job.startS)
                                Store.appendLine(asrFile, "[$time] $text")
                                meta.segments++
                                trQueue.put(TrJob(time, text))
                            }
                        }
                    }
                }
            }

            if (inflight == null) {
                val next = finals.removeFirstOrNull()
                if (next != null) {
                    inflight = AsrEngine.transcribe(next.pcm, asrLang) to Job.Final(next.start / RATE.toDouble())
                } else if (!stopping) {
                    // a fresh look at the utterance in progress, about once per second of new audio
                    val len = seg.currentLength()
                    if (len >= 0 && (len >= lastPartial + RATE || len < lastPartial)) {
                        lastPartial = len
                        seg.current()?.let { inflight = AsrEngine.transcribe(it, asrLang) to Job.Partial }
                    }
                }
            }

            if (stopping && flushed && inflight == null && finals.isEmpty()) break
        }
        } finally {
            // also reached when the loop dies: free the microphone and close the MP3 properly
            if (capturing.getAndSet(false)) {
                runCatching { rec?.stop() }
                rec?.release()
            }
            meta.durationS = samples / RATE.toDouble()
            Native.mp3Close(mp3)
            Store.writeMeta(dir, meta)
        }

        Live.setState(Live.State.STOPPING, "完成剩餘的翻譯…")
        trQueue.put(trEnd)
        trThread.join()
        Store.writeMeta(dir, meta)
        // nothing was said: do not leave an empty record behind
        if (meta.segments == 0 && meta.durationS < 2.0) dir.deleteRecursively()
    }

    companion object {
        const val RATE = 16_000
        const val CHUNK = 1600 // 100 ms
    }
}
