package cc.awaysu.livetranslator

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Energy-based voice activity detection that cuts a 16 kHz stream into utterances
 * (port of AwayMeetingTranslator's vad.rs).
 *
 * The Cohere model takes one utterance at a time (best below ~25 s), so the stream is cut
 * at pauses; an utterance that runs too long is cut at its quietest recent point.
 */
class Segment(val start: Long, val pcm: FloatArray)

class Segmenter(pauseS: Float = DEFAULT_PAUSE_S, maxS: Float = DEFAULT_MAX_S) {
    companion object {
        const val RATE = 16_000
        const val FRAME = 320 // 20 ms
        private const val PREROLL_FRAMES = 15 // 300 ms kept in front of detected speech
        private const val START_FRAMES = 3 // 60 ms of speech opens a segment
        private const val SHORT_EXTRA_FRAMES = 15 // a short segment waits 300 ms longer, so single words are not split off
        private const val SHORT_SPEECH_FRAMES = 100 // "short" = under 2 s of speech
        private const val KEEP_TAIL_FRAMES = 10 // silence kept at the end of a segment
        private const val EAGER_FROM_FRAMES = 200 // from 4 s on, an utterance ends at ever shorter pauses...
        private const val EAGER_FULL_FRAMES = 450 // ...until, at 9 s, a breath is enough
        private const val BREATH_FRAMES = 12 // 240 ms
        const val MIN_SPEECH_FRAMES = 13 // segments with less speech are dropped (clicks, coughs)
        const val DEFAULT_PAUSE_S = 0.7f
        const val DEFAULT_MAX_S = 20.0f
        const val MIN_PAUSE_S = 0.3f
        const val MAX_PAUSE_S = 3.0f
        const val MIN_MAX_S = 5f
        const val MAX_MAX_S = 30f
    }

    private var rem = FloatArray(0)
    private val preroll = ArrayDeque<FloatArray>()
    private var noise = 0.003f
    private var runSpeech = 0
    private var inSeg = false
    private var seg = FloatBuf()
    private var segStart = 0L
    private val segEnergy = ArrayList<Float>()
    private var silenceRun = 0
    private var speechFrames = 0
    private var consumed = 0L
    private var endFrames = 0
    private var maxSeg = 0

    init {
        apply(pauseS, maxS)
    }

    /** Takes over the user's settings; cheap, called for every block so a change works at once. */
    fun apply(pauseS: Float, maxS: Float) {
        endFrames = max((pauseS.coerceIn(MIN_PAUSE_S, MAX_PAUSE_S) * 50).toInt(), KEEP_TAIL_FRAMES + 1)
        maxSeg = (maxS.coerceIn(MIN_MAX_S, MAX_MAX_S) * RATE).toInt()
    }

    /** Speech is whatever stands clearly above the background level. */
    private fun threshold() = (noise * 3.5f).coerceIn(0.0006f, 0.05f)

    /** Drop quickly to any quieter frame, creep up slowly otherwise. */
    private fun trackNoise(rms: Float) {
        noise = if (rms < noise) noise * 0.7f + rms * 0.3f else min(noise * (if (inSeg) 1.0005f else 1.003f), 0.02f)
    }

    /** Samples of the utterance currently being spoken (for live partial results). */
    fun current(): FloatArray? = if (inSeg && speechFrames >= MIN_SPEECH_FRAMES) seg.toArray() else null
    fun currentLength(): Int = if (inSeg && speechFrames >= MIN_SPEECH_FRAMES) seg.size else -1
    fun currentStart(): Long = segStart

    /** Feed audio; returns the utterances that ended inside it. */
    fun push(samples: FloatArray, n: Int = samples.size): List<Segment> {
        val done = ArrayList<Segment>()
        val all = FloatArray(rem.size + n)
        rem.copyInto(all)
        samples.copyInto(all, rem.size, 0, n)
        var off = 0
        while (all.size - off >= FRAME) {
            frame(all.copyOfRange(off, off + FRAME), done)
            off += FRAME
        }
        rem = all.copyOfRange(off, all.size)
        return done
    }

    private fun rms(f: FloatArray): Float {
        var s = 0f
        for (v in f) s += v * v
        return sqrt(s / f.size)
    }

    private fun frame(frame: FloatArray, done: MutableList<Segment>) {
        val rms = rms(frame)
        trackNoise(rms)
        val speech = rms > threshold()
        val framePos = consumed
        consumed += FRAME

        if (!inSeg) {
            runSpeech = if (speech) runSpeech + 1 else 0
            preroll.addLast(frame)
            if (preroll.size > PREROLL_FRAMES) preroll.removeFirst()
            if (runSpeech >= START_FRAMES) {
                inSeg = true
                segStart = framePos + FRAME - preroll.size.toLong() * FRAME
                seg = FloatBuf()
                segEnergy.clear()
                for (f in preroll) {
                    segEnergy.add(rms(f))
                    seg.add(f)
                }
                preroll.clear()
                speechFrames = runSpeech
                silenceRun = 0
                runSpeech = 0
            }
            return
        }

        seg.add(frame)
        segEnergy.add(rms)
        if (speech) {
            speechFrames++
            silenceRun = 0
        } else {
            silenceRun++
        }

        // The longer an utterance already is, the shorter the pause that ends it: in
        // continuous talk people only take a breath between sentences, and waiting for a
        // full pause would hold the text (and its translation) back for many seconds.
        val len = segEnergy.size
        val endAfter = when {
            speechFrames < SHORT_SPEECH_FRAMES -> endFrames + SHORT_EXTRA_FRAMES
            len > EAGER_FROM_FRAMES -> {
                val t = min((len - EAGER_FROM_FRAMES).toFloat() / (EAGER_FULL_FRAMES - EAGER_FROM_FRAMES), 1f)
                val floor = min(BREATH_FRAMES, endFrames)
                endFrames - ((endFrames - floor) * t).toInt()
            }
            else -> endFrames
        }
        if (silenceRun >= endAfter) {
            val cut = silenceRun - KEEP_TAIL_FRAMES
            seg.truncate(seg.size - cut * FRAME)
            finish(done)
            return
        }

        if (seg.size >= maxSeg) {
            // cut at the quietest stretch (5-frame average) of the last 40% of the utterance
            val nf = segEnergy.size
            val first = max(max(nf - maxSeg * 2 / 5 / FRAME, 0), MIN_SPEECH_FRAMES)
            var best = nf - 1
            var bestE = Float.MAX_VALUE
            for (i in first until max(nf - 5, 0)) {
                var e = 0f
                for (k in i until i + 5) e += segEnergy[k]
                if (e < bestE) {
                    bestE = e
                    best = i + 2
                }
            }
            val cut = min(best * FRAME, seg.size)
            val all = seg.toArray()
            val head = all.copyOfRange(0, cut)
            val tail = all.copyOfRange(cut, all.size)
            val tailE = ArrayList(segEnergy.subList(min(best, nf), nf))
            done.add(Segment(segStart, head))
            val thr = threshold()
            seg = FloatBuf().also { it.add(tail) }
            segStart += head.size
            speechFrames = tailE.count { it > thr }
            segEnergy.clear()
            segEnergy.addAll(tailE)
        }
    }

    private fun finish(done: MutableList<Segment>) {
        if (speechFrames >= MIN_SPEECH_FRAMES) done.add(Segment(segStart, seg.toArray()))
        seg = FloatBuf()
        inSeg = false
        segEnergy.clear()
        speechFrames = 0
        silenceRun = 0
        runSpeech = 0
        preroll.clear()
    }

    /** The stream ended: close the open utterance. */
    fun flush(): Segment? {
        if (!inSeg) return null
        val done = ArrayList<Segment>()
        finish(done)
        return done.lastOrNull()
    }
}

/** Growable float array. */
class FloatBuf {
    private var a = FloatArray(16000)
    var size = 0
        private set

    fun add(f: FloatArray) {
        if (size + f.size > a.size) a = a.copyOf(max(a.size * 2, size + f.size))
        f.copyInto(a, size)
        size += f.size
    }

    fun truncate(n: Int) {
        size = n.coerceIn(0, size)
    }

    fun toArray(): FloatArray = a.copyOf(size)
}
