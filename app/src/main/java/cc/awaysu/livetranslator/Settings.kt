package cc.awaysu.livetranslator

import android.content.Context

/**
 * Settings kept in SharedPreferences: translation direction and segmentation ("斷句設定").
 * The running recording reads the segmentation for every block of audio, so a change made
 * while recording takes effect at once.
 */
object Settings {
    private const val FILE = "settings"
    private const val KEY_PAUSE = "vad_pause_s"
    private const val KEY_MAX = "vad_max_s"
    private const val KEY_DIRECTION = "direction"

    /** Translation direction: what is spoken and what it is translated into. */
    enum class Direction(val key: String, val asrLang: String, val trLang: String, val title: String) {
        EN_ZH("en-zh", "en", "zh", "英文 → 中文"),
        ZH_EN("zh-en", "zh", "en", "中文 → 英文"),
    }

    @Volatile var direction = Direction.EN_ZH
        private set

    /** Silence (seconds) that ends a sentence. */
    @Volatile var pauseS = Segmenter.DEFAULT_PAUSE_S
        private set

    /** Longest stretch of continuous talk (seconds) before a sentence is cut anyway. */
    @Volatile var maxS = Segmenter.DEFAULT_MAX_S
        private set

    fun load(ctx: Context) {
        val p = ctx.getSharedPreferences(FILE, Context.MODE_PRIVATE)
        pauseS = p.getFloat(KEY_PAUSE, Segmenter.DEFAULT_PAUSE_S).coerceIn(Segmenter.MIN_PAUSE_S, Segmenter.MAX_PAUSE_S)
        maxS = p.getFloat(KEY_MAX, Segmenter.DEFAULT_MAX_S).coerceIn(Segmenter.MIN_MAX_S, Segmenter.MAX_MAX_S)
        direction = Direction.entries.firstOrNull { it.key == p.getString(KEY_DIRECTION, null) } ?: Direction.EN_ZH
    }

    fun setDirection(ctx: Context, d: Direction) {
        direction = d
        ctx.getSharedPreferences(FILE, Context.MODE_PRIVATE).edit().putString(KEY_DIRECTION, d.key).apply()
    }

    fun setSegmentation(ctx: Context, pause: Float, max: Float) {
        pauseS = pause.coerceIn(Segmenter.MIN_PAUSE_S, Segmenter.MAX_PAUSE_S)
        maxS = max.coerceIn(Segmenter.MIN_MAX_S, Segmenter.MAX_MAX_S)
        ctx.getSharedPreferences(FILE, Context.MODE_PRIVATE).edit().putFloat(KEY_PAUSE, pauseS).putFloat(KEY_MAX, maxS).apply()
    }
}
