package cc.awaysu.livetranslator

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

/** Stepped volume meter: a staircase of bars that light up from left to right. */
class LevelMeterView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val off = ctx.getColor(R.color.meter_off)
    private val on = ctx.getColor(R.color.meter_on)
    private val hot = ctx.getColor(R.color.meter_hot)
    private var shown = 0f

    /** 0 (silence, -60 dBFS) .. 1 (full scale). Rises at once, falls back gradually. */
    fun setLevel(level: Float) {
        val v = if (level >= shown) level else maxOf(level, shown - 0.08f)
        if (v != shown) {
            shown = v
            invalidate()
        }
    }

    fun setLevelNow(level: Float) {
        shown = level
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val gap = width * 0.035f
        val barW = (width - gap * (BARS - 1)) / BARS
        val lit = (shown * BARS + 0.5f).toInt()
        val r = barW * 0.25f
        for (i in 0 until BARS) {
            val h = height * (0.22f + 0.78f * (i + 1) / BARS)
            val x = i * (barW + gap)
            paint.color = when {
                i >= lit -> off
                i >= BARS - 2 -> hot
                else -> on
            }
            canvas.drawRoundRect(x, height - h, x + barW, height.toFloat(), r, r, paint)
        }
    }

    companion object {
        private const val BARS = 10
    }
}
