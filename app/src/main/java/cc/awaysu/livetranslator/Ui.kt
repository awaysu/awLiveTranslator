package cc.awaysu.livetranslator

import android.app.Activity
import android.view.View
import android.view.WindowManager
import android.widget.ProgressBar
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import kotlin.concurrent.thread

/** Keep the content clear of the status bar, navigation bar and cut-outs (edge-to-edge is forced on Android 15+). */
fun Activity.fitSystemBars(root: View) {
    ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
        val b = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
        v.setPadding(b.left, b.top, b.right, b.bottom)
        insets
    }
    window.decorView.setBackgroundColor(getColor(R.color.bar))
}

fun mb(bytes: Long) = "%.0f MB".format(bytes / 1048576.0)

/**
 * Explains which models are missing and downloads them. [onReady] runs once everything
 * is installed.
 */
fun Activity.showModelDownload(onReady: () -> Unit) {
    val missing = Models.missing(this)
    if (missing.isEmpty()) {
        onReady()
        return
    }
    val need = missing.sumOf { Models.remaining(this, it) }
    val pad = (20 * resources.displayMetrics.density).toInt()
    val text = TextView(this).apply {
        textSize = 14f
        setTextColor(getColor(R.color.text))
        text = buildString {
            append("第一次使用需要下載模型（之後可離線使用）：\n\n")
            for (m in missing) append("• ${m.title}　${mb(m.totalSize)}\n")
            append("\n共需下載約 ${mb(need)}，建議使用 Wi-Fi。")
        }
    }
    val bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
        max = 1000
        visibility = View.GONE
    }
    val box = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(pad, pad / 2, pad, 0)
        addView(text)
        addView(bar, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = pad / 2 })
    }
    var running = false
    var cancelled = false
    val dlg = MaterialAlertDialogBuilder(this)
        .setTitle("模型下載")
        .setView(box)
        .setCancelable(false)
        .setPositiveButton("下載", null)
        .setNegativeButton("取消", null)
        .create()
    dlg.setOnShowListener {
        val ok = dlg.getButton(AlertDialog.BUTTON_POSITIVE)
        dlg.getButton(AlertDialog.BUTTON_NEGATIVE).setOnClickListener {
            cancelled = true
            if (!running) dlg.dismiss()
        }
        ok.setOnClickListener {
            if (running) return@setOnClickListener
            running = true
            cancelled = false
            ok.isEnabled = false
            bar.visibility = View.VISIBLE
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            thread(name = "model-download") {
                var failure: String? = null
                try {
                    for (m in Models.missing(this)) {
                        Models.download(this, m, { !cancelled }) { done, total ->
                            runOnUiThread {
                                bar.progress = (done * 1000 / total).toInt()
                                text.text = "正在下載 ${m.title}\n${mb(done)} / ${mb(total)}"
                            }
                        }
                    }
                } catch (e: Models.Cancelled) {
                    failure = ""
                } catch (e: Throwable) {
                    failure = e.message ?: e.toString()
                }
                runOnUiThread {
                    running = false
                    if (Live.state == Live.State.IDLE) window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    when {
                        failure == null -> {
                            if (dlg.isShowing) dlg.dismiss()
                            if (!isFinishing && !isDestroyed) onReady()
                        }
                        failure!!.isEmpty() -> if (dlg.isShowing) dlg.dismiss()
                        else -> {
                            // what was fetched so far is kept: pressing again resumes
                            text.text = "下載失敗：$failure\n\n已下載的部分會保留，可按「重試」繼續。"
                            ok.text = "重試"
                            ok.isEnabled = true
                        }
                    }
                }
            }
        }
    }
    dlg.show()
}
