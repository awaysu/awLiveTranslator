package cc.awaysu.livetranslator

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.os.Build
import android.os.Bundle
import android.widget.EditText
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.dialog.MaterialAlertDialogBuilder

class MainActivity : AppCompatActivity(), Live.Listener {
    private lateinit var meter: LevelMeterView
    private lateinit var btnToggle: View
    private lateinit var toggleIcon: ImageView
    private lateinit var toggleText: TextView
    private lateinit var status: TextView
    private lateinit var asrText: TextView
    private lateinit var asrPartial: TextView
    private lateinit var trText: TextView
    private lateinit var asrScroll: ScrollView
    private lateinit var trScroll: ScrollView
    private val prefs by lazy { getSharedPreferences("settings", MODE_PRIVATE) }

    private var demoWav: String? = null
    private val askMic = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { granted ->
        if (granted[Manifest.permission.RECORD_AUDIO] == true) startRecording()
        else Toast.makeText(this, "需要麥克風權限才能收音", Toast.LENGTH_LONG).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        fitSystemBars(findViewById(R.id.root))

        meter = findViewById(R.id.meter)
        btnToggle = findViewById(R.id.btnToggle)
        toggleIcon = findViewById(R.id.toggleIcon)
        toggleText = findViewById(R.id.toggleText)
        status = findViewById(R.id.status)
        asrText = findViewById(R.id.asrText)
        asrPartial = findViewById(R.id.asrPartial)
        trText = findViewById(R.id.trText)
        asrScroll = findViewById(R.id.asrScroll)
        trScroll = findViewById(R.id.trScroll)

        // only one choice each for now; the lists are where more engines / languages go later
        choices(findViewById(R.id.asrType), "Cohere Nano")
        choices(findViewById(R.id.trType), "Opus-MT")
        Settings.load(this)
        showDirection()

        // one button: starts when idle, stops while loading / recording
        btnToggle.setOnClickListener { if (Live.state == Live.State.IDLE) startRecording() else RecordService.stop(this) }
        findViewById<View>(R.id.btnMore).setOnClickListener { moreMenu(it) }
        findViewById<View>(R.id.asrCopy).setOnClickListener { copy(Live.asrText.toString()) }
        findViewById<View>(R.id.trCopy).setOnClickListener { copy(Live.trText.toString()) }

        applyTextSize(prefs.getInt(KEY_TEXT_SIZE, 18))
        arrangePanels(resources.configuration)
        // debug builds: `am start -n …/.MainActivity --es demo_wav x.wav` replays files/x.wav as the microphone
        if (BuildConfig.DEBUG) intent.getStringExtra("demo_wav")?.let { demoWav = it; startRecording() }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        arrangePanels(newConfig)
    }

    /** Stacked in portrait; side by side in landscape, where the height is too small for two boxes. */
    private fun arrangePanels(config: Configuration) {
        val wide = config.orientation == Configuration.ORIENTATION_LANDSCAPE
        val m = (4 * resources.displayMetrics.density).toInt()
        findViewById<LinearLayout>(R.id.panels).orientation = if (wide) LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
        for (id in intArrayOf(R.id.panelAsr, R.id.panelTr)) {
            findViewById<View>(id).layoutParams = LinearLayout.LayoutParams(
                if (wide) 0 else LinearLayout.LayoutParams.MATCH_PARENT,
                if (wide) LinearLayout.LayoutParams.MATCH_PARENT else 0,
                1f,
            ).apply { setMargins(m, m, m, m) }
        }
    }

    private fun choices(spinner: Spinner, vararg items: String) {
        spinner.adapter = ArrayAdapter(this, R.layout.spinner_item, items).apply { setDropDownViewResource(R.layout.spinner_drop) }
    }

    override fun onStart() {
        super.onStart()
        Live.listener = this
        onState()
        onText()
        onPartial()
        Live.takePendingError()?.let { onError(it) }
    }

    override fun onStop() {
        super.onStop()
        if (Live.listener === this) Live.listener = null
    }

    // ------------------------------------------------------------ commands

    private fun startRecording() {
        if (Live.state != Live.State.IDLE) return
        if (Models.missing(this).isNotEmpty()) {
            showModelDownload { startRecording() }
            return
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            val want = mutableListOf(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= 33) want += Manifest.permission.POST_NOTIFICATIONS
            askMic.launch(want.toTypedArray())
            return
        }
        RecordService.start(this, Settings.direction.asrLang, Settings.direction.trLang, demoWav)
    }

    /** "其他": opens upwards from the bottom toolbar. */
    private fun moreMenu(anchor: View) {
        PopupMenu(this, anchor, Gravity.END).apply {
            menu.add(0, 6, 0, R.string.direction).setIcon(R.drawable.ic_swap)
            menu.add(0, 1, 0, R.string.text_size).setIcon(R.drawable.ic_text_size)
            menu.add(0, 4, 1, R.string.segmentation).setIcon(R.drawable.ic_segment)
            menu.add(0, 5, 2, R.string.glossary).setIcon(R.drawable.ic_glossary)
            menu.add(0, 2, 3, R.string.database).setIcon(R.drawable.ic_database)
            menu.add(0, 3, 4, R.string.about).setIcon(R.drawable.ic_about)
            setForceShowIcon(true)
            setOnMenuItemClickListener {
                when (it.itemId) {
                    1 -> textSizeDialog()
                    2 -> startActivity(Intent(this@MainActivity, DatabaseActivity::class.java))
                    3 -> aboutDialog()
                    4 -> segmentationDialog()
                    5 -> glossaryDialog()
                    6 -> directionDialog()
                }
                true
            }
            show()
        }
    }

    private fun copy(text: String) {
        if (text.isBlank()) {
            Toast.makeText(this, R.string.nothing_to_copy, Toast.LENGTH_SHORT).show()
            return
        }
        getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText(getString(R.string.app_name), text))
        // Android 13+ shows its own "copied" confirmation
        if (Build.VERSION.SDK_INT < 33) Toast.makeText(this, R.string.copied, Toast.LENGTH_SHORT).show()
    }

    private fun applyTextSize(sp: Int) {
        for (v in listOf(asrText, asrPartial, trText)) v.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp.toFloat())
    }

    private fun textSizeDialog() {
        val before = prefs.getInt(KEY_TEXT_SIZE, 18)
        val pad = (20 * resources.displayMetrics.density).toInt()
        val label = TextView(this).apply {
            setTextColor(getColor(R.color.text))
            textSize = 14f
        }
        val seek = SeekBar(this).apply {
            min = MIN_SIZE
            max = MAX_SIZE
            progress = before
        }
        fun show(v: Int) {
            label.text = "文字框文字大小：$v"
            applyTextSize(v)
        }
        show(before)
        seek.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar, v: Int, fromUser: Boolean) = show(v)
            override fun onStartTrackingTouch(s: SeekBar) {}
            override fun onStopTrackingTouch(s: SeekBar) {}
        })
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad / 2, pad, 0)
            addView(label)
            addView(seek, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = pad / 2 })
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.text_size)
            .setView(box)
            .setPositiveButton("確定") { _, _ -> prefs.edit().putInt(KEY_TEXT_SIZE, seek.progress).apply() }
            .setNegativeButton("取消") { _, _ -> applyTextSize(before) }
            .setOnCancelListener { applyTextSize(before) }
            .show()
    }

    /** Pause that ends a sentence and longest continuous stretch; applies at once, also while recording. */
    private fun segmentationDialog() {
        Settings.load(this)
        val pad = (20 * resources.displayMetrics.density).toInt()
        fun label() = TextView(this).apply {
            setTextColor(getColor(R.color.text))
            textSize = 15f
        }
        fun hint(t: String) = TextView(this).apply {
            setTextColor(getColor(R.color.dim))
            textSize = 12f
            text = t
        }
        val pauseLabel = label()
        val maxLabel = label()
        // the pause in tenths of a second, the length in whole seconds
        val pause = SeekBar(this).apply {
            min = (Segmenter.MIN_PAUSE_S * 10).toInt()
            max = (Segmenter.MAX_PAUSE_S * 10).toInt()
            progress = Math.round(Settings.pauseS * 10)
        }
        val longest = SeekBar(this).apply {
            min = Segmenter.MIN_MAX_S.toInt()
            max = Segmenter.MAX_MAX_S.toInt()
            progress = Math.round(Settings.maxS)
        }
        fun show() {
            pauseLabel.text = "停頓多久算一句結束：%.1f 秒".format(pause.progress / 10f)
            maxLabel.text = "連續講話最長：%d 秒".format(longest.progress)
        }
        show()
        val listener = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar, v: Int, fromUser: Boolean) = show()
            override fun onStartTrackingTouch(s: SeekBar) {}
            override fun onStopTrackingTouch(s: SeekBar) {}
        }
        pause.setOnSeekBarChangeListener(listener)
        longest.setOnSeekBarChangeListener(listener)
        val gap = pad / 2
        fun lp(top: Int) = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = top }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, gap, pad, 0)
            addView(pauseLabel)
            addView(pause, lp(gap / 2))
            addView(hint("短：字幕出得快，但一句話容易被切成兩半；長：句子完整，但要等比較久"), lp(gap / 2))
            addView(maxLabel, lp(pad))
            addView(longest, lp(gap / 2))
            addView(hint("講者一直講不停時，最多累積這麼久就先辨識翻譯"), lp(gap / 2))
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.segmentation)
            .setView(box)
            .setPositiveButton("確定") { _, _ -> Settings.setSegmentation(this, pause.progress / 10f, longest.progress.toFloat()) }
            .setNegativeButton("取消", null)
            .setNeutralButton("預設值") { _, _ -> Settings.setSegmentation(this, Segmenter.DEFAULT_PAUSE_S, Segmenter.DEFAULT_MAX_S) }
            .show()
    }

    /** The language boxes and hints follow the direction. */
    private fun showDirection() {
        val d = Settings.direction
        fun name(lang: String) = if (lang == "zh") "中文" else "英文"
        choices(findViewById(R.id.asrLang), name(d.asrLang))
        choices(findViewById(R.id.trLang), name(d.trLang))
        asrText.hint = "按「開始翻譯」後，辨識出的${name(d.asrLang)}會顯示在這裡"
        trText.hint = "${name(d.trLang)}翻譯會顯示在這裡"
    }

    private fun directionDialog() {
        if (Live.state != Live.State.IDLE) {
            Toast.makeText(this, "請先停止翻譯再切換方向", Toast.LENGTH_SHORT).show()
            return
        }
        val all = Settings.Direction.entries
        val labels = all.map { if (it == Settings.Direction.EN_ZH) it.title + "（預設）" else it.title }.toTypedArray()
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.direction)
            .setSingleChoiceItems(labels, all.indexOf(Settings.direction)) { dlg, which ->
                Settings.setDirection(this, all[which])
                showDirection()
                dlg.dismiss()
                if (Models.missing(this).isNotEmpty()) showModelDownload { }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    /** Free-text editor for files/glossary.txt; saving applies it at once, also while recording. */
    private fun glossaryDialog() {
        val pad = (20 * resources.displayMetrics.density).toInt()
        val edit = EditText(this).apply {
            setText(Glossary.read(this@MainActivity))
            typeface = android.graphics.Typeface.MONOSPACE
            textSize = 14f
            gravity = Gravity.TOP or Gravity.START
            inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE or
                android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            setHorizontallyScrolling(false)
            minLines = 8
            maxLines = 14
            isVerticalScrollBarEnabled = true
        }
        val box = android.widget.FrameLayout(this).apply {
            setPadding(pad, pad / 4, pad, 0)
            addView(edit)
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.glossary)
            .setView(box)
            .setPositiveButton("儲存") { _, _ ->
                val n = Glossary.save(this, edit.text.toString())
                Toast.makeText(this, "術語表已套用：$n 個術語", Toast.LENGTH_SHORT).show()
            }
            .setNegativeButton("取消", null)
            .show()
    }

    private fun aboutDialog() {
        val msg = android.text.SpannableString(
            "${getString(R.string.app_name)}\n" +
                "版本：${BuildConfig.VERSION_NAME}\n" +
                "作者：Chih-Wei Su (Awaysu)\n" +
                "下載：$DOWNLOAD_URL\n" +
                "Source Code：$SOURCE_URL\n" +
                "授權：MIT © 2026 Chih-Wei Su (Awaysu)\n\n" +
                "會議即時翻譯：收音 → 語音辨識 → 翻譯，全部在手機上執行，錄音與文字不會上傳。\n\n" +
                "第三方元件：\n" +
                    "語音辨識：Cohere Transcribe 2.0 Nano（Apache-2.0）\n" +
                    "翻譯：Helsinki-NLP Opus-MT 英→中、中→英（Apache-2.0），CTranslate2（MIT）、SentencePiece（Apache-2.0）\n" +
                    "MP3：LAME（LGPL）\n" +
                    "簡繁轉換詞庫：OpenCC（Apache-2.0）\n\n" +
                    "只有第一次下載模型時需要網路。"
        )
        android.text.util.Linkify.addLinks(msg, android.text.util.Linkify.WEB_URLS)
        val dlg = MaterialAlertDialogBuilder(this)
            .setTitle(R.string.about)
            .setMessage(msg)
            .setPositiveButton("確定", null)
            .show()
        dlg.findViewById<TextView>(android.R.id.message)?.movementMethod = android.text.method.LinkMovementMethod.getInstance()
    }

    // ------------------------------------------------------------ Live.Listener

    override fun onState() {
        val s = Live.state
        val idle = s == Live.State.IDLE
        btnToggle.isEnabled = s != Live.State.STOPPING
        btnToggle.isActivated = !idle
        toggleIcon.setImageResource(if (idle) R.drawable.ic_start else R.drawable.ic_stop)
        toggleText.setText(if (idle) R.string.start else if (s == Live.State.STOPPING) R.string.stopping else R.string.stop)
        status.text = Live.message
        status.visibility = if (Live.message.isEmpty()) View.GONE else View.VISIBLE
        if (s == Live.State.IDLE) window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        else window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (s != Live.State.RECORDING) meter.setLevelNow(0f)
    }

    override fun onText() {
        sync(asrText, Live.asrText, asrScroll)
        sync(trText, Live.trText, trScroll)
    }

    override fun onPartial() {
        val atEnd = atBottom(asrScroll)
        asrPartial.text = Live.partial
        asrPartial.visibility = if (Live.partial.isEmpty()) View.GONE else View.VISIBLE
        if (atEnd) follow(asrScroll)
    }

    override fun onLevel(level: Float) = meter.setLevel(level)

    override fun onError(message: String) {
        if (isFinishing || isDestroyed) return
        MaterialAlertDialogBuilder(this).setTitle("發生錯誤").setMessage(message).setPositiveButton("確定", null).show()
    }

    /** Appends what is new (a meeting's text gets long), keeping the view at the end unless the user scrolled up. */
    private fun sync(view: TextView, text: StringBuilder, scroll: ScrollView) {
        val have = view.text.length
        val atEnd = atBottom(scroll)
        if (text.length >= have && text.startsWith(view.text)) {
            if (text.length == have) return
            view.append(text.substring(have))
        } else {
            view.text = text.toString()
        }
        if (atEnd) follow(scroll)
    }

    private fun atBottom(scroll: ScrollView): Boolean {
        val child = scroll.getChildAt(0) ?: return true
        return child.bottom - (scroll.scrollY + scroll.height) < 48 * resources.displayMetrics.density
    }

    private fun follow(scroll: ScrollView) = scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }

    companion object {
        const val DOWNLOAD_URL = "https://www.awaysu.cc/software/awaylivetranslator"
        const val SOURCE_URL = "https://github.com/awaysu/AwayLiveTranslator"
        private const val KEY_TEXT_SIZE = "text_size_sp"
        private const val MIN_SIZE = 12
        private const val MAX_SIZE = 44
    }
}
