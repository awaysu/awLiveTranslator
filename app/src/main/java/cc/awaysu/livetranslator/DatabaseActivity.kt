package cc.awaysu.livetranslator

import android.content.Intent
import android.media.MediaPlayer
import android.os.Bundle
import android.view.View
import android.view.ViewGroup
import android.widget.BaseAdapter
import android.widget.Button
import android.widget.ListView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import java.io.File

/** The database: every past recording, newest first. */
class DatabaseActivity : AppCompatActivity() {
    private var items: List<Store.Meta> = emptyList()
    private lateinit var list: ListView
    private lateinit var empty: View

    private val adapter = object : BaseAdapter() {
        override fun getCount() = items.size
        override fun getItem(position: Int) = items[position]
        override fun getItemId(position: Int) = position.toLong()
        override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
            val v = convertView ?: layoutInflater.inflate(R.layout.item_session, parent, false)
            val m = items[position]
            v.findViewById<TextView>(R.id.line1).text = m.started
            v.findViewById<TextView>(R.id.line2).text = "長度 ${Store.hms(m.durationS)}　${m.segments} 句"
            val first = Store.stripTimes(Store.readText(this@DatabaseActivity, m.id, Store.ASR)).lineSequence().firstOrNull().orEmpty()
            v.findViewById<TextView>(R.id.line3).apply {
                text = first
                visibility = if (first.isEmpty()) View.GONE else View.VISIBLE
            }
            return v
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_database)
        fitSystemBars(findViewById(R.id.root))
        findViewById<View>(R.id.back).setOnClickListener { finish() }
        list = findViewById(R.id.list)
        empty = findViewById(R.id.empty)
        list.adapter = adapter
        list.setOnItemClickListener { _, _, pos, _ ->
            startActivity(Intent(this, SessionActivity::class.java).putExtra(SessionActivity.EXTRA_ID, items[pos].id))
        }
    }

    override fun onResume() {
        super.onResume()
        items = Store.list(this)
        adapter.notifyDataSetChanged()
        empty.visibility = if (items.isEmpty()) View.VISIBLE else View.GONE
        list.visibility = if (items.isEmpty()) View.GONE else View.VISIBLE
    }
}

/** One recording: its text and translation, playback, export (MP3 / ASR text / translation) and delete. */
class SessionActivity : AppCompatActivity() {
    private lateinit var id: String
    private var player: MediaPlayer? = null
    private lateinit var play: Button
    private var exportName = Store.ASR

    private val saveAs = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
        val uri = res.data?.data ?: return@registerForActivityResult
        try {
            val src = File(Store.dir(this, id), exportName)
            contentResolver.openOutputStream(uri, "w")!!.use { out ->
                // text is exported without the BOM-less surprises: plain UTF-8, as stored
                src.inputStream().use { it.copyTo(out) }
            }
            Toast.makeText(this, "已輸出", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            MaterialAlertDialogBuilder(this).setTitle("輸出失敗").setMessage(e.message).setPositiveButton("確定", null).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_session)
        fitSystemBars(findViewById(R.id.root))
        id = intent.getStringExtra(EXTRA_ID) ?: return finish()
        val meta = Store.readMeta(Store.dir(this, id)) ?: return finish()

        findViewById<View>(R.id.back).setOnClickListener { finish() }
        findViewById<TextView>(R.id.title).text = "${meta.started}　${Store.hms(meta.durationS)}"
        findViewById<TextView>(R.id.asrText).text = Store.readText(this, id, Store.ASR).trim()
        findViewById<TextView>(R.id.trText).text = Store.readText(this, id, Store.TRANSLATION).trim()

        play = findViewById(R.id.play)
        play.isEnabled = file(Store.AUDIO).length() > 0
        play.setOnClickListener { togglePlay() }
        findViewById<View>(R.id.export).setOnClickListener { exportDialog() }
        findViewById<View>(R.id.delete).setOnClickListener {
            MaterialAlertDialogBuilder(this)
                .setTitle("刪除這筆紀錄？")
                .setMessage("錄音、辨識文字和翻譯都會刪除，無法復原。")
                .setPositiveButton("刪除") { _, _ ->
                    stopPlay()
                    Store.delete(this, id)
                    finish()
                }
                .setNegativeButton("取消", null)
                .show()
        }
    }

    private fun file(name: String) = File(Store.dir(this, id), name)

    private fun exportDialog() {
        val names = arrayOf(Store.AUDIO, Store.ASR, Store.TRANSLATION)
        val labels = arrayOf("MP3 錄音", "ASR 文字", "翻譯文字")
        MaterialAlertDialogBuilder(this)
            .setTitle("選擇要輸出的內容")
            .setItems(labels) { _, which ->
                val name = names[which]
                if (file(name).length() == 0L) {
                    Toast.makeText(this, "這筆紀錄沒有${labels[which]}", Toast.LENGTH_SHORT).show()
                    return@setItems
                }
                exportName = name
                val suggested = when (name) {
                    Store.AUDIO -> "$id.mp3"
                    Store.ASR -> "${id}_asr.txt"
                    else -> "${id}_translation.txt"
                }
                saveAs.launch(
                    Intent(Intent.ACTION_CREATE_DOCUMENT)
                        .addCategory(Intent.CATEGORY_OPENABLE)
                        .setType(if (name == Store.AUDIO) "audio/mpeg" else "text/plain")
                        .putExtra(Intent.EXTRA_TITLE, suggested)
                )
            }
            .show()
    }

    private fun togglePlay() {
        if (player != null) {
            stopPlay()
            return
        }
        try {
            player = MediaPlayer().apply {
                setDataSource(file(Store.AUDIO).absolutePath)
                setOnCompletionListener { stopPlay() }
                prepare()
                start()
            }
            play.text = "停止播放"
        } catch (e: Exception) {
            stopPlay()
            Toast.makeText(this, "無法播放：${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun stopPlay() {
        player?.runCatching { release() }
        player = null
        play.text = "播放錄音"
    }

    override fun onStop() {
        super.onStop()
        stopPlay()
    }

    companion object {
        const val EXTRA_ID = "id"
    }
}
