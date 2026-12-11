package cc.awaysu.livetranslator

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager

/** Keeps the recording alive (microphone foreground service) when the screen is off or the app is in the background. */
class RecordService : Service() {
    private var session: LiveSession? = null
    private var wake: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> if (session == null) {
                startForeground(1, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
                wake = (getSystemService(Context.POWER_SERVICE) as PowerManager)
                    .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "awaylt:record").apply { acquire(12 * 60 * 60 * 1000L) }
                session = LiveSession(
                    applicationContext,
                    intent.getStringExtra(EXTRA_ASR_LANG) ?: "en",
                    intent.getStringExtra(EXTRA_TR_LANG) ?: "zh",
                    // debug builds only: a WAV in files/ plays in place of the microphone (demos, screenshots)
                    wav = intent.getStringExtra(EXTRA_WAV)?.takeIf { BuildConfig.DEBUG }?.let { java.io.File(filesDir, it) },
                    onDone = {
                    session = null
                    wake?.let { if (it.isHeld) it.release() }
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                    },
                ).also { it.start() }
            }
            ACTION_STOP -> session?.stop() ?: stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun notification(): Notification {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, "錄音翻譯", NotificationManager.IMPORTANCE_LOW))
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_start)
            .setContentTitle(getString(R.string.app_name))
            .setContentText("正在收音並翻譯")
            .setContentIntent(open)
            .setOngoing(true)
            .build()
    }

    companion object {
        const val ACTION_START = "cc.awaysu.livetranslator.START"
        const val ACTION_STOP = "cc.awaysu.livetranslator.STOP"
        const val EXTRA_ASR_LANG = "asr_lang"
        const val EXTRA_TR_LANG = "tr_lang"
        const val EXTRA_WAV = "wav"
        private const val CHANNEL = "record"

        fun start(ctx: Context, asrLang: String, trLang: String, wav: String? = null) {
            ctx.startForegroundService(
                Intent(ctx, RecordService::class.java).setAction(ACTION_START)
                    .putExtra(EXTRA_ASR_LANG, asrLang).putExtra(EXTRA_TR_LANG, trLang)
                    .apply { if (wav != null) putExtra(EXTRA_WAV, wav) }
            )
        }

        fun stop(ctx: Context) {
            ctx.startService(Intent(ctx, RecordService::class.java).setAction(ACTION_STOP))
        }
    }
}
