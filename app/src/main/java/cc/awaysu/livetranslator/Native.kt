package cc.awaysu.livetranslator

/** JNI entry points of libawaylt.so (src/main/cpp/jni.c). Text crosses as UTF-8 bytes. */
object Native {
    init {
        System.loadLibrary("awaylt")
    }

    // Cohere ASR engine. All asr* calls must come from one thread (see AsrEngine).
    @JvmStatic external fun asrInit(s2tPath: String): Int
    @JvmStatic external fun asrLoad(dir: String): Long
    @JvmStatic external fun asrTranscribe(handle: Long, pcm: FloatArray, n: Int, lang: String, hant: Boolean): ByteArray
    @JvmStatic external fun s2t(text: ByteArray): ByteArray

    // Opus-MT (CTranslate2)
    @JvmStatic external fun mtLoad(dir: String, threads: Int): Long
    @JvmStatic external fun mtTranslate(handle: Long, text: ByteArray): ByteArray
    @JvmStatic external fun mtFree(handle: Long)

    // MP3 (LAME), mono
    @JvmStatic external fun mp3Open(path: String, sampleRate: Int, kbps: Int): Long
    @JvmStatic external fun mp3Write(handle: Long, pcm: ShortArray, n: Int): Int
    @JvmStatic external fun mp3Close(handle: Long)
}
