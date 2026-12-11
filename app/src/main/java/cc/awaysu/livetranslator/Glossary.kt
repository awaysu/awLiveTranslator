package cc.awaysu.livetranslator

import android.content.Context
import java.io.File

/**
 * 術語表 (files/glossary.txt): names and abbreviations recognition and translation get wrong
 * on their own. One entry per line, same format as the desktop app:
 *
 *     正確寫法 = 翻譯 | 聽錯的寫法, 另一個
 *     Contoso = 康托索 | Kontoso, Contozo
 *     Nexa | Neo          (no translation: only corrects the transcript)
 *     # comment
 *
 * Mishearings are rewritten to the term in the transcript (whole words, any case). Opus-MT
 * cannot be told how to translate a word, so a term with a translation is swapped for a code
 * (ZZA, ZZB, …) that Opus-MT carries through untouched, and the code is replaced by the
 * glossary's translation afterwards. When Opus-MT drops a code, the sentence is tried again
 * with codes in brackets ([1], [2], …), which survive in other sentences. Translating Chinese
 * to English uses the entries the other way round (翻譯 -> 正確寫法).
 */
object Glossary {
    class Entry(val term: String, val translation: String, val wrong: List<String>)

    private const val FILE = "glossary.txt"
    private const val MAX_CODES = 12

    @Volatile var entries: List<Entry> = emptyList()
        private set
    private var loaded = false

    val TEMPLATE = """
        # 術語表：一行一個
        # 正確寫法 = 翻譯 | 常被聽錯的寫法, 另一個寫法
        #  - 聽錯的寫法會在辨識文字中自動改成正確寫法（整個字比對，不分大小寫）
        #  - 有填翻譯的術語，翻成中文時一定照這個翻；翻譯填一樣的字 = 保留原文
        #  - 翻譯和聽錯寫法都可以省略；# 開頭是註解
        # 例：
        # PVT = 量產驗證 (PVT) | PBT
        # PO = 採購單
        # firmware = 韌體
        # Contoso = Contoso | Kontoso, Contozo
    """.trimIndent() + "\n"

    private fun file(ctx: Context) = File(ctx.filesDir, FILE)

    fun read(ctx: Context): String = file(ctx).takeIf { it.exists() }?.readText() ?: TEMPLATE

    @Synchronized
    fun load(ctx: Context) {
        if (loaded) return
        entries = parse(read(ctx))
        loaded = true
    }

    /** Saves the text and starts using it at once (also in a running recording); returns the entry count. */
    @Synchronized
    fun save(ctx: Context, text: String): Int {
        file(ctx).writeText(text)
        entries = parse(text)
        loaded = true
        return entries.size
    }

    /** Uses [text] without saving it (self-test). */
    fun use(text: String) {
        entries = parse(text)
        loaded = true
    }

    fun parse(text: String): List<Entry> = text.lineSequence().mapNotNull { raw ->
        val line = raw.trim().trimStart('\uFEFF')
        if (line.isEmpty() || line.startsWith("#")) return@mapNotNull null
        val left = line.substringBefore('|')
        val wrong = if ('|' in line) line.substringAfter('|') else ""
        val term = left.substringBefore('=').trim()
        val tr = if ('=' in left) left.substringAfter('=').trim() else ""
        if (term.isEmpty()) return@mapNotNull null
        Entry(term, tr, wrong.split(',', '，').map { it.trim() }.filter { it.isNotEmpty() && !it.equals(term, true) })
    }.toList()

    private fun isWord(c: Char) = c.isLetterOrDigit()

    /** Index ranges where [needle] occurs in [hay] as a whole word, ignoring case. */
    private fun findWords(hay: String, needle: String): List<IntRange> {
        if (needle.isEmpty()) return emptyList()
        val cjk = needle.any { it.code >= 0x2e80 }
        val out = ArrayList<IntRange>()
        var from = 0
        while (true) {
            val i = hay.indexOf(needle, from, ignoreCase = true)
            if (i < 0) break
            val end = i + needle.length
            val ok = cjk || ((i == 0 || !isWord(hay[i - 1])) && (end == hay.length || !isWord(hay[end])))
            if (ok) {
                out += i until end
                from = end
            } else {
                from = i + 1
            }
        }
        return out
    }

    private fun replaceWords(text: String, needle: String, with: String): String {
        val hits = findWords(text, needle)
        if (hits.isEmpty()) return text
        val sb = StringBuilder()
        var last = 0
        for (r in hits) {
            sb.append(text, last, r.first).append(with)
            last = r.last + 1
        }
        return sb.append(text, last, text.length).toString()
    }

    /** Rewrites known mishearings in a transcript to the proper term. */
    fun fix(text: String): String {
        var out = text
        for (e in entries) for (w in e.wrong) out = replaceWords(out, w, e.term)
        return out
    }

    /**
     * Swaps the terms with a translation for codes Opus-MT leaves alone; the map gives each
     * code's translation for [restore]. Longer terms first, so "root cause analysis" wins over
     * "root cause".
     */
    fun protect(text: String, brackets: Boolean = false, reverse: Boolean = false): Pair<String, Map<String, String>> {
        var out = text
        val codes = LinkedHashMap<String, String>()
        // Chinese -> English reads the entries backwards: "PO = 採購單" turns 採購單 into PO
        val pairs = entries.filter { it.translation.isNotEmpty() }
            .map { if (reverse) it.translation to it.term else it.term to it.translation }
            .filter { !reverse || it.first != it.second }
            .sortedByDescending { it.first.length }
        for ((from, to) in pairs) {
            if (codes.size >= MAX_CODES) break
            if (findWords(out, from).isEmpty()) continue
            val code = if (brackets) "[${codes.size + 1}]" else "ZZ" + ('A' + codes.size)
            out = replaceWords(out, from, code)
            codes[code] = to
        }
        return out to codes
    }

    /** How many of the codes came through the translation. */
    fun kept(text: String, codes: Map<String, String>) = codes.keys.count { text.contains(it, ignoreCase = true) }

    fun restore(text: String, codes: Map<String, String>): String {
        var out = text
        for ((code, tr) in codes) out = out.replace(code, tr, ignoreCase = true)
        return out
    }
}
