/* zhconv.c -- Simplified -> Traditional (Taiwan) Chinese conversion of transcripts.
 *
 * The models write Mandarin in Simplified characters.  This is a longest-match rewrite over
 * the OpenCC s2tw table exported by tools/export_s2t.py (data/zh_s2tw.txt, one
 * "simplified<TAB>traditional" pair per line, sorted by bytes).  Phrases win over single
 * characters, which is what picks 頭髮 / 發現 / 皇后 / 以後 correctly.
 *
 * It also works incrementally for token streaming: with final = 0 the converter stops in
 * front of a tail that could still grow into a longer phrase and reports how much it used. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "asr.h"

typedef struct { const char *k, *v; uint16_t kl, vl; } zh_ent;
static zh_ent *ents; static int n_ents; static int max_kl;

static int cmp_key(const char *a, size_t al, const char *b, size_t bl)
{
    int c = memcmp(a, b, al < bl ? al : bl);
    return c ? c : al < bl ? -1 : al > bl;
}
/* index of the first entry whose key is >= (s, n) */
static int lower_bound(const char *s, size_t n)
{
    int lo = 0, hi = n_ents;
    while (lo < hi) { int mid = (lo + hi) / 2; if (cmp_key(ents[mid].k, ents[mid].kl, s, n) < 0) lo = mid + 1; else hi = mid; }
    return lo;
}

static int load_file(const char *path)
{
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *d = malloc(sz + 1); if (fread(d, 1, sz, f) != (size_t)sz) { fclose(f); free(d); return 0; }
    fclose(f); d[sz] = 0;
    int cap = 0;
    for (long i = 0; i < sz; i++) if (d[i] == '\n') cap++;
    ents = malloc((cap + 1) * sizeof *ents); n_ents = 0; max_kl = 0;
    for (char *p = d; p < d + sz; ) {
        char *nl = memchr(p, '\n', d + sz - p); if (!nl) nl = d + sz;
        char *tab = memchr(p, '\t', nl - p);
        if (tab && tab > p && nl > tab + 1) {
            zh_ent *e = &ents[n_ents];
            e->k = p; e->kl = (uint16_t)(tab - p); e->v = tab + 1; e->vl = (uint16_t)(nl - tab - 1);
            if (e->vl && e->v[e->vl - 1] == '\r') e->vl--;
            /* the file is written sorted; anything out of order would break the search, so drop it */
            if (!n_ents || cmp_key(ents[n_ents - 1].k, ents[n_ents - 1].kl, e->k, e->kl) < 0) { if (e->kl > max_kl) max_kl = e->kl; n_ents++; }
        }
        p = nl + 1;
    }
    return n_ents;
}

/* AwayMeetingTranslator: load the table from an explicit path */
int zh_s2t_load_file(const char *path) { if (n_ents) return n_ents; return load_file(path); }

int zh_s2t_load(void)
{
    if (n_ents) return n_ents;
    if (load_file("data/zh_s2tw.txt")) return n_ents;
    return n_ents;
}

static int u8len(unsigned char c) { return c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1; }

size_t zh_s2t(const char *in, size_t n, int final, char *out, size_t cap, size_t *olen_io)
{
    size_t i = 0, o = *olen_io;
    while (i < n) {
        size_t rem = n - i; int cl = u8len((unsigned char)in[i]);
        if ((size_t)cl > rem) { if (!final) break; cl = (int)rem; }
        const char *v = in + i; size_t vl = cl, used = cl;
        if (cl >= 3 && n_ents) {                     /* only CJK text is in the table */
            if (!final) {                            /* could what is left still become a longer phrase? */
                int lb = lower_bound(in + i, rem);
                if (lb < n_ents && ents[lb].kl > rem && !memcmp(ents[lb].k, in + i, rem)) break;
            }
            size_t L = rem < (size_t)max_kl ? rem : (size_t)max_kl;
            while (L >= (size_t)cl) {                /* longest key that is a prefix of the rest */
                if (L == rem || ((unsigned char)in[i + L] & 0xC0) != 0x80) {       /* ends on a character boundary */
                    int lb = lower_bound(in + i, L);
                    if (lb < n_ents && ents[lb].kl == L && !memcmp(ents[lb].k, in + i, L)) { v = ents[lb].v; vl = ents[lb].vl; used = L; break; }
                }
                L--;
            }
        }
        if (o + vl + 1 >= cap) break;
        memcpy(out + o, v, vl); o += vl; i += used;
    }
    out[o] = 0; *olen_io = o;
    return i;
}

/* whole-string convenience: returns a malloc'd converted copy */
char *zh_s2t_dup(const char *s)
{
    size_t n = strlen(s), cap = n * 2 + 64, o = 0;
    char *out = malloc(cap);
    zh_s2t(s, n, 1, out, cap, &o);
    return out;
}

/* does the caller's language string ask for Traditional output (zh-TW, zh-Hant, zh_HK, ...) */
int zh_wants_hant(const char *raw)
{
    char t[32]; size_t i = 0;
    for (; raw[i] && i < 31; i++) t[i] = (char)(raw[i] >= 'A' && raw[i] <= 'Z' ? raw[i] + 32 : raw[i]);
    t[i] = 0;
    return strstr(t, "hant") || strstr(t, "-tw") || strstr(t, "_tw") || strstr(t, "-hk") || strstr(t, "_hk") || strstr(t, "-mo") || strstr(t, "trad");
}
