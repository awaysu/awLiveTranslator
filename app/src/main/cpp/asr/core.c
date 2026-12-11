/* core.c -- weight loading, threading/blocking around the asm kernels, audio I/O */
#include <stdio.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include "asr.h"

int asr_debug = 0;

/* AwayMeetingTranslator: inside the GUI process a fatal error must not exit().
   asr_ffi.c arms asr_die_jmp around every call; die() then unwinds back to it. */
#include <setjmp.h>
__thread jmp_buf *asr_die_jmp = NULL;
char asr_die_msg[512] = "";
void die(const char *fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    vsnprintf(asr_die_msg, sizeof asr_die_msg, fmt, ap);
    va_end(ap);
    if (asr_die_jmp) longjmp(*asr_die_jmp, 1);
    fprintf(stderr, "fatal: %s\n", asr_die_msg);
    exit(1);
}

double now_s(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void *amalloc(size_t bytes)
{
    size_t sz = (bytes + 127) & ~(size_t)63;
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) || !p) die("out of memory (%zu bytes)", bytes);
    memset((char *)p + sz - 64, 0, 64);
    return p;
}
void afree(void *p) { free(p); }
float *falloc(size_t n)
{
    size_t bytes = ((n + 15) & ~(size_t)15) * sizeof(float);
    float *p = amalloc(bytes);
    memset(p, 0, bytes);
    return p;
}

/* ============================ safetensors ============================ */
typedef struct { char *name; char dtype[8]; int ndim; int64_t shape[6]; uint64_t off, end; } st_entry;
struct st_file { int fd; const uint8_t *base; uint64_t size, data_off; st_entry *e; int n; };

static const char *skip_ws(const char *p) { while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') p++; return p; }

st_file *st_open(const char *path)
{
    st_file *f = calloc(1, sizeof *f);
    f->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (f->fd < 0) die("cannot open %s", path);
    struct stat sb; if (fstat(f->fd, &sb)) die("cannot stat %s", path);
    f->size = (uint64_t)sb.st_size;
    if (f->size < 16) die("%s is too small", path);
    /* Warm the page cache with plain sequential reads first: about 4 s for the 0.9 GB Nano model
       from cold storage on a Pixel 10, 0.4 s when cached. Leaving it to mmap page faults took
       40-50 s on the same phone when memory was tight. */
    {
        size_t bs = 4u << 20; char *tmp = malloc(bs);
        if (tmp) {
            posix_fadvise(f->fd, 0, 0, POSIX_FADV_SEQUENTIAL);
            while (read(f->fd, tmp, bs) > 0) {}
            free(tmp);
        }
    }
    /* MAP_POPULATE reads the whole file in now, sequentially (storage speed). Faulting it in
       page by page from the worker threads instead took 40 s on a phone with a cold cache. */
    void *mp = mmap(NULL, f->size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, f->fd, 0);
    if (mp == MAP_FAILED) mp = mmap(NULL, f->size, PROT_READ, MAP_PRIVATE, f->fd, 0);
    if (mp == MAP_FAILED) die("cannot map %s", path);
    madvise(mp, f->size, MADV_WILLNEED);
    f->base = mp;
    uint64_t hlen; memcpy(&hlen, f->base, 8);
    if (hlen > f->size - 8) die("bad safetensors header length (file incomplete?)");
    f->data_off = 8 + hlen;
    char *h = malloc(hlen + 1); memcpy(h, f->base + 8, hlen); h[hlen] = 0;
    int cap = 4096; f->e = malloc(cap * sizeof(st_entry));
    const char *p = skip_ws(h);
    if (*p != '{') die("bad safetensors header");
    p++;
    for (;;) {
        p = skip_ws(p);
        if (*p == ',') { p++; continue; }
        if (*p == '}' || !*p) break;
        if (*p != '"') die("bad safetensors header (key)");
        const char *ks = ++p; while (*p != '"') p++;
        size_t kl = p - ks; p++;
        p = skip_ws(p); if (*p != ':') die("bad header (colon)"); p = skip_ws(p + 1);
        if (*p != '{') die("bad header (value)");
        const char *vs = p; int depth = 0;
        do { if (*p == '{') depth++; else if (*p == '}') depth--; p++; } while (depth > 0);
        size_t vl = p - vs;
        if (kl == 12 && !memcmp(ks, "__metadata__", 12)) continue;
        if (f->n == cap) { cap *= 2; f->e = realloc(f->e, cap * sizeof(st_entry)); }
        st_entry *e = &f->e[f->n++]; memset(e, 0, sizeof *e);
        e->name = malloc(kl + 1); memcpy(e->name, ks, kl); e->name[kl] = 0;
        char *v = malloc(vl + 1); memcpy(v, vs, vl); v[vl] = 0;
        char *q = strstr(v, "\"dtype\""); if (!q) die("no dtype for %s", e->name);
        q = strchr(q + 7, '"') + 1; int i = 0; while (*q != '"' && i < 7) e->dtype[i++] = *q++;
        q = strstr(v, "\"shape\""); q = strchr(q, '[') + 1;
        while (*q != ']') { if (*q >= '0' && *q <= '9') e->shape[e->ndim++] = strtoll(q, &q, 10); else q++; }
        q = strstr(v, "\"data_offsets\""); q = strchr(q, '[') + 1;
        e->off = strtoull(q, &q, 10); q = strchr(q, ',') + 1; e->end = strtoull(q, &q, 10);
        free(v);
    }
    free(h);
    return f;
}

void st_close(st_file *f)
{
    if (!f) return;
    /* Android port: the mapping is left in place -- the big weight matrices point straight
       into it (see st_get_w), so they are file-backed pages instead of 0.9 GB of heap. */
    close(f->fd);
    for (int i = 0; i < f->n; i++) free(f->e[i].name);
    free(f->e); free(f);
}

#define CVT_CH ((size_t)1 << 18)
typedef struct { float *dst; const uint16_t *src; size_t n8; int bf; } cvt_ctx;
static void cvt_body(long long c0, long long c1, int tid, void *vc)
{
    cvt_ctx *c = vc; (void)tid;
    for (long long k = c0; k < c1; k++) {
        size_t a = (size_t)k * CVT_CH, b = a + CVT_CH; if (b > c->n8) b = c->n8;
        if (c->bf) asm_bf16_to_f32(c->dst + a, c->src + a, b - a); else asm_f16_to_f32(c->dst + a, c->src + a, b - a);
    }
}

float *st_get(st_file *f, const char *name, int64_t *shape, int *ndim)
{
    st_entry *e = NULL;
    for (int i = 0; i < f->n; i++) if (!strcmp(f->e[i].name, name)) { e = &f->e[i]; break; }
    if (!e) die("tensor not found: %s", name);
    size_t n = 1; for (int i = 0; i < e->ndim; i++) n *= (size_t)e->shape[i];
    if (shape) for (int i = 0; i < e->ndim; i++) shape[i] = e->shape[i];
    if (ndim) *ndim = e->ndim;
    float *dst = falloc(n);
    if (f->data_off + e->end > f->size) die("%s lies outside the file (download incomplete?)", name);
    const uint8_t *src = f->base + f->data_off + e->off;
    if (!strcmp(e->dtype, "F32")) { memcpy(dst, src, n * 4); return dst; }
    int bf = !strcmp(e->dtype, "BF16");
    if (!bf && strcmp(e->dtype, "F16")) die("unsupported dtype %s for %s", e->dtype, name);
    const uint16_t *s16 = (const uint16_t *)src;
    size_t n8 = n & ~(size_t)7;
    cvt_ctx cc = { dst, s16, n8, bf };
    par_for((long long)((n8 + CVT_CH - 1) / CVT_CH), 1, cvt_body, &cc);
    if (n8 < n) {
        uint16_t t16[8] = {0}; float t32[8];
        memcpy(t16, s16 + n8, (n - n8) * 2);
        if (bf) asm_bf16_to_f32(t32, t16, 8); else asm_f16_to_f32(t32, t16, 8);
        memcpy(dst + n8, t32, (n - n8) * 4);
    }
    return dst;
}

/* weight matrix in its native storage type (no conversion, just an aligned private copy) */
wmat st_get_w(st_file *f, int64_t *shape, int *ndim, const char *fmt, ...)
{
    char name[512]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap); va_end(ap);
    st_entry *e = NULL;
    for (int i = 0; i < f->n; i++) if (!strcmp(f->e[i].name, name)) { e = &f->e[i]; break; }
    if (!e) die("tensor not found: %s", name);
    if (shape) for (int i = 0; i < e->ndim; i++) shape[i] = e->shape[i];
    if (ndim) *ndim = e->ndim;
    wmat w; w.dt = !strcmp(e->dtype, "F32") ? 0 : !strcmp(e->dtype, "BF16") ? 1 : !strcmp(e->dtype, "F16") ? 2 : -1;
    if (w.dt < 0) die("unsupported dtype %s for %s", e->dtype, name);
    size_t bytes = e->end - e->off;
    if (f->data_off + e->end > f->size) die("%s lies outside the file (download incomplete?)", name);
    const uint8_t *src = f->base + f->data_off + e->off;
    (void)bytes;
    w.p = src; return w;
}

int st_has(st_file *f, const char *name)
{
    for (int i = 0; i < f->n; i++) if (!strcmp(f->e[i].name, name)) return 1;
    return 0;
}

float *st_getf(st_file *f, int64_t *shape, int *ndim, const char *fmt, ...)
{
    char name[512]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap); va_end(ap);
    return st_get(f, name, shape, ndim);
}

/* ============================ matrix product ============================ */
/* All products in the engine are "rows dot rows": Y[i][j] = A_i . B_j, where A is float32
   activations and B is a weight matrix kept in its native storage type (f32/bf16/f16).
   Blocking: a slab of A rows (~L2 sized) x a chunk of the dot length stays cached while
   the B rows stream by; the 2x4 assembly micro-kernel does the arithmetic. */
typedef void (*k2x4_fn)(const void *, const void *, const float *, ptrdiff_t, size_t, float *);
typedef void (*k1x4_fn)(const float *, const void *, ptrdiff_t, size_t, float *);
static const k2x4_fn K2X4[3] = { (k2x4_fn)asm_dot2x4, (k2x4_fn)asm_dot2x4_bf16, (k2x4_fn)asm_dot2x4_f16 };
static const k1x4_fn K1X4[3] = { (k1x4_fn)asm_dot1x4, (k1x4_fn)asm_dot1x4_bf16, (k1x4_fn)asm_dot1x4_f16 };
static const size_t ESZ[3] = { 4, 2, 2 };
double prof_gemv_s, prof_gemv_bytes; long prof_gemv_n;
size_t gemm_block_bytes = 256 * 1024, gemm_kc = 1536;

void w_row_f32(float *dst, wmat W, size_t off, size_t n)      /* n multiple of 8 */
{
    if (W.dt == 0) memcpy(dst, (const float *)W.p + off, n * 4);
    else if (W.dt == 1) asm_bf16_to_f32(dst, (const uint16_t *)W.p + off, n);
    else asm_f16_to_f32(dst, (const uint16_t *)W.p + off, n);
}

typedef struct {
    float *Y; size_t ldy; const float *A; size_t as, M; const char *B; size_t bs, es, c0, cn, i0, i1;
    k2x4_fn k24; k1x4_fn k14; int acc;
} gemm_ctx;

static void gemm_body_2x4(long long p0, long long p1, int tid, void *vc)     /* over pairs of weight rows */
{
    gemm_ctx *c = vc; (void)tid; float o[8];
    const size_t M = c->M, ldy = c->ldy, as = c->as, rb = c->bs * c->es;
    for (long long p = p0; p < p1; p++) {
        size_t j = (size_t)p * 2;
        const char *b0 = c->B + (j * c->bs + c->c0) * c->es, *b1 = b0 + rb;
        for (size_t i = c->i0; i < c->i1; i += 4) {
            size_t base = i + 4 <= M ? i : M - 4;                /* overlap the last group instead of a tail */
            c->k24(b0, b1, c->A + base * as + c->c0, (ptrdiff_t)(as * 4), c->cn, o);
            for (size_t r = i - base; r < 4; r++) {
                float *y = c->Y + (base + r) * ldy + j;
                if (c->acc) { y[0] += o[r]; y[1] += o[4 + r]; } else { y[0] = o[r]; y[1] = o[4 + r]; }
            }
        }
    }
}

static void gemm_body_1x4(long long q0, long long q1, int tid, void *vc)     /* one activation row x groups of 4 weight rows */
{
    gemm_ctx *c = vc; (void)tid;
    const size_t rb = c->bs * c->es;
    for (long long q = q0; q < q1; q++)
        c->k14(c->A, c->B + (size_t)q * 4 * rb, (ptrdiff_t)rb, c->cn, c->Y + q * 4);
}

void gemm_w(float *Y, size_t ldy, const float *A, size_t as, size_t M,
            wmat Bw, size_t bs, size_t N, size_t n)
{
    const size_t es = ESZ[Bw.dt];
    size_t n8 = n & ~(size_t)7;
    if (n8 != n && Bw.dt) die("gemm: 16-bit weights need n %% 8 == 0");
    gemm_ctx c = { Y, ldy, A, as, M, Bw.p, bs, es, 0, n8, 0, 0, K2X4[Bw.dt], K1X4[Bw.dt], 0 };

    if (M < 4) {                       /* per-token path: x . (4 weight rows) */
        double tp0 = asr_debug ? now_s() : 0;
        size_t N4 = N & ~(size_t)3;
        int par1 = (double)N * (double)n > 1.5e5;
        for (size_t i = 0; i < M; i++) {
            c.A = A + i * as; c.Y = Y + i * ldy;
            if (par1) par_for((long long)(N4 / 4), 8, gemm_body_1x4, &c);
            else gemm_body_1x4(0, (long long)(N4 / 4), 0, &c);
            if (N4 < N) {
                float *tmp = falloc(n8 + 8);
                for (size_t j = N4; j < N; j++) { w_row_f32(tmp, Bw, j * bs, n8); c.Y[j] = asm_sdot(c.A, tmp, n8); }
                afree(tmp);
            }
        }
        if (asr_debug) { prof_gemv_s += now_s() - tp0; prof_gemv_n++; prof_gemv_bytes += (double)N * n * es * M; }
    } else {
        size_t kc = n8 > gemm_kc + gemm_kc / 2 ? gemm_kc : n8;
        size_t N2 = N & ~(size_t)1;
        int par = (double)M * (double)N * (double)n > 2e5;
        for (size_t c0 = 0; c0 < n8;) {
            size_t cn = n8 - c0 < kc + kc / 2 ? n8 - c0 : kc;       /* fold a short tail into the last chunk */
            size_t mb = (gemm_block_bytes / (cn * 4)) & ~(size_t)3; if (mb < 4) mb = 4;
            c.c0 = c0; c.cn = cn; c.acc = c0 != 0;
            for (size_t i0 = 0; i0 < M; i0 += mb) {
                c.i0 = i0; c.i1 = i0 + mb < M ? i0 + mb : M;
                if (par) par_for((long long)(N2 / 2), 2, gemm_body_2x4, &c);
                else gemm_body_2x4(0, (long long)(N2 / 2), 0, &c);
                if (N & 1) {
                    size_t j = N - 1; float o[4]; float *tmp = falloc(cn + 8);
                    w_row_f32(tmp, Bw, j * bs + c0, cn);
                    for (size_t i = c.i0; i < c.i1; i += 4) {
                        size_t base = i + 4 <= M ? i : M - 4;
                        asm_dot1x4(tmp, A + base * as + c0, (ptrdiff_t)(as * 4), cn, o);
                        for (size_t r = i - base; r < 4; r++) { float *y = Y + (base + r) * ldy + j; if (c.acc) *y += o[r]; else *y = o[r]; }
                    }
                    afree(tmp);
                }
            }
            c0 += cn;
        }
    }
    if (n8 != n) {   /* rare scalar tail (f32 only) */
        const float *Bf = Bw.p;
        for (size_t i = 0; i < M; i++) for (size_t j = 0; j < N; j++) {
            float s = 0; for (size_t r = n8; r < n; r++) s += A[i * as + r] * Bf[j * bs + r];
            Y[i * ldy + j] += s;
        }
    }
}

void gemm(float *Y, size_t ldy, const float *A, size_t as, size_t M,
          const float *B, size_t bs, size_t N, size_t n)
{
    wmat w = { B, 0 };
    gemm_w(Y, ldy, A, as, M, w, bs, N, n);
}

void linear(float *Y, const float *X, size_t T, size_t in, wmat W, const float *bias, size_t out)
{
    gemm_w(Y, out, X, in, T, W, in, out, in);
    if (bias) for (size_t t = 0; t < T; t++) asm_saxpy(Y + t * out, bias, out, 1.0f);
}

void softmax_row(float *x, size_t n, size_t npad)
{
    for (size_t i = n; i < npad; i++) x[i] = -1e30f;          /* padding: exp() underflows to ~0 */
    float mx = asm_vmax(x, npad);
    float sum = asm_exp_sum(x, npad, mx);
    asm_scale(x, npad, 1.0f / sum);
    for (size_t i = n; i < npad; i++) x[i] = 0;
}

void rmsnorm(float *y, const float *x, const float *w, size_t T, size_t D, size_t ldx, float eps)
{
    for (size_t t = 0; t < T; t++) {
        const float *xr = x + t * ldx;
        float ss = asm_sdot(xr, xr, D);
        asm_scale_mul(y + t * ldx, xr, w, D, 1.0f / sqrtf(ss / (float)D + eps));
    }
}

typedef struct { float *y; const float *x, *w, *b; size_t D; float eps; } ln_ctx;
static void ln_body(long long t0, long long t1, int tid, void *vc)
{
    ln_ctx *c = vc; (void)tid; size_t D = c->D;
    for (long long t = t0; t < t1; t++) {
        const float *xr = c->x + t * D; float *yr = c->y + t * D;
        float mean = 0;
        for (size_t i = 0; i < D; i++) mean += xr[i];
        mean /= (float)D;
        float var = 0;
        for (size_t i = 0; i < D; i++) { float d = xr[i] - mean; yr[i] = d; var += d * d; }
        asm_scale_mul(yr, yr, c->w, D, 1.0f / sqrtf(var / (float)D + c->eps));
        asm_saxpy(yr, c->b, D, 1.0f);
    }
}
void layernorm(float *y, const float *x, const float *w, const float *b, size_t T, size_t D, float eps)
{
    ln_ctx c = { y, x, w, b, D, eps };
    if (T >= 64) par_for((long long)T, 16, ln_body, &c); else ln_body(0, (long long)T, 0, &c);
}

/* ============================ language ============================ */
char asr_lang[16] = "en", asr_lang_detected[16] = "";
void asr_lang_norm(const char *in, char *out)
{
    size_t i = 0;
    for (; in[i] && in[i] != '-' && in[i] != '_' && i < 15; i++) out[i] = (char)(in[i] >= 'A' && in[i] <= 'Z' ? in[i] + 32 : in[i]);
    out[i] = 0;
    if (!strcmp(out, "chinese") || !strcmp(out, "mandarin") || !strcmp(out, "cmn")) strcpy(out, "zh");
    else if (!strcmp(out, "english") || !out[0]) strcpy(out, "en");
    else if (!strcmp(out, "cantonese")) strcpy(out, "yue");
}
int meta_lang_id(const asr_meta *m, const char *lang)
{
    char t[24]; int l = snprintf(t, sizeof t, "<|%s|>", lang);
    for (int i = 0; i < m->n_vocab; i++) if (m->special[i] && m->piece_len[i] == l && !memcmp(m->piece[i], t, l)) return i;
    return -1;
}
int meta_is_lang(const asr_meta *m, int i)
{
    int l = m->piece_len[i]; const char *p = m->piece[i];
    if (!m->special[i] || l < 6 || l > 7 || p[0] != '<' || p[1] != '|' || p[l - 2] != '|' || p[l - 1] != '>') return 0;
    for (int k = 2; k < l - 2; k++) if (p[k] < 'a' || p[k] > 'z') return 0;
    return 1;
}
int asr_lang_ok(const asr_model *am, const char *lang)
{
    if (!strcmp(lang, "auto")) return 1;
    if (!strcmp(am->kind, "cohere")) {       /* the languages the model card / chat template list */
        static const char *ok[] = { "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh", NULL };
        int f = 0; for (int i = 0; ok[i]; i++) if (!strcmp(ok[i], lang)) f = 1;
        if (!f) return 0;
    }
    int id = meta_lang_id(am->meta, lang);
    return id >= 0 && meta_is_lang(am->meta, id);
}

/* ============================ metadata ============================ */
static void rd(FILE *f, void *p, size_t n) { if (fread(p, 1, n, f) != n) die("asm_meta.bin truncated"); }
static int *rd_list(FILE *f, int *n) { uint32_t c; rd(f, &c, 4); int *v = malloc((c + 1) * 4); rd(f, v, c * 4); *n = (int)c; return v; }

void meta_load(asr_meta *m, const char *dir)
{
    char path[1024]; snprintf(path, sizeof path, "%s/asm_meta.bin", dir);
    FILE *f = fopen(path, "rb"); if (!f) die("cannot open %s (run tools/export_meta.py)", path);
    char magic[4]; uint32_t ver, a, b; rd(f, magic, 4); rd(f, &ver, 4); rd(f, &a, 4); rd(f, &b, 4);
    if (memcmp(magic, "ASMM", 4)) die("bad meta magic");
    m->n_mels = a; m->n_freq = b;
    size_t fp = (b + 7) & ~7u;                 /* pad each filter row to a multiple of 8 */
    m->mel = falloc((size_t)a * fp);
    for (uint32_t i = 0; i < a; i++) rd(f, m->mel + i * fp, b * 4);
    m->prompt = rd_list(f, &m->n_prompt);
    int ne; int *e = rd_list(f, &ne); m->eos = e[0]; free(e);
    m->suppress = rd_list(f, &m->n_suppress);
    m->begin_suppress = rd_list(f, &m->n_begin_suppress);
    uint32_t nv; rd(f, &nv, 4); m->n_vocab = nv;
    m->piece = malloc(nv * sizeof(char *)); m->piece_len = malloc(nv * 2); m->special = malloc(nv);
    for (uint32_t i = 0; i < nv; i++) {
        uint8_t sp; uint16_t l; rd(f, &sp, 1); rd(f, &l, 2);
        m->special[i] = sp; m->piece_len[i] = l; m->piece[i] = malloc(l + 1);
        if (l) rd(f, m->piece[i], l);
        m->piece[i][l] = 0;
    }
    fclose(f);
}

/* ============================ STFT via dot kernels ============================ */
/* An n-point DFT of a windowed frame is just dot products with cos/sin rows, so the
   spectrogram is one more "rows dot rows" product for the assembly kernel. */
void stft_plan_init(stft_plan *p, int nfft, const float *window)
{
    p->nfft = nfft; p->nfreq = nfft / 2 + 1; p->npad = (nfft + 7) & ~7;
    p->cs = falloc((size_t)2 * p->nfreq * p->npad);
    for (int k = 0; k < p->nfreq; k++)
        for (int n = 0; n < nfft; n++) {
            double ang = 2.0 * 3.14159265358979323846 * (double)((long long)k * n % nfft) / (double)nfft;
            p->cs[(size_t)k * p->npad + n] = (float)(cos(ang) * window[n]);
            p->cs[(size_t)(p->nfreq + k) * p->npad + n] = (float)(-sin(ang) * window[n]);
        }
}

void stft_power(const stft_plan *p, const float *x, size_t T, size_t hop, float *power, size_t ldp)
{
    size_t nf = p->nfreq;
    float *ri = falloc(T * 2 * nf);
    /* frames are overlapping windows straight into x: row stride = hop */
    gemm(ri, 2 * nf, x, hop, T, p->cs, p->npad, 2 * nf, p->npad);
    for (size_t t = 0; t < T; t++) {
        const float *r = ri + t * 2 * nf; float *pw = power + t * ldp;
        for (size_t k = 0; k < nf; k++) pw[k] = r[k] * r[k] + r[nf + k] * r[nf + k];
        for (size_t k = nf; k < ldp; k++) pw[k] = 0;
    }
    afree(ri);
}

/* ============================ WAV ============================ */
float *wav_decode(const uint8_t *d, size_t len, size_t *n_out, char *err, size_t errcap)
{
    #define WERR(msg) do { if (err) snprintf(err, errcap, "%s", msg); return NULL; } while (0)
    if (len < 44 || memcmp(d, "RIFF", 4) || memcmp(d + 8, "WAVE", 4)) WERR("not a RIFF/WAVE file");
    size_t p = 12; int fmt = 0, ch = 0, bits = 0; uint32_t rate = 0; const uint8_t *data = NULL; size_t dlen = 0;
    while (p + 8 <= len) {
        uint32_t cl; memcpy(&cl, d + p + 4, 4);
        if (!memcmp(d + p, "fmt ", 4) && p + 24 <= len) {
            uint16_t v; memcpy(&v, d + p + 8, 2); fmt = v; memcpy(&v, d + p + 10, 2); ch = v;
            memcpy(&rate, d + p + 12, 4); memcpy(&v, d + p + 22, 2); bits = v;
            if (fmt == 0xFFFE && p + 34 <= len) { memcpy(&v, d + p + 32, 2); fmt = v; }
        } else if (!memcmp(d + p, "data", 4)) {
            data = d + p + 8; dlen = cl; if (p + 8 + dlen > len) dlen = len - p - 8; break;
        }
        p += 8 + cl + (cl & 1);
    }
    if (!data || !ch || !rate) WERR("WAV has no fmt/data chunk");
    if (!((fmt == 1 && (bits == 16 || bits == 24 || bits == 32)) || (fmt == 3 && bits == 32))) WERR("unsupported WAV encoding (need PCM16/24/32 or float32)");
    size_t bps = bits / 8, nfr = dlen / (bps * ch);
    float *mono = falloc(nfr + 16);
    for (size_t i = 0; i < nfr; i++) {
        float s = 0;
        for (int c = 0; c < ch; c++) {
            const uint8_t *q = data + (i * ch + c) * bps;
            if (fmt == 3) { float v; memcpy(&v, q, 4); s += v; }
            else if (bits == 16) { int16_t v; memcpy(&v, q, 2); s += v / 32768.0f; }
            else if (bits == 24) { int32_t v = (q[0] << 8) | (q[1] << 16) | ((int32_t)(int8_t)q[2] << 24); s += v / 2147483648.0f; }
            else { int32_t v; memcpy(&v, q, 4); s += v / 2147483648.0f; }
        }
        mono[i] = s / ch;
    }
    if (rate == 16000) { *n_out = nfr; return mono; }
    /* band-limited resample to 16 kHz with a windowed-sinc kernel */
    double ratio = 16000.0 / rate; size_t no = (size_t)(nfr * ratio);
    float *out = falloc(no + 16);
    double fc = ratio < 1.0 ? ratio : 1.0; int half = (int)(16 / fc) + 1;
    for (long long i = 0; i < (long long)no; i++) {
        double pos = i / ratio; long long c = (long long)floor(pos); double acc = 0, wsum = 0;
        for (long long k = c - half + 1; k <= c + half; k++) {
            if (k < 0 || k >= (long long)nfr) continue;
            double t = pos - k, xx = t * fc;
            double sinc = fabs(xx) < 1e-9 ? 1.0 : sin(3.14159265358979323846 * xx) / (3.14159265358979323846 * xx);
            double w = 0.5 + 0.5 * cos(3.14159265358979323846 * t / half);
            acc += mono[k] * sinc * w; wsum += sinc * w;
        }
        out[i] = (float)(wsum != 0 ? acc / wsum : 0);
    }
    afree(mono); *n_out = no; return out;
    #undef WERR
}

float *wav_read(const char *path, size_t *n_out)
{
    FILE *f = fopen(path, "rb"); if (!f) die("cannot open %s", path);
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(sz); if (fread(buf, 1, sz, f) != (size_t)sz) die("read error %s", path);
    fclose(f);
    char err[128]; float *pcm = wav_decode(buf, sz, n_out, err, sizeof err);
    free(buf);
    if (!pcm) die("%s: %s", path, err);
    return pcm;
}

/* ============================ debug ============================ */
void dbg_compare(const char *label, const float *x, size_t n, const char *ref_path)
{
    FILE *f = fopen(ref_path, "rb");
    if (!f) { fprintf(stderr, "[dbg] %s: no ref %s\n", label, ref_path); return; }
    float *r = malloc(n * 4); size_t got = fread(r, 4, n, f); fclose(f);
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < got; i++) { double d = x[i] - r[i]; num += d * d; den += (double)r[i] * r[i]; if (fabs(d) > mx) mx = fabs(d); }
    fprintf(stderr, "[dbg] %-10s n=%zu/%zu rel_err=%.3e max_abs=%.3e\n", label, got, n, sqrt(num / (den + 1e-30)), mx);
    free(r);
}

asr_model *asr_load(const char *dir, const char *kind)
{
    if (!strcmp(kind, "cohere")) return cohere_load(dir);
    die("unknown model kind '%s' (cohere|whisper)", kind);
    return NULL;
}
