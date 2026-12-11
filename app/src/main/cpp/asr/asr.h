/* asr.h -- ASR inference engine: C glue around the NASM kernels (kernels.asm) */
#ifndef ASR_H
#define ASR_H
#include <stddef.h>
#include <stdint.h>

/* ---------------- assembly kernels (src/kernels.asm) ---------------- */
float asm_sdot(const float *a, const float *b, size_t n);
void  asm_dot2x4(const float *a0, const float *a1, const float *b, ptrdiff_t bstride_bytes, size_t n, float *out8);
void  asm_dot1x4(const float *a, const float *b, ptrdiff_t bstride_bytes, size_t n, float *out4);
void  asm_saxpy(float *y, const float *x, size_t n, float s);
void  asm_vmuladd(float *y, const float *a, const float *b, size_t n);
void  asm_axpy4x2(float *y0, float *y1, const float *x, ptrdiff_t xstride_bytes, size_t n8, const float *c0, const float *c1);
float asm_vmax(const float *x, size_t n8);
float asm_exp_sum(float *x, size_t n8, float mx);
void  asm_scale(float *x, size_t n8, float s);
void  asm_vexp(float *x, size_t n8);
void  asm_silu(float *x, size_t n8);
void  asm_silu_mul(float *g, const float *u, size_t n8);
void  asm_gelu(float *x, size_t n8);
void  asm_glu(float *a, const float *b, size_t n8);
void  asm_scale_mul(float *y, const float *x, const float *w, size_t n, float s);
void  asm_dot2x4_bf16(const uint16_t *w0, const uint16_t *w1, const float *x, ptrdiff_t xstride_bytes, size_t n, float *out8);
void  asm_dot2x4_f16(const uint16_t *w0, const uint16_t *w1, const float *x, ptrdiff_t xstride_bytes, size_t n, float *out8);
void  asm_dot1x4_bf16(const float *x, const uint16_t *w, ptrdiff_t wstride_bytes, size_t n, float *out4);
void  asm_dot1x4_f16(const float *x, const uint16_t *w, ptrdiff_t wstride_bytes, size_t n, float *out4);
void  asm_bf16_to_f32(float *dst, const uint16_t *src, size_t n8);
void  asm_f16_to_f32(float *dst, const uint16_t *src, size_t n8);

/* ---------------- thread pool (par.c) ---------------- */
typedef void (*par_fn)(long long i0, long long i1, int tid, void *ctx);
void par_init(int nthreads);            /* 0 = one per physical core (or env ASR_THREADS) */
int  par_threads(void);
int  par_active(void);
void par_enter(void);                /* call around inference from a non-main thread */
void par_leave(void);
void par_set_wide(int wide);         /* 0: performance cores only, 1: all cores */
void par_for(long long n, long long chunk, par_fn fn, void *ctx);

/* ---------------- core helpers (core.c) ---------------- */
double now_s(void);
void  *amalloc(size_t bytes);                 /* 64-byte aligned, zero-padded tail */
void   afree(void *p);
float *falloc(size_t n);                      /* n floats (rounded up to 16), zeroed */
void   die(const char *fmt, ...);

typedef struct st_file st_file;
st_file *st_open(const char *path);
void     st_close(st_file *f);
/* returns a fresh float32 copy (converted from BF16/F16/F32); shape optional */
float   *st_get(st_file *f, const char *name, int64_t *shape, int *ndim);
int      st_has(st_file *f, const char *name);
float   *st_getf(st_file *f, int64_t *shape, int *ndim, const char *fmt, ...);

/* Y[i*ldy + j] = dot(A + i*as, B + j*bs, n)   for i < M, j < N   (strides in floats) */
void gemm(float *Y, size_t ldy, const float *A, size_t as, size_t M,
          const float *B, size_t bs, size_t N, size_t n);
/* a weight matrix in native storage: dt 0 = float32, 1 = bfloat16, 2 = IEEE half */
typedef struct { const void *p; int dt; } wmat;
#define F32W(ptr) ((wmat){ (ptr), 0 })
wmat st_get_w(st_file *f, int64_t *shape, int *ndim, const char *fmt, ...);
void w_row_f32(float *dst, wmat W, size_t off, size_t n);
void gemm_w(float *Y, size_t ldy, const float *A, size_t as, size_t M, wmat B, size_t bs, size_t N, size_t n);
extern size_t gemm_block_bytes, gemm_kc;
/* Y[T][out] = X[T][in] * W[out][in]^T + bias */
void linear(float *Y, const float *X, size_t T, size_t in, wmat W, const float *bias, size_t out);
void attention_full(float *out, const float *q, const float *k, const float *v, size_t T, int H, int hd);
void softmax_row(float *x, size_t n, size_t npad);   /* in place; x[n..npad) set to 0 */
void rmsnorm(float *y, const float *x, const float *w, size_t T, size_t D, size_t ldx, float eps);
void layernorm(float *y, const float *x, const float *w, const float *b, size_t T, size_t D, float eps);

typedef struct {
    int n_mels, n_freq; float *mel;           /* [n_mels][n_freq] */
    int n_prompt; int *prompt;
    int eos;
    int n_suppress; int *suppress;
    int n_begin_suppress; int *begin_suppress;
    int n_vocab; char **piece; uint16_t *piece_len; uint8_t *special;
} asr_meta;
void meta_load(asr_meta *m, const char *dir);

/* STFT power spectrum through the dot kernels: frames[T][nfft] (already windowed/padded
   layout), returns power[T][n_freq_pad] ; tables are built once per (nfft, window) */
typedef struct { int nfft, nfreq, npad; float *cs; /* [2*nfreq][npad] cos rows then sin rows */ } stft_plan;
void stft_plan_init(stft_plan *p, int nfft, const float *window_nfft);
/* x: padded signal; frame t starts at x + t*hop; out: power[T][nfreq_pad8] */
void stft_power(const stft_plan *p, const float *x, size_t T, size_t hop, float *power, size_t ldp);

/* ---------------- public model API ---------------- */
typedef void (*asr_token_cb)(const char *piece, int len, void *user);
typedef struct { double mel_s, enc_s, dec_s, total_s; int n_tokens; int enc_frames; } asr_timing;
typedef struct asr_model asr_model;
struct asr_model {
    const char *kind;
    void *impl;
    asr_meta *meta;
    int (*transcribe)(asr_model *m, const float *pcm, size_t n, char *out, size_t outcap,
                      asr_token_cb cb, void *user, asr_timing *tm);
};
asr_model *asr_load(const char *dir, const char *kind);   /* kind: "cohere" | "whisper" */
asr_model *cohere_load(const char *dir);
asr_model *whisper_load(const char *dir);

/* WAV (PCM16/float32, any rate/channels) -> mono 16 kHz float; returns samples or NULL */
float *wav_decode(const uint8_t *data, size_t len, size_t *n_out, char *err, size_t errcap);
float *wav_read(const char *path, size_t *n_out);

extern int asr_debug;
/* Language of the next transcribe() call: ISO code ("en", "zh", ...) or "auto".
   asr_lang_detected is filled in by the model ("auto" -> what Whisper picked). */
extern char asr_lang[16], asr_lang_detected[16];
void asr_lang_norm(const char *in, char *out16);          /* "zh-TW", "Chinese" -> "zh"; "" -> "en" */
int meta_lang_id(const asr_meta *m, const char *lang);    /* id of <|lang|>, or -1 */
int meta_is_lang(const asr_meta *m, int id);              /* is token id a <|xx|> language tag */
int asr_lang_ok(const asr_model *m, const char *lang);
/* Simplified -> Traditional (Taiwan) rewrite of a transcript (zhconv.c, table in data/zh_s2tw.txt) */
int zh_s2t_load(void);                                    /* entries available, 0 = table not found */
size_t zh_s2t(const char *in, size_t n, int final, char *out, size_t cap, size_t *olen_io);   /* returns bytes of `in` used */
char *zh_s2t_dup(const char *s);
int zh_wants_hant(const char *raw_lang);                  /* "zh-TW", "zh-Hant", ... */    /* does this model accept the (normalised) code */
/* Whisper encoder context: 0 = full 30 s window (standard), -1 = auto (only the part that
   holds audio; like whisper.cpp audio_ctx), N = fixed number of positions */
extern int asr_whisper_ctx;
void dbg_compare(const char *label, const float *x, size_t n, const char *ref_path);
#endif
