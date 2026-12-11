/* cohere.c -- Cohere Transcribe 2 (2B and Nano): FastConformer encoder (RoPE, QK-norm,
   SwiGLU, RMSNorm) + Transformer decoder with grouped-query attention.
   All arithmetic goes through the assembly kernels; this file is model wiring. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "asr.h"

#define EPS 2.44140625e-10f
#define MAXTOK 512

typedef struct { wmat gate_w, up_w, down_w; float *gate_b, *up_b, *down_b; } ffn_t;
typedef struct {
    ffn_t ff1, ff2;
    float *n_ff1, *n_att, *n_conv, *n_ff2;
    wmat wq, wk, wv, wo, pw1_w, pw2_w;
    float *bo, *qn, *kn;
    float *pw1_b, *dw_w /* [9][D], BN folded */, *dw_b, *pw2_b;
} enc_layer;
typedef struct {
    wmat sq, sk, sv, so, cq, ck, cv, co, gate, up, down;
    float *n_self, *sqn, *skn, *n_cross, *cqn, *ckn, *n_ffn;
} dec_layer;

typedef struct {
    asr_meta meta;
    int D, L, H, hd, I;                 /* encoder */
    int dD, dL, dH, dKV, dhd, dI, V;    /* decoder */
    float *c0_w /* [256][16] */, *c0_b;
    float *dw1_w /* [9][256] */, *dw1_b, *pw1_w, *pw1_b;
    float *dw2_w, *dw2_b, *pw2_w, *pw2_b;
    float *sub_w /* [D][16*256], column-permuted to [f][c] */, *sub_b;
    enc_layer *enc; float *enc_norm;
    wmat bridge, emb; float *dec_norm;
    dec_layer *dec;
    stft_plan stft;
    char dir[512];
} cohere_t;

static void ffn_load(st_file *f, ffn_t *m, const char *pfx)
{
    m->gate_w = st_get_w(f, 0, 0, "%s.gate_proj.weight", pfx); m->gate_b = st_getf(f, 0, 0, "%s.gate_proj.bias", pfx);
    m->up_w = st_get_w(f, 0, 0, "%s.up_proj.weight", pfx);     m->up_b = st_getf(f, 0, 0, "%s.up_proj.bias", pfx);
    m->down_w = st_get_w(f, 0, 0, "%s.down_proj.weight", pfx); m->down_b = st_getf(f, 0, 0, "%s.down_proj.bias", pfx);
}

/* depthwise 3x3 weights [C][1][3][3] -> [9][C] so each tap is one vector multiply-add */
static float *repack_dw2d(float *w, int C)
{
    float *r = falloc((size_t)9 * C);
    for (int c = 0; c < C; c++) for (int k = 0; k < 9; k++) r[(size_t)k * C + c] = w[(size_t)c * 9 + k];
    afree(w); return r;
}

asr_model *cohere_load(const char *dir)
{
    cohere_t *m = calloc(1, sizeof *m);
    snprintf(m->dir, sizeof m->dir, "%s", dir);
    meta_load(&m->meta, dir);
    /* SentencePiece byte-fallback pieces ("<0xE9>") stand for one raw byte: rarer CJK characters
       are spelled with three of them */
    for (int i = 0; i < m->meta.n_vocab; i++) {
        char *p = m->meta.piece[i]; unsigned v;
        if (!m->meta.special[i] && m->meta.piece_len[i] == 6 && !memcmp(p, "<0x", 3) && p[5] == '>' && sscanf(p + 3, "%2x", &v) == 1) {
            p[0] = (char)v; p[1] = 0; m->meta.piece_len[i] = 1;
        }
    }
    char path[1024]; snprintf(path, sizeof path, "%s/model.safetensors", dir);
    st_file *f = st_open(path);
    int64_t sh[6]; int nd;

    m->sub_b = st_get(f, "encoder.pre_encode.out.bias", sh, &nd); m->D = (int)sh[0];
    m->H = 8; m->hd = m->D / m->H;
    m->c0_b = st_get(f, "encoder.pre_encode.conv.0.bias", 0, 0);
    { float *w = st_get(f, "encoder.pre_encode.conv.0.weight", 0, 0);       /* [256][1][3][3] */
      m->c0_w = falloc(256 * 16);
      for (int c = 0; c < 256; c++) memcpy(m->c0_w + c * 16, w + c * 9, 9 * sizeof(float));
      afree(w); }
    m->dw1_w = repack_dw2d(st_get(f, "encoder.pre_encode.conv.2.weight", 0, 0), 256);
    m->dw1_b = st_get(f, "encoder.pre_encode.conv.2.bias", 0, 0);
    m->pw1_w = st_get(f, "encoder.pre_encode.conv.3.weight", 0, 0);
    m->pw1_b = st_get(f, "encoder.pre_encode.conv.3.bias", 0, 0);
    m->dw2_w = repack_dw2d(st_get(f, "encoder.pre_encode.conv.5.weight", 0, 0), 256);
    m->dw2_b = st_get(f, "encoder.pre_encode.conv.5.bias", 0, 0);
    m->pw2_w = st_get(f, "encoder.pre_encode.conv.6.weight", 0, 0);
    m->pw2_b = st_get(f, "encoder.pre_encode.conv.6.bias", 0, 0);
    { float *w = st_get(f, "encoder.pre_encode.out.weight", sh, &nd);       /* [D][c*16+f] -> [D][f*256+c] */
      m->sub_w = falloc((size_t)m->D * 4096);
      for (int o = 0; o < m->D; o++) for (int c = 0; c < 256; c++) for (int q = 0; q < 16; q++)
          m->sub_w[(size_t)o * 4096 + q * 256 + c] = w[(size_t)o * 4096 + c * 16 + q];
      afree(w); }

    for (m->L = 0;; m->L++) {       /* count encoder layers */
        char nm[256]; snprintf(nm, sizeof nm, "encoder.layers.%d.norm_conv.weight", m->L);
        if (!st_has(f, nm)) break;
    }
    m->enc = calloc(m->L, sizeof(enc_layer));
    int D = m->D;
    for (int l = 0; l < m->L; l++) {
        enc_layer *e = &m->enc[l]; char p[256];
        snprintf(p, sizeof p, "encoder.layers.%d.feed_forward1", l); ffn_load(f, &e->ff1, p);
        snprintf(p, sizeof p, "encoder.layers.%d.feed_forward2", l); ffn_load(f, &e->ff2, p);
        e->n_ff1 = st_getf(f, 0, 0, "encoder.layers.%d.norm_feed_forward1.weight", l);
        e->n_ff2 = st_getf(f, 0, 0, "encoder.layers.%d.norm_feed_forward2.weight", l);
        e->n_att = st_getf(f, 0, 0, "encoder.layers.%d.norm_self_att.weight", l);
        e->n_conv = st_getf(f, 0, 0, "encoder.layers.%d.norm_conv.weight", l);
        e->wq = st_get_w(f, 0, 0, "encoder.layers.%d.self_attn.linear_q.weight", l);
        e->wk = st_get_w(f, 0, 0, "encoder.layers.%d.self_attn.linear_k.weight", l);
        e->wv = st_get_w(f, 0, 0, "encoder.layers.%d.self_attn.linear_v.weight", l);
        e->wo = st_get_w(f, 0, 0, "encoder.layers.%d.self_attn.linear_out.weight", l);
        e->bo = st_getf(f, 0, 0, "encoder.layers.%d.self_attn.linear_out.bias", l);
        e->qn = st_getf(f, 0, 0, "encoder.layers.%d.self_attn.q_norm.weight", l);
        e->kn = st_getf(f, 0, 0, "encoder.layers.%d.self_attn.k_norm.weight", l);
        e->pw1_w = st_get_w(f, 0, 0, "encoder.layers.%d.conv.pointwise_conv1.weight", l);
        e->pw1_b = st_getf(f, 0, 0, "encoder.layers.%d.conv.pointwise_conv1.bias", l);
        e->pw2_w = st_get_w(f, 0, 0, "encoder.layers.%d.conv.pointwise_conv2.weight", l);
        e->pw2_b = st_getf(f, 0, 0, "encoder.layers.%d.conv.pointwise_conv2.bias", l);
        /* fold eval-mode BatchNorm into the depthwise conv: w' = w*g/sqrt(var+eps), b' = (b-mean)*s + beta */
        float *w = st_getf(f, 0, 0, "encoder.layers.%d.conv.depthwise_conv.weight", l);   /* [D][1][9] */
        float *b = st_getf(f, 0, 0, "encoder.layers.%d.conv.depthwise_conv.bias", l);
        float *g = st_getf(f, 0, 0, "encoder.layers.%d.conv.batch_norm.weight", l);
        float *be = st_getf(f, 0, 0, "encoder.layers.%d.conv.batch_norm.bias", l);
        float *mu = st_getf(f, 0, 0, "encoder.layers.%d.conv.batch_norm.running_mean", l);
        float *var = st_getf(f, 0, 0, "encoder.layers.%d.conv.batch_norm.running_var", l);
        e->dw_w = falloc((size_t)9 * D); e->dw_b = falloc(D);
        for (int c = 0; c < D; c++) {
            float s = g[c] / sqrtf(var[c] + 1e-5f);
            for (int k = 0; k < 9; k++) e->dw_w[(size_t)k * D + c] = w[(size_t)c * 9 + k] * s;
            e->dw_b[c] = (b[c] - mu[c]) * s + be[c];
        }
        afree(w); afree(b); afree(g); afree(be); afree(mu); afree(var);
    }
    m->I = 3 * D;
    m->enc_norm = st_get(f, "encoder.final_norm.weight", 0, 0);

    const char *dp = "transf_decoder._decoder";
    m->emb = st_get_w(f, sh, &nd, "%s.embedding.token_embedding.weight", dp); m->V = (int)sh[0]; m->dD = (int)sh[1];
    m->bridge = st_get_w(f, 0, 0, "%s.encoder_bridge.weight", dp);
    m->dec_norm = st_getf(f, 0, 0, "%s.final_norm.weight", dp);
    for (m->dL = 0;; m->dL++) {
        char nm[256]; snprintf(nm, sizeof nm, "%s.layers.%d.self_norm.weight", dp, m->dL);
        if (!st_has(f, nm)) break;
    }
    m->dH = 8; m->dhd = m->dD / m->dH;
    m->dec = calloc(m->dL, sizeof(dec_layer));
    for (int l = 0; l < m->dL; l++) {
        dec_layer *d = &m->dec[l];
        d->n_self = st_getf(f, 0, 0, "%s.layers.%d.self_norm.weight", dp, l);
        d->sq = st_get_w(f, 0, 0, "%s.layers.%d.self_attention.q_proj.weight", dp, l);
        d->sk = st_get_w(f, sh, &nd, "%s.layers.%d.self_attention.k_proj.weight", dp, l); m->dKV = (int)sh[0] / m->dhd;
        d->sv = st_get_w(f, 0, 0, "%s.layers.%d.self_attention.v_proj.weight", dp, l);
        d->so = st_get_w(f, 0, 0, "%s.layers.%d.self_attention.o_proj.weight", dp, l);
        d->sqn = st_getf(f, 0, 0, "%s.layers.%d.self_attention.q_norm.weight", dp, l);
        d->skn = st_getf(f, 0, 0, "%s.layers.%d.self_attention.k_norm.weight", dp, l);
        d->n_cross = st_getf(f, 0, 0, "%s.layers.%d.cross_norm.weight", dp, l);
        d->cq = st_get_w(f, 0, 0, "%s.layers.%d.cross_attention.q_proj.weight", dp, l);
        d->ck = st_get_w(f, 0, 0, "%s.layers.%d.cross_attention.k_proj.weight", dp, l);
        d->cv = st_get_w(f, 0, 0, "%s.layers.%d.cross_attention.v_proj.weight", dp, l);
        d->co = st_get_w(f, 0, 0, "%s.layers.%d.cross_attention.o_proj.weight", dp, l);
        d->cqn = st_getf(f, 0, 0, "%s.layers.%d.cross_attention.q_norm.weight", dp, l);
        d->ckn = st_getf(f, 0, 0, "%s.layers.%d.cross_attention.k_norm.weight", dp, l);
        d->n_ffn = st_getf(f, 0, 0, "%s.layers.%d.ffn_norm.weight", dp, l);
        d->gate = st_get_w(f, sh, &nd, "%s.layers.%d.ffn.gate_proj.weight", dp, l); m->dI = (int)sh[0];
        d->up = st_get_w(f, 0, 0, "%s.layers.%d.ffn.up_proj.weight", dp, l);
        d->down = st_get_w(f, 0, 0, "%s.layers.%d.ffn.down_proj.weight", dp, l);
    }
    st_close(f);

    /* STFT: 400-point symmetric Hann centred in a 512 frame */
    float win[512] = {0};
    for (int i = 0; i < 400; i++) win[56 + i] = (float)(0.5 - 0.5 * cos(2.0 * 3.14159265358979323846 * i / 399.0));
    stft_plan_init(&m->stft, 512, win);

    asr_model *am = calloc(1, sizeof *am);
    extern int cohere_transcribe(asr_model *, const float *, size_t, char *, size_t, asr_token_cb, void *, asr_timing *);
    am->kind = "cohere"; am->impl = m; am->meta = &m->meta; am->transcribe = cohere_transcribe;
    return am;
}

/* ------------------------------------------------------------------ features */
/* log-mel [T][128], per-bin normalised over the valid frames (NeMo-style front end) */
static float *cohere_features(cohere_t *m, const float *pcm, size_t n, size_t *T_out)
{
    size_t T = n / 160;                       /* valid frames; the extra centred frame is masked upstream */
    if (T < 2) { *T_out = 0; return NULL; }
    float *x = falloc(n + 512 + 64);
    float *s = x + 256;
    /* deterministic dither (1e-5), then pre-emphasis 0.97 */
    uint32_t seed = (uint32_t)n * 2654435761u + 12345u;
    float prev = 0;
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u; float u1 = ((seed >> 8) + 1) / 16777217.0f;
        seed = seed * 1664525u + 1013904223u; float u2 = (seed >> 8) / 16777216.0f;
        float v = pcm[i] + 1e-5f * sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
        s[i] = i ? v - 0.97f * prev : v;
        prev = v;
    }
    size_t ldp = (size_t)(m->meta.n_freq + 7) & ~(size_t)7;
    float *pw = falloc(T * ldp);
    stft_power(&m->stft, x, T, 160, pw, ldp);
    int nm = m->meta.n_mels;
    float *mel = falloc(T * nm);
    gemm(mel, nm, pw, ldp, T, m->meta.mel, ldp, nm, ldp);
    for (size_t i = 0; i < T * nm; i++) mel[i] = logf(mel[i] + 5.9604644775390625e-08f);
    for (int b = 0; b < nm; b++) {
        double mean = 0, var = 0;
        for (size_t t = 0; t < T; t++) mean += mel[t * nm + b];
        mean /= (double)T;
        for (size_t t = 0; t < T; t++) { double d = mel[t * nm + b] - mean; var += d * d; }
        float sd = (float)sqrt(var / (double)(T - 1)) + 1e-5f;
        for (size_t t = 0; t < T; t++) mel[t * nm + b] = (float)((mel[t * nm + b] - mean) / sd);
    }
    afree(x); afree(pw);
    *T_out = T; return mel;
}

/* ------------------------------------------------------------------ subsampling (x8) */
/* depthwise 3x3 stride 2 pad 1 on channel-last [T][F][C] */
typedef struct { const float *x, *w9, *b; float *y; size_t T, F, f2; int C; } dw2_ctx;
static void dw2_body(long long t0, long long t1, int tid, void *vc)
{
    dw2_ctx *c = vc; (void)tid; int C = c->C;
    for (long long t = t0; t < t1; t++)
        for (size_t q = 0; q < c->f2; q++) {
            float *o = c->y + ((size_t)t * c->f2 + q) * C;
            memcpy(o, c->b, C * sizeof(float));
            for (int i = 0; i < 3; i++) {
                long long ti = 2 * t + i - 1; if (ti < 0 || ti >= (long long)c->T) continue;
                for (int j = 0; j < 3; j++) {
                    long long fj = 2 * (long long)q + j - 1; if (fj < 0 || fj >= (long long)c->F) continue;
                    asm_vmuladd(o, c->w9 + (size_t)(i * 3 + j) * C, c->x + ((size_t)ti * c->F + fj) * C, C);
                }
            }
        }
}
static float *dwconv2d_s2(const float *x, size_t T, size_t F, int C, const float *w9, const float *b, size_t *To, size_t *Fo)
{
    size_t t2 = (T - 1) / 2 + 1, f2 = (F - 1) / 2 + 1;
    float *y = falloc(t2 * f2 * C);
    dw2_ctx c = { x, w9, b, y, T, F, f2, C };
    par_for((long long)t2, 2, dw2_body, &c);
    *To = t2; *Fo = f2; return y;
}

static float *cohere_subsample(cohere_t *m, const float *mel, size_t T, size_t *T_out)
{
    const int C = 256; size_t F = 128;
    /* conv.0: 1 -> 256, 3x3 stride 2: 9-tap patches (padded to 16) dotted with the filters */
    size_t t1 = (T - 1) / 2 + 1, f1 = (F - 1) / 2 + 1;
    float *patch = falloc(t1 * f1 * 16);
    for (size_t t = 0; t < t1; t++) for (size_t q = 0; q < f1; q++) {
        float *p = patch + (t * f1 + q) * 16;
        for (int i = 0; i < 3; i++) { long long ti = 2 * (long long)t + i - 1; if (ti < 0 || ti >= (long long)T) continue;
            for (int j = 0; j < 3; j++) { long long fj = 2 * (long long)q + j - 1; if (fj < 0 || fj >= (long long)F) continue;
                p[i * 3 + j] = mel[(size_t)ti * F + fj]; } }
    }
    float *h1 = falloc(t1 * f1 * C);
    linear(h1, patch, t1 * f1, 16, F32W(m->c0_w), m->c0_b, C);
    asm_silu(h1, t1 * f1 * C);
    afree(patch);
    size_t t2, f2, t3, f3;
    float *d = dwconv2d_s2(h1, t1, f1, C, m->dw1_w, m->dw1_b, &t2, &f2); afree(h1);
    float *h2 = falloc(t2 * f2 * C);
    linear(h2, d, t2 * f2, C, F32W(m->pw1_w), m->pw1_b, C); asm_silu(h2, t2 * f2 * C); afree(d);
    d = dwconv2d_s2(h2, t2, f2, C, m->dw2_w, m->dw2_b, &t3, &f3); afree(h2);
    float *h3 = falloc(t3 * f3 * C);
    linear(h3, d, t3 * f3, C, F32W(m->pw2_w), m->pw2_b, C); asm_silu(h3, t3 * f3 * C); afree(d);
    float *out = falloc(t3 * m->D);
    linear(out, h3, t3, f3 * C, F32W(m->sub_w), m->sub_b, m->D);
    afree(h3);
    *T_out = t3; return out;
}

/* ------------------------------------------------------------------ shared pieces */
/* per-head RMSNorm with a shared [hd] weight, then optional RoPE (cos/sin rows of hd/2) */
static void qk_norm_rope(float *x, size_t T, int H, int hd, const float *w, const float *cs, const float *sn, size_t pos0)
{
    int half = hd / 2;
    for (size_t t = 0; t < T; t++) for (int h = 0; h < H; h++) {
        float *v = x + (t * H + h) * hd;
        float ss = asm_sdot(v, v, hd);
        asm_scale_mul(v, v, w, hd, 1.0f / sqrtf(ss / (float)hd + EPS));
        if (cs) {
            const float *c = cs + (pos0 + t) * half, *s = sn + (pos0 + t) * half;
            for (int i = 0; i < half; i++) {
                float a = v[i], b = v[i + half];
                v[i] = a * c[i] - b * s[i];
                v[i + half] = b * c[i] + a * s[i];
            }
        }
    }
}

static void rope_tables(int hd, size_t n, float **cs, float **sn)
{
    int half = hd / 2;
    *cs = falloc(n * half); *sn = falloc(n * half);
    for (int i = 0; i < half; i++) {
        float inv = 1.0f / powf(10000.0f, (float)(2 * i) / (float)hd);
        for (size_t p = 0; p < n; p++) { float a = (float)p * inv; (*cs)[p * half + i] = cosf(a); (*sn)[p * half + i] = sinf(a); }
    }
}

/* SwiGLU feed-forward: y = down(silu(gate(x)) * up(x)) */
static void swiglu(float *y, const float *x, size_t T, int D, int I, wmat gw, const float *gb,
                   wmat uw, const float *ub, wmat dw, const float *db, float *g, float *u)
{
    linear(g, x, T, D, gw, gb, I);
    linear(u, x, T, D, uw, ub, I);
    asm_silu_mul(g, u, T * I);
    linear(y, g, T, I, dw, db, D);
}

/* full self-attention over T frames; q,k,v are [T][H*hd] (already normed/rotated) -> out [T][H*hd].
   scores:  P[t] = sum_d q[t][d] * Kt[d]   (axpy kernel over transposed keys, 2 query rows at a time)
   mixing:  out[t][d] = P[t] . Vt[d]       (dot kernel over transposed values) */
#define ATT_TILE 32      /* query rows per tile: scores -> softmax -> mixing all happen while the tile is in L2 */
typedef struct { float *out; const float *q, *k, *v; size_t T, Tp; int H, hd; float **P, **kt, **vt; } att_ctx;
static void att_body(long long h0, long long h1, int tid, void *vc)
{
    att_ctx *c = vc; size_t T = c->T, Tp = c->Tp, D = (size_t)c->H * c->hd; int hd = c->hd;
    float scale = 1.0f / sqrtf((float)hd);
    if (!c->P[tid]) { c->P[tid] = falloc((ATT_TILE + 1) * Tp); c->kt[tid] = falloc((size_t)hd * Tp); c->vt[tid] = falloc((size_t)hd * Tp); }
    float *P = c->P[tid], *kt = c->kt[tid], *vt = c->vt[tid];
    for (long long h = h0; h < h1; h++) {
        for (size_t s = 0; s < T; s++) {
            const float *kr = c->k + s * D + h * hd, *vr = c->v + s * D + h * hd;
            for (int d = 0; d < hd; d++) { kt[(size_t)d * Tp + s] = kr[d] * scale; vt[(size_t)d * Tp + s] = vr[d]; }
        }
        for (size_t t0 = 0; t0 < T; t0 += ATT_TILE) {
            size_t tn = T - t0 < ATT_TILE ? T - t0 : ATT_TILE;
            for (size_t r = 0; r < tn; r += 2) {
                float *r0 = P + r * Tp, *r1 = r0 + Tp;                 /* the row after the tile is scratch when tn is odd */
                const float *q0 = c->q + (t0 + r) * D + h * hd, *q1 = r + 1 < tn ? q0 + D : q0;
                memset(r0, 0, 2 * Tp * sizeof(float));
                for (int j = 0; j < hd; j += 4) asm_axpy4x2(r0, r1, kt + (size_t)j * Tp, (ptrdiff_t)(Tp * 4), Tp, q0 + j, q1 + j);
                softmax_row(r0, T, Tp);
                if (r + 1 < tn) softmax_row(r1, T, Tp);
            }
            gemm(c->out + t0 * D + h * hd, D, P, Tp, tn, vt, Tp, hd, Tp);
        }
    }
}
void attention_full(float *out, const float *q, const float *k, const float *v, size_t T, int H, int hd)
{
    int nt = par_threads();
    float **P = calloc(nt, sizeof(float *)), **kt = calloc(nt, sizeof(float *)), **vt = calloc(nt, sizeof(float *));
    att_ctx c = { out, q, k, v, T, (T + 7) & ~(size_t)7, H, hd, P, kt, vt };
    par_for(H, 1, att_body, &c);
    for (int i = 0; i < nt; i++) { afree(P[i]); afree(kt[i]); afree(vt[i]); }
    free(P); free(kt); free(vt);
}

typedef struct { float *cv; const float *dw_w, *dw_b, *cpad; int D; } dw1_ctx;
static void dw1_body(long long t0, long long t1, int tid, void *vc)
{
    dw1_ctx *c = vc; (void)tid; int D = c->D;
    for (long long t = t0; t < t1; t++) {
        float *o = c->cv + t * D;
        memcpy(o, c->dw_b, D * sizeof(float));
        for (int kk = 0; kk < 9; kk++) asm_vmuladd(o, c->dw_w + (size_t)kk * D, c->cpad + ((size_t)t + kk) * D, D);
    }
}

/* ------------------------------------------------------------------ encoder */
static float *cohere_encode(cohere_t *m, float *x, size_t T)
{
    int D = m->D, I = m->I, H = m->H, hd = m->hd;
    float *n = falloc(T * D), *g = falloc(T * I), *u = falloc(T * I), *y = falloc(T * D);
    float *q = falloc(T * D), *k = falloc(T * D), *v = falloc(T * D), *att = falloc(T * D);
    float *pw = falloc(T * 2 * D), *cpad = falloc((T + 8) * D), *cv = falloc(T * D);
    float *cs, *sn; rope_tables(hd, T, &cs, &sn);
    char ref[1024];
    if (asr_debug) { snprintf(ref, sizeof ref, "%s/enc_h0.f32", getenv("ASR_REF") ? getenv("ASR_REF") : "."); dbg_compare("enc_h0", x, T * D, ref); }

    for (int l = 0; l < m->L; l++) {
        enc_layer *e = &m->enc[l];
        /* 1. half-step feed-forward */
        rmsnorm(n, x, e->n_ff1, T, D, D, EPS);
        swiglu(y, n, T, D, I, e->ff1.gate_w, e->ff1.gate_b, e->ff1.up_w, e->ff1.up_b, e->ff1.down_w, e->ff1.down_b, g, u);
        asm_saxpy(x, y, T * D, 0.5f);
        /* 2. self-attention */
        rmsnorm(n, x, e->n_att, T, D, D, EPS);
        linear(q, n, T, D, e->wq, NULL, D); linear(k, n, T, D, e->wk, NULL, D); linear(v, n, T, D, e->wv, NULL, D);
        qk_norm_rope(q, T, H, hd, e->qn, cs, sn, 0);
        qk_norm_rope(k, T, H, hd, e->kn, cs, sn, 0);
        attention_full(att, q, k, v, T, H, hd);
        linear(y, att, T, D, e->wo, e->bo, D);
        asm_saxpy(x, y, T * D, 1.0f);
        /* 3. convolution module: pointwise -> GLU -> depthwise(k=9, BN folded) -> SiLU -> pointwise */
        rmsnorm(n, x, e->n_conv, T, D, D, EPS);
        linear(pw, n, T, D, e->pw1_w, e->pw1_b, 2 * D);
        memset(cpad, 0, (T + 8) * D * sizeof(float));
        for (size_t t = 0; t < T; t++) {
            float *dst = cpad + (t + 4) * D;
            memcpy(dst, pw + t * 2 * D, D * sizeof(float));
            asm_glu(dst, pw + t * 2 * D + D, D);
        }
        { dw1_ctx dc = { cv, e->dw_w, e->dw_b, cpad, D }; par_for((long long)T, 4, dw1_body, &dc); }
        asm_silu(cv, T * D);
        linear(y, cv, T, D, e->pw2_w, e->pw2_b, D);
        asm_saxpy(x, y, T * D, 1.0f);
        /* 4. half-step feed-forward */
        rmsnorm(n, x, e->n_ff2, T, D, D, EPS);
        swiglu(y, n, T, D, I, e->ff2.gate_w, e->ff2.gate_b, e->ff2.up_w, e->ff2.up_b, e->ff2.down_w, e->ff2.down_b, g, u);
        asm_saxpy(x, y, T * D, 0.5f);
        if (asr_debug && l == 0) { snprintf(ref, sizeof ref, "%s/enc_h1.f32", getenv("ASR_REF") ? getenv("ASR_REF") : "."); dbg_compare("enc_h1", x, T * D, ref); }
    }
    rmsnorm(n, x, m->enc_norm, T, D, D, EPS);
    if (asr_debug) { snprintf(ref, sizeof ref, "%s/enc_out.f32", getenv("ASR_REF") ? getenv("ASR_REF") : "."); dbg_compare("enc_out", n, T * D, ref); }
    afree(g); afree(u); afree(y); afree(q); afree(k); afree(v); afree(att); afree(pw); afree(cpad); afree(cv); afree(cs); afree(sn);
    return n;
}

/* ------------------------------------------------------------------ decoder */
int cohere_transcribe(asr_model *am, const float *pcm, size_t npcm, char *out, size_t outcap,
                      asr_token_cb cb, void *user, asr_timing *tm)
{
    cohere_t *m = am->impl;
    double t0 = now_s();
    out[0] = 0;
    size_t Tm, T;
    float *mel;
    if (getenv("ASR_FEATURES")) {            /* debug: inject reference features [T+1][128] */
        FILE *ff = fopen(getenv("ASR_FEATURES"), "rb"); fseek(ff, 0, SEEK_END); long sz = ftell(ff); fseek(ff, 0, SEEK_SET);
        Tm = sz / (128 * 4) - 1; mel = falloc((Tm + 1) * 128); if (fread(mel, 4, (Tm + 1) * 128, ff)) {} fclose(ff);
    } else mel = cohere_features(m, pcm, npcm, &Tm);
    if (!mel) return 0;
    if (asr_debug) { char ref[1024]; snprintf(ref, sizeof ref, "%s/features.f32", getenv("ASR_REF") ? getenv("ASR_REF") : "."); dbg_compare("features", mel, Tm * 128, ref); }
    double t1 = now_s();
    /* short bursts are fastest on the performance cores alone; sustained work uses every core */
    par_set_wide((double)Tm / 8.0 * (double)m->L * (double)m->D * (double)m->D > 3.0e9);
    float *sub = cohere_subsample(m, mel, Tm, &T); afree(mel);
    float *enc = cohere_encode(m, sub, T); afree(sub);

    int D = m->dD, H = m->dH, KV = m->dKV, hd = m->dhd, I = m->dI, L = m->dL;
    size_t Tp = (T + 7) & ~(size_t)7;
    float *encp = falloc(T * D);
    linear(encp, enc, T, m->D, m->bridge, NULL, D); afree(enc);
    /* cross-attention keys/values are computed once per utterance */
    float **ck = malloc(L * sizeof(float *)), **cvt = malloc(L * sizeof(float *));
    float *tmpv = falloc(T * D);
    for (int l = 0; l < L; l++) {
        dec_layer *d = &m->dec[l];
        ck[l] = falloc(T * D); cvt[l] = falloc((size_t)D * Tp);
        linear(ck[l], encp, T, D, d->ck, NULL, D);
        qk_norm_rope(ck[l], T, H, hd, d->ckn, NULL, NULL, 0);
        linear(tmpv, encp, T, D, d->cv, NULL, D);
        for (int c = 0; c < D; c++) for (size_t s = 0; s < T; s++) cvt[l][(size_t)c * Tp + s] = tmpv[s * D + c];
    }
    afree(tmpv); afree(encp);
    par_set_wide(0);                          /* decoding is memory-bound: extra cores only add heat */
    double t2 = now_s();

    int kvd = KV * hd;
    asr_meta *mt = &m->meta;
    int PB = mt->n_prompt > 1 ? mt->n_prompt : 1;            /* the prompt goes through as one batch */
    float *cs, *sn; rope_tables(hd, MAXTOK, &cs, &sn);
    float **sk = malloc(L * sizeof(float *)), **sv = malloc(L * sizeof(float *));
    for (int l = 0; l < L; l++) { sk[l] = falloc((size_t)MAXTOK * kvd); sv[l] = falloc((size_t)MAXTOK * kvd); }
    float *x = falloc((size_t)PB * D), *n = falloc((size_t)PB * D), *q = falloc((size_t)PB * D), *att = falloc((size_t)PB * D), *y = falloc((size_t)PB * D);
    float *g = falloc((size_t)PB * I), *u = falloc((size_t)PB * I), *logits = falloc(m->V), *p = falloc(MAXTOK + Tp + 16);
    int ntok = 0; size_t olen = 0; int started = 0;
    float sscale = 1.0f / sqrtf((float)hd);
    int toks[64]; int P = PB; for (int i = 0; i < PB; i++) toks[i] = mt->prompt[i];
    {   /* the last prompt token is the language tag; "auto" uses the model's <|unklang|> */
        int lid = meta_lang_id(mt, strcmp(asr_lang, "auto") ? asr_lang : "unklang");
        if (lid >= 0) toks[PB - 1] = lid;
        snprintf(asr_lang_detected, sizeof asr_lang_detected, "%s", asr_lang);
    }

    for (int pos = 0; pos + P <= MAXTOK; ) {
        /* decode P tokens at positions pos .. pos+P-1 (P = prompt length first, then 1 per step) */
        for (int r = 0; r < P; r++) w_row_f32(x + (size_t)r * D, m->emb, (size_t)toks[r] * D, D);
        for (int l = 0; l < L; l++) {
            dec_layer *d = &m->dec[l];
            /* causal self-attention with a key/value cache (grouped-query: H query heads share KV heads) */
            rmsnorm(n, x, d->n_self, P, D, D, EPS);
            float *kn = sk[l] + (size_t)pos * kvd, *vn = sv[l] + (size_t)pos * kvd;
            linear(q, n, P, D, d->sq, NULL, D);
            linear(kn, n, P, D, d->sk, NULL, kvd);
            linear(vn, n, P, D, d->sv, NULL, kvd);
            qk_norm_rope(q, P, H, hd, d->sqn, cs, sn, pos);
            qk_norm_rope(kn, P, KV, hd, d->skn, cs, sn, pos);
            memset(att, 0, (size_t)P * D * sizeof(float));
            for (int r = 0; r < P; r++) for (int h = 0; h < H; h++) {
                int kh = h / (H / KV), last = pos + r;
                const float *qh = q + (size_t)r * D + h * hd; float *ah = att + (size_t)r * D + h * hd;
                for (int s = 0; s <= last; s++) p[s] = asm_sdot(qh, sk[l] + (size_t)s * kvd + kh * hd, hd) * sscale;
                softmax_row(p, last + 1, (last + 8) & ~7);
                for (int s = 0; s <= last; s++) asm_saxpy(ah, sv[l] + (size_t)s * kvd + kh * hd, hd, p[s]);
            }
            linear(y, att, P, D, d->so, NULL, D);
            asm_saxpy(x, y, (size_t)P * D, 1.0f);
            /* cross-attention over the encoder frames */
            rmsnorm(n, x, d->n_cross, P, D, D, EPS);
            linear(q, n, P, D, d->cq, NULL, D);
            qk_norm_rope(q, P, H, hd, d->cqn, NULL, NULL, 0);
            for (int r = 0; r < P; r++) for (int h = 0; h < H; h++) {
                gemm(p, Tp, q + (size_t)r * D + h * hd, D, 1, ck[l] + h * hd, D, T, hd);
                for (size_t s = 0; s < T; s++) p[s] *= sscale;
                softmax_row(p, T, Tp);
                gemm(att + (size_t)r * D + h * hd, D, p, Tp, 1, cvt[l] + (size_t)h * hd * Tp, Tp, hd, Tp);
            }
            linear(y, att, P, D, d->co, NULL, D);
            asm_saxpy(x, y, (size_t)P * D, 1.0f);
            /* SwiGLU MLP */
            rmsnorm(n, x, d->n_ffn, P, D, D, EPS);
            swiglu(y, n, P, D, I, d->gate, NULL, d->up, NULL, d->down, NULL, g, u);
            asm_saxpy(x, y, (size_t)P * D, 1.0f);
        }
        pos += P;
        rmsnorm(n, x + (size_t)(P - 1) * D, m->dec_norm, 1, D, D, EPS);
        linear(logits, n, 1, D, m->emb, NULL, m->V);            /* tied output projection */
        int best = 0; for (int i = 1; i < m->V; i++) if (logits[i] > logits[best]) best = i;
        ntok++;
        if (best == mt->eos) break;
        if (!mt->special[best]) {
            const char *pc = mt->piece[best]; int pl = mt->piece_len[best];
            if (!started) { while (pl && *pc == ' ') { pc++; pl--; } if (pl) started = 1; }
            if (pl && olen + pl + 1 < outcap) { memcpy(out + olen, pc, pl); olen += pl; out[olen] = 0; if (cb) cb(pc, pl, user); }
        }
        toks[0] = best; P = 1;
    }
    double t3 = now_s();
    for (int l = 0; l < L; l++) { afree(ck[l]); afree(cvt[l]); afree(sk[l]); afree(sv[l]); }
    free(ck); free(cvt); free(sk); free(sv);
    afree(x); afree(n); afree(q); afree(att); afree(y); afree(g); afree(u); afree(logits); afree(p); afree(cs); afree(sn);
    if (tm) { tm->mel_s = t1 - t0; tm->enc_s = t2 - t1; tm->dec_s = t3 - t2; tm->total_s = t3 - t0; tm->n_tokens = ntok; tm->enc_frames = (int)T; }
    return (int)olen;
}
