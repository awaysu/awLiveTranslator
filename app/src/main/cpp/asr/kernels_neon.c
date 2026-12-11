/* kernels_neon.c -- ARM64 NEON versions of the numeric kernels (the desktop engine has them
   in x86-64 AVX2 assembly, kernels.asm). Same names and contracts, so core.c / cohere.c are
   shared with the desktop build. "n8" arguments are multiples of 8. */
#include <arm_neon.h>
#include "asr.h"

typedef float32x4_t v4;
#define LD(p)      vld1q_f32(p)
#define LD_BF16(p) vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16))      /* bfloat16 = top half of a float32 */
#define LD_F16(p)  vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)))
#define FMA(acc, a, b) vfmaq_f32(acc, a, b)
#define ROW(p, k, stride) ((const float *)((const char *)(p) + (ptrdiff_t)(k) * (stride)))
#define ROW16(p, k, stride) ((const uint16_t *)((const char *)(p) + (ptrdiff_t)(k) * (stride)))

/* ---------------------------------------------------------------- exp */
static inline v4 vexpq(v4 x)        /* Cephes-style, ~1e-7 relative error */
{
    x = vminq_f32(x, vdupq_n_f32(88.3762626647949f));
    x = vmaxq_f32(x, vdupq_n_f32(-87.3365478515625f));
    v4 n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    x = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    x = vfmsq_f32(x, n, vdupq_n_f32(-2.12194440e-4f));
    v4 r2 = vmulq_f32(x, x);
    v4 p = vdupq_n_f32(1.9875691500e-4f);
    p = FMA(vdupq_n_f32(1.3981999507e-3f), p, x);
    p = FMA(vdupq_n_f32(8.3334519073e-3f), p, x);
    p = FMA(vdupq_n_f32(4.1665795894e-2f), p, x);
    p = FMA(vdupq_n_f32(1.6666665459e-1f), p, x);
    p = FMA(vdupq_n_f32(5.0000001201e-1f), p, x);
    p = vaddq_f32(FMA(x, p, r2), vdupq_n_f32(1.0f));
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}
static inline v4 vsigmoidq(v4 x) { return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), vexpq(vnegq_f32(x)))); }

/* ---------------------------------------------------------------- dot products */
float asm_sdot(const float *a, const float *b, size_t n)
{
    v4 s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0; size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = FMA(s0, LD(a + i), LD(b + i));           s1 = FMA(s1, LD(a + i + 4), LD(b + i + 4));
        s2 = FMA(s2, LD(a + i + 8), LD(b + i + 8));   s3 = FMA(s3, LD(a + i + 12), LD(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = FMA(s0, LD(a + i), LD(b + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

/* out[0..3] = a0 . b{0..3}, out[4..7] = a1 . b{0..3};  b{k} = b + k*bstride (float rows).
   a0/a1 are float32 or 16-bit weight rows (LDA / AT). 16 FMA chains, 8 elements per pass. */
#define DOT2X4(NAME, AT, LDA)                                                                   \
void NAME(const AT *a0, const AT *a1, const float *b, ptrdiff_t bs, size_t n, float *out)       \
{                                                                                               \
    const float *b0 = b, *b1 = ROW(b, 1, bs), *b2 = ROW(b, 2, bs), *b3 = ROW(b, 3, bs);         \
    v4 z = vdupq_n_f32(0);                                                                      \
    v4 c0 = z, c1 = z, c2 = z, c3 = z, c4 = z, c5 = z, c6 = z, c7 = z;                          \
    v4 d0 = z, d1 = z, d2 = z, d3 = z, d4 = z, d5 = z, d6 = z, d7 = z;                          \
    n &= ~(size_t)7;                                                                            \
    for (size_t i = 0; i < n; i += 8) {                                                         \
        v4 x0 = LDA(a0 + i), x1 = LDA(a1 + i), y0 = LDA(a0 + i + 4), y1 = LDA(a1 + i + 4), t;   \
        t = LD(b0 + i);     c0 = FMA(c0, x0, t); c4 = FMA(c4, x1, t);                           \
        t = LD(b1 + i);     c1 = FMA(c1, x0, t); c5 = FMA(c5, x1, t);                           \
        t = LD(b2 + i);     c2 = FMA(c2, x0, t); c6 = FMA(c6, x1, t);                           \
        t = LD(b3 + i);     c3 = FMA(c3, x0, t); c7 = FMA(c7, x1, t);                           \
        t = LD(b0 + i + 4); d0 = FMA(d0, y0, t); d4 = FMA(d4, y1, t);                           \
        t = LD(b1 + i + 4); d1 = FMA(d1, y0, t); d5 = FMA(d5, y1, t);                           \
        t = LD(b2 + i + 4); d2 = FMA(d2, y0, t); d6 = FMA(d6, y1, t);                           \
        t = LD(b3 + i + 4); d3 = FMA(d3, y0, t); d7 = FMA(d7, y1, t);                           \
    }                                                                                           \
    out[0] = vaddvq_f32(vaddq_f32(c0, d0)); out[1] = vaddvq_f32(vaddq_f32(c1, d1));             \
    out[2] = vaddvq_f32(vaddq_f32(c2, d2)); out[3] = vaddvq_f32(vaddq_f32(c3, d3));             \
    out[4] = vaddvq_f32(vaddq_f32(c4, d4)); out[5] = vaddvq_f32(vaddq_f32(c5, d5));             \
    out[6] = vaddvq_f32(vaddq_f32(c6, d6)); out[7] = vaddvq_f32(vaddq_f32(c7, d7));             \
}
DOT2X4(asm_dot2x4, float, LD)
DOT2X4(asm_dot2x4_bf16, uint16_t, LD_BF16)
DOT2X4(asm_dot2x4_f16, uint16_t, LD_F16)

/* out[k] = a . (b + k*bstride), k = 0..3;  a is float32, the b rows are float32 or 16-bit.
   This is the per-token "gemv" kernel of the decoder: 16 elements per pass, 16 chains. */
#define DOT1X4(NAME, BT, LDB, BROW)                                                             \
void NAME(const float *a, const BT *b, ptrdiff_t bs, size_t n, float *out)                      \
{                                                                                               \
    const BT *b0 = b, *b1 = BROW(b, 1, bs), *b2 = BROW(b, 2, bs), *b3 = BROW(b, 3, bs);         \
    v4 z = vdupq_n_f32(0);                                                                      \
    v4 c0 = z, c1 = z, c2 = z, c3 = z, d0 = z, d1 = z, d2 = z, d3 = z;                          \
    v4 e0 = z, e1 = z, e2 = z, e3 = z, f0 = z, f1 = z, f2 = z, f3 = z;                          \
    n &= ~(size_t)7;                                                                            \
    size_t i = 0;                                                                               \
    for (; i + 16 <= n; i += 16) {                                                              \
        __builtin_prefetch((const char *)(b0 + i) + 4 * bs);                                    \
        v4 x0 = LD(a + i), x1 = LD(a + i + 4), x2 = LD(a + i + 8), x3 = LD(a + i + 12);         \
        c0 = FMA(c0, x0, LDB(b0 + i));      d0 = FMA(d0, x1, LDB(b0 + i + 4));                  \
        e0 = FMA(e0, x2, LDB(b0 + i + 8));  f0 = FMA(f0, x3, LDB(b0 + i + 12));                 \
        c1 = FMA(c1, x0, LDB(b1 + i));      d1 = FMA(d1, x1, LDB(b1 + i + 4));                  \
        e1 = FMA(e1, x2, LDB(b1 + i + 8));  f1 = FMA(f1, x3, LDB(b1 + i + 12));                 \
        c2 = FMA(c2, x0, LDB(b2 + i));      d2 = FMA(d2, x1, LDB(b2 + i + 4));                  \
        e2 = FMA(e2, x2, LDB(b2 + i + 8));  f2 = FMA(f2, x3, LDB(b2 + i + 12));                 \
        c3 = FMA(c3, x0, LDB(b3 + i));      d3 = FMA(d3, x1, LDB(b3 + i + 4));                  \
        e3 = FMA(e3, x2, LDB(b3 + i + 8));  f3 = FMA(f3, x3, LDB(b3 + i + 12));                 \
    }                                                                                           \
    for (; i < n; i += 8) {                                                                     \
        v4 x0 = LD(a + i), x1 = LD(a + i + 4);                                                  \
        c0 = FMA(c0, x0, LDB(b0 + i)); d0 = FMA(d0, x1, LDB(b0 + i + 4));                       \
        c1 = FMA(c1, x0, LDB(b1 + i)); d1 = FMA(d1, x1, LDB(b1 + i + 4));                       \
        c2 = FMA(c2, x0, LDB(b2 + i)); d2 = FMA(d2, x1, LDB(b2 + i + 4));                       \
        c3 = FMA(c3, x0, LDB(b3 + i)); d3 = FMA(d3, x1, LDB(b3 + i + 4));                       \
    }                                                                                           \
    out[0] = vaddvq_f32(vaddq_f32(vaddq_f32(c0, d0), vaddq_f32(e0, f0)));                       \
    out[1] = vaddvq_f32(vaddq_f32(vaddq_f32(c1, d1), vaddq_f32(e1, f1)));                       \
    out[2] = vaddvq_f32(vaddq_f32(vaddq_f32(c2, d2), vaddq_f32(e2, f2)));                       \
    out[3] = vaddvq_f32(vaddq_f32(vaddq_f32(c3, d3), vaddq_f32(e3, f3)));                       \
}
DOT1X4(asm_dot1x4, float, LD, ROW)
DOT1X4(asm_dot1x4_bf16, uint16_t, LD_BF16, ROW16)
DOT1X4(asm_dot1x4_f16, uint16_t, LD_F16, ROW16)

/* y0 += sum_k c0[k] * x_k ;  y1 += sum_k c1[k] * x_k ;  x_k = x + k*xstride   (attention scores) */
void asm_axpy4x2(float *y0, float *y1, const float *x, ptrdiff_t xs, size_t n8, const float *c0, const float *c1)
{
    const float *x0 = x, *x1 = ROW(x, 1, xs), *x2 = ROW(x, 2, xs), *x3 = ROW(x, 3, xs);
    v4 a0 = vdupq_n_f32(c0[0]), a1 = vdupq_n_f32(c0[1]), a2 = vdupq_n_f32(c0[2]), a3 = vdupq_n_f32(c0[3]);
    v4 b0 = vdupq_n_f32(c1[0]), b1 = vdupq_n_f32(c1[1]), b2 = vdupq_n_f32(c1[2]), b3 = vdupq_n_f32(c1[3]);
    n8 &= ~(size_t)7;
    for (size_t i = 0; i < n8; i += 4) {
        v4 p = LD(y0 + i), q = LD(y1 + i), t;
        t = LD(x0 + i); p = FMA(p, a0, t); q = FMA(q, b0, t);
        t = LD(x1 + i); p = FMA(p, a1, t); q = FMA(q, b1, t);
        t = LD(x2 + i); p = FMA(p, a2, t); q = FMA(q, b2, t);
        t = LD(x3 + i); p = FMA(p, a3, t); q = FMA(q, b3, t);
        vst1q_f32(y0 + i, p); vst1q_f32(y1 + i, q);
    }
}

/* ---------------------------------------------------------------- vector updates */
void asm_saxpy(float *y, const float *x, size_t n, float s)          /* y += s*x */
{
    v4 vs = vdupq_n_f32(s); size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(y + i, FMA(LD(y + i), LD(x + i), vs));
        vst1q_f32(y + i + 4, FMA(LD(y + i + 4), LD(x + i + 4), vs));
    }
    for (; i < n; i++) y[i] += s * x[i];
}

void asm_vmuladd(float *y, const float *a, const float *b, size_t n) /* y += a*b */
{
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(y + i, FMA(LD(y + i), LD(a + i), LD(b + i)));
        vst1q_f32(y + i + 4, FMA(LD(y + i + 4), LD(a + i + 4), LD(b + i + 4)));
    }
    for (; i < n; i++) y[i] += a[i] * b[i];
}

void asm_scale_mul(float *y, const float *x, const float *w, size_t n, float s)   /* y = x*w*s */
{
    v4 vs = vdupq_n_f32(s); size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vmulq_f32(vmulq_f32(vs, LD(x + i)), LD(w + i)));
    for (; i < n; i++) y[i] = s * x[i] * w[i];
}

void asm_scale(float *x, size_t n8, float s)
{
    v4 vs = vdupq_n_f32(s);
    for (size_t i = 0; i < n8; i += 4) vst1q_f32(x + i, vmulq_f32(vs, LD(x + i)));
}

float asm_vmax(const float *x, size_t n8)
{
    v4 m = LD(x);
    for (size_t i = 4; i < n8; i += 4) m = vmaxq_f32(m, LD(x + i));
    return vmaxvq_f32(m);
}

float asm_exp_sum(float *x, size_t n8, float mx)      /* x = exp(x - mx), returns the sum */
{
    v4 vm = vdupq_n_f32(mx), sum = vdupq_n_f32(0);
    for (size_t i = 0; i < n8; i += 4) {
        v4 e = vexpq(vsubq_f32(LD(x + i), vm));
        vst1q_f32(x + i, e); sum = vaddq_f32(sum, e);
    }
    return vaddvq_f32(sum);
}

/* ---------------------------------------------------------------- activations */
void asm_vexp(float *x, size_t n8) { for (size_t i = 0; i < n8; i += 4) vst1q_f32(x + i, vexpq(LD(x + i))); }

void asm_silu(float *x, size_t n8)                    /* x * sigmoid(x) */
{
    for (size_t i = 0; i < n8; i += 4) { v4 v = LD(x + i); vst1q_f32(x + i, vmulq_f32(v, vsigmoidq(v))); }
}

void asm_silu_mul(float *g, const float *u, size_t n8)    /* g = silu(g) * u   (SwiGLU gate) */
{
    for (size_t i = 0; i < n8; i += 4) { v4 v = LD(g + i); vst1q_f32(g + i, vmulq_f32(vmulq_f32(v, vsigmoidq(v)), LD(u + i))); }
}

void asm_glu(float *a, const float *b, size_t n8)     /* a = a * sigmoid(b) */
{
    for (size_t i = 0; i < n8; i += 4) vst1q_f32(a + i, vmulq_f32(LD(a + i), vsigmoidq(LD(b + i))));
}

void asm_gelu(float *x, size_t n8)                    /* 0.5 x (1 + erf(x / sqrt 2)), Abramowitz-Stegun 7.1.26 */
{
    const v4 one = vdupq_n_f32(1.0f);
    for (size_t i = 0; i < n8; i += 4) {
        v4 v = LD(x + i), z = vmulq_n_f32(v, 0.70710678118654752f), az = vabsq_f32(z);
        v4 e = vexpq(vnegq_f32(vmulq_f32(az, az)));
        v4 t = vdivq_f32(one, FMA(one, az, vdupq_n_f32(0.3275911f)));
        v4 p = vdupq_n_f32(1.061405429f);
        p = FMA(vdupq_n_f32(-1.453152027f), p, t);
        p = FMA(vdupq_n_f32(1.421413741f), p, t);
        p = FMA(vdupq_n_f32(-0.284496736f), p, t);
        p = FMA(vdupq_n_f32(0.254829592f), p, t);
        v4 erf = vsubq_f32(one, vmulq_f32(vmulq_f32(p, t), e));
        uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(z), vdupq_n_u32(0x80000000u));
        erf = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(erf), sign));
        vst1q_f32(x + i, vmulq_f32(vmulq_n_f32(vaddq_f32(one, erf), 0.5f), v));
    }
}

/* ---------------------------------------------------------------- 16-bit -> float32 */
void asm_bf16_to_f32(float *dst, const uint16_t *src, size_t n8)
{
    for (size_t i = 0; i < n8; i += 4) vst1q_f32(dst + i, LD_BF16(src + i));
}
void asm_f16_to_f32(float *dst, const uint16_t *src, size_t n8)
{
    for (size_t i = 0; i < n8; i += 4) vst1q_f32(dst + i, LD_F16(src + i));
}
