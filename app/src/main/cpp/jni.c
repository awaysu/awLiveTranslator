/* jni.c -- Java entry points of libawaylt.so (class cc.awaysu.livetranslator.Native).
   Text crosses the boundary as UTF-8 byte arrays: JNI strings are "modified UTF-8" and
   would mangle characters outside the basic plane.

   The ASR engine keeps global state and a thread pool whose "worker 0" is the caller, so
   every asr* call must come from the same thread (AsrEngine.kt owns that thread). */
#include <jni.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "asr/asr.h"
#include "mt/mt.h"
#include "mt/mp3.h"

extern __thread jmp_buf *asr_die_jmp;
extern char asr_die_msg[512];
int zh_s2t_load_file(const char *path);

#define JFN(ret, name) JNIEXPORT ret JNICALL Java_cc_awaysu_livetranslator_Native_##name

static void throw_msg(JNIEnv *env, const char *msg)
{
    jclass c = (*env)->FindClass(env, "java/lang/RuntimeException");
    if (c) (*env)->ThrowNew(env, c, msg && msg[0] ? msg : "native error");
}

static jbyteArray to_bytes(JNIEnv *env, const char *s, size_t n)
{
    jbyteArray a = (*env)->NewByteArray(env, (jsize)n);
    if (a && n) (*env)->SetByteArrayRegion(env, a, 0, (jsize)n, (const jbyte *)s);
    return a;
}

/* malloc'd NUL-terminated copy of a Java byte[] */
static char *from_bytes(JNIEnv *env, jbyteArray a)
{
    jsize n = a ? (*env)->GetArrayLength(env, a) : 0;
    char *s = malloc((size_t)n + 1);
    if (n) (*env)->GetByteArrayRegion(env, a, 0, n, (jbyte *)s);
    s[n] = 0;
    return s;
}

/* ------------------------------------------------------------------ ASR */
/* Starts the thread pool and loads the Simplified -> Traditional table; returns its size. */
JFN(jint, asrInit)(JNIEnv *env, jclass cls, jstring s2tPath)
{
    (void)cls;
    par_init(0);
    const char *p = (*env)->GetStringUTFChars(env, s2tPath, NULL);
    int n = p && p[0] ? zh_s2t_load_file(p) : 0;
    (*env)->ReleaseStringUTFChars(env, s2tPath, p);
    return n;
}

JFN(jlong, asrLoad)(JNIEnv *env, jclass cls, jstring dir)
{
    (void)cls;
    const char *d = (*env)->GetStringUTFChars(env, dir, NULL);
    asr_model *volatile m = NULL; jmp_buf jb;
    if (setjmp(jb)) { asr_die_jmp = NULL; (*env)->ReleaseStringUTFChars(env, dir, d); throw_msg(env, asr_die_msg); return 0; }
    asr_die_jmp = &jb;
    m = cohere_load(d);
    asr_die_jmp = NULL;
    (*env)->ReleaseStringUTFChars(env, dir, d);
    if (!m) throw_msg(env, "model load failed");
    return (jlong)(intptr_t)m;
}

/* 16 kHz mono float PCM -> UTF-8 text. lang: "en", "zh", ...; hant: rewrite Chinese to Traditional. */
JFN(jbyteArray, asrTranscribe)(JNIEnv *env, jclass cls, jlong handle, jfloatArray pcm, jint n, jstring lang, jboolean hant)
{
    (void)cls;
    asr_model *m = (asr_model *)(intptr_t)handle;
    if (!m || !pcm || n <= 0) { throw_msg(env, "bad arguments"); return NULL; }
    const char *lg = (*env)->GetStringUTFChars(env, lang, NULL);
    char l[16]; asr_lang_norm(lg ? lg : "en", l);
    (*env)->ReleaseStringUTFChars(env, lang, lg);
    if (!asr_lang_ok(m, l)) { throw_msg(env, "language not supported by this model"); return NULL; }

    float *volatile buf = malloc(((size_t)n + 16) * sizeof(float));
    char *volatile raw = malloc(65536), *volatile out = malloc(131072);
    (*env)->GetFloatArrayRegion(env, pcm, 0, n, buf);
    raw[0] = 0; out[0] = 0;
    jmp_buf jb;
    if (setjmp(jb)) {
        asr_die_jmp = NULL; par_leave();
        free(buf); free(raw); free(out);
        throw_msg(env, asr_die_msg); return NULL;
    }
    asr_die_jmp = &jb;
    memcpy(asr_lang, l, sizeof l);
    par_enter();
    asr_timing tm = {0};
    m->transcribe(m, buf, (size_t)n, raw, 65536, NULL, NULL, &tm);
    par_leave();
    asr_die_jmp = NULL;
    const char *res = raw;
    if (hant) { size_t o = 0; zh_s2t(raw, strlen(raw), 1, out, 131072, &o); res = out; }
    jbyteArray a = to_bytes(env, res, strlen(res));
    free(buf); free(raw); free(out);
    return a;
}

/* Simplified -> Traditional (Taiwan) for arbitrary text; safe from any thread once asrInit ran. */
JFN(jbyteArray, s2t)(JNIEnv *env, jclass cls, jbyteArray text)
{
    (void)cls;
    char *in = from_bytes(env, text);
    size_t n = strlen(in), cap = n * 3 + 64, o = 0;
    char *out = malloc(cap);
    zh_s2t(in, n, 1, out, cap, &o);
    jbyteArray a = to_bytes(env, out, o);
    free(in); free(out);
    return a;
}

/* ------------------------------------------------------------------ Opus-MT */
JFN(jlong, mtLoad)(JNIEnv *env, jclass cls, jstring dir, jint threads)
{
    (void)cls;
    const char *d = (*env)->GetStringUTFChars(env, dir, NULL);
    char err[512] = "";
    void *h = mt_load(d, threads, err, sizeof err);
    (*env)->ReleaseStringUTFChars(env, dir, d);
    if (!h) throw_msg(env, err[0] ? err : "Opus-MT load failed");
    return (jlong)(intptr_t)h;
}

JFN(jbyteArray, mtTranslate)(JNIEnv *env, jclass cls, jlong handle, jbyteArray text)
{
    (void)cls;
    char *in = from_bytes(env, text);
    size_t cap = strlen(in) * 8 + 4096;
    char *out = malloc(cap); char err[512] = "";
    int n = mt_translate((void *)(intptr_t)handle, in, out, (int)cap, err, sizeof err);
    jbyteArray a = NULL;
    if (n < 0) throw_msg(env, err[0] ? err : "translation failed"); else a = to_bytes(env, out, (size_t)n);
    free(in); free(out);
    return a;
}

JFN(void, mtFree)(JNIEnv *env, jclass cls, jlong handle)
{
    (void)env; (void)cls;
    if (handle) mt_free((void *)(intptr_t)handle);
}

/* ------------------------------------------------------------------ MP3 */
JFN(jlong, mp3Open)(JNIEnv *env, jclass cls, jstring path, jint rate, jint kbps)
{
    (void)cls;
    const char *p = (*env)->GetStringUTFChars(env, path, NULL);
    void *h = mp3_open(p, rate, kbps);
    (*env)->ReleaseStringUTFChars(env, path, p);
    return (jlong)(intptr_t)h;
}

JFN(jint, mp3Write)(JNIEnv *env, jclass cls, jlong handle, jshortArray pcm, jint n)
{
    (void)cls;
    if (!handle || n <= 0) return -1;
    jshort *s = (*env)->GetShortArrayElements(env, pcm, NULL);
    int r = mp3_write((void *)(intptr_t)handle, s, n);
    (*env)->ReleaseShortArrayElements(env, pcm, s, JNI_ABORT);
    return r;
}

JFN(void, mp3Close)(JNIEnv *env, jclass cls, jlong handle)
{
    (void)env; (void)cls;
    if (handle) mp3_close((void *)(intptr_t)handle);
}
