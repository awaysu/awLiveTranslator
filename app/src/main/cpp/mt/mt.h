/* Opus-MT (Marian, CTranslate2 format) English -> Chinese translation. Plain C API. */
#ifndef AWAY_MT_H
#define AWAY_MT_H

#ifdef __cplusplus
extern "C" {
#endif

/* model_dir holds model.bin, config.json, shared_vocabulary.json, source.spm, target.spm.
 * threads = intra-op threads (<= 0 means 4). Returns NULL on failure with err filled. */
void *mt_load(const char *model_dir, int threads, char *err, int errcap);

/* Translates text_utf8 into out (NUL terminated, UTF-8). Returns the number of bytes written
 * (without the NUL), or -1 on error with err filled. Output that does not fit in outcap is an
 * error. Calls on one handle are serialised internally. */
int mt_translate(void *h, const char *text_utf8, char *out, int outcap, char *err, int errcap);

void mt_free(void *h);

#ifdef __cplusplus
}
#endif

#endif
