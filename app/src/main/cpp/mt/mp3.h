/* Mono MP3 writer on top of LAME. Plain C API. */
#ifndef AWAY_MP3_H
#define AWAY_MP3_H

#ifdef __cplusplus
extern "C" {
#endif

/* Creates/truncates path. CBR at kbps, mono, 16-bit input at sample_rate. NULL on failure. */
void *mp3_open(const char *path, int sample_rate, int kbps);

/* Encodes n samples. Returns 0 on success, -1 on error. */
int mp3_write(void *h, const short *pcm, int n);

/* Flushes the encoder, closes the file and frees the handle. */
void mp3_close(void *h);

#ifdef __cplusplus
}
#endif

#endif
