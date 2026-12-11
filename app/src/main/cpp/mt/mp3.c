#include "mp3.h"

#include <stdio.h>
#include <stdlib.h>

#include "lame.h"

#define MP3_CHUNK 8192 /* samples per lame call */
/* worst case from lame.h: 1.25 * samples + 7200 */
#define MP3_BUF (MP3_CHUNK + MP3_CHUNK / 4 + 7200)

typedef struct {
  lame_global_flags *lame;
  FILE *fp;
  int failed;
  unsigned char buf[MP3_BUF];
} Mp3;

void *mp3_open(const char *path, int sample_rate, int kbps) {
  Mp3 *m;
  if (!path || sample_rate <= 0 || kbps <= 0) return NULL;
  m = (Mp3 *)calloc(1, sizeof(Mp3));
  if (!m) return NULL;
  m->lame = lame_init();
  if (!m->lame) goto fail;
  lame_set_in_samplerate(m->lame, sample_rate);
  lame_set_num_channels(m->lame, 1);
  lame_set_mode(m->lame, MONO);
  lame_set_VBR(m->lame, vbr_off);
  lame_set_brate(m->lame, kbps);
  lame_set_quality(m->lame, 5);
  /* No Xing/Info frame: it would need a seek back to the start of the file on close. */
  lame_set_bWriteVbrTag(m->lame, 0);
  if (lame_init_params(m->lame) < 0) goto fail;
  m->fp = fopen(path, "wb");
  if (!m->fp) goto fail;
  return m;
fail:
  if (m->lame) lame_close(m->lame);
  free(m);
  return NULL;
}

int mp3_write(void *h, const short *pcm, int n) {
  Mp3 *m = (Mp3 *)h;
  if (!m || m->failed || n < 0 || (n > 0 && !pcm)) return -1;
  while (n > 0) {
    int take = n < MP3_CHUNK ? n : MP3_CHUNK;
    int got = lame_encode_buffer(m->lame, pcm, pcm, take, m->buf, MP3_BUF);
    if (got < 0 || (got > 0 && fwrite(m->buf, 1, (size_t)got, m->fp) != (size_t)got)) {
      m->failed = 1;
      return -1;
    }
    pcm += take;
    n -= take;
  }
  return 0;
}

void mp3_close(void *h) {
  Mp3 *m = (Mp3 *)h;
  if (!m) return;
  if (!m->failed) {
    int got = lame_encode_flush(m->lame, m->buf, MP3_BUF);
    if (got > 0) fwrite(m->buf, 1, (size_t)got, m->fp);
  }
  fclose(m->fp);
  lame_close(m->lame);
  free(m);
}
