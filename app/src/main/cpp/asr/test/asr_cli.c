/* asr_cli.c -- command-line check of the engine on a device:
     asr_cli <model dir> <wav> [repeat]                                                       */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../asr.h"

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: asr_cli <model dir> <wav> [repeat]\n"); return 2; }
    int rep = argc > 3 ? atoi(argv[3]) : 1;
    par_init(0);
    double t0 = now_s();
    asr_model *m = cohere_load(argv[1]);
    printf("load %.2f s, threads %d (perf %d)\n", now_s() - t0, par_threads(), par_active());
    size_t n; float *pcm = wav_read(argv[2], &n);
    printf("audio %.2f s\n", n / 16000.0);
    char *out = malloc(65536);
    for (int r = 0; r < rep; r++) {
        asr_timing tm = {0};
        par_enter();
        m->transcribe(m, pcm, n, out, 65536, NULL, NULL, &tm);
        par_leave();
        printf("[%d] mel %.3f enc %.3f dec %.3f total %.3f s  tokens %d  frames %d  rtf %.3f\n%s\n", r,
               tm.mel_s, tm.enc_s, tm.dec_s, tm.total_s, tm.n_tokens, tm.enc_frames, tm.total_s / (n / 16000.0), out);
    }
    return 0;
}
