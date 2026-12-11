// On-device check for awaymt / awaymp3.
//   awaymt_test mt  <model_dir> <threads> <out.txt> [text ...]
//   awaymt_test mp3 <out.mp3>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "mp3.h"
#include "mt.h"

static double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static int run_mt(int argc, char **argv) {
  if (argc < 5) return 2;
  const char *dir = argv[2];
  int threads = atoi(argv[3]);
  FILE *fp = fopen(argv[4], "wb");
  if (!fp) { perror("fopen"); return 1; }
  std::vector<std::string> texts;
  for (int i = 5; i < argc; i++) texts.push_back(argv[i]);
  if (texts.empty()) {
    texts.push_back("Okay. Yes. We have completed the line validation for SMT. What about the firmware "
                    "version 1.028 release? It ships tomorrow. Thanks.");
    texts.push_back("Good morning everyone, let's get started with the weekly sync.");
  }
  char err[512] = {0};
  double t0 = now_ms();
  void *h = mt_load(dir, threads, err, sizeof(err));
  double t1 = now_ms();
  if (!h) { fprintf(stderr, "mt_load failed: %s\n", err); fclose(fp); return 1; }
  fprintf(fp, "threads=%d load_ms=%.0f\n", threads, t1 - t0);
  printf("threads=%d load_ms=%.0f\n", threads, t1 - t0);
  int rc = 0;
  for (int round = 0; round < 3; round++) {
    for (const std::string &t : texts) {
      char out[4096];
      double a = now_ms();
      int n = mt_translate(h, t.c_str(), out, sizeof(out), err, sizeof(err));
      double b = now_ms();
      if (n < 0) { fprintf(stderr, "mt_translate failed: %s\n", err); rc = 1; continue; }
      fprintf(fp, "round=%d ms=%.0f bytes=%d\nEN: %s\nZH: %s\n", round, b - a, n, t.c_str(), out);
      printf("round=%d ms=%.0f bytes=%d\n", round, b - a, n);
    }
  }
  // error paths must not throw
  char tiny[4];
  int n = mt_translate(h, "This buffer is far too small for the result.", tiny, sizeof(tiny), err, sizeof(err));
  fprintf(fp, "small-buffer rc=%d err=%s\n", n, err);
  n = mt_translate(h, "   ", tiny, sizeof(tiny), err, sizeof(err));
  fprintf(fp, "blank rc=%d\n", n);
  mt_free(h);
  err[0] = 0;
  void *bad = mt_load("/data/local/tmp/mt/does-not-exist", 2, err, sizeof(err));
  fprintf(fp, "bad-dir handle=%s err=%s\n", bad ? "non-null" : "null", err);
  if (bad) { mt_free(bad); rc = 1; }
  fclose(fp);
  return rc;
}

static int run_mp3(int argc, char **argv) {
  if (argc < 3) return 2;
  const int rate = 16000, secs = 3;
  std::vector<short> pcm(rate * secs);
  for (size_t i = 0; i < pcm.size(); i++)
    pcm[i] = static_cast<short>(12000.0 * sin(2.0 * M_PI * 440.0 * i / rate));
  void *h = mp3_open(argv[2], rate, 48);
  if (!h) { fprintf(stderr, "mp3_open failed\n"); return 1; }
  int rc = 0;
  for (size_t off = 0; off < pcm.size(); off += 1600)  // 100 ms blocks, like live capture
    if (mp3_write(h, pcm.data() + off, 1600) != 0) rc = 1;
  mp3_close(h);
  printf("mp3 rc=%d\n", rc);
  return rc;
}

int main(int argc, char **argv) {
  if (argc >= 2 && !strcmp(argv[1], "mt")) return run_mt(argc, argv);
  if (argc >= 2 && !strcmp(argv[1], "mp3")) return run_mp3(argc, argv);
  fprintf(stderr, "usage: %s mt <model_dir> <threads> <out.txt> [text ...] | mp3 <out.mp3>\n", argv[0]);
  return 2;
}
