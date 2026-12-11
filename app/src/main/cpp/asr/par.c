/* par.c -- small spin-waiting thread pool (Android / Linux port of the Win32 original).
   One worker per CPU. Threads are NOT pinned on Android: the scheduler moves an app between
   cpusets (top-app / foreground / background) at any time, a pinned worker would be stuck on
   a core it may no longer use, and unpinned measured faster on a Pixel 10 anyway
   (set ASR_PIN=1 to pin, fastest cores first).
   Workers busy-wait briefly between jobs so the many sub-millisecond matrix products of a
   decoder step are dispatched in microseconds, then go to sleep.
   "wide = 0" uses every core except the slowest cluster (the little cores of a phone SoC
   only slow a short burst down); "wide = 1" uses all of them. */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "asr.h"

#define MAXT 32
#define SPIN_ITERS 20000             /* roughly a millisecond of spinning before sleeping */

#if defined(__aarch64__)
#define cpu_relax() __asm__ __volatile__("yield")
#elif defined(__x86_64__) || defined(__i386__)
#define cpu_relax() __builtin_ia32_pause()
#else
#define cpu_relax() ((void)0)
#endif

typedef struct {
    pthread_t th; pthread_mutex_t mu; pthread_cond_t cv;
    atomic_int sleeping; atomic_llong gen; int tid, cpu; char pad[64];
} worker_t;

static worker_t W[MAXT];
static int n_threads = 1, n_perf = 1, n_active = 1, fixed_threads;
static atomic_llong job_next;
static atomic_int job_pending;
static long long job_n, job_chunk;
static par_fn job_fn; static void *job_ctx;
static __thread int in_par;
static int inited, cpu0 = -1;
static cpu_set_t full_mask; static int have_full_mask;

static void pin(int cpu)
{
    if (cpu < 0) return;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    sched_setaffinity(0, sizeof s, &s);          /* may be refused (cpusets): then the thread just floats */
}

static void run_chunks(int tid)
{
    for (;;) {
        long long i0 = atomic_fetch_add(&job_next, job_chunk);
        if (i0 >= job_n) break;
        long long i1 = i0 + job_chunk; if (i1 > job_n) i1 = job_n;
        job_fn(i0, i1, tid, job_ctx);
    }
}

static void *worker_main(void *arg)
{
    worker_t *w = arg; long long seen = 0;
    pin(w->cpu);
    in_par = 1;
    for (;;) {
        int spins = 0;
        while (atomic_load(&w->gen) == seen) {
            cpu_relax();
            if (++spins > SPIN_ITERS) {
                pthread_mutex_lock(&w->mu);
                atomic_store(&w->sleeping, 1);
                while (atomic_load(&w->gen) == seen) pthread_cond_wait(&w->cv, &w->mu);
                atomic_store(&w->sleeping, 0);
                pthread_mutex_unlock(&w->mu);
                spins = 0;
            }
        }
        seen = atomic_load(&w->gen);
        run_chunks(w->tid);
        atomic_fetch_sub(&job_pending, 1);
    }
    return NULL;
}

int par_threads(void) { return n_threads; }
int par_active(void) { return n_active; }

void par_set_wide(int wide)
{
    if (!inited) par_init(0);
    if (fixed_threads) return;
    n_active = wide ? n_threads : n_perf;
}

static long read_long(const char *fmt, int cpu)
{
    char path[128]; snprintf(path, sizeof path, fmt, cpu);
    FILE *f = fopen(path, "r"); if (!f) return -1;
    long v = -1; if (fscanf(f, "%ld", &v) != 1) v = -1;
    fclose(f); return v;
}

void par_init(int nthreads)
{
    if (inited) return;
    inited = 1;
    int want_pin = getenv("ASR_PIN") != NULL;
    have_full_mask = sched_getaffinity(0, sizeof full_mask, &full_mask) == 0;
    int cpus[MAXT]; long cls[MAXT]; int nc = 0;
    long ncpu = sysconf(_SC_NPROCESSORS_CONF); if (ncpu < 1) ncpu = 1;
    for (int i = 0; i < ncpu && nc < MAXT; i++) {
        /* every CPU counts, not just those in today's affinity mask: the app may have been
           started in a restricted cpuset and be moved to the full one a moment later */
        long cap = read_long("/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
        if (cap < 0) cap = read_long("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        cpus[nc] = i; cls[nc] = cap < 0 ? 0 : cap; nc++;
    }
    if (nc == 0) { cpus[0] = 0; cls[0] = 0; nc = 1; }
    for (int i = 1; i < nc; i++)            /* stable insertion sort: fastest first */
        for (int j = i; j > 0 && cls[j] > cls[j - 1]; j--) {
            long t = cls[j]; cls[j] = cls[j - 1]; cls[j - 1] = t; int c = cpus[j]; cpus[j] = cpus[j - 1]; cpus[j - 1] = c;
        }
    /* performance set = everything above the slowest cluster (all cores when there is one cluster) */
    int np = 0; for (int i = 0; i < nc; i++) if (cls[i] > cls[nc - 1]) np++;
    if (np == 0) np = nc;
    const char *env = getenv("ASR_THREADS");
    if (nthreads <= 0 && env) nthreads = atoi(env);
    if (nthreads > 0) { fixed_threads = 1; if (nthreads > MAXT) nthreads = MAXT; n_threads = n_perf = n_active = nthreads; }
    else { n_threads = nc; n_perf = np; n_active = np; }
    if (want_pin) cpu0 = cpus[0];
    for (int i = 1; i < n_threads; i++) {
        W[i].tid = i; W[i].cpu = want_pin ? cpus[i % nc] : -1;
        pthread_mutex_init(&W[i].mu, NULL); pthread_cond_init(&W[i].cv, NULL);
        pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 1 << 20);
        pthread_create(&W[i].th, &at, worker_main, &W[i]);
        pthread_attr_destroy(&at);
    }
}

/* run fn over [0, n) in dynamically claimed chunks; the caller is worker 0 */
void par_for(long long n, long long chunk, par_fn fn, void *ctx)
{
    if (n <= 0) return;
    if (chunk < 1) chunk = 1;
    if (!inited) par_init(0);
    if (in_par || n_active == 1 || n <= chunk) { fn(0, n, 0, ctx); return; }
    in_par = 1;
    int na = n_active;
    job_fn = fn; job_ctx = ctx; job_n = n; job_chunk = chunk;
    atomic_store(&job_next, 0);
    atomic_store(&job_pending, na - 1);
    for (int i = 1; i < na; i++) {
        atomic_fetch_add(&W[i].gen, 1);
        if (atomic_load(&W[i].sleeping)) { pthread_mutex_lock(&W[i].mu); pthread_cond_signal(&W[i].cv); pthread_mutex_unlock(&W[i].mu); }
    }
    run_chunks(0);
    /* workers that lost their core must get it back: after a short spin, give ours away */
    for (int spins = 0; atomic_load(&job_pending); ) { if (++spins < 4000) cpu_relax(); else sched_yield(); }
    in_par = 0;
}

/* a thread that is about to run inference becomes "worker 0": pin it to the fastest core
   for the duration, then give it back its full affinity */
void par_enter(void)
{
    if (!inited) par_init(0);
    pin(cpu0);
}
void par_leave(void)
{
    if (cpu0 >= 0 && have_full_mask) sched_setaffinity(0, sizeof full_mask, &full_mask);
}
