// Same static partition, row order and sum as bench.rs. No process or I/O timing.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { const double *x, *y; double rho; } Pair;
typedef struct { int lo, hi; } Block;
static int T;
static Pair *pairs;
static double *scores;

static void *kernel(void *arg) {
    const Block job = *(Block *)arg;
    const double a = .025, b = .96, c = 1. - a - b;
    for (int k = job.lo; k < job.hi; ++k) {
        const Pair p = pairs[k];
        double xx = 1., yy = 1., xy = p.rho, sum = 0.;
        for (int start = 0; start < T; start += 16) {
            double product = 1., quad = 0.;
            int end = start + 16 < T ? start + 16 : T;
            for (int t = start; t < end; ++t) {
                const double x = p.x[t], y = p.y[t];
                const double r = xy / sqrt(xx * yy);
                const double d = 1. - r * r;
                product *= d;
                quad += (x*x + y*y - 2.*r*x*y) / d;
                xx = c + a*(x*x) + b*xx;
                yy = c + a*(y*y) + b*yy;
                xy = c*p.rho + a*(x*y) + b*xy;
            }
            sum += log(product) + quad;
        }
        scores[k] = 0.5 * sum;
    }
    return NULL;
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 6) return 1;
    T = atoi(argv[1]);
    int n = atoi(argv[2]), workers = atoi(argv[3]), runs = atoi(argv[4]), width = atoi(argv[5]);
    if (T < 1 || n < 2 || n > 500 || T > 1000000 || workers < 1 || workers > 64) return 1;
    size_t count = (size_t)n * (T + n);
    double *z = malloc(count * sizeof(double));
    if (!z || fread(z, sizeof(double), count, stdin) != count) return 1;
    pairs = calloc(n*n, sizeof(Pair));
    scores = calloc(n*n, sizeof(double));
    if (!pairs || !scores) return 1;
    int m = 0;
    for (int i = 0; i < n; ++i)
        for (int j = i+1; j < n && j <= i+width; ++j)
            pairs[m++] = (Pair){z+i*T, z+j*T, z[n*T+i*n+j]};
    int size = (m + workers - 1) / workers;
    pthread_t threads[64];
    Block jobs[64];
    for (int run = 0; run <= runs; ++run) {
        int64_t start = now_ns();
        for (int i = 0; i < workers; ++i) {
            jobs[i] = (Block){i*size, (i+1)*size < m ? (i+1)*size : m};
            if (pthread_create(&threads[i], NULL, kernel, &jobs[i])) return 1;
        }
        for (int i = 0; i < workers; ++i)
            if (pthread_join(threads[i], NULL)) return 1;
        double sum = 0.;
        for (int k = 0; k < m; ++k) sum += scores[k];
        volatile double checksum = sum / m;
        int64_t elapsed = now_ns() - start;
        if (run) printf("%lld %.17e\n", (long long)elapsed, checksum);
    }
    for (int k = 0; k < m; ++k) printf("%.17e\n", scores[k]);
    free(z);
    free(pairs);
    free(scores);
}
