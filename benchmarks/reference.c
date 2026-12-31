// Same native-endian f64 input as bench.rs: z[N][T], rho[N][N].
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

enum { N = 30, T = 1250 };
static double z[N][T], rho[N][N];

static double kernel(void) {
    const double a = .025, b = .96, c = 1. - a - b;
    double total = 0.;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double xx = 1., yy = 1., xy = rho[i][j], sum = 0.;
            for (int t = 0; t < T; ++t) {
                const double x = z[i][t], y = z[j][t];
                const double r = xy / sqrt(xx * yy);
                const double d = 1. - r * r;
                sum += log(d) + (x * x + y * y - 2. * r * x * y) / d;
                xx = c + a * (x * x) + b * xx;
                yy = c + a * (y * y) + b * yy;
                xy = c * rho[i][j] + a * (x * y) + b * xy;
            }
            total += 0.5 * sum;
        }
    }
    return total;
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

int main(void) {
    if (fread(z, sizeof z, 1, stdin) != 1 ||
        fread(rho, sizeof rho, 1, stdin) != 1) return 1;
    volatile double checksum = kernel();
    for (int i = 0; i < 11; ++i) {
        int64_t start = now_ns();
        __asm__ volatile("" : : "r"(z), "r"(rho) : "memory");
        checksum = kernel();
        int64_t elapsed = now_ns() - start;
        printf("%lld %.17e\n", (long long) elapsed, checksum);
    }
}
