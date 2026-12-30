/* The programs of examples/classics.py, loop for loop, in C. Build with the strongest flags the compiler has:
 *   gcc -O3 -march=native -mprefer-vector-width=512 -fopenmp slow.c -o slow
 * Usage: ./slow name n threads   prints seconds and the answer. Inputs are the same shape as in examples/data.py. */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef int32_t I;
typedef int64_t L;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t seed = 1;
static L pick(L top) { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return (L)((seed >> 33) % top); }

int main(int argc, char **argv) {
  const char *what = argv[1]; L n = atoll(argv[2]); omp_set_num_threads(argc > 3 ? atoi(argv[3]) : 1);
  I *a = malloc(n * sizeof(I)); L *x = malloc(n * sizeof(L)), *d = malloc(n * sizeof(L)); I *e = malloc(n * sizeof(I)); L at = 0;
  for (L i = 0; i < n; i++) { a[i] = pick(1000000000); at += 1 + pick(99); x[i] = at; }
  double t = now(); L r = 0;
  if (!strcmp(what, "inversions")) {
#pragma omp parallel for reduction(+ : r) schedule(dynamic, 256)
    for (L i = 0; i < n; i++) { I k = 0, v = a[i]; for (L j = i + 1; j < n; j++) k += v > a[j]; r += k; }
  } else if (!strcmp(what, "longest_rise")) {
    for (L i = 0; i < n; i++) { I m = 0, v = a[i]; 
#pragma omp simd reduction(max : m)
      for (L j = 0; j < i; j++) { I c = a[j] < v ? e[j] : 0; m = c > m ? c : m; }
      e[i] = m + 1; if (e[i] > r) r = e[i]; }
  } else if (!strcmp(what, "cheapest_trip")) {
    d[0] = 0;
    for (L i = 1; i < n; i++) { L m = INT64_MAX, v = x[i];
#pragma omp simd reduction(min : m)
      for (L j = 0; j < i; j++) { L q = v - x[j]; q = d[j] + q * q; m = q < m ? q : m; }
      d[i] = m + 1000000; }
    r = d[n - 1];
  } else if (!strcmp(what, "rising_triples")) {
#pragma omp parallel for reduction(+ : r) schedule(dynamic, 16)
    for (L i = 0; i < n; i++) for (L j = i + 1; j < n; j++) if (a[i] < a[j]) { I k = 0, v = a[j]; for (L q = j + 1; q < n; q++) k += v < a[q]; r += k; }
  } else if (!strcmp(what, "close_pairs")) {
#pragma omp parallel for reduction(+ : r) schedule(dynamic, 256)
    for (L i = 0; i < n; i++) { I k = 0, v = a[i]; for (L j = 0; j < i; j++) k += abs(v - a[j]) <= 1000; r += k; }
  }
  printf("%.4f %ld\n", now() - t, r);
}
