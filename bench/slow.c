/* The programs of examples, loop for loop, in C, with vector instructions by hand where the compiler finds none. Build with the strongest flags the compiler has:
 *   gcc -O3 -march=native -mprefer-vector-width=512 -fopenmp slow.c -o slow
 * Usage: ./slow name n threads   prints seconds and the answer. Inputs are the same shape as in examples/data.py. */
#ifdef __AVX512F__
#include <immintrin.h>
#endif
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef int32_t I;
typedef int64_t L;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *fresh(L bytes) { return aligned_alloc(64, (bytes + 127) / 64 * 64); }
static uint64_t seed = 1;
static L pick(L top) { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return (L)((seed >> 33) % top); }

int main(int argc, char **argv) {
  const char *what = argv[1]; L n = atoll(argv[2]); omp_set_num_threads(argc > 3 ? atoi(argv[3]) : 1);
  I *a = fresh(n * sizeof(I)); L *x = fresh(n * sizeof(L)), *d = fresh(n * sizeof(L)); I *e = fresh(n * sizeof(I)); L at = 0;
  for (L i = 0; i < n; i++) { a[i] = pick(1000000000); at += 1 + pick(99); x[i] = at; }
  double t = now(); L r = 0;
  if (!strcmp(what, "charged_twice")) {
    I *c = fresh(n * sizeof(I)), *m = fresh(n * sizeof(I)), *p = a;
    for (L i = 0; i < n; i++) { c[i] = pick(n / 10 + 1); p[i] = pick(20); m[i] = i / 100; }
    t = now();
#pragma omp parallel for reduction(+ : r) schedule(dynamic, 256)
    for (L i = 0; i < n; i++) { I k = 0, x1 = c[i], x2 = p[i], x3 = m[i]; for (L j = 0; j < i; j++) k += (c[j] == x1) & (p[j] == x2) & (abs(m[j] - x3) <= 5); r += k; }
  } else if (!strcmp(what, "inversions")) {
#pragma omp parallel for reduction(+ : r) schedule(dynamic, 256)
    for (L i = 0; i < n; i++) { I k = 0, v = a[i]; for (L j = i + 1; j < n; j++) k += v > a[j]; r += k; }
  } else if (!strcmp(what, "longest_rise")) {
    for (L i = 0; i < n; i++) {
      I m = 0, v = a[i]; L j = 0;
#ifdef __AVX512F__ /* gcc does not vectorise this one by itself, which would make C look 40 times slower than it is */
      __m512i vs = _mm512_set1_epi32(v), ms = _mm512_setzero_si512();
      for (; j + 16 <= i; j += 16) ms = _mm512_mask_max_epi32(ms, _mm512_cmplt_epi32_mask(_mm512_loadu_si512(a + j), vs), ms, _mm512_loadu_si512(e + j));
      m = _mm512_reduce_max_epi32(ms);
#endif
      for (; j < i; j++) if (a[j] < v && e[j] > m) m = e[j];
      e[i] = m + 1; if (e[i] > r) r = e[i];
    }
  } else if (!strcmp(what, "cheapest_trip")) {
    d[0] = 0;
    for (L i = 1; i < n; i++) {
      L m = INT64_MAX, v = x[i], j = 0;
#ifdef __AVX512F__ /* legs are shorter than 2^31, so a 32-bit multiplication is enough */
      __m512i vs = _mm512_set1_epi64(v), ms = _mm512_set1_epi64(m);
      for (; j + 8 <= i; j += 8) { __m512i q = _mm512_sub_epi64(vs, _mm512_loadu_si512(x + j)); ms = _mm512_min_epi64(ms, _mm512_add_epi64(_mm512_loadu_si512(d + j), _mm512_mul_epi32(q, q))); }
      m = _mm512_reduce_min_epi64(ms);
#endif
      for (; j < i; j++) { L q = v - x[j]; q = d[j] + q * q; if (q < m) m = q; }
      d[i] = m + 1000000;
    }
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
