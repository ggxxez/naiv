/* The run-time library of naiv. Everything here is static, so each compiled program is one self-contained file. */
#include <math.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int64_t i64;
typedef uint64_t u64;
typedef __int128 i128;
typedef double f64;
#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#define I64_MIN INT64_MIN
#define I64_MAX INT64_MAX

/* How long to go on with the loops as they are written before anything is built, and how long that may take then, as a part of what the
   loops have taken so far. The tests make both shorter, down to nothing. */
#ifndef PATIENCE
#define PATIENCE 1
#endif
#ifndef ALLOWANCE
#define ALLOWANCE 1
#endif
#define patience(x) ((i64)((f64)(x) * PATIENCE))
#define allowance(x) ((i64)((f64)(x) * ALLOWANCE))

/* Why a value could not be computed. Python would raise the same kind of error. */
enum { OK, E_INDEX, E_ZERO, E_OVERFLOW, E_EMPTY, E_DEPTH, E_MEMORY, E_ORDER, E_ODD, E_FLOAT, E_ROOT, E_LARGE,
       E_LATER /* not known yet while a table is being filled */, E_BUDGET /* it is time to fill the table */, E_NAN,
       E_ABSENT /* not made yet, or being made right now */, E_STOP /* something made ahead of time takes too long */ };
/* Reasons that say nothing about the value itself: it can be asked for again later. */
#define passes(code) ((code) == E_LATER || (code) == E_BUDGET || (code) == E_ABSENT || (code) == E_STOP)
static int error;
/* Every step of a loop counts. What is made ahead of time may cost no more than a few times what the loops as they are written have taken, so
   it has to stop at a certain step. nested: steps of the functions that the present one has called; made: how many values and lists are there. */
static i64 ticks, until, nested, made;
/* The step at which something that may take this many has to stop. */
static i64 span(i64 low, i64 high) { return high <= low ? 0 : (u64)high - (u64)low > (u64)I64_MAX ? I64_MAX : high - low; }
static i64 ahead(i64 steps) { return steps > until - ticks ? until : ticks + steps; }
static int late; /* whether the length of a range could not be told in time */
static i64 depth, deepest, limit, fallbacks, items; /* calls inside one another, how many there may be, and how many for now; numbers in the data */
static int filling, stack_bits;
static const void *spent; /* the function that has been asked often enough */
static char *lowest; /* the end of the stack */

/* Is a whole number the same as a float? */
static int is_exact(i64 x) { return (x <= (i64)1 << 53 && x >= -((i64)1 << 53)) || (i128)(f64)x == x; }
/* a / b rounded once, as Python does it. */
static f64 ratio(i64 a, i64 b) {
  if (a <= (i64)1 << 53 && a >= -((i64)1 << 53) && b <= (i64)1 << 53 && b >= -((i64)1 << 53)) return (f64)a / (f64)b;
  u64 x = a < 0 ? -(u64)a : (u64)a, y = b < 0 ? -(u64)b : (u64)b;
  if (!x) return b < 0 ? -0.0 : 0.0;
  int up = __builtin_clzll(x);
  unsigned __int128 n = (unsigned __int128)(x << up) << 64, q = n / y;
  if (n % y) q |= 1; /* q has 64 bits or more, so the last one only breaks ties */
  f64 r = ldexp((f64)q, -64 - up);
  return (a < 0) != (b < 0) ? -r : r;
}

/* a * b in 128 bits. Returns 1 if it does not fit. (On some processors clang calls a function for this that is not always there.) */
static int wide_product(i128 a, i128 b, i128 *out) {
  if (a == (i64)a && b == (i64)b) { *out = a * b; return 0; }
  unsigned __int128 x = a < 0 ? -(unsigned __int128)a : (unsigned __int128)a, y = b < 0 ? -(unsigned __int128)b : (unsigned __int128)b;
  u64 xh = x >> 64, yh = y >> 64;
  if (xh && yh) return 1;
  unsigned __int128 across = (unsigned __int128)xh * (u64)y + (unsigned __int128)yh * (u64)x, low = (unsigned __int128)(u64)x * (u64)y, all = low + (across << 64);
  if (across >> 64 || all < low || all > ((unsigned __int128)1 << 127) - ((a < 0) == (b < 0))) return 1;
  *out = (a < 0) != (b < 0) ? (i128)-all : (i128)all;
  return 0;
}

static i64 floor_div(i64 a, i64 b) { i64 q = a / b; return q - ((a % b != 0) && ((a < 0) != (b < 0))); }
static i64 floor_mod(i64 a, i64 b) { i64 r = a % b; return r + ((r != 0 && ((r < 0) != (b < 0))) ? b : 0); }

/* Memory. What is made once and kept has an arena of its own, so that a loop which gives back what it took leaves it alone. */
typedef struct { void *p; i64 bytes; } Block;
typedef struct Arena { Block *v; i64 n, cap; struct Arena *next; } Arena;
static Arena passing, kept_blocks, *arena, *arenas; /* the one in use, and all that have been used */
static i64 taken;
#define n_blocks (arena->n)
static Arena *use(Arena *a) { Arena *before = arena; arena = a; return before; }
static void add_block(Arena *a, void *p, i64 bytes) {
  if (!a->cap) { a->v = malloc((a->cap = 16) * sizeof(Block)); a->next = arenas; arenas = a; }
  if (a->n == a->cap) a->v = realloc(a->v, (a->cap = a->cap * 2) * sizeof(Block));
  taken += bytes; a->v[a->n++] = (Block){p, bytes};
}
static jmp_buf escape; /* where to go when memory runs out */
static i64 room(void) { static i64 all; if (!all) all = (i64)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE); return all; }
static void *get(i64 bytes) {
  void *p = NULL;
  if (bytes < 0 || bytes > room() / 4 * 3 - taken || posix_memalign(&p, 64, bytes + 64)) longjmp(escape, 1);
  add_block(arena, p, bytes);
  return p;
}
static void *zeroed(i64 bytes) { return memset(get(bytes), 0, bytes); }
static void release(i64 from) { while (arena->n > from) { Block b = arena->v[--arena->n]; taken -= b.bytes; free(b.p); } }
/* Memory that outlives the loop it is asked for in. */
static void *keep(i64 bytes) {
  void *p = bytes < 0 || bytes > room() / 4 * 3 - taken ? NULL : calloc(1, bytes + 64);
  if (!p) longjmp(escape, 1);
  add_block(&kept_blocks, p, bytes);
  return p;
}
static void release_all(void) {
  for (Arena *a = arenas; a;) { Arena *next = a->next; for (i64 i = 0; i < a->n; i++) free(a->v[i].p); free(a->v); a->v = NULL; a->n = a->cap = 0; a = next; }
  arenas = NULL; taken = 0;
}

/* Results of a recursive function outside its table: open addressing on up to four whole-number arguments. */
typedef struct { i64 *keys, *values; uint8_t *used; i64 cap, count; int width, brief; } Memo;
static u64 mix(u64 h, i64 k) {
  h ^= (u64)k; h ^= h >> 32; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; return h ^ (h >> 32);
}
static u64 hash_key(const i64 *k, int w) { u64 h = 0x243F6A8885A308D3ull; for (int i = 0; i < w; i++) h = mix(h, k[i]); return h; }
static i64 memo_slot(Memo *m, const i64 *k) {
  u64 at = hash_key(k, m->width) & (m->cap - 1);
  while (m->used[at] && memcmp(m->keys + at * m->width, k, m->width * 8)) at = (at + 1) & (m->cap - 1);
  return at;
}
static i64 *memo_find(Memo *m, const i64 *k) {
  if (!m->cap) return NULL;
  i64 at = memo_slot(m, k);
  return m->used[at] ? m->values + at : NULL;
}
/* 0 if nothing is known, 1 if *v is the result, or the number under which a failure was remembered. */
static int memo_get(Memo *m, const i64 *k, i64 *v) {
  if (!m->cap) return 0;
  i64 at = memo_slot(m, k);
  *v = m->values[at]; return m->used[at];
}
static void memo_add(Memo *m, const i64 *k, i64 v, int code) {
  if (m->count * 2 >= m->cap) {
    Memo old = *m;
    m->cap = old.cap ? old.cap * 2 : 256;
    void *(*ask)(i64) = m->brief ? zeroed : keep;
    m->keys = ask(m->cap * m->width * 8); m->values = ask(m->cap * 8); m->used = ask(m->cap);
    for (i64 i = 0; i < old.cap; i++) if (old.used[i]) {
      i64 at = memo_slot(m, old.keys + i * m->width);
      memcpy(m->keys + at * m->width, old.keys + i * m->width, m->width * 8); m->values[at] = old.values[i]; m->used[at] = old.used[i];
    }
  }
  i64 at = memo_slot(m, k);
  if (!m->used[at]) m->count++;
  memcpy(m->keys + at * m->width, k, m->width * 8); m->values[at] = v; m->used[at] = code;
}
/* The last results of a function that is as quickly computed as looked up. */
typedef struct { i64 keys[64][4], values[64]; uint8_t used[64]; } Recent;
static i64 *recent_slot(Recent *r, const i64 *k, int w, int *found) {
  int at = hash_key(k, w) >> 58;
  *found = r->used[at] && !memcmp(r->keys[at], k, w * 8);
  return r->values + at;
}
static void recent_add(Recent *r, const i64 *k, int w, i64 v) {
  int found; i64 *slot = recent_slot(r, k, w, &found), at = slot - r->values;
  memcpy(r->keys[at], k, w * 8); *slot = v; r->used[at] = 1;
}
/* What a loop has met so far: a short list, and a hash table when there is more. */
typedef struct { i64 *v, cap, count, few[16]; int zero; } Seen;
static i64 *seen_slot(Seen *s, i64 k) {
  u64 at = mix(1, k) & (s->cap - 1);
  while (s->v[at] && s->v[at] != k) at = (at + 1) & (s->cap - 1);
  return s->v + at;
}
/* 1 the first time that k comes up. */
static int unseen(Seen *s, i64 k) {
  if (!s->cap) {
    for (i64 i = 0; i < s->count; i++) if (s->few[i] == k) return 0;
    if (s->count < 16) { s->few[s->count++] = k; return 1; }
  }
  if (s->count * 2 >= s->cap) {
    i64 *old = s->cap ? s->v : s->few, many = s->cap ? s->cap : 16;
    s->cap = s->cap ? s->cap * 4 : 128; s->v = zeroed(s->cap * 8);
    for (i64 i = 0; i < many; i++) if (old[i]) *seen_slot(s, old[i]) = old[i]; else if (many == 16) s->zero = 1;
  }
  if (!k) { int first = !s->zero; s->zero = 1; s->count += first; return first; }
  i64 *slot = seen_slot(s, k);
  if (*slot) return 0;
  *slot = k; s->count++; return 1;
}
static i64 bits_of(f64 x) { i64 b; memcpy(&b, &x, 8); return b; }
static f64 from_bits(i64 b) { f64 x; memcpy(&x, &b, 8); return x; }

/* Sorting: least significant digit first, 11 bits at a time, over the range that occurs. */
typedef struct { u64 key; i64 at; } Keyed;
static void sort_order(i64 n, const i64 *key, i64 *order) {
  i64 mark = n_blocks;
  Keyed *from = get((n + 1) * sizeof(Keyed)), *to = get((n + 1) * sizeof(Keyed));
  u64 low = ~(u64)0, high = 0;
  for (i64 i = 0; i < n; i++) { u64 k = (u64)key[i] ^ (1ull << 63); from[i] = (Keyed){k, i}; if (k < low) low = k; if (k > high) high = k; }
  int bits = n ? 64 - __builtin_clzll((high - low) | 1) : 0;
  for (int shift = 0; shift < bits; shift += 11) {
    i64 count[2049] = {0};
    for (i64 i = 0; i < n; i++) count[(((from[i].key - low) >> shift) & 2047) + 1]++;
    for (int d = 0; d < 2048; d++) count[d + 1] += count[d];
    for (i64 i = 0; i < n; i++) to[count[((from[i].key - low) >> shift) & 2047]++] = from[i];
    Keyed *t = from; from = to; to = t;
  }
  for (i64 i = 0; i < n; i++) order[i] = from[i].at;
  release(mark);
}
/* A whole number that orders like the float it stands for; -0.0 and 0.0 are the same. */
static i64 float_key(f64 x) { i64 b = bits_of(x == 0 ? 0.0 : x); return b < 0 ? I64_MIN - b : b; }
static void sort_i64(i64 *out, const i64 *in, i64 n) {
  i64 *order = get(n * 8); sort_order(n, in, order);
  for (i64 i = 0; i < n; i++) out[i] = in[order[i]];
}
static void sort_bool(int *out, const int *in, i64 n) {
  i64 no = 0;
  for (i64 i = 0; i < n; i++) no += !in[i];
  for (i64 i = 0; i < n; i++) out[i] = i >= no;
}
static void sort_f64(f64 *out, const f64 *in, i64 n) {
  i64 *key = get(n * 8), *order = get(n * 8);
  for (i64 i = 0; i < n; i++) key[i] = float_key(in[i]);
  sort_order(n, key, order);
  for (i64 i = 0; i < n; i++) out[i] = in[order[i]];
}

/* ---- Index: the points of a reduction, by group and then by key ---------------------------------------------------- */
typedef struct {
  i64 n, cap, groups;
  int width, bad, dense, keyed;
  Memo ids;                    /* group key -> group number */
  i64 *direct, first, span;    /* the same for single keys that lie close together */
  i64 *names, *group, *raw;    /* group key, group number and key of each point, as added */
  i64 *start, *key, *order;    /* sorted: where each group starts, the keys, and which point is where */
} Index;

static Index *index_new(int width, int keyed, i64 cap) {
  Index *x = zeroed(sizeof *x);
  x->width = width; x->keyed = keyed; x->cap = cap; x->ids.width = width ? width : 1; x->ids.brief = 1;
  if (width) { x->names = get(cap * width * 8); x->group = get(cap * 8); }
  if (keyed) x->raw = get(cap * 8);
  return x;
}
static void index_number(Index *x) {
  i64 n = x->n, low = I64_MAX, high = I64_MIN;
  if (x->width == 1 && n) {
    for (i64 i = 0; i < n; i++) { if (x->names[i] < low) low = x->names[i]; if (x->names[i] > high) high = x->names[i]; }
    if ((u64)high - (u64)low < (u64)n * 4 + 1024) {
      x->first = low; x->span = high - low + 1; x->direct = get(x->span * 8); memset(x->direct, 255, x->span * 8);
      for (i64 i = 0; i < n; i++) { i64 *id = x->direct + (x->names[i] - low); if (*id < 0) *id = x->groups++; x->group[i] = *id; }
      return;
    }
  }
  for (i64 i = 0; i < n; i++) {
    const i64 *k = x->names + i * x->width; i64 *seen = memo_find(&x->ids, k);
    if (seen) x->group[i] = *seen; else { memo_add(&x->ids, k, x->groups, 1); x->group[i] = x->groups++; }
  }
}
/* The number of the group with this key, or -1. */
static i64 index_group(const Index *x, const i64 *k) {
  if (x->direct) { u64 at = (u64)k[0] - (u64)x->first; return at < (u64)x->span ? x->direct[at] : -1; }
  i64 *seen = memo_find((Memo *)&x->ids, k);
  return seen ? *seen : -1;
}
static void index_finish(Index *x) {
  i64 n = x->n;
  if (x->width) index_number(x); else x->groups = 1;
  x->start = zeroed((x->groups + 2) * 8);
  x->order = get(n * 8);
  if (x->keyed) {
    int rising = 1;
    for (i64 i = 1; i < n && rising; i++) rising = x->raw[i - 1] <= x->raw[i];
    if (rising) for (i64 i = 0; i < n; i++) x->order[i] = i;
    else sort_order(n, x->raw, x->order);
    x->dense = !x->width && n && rising && (u64)x->raw[n - 1] - (u64)x->raw[0] == (u64)n - 1;
    for (i64 i = 1; i < n && x->dense; i++) x->dense = x->raw[i] != x->raw[i - 1];
  } else for (i64 i = 0; i < n; i++) x->order[i] = i;
  if (x->width) { /* a stable pass by group keeps the keys in order */
    i64 *at = zeroed((x->groups + 1) * 8), *sorted = get(n * 8);
    for (i64 i = 0; i < n; i++) at[x->group[i] + 1]++;
    for (i64 g = 0; g < x->groups; g++) at[g + 1] += at[g];
    memcpy(x->start, at, (x->groups + 1) * 8);
    for (i64 i = 0; i < n; i++) sorted[at[x->group[x->order[i]]]++] = x->order[i];
    x->order = sorted;
  } else x->start[1] = n;
  if (x->keyed) { x->key = get(n * 8); for (i64 i = 0; i < n; i++) x->key[i] = x->raw[x->order[i]]; }
}
static i64 first_at_least(const i64 *key, i64 l, i64 r, i64 x) {
  i64 n = r - l;
  while (n > 0) { i64 h = n >> 1; if (key[l + h] < x) { l += h + 1; n -= h + 1; } else n = h; }
  return l;
}
/* Sorted positions [*l, *r) of the points in group g with low <= key < high. I64_MAX as `high` means that there is no upper end. */
static void index_range(Index *x, const i64 *g, i64 low, i64 high, i64 *l, i64 *r) {
  i64 s = 0, e = x->n;
  if (x->width) {
    i64 id = index_group(x, g);
    if (id < 0) { *l = *r = 0; return; }
    s = x->start[id]; e = x->start[id + 1];
  }
  if (x->keyed) {
    if (x->dense) {
      i64 z = x->key[0];
      i64 a = low <= z ? 0 : (u64)low - (u64)z > (u64)e ? e : low - z, b = high == I64_MAX ? e : high <= z ? 0 : (u64)high - (u64)z > (u64)e ? e : high - z;
      *l = a; *r = b < a ? a : b; return;
    }
    i64 a = low == I64_MIN ? s : first_at_least(x->key, s, e, low), b = high == I64_MAX ? e : first_at_least(x->key, a, e, high);
    *l = a; *r = b; return;
  }
  *l = s; *r = e;
}

/* Most questions compare an item with the items like it (a[j] < a[i]), so its own place answers them without a search. */
typedef struct { i64 first, n; i64 *low, *high; } Own; /* for each value of the inner variable: positions of the keys below, and up to, its own */
static Own *own_new(Index *x, const i64 *v) {
  Own *o = zeroed(sizeof *o);
  if (!x->n || x->width || !x->keyed) return o;
  o->first = v[0]; o->n = v[x->n - 1] - v[0] + 1;
  o->low = get(o->n * 8); o->high = get(o->n * 8);
  memset(o->low, 255, o->n * 8);
  for (i64 s = 0, e; s < x->n; s = e) {
    for (e = s + 1; e < x->n && x->key[e] == x->key[s]; e++);
    for (i64 i = s; i < e; i++) { i64 at = v[x->order[i]] - o->first; o->low[at] = s; o->high[at] = e; }
  }
  return o;
}
static i64 own_place(const Own *o, i64 v, int above, const Index *x, i64 key) {
  i64 at = v - o->first;
  if (likely((u64)at < (u64)o->n && o->low[at] >= 0)) return above ? o->high[at] : o->low[at];
  return first_at_least(x->key, 0, x->n, key);
}

/* ---- Aggregates over a range of positions --------------------------------------------------------------------------- */
static i128 *prefix_sums(i64 n, const i64 *v, const i64 *order) {
  i128 *p = get((n + 1) * 16), s = 0;
  p[0] = 0;
  for (i64 i = 0; i < n; i++) p[i + 1] = s += v[order[i]];
  return p;
}
typedef struct { f64 a, b; } Two; /* an unevaluated sum of two doubles */
static Two two_add(Two x, f64 y) { f64 s = x.a + y, t = s - x.a, e = (x.a - (s - t)) + (y - t) + x.b; f64 h = s + e; return (Two){h, e - (h - s)}; }
/* After the n + 1 totals comes the smallest difference that is certain to be right. */
static Two *prefix_twos(i64 n, const f64 *v, const i64 *order, int *bad) {
  Two *p = get((n + 2) * 16), s = {0, 0};
  f64 all = 0, least = INFINITY;
  p[0] = s;
  for (i64 i = 0; i < n; i++) { f64 y = v[order[i]], size = fabs(y); p[i + 1] = s = two_add(s, y); all += size; if (size > 0 && size < least) least = size; }
  /* The difference of two running totals must be as good as adding up the items between them, however small these are. */
  if (!isfinite(all)) *bad = 1;
  p[n + 1].a = all > least * 0x1p53 ? all * 0x1p-52 : 0;
  return p;
}
static Two two_minus(Two x, Two y) { return two_add(two_add(x, -y.a), -y.b); }

#define EXTREMES(T, NAME, BETTER)                                                                                           \
  /* running: best from the start of the group; back: best to its end */                                                   \
  static T *run_##NAME(Index *x, const T *v, int back) {                                                                   \
    T *p = get(x->n * 8);                                                                                                  \
    for (i64 g = 0; g < x->groups; g++) {                                                                                  \
      i64 s = x->start[g], e = x->start[g + 1];                                                                            \
      if (!back) for (i64 i = s; i < e; i++) { T y = v[x->order[i]]; p[i] = i > s && !(y BETTER p[i - 1]) ? p[i - 1] : y; } \
      else for (i64 i = e - 1; i >= s; i--) { T y = v[x->order[i]]; p[i] = i < e - 1 && p[i + 1] BETTER y ? p[i + 1] : y; } \
    }                                                                                                                      \
    return p;                                                                                                              \
  }                                                                                                                        \
  /* sparse table: row k holds the best of 2^k neighbours */                                                               \
  static T **sparse_##NAME(Index *x, const T *v) {                                                                         \
    i64 n = x->n; int rows = 1; while (((i64)1 << rows) <= n) rows++;                                                      \
    T **t = get(rows * sizeof(T *)); t[0] = get(n * 8);                                                                    \
    for (i64 i = 0; i < n; i++) t[0][i] = v[x->order[i]];                                                                  \
    for (int k = 1; k < rows; k++) { i64 h = (i64)1 << (k - 1), m = n - 2 * h + 1; t[k] = get((m > 0 ? m : 0) * 8);          \
      for (i64 i = 0; i < m; i++) t[k][i] = t[k - 1][i + h] BETTER t[k - 1][i] ? t[k - 1][i + h] : t[k - 1][i]; }           \
    return t;                                                                                                              \
  }                                                                                                                        \
  static T best_##NAME(T **t, i64 l, i64 r) { int k = 63 - __builtin_clzll(r - l); T a = t[k][l], b = t[k][r - ((i64)1 << k)]; return b BETTER a ? b : a; } \
  /* segment tree for values that arrive one by one */                                                                     \
  typedef struct { i64 size; T *v; uint8_t *has; } Tree_##NAME;                                                            \
  static Tree_##NAME *tree_new_##NAME(i64 n) {                                                                             \
    Tree_##NAME *t = get(sizeof *t); t->size = 1; while (t->size < n) t->size *= 2;                                        \
    t->v = get(t->size * 16); t->has = zeroed(t->size * 2); return t;                                                      \
  }                                                                                                                        \
  static void tree_add_##NAME(Tree_##NAME *t, i64 i, T y) {                                                                \
    for (i += t->size; i; i >>= 1) { if (t->has[i] && !(y BETTER t->v[i])) return; t->v[i] = y; t->has[i] = 1; }             \
  }                                                                                                                        \
  static int tree_best_##NAME(Tree_##NAME *t, i64 l, i64 r, T *out) {                                                      \
    int any = 0; T b = 0;                                                                                                  \
    for (l += t->size, r += t->size; l < r; l >>= 1, r >>= 1) {                                                            \
      if (l & 1) { if (t->has[l] && (!any || t->v[l] BETTER b)) b = t->v[l], any = 1; l++; }                                 \
      if (r & 1) { r--; if (t->has[r] && (!any || t->v[r] BETTER b)) b = t->v[r], any = 1; }                                 \
    }                                                                                                                      \
    *out = b; return any;                                                                                                  \
  }
EXTREMES(i64, min_i64, <)
EXTREMES(i64, max_i64, >)
EXTREMES(f64, min_f64, <)
EXTREMES(f64, max_f64, >)

/* Fenwick tree: sums over positions while values arrive one by one. */
typedef struct { i64 n; i128 *v; } Fenwick;
static Fenwick *fenwick_new(i64 n) { Fenwick *f = get(sizeof *f); f->n = n; f->v = zeroed((n + 1) * 16); return f; }
static void fenwick_add(Fenwick *f, i64 i, i64 x) { for (i++; i <= f->n; i += i & -i) f->v[i] += x; }
static i128 fenwick_sum(Fenwick *f, i64 l, i64 r) {
  i128 s = 0;
  if (r <= l) return 0;
  for (; r > l; r -= r & -r) s += f->v[r];
  for (; l > r; l -= l & -l) s -= f->v[l];
  return s;
}

/* The same for plain counts, small enough to stay in the cache. */
typedef struct { i64 n; uint32_t *v; } Counts;
static Counts *counts_new(i64 n) { Counts *f = get(sizeof *f); f->n = n; f->v = zeroed((n + 1) * 4); return f; }
static void counts_add(Counts *f, i64 i) { for (i++; i <= f->n; i += i & -i) f->v[i]++; }
static i64 counts_sum(Counts *f, i64 l, i64 r) {
  i64 s = 0;
  if (r <= l) return 0;
  for (; r > l; r -= r & -r) s += f->v[r];
  for (; l > r; l -= l & -l) s -= f->v[l];
  return s;
}

/* Wavelet matrix: how many of the positions [l, r) have a second key in a range, and the sum of a value over them. */
typedef struct { i64 n; int levels; i64 *key, *own; u64 **bits; i64 **rank; i64 *zeros; i64 ***sum; int terms; } Wave;
static i64 wave_rank(Wave *w, int k, i64 i) { u64 m = w->bits[k][i >> 6] & (((u64)1 << (i & 63)) - 1); return w->rank[k][i >> 6] + __builtin_popcountll(m); }
static Wave *wave_new(i64 n, const i64 *second, const i64 *order, int terms, i64 **values, int *bad) {
  Wave *w = get(sizeof *w); w->n = n; w->terms = terms;
  i64 *by = get(n * 8), *at = get(n * 8), *next = get(n * 8), *point = get(n * 8), *moved = get(n * 8);
  sort_order(n, second, by);
  w->key = get((n + 1) * 8);
  i64 *rank = get(n * 8), m = 0;
  for (i64 i = 0; i < n; i++) { if (!i || second[by[i]] != second[by[i - 1]]) w->key[m++] = second[by[i]]; rank[by[i]] = m - 1; }
  w->own = rank; w->levels = 1; while (((i64)1 << w->levels) < m) w->levels++;
  w->bits = get(w->levels * 8); w->rank = get(w->levels * 8); w->zeros = get(w->levels * 8); w->sum = get((terms + 1) * 8);
  for (int t = 0; t < terms; t++) {
    i128 size = 0; for (i64 i = 0; i < n; i++) size += values[t][i] < 0 ? -(i128)values[t][i] : values[t][i];
    if (size > I64_MAX) *bad = 1;
    w->sum[t] = get((w->levels + 1) * 8);
  }
  for (i64 i = 0; i < n; i++) { point[i] = order[i]; at[i] = rank[order[i]]; }
  for (int k = w->levels - 1; k >= 0; k--) {
    u64 *b = w->bits[k] = zeroed(((n >> 6) + 1) * 8); i64 *r = w->rank[k] = get(((n >> 6) + 1) * 8), zeros = 0, ones = 0;
    for (i64 i = 0; i < n; i++) if (at[i] >> k & 1) b[i >> 6] |= (u64)1 << (i & 63); else zeros++;
    for (i64 i = 0; i <= n >> 6; i++) { r[i] = ones; ones += __builtin_popcountll(b[i]); }
    w->zeros[k] = zeros;
    i64 z = 0, o = zeros;
    for (i64 i = 0; i < n; i++) { i64 to = at[i] >> k & 1 ? o++ : z++; next[to] = at[i]; moved[to] = point[i]; }
    i64 *s = at; at = next; next = s; s = point; point = moved; moved = s;
    for (int t = 0; t < terms; t++) { i64 *p = w->sum[t][k] = get((n + 1) * 8); u64 c = 0; p[0] = 0; for (i64 i = 0; i < n; i++) p[i + 1] = c += (u64)values[t][point[i]]; }
  }
  w->n = m;
  return w;
}
static i64 wave_below(Wave *w, i64 l, i64 r, i64 rank, int term) {
  /* over positions [l, r): count (term < 0) or sum of the points whose rank is below `rank` */
  if (l >= r || rank <= 0) return 0;
  u64 out = 0;
  if (rank >= (i64)1 << w->levels) {
    if (term < 0) return r - l;
    rank = ((i64)1 << w->levels) - 1; /* the last rank is empty or added below */
    int k; i64 a = l, b = r;
    for (k = w->levels - 1; k >= 0; k--) {
      i64 x = wave_rank(w, k, a), y = wave_rank(w, k, b); i64 za = a - x, zb = b - y;
      out += (u64)w->sum[term][k][zb] - (u64)w->sum[term][k][za]; a = w->zeros[k] + x; b = w->zeros[k] + y;
      if (!k) out += (u64)w->sum[term][0][b] - (u64)w->sum[term][0][a];
    }
    return (i64)out;
  }
  for (int k = w->levels - 1; k >= 0 && l < r; k--) {
    i64 x = wave_rank(w, k, l), y = wave_rank(w, k, r), zl = l - x, zr = r - y;
    if (rank >> k & 1) {
      out += term < 0 ? (u64)(zr - zl) : (u64)w->sum[term][k][zr] - (u64)w->sum[term][k][zl];
      l = w->zeros[k] + x; r = w->zeros[k] + y;
    } else { l = zl; r = zr; }
  }
  return (i64)out;
}
static i64 wave_rank_of(Wave *w, i64 key) { return key == I64_MIN ? 0 : key == I64_MAX ? w->n : first_at_least(w->key, 0, w->n, key); }
static i64 wave_range(Wave *w, i64 l, i64 r, i64 a, i64 b, int term) {
  return a >= b ? 0 : (i64)((u64)wave_below(w, l, r, b, term) - (u64)wave_below(w, l, r, a, term));
}

/* first value, how many, and then the rank of the second key for each value of the inner variable */
static i64 *seats(Index *x, const i64 *v, const Wave *w) {
  i64 n = x->n ? v[x->n - 1] - v[0] + 1 : 0, *o = get((n + 2) * 8);
  o[0] = x->n ? v[0] : 0; o[1] = n; memset(o + 2, 255, n * 8);
  for (i64 i = 0; i < x->n; i++) o[v[i] - o[0] + 2] = w->own[i];
  return o;
}

/* Li Chao tree: the lowest of many lines q x + c at a point, where lines arrive one by one. */
typedef struct { i64 q, c; int left, right; } Line;
typedef struct { Line *v; i64 n, cap, low, high; } Lines;
static Lines *lines_new(i64 low, i64 high, i64 many) { Lines *t = get(sizeof *t); t->cap = many + 1; t->v = get(t->cap * sizeof(Line)); t->n = 0; t->low = low; t->high = high; return t; }
static i128 line_at(const Line *l, i64 x) { return (i128)l->q * x + l->c; }
static int lines_node(Lines *t, i64 q, i64 c) {
  t->v[t->n] = (Line){q, c, -1, -1}; return t->n++;
}
static void lines_add(Lines *t, i64 q, i64 c) {
  if (!t->n) { lines_node(t, q, c); return; }
  i128 low = t->low, high = t->high; int at = 0; Line now = {q, c, -1, -1};
  for (;;) {
    i64 mid = (i64)((low + high) >> 1); Line *l = t->v + at;
    if (line_at(&now, mid) < line_at(l, mid)) { i64 a = l->q, b = l->c; l->q = now.q; l->c = now.c; now.q = a; now.c = b; }
    if (low == high) return;
    int left;
    if (line_at(&now, (i64)low) < line_at(l, (i64)low)) left = 1;
    else if (line_at(&now, (i64)high) < line_at(l, (i64)high)) left = 0;
    else return;
    int next = left ? l->left : l->right;
    if (next < 0) { next = lines_node(t, now.q, now.c); if (left) t->v[at].left = next; else t->v[at].right = next; return; }
    at = next; if (left) high = mid; else low = (i128)mid + 1;
  }
}
static int lines_best(Lines *t, i64 x, i128 *out) {
  if (!t->n || x < t->low || x > t->high) return 0;
  i128 low = t->low, high = t->high, best = line_at(t->v, x); int at = 0;
  while (low < high) {
    i64 mid = (i64)((low + high) >> 1);
    if (x <= mid) { at = t->v[at].left; high = mid; } else { at = t->v[at].right; low = (i128)mid + 1; }
    if (at < 0) break;
    i128 y = line_at(t->v + at, x); if (y < best) best = y;
  }
  *out = best; return 1;
}

/* Convolution of whole numbers by number-theoretic transform, exact as long as the true result fits. */
typedef unsigned __int128 u128;
typedef struct { u64 p, inv, r2, root; } Prime;
static u64 mont(u128 x, const Prime *m) { u64 q = (u64)x * m->inv; i128 t = (i128)(x >> 64) - (i128)(((u128)q * m->p) >> 64); return t < 0 ? (u64)(t + m->p) : (u64)t; }
static u64 mont_mul(u64 a, u64 b, const Prime *m) { return mont((u128)a * b, m); }
static Prime prime_new(u64 p, u64 root) {
  Prime m = {p, 1, 0, 0};
  for (int i = 0; i < 6; i++) m.inv *= 2 - p * m.inv;
  u128 r = ((u128)1 << 64) % p; m.r2 = (u64)(r * r % p); m.root = mont_mul(root, m.r2, &m); return m;
}
static u64 mont_pow(u64 a, u64 e, const Prime *m) { u64 r = mont_mul(1, m->r2, m); for (; e; e >>= 1, a = mont_mul(a, a, m)) if (e & 1) r = mont_mul(r, a, m); return r; }
static void transform(u64 *a, i64 n, const Prime *m, int back) {
  i64 mark = n_blocks; u64 *w = get((n / 2 + 1) * 8), p = m->p;
  u64 g = mont_pow(m->root, (p - 1) / n, m); if (back) g = mont_pow(g, p - 2, m);
  w[0] = mont_mul(1, m->r2, m); for (i64 i = 1; i < n / 2; i++) w[i] = mont_mul(w[i - 1], g, m);
  if (!back) for (i64 h = n / 2, step = 1; h; h /= 2, step *= 2) for (i64 s = 0; s < n; s += 2 * h) for (i64 i = 0; i < h; i++) {
    u64 x = a[s + i], y = a[s + i + h], t = x + y; a[s + i] = t >= p ? t - p : t; a[s + i + h] = mont_mul(x >= y ? x - y : x + p - y, w[i * step], m); }
  else for (i64 h = 1, step = n / 2; h < n; h *= 2, step /= 2) for (i64 s = 0; s < n; s += 2 * h) for (i64 i = 0; i < h; i++) {
    u64 x = a[s + i], y = mont_mul(a[s + i + h], w[i * step], m), t = x + y; a[s + i] = t >= p ? t - p : t; a[s + i + h] = x >= y ? x - y : x + p - y; }
  release(mark);
}
static u64 residue(i64 x, u64 p) { i64 r = x % (i64)p; return r < 0 ? r + p : r; }
/* out[d] = sum over i of a[i] * b[i + d] when turn is 1, or of a[i] * b[na - 1 - i + d] when turn is -1. Returns 1 if it cannot be exact. */
static int correlate(const i64 *a, i64 na, const i64 *b, i64 nb, int turn, i64 *out, i64 n) {
  if (na <= 0 || nb <= 0) { for (i64 i = 0; i < n; i++) out[i] = 0; return 0; }
  f64 ma = 0, mb = 0; i64 size = 1;
  for (i64 i = 0; i < na; i++) ma = fmax(ma, fabs((f64)a[i]));
  for (i64 i = 0; i < nb; i++) mb = fmax(mb, fabs((f64)b[i]));
  while (size < nb) size *= 2;
  f64 most = ma * mb * na; int two = most > 2.0e18;
  if (most > 4.0e36) return 1;
  i64 mark = n_blocks;
  Prime m[2] = {prime_new(4179340454199820289ull, 3), prime_new(1945555039024054273ull, 5)};
  u64 *r[2];
  for (int k = 0; k <= two; k++) {
    u64 *x = zeroed(size * 8), *y = zeroed(size * 8);
    for (i64 i = 0; i < na; i++) x[turn == 1 ? na - 1 - i : i] = residue(a[i], m[k].p);
    for (i64 i = 0; i < nb; i++) y[i] = residue(b[i], m[k].p);
    transform(x, size, m + k, 0); transform(y, size, m + k, 0);
    /* a product comes out divided by 2^64; this factor undoes that and divides by the length */
    u64 scale = mont_mul(mont_pow(mont_mul(size % m[k].p, m[k].r2, m + k), m[k].p - 2, m + k), m[k].r2, m + k);
    for (i64 i = 0; i < size; i++) x[i] = mont_mul(mont_mul(x[i], y[i], m + k), scale, m + k);
    transform(x, size, m + k, 1);
    r[k] = x;
  }
  int bad = 0;
  u64 inv = mont_pow(mont_mul(m[0].p % m[1].p, m[1].r2, m + 1), m[1].p - 2, m + 1);
  for (i64 i = 0; i < n; i++) {
    i64 at = na - 1 + i;
    if (!two) { u64 x = r[0][at]; out[i] = x > m[0].p / 2 ? (i64)(x - m[0].p) : (i64)x; continue; }
    u64 p = m[0].p, q = m[1].p, x = r[0][at], y = r[1][at], xq = x % q;
    u64 d = y >= xq ? y - xq : y + q - xq;
    u128 v = (u128)mont_mul(d, inv, m + 1) * p + x, all = (u128)p * q;
    i128 s = v > all / 2 ? (i128)(v - all) : (i128)v;
    if (s > I64_MAX || s < I64_MIN) bad = 1; else out[i] = (i64)s;
  }
  release(mark);
  return bad;
}
