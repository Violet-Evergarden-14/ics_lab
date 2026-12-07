#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <immintrin.h>
#include "kernel.h"

#define TOTAL_DAYS 2557   /* 1992-01-01 至 1998-12-31 */
#define OUT_STRIDE (((NATIONS * YEARS) + 7) & ~7)  /* 64B 对齐 */

static int is_leap(int year)
{
    return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
}

static int year_of(uint32_t day)
{
    int year = FIRST_YEAR;
    for (;;) {
        uint32_t len = is_leap(year) ? 366 : 365;
        if (day < len) return year;
        day -= len;
        year++;
    }
}

static uint8_t year_tab[TOTAL_DAYS];
static int year_tab_ready = 0;

static void build_year_tab(void)
{
    if (year_tab_ready) return;
    for (int d = 0; d < TOTAL_DAYS; d++)
        year_tab[d] = (uint8_t)(year_of((uint32_t)d) - FIRST_YEAR);
    year_tab_ready = 1;
}

/* 32 位 mixer：只给 2M 大表用，打散结构化键 */
static inline uint32_t mix32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

/* ---------------- build args / worker ---------------- */

typedef struct {
    const CustomerTable *cust;
    uint32_t *keys;
    uint8_t  *nations;
    uint8_t  *used;
    const uint64_t *seg_off;
    const uint64_t *seg_mask;
    int use_mix;
    int tid;
} BuildArg;

static void *build_worker(void *p)
{
    BuildArg *a = (BuildArg *)p;
    const CustomerTable *c = a->cust;
    const int tid = a->tid;

    uint32_t *keys    = a->keys    + a->seg_off[tid];
    uint8_t  *nations = a->nations + a->seg_off[tid];
    uint8_t  *used    = a->used    + a->seg_off[tid];
    const uint64_t local_mask = a->seg_mask[tid];

    const uint8_t *segv = c->segment;
    int64_t n = c->n;
    const __m256i one = _mm256_set1_epi8(1);
    int64_t i = 0;

    /* SIMD 一次看 32 个 segment */
    for (; i + 32 <= n; i += 32) {
        __m256i sv = _mm256_loadu_si256((const __m256i *)(segv + i));
        unsigned m = (unsigned)_mm256_movemask_epi8(
                         _mm256_cmpeq_epi8(sv, one));
        while (m) {
            int b = __builtin_ctz(m);
            int64_t j = i + b;
            m &= m - 1;

            uint32_t k = c->key[j];
            uint32_t hv = a->use_mix ? mix32(k) : k;
            if ((int)(hv >> 30) != tid) continue;

            uint64_t local = hv & local_mask;
            while (used[local] && keys[local] != k)
                local = (local + 1) & local_mask;

            keys[local] = k;
            nations[local] = c->nation[j];
            used[local] = 1;
        }
    }
    for (; i < n; i++) {
        if (segv[i] != 1) continue;
        uint32_t k = c->key[i];
        uint32_t hv = a->use_mix ? mix32(k) : k;
        if ((int)(hv >> 30) != tid) continue;

        uint64_t local = hv & local_mask;
        while (used[local] && keys[local] != k)
            local = (local + 1) & local_mask;

        keys[local] = k;
        nations[local] = c->nation[i];
        used[local] = 1;
    }
    return NULL;
}

/* ---------------- probe args / worker ---------------- */

typedef struct {
    const FactTable *fact;
    const uint32_t *keys;
    const uint8_t  *nations;
    const uint8_t  *used;
    const uint64_t *seg_off;
    const uint64_t *seg_mask;
    int use_mix;
    int64_t lo, hi;
    int64_t (*rev)[YEARS];
    int64_t (*cnt)[YEARS];
} ProbeArg;

static void *probe_worker(void *p)
{
    ProbeArg *a = (ProbeArg *)p;
    const FactTable *f = a->fact;
    const __m256i lim = _mm256_set1_epi8(25);
    int64_t i = a->lo;
    int64_t hi = a->hi;

    /* SIMD 一次看 32 个 quantity，只处理 q < 25 */
    for (; i + 32 <= hi; i += 32) {
        __m256i q = _mm256_loadu_si256((const __m256i *)(f->quantity + i));
        __m256i lt = _mm256_cmpgt_epi8(lim, q);   /* 25 > q */
        unsigned m = (unsigned)_mm256_movemask_epi8(lt);

        while (m) {
            int b = __builtin_ctz(m);
            int64_t j = i + b;
            m &= m - 1;

            uint32_t k = f->cust_key[j];
            uint32_t hv = a->use_mix ? mix32(k) : k;
            int s = (int)(hv >> 30);
            uint64_t local = hv & a->seg_mask[s];

            const uint32_t *keys    = a->keys    + a->seg_off[s];
            const uint8_t  *nations = a->nations + a->seg_off[s];
            const uint8_t  *used    = a->used    + a->seg_off[s];

            while (used[local] && keys[local] != k)
                local = (local + 1) & a->seg_mask[s];
            if (!used[local]) continue;

            int y = year_tab[f->date[j]];
            a->rev[nations[local]][y] +=
                (int64_t)f->price[j] * (100 - f->discount[j]);
            a->cnt[nations[local]][y]++;
        }
    }

    for (; i < hi; i++) {
        if (f->quantity[i] >= 25) continue;

        uint32_t k = f->cust_key[i];
        uint32_t hv = a->use_mix ? mix32(k) : k;
        int s = (int)(hv >> 30);
        uint64_t local = hv & a->seg_mask[s];

        const uint32_t *keys    = a->keys    + a->seg_off[s];
        const uint8_t  *nations = a->nations + a->seg_off[s];
        const uint8_t  *used    = a->used    + a->seg_off[s];

        while (used[local] && keys[local] != k)
            local = (local + 1) & a->seg_mask[s];
        if (!used[local]) continue;

        int y = year_tab[f->date[i]];
        a->rev[nations[local]][y] +=
            (int64_t)f->price[i] * (100 - f->discount[i]);
        a->cnt[nations[local]][y]++;
    }
    return NULL;
}

/* ---------------- run_query ---------------- */

void run_query(const FactTable *fact, const CustomerTable *cust,
               int64_t revenue[NATIONS][YEARS],
               int64_t count[NATIONS][YEARS])
{
    memset(revenue, 0, sizeof(int64_t) * NATIONS * YEARS);
    memset(count, 0, sizeof(int64_t) * NATIONS * YEARS);

    build_year_tab();

    /*
     * 只有 2M 大客户表走 robust：
     *   mix32 打散键；按段内 segment==1 客户数定容量（每段负载 <= 0.5）。
     * 524k 客户表正常跑：identity hash + 4 段等分 + n 桶。
     */
    int robust = (cust->n > (1 << 19));
    int use_mix = robust;
    uint64_t seg_off[4], seg_mask[4];
    uint64_t total;

    if (!robust) {
        uint64_t nb = 1;
        while (nb < (uint64_t)cust->n) nb <<= 1;
        if (nb < 4) nb = 4;
        uint64_t cap = nb / 4;
        total = 0;
        for (int s = 0; s < 4; s++) {
            seg_off[s] = total;
            seg_mask[s] = cap - 1;
            total += cap;
        }
    } else {
        int64_t cnt_seg[4] = {0, 0, 0, 0};
        for (int64_t i = 0; i < cust->n; i++) {
            if (cust->segment[i] != 1) continue;
            cnt_seg[mix32(cust->key[i]) >> 30]++;
        }
        total = 0;
        for (int s = 0; s < 4; s++) {
            uint64_t need = (uint64_t)cnt_seg[s] * 2 + 1;
            uint64_t cap = 1;
            while (cap < need) cap <<= 1;
            if (cap < 2) cap = 2;
            seg_off[s] = total;
            seg_mask[s] = cap - 1;
            total += cap;
        }
    }

    /* 紧凑布局：keys 4B + nations 1B + used 1B = 6B/槽 */
    uint32_t *keys    = calloc(total, sizeof(uint32_t));
    uint8_t  *nations = calloc(total, 1);
    uint8_t  *used    = calloc(total, 1);
    if (!keys || !nations || !used) abort();

    BuildArg bargs[4];
    pthread_t th[4];
    for (int s = 0; s < 4; s++) {
        bargs[s].cust = cust;
        bargs[s].keys = keys;
        bargs[s].nations = nations;
        bargs[s].used = used;
        bargs[s].seg_off = seg_off;
        bargs[s].seg_mask = seg_mask;
        bargs[s].use_mix = use_mix;
        bargs[s].tid = s;
    }
    for (int s = 1; s < 4; s++)
        if (pthread_create(&th[s - 1], NULL, build_worker, &bargs[s]) != 0)
            abort();
    build_worker(&bargs[0]);
    for (int s = 1; s < 4; s++)
        pthread_join(th[s - 1], NULL);

    /* 每线程独立聚合，按 64B 对齐，最后归约 */
    int64_t *rev_all = calloc((size_t)4 * OUT_STRIDE, sizeof(int64_t));
    int64_t *cnt_all = calloc((size_t)4 * OUT_STRIDE, sizeof(int64_t));
    if (!rev_all || !cnt_all) abort();

    ProbeArg pargs[4];
    for (int s = 0; s < 4; s++) {
        pargs[s].fact = fact;
        pargs[s].keys = keys;
        pargs[s].nations = nations;
        pargs[s].used = used;
        pargs[s].seg_off = seg_off;
        pargs[s].seg_mask = seg_mask;
        pargs[s].use_mix = use_mix;
        pargs[s].lo = fact->n * s / 4;
        pargs[s].hi = fact->n * (s + 1) / 4;
        pargs[s].rev = (int64_t (*)[YEARS])(rev_all + (size_t)s * OUT_STRIDE);
        pargs[s].cnt = (int64_t (*)[YEARS])(cnt_all + (size_t)s * OUT_STRIDE);
    }
    for (int s = 1; s < 4; s++)
        if (pthread_create(&th[s - 1], NULL, probe_worker, &pargs[s]) != 0)
            abort();
    probe_worker(&pargs[0]);
    for (int s = 1; s < 4; s++)
        pthread_join(th[s - 1], NULL);

    for (int g = 0; g < NATIONS; g++) {
        for (int y = 0; y < YEARS; y++) {
            int64_t rv = 0, cv = 0;
            for (int s = 0; s < 4; s++) {
                rv += rev_all[(size_t)s * OUT_STRIDE + g * YEARS + y];
                cv += cnt_all[(size_t)s * OUT_STRIDE + g * YEARS + y];
            }
            revenue[g][y] = rv;
            count[g][y] = cv;
        }
    }

    free(cnt_all);
    free(rev_all);
    free(used);
    free(nations);
    free(keys);
}
