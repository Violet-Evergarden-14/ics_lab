#include "kernel.h"
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <sched.h>

// 目前这个是分了写，算，预计算核的，但是实际上应该是哪个空了就用哪个
// 所以还有跟进的空间

#define NPARAM 2
#ifndef KSPLIT
#define KSPLIT 4          /* 必须是 2 的幂且整除 STRIDE；-O2 可试 2 */
#endif
#define YBUF   8          /* 链核 -> 写核的环形槽数 */

#if (STRIDE % KSPLIT) != 0
#error "STRIDE must be divisible by KSPLIT"
#endif
#define SEG (STRIDE / KSPLIT)

typedef struct { uint32_t M, B; } Coef;

typedef struct {
    const uint8_t  *c;
    long            n;
    const uint32_t *ta, *tb;
    long            num_full;      /* n / STRIDE */
    long            num_chunks;    /* num_full + (n%STRIDE != 0) */
    int             has_tail;
    Coef           *coef;
    int            *ready;
    uint32_t       *yring;
    int            *ystate;
    uint32_t       *out;
    uint32_t        y0;
    uint32_t        y_final;
} Ctx;

typedef struct { Ctx *ctx; int id; } ParamArg;

static inline void compose_full(Ctx *x, long begin, Coef *out)
{
    uint32_t M[KSPLIT], B[KSPLIT];
    for (int s = 0; s < KSPLIT; s++) { M[s] = 1; B[s] = 0; }

    for (long t = 0; t < SEG; t++) {
        for (int s = 0; s < KSPLIT; s++) {
            long idx = begin + (long)s * SEG + t;
            uint32_t m = x->ta[x->c[idx]];
            uint32_t b = x->tb[x->c[idx]];
            M[s] = m * M[s];
            B[s] = m * B[s] + b;
        }
    }

    uint32_t Mt = M[0], Bt = B[0];
    for (int s = 1; s < KSPLIT; s++) {
        Mt = M[s] * Mt;
        Bt = M[s] * Bt + B[s];
    }
    out->M = Mt;
    out->B = Bt;
}

static inline void compose_tail(Ctx *x, long begin, long end, Coef *out)
{
    uint32_t M = 1, B = 0;
    for (long i = begin; i < end; i++) {
        uint32_t m = x->ta[x->c[i]];
        uint32_t b = x->tb[x->c[i]];
        M = m * M;
        B = m * B + b;
    }
    out->M = M;
    out->B = B;
}

/* ---------- 2 个参数核 ---------- */
static void *param_worker(void *arg)
{
    ParamArg *pa = (ParamArg *)arg;
    Ctx *x = pa->ctx;

    for (long j = pa->id; j < x->num_full; j += NPARAM) {
        compose_full(x, j * STRIDE, &x->coef[j]);
        __atomic_store_n(&x->ready[j], 1, __ATOMIC_RELEASE);
    }

    if (pa->id == 0 && x->has_tail) {
        long j = x->num_full;
        compose_tail(x, j * STRIDE, x->n, &x->coef[j]);
        __atomic_store_n(&x->ready[j], 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

/* ---------- 1 个链核 ---------- */
static void *chain_worker(void *arg)
{
    Ctx *x = (Ctx *)arg;
    uint32_t y = x->y0;

    for (long j = 0; j < x->num_chunks; j++) {
        while (__atomic_load_n(&x->ready[j], __ATOMIC_ACQUIRE) == 0)
            sched_yield();

        y = x->coef[j].M * y + x->coef[j].B;

        if (j < x->num_full) {
            int s = (int)(j % YBUF);
            while (__atomic_load_n(&x->ystate[s], __ATOMIC_ACQUIRE) != 0)
                sched_yield();
            x->yring[s] = y;
            __atomic_store_n(&x->ystate[s], 1, __ATOMIC_RELEASE);
        }
    }

    x->y_final = y;
    return NULL;
}

/* ---------- 1 个写核 ---------- */
static void *writer_worker(void *arg)
{
    Ctx *x = (Ctx *)arg;

    for (long j = 0; j < x->num_full; j++) {
        int s = (int)(j % YBUF);
        while (__atomic_load_n(&x->ystate[s], __ATOMIC_ACQUIRE) != 1)
            sched_yield();
        x->out[j] = x->yring[s];
        __atomic_store_n(&x->ystate[s], 0, __ATOMIC_RELEASE);
    }
    return NULL;
}

uint32_t run_kernel(const uint8_t *c, long n,
                    const uint32_t ta[256], const uint32_t tb[256],
                    uint32_t y0, uint32_t *out)
{
    if (n <= 0) return y0;

    if (n < 4 * STRIDE) {              /* 太小直接串行 */
        uint32_t y = y0;
        for (long i = 0; i < n; i++) {
            y = ta[c[i]] * y + tb[c[i]];
            if ((i + 1) % STRIDE == 0) out[i / STRIDE] = y;
        }
        return y;
    }

    Ctx x;
    x.c = c; x.n = n; x.ta = ta; x.tb = tb;
    x.num_full   = n / STRIDE;
    x.has_tail   = (n % STRIDE) != 0;
    x.num_chunks = x.num_full + x.has_tail;
    x.out = out; x.y0 = y0; x.y_final = y0;

    x.coef   = malloc((size_t)x.num_chunks * sizeof(Coef));
    x.ready  = calloc((size_t)x.num_chunks, sizeof(int));
    x.yring  = malloc(YBUF * sizeof(uint32_t));
    x.ystate = calloc(YBUF, sizeof(int));

    pthread_t tp[NPARAM], tc, tw;
    ParamArg pa[NPARAM];

    for (int p = 0; p < NPARAM; p++) {
        pa[p].ctx = &x;
        pa[p].id  = p;
        pthread_create(&tp[p], NULL, param_worker, &pa[p]);
    }
    pthread_create(&tc, NULL, chain_worker, &x);
    pthread_create(&tw, NULL, writer_worker, &x);

    for (int p = 0; p < NPARAM; p++) pthread_join(tp[p], NULL);
    pthread_join(tc, NULL);
    pthread_join(tw, NULL);

    uint32_t ret = x.y_final;

    free(x.coef); free(x.ready); free(x.yring); free(x.ystate);
    return ret;
}
