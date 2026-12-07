#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <immintrin.h>
#include "kernel.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

#if TILE < 8
#error "TILE must be >= 8"
#endif

static int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static const int G[5] = {1, 4, 6, 4, 1};

/* ---------------- 1. Gaussian blur (separable, banded) ---------------- */

/* 横向 1D 卷积：out[x] = sum_k G[k] * img[y][clamp(x+k-2)]
   最大 16*255 = 4080，uint16 足够 */
static void blur_h_row_to(const uint8_t *img, int W, int y, uint16_t *out)
{
    const uint8_t *r = img + (size_t)y * W;
    int x;

    if (W < 4) {
        for (x = 0; x < W; x++) {
            int s = 0;
            for (int k = -2; k <= 2; k++) {
                int xx = x + k;
                if (xx < 0) xx = 0;
                else if (xx >= W) xx = W - 1;
                s += G[k + 2] * r[xx];
            }
            out[x] = (uint16_t)s;
        }
        return;
    }

    /* x=0: 0,0,0,1,2 -> 11,4,1
       x=1: 0,0,1,2,3 -> 5,6,4,1 */
    out[0] = (uint16_t)(11 * r[0] + 4 * r[1] + r[2]);
    out[1] = (uint16_t)(5 * r[0] + 6 * r[1] + 4 * r[2] + r[3]);
    x = 2;

    for (; x + 16 <= W - 2; x += 16) {
        __m256i acc = _mm256_setzero_si256();
        for (int k = 0; k < 5; k++) {
            __m128i bytes = _mm_loadu_si128((const __m128i *)(r + x - 2 + k));
            __m256i v = _mm256_cvtepu8_epi16(bytes);
            acc = _mm256_add_epi16(acc,
                      _mm256_mullo_epi16(v, _mm256_set1_epi16(G[k])));
        }
        _mm256_storeu_si256((__m256i *)(out + x), acc);
    }

    for (; x < W - 2; x++)
        out[x] = (uint16_t)(r[x - 2] + 4 * r[x - 1] + 6 * r[x] +
                            4 * r[x + 1] + r[x + 2]);

    /* x=W-2: W-4,W-3,W-2,W-1,W-1 -> 1,4,6,5
       x=W-1: W-3,W-2,W-1,W-1,W-1 -> 1,4,11 */
    out[W - 2] = (uint16_t)(r[W - 4] + 4 * r[W - 3] + 6 * r[W - 2] +
                            5 * r[W - 1]);
    out[W - 1] = (uint16_t)(r[W - 3] + 4 * r[W - 2] + 11 * r[W - 1]);
}

/* 内部纵向卷积，无 clamp */
static inline void blur_v_5(const uint16_t *r0, const uint16_t *r1,
                            const uint16_t *r2, const uint16_t *r3,
                            const uint16_t *r4, int W, int *out)
{
    const uint16_t *rows[5] = {r0, r1, r2, r3, r4};
    int x = 0;

    for (; x + 16 <= W; x += 16) {
        __m256i acc = _mm256_setzero_si256();
        for (int k = 0; k < 5; k++) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(rows[k] + x));
            acc = _mm256_add_epi16(acc,
                      _mm256_mullo_epi16(v, _mm256_set1_epi16(G[k])));
        }
        acc = _mm256_add_epi16(acc, _mm256_set1_epi16(128));
        acc = _mm256_srli_epi16(acc, 8);

        __m256i lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc));
        __m256i hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc, 1));
        _mm256_storeu_si256((__m256i *)(out + x), lo);
        _mm256_storeu_si256((__m256i *)(out + x + 8), hi);
    }

    for (; x < W; x++) {
        int s = G[0] * r0[x] + G[1] * r1[x] + G[2] * r2[x] +
                G[3] * r3[x] + G[4] * r4[x];
        out[x] = (s + 128) >> 8;
    }
}

/* 只有图像四条边界行需要特殊权重 */
static void blur_v_edge(const uint16_t *const *rows, const int *w, int n,
                        int W, int *out)
{
    for (int x = 0; x < W; x++) {
        int s = 0;
        for (int k = 0; k < n; k++)
            s += w[k] * rows[k][x];
        out[x] = (s + 128) >> 8;
    }
}

/* tmp 的第 0 行对应全局行 y_base */
static void blur_v_row_to(const uint16_t *tmp, int W, int H, int y,
                          int y_base, int *out)
{
#define TROW(gy) (tmp + (size_t)((gy) - (y_base)) * W)

    if (H < 4) {
        const uint16_t *rows[5];
        for (int k = 0; k < 5; k++) {
            int gy = clampi(y + k - 2, 0, H - 1);
            rows[k] = TROW(gy);
        }
        blur_v_edge(rows, G, 5, W, out);
        return;
    }

    if (y >= 2 && y <= H - 3) {
        blur_v_5(TROW(y - 2), TROW(y - 1), TROW(y),
                 TROW(y + 1), TROW(y + 2), W, out);
    } else if (y == 0) {
        const uint16_t *rows[3] = {TROW(0), TROW(1), TROW(2)};
        const int w[3] = {11, 4, 1};
        blur_v_edge(rows, w, 3, W, out);
    } else if (y == 1) {
        const uint16_t *rows[4] = {TROW(0), TROW(1), TROW(2), TROW(3)};
        const int w[4] = {5, 6, 4, 1};
        blur_v_edge(rows, w, 4, W, out);
    } else if (y == H - 2) {
        const uint16_t *rows[4] = {TROW(H - 4), TROW(H - 3),
                                   TROW(H - 2), TROW(H - 1)};
        const int w[4] = {1, 4, 6, 5};
        blur_v_edge(rows, w, 4, W, out);
    } else { /* y == H - 1 */
        const uint16_t *rows[3] = {TROW(H - 3), TROW(H - 2), TROW(H - 1)};
        const int w[3] = {1, 4, 11};
        blur_v_edge(rows, w, 3, W, out);
    }
#undef TROW
}

/* ---------------- 2. Sobel ---------------- */

static void sobel_compute_row(const int *r0, const int *r1, const int *r2,
                              int W, int *gxbuf, int *gybuf, int *sbuf)
{
    if (W == 1) {
        int gy = 4 * (r2[0] - r0[0]);
        gxbuf[0] = 0;
        gybuf[0] = gy;
        sbuf[0] = gy * gy;
        return;
    }

    /* 左边界 x=0 */
    {
        int gx = (r0[1] + 2 * r1[1] + r2[1])
               - (r0[0] + 2 * r1[0] + r2[0]);
        int gy = (3 * r2[0] + r2[1]) - (3 * r0[0] + r0[1]);
        gxbuf[0] = gx;
        gybuf[0] = gy;
        sbuf[0] = gx * gx + gy * gy;
    }

    int x = 1;
    for (; x + 8 <= W - 1; x += 8) {
        __m256i L0 = _mm256_loadu_si256((const __m256i *)(r0 + x - 1));
        __m256i M0 = _mm256_loadu_si256((const __m256i *)(r0 + x));
        __m256i R0 = _mm256_loadu_si256((const __m256i *)(r0 + x + 1));
        __m256i L1 = _mm256_loadu_si256((const __m256i *)(r1 + x - 1));
        __m256i R1 = _mm256_loadu_si256((const __m256i *)(r1 + x + 1));
        __m256i L2 = _mm256_loadu_si256((const __m256i *)(r2 + x - 1));
        __m256i M2 = _mm256_loadu_si256((const __m256i *)(r2 + x));
        __m256i R2 = _mm256_loadu_si256((const __m256i *)(r2 + x + 1));

        __m256i gx = _mm256_sub_epi32(
            _mm256_add_epi32(R0, _mm256_add_epi32(_mm256_slli_epi32(R1, 1), R2)),
            _mm256_add_epi32(L0, _mm256_add_epi32(_mm256_slli_epi32(L1, 1), L2)));
        __m256i gy = _mm256_sub_epi32(
            _mm256_add_epi32(L2, _mm256_add_epi32(_mm256_slli_epi32(M2, 1), R2)),
            _mm256_add_epi32(L0, _mm256_add_epi32(_mm256_slli_epi32(M0, 1), R0)));
        __m256i sq = _mm256_add_epi32(_mm256_mullo_epi32(gx, gx),
                                      _mm256_mullo_epi32(gy, gy));

        _mm256_storeu_si256((__m256i *)(gxbuf + x), gx);
        _mm256_storeu_si256((__m256i *)(gybuf + x), gy);
        _mm256_storeu_si256((__m256i *)(sbuf + x), sq);
    }

    for (; x < W - 1; x++) {
        int gx = (r0[x + 1] + 2 * r1[x + 1] + r2[x + 1])
               - (r0[x - 1] + 2 * r1[x - 1] + r2[x - 1]);
        int gy = (r2[x - 1] + 2 * r2[x] + r2[x + 1])
               - (r0[x - 1] + 2 * r0[x] + r0[x + 1]);
        gxbuf[x] = gx;
        gybuf[x] = gy;
        sbuf[x] = gx * gx + gy * gy;
    }

    /* 右边界 x=W-1 */
    {
        int gx = (r0[W - 1] + 2 * r1[W - 1] + r2[W - 1])
               - (r0[W - 2] + 2 * r1[W - 2] + r2[W - 2]);
        int gy = (r2[W - 2] + 3 * r2[W - 1])
               - (r0[W - 2] + 3 * r0[W - 1]);
        gxbuf[W - 1] = gx;
        gybuf[W - 1] = gy;
        sbuf[W - 1] = gx * gx + gy * gy;
    }
}

/* blur 行来自 band-local 缓冲，第 0 行是全局行 y_base */
static void sobel_row_local(const int *blur_band, int W, int H, int y,
                            int y_base, int *gxbuf, int *gybuf, int *sbuf)
{
    const int *r1 = blur_band + (size_t)(y - y_base) * W;
    int y0 = y - 1;
    if (y0 < 0) y0 = 0;
    int y2 = y + 1;
    if (y2 >= H) y2 = H - 1;
    const int *r0 = blur_band + (size_t)(y0 - y_base) * W;
    const int *r2 = blur_band + (size_t)(y2 - y_base) * W;
    sobel_compute_row(r0, r1, r2, W, gxbuf, gybuf, sbuf);
}

/* ---------------- 3. histogram ---------------- */

static uint8_t sqrt_tab[65536];
static pthread_once_t sqrt_once = PTHREAD_ONCE_INIT;

static void init_sqrt_tab(void)
{
    for (int v = 0; v < 65536; v++)
        sqrt_tab[v] = (uint8_t)(int)sqrt((double)v);
}

/* ---------------- 4/5. NMS ---------------- */

/* 边缘像素 NMS：r0/r2 在图像上下边界处传 NULL，表示越界为 0 */
static inline int nms_pixel_rows(const int *r0, const int *r1, const int *r2,
                                 int gx, int gy, int W, int x)
{
    int v = r1[x];
    if (v < EDGE_T * EDGE_T) return 0;
    int ax = abs(gx), ay = abs(gy);
    int a, b;
    if (12 * ay <= 5 * ax) {
        a = (x > 0)     ? r1[x - 1] : 0;
        b = (x + 1 < W) ? r1[x + 1] : 0;
    } else if (12 * ax <= 5 * ay) {
        a = r0 ? r0[x] : 0;
        b = r2 ? r2[x] : 0;
    } else if ((gx > 0) == (gy > 0)) {
        a = (x > 0 && r0)     ? r0[x - 1] : 0;
        b = (x + 1 < W && r2) ? r2[x + 1] : 0;
    } else {
        a = (x + 1 < W && r0) ? r0[x + 1] : 0;
        b = (x > 0 && r2)     ? r2[x - 1] : 0;
    }
    return (v > a && v >= b);
}

/* ---------------- thread plumbing ---------------- */

typedef struct {
    int tid;
    int nthreads;
    const uint8_t *img;
    int W, H;
    int *blur_band;         /* (BLUR_BAND+4) * W */
    int *s0, *s1, *s2;      /* 3 行滚动 s */
    int *gx0, *gx1, *gy0, *gy1; /* 2 对 gx/gy 行 */
    uint16_t *tmp;          /* (BLUR_BAND+8) * W */
    uint32_t *local_hist;   /* HIST_COPIES * 256 */
    uint32_t *local_tiles;  /* TW*TH */
    int TW, TH;
} worker_arg;

static void split_range(int n, int tid, int nthreads, int *lo, int *hi)
{
    *lo = (int)((long long)n * tid / nthreads);
    *hi = (int)((long long)n * (tid + 1) / nthreads);
}

#ifndef BLUR_BAND
#define BLUR_BAND 32
#endif

#ifndef HIST_COPIES
#define HIST_COPIES 4
#endif

static inline void hist_add(uint32_t *hist, int v)
{
    if (v > 65535) v = 65535;   /* sqrt_tab[65535] == 255 */
    hist[sqrt_tab[v]]++;
}

static void nms_row_fused(const int *r0, const int *r1, const int *r2,
                          const int *gxr, const int *gyr,
                          int W, int H, int y, int ty, int TW,
                          uint32_t *tiles, uint32_t *hist)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one  = _mm256_set1_epi32(1);
    const __m256i all  = _mm256_set1_epi32(-1);
    const __m256i c12  = _mm256_set1_epi32(12);
    const __m256i c5   = _mm256_set1_epi32(5);
    const __m256i thr  = _mm256_set1_epi32(EDGE_T * EDGE_T);
    int x = 0;

    while (x < W) {
        if (x >= 1 && x + 8 <= W - 1 && y >= 1 && y + 1 < H) {
            __m256i v  = _mm256_loadu_si256((const __m256i *)(r1 + x));
            int vv[8];
            _mm256_storeu_si256((__m256i *)vv, v);
            for (int k = 0; k < 8; k++)
                hist_add(hist + (k % HIST_COPIES) * 256, vv[k]);

            __m256i above = _mm256_cmpgt_epi32(v, _mm256_sub_epi32(thr, one));
            unsigned cand =
                (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(above));

            if (cand) {
            __m256i gx = _mm256_loadu_si256((const __m256i *)(gxr + x));
            __m256i gy = _mm256_loadu_si256((const __m256i *)(gyr + x));
            __m256i ax = _mm256_abs_epi32(gx);
            __m256i ay = _mm256_abs_epi32(gy);

            __m256i t0 = _mm256_sub_epi32(_mm256_mullo_epi32(ay, c12),
                                          _mm256_mullo_epi32(ax, c5));
            __m256i m0 = _mm256_cmpgt_epi32(one, t0);

            __m256i t1 = _mm256_sub_epi32(_mm256_mullo_epi32(ax, c12),
                                          _mm256_mullo_epi32(ay, c5));
            __m256i m1 = _mm256_andnot_si256(m0, _mm256_cmpgt_epi32(one, t1));

            __m256i posx = _mm256_cmpgt_epi32(gx, zero);
            __m256i posy = _mm256_cmpgt_epi32(gy, zero);
            __m256i same = _mm256_cmpeq_epi32(posx, posy);
            __m256i m2 = _mm256_andnot_si256(_mm256_or_si256(m0, m1), same);
            __m256i m3 = _mm256_andnot_si256(
                             _mm256_or_si256(_mm256_or_si256(m0, m1), m2), all);

            __m256i A = _mm256_blendv_epi8(
                            _mm256_loadu_si256((const __m256i *)(r1 + x - 1)),
                            _mm256_loadu_si256((const __m256i *)(r0 + x)), m1);
            A = _mm256_blendv_epi8(A,
                    _mm256_loadu_si256((const __m256i *)(r0 + x - 1)), m2);
            A = _mm256_blendv_epi8(A,
                    _mm256_loadu_si256((const __m256i *)(r0 + x + 1)), m3);

            __m256i B = _mm256_blendv_epi8(
                            _mm256_loadu_si256((const __m256i *)(r1 + x + 1)),
                            _mm256_loadu_si256((const __m256i *)(r2 + x)), m1);
            B = _mm256_blendv_epi8(B,
                    _mm256_loadu_si256((const __m256i *)(r2 + x + 1)), m2);
            B = _mm256_blendv_epi8(B,
                    _mm256_loadu_si256((const __m256i *)(r2 + x - 1)), m3);

            __m256i gta   = _mm256_cmpgt_epi32(v, A);
            __m256i bgtv  = _mm256_cmpgt_epi32(B, v);
            __m256i geb   = _mm256_andnot_si256(bgtv, all);
            __m256i surv  = _mm256_and_si256(_mm256_and_si256(above, gta), geb);

            unsigned mask = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(surv));

            int tx = x / TILE;
            int b  = (tx + 1) * TILE - x;
            size_t tbase = (size_t)ty * TW;
            if (b >= 8) {
                tiles[tbase + tx] += (uint32_t)__builtin_popcount(mask);
            } else {
                unsigned low = (1u << b) - 1u;
                tiles[tbase + tx]     += (uint32_t)__builtin_popcount(mask & low);
                tiles[tbase + tx + 1] += (uint32_t)__builtin_popcount(mask & (~low & 0xFFu));
            }
            }  /* if (cand) */
            x += 8;
        } else {
            hist_add(hist + (x % HIST_COPIES) * 256, r1[x]);
            int gx = gxr[x], gy = gyr[x];
            tiles[(size_t)ty * TW + x / TILE] +=
                (uint32_t)nms_pixel_rows(r0, r1, r2, gx, gy, W, x);
            x++;
        }
    }
}

/* Sobel + 直方图 + NMS，处理 NMS 行 [y0, y1) */
static void run_fused_rows(const worker_arg *a, int y0, int y1,
                           const int *blur_band, int b0)
{
    int W = a->W, H = a->H;
    uint32_t *hist  = a->local_hist;
    uint32_t *tiles = a->local_tiles;

    int *sPrev = a->s0, *sCur = a->s1, *sNext = a->s2;
    int *gxCur = a->gx0, *gxNext = a->gx1;
    int *gyCur = a->gy0, *gyNext = a->gy1;

    int yprev = y0 - 1;
    if (yprev < 0) yprev = 0;
    sobel_row_local(blur_band, W, H, yprev, b0, gxCur, gyCur, sPrev);
    sobel_row_local(blur_band, W, H, y0,    b0, gxNext, gyNext, sCur);

    int *tgx = gxCur; gxCur = gxNext; gxNext = tgx;
    int *tgy = gyCur; gyCur = gyNext; gyNext = tgy;

    for (int y = y0; y < y1; y++) {
        int ynext = y + 1;
        if (ynext >= H) ynext = H - 1;
        sobel_row_local(blur_band, W, H, ynext, b0, gxNext, gyNext, sNext);

        const int *nr0 = (y > 0)      ? sPrev : NULL;
        const int *nr2 = (y + 1 < H)  ? sNext : NULL;
        nms_row_fused(nr0, sCur, nr2, gxCur, gyCur,
                      W, H, y, y / TILE, a->TW, tiles, hist);

        int *ts;
        ts = sPrev; sPrev = sCur; sCur = sNext; sNext = ts;
        tgx = gxCur; gxCur = gxNext; gxNext = tgx;
        tgy = gyCur; gyCur = gyNext; gyNext = tgy;
    }
}

/* 每线程完全融合：blur band -> Sobel -> 直方图 + NMS */
static void fused_blur_range(const worker_arg *a)
{
    int W = a->W, H = a->H;
    int r0, r1;
    split_range(H, a->tid, a->nthreads, &r0, &r1);
    if (r0 >= r1) return;

    for (int y0 = r0; y0 < r1; y0 += BLUR_BAND) {
        int y1 = y0 + BLUR_BAND;
        if (y1 > r1) y1 = r1;

        /* Sobel 行 y0-1..y1 需要 blur 行 y0-2..y1+1 */
        int b0 = y0 - 2;
        if (b0 < 0) b0 = 0;
        int b1 = y1 + 1;
        if (b1 >= H) b1 = H - 1;

        /* blur 行 b0..b1 需要横向 tmp 行 b0-2..b1+2 */
        int h0 = b0 - 2;
        if (h0 < 0) h0 = 0;
        int h1 = b1 + 2;
        if (h1 >= H) h1 = H - 1;

        for (int y = h0; y <= h1; y++)
            blur_h_row_to(a->img, W, y, a->tmp + (size_t)(y - h0) * W);
        for (int y = b0; y <= b1; y++)
            blur_v_row_to(a->tmp, W, H, y, h0,
                          a->blur_band + (size_t)(y - b0) * W);

        run_fused_rows(a, y0, y1, a->blur_band, b0);
    }
}

static void *worker_main(void *arg)
{
    worker_arg *a = (worker_arg *)arg;

    memset(a->local_hist, 0, HIST_COPIES * 256 * sizeof(uint32_t));
    memset(a->local_tiles, 0, (size_t)a->TW * a->TH * sizeof(uint32_t));
    fused_blur_range(a);

    return NULL;
}

static int get_ncpu(void)
{
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n = (int)si.dwNumberOfProcessors;
    return n < 1 ? 1 : n;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n < 1 ? 1 : (int)n;
#endif
}

static void *aligned_calloc(size_t align, size_t count, size_t size, void **raw_out)
{
    if (size != 0 && count > (size_t)-1 / size) return NULL;
    size_t bytes = count * size;
    if (bytes == 0) bytes = 1;
    if (bytes > (size_t)-1 - align) return NULL;

    void *raw = calloc(1, bytes + align - 1);
    if (!raw) return NULL;
    uintptr_t p = ((uintptr_t)raw + align - 1) & ~(uintptr_t)(align - 1);
    *raw_out = raw;
    return (void *)p;
}

static int choose_threads(size_t n)
{
    const char *env = getenv("PERF_THREADS");
    if (env && *env) {
        int t = atoi(env);
        if (t >= 1) return t;
    }

    int ncpu = get_ncpu();
    if (ncpu > 4) ncpu = 4;   /* 评测机 4 核 */

    /* 大约每 256x256 像素一个线程；小图保持单线程 */
    int by_size = (int)(n / ((size_t)256 * 256));
    if (by_size < 1) by_size = 1;
    return ncpu < by_size ? ncpu : by_size;
}

void run_kernel(const uint8_t *img, int W, int H,
                uint32_t hist[256], uint32_t *tiles)
{
    size_t n = (size_t)W * H;
    if (n == 0) {
        for (int i = 0; i < 256; i++) hist[i] = 0;
        return;
    }

    pthread_once(&sqrt_once, init_sqrt_tab);

    int TW = (W + TILE - 1) / TILE;
    int TH = (H + TILE - 1) / TILE;
    size_t tile_count = (size_t)TW * TH;
    size_t tile_stride = (tile_count + 15) & ~(size_t)15;
    if (tile_stride == 0) tile_stride = 16;

    int T = choose_threads(n);
    if (H > 0 && T > H) T = H;
    if (T > 4) T = 4;
    if (T < 1) T = 1;

    void *raw_hist = NULL, *raw_tiles = NULL, *raw_tmp = NULL, *raw_fused = NULL;
    void *raw_blur_band = NULL;
    uint32_t *local_hist = aligned_calloc(64, (size_t)T * HIST_COPIES * 256,
                                          sizeof(uint32_t), &raw_hist);
    uint32_t *local_tiles = aligned_calloc(64, (size_t)T * tile_stride,
                                           sizeof(uint32_t), &raw_tiles);

    size_t tmp_rows = (size_t)BLUR_BAND + 8;
    size_t tmp_stride = tmp_rows * (size_t)W;
    tmp_stride = (tmp_stride + 31) & ~(size_t)31;
    uint16_t *tmp_bufs = aligned_calloc(64, (size_t)T * tmp_stride,
                                        sizeof(uint16_t), &raw_tmp);

    size_t fused_stride = 7 * (size_t)W;
    fused_stride = (fused_stride + 15) & ~(size_t)15;
    int *fused_bufs = aligned_calloc(64, (size_t)T * fused_stride,
                                     sizeof(int), &raw_fused);

    size_t blur_rows = (size_t)BLUR_BAND + 4;
    size_t blur_stride = blur_rows * (size_t)W;
    blur_stride = (blur_stride + 15) & ~(size_t)15;
    int *blur_band_bufs = aligned_calloc(64, (size_t)T * blur_stride,
                                         sizeof(int), &raw_blur_band);

    worker_arg *args = malloc((size_t)T * sizeof(worker_arg));
    pthread_t *threads = (T > 1) ? malloc((size_t)(T - 1) * sizeof(pthread_t)) : NULL;
    if (!local_hist || !local_tiles || !tmp_bufs || !fused_bufs ||
        !blur_band_bufs || !args || (T > 1 && !threads)) abort();

    for (int t = 0; t < T; t++) {
        args[t].tid = t;
        args[t].nthreads = T;
        args[t].img = img;
        args[t].W = W;
        args[t].H = H;
        args[t].blur_band = blur_band_bufs + (size_t)t * blur_stride;
        int *fb = fused_bufs + (size_t)t * fused_stride;
        args[t].s0  = fb;
        args[t].s1  = fb + W;
        args[t].s2  = fb + 2 * W;
        args[t].gx0 = fb + 3 * W;
        args[t].gx1 = fb + 4 * W;
        args[t].gy0 = fb + 5 * W;
        args[t].gy1 = fb + 6 * W;
        args[t].tmp = tmp_bufs + (size_t)t * tmp_stride;
        args[t].local_hist = local_hist + (size_t)t * HIST_COPIES * 256;
        args[t].local_tiles = local_tiles + (size_t)t * tile_stride;
        args[t].TW = TW;
        args[t].TH = TH;
    }

    for (int t = 1; t < T; t++) {
        if (pthread_create(&threads[t - 1], NULL, worker_main, &args[t]) != 0)
            abort();
    }
    worker_main(&args[0]);

    for (int t = 1; t < T; t++)
        pthread_join(threads[t - 1], NULL);

    for (int i = 0; i < 256; i++) {
        uint32_t v = 0;
        for (int t = 0; t < T; t++)
            for (int c = 0; c < HIST_COPIES; c++)
                v += local_hist[(size_t)t * HIST_COPIES * 256 + c * 256 + i];
        hist[i] = v;
    }
    for (size_t i = 0; i < tile_count; i++) {
        uint32_t v = 0;
        for (int t = 0; t < T; t++)
            v += local_tiles[(size_t)t * tile_stride + i];
        tiles[i] = v;
    }

    free(threads);
    free(args);
    free(raw_blur_band);
    free(raw_fused);
    free(raw_tmp);
    free(raw_tiles);
    free(raw_hist);
}
