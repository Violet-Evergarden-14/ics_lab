#include "kernel.h"

void run_kernel(const int32_t *A, const int32_t *B, int64_t *C, int n)
{
    int ii = 0;

    /* ================= 完整 8x8 块：内层全是编译期常量 ================= */
    for (; ii + 7 < n; ii += 8) {
        for (int jj = 0; jj + 7 < n; jj += 8) {
            int64_t acc[8][8] = {{0}};

            for (int k = 0; k < n; k++) {
                const int32_t *brow = B + (long)k * n + jj;
                for (int i = 0; i < 8; i++) {          /* 常量 8 */
                    int64_t a = A[(long)(ii + i) * n + k];
                    for (int j = 0; j < 8; j++)        /* 常量 8 */
                        acc[i][j] += a * brow[j];
                }
            }

            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 8; j++)
                    C[(long)(ii + i) * n + jj + j] = acc[i][j];
        }
    }

    /* 循环退出时 ii 就是最大的 8 的倍数 */
    int nb = ii;

    /* ================= 边缘 1：底部不足 8 行，覆盖所有列 ================= */
    for (int i = nb; i < n; i++)
        for (int j = 0; j < n; j++) {
            int64_t s = 0;
            for (int k = 0; k < n; k++)
                s += (int64_t)A[(long)i * n + k] * B[(long)k * n + j];
            C[(long)i * n + j] = s;
        }

    /* ================= 边缘 2：右侧不足 8 列，只补前 nb 行 ================= */
    for (int i = 0; i < nb; i++)
        for (int j = nb; j < n; j++) {
            int64_t s = 0;
            for (int k = 0; k < n; k++)
                s += (int64_t)A[(long)i * n + k] * B[(long)k * n + j];
            C[(long)i * n + j] = s;
        }
}
