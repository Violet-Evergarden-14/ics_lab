#include "kernel.h"

/* 上一届的同学交上来的版本：手动展开 4 路"让它更快"。
 * 本地随手试了几个数没问题，交上去却判错了。 */
int64_t run_kernel(const int32_t *a, int n)
{
    int64_t sum = 0;
	int i = 0;
    for (i = 0; i + 3 < n; i += 4) {
		int64_t part_sum = 0;
		for (int j = 0; j < 4; j++) {
			int64_t temp = a[i + j];
			part_sum += temp * temp;
		}
        sum += part_sum;
	}
    while (i < n) {sum += a[i] * a[i]; ++i;}
	return sum;
}
