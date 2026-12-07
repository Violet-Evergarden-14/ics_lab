#include "kernel.h"

double run_kernel(const uint8_t *a, const int32_t *b, int n, int m, weight_fn w)
{
    int64_t total = 0;
	long temp_start_idx = 0;
    for (int i = 0; i < n; i++) {
		int w_cur = w(i);
		int64_t sum_temp = 0;
        for (int j = 0; j < m; j++) {
            sum_temp += a[temp_start_idx];
			++temp_start_idx;
		}
		total += w_cur * sum_temp;
	}
	int64_t temp = 0;
	for (int i = 0; i < m; i++) {
		temp += b[i];
	}
    return (double)(total + n * temp);
}
