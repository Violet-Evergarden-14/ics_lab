#include "kernel.h"

long run_kernel(const int32_t *a, long n, int32_t *out)
{
    long k = 0;
    for (long i = 0; i < n; i++) {
		int temp = a[i];
		int sign = (~(temp >> 31)) & temp;
		out[k] = sign;
		k += !!sign;
	}
    return k;
}
