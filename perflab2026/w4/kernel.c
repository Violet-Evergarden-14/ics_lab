// queue allocation
#include "kernel.h"
#include <pthread.h>

#define NUM 4
#define CHUNK 16384

typedef struct {
	const uint32_t* a;
	long n;
	long num_chunks;
	long* next_chunk;
	uint64_t sum;
} Task;

void* worker(void* arg) {
	Task* t = (Task*) arg;
	uint64_t s = 0;

	for(;;) {
		long c = __atomic_fetch_add(t->next_chunk, 1, __ATOMIC_RELAXED);
		if (c >= t->num_chunks) break;
		long start = c * CHUNK;
		long end = start + CHUNK;
		if (end > t->n) end = t->n;
		for (long i = start; i < end; ++i) s += elem(t->a[i]);
	}

	t->sum = s;
	return NULL;
}

uint64_t run_kernel(const uint32_t *a, long n)
{
    pthread_t threads[NUM];
	Task tasks[NUM];
	int started[NUM] = {0};
	long next_chunk = 0;
	long num_chunks = (n + CHUNK - 1) / CHUNK;
	for (int i = 0; i < NUM; ++i) {
		tasks[i].a = a;
		tasks[i].n = n;
		tasks[i].num_chunks = num_chunks;
		tasks[i].next_chunk = &next_chunk;
		tasks[i].sum = 0;

		started[i] = (pthread_create(&threads[i], NULL, worker, &tasks[i]) == 0);
	}
	uint64_t s = 0;
	for (int i = 0; i < NUM; ++i) {
		if (!started[i]) continue;
		pthread_join(threads[i], NULL);
		s += tasks[i].sum;
	}
    return s;
}

// one-time allocation
/*
#include "kernel.h"
#include <pthread.h>

#define NUM 4

typedef struct {
	const uint32_t* a;
	long start, end;
	uint64_t sum;
} Task;

void* worker(void* arg) {
	Task* t = (Task*) arg;
	uint64_t s = 0;
	long start = t->start, end = t->end;
	uint32_t* a = t->a;
	for (long i = start; i < end; ++i) {
		s += elem(a[i]);
	}
	t->sum = s;
	return NULL;
}

uint64_t run_kernel(const uint32_t *a, long n)
{
    uint64_t s = 0;
	pthread_t threads[NUM];
    Task tasks[NUM];

	long part = n / NUM;
	if (part != 0) {
		for (long i = 0; i < NUM - 1; ++i) {
			tasks[i].a = a;
			tasks[i].start = part * i;
			tasks[i].end = tasks[i].start + part;
			tasks[i].sum = 0;

			pthread_create(&threads[i], NULL, worker, &tasks[i]);
		}
		tasks[NUM - 1].a = a;
		tasks[NUM - 1].start = part * (NUM - 1);
		tasks[NUM - 1].end = n;
		tasks[NUM  -1].sum = 0;
		pthread_create(&threads[NUM - 1], NULL, worker, &tasks[NUM - 1]);

		for (long i = 0; i < NUM; i++) pthread_join(threads[i], NULL);
		for (long i = 0; i < NUM; i++) s += tasks[i].sum;
	} else {
		for (long i = 0; i < n; i++) s += elem(a[i]);
	}
    return s;
}

*/