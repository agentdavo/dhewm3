/*
 * dos_slab.c — O(1) small-block (<=512 B) slab allocator front-end for DoomOS.
 *
 * Interposes malloc/free/calloc/realloc via GNU ld:
 *   -Wl,--wrap=malloc,--wrap=free,--wrap=calloc,--wrap=realloc
 *
 * 6 power-of-two size classes: 16, 32, 64, 128, 256, 512 bytes (all >=16B
 * aligned). Backed by a single contiguous 32 MiB arena carved lazily once from
 * __real_malloc() (no static .bss zeroing cost at boot, and 100% disjoint from
 * newlib dlmalloc's remaining heap). Each 4 KiB page is bump-carved on demand
 * for one size class; g_page_cls[off >> 12] maps any slab pointer back to its
 * class in O(1).
 *
 * Single-hart fast path (!g_dos_threads_multi) uses zero atomics. Once worker
 * harts start, each size class uses its own 64B-padded TTAS spinlock.
 * Allocations >512B, pointers outside the slab arena, and pool exhaustion fall
 * straight through to newlib's __real_{malloc,free,calloc,realloc}.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "dos/boot/bm_pause.h"
#include "dos/runtime/dos_thread.h"

extern void *__real_malloc(size_t n);
extern void  __real_free(void *p);
extern void *__real_calloc(size_t nmemb, size_t size);
extern void *__real_realloc(void *p, size_t n);

#define SLAB_NUM_CLASSES 6u
#define SLAB_MAX_SIZE    512u
#define SLAB_PAGE_SHIFT  12u
#define SLAB_PAGE_SIZE   (1u << SLAB_PAGE_SHIFT) /* 4096 bytes */
#define SLAB_POOL_SIZE   (32u * 1024u * 1024u)    /* 32 MiB     */
#define SLAB_MAX_PAGES   (SLAB_POOL_SIZE >> SLAB_PAGE_SHIFT) /* 8192 */

typedef struct __attribute__((aligned(64))) {
	void             *freelist;
	uint8_t          *bump_cur;
	uint8_t          *bump_end;
	volatile uint32_t lock;
	uint32_t          _pad;
} slab_class_t;

static slab_class_t g_slab_classes[SLAB_NUM_CLASSES];
static uint8_t      g_page_cls[SLAB_MAX_PAGES];

static uintptr_t    g_slab_base;
static uintptr_t    g_slab_span;      /* 0 until arena ready -> fast-path rejects cleanly */
static uint32_t     g_slab_max_pages;
static uint32_t     g_slab_next_page;
static volatile int g_slab_state;     /* 0=uninit, 1=initing, 2=ready, 3=disabled */
static __thread int tls_slab_ready;   /* per-hart latch: 1 once acquire-synced with state==2 */

static inline unsigned slab_size_to_class(size_t n)
{
#if defined(__riscv_zbb)
	if (n <= 16u)
		return 0u;
	return (unsigned)(28 - __builtin_clz((unsigned)(n - 1u)));
#else
	if (n <= 64u)
		return (n <= 16u) ? 0u : ((n <= 32u) ? 1u : 2u);
	return (n <= 128u) ? 3u : ((n <= 256u) ? 4u : 5u);
#endif
}

static inline size_t slab_class_size(unsigned cls)
{
	return (size_t)16u << cls;
}

static inline void slab_lock(slab_class_t *c)
{
	for (;;) {
		if (__atomic_exchange_n(&c->lock, 1u, __ATOMIC_ACQUIRE) == 0u)
			return;
		while (__atomic_load_n(&c->lock, __ATOMIC_RELAXED) != 0u)
			bm_pause();
	}
}

static inline void slab_unlock(slab_class_t *c)
{
	__atomic_store_n(&c->lock, 0u, __ATOMIC_RELEASE);
}

__attribute__((noinline))
static void slab_init_slow(void)
{
	static const size_t try_sizes[] = {
		SLAB_POOL_SIZE,
		16u * 1024u * 1024u,
		4u * 1024u * 1024u
	};
	int expected = 0;
	if (!__atomic_compare_exchange_n(&g_slab_state, &expected, 1,
	                                 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
		return;

	void *raw = NULL;
	size_t pool_sz = 0;
	for (unsigned i = 0; i < (unsigned)(sizeof(try_sizes) / sizeof(try_sizes[0])); ++i) {
		raw = __real_malloc(try_sizes[i] + SLAB_PAGE_SIZE);
		if (raw) {
			pool_sz = try_sizes[i];
			break;
		}
	}

	if (!raw) {
		__atomic_store_n(&g_slab_state, 3, __ATOMIC_RELEASE);
		return;
	}

	uintptr_t aligned = ((uintptr_t)raw + (SLAB_PAGE_SIZE - 1u)) &
	                    ~(uintptr_t)(SLAB_PAGE_SIZE - 1u);
	g_slab_base = aligned;
	g_slab_max_pages = (uint32_t)(pool_sz >> SLAB_PAGE_SHIFT);
	g_slab_next_page = 0u;
	__atomic_store_n(&g_slab_span, (uintptr_t)pool_sz, __ATOMIC_RELEASE);
	__atomic_store_n(&g_slab_state, 2, __ATOMIC_RELEASE);
}

/* Carve one fresh 4 KiB page for `cls` and return its first `cls_sz` block.
 * Caller holds c->lock if multi != 0. */
__attribute__((noinline))
static void *slab_carve_page(slab_class_t *c, unsigned cls, size_t cls_sz, int multi)
{
	uint32_t page_idx;
	if (!multi) {
		page_idx = g_slab_next_page;
		if (__builtin_expect(page_idx >= g_slab_max_pages, 0))
			return NULL;
		g_slab_next_page = page_idx + 1u;
	} else {
		for (;;) {
			page_idx = __atomic_load_n(&g_slab_next_page, __ATOMIC_RELAXED);
			if (__builtin_expect(page_idx >= g_slab_max_pages, 0))
				return NULL;
			if (__atomic_compare_exchange_n(&g_slab_next_page, &page_idx, page_idx + 1u,
			                                0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
				break;
		}
	}

	g_page_cls[page_idx] = (uint8_t)cls;
	uint8_t *page = (uint8_t *)(g_slab_base + ((uintptr_t)page_idx << SLAB_PAGE_SHIFT));
	c->bump_cur = page + cls_sz;
	c->bump_end = page + SLAB_PAGE_SIZE;
	return page;
}

__attribute__((noinline))
static void *slab_carve_or_real(slab_class_t *c, unsigned cls, size_t cls_sz, size_t n, int multi)
{
	void *p;
	if (!multi) {
		p = slab_carve_page(c, cls, cls_sz, 0);
	} else {
		p = slab_carve_page(c, cls, cls_sz, 1);
		slab_unlock(c);
	}
	return p ? p : __real_malloc(n);
}

static inline void *slab_alloc(size_t n)
{
	unsigned cls = slab_size_to_class(n);
	slab_class_t *c = &g_slab_classes[cls];
	int multi = __atomic_load_n(&g_dos_threads_multi, __ATOMIC_RELAXED);
	void *p;

	if (!multi) {
		p = c->freelist;
		if (__builtin_expect(p != NULL, 1)) {
			c->freelist = *(void **)p;
			return p;
		}
		uint8_t *cur = c->bump_cur;
		size_t cls_sz = slab_class_size(cls);
		if (__builtin_expect(cur < c->bump_end, 1)) {
			c->bump_cur = cur + cls_sz;
			return cur;
		}
		return slab_carve_page(c, cls, cls_sz, 0);
	}

	slab_lock(c);
	p = c->freelist;
	if (__builtin_expect(p != NULL, 1)) {
		c->freelist = *(void **)p;
		slab_unlock(c);
		return p;
	}
	uint8_t *cur = c->bump_cur;
	size_t cls_sz = slab_class_size(cls);
	if (__builtin_expect(cur < c->bump_end, 1)) {
		c->bump_cur = cur + cls_sz;
		slab_unlock(c);
		return cur;
	}
	p = slab_carve_page(c, cls, cls_sz, 1);
	slab_unlock(c);
	return p;
}

static inline void slab_free_fast(void *p, uintptr_t off)
{
	unsigned cls = g_page_cls[off >> SLAB_PAGE_SHIFT];
	slab_class_t *c = &g_slab_classes[cls];

	if (!__atomic_load_n(&g_dos_threads_multi, __ATOMIC_RELAXED)) {
		*(void **)p = c->freelist;
		c->freelist = p;
		return;
	}

	slab_lock(c);
	*(void **)p = c->freelist;
	c->freelist = p;
	slab_unlock(c);
}

__attribute__((noinline))
static int slab_ensure_ready(void)
{
	int st = __atomic_load_n(&g_slab_state, __ATOMIC_ACQUIRE);
	if (st == 0) {
		slab_init_slow();
		st = __atomic_load_n(&g_slab_state, __ATOMIC_ACQUIRE);
	}
	if (st == 2) {
		tls_slab_ready = 1;
		return 1;
	}
	return 0;
}

__attribute__((noinline))
static void *slab_malloc_slow(size_t n)
{
	if (n <= SLAB_MAX_SIZE && slab_ensure_ready()) {
		void *p = slab_alloc(n);
		if (p)
			return p;
	}
	return __real_malloc(n);
}

void *__wrap_malloc(size_t n)
{
	if (__builtin_expect(n > SLAB_MAX_SIZE || !tls_slab_ready, 0))
		return slab_malloc_slow(n);

	unsigned cls = slab_size_to_class(n);
	slab_class_t *c = &g_slab_classes[cls];
	if (!__atomic_load_n(&g_dos_threads_multi, __ATOMIC_RELAXED)) {
		void *p = c->freelist;
		if (__builtin_expect(p != NULL, 1)) {
			c->freelist = *(void **)p;
			return p;
		}
		uint8_t *cur = c->bump_cur;
		size_t cls_sz = slab_class_size(cls);
		if (__builtin_expect(cur < c->bump_end, 1)) {
			c->bump_cur = cur + cls_sz;
			return cur;
		}
		return slab_carve_or_real(c, cls, cls_sz, n, 0);
	}

	slab_lock(c);
	void *p = c->freelist;
	if (__builtin_expect(p != NULL, 1)) {
		c->freelist = *(void **)p;
		slab_unlock(c);
		return p;
	}
	uint8_t *cur = c->bump_cur;
	size_t cls_sz = slab_class_size(cls);
	if (__builtin_expect(cur < c->bump_end, 1)) {
		c->bump_cur = cur + cls_sz;
		slab_unlock(c);
		return cur;
	}
	return slab_carve_or_real(c, cls, cls_sz, n, 1);
}

void __wrap_free(void *p)
{
	if (__builtin_expect(!p, 0))
		return;
	uintptr_t off = (uintptr_t)p - g_slab_base;
	if (__builtin_expect(off < g_slab_span, 1)) {
		slab_free_fast(p, off);
		return;
	}
	__real_free(p);
}

void *__wrap_calloc(size_t nmemb, size_t size)
{
	size_t total;
	if (__builtin_expect(__builtin_mul_overflow(nmemb, size, &total), 0))
		return NULL;

	if (__builtin_expect(total <= SLAB_MAX_SIZE, 1)) {
		if (__builtin_expect(!tls_slab_ready, 0) && !slab_ensure_ready())
			return __real_calloc(nmemb, size);
		void *p = slab_alloc(total);
		if (__builtin_expect(p != NULL, 1)) {
			if (total > 0u)
				memset(p, 0, total);
			return p;
		}
	}
	return __real_calloc(nmemb, size);
}

void *__wrap_realloc(void *p, size_t n)
{
	if (__builtin_expect(!p, 0))
		return __wrap_malloc(n);
	if (__builtin_expect(n == 0u, 0)) {
		__wrap_free(p);
		return NULL;
	}

	uintptr_t off = (uintptr_t)p - g_slab_base;
	if (__builtin_expect(off < g_slab_span, 1)) {
		unsigned cls = g_page_cls[off >> SLAB_PAGE_SHIFT];
		size_t cls_sz = slab_class_size(cls);
		if (n <= cls_sz)
			return p;
		void *np = __wrap_malloc(n);
		if (__builtin_expect(!np, 0))
			return NULL;
		memcpy(np, p, cls_sz);
		slab_free_fast(p, off);
		return np;
	}

	return __real_realloc(p, n);
}
