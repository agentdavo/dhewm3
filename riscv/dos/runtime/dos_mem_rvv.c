/*
 * dos_mem_rvv.c — RVV-accelerated libc memory & string routines for DoomOS.
 *
 * Linked into bm_boot BEFORE newlib's -lc so these strong symbols replace
 * newlib's scalar memcpy, memset, memmove, memcmp, strlen, strcmp, memchr,
 * strchr, strncmp, strncpy, and strcpy across the engine, idLib, gl4es, SDL3,
 * and DoomOS runtime.
 *
 * Stateless (no .bss/.data globals), safe as soon as sstatus.VS is enabled in
 * start.S. runtime.c keeps its own scalar bm_zero_range() for early .bss init.
 *
 * Compiled with -fno-tree-loop-distribute-patterns -O2 so GCC never rewrites
 * scalar tail/small loops back into recursive calls to memcpy/memset/memmove.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define DOS_MEM_USE_RVV 1
#else
#  define DOS_MEM_USE_RVV 0
#endif

#if DOS_MEM_USE_RVV
#  if defined(__riscv_v_fixed_vlen)
#    define DOS_MEM_E8M8_BYTES ((size_t)__riscv_v_fixed_vlen)
#  else
#    define DOS_MEM_E8M8_BYTES __riscv_vsetvlmax_e8m8()
#  endif
#endif

void *memcpy(void *dst, const void *src, size_t n)
{
	uint8_t *d = (uint8_t *)dst;
	const uint8_t *s = (const uint8_t *)src;

#if DOS_MEM_USE_RVV
	if (n < 32u) {
		if ((((uintptr_t)d | (uintptr_t)s) & 7u) == 0u) {
			while (n >= 8u) {
				*(uint64_t *)d = *(const uint64_t *)s;
				d += 8;
				s += 8;
				n -= 8;
			}
		} else if ((((uintptr_t)d | (uintptr_t)s) & 3u) == 0u) {
			while (n >= 4u) {
				*(uint32_t *)d = *(const uint32_t *)s;
				d += 4;
				s += 4;
				n -= 4;
			}
		}
		while (n--)
			*d++ = *s++;
		return dst;
	}

	const size_t chunk = DOS_MEM_E8M8_BYTES;
	while (n >= chunk) {
		vuint8m8_t v = __riscv_vle8_v_u8m8(s, __riscv_vsetvlmax_e8m8());
		__riscv_vse8_v_u8m8(d, v, __riscv_vsetvlmax_e8m8());
		s += chunk;
		d += chunk;
		n -= chunk;
	}
	if (n) {
		size_t vl = __riscv_vsetvl_e8m8(n);
		vuint8m8_t v = __riscv_vle8_v_u8m8(s, vl);
		__riscv_vse8_v_u8m8(d, v, vl);
	}
	return dst;
#else
	if ((((uintptr_t)d | (uintptr_t)s) & 7u) == 0u) {
		while (n >= 8u) {
			*(uint64_t *)d = *(const uint64_t *)s;
			d += 8;
			s += 8;
			n -= 8;
		}
	}
	while (n--)
		*d++ = *s++;
	return dst;
#endif
}

void *memset(void *dst, int c, size_t n)
{
	uint8_t *d = (uint8_t *)dst;
	uint8_t byte = (uint8_t)c;

#if DOS_MEM_USE_RVV
	if (n < 32u) {
		if (n >= 8u && (((uintptr_t)d & 7u) == 0u)) {
			uint64_t w = (uint64_t)byte * 0x0101010101010101ULL;
			while (n >= 8u) {
				*(uint64_t *)d = w;
				d += 8;
				n -= 8;
			}
		} else if (n >= 4u && (((uintptr_t)d & 3u) == 0u)) {
			uint32_t w = (uint32_t)byte * 0x01010101U;
			while (n >= 4u) {
				*(uint32_t *)d = w;
				d += 4;
				n -= 4;
			}
		}
		while (n--)
			*d++ = byte;
		return dst;
	}

	const size_t chunk = DOS_MEM_E8M8_BYTES;
	if (n >= chunk) {
		vuint8m8_t v = __riscv_vmv_v_x_u8m8(byte, __riscv_vsetvlmax_e8m8());
		do {
			__riscv_vse8_v_u8m8(d, v, __riscv_vsetvlmax_e8m8());
			d += chunk;
			n -= chunk;
		} while (n >= chunk);
	}
	if (n) {
		size_t vl = __riscv_vsetvl_e8m8(n);
		__riscv_vse8_v_u8m8(d, __riscv_vmv_v_x_u8m8(byte, vl), vl);
	}
	return dst;
#else
	if (n >= 8u && (((uintptr_t)d & 7u) == 0u)) {
		uint64_t w = (uint64_t)byte * 0x0101010101010101ULL;
		while (n >= 8u) {
			*(uint64_t *)d = w;
			d += 8;
			n -= 8;
		}
	}
	while (n--)
		*d++ = byte;
	return dst;
#endif
}

void *memmove(void *dst, const void *src, size_t n)
{
	uintptr_t da = (uintptr_t)dst;
	uintptr_t sa = (uintptr_t)src;

	if (da == sa || n == 0u)
		return dst;

	/* Non-overlapping or forward-safe (dst < src): delegate to memcpy. */
	if (da < sa || (da - sa) >= n)
		return memcpy(dst, src, n);

	/* Overlapping backward copy (src < dst < src + n). */
	uint8_t *d = (uint8_t *)dst + n;
	const uint8_t *s = (const uint8_t *)src + n;

#if DOS_MEM_USE_RVV
	if (n < 32u) {
		while (n--)
			*--d = *--s;
		return dst;
	}

	/* Each iteration loads [s - vl, s) completely into vector registers BEFORE
	 * storing [d - vl, d). Because d > s, d - vl > s - vl, so the store never
	 * touches any remaining unread source bytes in [src, s - vl) regardless of
	 * overlap distance (even dist == 1). */
	while (n > 0u) {
		size_t vl = __riscv_vsetvl_e8m8(n);
		s -= vl;
		d -= vl;
		vuint8m8_t v = __riscv_vle8_v_u8m8(s, vl);
		__riscv_vse8_v_u8m8(d, v, vl);
		n -= vl;
	}
	return dst;
#else
	while (n--)
		*--d = *--s;
	return dst;
#endif
}

int memcmp(const void *a, const void *b, size_t n)
{
	const uint8_t *pa = (const uint8_t *)a;
	const uint8_t *pb = (const uint8_t *)b;

#if DOS_MEM_USE_RVV
	if (n < 16u) {
		while (n--) {
			if (*pa != *pb)
				return (int)*pa - (int)*pb;
			pa++;
			pb++;
		}
		return 0;
	}

	while (n > 0u) {
		size_t vl = __riscv_vsetvl_e8m8(n);
		vuint8m8_t va = __riscv_vle8_v_u8m8(pa, vl);
		vuint8m8_t vb = __riscv_vle8_v_u8m8(pb, vl);
		vbool1_t ne = __riscv_vmsne_vv_u8m8_b1(va, vb, vl);
		long idx = __riscv_vfirst_m_b1(ne, vl);
		if (idx >= 0)
			return (int)pa[idx] - (int)pb[idx];
		pa += vl;
		pb += vl;
		n -= vl;
	}
	return 0;
#else
	while (n--) {
		if (*pa != *pb)
			return (int)*pa - (int)*pb;
		pa++;
		pb++;
	}
	return 0;
#endif
}

size_t strlen(const char *s)
{
	const uint8_t *p = (const uint8_t *)s;

#if DOS_MEM_USE_RVV
	/* Short-string probe at e8m1 (16B @ VLEN=128, 32B @ VLEN=256) avoids
	 * pulling 8 vector registers for typical short engine identifiers/paths,
	 * then escalates to e8m8 for long strings. vle8ff is page/boundary-safe. */
	{
		size_t vlmax1 = __riscv_vsetvlmax_e8m1();
		size_t vl = 0;
		vuint8m1_t v = __riscv_vle8ff_v_u8m1(p, &vl, vlmax1);
		vbool8_t z = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
		long idx = __riscv_vfirst_m_b8(z, vl);
		if (idx >= 0)
			return (size_t)idx;
		p += vl;
	}

	size_t vlmax8 = __riscv_vsetvlmax_e8m8();
	for (;;) {
		size_t vl = 0;
		vuint8m8_t v = __riscv_vle8ff_v_u8m8(p, &vl, vlmax8);
		vbool1_t z = __riscv_vmseq_vx_u8m8_b1(v, 0, vl);
		long idx = __riscv_vfirst_m_b1(z, vl);
		if (idx >= 0)
			return (size_t)((p - (const uint8_t *)s) + (size_t)idx);
		p += vl;
	}
#else
	while (*p)
		p++;
	return (size_t)(p - (const uint8_t *)s);
#endif
}

int strcmp(const char *a, const char *b)
{
	const uint8_t *pa = (const uint8_t *)a;
	const uint8_t *pb = (const uint8_t *)b;

	/* Fast 1st-byte reject: resolves >90% of hash/table/bsearch lookups with
	 * zero vector overhead. */
	if (*pa != *pb || *pa == 0u)
		return (int)*pa - (int)*pb;
	pa++;
	pb++;

#if DOS_MEM_USE_RVV
	/* Short-string probe at e8m1 first; pass vla as AVL to second vle8ff so
	 * vlb <= vla and both loaded vectors cover [0, vlb). */
	{
		size_t vlmax1 = __riscv_vsetvlmax_e8m1();
		size_t vla = 0, vlb = 0;
		vuint8m1_t va = __riscv_vle8ff_v_u8m1(pa, &vla, vlmax1);
		vuint8m1_t vb = __riscv_vle8ff_v_u8m1(pb, &vlb, vla);
		vbool8_t ne = __riscv_vmsne_vv_u8m1_b8(va, vb, vlb);
		vbool8_t z = __riscv_vmseq_vx_u8m1_b8(va, 0, vlb);
		vbool8_t stop = __riscv_vmor_mm_b8(ne, z, vlb);
		long idx = __riscv_vfirst_m_b8(stop, vlb);
		if (idx >= 0)
			return (int)pa[idx] - (int)pb[idx];
		pa += vlb;
		pb += vlb;
	}

	size_t vlmax8 = __riscv_vsetvlmax_e8m8();
	for (;;) {
		size_t vla = 0, vlb = 0;
		vuint8m8_t va = __riscv_vle8ff_v_u8m8(pa, &vla, vlmax8);
		vuint8m8_t vb = __riscv_vle8ff_v_u8m8(pb, &vlb, vla);
		vbool1_t ne = __riscv_vmsne_vv_u8m8_b1(va, vb, vlb);
		vbool1_t z = __riscv_vmseq_vx_u8m8_b1(va, 0, vlb);
		vbool1_t stop = __riscv_vmor_mm_b1(ne, z, vlb);
		long idx = __riscv_vfirst_m_b1(stop, vlb);
		if (idx >= 0)
			return (int)pa[idx] - (int)pb[idx];
		pa += vlb;
		pb += vlb;
	}
#else
	while (*pa && *pa == *pb) {
		pa++;
		pb++;
	}
	return (int)*pa - (int)*pb;
#endif
}

void *memchr(const void *s, int c, size_t n)
{
	const uint8_t *p = (const uint8_t *)s;
	uint8_t byte = (uint8_t)c;

#if DOS_MEM_USE_RVV
	if (n < 16u) {
		while (n--) {
			if (*p == byte)
				return (void *)p;
			p++;
		}
		return NULL;
	}

	while (n > 0u) {
		size_t vl = __riscv_vsetvl_e8m8(n);
		vuint8m8_t v = __riscv_vle8_v_u8m8(p, vl);
		vbool1_t eq = __riscv_vmseq_vx_u8m8_b1(v, byte, vl);
		long idx = __riscv_vfirst_m_b1(eq, vl);
		if (idx >= 0)
			return (void *)(p + (size_t)idx);
		p += vl;
		n -= vl;
	}
	return NULL;
#else
	while (n--) {
		if (*p == byte)
			return (void *)p;
		p++;
	}
	return NULL;
#endif
}

char *strchr(const char *s, int c)
{
	const uint8_t *p = (const uint8_t *)s;
	uint8_t byte = (uint8_t)c;

	if (byte == 0u)
		return (char *)(p + strlen(s));

#if DOS_MEM_USE_RVV
	{
		size_t vlmax1 = __riscv_vsetvlmax_e8m1();
		size_t vl = 0;
		vuint8m1_t v = __riscv_vle8ff_v_u8m1(p, &vl, vlmax1);
		vbool8_t eq = __riscv_vmseq_vx_u8m1_b8(v, byte, vl);
		vbool8_t z = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
		vbool8_t stop = __riscv_vmor_mm_b8(eq, z, vl);
		long idx = __riscv_vfirst_m_b8(stop, vl);
		if (idx >= 0)
			return (p[idx] == byte) ? (char *)(p + (size_t)idx) : NULL;
		p += vl;
	}

	size_t vlmax8 = __riscv_vsetvlmax_e8m8();
	for (;;) {
		size_t vl = 0;
		vuint8m8_t v = __riscv_vle8ff_v_u8m8(p, &vl, vlmax8);
		vbool1_t eq = __riscv_vmseq_vx_u8m8_b1(v, byte, vl);
		vbool1_t z = __riscv_vmseq_vx_u8m8_b1(v, 0, vl);
		vbool1_t stop = __riscv_vmor_mm_b1(eq, z, vl);
		long idx = __riscv_vfirst_m_b1(stop, vl);
		if (idx >= 0)
			return (p[idx] == byte) ? (char *)(p + (size_t)idx) : NULL;
		p += vl;
	}
#else
	for (;;) {
		uint8_t ch = *p;
		if (ch == byte)
			return (char *)p;
		if (ch == 0u)
			return NULL;
		p++;
	}
#endif
}

int strncmp(const char *a, const char *b, size_t n)
{
	const uint8_t *pa = (const uint8_t *)a;
	const uint8_t *pb = (const uint8_t *)b;

	if (n == 0u)
		return 0;

	/* Fast 1st-byte reject resolves most prefix mismatches without vector setup. */
	if (*pa != *pb || *pa == 0u)
		return (int)*pa - (int)*pb;
	pa++;
	pb++;
	n--;

#if DOS_MEM_USE_RVV
	if (n < 16u) {
		while (n > 0u) {
			if (*pa != *pb || *pa == 0u)
				return (int)*pa - (int)*pb;
			pa++;
			pb++;
			n--;
		}
		return 0;
	}

	{
		size_t vlmax1 = __riscv_vsetvlmax_e8m1();
		size_t avl1 = (n < vlmax1) ? n : vlmax1;
		size_t vla = 0, vlb = 0;
		vuint8m1_t va = __riscv_vle8ff_v_u8m1(pa, &vla, avl1);
		vuint8m1_t vb = __riscv_vle8ff_v_u8m1(pb, &vlb, vla);
		vbool8_t ne = __riscv_vmsne_vv_u8m1_b8(va, vb, vlb);
		vbool8_t z = __riscv_vmseq_vx_u8m1_b8(va, 0, vlb);
		vbool8_t stop = __riscv_vmor_mm_b8(ne, z, vlb);
		long idx = __riscv_vfirst_m_b8(stop, vlb);
		if (idx >= 0)
			return (int)pa[idx] - (int)pb[idx];
		pa += vlb;
		pb += vlb;
		n -= vlb;
	}

	size_t vlmax8 = __riscv_vsetvlmax_e8m8();
	while (n > 0u) {
		size_t avl8 = (n < vlmax8) ? n : vlmax8;
		size_t vla = 0, vlb = 0;
		vuint8m8_t va = __riscv_vle8ff_v_u8m8(pa, &vla, avl8);
		vuint8m8_t vb = __riscv_vle8ff_v_u8m8(pb, &vlb, vla);
		vbool1_t ne = __riscv_vmsne_vv_u8m8_b1(va, vb, vlb);
		vbool1_t z = __riscv_vmseq_vx_u8m8_b1(va, 0, vlb);
		vbool1_t stop = __riscv_vmor_mm_b1(ne, z, vlb);
		long idx = __riscv_vfirst_m_b1(stop, vlb);
		if (idx >= 0)
			return (int)pa[idx] - (int)pb[idx];
		pa += vlb;
		pb += vlb;
		n -= vlb;
	}
	return 0;
#else
	while (n > 0u) {
		if (*pa != *pb || *pa == 0u)
			return (int)*pa - (int)*pb;
		pa++;
		pb++;
		n--;
	}
	return 0;
#endif
}

char *strcpy(char *dst, const char *src)
{
	uint8_t *d = (uint8_t *)dst;
	const uint8_t *s = (const uint8_t *)src;

#if DOS_MEM_USE_RVV
	{
		size_t vlmax1 = __riscv_vsetvlmax_e8m1();
		size_t vl = 0;
		vuint8m1_t v = __riscv_vle8ff_v_u8m1(s, &vl, vlmax1);
		vbool8_t z = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
		long idx = __riscv_vfirst_m_b8(z, vl);
		if (idx >= 0) {
			__riscv_vse8_v_u8m1(d, v, (size_t)idx + 1u);
			return dst;
		}
		__riscv_vse8_v_u8m1(d, v, vl);
		s += vl;
		d += vl;
	}

	size_t vlmax8 = __riscv_vsetvlmax_e8m8();
	for (;;) {
		size_t vl = 0;
		vuint8m8_t v = __riscv_vle8ff_v_u8m8(s, &vl, vlmax8);
		vbool1_t z = __riscv_vmseq_vx_u8m8_b1(v, 0, vl);
		long idx = __riscv_vfirst_m_b1(z, vl);
		if (idx >= 0) {
			__riscv_vse8_v_u8m8(d, v, (size_t)idx + 1u);
			return dst;
		}
		__riscv_vse8_v_u8m8(d, v, vl);
		s += vl;
		d += vl;
	}
#else
	for (;;) {
		uint8_t ch = *s++;
		*d++ = ch;
		if (ch == 0u)
			return dst;
	}
#endif
}

char *strncpy(char *dst, const char *src, size_t n)
{
	uint8_t *d = (uint8_t *)dst;
	const uint8_t *s = (const uint8_t *)src;

#if DOS_MEM_USE_RVV
	if (n < 16u) {
		while (n > 0u) {
			uint8_t ch = *s++;
			*d++ = ch;
			n--;
			if (ch == 0u) {
				while (n > 0u) {
					*d++ = 0u;
					n--;
				}
				return dst;
			}
		}
		return dst;
	}

	{
		size_t vlmax1 = __riscv_vsetvlmax_e8m1();
		size_t avl1 = (n < vlmax1) ? n : vlmax1;
		size_t vl1 = 0;
		vuint8m1_t v1 = __riscv_vle8ff_v_u8m1(s, &vl1, avl1);
		vbool8_t z1 = __riscv_vmseq_vx_u8m1_b8(v1, 0, vl1);
		long idx1 = __riscv_vfirst_m_b8(z1, vl1);
		if (idx1 >= 0) {
			size_t copy = (size_t)idx1;
			if (copy > 0u)
				__riscv_vse8_v_u8m1(d, v1, copy);
			memset(d + copy, 0, n - copy);
			return dst;
		}
		__riscv_vse8_v_u8m1(d, v1, vl1);
		s += vl1;
		d += vl1;
		n -= vl1;
	}

	size_t vlmax8 = __riscv_vsetvlmax_e8m8();
	while (n > 0u) {
		size_t avl8 = (n < vlmax8) ? n : vlmax8;
		size_t vl = 0;
		vuint8m8_t v = __riscv_vle8ff_v_u8m8(s, &vl, avl8);
		vbool1_t z = __riscv_vmseq_vx_u8m8_b1(v, 0, vl);
		long idx = __riscv_vfirst_m_b1(z, vl);
		if (idx >= 0) {
			size_t copy = (size_t)idx;
			if (copy > 0u)
				__riscv_vse8_v_u8m8(d, v, copy);
			memset(d + copy, 0, n - copy);
			return dst;
		}
		__riscv_vse8_v_u8m8(d, v, vl);
		s += vl;
		d += vl;
		n -= vl;
	}
	return dst;
#else
	while (n > 0u) {
		uint8_t ch = *s++;
		*d++ = ch;
		n--;
		if (ch == 0u) {
			while (n > 0u) {
				*d++ = 0u;
				n--;
			}
			return dst;
		}
	}
	return dst;
#endif
}
