/* Minimal mem/str routines. Built with -fno-tree-loop-distribute-patterns so
 * the compiler does not rewrite these loops into calls to themselves. */
#include "dos/runtime/libc/libc.h"
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#include <riscv_vector.h>
#endif

void *memset(void *dst, int c, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    unsigned char b = (unsigned char)c;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
    if (n >= 16) {
        vuint8m8_t v = __riscv_vmv_v_x_u8m8(b, __riscv_vsetvlmax_e8m8());
        while (n) {
            size_t vl = __riscv_vsetvl_e8m8(n);
            __riscv_vse8_v_u8m8(d, v, vl);
            d += vl; n -= vl;
        }
        return dst;
    }
#endif
    while (n--) *d++ = b;
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
    if (n >= 16) {
        while (n) {
            size_t vl = __riscv_vsetvl_e8m8(n);
            __riscv_vse8_v_u8m8(d, __riscv_vle8_v_u8m8(s, vl), vl);
            d += vl; s += vl; n -= vl;
        }
        return dst;
    }
#endif
    while (n--) *d++ = *s++;
    return dst;
}

void *memmove(void *dst, const void *src, size_t n)
{
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    if (d == s || n == 0) return dst;
    if (d < s) {
        while (n--) *d++ = *s++;
    } else {
        d += n; s += n;
        while (n--) *--d = *--s;
    }
    return dst;
}

int memcmp(const void *a, const void *b, size_t n)
{
    const unsigned char *x = a, *y = b;
    while (n--) { if (*x != *y) return *x - *y; ++x; ++y; }
    return 0;
}

size_t strlen(const char *s)
{
    const char *p = s;
    while (*p) ++p;
    return (size_t)(p - s);
}

int strcmp(const char *a, const char *b)
{
    while (*a && *a == *b) { ++a; ++b; }
    return (unsigned char)*a - (unsigned char)*b;
}

int strncmp(const char *a, const char *b, size_t n)
{
    while (n && *a && *a == *b) { ++a; ++b; --n; }
    if (n == 0) return 0;
    return (unsigned char)*a - (unsigned char)*b;
}

/* dos/boot/fdt.c's riscv,isa fallback needs this. It was missing, and the gap was
 * hidden: every existing target happened to let --gc-sections drop
 * fdt_cpu_has_extension, so the undefined reference only appeared once a build
 * actually kept that path. */
char *strstr(const char *hay, const char *needle)
{
    size_t n;

    if (!*needle) return (char *)hay;
    n = strlen(needle);
    for (; *hay; ++hay)
        if (*hay == *needle && strncmp(hay, needle, n) == 0)
            return (char *)hay;
    return (void *)0;
}

char *strcpy(char *dst, const char *src)
{
    char *d = dst;
    while ((*d++ = *src++)) { }
    return dst;
}

char *strncpy(char *dst, const char *src, size_t n)
{
    char *d = dst;
    while (n && (*d = *src)) { ++d; ++src; --n; }
    while (n--) *d++ = 0;
    return dst;
}
