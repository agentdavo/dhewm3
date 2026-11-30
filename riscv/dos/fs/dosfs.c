/*
 * dosfs.c — flat read-only "dosfs" reader.
 *
 * Parses the superblock + directory (doc 12) into static RAM, then resolves
 * paths, reads byte ranges, and lists directories. The block layer below is a
 * sector read callback (vblk_read); this layer owns the sub-sector head/tail
 * bounce so the engine's _read / minizip see arbitrary byte ranges.
 *
 * See riscv/docs/fs/12-dosfs.md.
 */
#include "dos/fs/dosfs.h"
#include "dos/fs/dosfs_format.h"
#include <string.h>

#define DOSFS_MAX_ENTRIES 256u            /* 256 * 128B = 32 KiB BSS directory */
#define DOSFS_DIR_SECTORS \
    ((DOSFS_MAX_ENTRIES * sizeof(dosfs_dirent) + DOSFS_SECTOR - 1) / DOSFS_SECTOR)

static dosfs_read_blocks_fn g_rb;
static int                  g_mounted;
static int                  g_dir_sorted;
static uint32_t             g_count;
static uint32_t             g_epoch;

static dosfs_super  g_super __attribute__((aligned(64)));
static dosfs_dirent g_dir[DOSFS_MAX_ENTRIES] __attribute__((aligned(64)));

static dosfs_stats g_stats;

/* ------------------------------------------------------------------ *
 *  Block (sector) cache.                                              *
 *  The disk is read-only to dosfs, so cached sectors never go stale.  *
 *  Direct-mapped by LBA; serves the sub-sector head/tail reads        *
 *  directly from g_cache_data[] (zero-bounce) and coalesces hit runs  *
 *  into bulk RVV memcpy calls. Cold misses DMA directly into the      *
 *  cache ring (zero-copy prefetch, split at ring wrap).               */
#define DOSFS_CACHE_SECTORS  32768u    /* 32768 * 512 = 16 MiB (power of 2) */
#define DOSFS_CACHE_MASK     (DOSFS_CACHE_SECTORS - 1u)
#define DOSFS_MAX_CHUNK_SECTORS 1024u  /* max sectors per virtio request (was 128) */
#define DOSFS_READAHEAD_COLD 16u       /* adaptive prefetch window (8 KiB) on random seek */
#define DOSFS_READAHEAD      128u      /* full prefetch window (64 KiB) on sequential stream */
#define DOSFS_CACHE_INVALID  (~(uint64_t)0)

static uint8_t  g_cache_data[DOSFS_CACHE_SECTORS][DOSFS_SECTOR] __attribute__((aligned(64)));
static uint64_t g_cache_tag[DOSFS_CACHE_SECTORS];
static int      g_cache_ready;
static uint64_t g_last_miss_end = DOSFS_CACHE_INVALID;

static void cache_init(void)
{
    uint32_t i;
    for (i = 0; i < DOSFS_CACHE_SECTORS; ++i) g_cache_tag[i] = DOSFS_CACHE_INVALID;
    g_last_miss_end = DOSFS_CACHE_INVALID;
    g_cache_ready = 1;
}

static uint32_t cache_select_readahead(uint64_t miss_lba)
{
    if (g_last_miss_end != DOSFS_CACHE_INVALID) {
        uint64_t diff = (miss_lba >= g_last_miss_end)
                      ? (miss_lba - g_last_miss_end)
                      : (g_last_miss_end - miss_lba);
        if (diff <= 8u)
            return DOSFS_READAHEAD;
    }
    return DOSFS_READAHEAD_COLD;
}

/* Prefetch the window [lba, lba+count) directly into g_cache_data[] with zero
 * staging copies. Contiguous uncached runs are capped at the ring wrap boundary
 * (DOSFS_CACHE_SECTORS - slot0) so DMA never overflows g_cache_data. Tags are
 * invalidated before g_rb so a benign past-EOF failure cannot leave stale tags
 * pointing at partially overwritten slots. */
static void cache_prefetch(uint64_t lba, uint32_t count)
{
    uint32_t i = 0;
    while (i < count) {
        uint64_t s = lba + i;
        uint32_t slot0 = (uint32_t)(s & DOSFS_CACHE_MASK);
        if (g_cache_tag[slot0] == s) { i++; continue; }

        uint32_t max_run = count - i;
        uint32_t to_wrap = DOSFS_CACHE_SECTORS - slot0;
        if (max_run > DOSFS_READAHEAD) max_run = DOSFS_READAHEAD;
        if (max_run > to_wrap) max_run = to_wrap;

        uint32_t run = 1;
        while (run < max_run && g_cache_tag[slot0 + run] != s + run)
            run++;

        for (uint32_t k = 0; k < run; ++k)
            g_cache_tag[slot0 + k] = DOSFS_CACHE_INVALID;
        if (g_rb(s, g_cache_data[slot0], run) != 0) return; /* past end / error */
        g_stats.cache_misses += run;
        for (uint32_t k = 0; k < run; ++k)
            g_cache_tag[slot0 + k] = s + k;
        i += run;
    }
}

/* Return a direct pointer to cached sector `lba` in g_cache_data[] (zero-bounce
 * for head/tail partial-sector reads). On miss, coalesces the requested sector
 * plus an adaptive read-ahead window (16 sectors cold, 128 sequential) into a
 * single virtio-blk DMA request with safe near-EOF 1-sector fallback. */
static const uint8_t *cache_get_sector(uint64_t lba)
{
    uint32_t slot;
    if (!g_cache_ready) cache_init();
    slot = (uint32_t)(lba & DOSFS_CACHE_MASK);
    if (g_cache_tag[slot] == lba) {
        g_stats.cache_hits++;
        return g_cache_data[slot];
    }

    uint32_t ra = cache_select_readahead(lba);
    uint32_t want = 1u + ra;
    uint32_t to_wrap = DOSFS_CACHE_SECTORS - slot;
    if (want > to_wrap) want = to_wrap;

    uint32_t run = 1u;
    while (run < want && g_cache_tag[slot + run] != lba + run)
        run++;

    for (uint32_t k = 0; k < run; ++k)
        g_cache_tag[slot + k] = DOSFS_CACHE_INVALID;

    if (g_rb(lba, g_cache_data[slot], run) == 0) {
        for (uint32_t k = 0; k < run; ++k)
            g_cache_tag[slot + k] = lba + k;
        g_stats.cache_misses += run;
        g_last_miss_end = lba + run;
        return g_cache_data[slot];
    }

    /* Near-EOF fallback: read just the requested sector. */
    if (run == 1u || g_rb(lba, g_cache_data[slot], 1) != 0)
        return 0;
    g_cache_tag[slot] = lba;
    g_stats.cache_misses++;
    g_last_miss_end = lba + 1u;
    return g_cache_data[slot];
}

/* Read `count` sectors at `lba` into `buf` through the block cache. Contiguous
 * cache hits (up to the ring wrap) are coalesced into a single bulk memcpy;
 * contiguous misses are read in one g_rb call and populated in bulk. */
static int cached_read(uint64_t lba, void *buf, uint32_t count)
{
    uint8_t *out = (uint8_t *)buf;
    uint32_t i = 0;
    int had_miss = 0;
    uint64_t first_miss_lba = 0;

    if (!g_cache_ready) cache_init();

    while (i < count) {
        uint64_t s    = lba + i;
        uint32_t slot = (uint32_t)(s & DOSFS_CACHE_MASK);
        if (g_cache_tag[slot] == s) {                    /* coalesced hit run */
            uint32_t limit = count - i;
            uint32_t to_wrap = DOSFS_CACHE_SECTORS - slot;
            if (limit > to_wrap) limit = to_wrap;
            uint32_t run = 1;
            while (run < limit && g_cache_tag[slot + run] == s + run)
                run++;
            memcpy(out + (uint64_t)i * DOSFS_SECTOR, g_cache_data[slot],
                   (size_t)run * DOSFS_SECTOR);
            g_stats.cache_hits += run;
            i += run;
            continue;
        }
        /* miss: gather the maximal contiguous run of misses and read it once */
        if (!had_miss) {
            had_miss = 1;
            first_miss_lba = s;
        }
        uint32_t j = i;
        while (j < count && (j - i) < DOSFS_MAX_CHUNK_SECTORS) {
            uint64_t sj    = lba + j;
            uint32_t slotj = (uint32_t)(sj & DOSFS_CACHE_MASK);
            if (g_cache_tag[slotj] == sj) break;         /* stop the run at a hit */
            j++;
        }
        uint32_t run = j - i;
        if (g_rb(s, out + (uint64_t)i * DOSFS_SECTOR, run) != 0) return -1;
        g_stats.cache_misses += run;
        /* Coalesced cache population (at most 2 memcpy calls across ring wrap). */
        uint32_t k = 0;
        while (k < run) {
            uint64_t sk    = s + k;
            uint32_t slotk = (uint32_t)(sk & DOSFS_CACHE_MASK);
            uint32_t chunk = run - k;
            uint32_t to_wrap = DOSFS_CACHE_SECTORS - slotk;
            if (chunk > to_wrap) chunk = to_wrap;
            memcpy(g_cache_data[slotk], out + (uint64_t)(i + k) * DOSFS_SECTOR,
                   (size_t)chunk * DOSFS_SECTOR);
            for (uint32_t m = 0; m < chunk; ++m)
                g_cache_tag[slotk + m] = sk + m;
            k += chunk;
        }
        i = j;
    }
    /* Adaptive prefetch: 16 sectors (8 KiB) on random cold seeks, expanding to
     * 128 sectors (64 KiB) once consecutive misses confirm a sequential stream. */
    if (had_miss) {
        uint32_t ra = cache_select_readahead(first_miss_lba);
        cache_prefetch(lba + count, ra);
        g_last_miss_end = lba + count + ra;
    }
    return 0;
}

void dosfs_stats_snapshot(dosfs_stats *out)
{
    if (out) *out = g_stats;
}

void dosfs_stats_reset(void)
{
    memset(&g_stats, 0, sizeof g_stats);
}

/* ------------------------------------------------------------------ */
static char lc(char c) { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c; }

static void path_lower_copy(char *dst, const char *src, size_t cap)
{
    size_t i = 0;
    if (src && src[0] == '/') src++;          /* strip leading slash */
    for (; src && *src && i + 1 < cap; ++src, ++i) dst[i] = lc(*src);
    dst[i] = 0;
}

/* ------------------------------------------------------------------ */
int dosfs_init(dosfs_read_blocks_fn rb)
{
    uint32_t span, want;

    g_mounted = 0;
    if (!rb) return -1;
    g_rb = rb;

    if (g_rb(0, &g_super, 1) != 0) return -2;            /* read superblock */
    if (g_super.magic       != DOSFS_MAGIC)   return -3;
    if (g_super.version     != DOSFS_VERSION) return -4;
    if (g_super.sector_size != DOSFS_SECTOR)  return -5;
    if (g_super.entry_count > DOSFS_MAX_ENTRIES) return -6;
    if (g_super.dir_off != DOSFS_SECTOR)      return -7; /* directory @ sector 1 */

    g_count = g_super.entry_count;
    g_epoch = g_super.build_epoch;

    want = (uint32_t)((g_count * sizeof(dosfs_dirent) + DOSFS_SECTOR - 1) / DOSFS_SECTOR);
    span = (uint32_t)DOSFS_DIR_SECTORS;
    if (want > span) return -8;
    if (want > 0) {
        if (g_rb(g_super.dir_off / DOSFS_SECTOR, g_dir, want) != 0) return -9;
    }

    /* Verify strict ascending sort once at mount so find_path() can binary search. */
    g_dir_sorted = 1;
    for (uint32_t i = 1; i < g_count; ++i) {
        if (strcmp(g_dir[i - 1].path, g_dir[i].path) >= 0) {
            g_dir_sorted = 0;
            break;
        }
    }

    g_mounted = 1;
    return 0;
}

int      dosfs_mounted(void)     { return g_mounted; }
int      dosfs_entry_count(void) { return (int)g_count; }
uint32_t dosfs_build_epoch(void) { return g_epoch; }

/* ------------------------------------------------------------------ */
static const dosfs_dirent *find_path(const char *path)
{
    char key[DOSFS_PATH_MAX];
    uint32_t i;
    path_lower_copy(key, path, sizeof key);
    if (g_dir_sorted) {
        uint32_t lo = 0, hi = g_count;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            int cmp = strcmp(g_dir[mid].path, key);
            if (cmp == 0) return &g_dir[mid];
            if (cmp < 0) lo = mid + 1;
            else hi = mid;
        }
        return 0;
    }
    for (i = 0; i < g_count; ++i) {
        if (strcmp(g_dir[i].path, key) == 0) return &g_dir[i];
    }
    return 0;
}

int dosfs_open(const char *path, dosfs_file *out)
{
    const dosfs_dirent *e;
    if (!g_mounted || !path || !out) return -1;
    e = find_path(path);
    if (!e) return -2;
    out->base_off = e->offset;
    out->size     = e->size;
    out->pos      = 0;
    out->used     = 1;
    return 0;
}

int64_t dosfs_size(const char *path)
{
    const dosfs_dirent *e;
    if (!g_mounted) return -1;
    e = find_path(path);
    return e ? (int64_t)e->size : -1;
}

/* ------------------------------------------------------------------ *
 *  pread — translate (base_off+pos) to whole-sector reads, bounce the *
 *  partial head and tail sectors through g_bounce.                     *
 * ------------------------------------------------------------------ */
int64_t dosfs_pread(const dosfs_file *f, uint64_t pos, void *dst, uint64_t len)
{
    uint8_t *out = (uint8_t *)dst;
    uint64_t abs, remaining;
    uint64_t copied = 0;
    uint64_t requested = len;

    if (!g_mounted || !f || !f->used) return -1;
    if (pos >= f->size) return 0;                       /* EOF */
    if (len > f->size - pos) len = f->size - pos;       /* clamp */
    if (len == 0) return 0;
    g_stats.pread_calls++;
    g_stats.requested_bytes += requested;

    abs       = f->base_off + pos;                      /* absolute image byte */
    remaining = len;

    /* --- head: partial first sector (zero-bounce directly from cache) --- */
    {
        uint64_t head = abs % DOSFS_SECTOR;
        if (head != 0) {
            uint64_t lba   = abs / DOSFS_SECTOR;
            uint64_t avail = DOSFS_SECTOR - head;
            uint64_t n     = (remaining < avail) ? remaining : avail;
            const uint8_t *sec = cache_get_sector(lba);
            if (!sec) return -2;
            g_stats.head_bounce_reads++;
            memcpy(out, sec + head, (size_t)n);
            out += n; abs += n; remaining -= n; copied += n;
        }
    }

    /* --- middle: whole aligned sectors, read straight into dst --- */
    if (remaining >= DOSFS_SECTOR) {
        uint64_t whole = remaining / DOSFS_SECTOR;
        uint64_t lba   = abs / DOSFS_SECTOR;            /* abs is sector-aligned here */
        /* Chunk to DOSFS_MAX_CHUNK_SECTORS per virtio request; the block cache
         * coalesces cold runs and serves repeats/bounces from RAM. */
        while (whole > 0) {
            uint32_t chunk = (whole > DOSFS_MAX_CHUNK_SECTORS) ? DOSFS_MAX_CHUNK_SECTORS : (uint32_t)whole;
            if (cached_read(lba, out, chunk) != 0) return -2;
            g_stats.direct_read_calls++;
            g_stats.direct_sectors += chunk;
            out += (uint64_t)chunk * DOSFS_SECTOR;
            abs += (uint64_t)chunk * DOSFS_SECTOR;
            remaining -= (uint64_t)chunk * DOSFS_SECTOR;
            copied    += (uint64_t)chunk * DOSFS_SECTOR;
            lba       += chunk;
            whole     -= chunk;
        }
    }

    /* --- tail: partial last sector (zero-bounce directly from cache) --- */
    if (remaining > 0) {
        uint64_t lba = abs / DOSFS_SECTOR;              /* abs sector-aligned here */
        const uint8_t *sec = cache_get_sector(lba);
        if (!sec) return -2;
        g_stats.tail_bounce_reads++;
        memcpy(out, sec, (size_t)remaining);
        copied += remaining;
    }

    g_stats.served_bytes += copied;
    return (int64_t)copied;
}

int64_t dosfs_read(dosfs_file *f, void *dst, uint64_t len)
{
    int64_t n;
    if (!f || !f->used) return -1;
    n = dosfs_pread(f, f->pos, dst, len);
    if (n > 0) f->pos += (uint64_t)n;
    return n;
}

int64_t dosfs_seek(dosfs_file *f, int64_t off, int whence)
{
    int64_t base;
    if (!f || !f->used) return -1;
    switch (whence) {
        case 0: base = 0;                  break;   /* SEEK_SET */
        case 1: base = (int64_t)f->pos;    break;   /* SEEK_CUR */
        case 2: base = (int64_t)f->size;   break;   /* SEEK_END */
        default: return -1;
    }
    base += off;
    if (base < 0) base = 0;
    if (base > (int64_t)f->size) base = (int64_t)f->size;
    f->pos = (uint64_t)base;
    return base;
}

/* ------------------------------------------------------------------ *
 *  directory listing (drives Sys_ListFiles)                           *
 * ------------------------------------------------------------------ */
static int icmp_ext(const char *name, const char *ext)
{
    /* ext is e.g. "pk4" (no dot); match the part of name after its last '.' */
    const char *dot = 0, *p;
    size_t i;
    for (p = name; *p; ++p) if (*p == '.') dot = p;
    if (!dot) return 0;
    dot++;                                          /* skip the '.' */
    for (i = 0; ext[i] && dot[i]; ++i)
        if (lc(dot[i]) != lc(ext[i])) return 0;
    return ext[i] == 0 && dot[i] == 0;
}

int dosfs_list(const char *dir, const char *ext, dosfs_list_cb cb, void *user)
{
    char base[DOSFS_PATH_MAX];
    char prev_subdir[DOSFS_PATH_MAX];
    size_t blen;
    uint32_t i;
    int matches = 0;
    int dir_exists = 0;
    int dironly = 0;
    int allfiles = 0;

    if (!g_mounted) return -1;

    /* normalise dir: strip leading '/', lowercase */
    path_lower_copy(base, dir ? dir : "", sizeof base);
    /* strip a trailing '/' if present */
    blen = strlen(base);
    while (blen > 0 && base[blen - 1] == '/') base[--blen] = 0;

    if (!ext)            allfiles = 1;
    else if (ext[0] == 0) allfiles = 1;
    else if (ext[0] == '/' && ext[1] == 0) dironly = 1;
    else if (ext[0] == '.') ext++;                  /* engine passes ".pk4"; want "pk4" */

    prev_subdir[0] = 0;

    /* root ("") always exists; "base" exists if any entry has that prefix */
    if (blen == 0) dir_exists = 1;

    for (i = 0; i < g_count; ++i) {
        const char *p = g_dir[i].path;
        const char *rest;

        if (blen == 0) {
            rest = p;                               /* whole path is relative to root */
        } else {
            if (strncmp(p, base, blen) != 0)  continue;
            if (p[blen] != '/')               continue;
            rest = p + blen + 1;
            dir_exists = 1;
        }
        if (!*rest) continue;

        /* find first '/' in rest -> subdirectory child, else direct file */
        {
            const char *slash = strchr(rest, '/');
            if (slash) {
                /* subdirectory child of `dir`; emit (deduped) if listing dirs */
                size_t sl = (size_t)(slash - rest);
                if (sl + 1 >= sizeof prev_subdir) continue;
                /* dedupe consecutive same subdir (dir is sorted ascending) */
                if (strncmp(prev_subdir, rest, sl) == 0 && prev_subdir[sl] == 0)
                    continue;
                memcpy(prev_subdir, rest, sl);
                prev_subdir[sl] = 0;
                dir_exists = 1;
                if (dironly || allfiles) {
                    /* allfiles excludes dirs in posix semantics; only dironly emits */
                    if (dironly) { cb(prev_subdir, 1, user); matches++; }
                }
            } else {
                /* direct file child */
                if (dironly) continue;
                if (allfiles || icmp_ext(rest, ext)) {
                    cb(rest, 0, user);
                    matches++;
                }
            }
        }
    }

    if (!dir_exists) return -1;
    return matches;
}
