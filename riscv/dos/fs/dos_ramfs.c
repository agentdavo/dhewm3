/*
 * dos_ramfs.c - writable in-memory filesystem for dOS save/config paths.
 */
#include "dos/fs/dos_ramfs.h"
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

#define RAMFS_MAX_FILES 128
#define RAMFS_MAX_DIRS  128
#define RAMFS_PATH_MAX  160

typedef struct {
    char     path[RAMFS_PATH_MAX];
    uint8_t *data;
    uint64_t size;
    uint64_t cap;
    uint32_t mtime;
    uint32_t hash;
    int      used;
} ramfs_node;

static ramfs_node g_files[RAMFS_MAX_FILES];
static char       g_dirs[RAMFS_MAX_DIRS][RAMFS_PATH_MAX];
static uint32_t   g_dir_hash[RAMFS_MAX_DIRS];
static int        g_dir_used[RAMFS_MAX_DIRS];
static int        g_file_count = 0;
static int        g_max_file_idx = -1;
static int        g_dir_count = 0;
static int        g_max_dir_idx = -1;
static uint32_t   g_epoch = 2;

static char lc(char c)
{
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}

static uint32_t path_hash(const char *s, size_t len)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static int norm_path_hash(const char *src, char *dst, size_t cap, uint32_t *hash_out, size_t *len_out)
{
    size_t i = 0;
    if (!src || cap == 0) return -1;
    while (*src == '/') src++;
    while (*src && i + 1 < cap) {
        char c = *src++;
        if (c == '\\') c = '/';
        while (c == '/' && *src == '/') src++;
        dst[i++] = lc(c);
    }
    dst[i] = 0;
    while (i > 0 && dst[i - 1] == '/') dst[--i] = 0;
    if (*src) return -1;
    if (hash_out) *hash_out = path_hash(dst, i);
    if (len_out) *len_out = i;
    return 0;
}

static int has_prefix_dir_len(const char *path, const char *dir, size_t n)
{
    if (n == 0) return path[0] != 0;
    return strncmp(path, dir, n) == 0 && path[n] == '/' && path[n + 1] != 0;
}

static int find_file_hashed(const char *path, uint32_t h)
{
    int i;
    if (g_file_count == 0) return -1;
    for (i = 0; i <= g_max_file_idx; ++i) {
        if (g_files[i].used && g_files[i].hash == h && strcmp(g_files[i].path, path) == 0)
            return i;
    }
    return -1;
}

static int find_dir_hashed(const char *path, uint32_t h)
{
    int i;
    if (!path[0]) return 0;
    if (g_dir_count == 0) return -1;
    for (i = 0; i <= g_max_dir_idx; ++i) {
        if (g_dir_used[i] && g_dir_hash[i] == h && strcmp(g_dirs[i], path) == 0)
            return i;
    }
    return -1;
}

static int alloc_file(void)
{
    int i;
    for (i = 0; i < RAMFS_MAX_FILES; ++i) {
        if (!g_files[i].used) return i;
    }
    return -1;
}

static void refresh_max_file_idx(void)
{
    int i = g_max_file_idx;
    while (i >= 0 && !g_files[i].used) --i;
    g_max_file_idx = i;
}

static int ensure_dir_norm(const char *path, size_t len)
{
    int i;
    uint32_t h;
    if (!path[0]) return 0;
    h = path_hash(path, len);
    if (find_dir_hashed(path, h) >= 0) return 0;
    for (i = 0; i < RAMFS_MAX_DIRS; ++i) {
        if (!g_dir_used[i]) {
            memcpy(g_dirs[i], path, len + 1u);
            g_dir_hash[i] = h;
            g_dir_used[i] = 1;
            g_dir_count++;
            if (i > g_max_dir_idx) g_max_dir_idx = i;
            return 0;
        }
    }
    return -1;
}

static void ensure_parent_dirs(const char *path)
{
    char tmp[RAMFS_PATH_MAX];
    char *p;
    strncpy(tmp, path, sizeof tmp);
    tmp[sizeof(tmp) - 1] = 0;
    for (p = tmp; *p; ++p) {
        if (*p == '/') {
            *p = 0;
            (void)ensure_dir_norm(tmp, (size_t)(p - tmp));
            *p = '/';
        }
    }
}

static int ensure_capacity(ramfs_node *n, uint64_t want)
{
    uint64_t cap;
    uint8_t *p;
    if (want <= n->cap) return 0;
    cap = n->cap ? n->cap : 256;
    while (cap < want) cap *= 2;
    p = (uint8_t *)realloc(n->data, (size_t)cap);
    if (!p) return -1;
    n->data = p;
    n->cap = cap;
    return 0;
}

static int ext_match(const char *name, const char *ext)
{
    const char *dot = 0, *p;
    size_t i;
    if (!ext || !ext[0]) return 1;
    if (ext[0] == '.') ext++;
    for (p = name; *p; ++p) if (*p == '.') dot = p;
    if (!dot) return 0;
    dot++;
    for (i = 0; ext[i] && dot[i]; ++i) {
        if (lc(ext[i]) != lc(dot[i])) return 0;
    }
    return ext[i] == 0 && dot[i] == 0;
}

static int emit_once(char seen[][RAMFS_PATH_MAX], int *nseen, const char *name,
                     int is_dir, dos_ramfs_list_cb cb, void *user)
{
    int i;
    for (i = 0; i < *nseen; ++i) {
        if (strcmp(seen[i], name) == 0) return 0;
    }
    if (*nseen < RAMFS_MAX_FILES + RAMFS_MAX_DIRS) {
        strncpy(seen[*nseen], name, RAMFS_PATH_MAX);
        seen[*nseen][RAMFS_PATH_MAX - 1] = 0;
        (*nseen)++;
    }
    if (cb) cb(name, is_dir, user);
    return 1;
}

int dos_ramfs_mkdir(const char *path)
{
    char key[RAMFS_PATH_MAX];
    size_t len = 0;
    if (norm_path_hash(path, key, sizeof key, NULL, &len) != 0) return -1;
    ensure_parent_dirs(key);
    return ensure_dir_norm(key, len);
}

int dos_ramfs_open(const char *path, int flags, dos_ramfs_file *out)
{
    char key[RAMFS_PATH_MAX];
    uint32_t h = 0;
    size_t len = 0;
    int idx;
    int acc = flags & O_ACCMODE;
    int writeable = (acc == O_WRONLY || acc == O_RDWR);
    int readable = (acc == O_RDONLY || acc == O_RDWR);

    if (!out) return -1;
    /* O(1) fast reject: all read-only .pk4/dosfs opens skip path normalization
     * and slot scans when ramfs has no files. */
    if (!(flags & O_CREAT) && g_file_count == 0) return -1;
    if (norm_path_hash(path, key, sizeof key, &h, &len) != 0) return -1;
    idx = find_file_hashed(key, h);
    if (idx < 0) {
        if (!(flags & O_CREAT)) return -1;
        idx = alloc_file();
        if (idx < 0) return -1;
        memset(&g_files[idx], 0, sizeof g_files[idx]);
        memcpy(g_files[idx].path, key, len + 1u);
        g_files[idx].hash = h;
        g_files[idx].used = 1;
        g_files[idx].mtime = g_epoch++;
        g_file_count++;
        if (idx > g_max_file_idx) g_max_file_idx = idx;
        ensure_parent_dirs(key);
    }
    if ((flags & O_TRUNC) && writeable) {
        g_files[idx].size = 0;
        g_files[idx].mtime = g_epoch++;
    }

    memset(out, 0, sizeof *out);
    out->index = idx;
    out->pos = (flags & O_APPEND) ? g_files[idx].size : 0;
    out->append = (flags & O_APPEND) != 0;
    out->readable = readable;
    out->writable = writeable;
    out->used = 1;
    return 0;
}

int64_t dos_ramfs_read(dos_ramfs_file *f, void *dst, uint64_t len)
{
    ramfs_node *n;
    if (!f || !f->used || !f->readable || !dst) return -1;
    if (f->index < 0 || f->index >= RAMFS_MAX_FILES || !g_files[f->index].used) return -1;
    n = &g_files[f->index];
    if (f->pos >= n->size) return 0;
    if (len > n->size - f->pos) len = n->size - f->pos;
    memcpy(dst, n->data + f->pos, (size_t)len);
    f->pos += len;
    return (int64_t)len;
}

int64_t dos_ramfs_write(dos_ramfs_file *f, const void *src, uint64_t len)
{
    ramfs_node *n;
    if (!f || !f->used || !f->writable || !src) return -1;
    if (f->index < 0 || f->index >= RAMFS_MAX_FILES || !g_files[f->index].used) return -1;
    n = &g_files[f->index];
    if (f->append) f->pos = n->size;
    if (ensure_capacity(n, f->pos + len) != 0) return -1;
    if (f->pos > n->size)
        memset(n->data + n->size, 0, (size_t)(f->pos - n->size));
    memcpy(n->data + f->pos, src, (size_t)len);
    f->pos += len;
    if (f->pos > n->size) n->size = f->pos;
    n->mtime = g_epoch++;
    return (int64_t)len;
}

int64_t dos_ramfs_seek(dos_ramfs_file *f, int64_t off, int whence)
{
    ramfs_node *n;
    int64_t base;
    if (!f || !f->used) return -1;
    if (f->index < 0 || f->index >= RAMFS_MAX_FILES || !g_files[f->index].used) return -1;
    n = &g_files[f->index];
    switch (whence) {
        case 0: base = 0; break;
        case 1: base = (int64_t)f->pos; break;
        case 2: base = (int64_t)n->size; break;
        default: return -1;
    }
    base += off;
    if (base < 0) base = 0;
    f->pos = (uint64_t)base;
    return base;
}

int dos_ramfs_close(dos_ramfs_file *f)
{
    if (!f || !f->used) return -1;
    f->used = 0;
    return 0;
}

int dos_ramfs_fstat(const dos_ramfs_file *f, uint64_t *size, uint32_t *mtime)
{
    const ramfs_node *n;
    if (!f || !f->used) return -1;
    if (f->index < 0 || f->index >= RAMFS_MAX_FILES || !g_files[f->index].used) return -1;
    n = &g_files[f->index];
    if (size) *size = n->size;
    if (mtime) *mtime = n->mtime;
    return 0;
}

int dos_ramfs_unlink(const char *path)
{
    char key[RAMFS_PATH_MAX];
    uint32_t h = 0;
    int idx;
    if (g_file_count == 0) return -1;
    if (norm_path_hash(path, key, sizeof key, &h, NULL) != 0) return -1;
    idx = find_file_hashed(key, h);
    if (idx < 0) return -1;
    free(g_files[idx].data);
    memset(&g_files[idx], 0, sizeof g_files[idx]);
    g_file_count--;
    if (idx == g_max_file_idx) refresh_max_file_idx();
    return 0;
}

int dos_ramfs_rename(const char *old_path, const char *new_path)
{
    char old_key[RAMFS_PATH_MAX], new_key[RAMFS_PATH_MAX];
    uint32_t old_h = 0, new_h = 0;
    size_t new_len = 0;
    int old_idx, new_idx;
    if (g_file_count == 0) return -1;
    if (norm_path_hash(old_path, old_key, sizeof old_key, &old_h, NULL) != 0) return -1;
    if (norm_path_hash(new_path, new_key, sizeof new_key, &new_h, &new_len) != 0) return -1;
    old_idx = find_file_hashed(old_key, old_h);
    if (old_idx < 0) return -1;
    new_idx = find_file_hashed(new_key, new_h);
    if (new_idx >= 0 && new_idx != old_idx) {
        free(g_files[new_idx].data);
        memset(&g_files[new_idx], 0, sizeof g_files[new_idx]);
        g_file_count--;
        if (new_idx == g_max_file_idx) refresh_max_file_idx();
    }
    memcpy(g_files[old_idx].path, new_key, new_len + 1u);
    g_files[old_idx].hash = new_h;
    ensure_parent_dirs(new_key);
    g_files[old_idx].mtime = g_epoch++;
    return 0;
}

int dos_ramfs_stat(const char *path, uint64_t *size, int *is_dir, uint32_t *mtime)
{
    char key[RAMFS_PATH_MAX];
    uint32_t h = 0;
    size_t key_len = 0;
    int idx, i;

    /* O(1) fast reject when ramfs is empty (only root "/" exists). */
    if (g_file_count == 0 && g_dir_count == 0) {
        if (!path) return -1;
        const char *p = path;
        while (*p == '/' || *p == '\\') p++;
        if (*p != 0) return -1;
        if (size) *size = 0;
        if (is_dir) *is_dir = 1;
        if (mtime) *mtime = g_epoch;
        return 0;
    }

    if (norm_path_hash(path, key, sizeof key, &h, &key_len) != 0) return -1;
    idx = find_file_hashed(key, h);
    if (idx >= 0) {
        if (size) *size = g_files[idx].size;
        if (is_dir) *is_dir = 0;
        if (mtime) *mtime = g_files[idx].mtime;
        return 0;
    }
    if (find_dir_hashed(key, h) >= 0) {
        if (size) *size = 0;
        if (is_dir) *is_dir = 1;
        if (mtime) *mtime = g_epoch;
        return 0;
    }
    for (i = 0; i <= g_max_file_idx; ++i) {
        if (g_files[i].used && has_prefix_dir_len(g_files[i].path, key, key_len)) {
            if (size) *size = 0;
            if (is_dir) *is_dir = 1;
            if (mtime) *mtime = g_epoch;
            return 0;
        }
    }
    return -1;
}

static int dos_ramfs_list_nonempty(const char *dir, const char *ext, dos_ramfs_list_cb cb, void *user)
{
    char base[RAMFS_PATH_MAX];
    char seen[RAMFS_MAX_FILES + RAMFS_MAX_DIRS][RAMFS_PATH_MAX];
    size_t base_len = 0;
    uint32_t base_h = 0;
    int nseen = 0;
    int matches = 0;
    int exists = 0;
    int dironly = (ext && ext[0] == '/' && ext[1] == 0);
    int i;

    if (norm_path_hash(dir ? dir : "", base, sizeof base, &base_h, &base_len) != 0) return -1;
    if (!base[0] || find_dir_hashed(base, base_h) >= 0) exists = 1;

    for (i = 0; i <= g_max_dir_idx; ++i) {
        const char *rest, *slash;
        char child[RAMFS_PATH_MAX];
        size_t len;
        if (!g_dir_used[i] || !has_prefix_dir_len(g_dirs[i], base, base_len)) continue;
        exists = 1;
        rest = base_len ? g_dirs[i] + base_len + 1u : g_dirs[i];
        slash = strchr(rest, '/');
        len = slash ? (size_t)(slash - rest) : strlen(rest);
        if (len == 0 || len >= sizeof child) continue;
        memcpy(child, rest, len);
        child[len] = 0;
        if (dironly || !ext || !ext[0])
            matches += emit_once(seen, &nseen, child, 1, cb, user);
    }

    for (i = 0; i <= g_max_file_idx; ++i) {
        const char *rest, *slash;
        char child[RAMFS_PATH_MAX];
        size_t len;
        if (!g_files[i].used || !has_prefix_dir_len(g_files[i].path, base, base_len)) continue;
        exists = 1;
        rest = base_len ? g_files[i].path + base_len + 1u : g_files[i].path;
        slash = strchr(rest, '/');
        len = slash ? (size_t)(slash - rest) : strlen(rest);
        if (len == 0 || len >= sizeof child) continue;
        memcpy(child, rest, len);
        child[len] = 0;
        if (slash) {
            if (dironly || !ext || !ext[0])
                matches += emit_once(seen, &nseen, child, 1, cb, user);
        } else if (!dironly && ext_match(child, ext)) {
            matches += emit_once(seen, &nseen, child, 0, cb, user);
        }
    }

    return exists ? matches : -1;
}

int dos_ramfs_list(const char *dir, const char *ext, dos_ramfs_list_cb cb, void *user)
{
    if (g_file_count == 0 && g_dir_count == 0) {
        const char *p = dir ? dir : "";
        while (*p == '/' || *p == '\\') p++;
        return (*p == 0) ? 0 : -1;
    }
    return dos_ramfs_list_nonempty(dir, ext, cb, user);
}

uint32_t dos_ramfs_epoch(void)
{
    return g_epoch;
}

const char *dos_ramfs_path(const dos_ramfs_file *f)
{
    if (!f || !f->used) return 0;
    if (f->index < 0 || f->index >= RAMFS_MAX_FILES || !g_files[f->index].used) return 0;
    return g_files[f->index].path;
}
