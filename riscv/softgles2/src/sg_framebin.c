/* FrameBin — frame-scoped sort-middle deferred tiled rasteriser (see header). */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#  include "dos/boot/bm_pause.h"
#else
#  include <stdlib.h>
#  include <string.h>
#endif

#include "sg_core.h"

#include <limits.h>
#include <stdalign.h>

/* ---- engagement & rejection stats ---- */

volatile unsigned long sgl_dbg_mt_engaged = 0;
volatile unsigned long sgl_dbg_mt_cover_admit = 0;
volatile unsigned long sgl_dbg_mt_reject[MTR_N];
volatile unsigned long sgl_dbg_mt_reject_prims[MTR_N];

#ifndef SGL_MT_TILE_AB_DEFAULT
#define SGL_MT_TILE_AB_DEFAULT 0
#endif
int sgl_mt_tile_ab = SGL_MT_TILE_AB_DEFAULT;
int sgl_mt_tile_ab_phase;

/* ===================================================================== *
 * 1. Hart worker pool & work-stealing scheduler
 * ===================================================================== */

#if defined(SGL_BAREMETAL)
extern void          dos_threads_init(void) __attribute__((weak));
extern void         *dos_thread_create(int (*fn)(void *), void *arg, const char *name) __attribute__((weak));
extern unsigned long dos_thread_self_id(void) __attribute__((weak));
extern void          bm_wait_until(uint64_t deadline_ticks) __attribute__((weak));
extern uint64_t      timer_ticks(void) __attribute__((weak));
extern uint64_t      timer_ticks_from_us(uint64_t us) __attribute__((weak));
extern int           os_irq_ipi(unsigned long hartid) __attribute__((weak));
extern int           os_irq_ipi_mask(unsigned long hart_mask) __attribute__((weak));
extern long          sbi_send_ipi(unsigned long hart_mask, unsigned long hart_mask_base) __attribute__((weak));
extern long          sbi_send_ipi_hart(unsigned long hartid) __attribute__((weak));

typedef struct {
    alignas(64) int       inited;
    int                   nharts;       /* 1 (main) + number of worker harts */
    volatile sg_mt_work_fn fn;
    void *volatile        ctx;
    volatile unsigned     gen;          /* bumped to release the workers */
    alignas(64) volatile int done;      /* own cache line: workers ++ on finish */
} sg_mt_state;

static sg_mt_state g_mt;

#ifndef SGL_MT_USE_ZAWRS
#define SGL_MT_USE_ZAWRS 0
#endif

static inline void sg_mt_relax_on(volatile unsigned *addr)
{
#if SGL_MT_USE_ZAWRS && defined(__riscv) && defined(__riscv_zawrs)
    unsigned tmp;
    __asm__ __volatile__("lr.w %0, (%1)\n\twrs.nto"
                         : "=&r"(tmp) : "r"(addr) : "memory");
    (void)tmp;
#elif defined(__riscv)
    (void)addr;
    bm_pause();
#else
    (void)addr;
    __asm__ __volatile__("nop" ::: "memory");
#endif
}

/* Short spin then `wfi` park so idle workers release host cores under MTTCG. */
#define SGL_MT_SPINS_BEFORE_PARK 4000
#define SGL_MT_PARK_US           2000

typedef struct {
    alignas(64) volatile int parked;
} sg_mt_parked_slot;

typedef struct {
    alignas(64) volatile unsigned mask;
} sg_mt_parked_mask_line;

static volatile unsigned long g_mt_hartid[SGL_MT_MAXHARTS];
static sg_mt_parked_slot      g_mt_parked[SGL_MT_MAXHARTS];
static sg_mt_parked_mask_line g_mt_any_parked;

static int sg_mt_can_park(void)
{
    return bm_wait_until && timer_ticks && timer_ticks_from_us &&
           (os_irq_ipi_mask || sbi_send_ipi || os_irq_ipi || sbi_send_ipi_hart);
}

static void sg_mt_ipi(unsigned long hartid)
{
    if (os_irq_ipi) os_irq_ipi(hartid);
    else if (sbi_send_ipi_hart) sbi_send_ipi_hart(hartid);
}

static unsigned sg_mt_wait_gen(int worker, unsigned seen)
{
    unsigned gen;
    for (unsigned spin = 0; spin < SGL_MT_SPINS_BEFORE_PARK; ++spin) {
        gen = __atomic_load_n(&g_mt.gen, __ATOMIC_ACQUIRE);
        if (gen != seen) return gen;
        sg_mt_relax_on(&g_mt.gen);
    }

    if (!sg_mt_can_park()) {
        while ((gen = __atomic_load_n(&g_mt.gen, __ATOMIC_ACQUIRE)) == seen)
            sg_mt_relax_on(&g_mt.gen);
        return gen;
    }

    /* Keep timeout wakes on the parked path until the scheduler posts work. */
    const unsigned bit = 1u << (unsigned)worker;
    const uint64_t park_ticks = timer_ticks_from_us(SGL_MT_PARK_US);
    __atomic_store_n(&g_mt_parked[worker].parked, 1, __ATOMIC_RELAXED);
    __atomic_fetch_or(&g_mt_any_parked.mask, bit, __ATOMIC_SEQ_CST);
    while ((gen = __atomic_load_n(&g_mt.gen, __ATOMIC_ACQUIRE)) == seen)
        bm_wait_until(timer_ticks() + park_ticks);
    __atomic_store_n(&g_mt_parked[worker].parked, 0, __ATOMIC_RELAXED);
    __atomic_fetch_and(&g_mt_any_parked.mask, ~bit, __ATOMIC_RELEASE);
    return gen;
}

static __attribute__((noinline, cold)) void sg_mt_wake_workers_slow(unsigned parked_mask)
{
    if (!sg_mt_can_park()) return;
    unsigned long hart_mask = 0;
    unsigned long hi_harts[SGL_MT_MAXHARTS];
    int n_hi = 0;
    for (int b = 1; b < g_mt.nharts; ++b) {
        if (!(parked_mask & (1u << (unsigned)b))) continue;
        if (!__atomic_load_n(&g_mt_parked[b].parked, __ATOMIC_ACQUIRE)) continue;
        unsigned long hid = g_mt_hartid[b];
        if (hid < 64UL) hart_mask |= (1UL << hid);
        else if (n_hi < SGL_MT_MAXHARTS) hi_harts[n_hi++] = hid;
    }
    if (hart_mask) {
        if (os_irq_ipi_mask) os_irq_ipi_mask(hart_mask);
        else if (sbi_send_ipi) sbi_send_ipi(hart_mask, 0UL);
        else {
            for (int b = 1; b < g_mt.nharts; ++b) {
                unsigned long hid = g_mt_hartid[b];
                if (hid < 64UL && (hart_mask & (1UL << hid)))
                    sg_mt_ipi(hid);
            }
        }
    }
    for (int i = 0; i < n_hi; ++i)
        sg_mt_ipi(hi_harts[i]);
}

static inline void sg_mt_wake_workers(void)
{
    unsigned parked_mask = __atomic_load_n(&g_mt_any_parked.mask, __ATOMIC_RELAXED);
    if (__builtin_expect(parked_mask != 0u, 0))
        sg_mt_wake_workers_slow(parked_mask);
}

static int sg_mt_worker(void *arg)
{
    int worker = (int)(long)arg;        /* 1 .. nharts-1 */
    unsigned seen = 0;
    if (dos_thread_self_id && worker < SGL_MT_MAXHARTS)
        g_mt_hartid[worker] = dos_thread_self_id();
    for (;;) {
        seen = sg_mt_wait_gen(worker, seen);
        if (worker < g_mt.nharts && g_mt.fn) g_mt.fn(g_mt.ctx, worker, g_mt.nharts);
        __atomic_fetch_add(&g_mt.done, 1, __ATOMIC_RELEASE);
    }
    return 0;
}

static void sg_mt_lazy_init(void)
{
    if (g_mt.inited) return;
    g_mt.inited = 1;
    g_mt.nharts = 1;                     /* main hart is always worker 0 */
    if (!dos_thread_create) {
        printf("[sgl-mt] dos_thread_create unavailable; tile raster stays single-hart\n");
        return;
    }
    if (dos_threads_init) dos_threads_init();
    for (int b = 1; b < SGL_MT_MAXHARTS; ++b) {
        if (!dos_thread_create(sg_mt_worker, (void *)(long)b, "sgl-tile")) break;
        g_mt.nharts = b + 1;
    }
    printf("[sgl-mt] tile-parallel raster: %d harts (%d workers, %dx%d tiles)\n",
           g_mt.nharts, g_mt.nharts - 1, SGL_MT_TILE_W, SGL_MT_TILE_H);
}

static volatile int g_mt_busy;
static volatile int g_mt_async;

static int mt_reject(int why, int nprim)
{
    sgl_dbg_mt_reject[why]++;
    sgl_dbg_mt_reject_prims[why] += (unsigned long)(nprim > 0 ? nprim : 0);
    return 0;
}
#endif /* SGL_BAREMETAL */

int sg_mt_sched_busy(void)
{
#if defined(SGL_BAREMETAL)
    return __atomic_load_n(&g_mt_busy, __ATOMIC_ACQUIRE);
#else
    return 0;
#endif
}

int sg_mt_sched_nharts(void)
{
#if defined(SGL_BAREMETAL)
    sg_mt_lazy_init();
    return g_mt.nharts;
#else
    return 1;
#endif
}

void sg_mt_sched_wait(void)
{
#if defined(SGL_BAREMETAL)
    if (!__atomic_load_n(&g_mt_async, __ATOMIC_RELAXED)) return;
    while (__atomic_load_n(&g_mt.done, __ATOMIC_ACQUIRE) != g_mt.nharts - 1)
        sg_mt_relax_on((volatile unsigned *)&g_mt.done);
    __atomic_store_n(&g_mt_async, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_mt_busy, 0, __ATOMIC_RELEASE);
#endif
}

int sg_mt_sched_kick(sg_mt_work_fn fn, void *ctx)
{
#if defined(SGL_BAREMETAL)
    sg_mt_lazy_init();
    if (g_mt.nharts < 2) return 0;          /* caller runs it synchronously */
    sg_mt_sched_wait();
    __atomic_store_n(&g_mt_busy, 1, __ATOMIC_RELAXED);
    g_mt.fn = fn;
    g_mt.ctx = ctx;
    __atomic_store_n(&g_mt.done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_mt_async, 1, __ATOMIC_RELAXED);
    unsigned next_gen = g_mt.gen + 1u;
    __atomic_store_n(&g_mt.gen, next_gen, __ATOMIC_RELEASE);
    sg_mt_wake_workers();
    return 1;
#else
    (void)fn; (void)ctx;
    return 0;
#endif
}

void sg_mt_sched_run(sg_mt_work_fn fn, void *ctx)
{
#if !defined(SGL_BAREMETAL)
    fn(ctx, 0, 1);
#else
    sg_mt_sched_wait();
    sg_mt_lazy_init();
    if (g_mt.nharts < 2) {
        fn(ctx, 0, 1);
        return;
    }
    __atomic_store_n(&g_mt_busy, 1, __ATOMIC_RELAXED);
    g_mt.fn = fn;
    g_mt.ctx = ctx;
    __atomic_store_n(&g_mt.done, 0, __ATOMIC_RELAXED);
    uint64_t t0 = sgl_prof_now();
    unsigned next_gen = g_mt.gen + 1u;
    __atomic_store_n(&g_mt.gen, next_gen, __ATOMIC_RELEASE);
    sg_mt_wake_workers();
    uint64_t t1 = sgl_prof_now();
    fn(ctx, 0, g_mt.nharts);
    uint64_t t2 = sgl_prof_now();
    while (__atomic_load_n(&g_mt.done, __ATOMIC_ACQUIRE) != g_mt.nharts - 1)
        sg_mt_relax_on((volatile unsigned *)&g_mt.done);
    uint64_t t3 = sgl_prof_now();
    __atomic_store_n(&g_mt_busy, 0, __ATOMIC_RELEASE);
    if (sgl_prof_enabled) {
        sgl_prof_mt_release  += t1 - t0;
        sgl_prof_mt_mainbusy += t2 - t1;
        sgl_prof_mt_wait     += t3 - t2;
    }
#endif
}

int sg_mt_sched_should_mt(int nprim, int bin_refs, int active_count,
                          int fs_cost, int fs_simt_ok, const sgl_drawstate *st,
                          int tile_area)
{
#if defined(SGL_BAREMETAL)
    int nh = g_mt.nharts;
    int min_tiles = (nh > 1) ? nh : SGL_MT_MIN_ACTIVE_TILES;
    if (active_count < min_tiles) return mt_reject(MTR_ACTIVE, nprim);
    if (bin_refs < SGL_MT_MIN_BIN_REFS) return mt_reject(MTR_BINREFS, nprim);

    int ref_span_x10 = nprim > 0 ? (bin_refs * 10) / nprim : 0;
    if (ref_span_x10 < SGL_MT_MIN_REF_SPAN_X10) return mt_reject(MTR_SPAN, nprim);

    int eff_cost = fs_cost;
    if (st->color_mask == 0) eff_cost = 8;
    else if (!fs_simt_ok && eff_cost < 96) eff_cost = 96;

    if (tile_area < 1) tile_area = SGL_MT_TILE_W * SGL_MT_TILE_H;
    long score = (long)bin_refs * (long)eff_cost +
                 (long)active_count * (long)tile_area;
    if (score < SGL_MT_MIN_WORK_SCORE) return mt_reject(MTR_SCORE, nprim);
    return 1;
#else
    (void)nprim; (void)bin_refs; (void)active_count; (void)fs_cost;
    (void)fs_simt_ok; (void)st; (void)tile_area;
    return 0;
#endif
}

/* ===================================================================== *
 * 2. Tile layout policy & job validation
 * ===================================================================== */

static int sg_mt_div_up_int(int a, int b)
{
    return (a + b - 1) / b;
}

static int sg_mt_layout_tiles(const sg_mt_tile_layout *l, int fbw, int fbh)
{
    int w = l->w > 0 ? l->w : 1;
    int h = l->h > 0 ? l->h : 1;
    int tx = sg_mt_div_up_int(fbw > 0 ? fbw : 0, w);
    int ty = sg_mt_div_up_int(fbh > 0 ? fbh : 0, h);
    if (tx < 1) tx = 1;
    if (ty < 1) ty = 1;
    return tx * ty;
}

static void sg_mt_layout_select_candidate(const sg_mt_tile_layout *cand,
                                          int fbw, int fbh, int base_tiles,
                                          int max_tiles, int min_area,
                                          sg_mt_tile_layout *best)
{
    sg_mt_tile_layout c = *cand;
    if (c.w < 1) c.w = 1;
    if (c.h < 1) c.h = 1;
    if (c.w > fbw && fbw > 0) c.w = fbw;
    if (c.h > fbh && fbh > 0) c.h = fbh;

    int tiles = sg_mt_layout_tiles(&c, fbw, fbh);
    if (tiles <= base_tiles || tiles > max_tiles || c.w * c.h < min_area)
        return;
    *best = c;
}

sg_mt_tile_layout sg_mt_base_layout(void)
{
    sg_mt_tile_layout l = { SGL_MT_TILE_W, SGL_MT_TILE_H };
    if (sgl_mt_tile_ab == 1 && (sgl_mt_tile_ab_phase & 1)) {
        l.w = SGL_MT_TILE_AB_W;
        l.h = SGL_MT_TILE_AB_H;
    }
    return l;
}

sg_mt_layout_policy sg_mt_layout_policy_default(void)
{
    sg_mt_layout_policy p;
    p.split_prim_threshold = SGL_MT_TILE_SPLIT_PRIMS;
    p.split_area_div = 2;
    p.min_active_tiles = SGL_MT_MIN_ACTIVE_TILES;
    return p;
}

sg_mt_tile_layout sg_mt_layout_choose(int nprim, int fbw, int fbh,
                                      const sg_mt_layout_policy *policy)
{
    sg_mt_layout_policy p = policy ? *policy : sg_mt_layout_policy_default();
    if (p.split_prim_threshold < 0) p.split_prim_threshold = 0;
    if (p.split_area_div < 1) p.split_area_div = 1;
    if (p.min_active_tiles < 1) p.min_active_tiles = 1;

    sg_mt_tile_layout layout = sg_mt_base_layout();
    int base_tiles = sg_mt_layout_tiles(&layout, fbw, fbh);
    int split_ok = nprim >= p.split_prim_threshold &&
                   base_tiles > p.min_active_tiles &&
                   fbw > (layout.w * 2) && fbh > (layout.h * 2);
    int min_area = (layout.w * layout.h) / p.split_area_div;
    if (min_area < 1) min_area = 1;
    int max_tiles = nprim > base_tiles ? nprim : base_tiles;

    if (split_ok && fbw > layout.w && fbh > layout.h) {
        sg_mt_tile_layout split = layout;
        if (fbh >= fbw * 2 && layout.h > 1) {
            split.w = layout.w * 2;
            split.h = layout.h / 2;
        } else {
            split.w = layout.w / 2;
            split.h = layout.h * 2;
        }
        sg_mt_layout_select_candidate(&split, fbw, fbh, base_tiles, max_tiles, min_area, &layout);

        if (fbw > layout.w * 2 && layout.w > 1) {
            split = (sg_mt_tile_layout){ layout.w / 2, layout.h };
            sg_mt_layout_select_candidate(&split, fbw, fbh, base_tiles, max_tiles, min_area, &layout);
        }
        if (fbh > layout.h * 2 && layout.h > 1) {
            split = (sg_mt_tile_layout){ layout.w, layout.h / 2 };
            sg_mt_layout_select_candidate(&split, fbw, fbh, base_tiles, max_tiles, min_area, &layout);
        }
    }

    if (layout.w < 1) layout.w = 1;
    if (layout.h < 1) layout.h = 1;
    if (layout.w > fbw && fbw > 0) layout.w = fbw;
    if (layout.h > fbh && fbh > 0) layout.h = fbh;
    return layout;
}

int sg_mt_validate_job(const sg_prog_job *j, int total_tiles, int bin_refs)
{
    if (!j || !j->draw || !j->pv || !j->prims || !j->tile_offsets) return 0;
    if (bin_refs > 0 && !j->tile_refs) return 0;
    if (!j->layout.w || !j->layout.h || total_tiles < 1) return 0;
    if (j->tiles_x < 1 || j->tiles_y < 1 || j->tiles_x * j->tiles_y != total_tiles) return 0;
    if (j->active_count < 0 || j->active_count > total_tiles) return 0;
    if (j->active_tiles) {
        if (j->active_count == 0) return 0;
        int prev_tile = -1;
        for (int i = 0; i < j->active_count; ++i) {
            int t = j->active_tiles[i];
            if (t < 0 || t >= total_tiles || t <= prev_tile) return 0;
            prev_tile = t;
        }
    } else if (j->active_count != 0) {
        return 0;
    }
    if (j->tile_offsets[0] != 0) return 0;
    for (int t = 0; t < total_tiles; ++t) {
        int a = j->tile_offsets[t];
        int b = j->tile_offsets[t + 1];
        if (a < 0 || b < a || b > bin_refs) return 0;
    }
    return j->tile_offsets[total_tiles] == bin_refs;
}

/* ===================================================================== *
 * 3. Primitive assembly & tile binning
 * ===================================================================== */

#if defined(SGL_BAREMETAL)
static inline int ifloor_mt(float x)
{
#if defined(__riscv) && defined(__riscv_flen) && __riscv_flen >= 32
    int i;
    __asm__("fcvt.w.s %0, %1, rdn" : "=r"(i) : "f"(x));
    return i;
#else
    int i = (int)x;
    return (x < (float)i) ? i - 1 : i;
#endif
}
#endif

int sg_mt_prim_build(GLenum mode, GLsizei count, sg_prim_desc *prims)
{
    int n = 0;
    if (!prims) return 0;
    if (mode == GL_TRIANGLES) {
        for (GLsizei i = 0; i + 2 < count; i += 3)
            prims[n++] = (sg_prim_desc){ i, i + 1, i + 2 };
    } else if (mode == GL_TRIANGLE_STRIP) {
        for (GLsizei i = 0; i + 2 < count; ++i) {
            if (i & 1) prims[n++] = (sg_prim_desc){ i + 1, i, i + 2 };
            else       prims[n++] = (sg_prim_desc){ i, i + 1, i + 2 };
        }
    } else if (mode == GL_TRIANGLE_FAN) {
        for (GLsizei i = 1; i + 1 < count; ++i)
            prims[n++] = (sg_prim_desc){ 0, i, i + 1 };
    }
    return n;
}

sg_tile_range sg_mt_prim_tiles(const sgl_pvert *pv, const sg_prim_desc *p,
                               const sgl_drawstate *st, int fbw, int fbh,
                               int tiles_x, int tiles_y, const sg_mt_tile_layout *layout,
                               int cull_face, int cull_mode, int front_ccw, int *front_out)
{
#if defined(SGL_BAREMETAL)
    sg_tile_range r = { 1, 0, 0, 0 };
    const sgl_pvert *a = &pv[p->a], *b = &pv[p->b], *c = &pv[p->c];
    float area = (b->x - a->x) * (c->y - a->y) - (b->y - a->y) * (c->x - a->x);
    if (area == 0.f) return r;
    int front = front_ccw ? (area < 0.f) : (area > 0.f);
    if (front_out) *front_out = front;
    if (cull_face) {
        int cull = (cull_mode == GL_FRONT_AND_BACK) ? 1 : (cull_mode == GL_BACK) ? !front : front;
        if (cull) return r;
    }

    float minxf = a->x, maxxf = a->x;
    float minyf = a->y, maxyf = a->y;
    if (b->x < minxf) minxf = b->x; else if (b->x > maxxf) maxxf = b->x;
    if (c->x < minxf) minxf = c->x; else if (c->x > maxxf) maxxf = c->x;
    if (b->y < minyf) minyf = b->y; else if (b->y > maxyf) maxyf = b->y;
    if (c->y < minyf) minyf = c->y; else if (c->y > maxyf) maxyf = c->y;
    int minx = ifloor_mt(minxf), maxx = ifloor_mt(maxxf);
    int miny = ifloor_mt(minyf), maxy = ifloor_mt(maxyf);
    if (minx < 0) minx = 0;
    if (miny < 0) miny = 0;
    if (maxx > fbw - 1) maxx = fbw - 1;
    if (maxy > fbh - 1) maxy = fbh - 1;
    if (st->scissor_on) {
        if (minx < st->sx0) minx = st->sx0;
        if (miny < st->sy0) miny = st->sy0;
        if (maxx > st->sx1) maxx = st->sx1;
        if (maxy > st->sy1) maxy = st->sy1;
    }
    if (minx > maxx || miny > maxy) return r;

    int tile_w = layout && layout->w > 0 ? layout->w : SGL_MT_TILE_W;
    int tile_h = layout && layout->h > 0 ? layout->h : SGL_MT_TILE_H;
    if ((tile_w & (tile_w - 1)) == 0) {
        int sw = __builtin_ctz((unsigned)tile_w);
        r.tx0 = minx >> sw;
        r.tx1 = maxx >> sw;
    } else {
        r.tx0 = minx / tile_w;
        r.tx1 = maxx / tile_w;
    }
    if ((tile_h & (tile_h - 1)) == 0) {
        int sh = __builtin_ctz((unsigned)tile_h);
        r.ty0 = miny >> sh;
        r.ty1 = maxy >> sh;
    } else {
        r.ty0 = miny / tile_h;
        r.ty1 = maxy / tile_h;
    }
    if (r.tx1 >= tiles_x) r.tx1 = tiles_x - 1;
    if (r.ty1 >= tiles_y) r.ty1 = tiles_y - 1;
    return r;
#else
    (void)pv; (void)p; (void)st; (void)fbw; (void)fbh;
    (void)tiles_x; (void)tiles_y; (void)layout; (void)cull_face;
    (void)cull_mode; (void)front_ccw; (void)front_out;
    return (sg_tile_range){ 1, 0, 0, 0 };
#endif
}

int sg_mt_tiles_build(const sgl_pvert *pv, const sg_prim_desc *prims, int nprim,
                      const sgl_drawstate *st, int fbw, int fbh,
                      int tiles_x, int tiles_y, const sg_mt_tile_layout *layout,
                      int cull_face, int cull_mode, int front_ccw,
                      int **offsets_out, int **refs_out)
{
#if defined(SGL_BAREMETAL)
    int ntiles = tiles_x * tiles_y;
    int *counts = sg_frame_alloc_array((size_t)ntiles, sizeof(*counts));
    int *offsets = sg_frame_alloc_array((size_t)ntiles + 1, sizeof(*offsets));
    sg_tile_range *ranges = sg_frame_alloc_array((size_t)nprim, sizeof(*ranges));
    if (!counts || !offsets || !ranges) return -1;
    memset(counts, 0, sizeof(int) * (size_t)ntiles);

    for (int i = 0; i < nprim; ++i) {
        sg_tile_range r = sg_mt_prim_tiles(pv, &prims[i], st, fbw, fbh, tiles_x, tiles_y, layout,
                                           cull_face, cull_mode, front_ccw, 0);
        ranges[i] = r;
        if (r.tx0 > r.tx1) continue;
        for (int ty = r.ty0; ty <= r.ty1; ++ty)
            for (int tx = r.tx0; tx <= r.tx1; ++tx)
                counts[ty * tiles_x + tx]++;
    }

    int total = 0;
    for (int t = 0; t < ntiles; ++t) {
        offsets[t] = total;
        if (counts[t] > INT_MAX - total) return -1;
        total += counts[t];
    }
    offsets[ntiles] = total;
    if (total == 0) {
        *offsets_out = offsets;
        *refs_out = 0;
        return 0;
    }

    int *refs = sg_frame_alloc_array((size_t)total, sizeof(*refs));
    int *write = sg_frame_alloc_array((size_t)ntiles, sizeof(*write));
    if (!refs || !write) return -1;
    memcpy(write, offsets, sizeof(int) * (size_t)ntiles);

    for (int i = 0; i < nprim; ++i) {
        sg_tile_range r = ranges[i];
        if (r.tx0 > r.tx1) continue;
        for (int ty = r.ty0; ty <= r.ty1; ++ty) {
            int row = ty * tiles_x;
            for (int tx = r.tx0; tx <= r.tx1; ++tx)
                refs[write[row + tx]++] = i;
        }
    }

    *offsets_out = offsets;
    *refs_out = refs;
    return total;
#else
    (void)pv; (void)prims; (void)nprim; (void)st; (void)fbw; (void)fbh;
    (void)tiles_x; (void)tiles_y; (void)layout; (void)cull_face; (void)cull_mode; (void)front_ccw;
    *offsets_out = 0; *refs_out = 0;
    return 0;
#endif
}

/* ===================================================================== *
 * 4. Per-tile raster emission & programmable draw MT dispatch
 * ===================================================================== */

#if defined(SGL_BAREMETAL)
static void sg_mt_tile_emit(const sg_prog_job *j, int tx, int ty)
{
    sgl_drawstate st = j->draw->state;
    int tile_w = j->layout.w > 0 ? j->layout.w : SGL_MT_TILE_W;
    int tile_h = j->layout.h > 0 ? j->layout.h : SGL_MT_TILE_H;
    st.clip_x0 = tx * tile_w;
    st.clip_y0 = ty * tile_h;
    st.clip_x1 = st.clip_x0 + tile_w;
    st.clip_y1 = st.clip_y0 + tile_h;
    if (st.clip_x1 > j->fbw) st.clip_x1 = j->fbw;
    if (st.clip_y1 > j->fbh) st.clip_y1 = j->fbh;

    const sg_draw_packet *draw = j->draw;
    int tile = ty * j->tiles_x + tx;
    int begin = j->tile_offsets[tile];
    int end = j->tile_offsets[tile + 1];
    for (int i = begin; i < end; ++i) {
        const sg_prim_desc *p = &j->prims[j->tile_refs[i]];
        const sgl_pvert *a = &j->pv[p->a], *b = &j->pv[p->b], *c = &j->pv[p->c];
        float area = (b->x - a->x) * (c->y - a->y) - (b->y - a->y) * (c->x - a->x);
        int front = draw->front_ccw ? (area < 0.f) : (area > 0.f);
        if (draw->cull_face) {
            int cull = (draw->cull_mode == GL_FRONT_AND_BACK) ? 1 : (draw->cull_mode == GL_BACK) ? !front : front;
            if (cull) continue;
        }
        st.stencil_frontface = front;
        sgl_raster_tri_prog((sgl_framebuffer *)draw->fb, a, b, c, draw->nvary,
                            &st, draw->fs_scalar, draw->fs_simt, draw->frag_ctx);
    }
}
#endif

void sg_mt_sched_tiles(void *vctx, int worker, int nworkers)
{
    (void)worker; (void)nworkers;
    sg_mt_sched_ctx *sctx = (sg_mt_sched_ctx *)vctx;
    const sg_prog_job *j = sctx ? sctx->job : 0;
#if defined(SGL_BAREMETAL)
    if (!j) return;
    int total = j->active_tiles ? j->active_count : j->tiles_x * j->tiles_y;
    uint64_t busy0 = sgl_prof_now();
    int mytiles = 0;
    int grab = SG_MT_GRAB;
    if (nworkers > 1) {
        if (total <= 128) {
            grab = 1;
        } else {
            int g = total / (nworkers * 4);
            grab = (g < 1) ? 1 : (g > SG_MT_GRAB ? SG_MT_GRAB : g);
        }
    }
    for (;;) {
        int base = __atomic_fetch_add(&sctx->tile_next, grab, __ATOMIC_RELAXED);
        if (base >= total) break;
        int end = base + grab; if (end > total) end = total;
        for (int t = base; t < end; ++t) {
            int tile = j->active_tiles ? j->active_tiles[t] : t;
            if (tile < 0 || tile >= j->tiles_x * j->tiles_y)
                continue;
            sg_mt_tile_emit(j, tile % j->tiles_x, tile / j->tiles_x);
            mytiles++;
        }
    }
    if (sgl_prof_enabled && worker >= 0 && worker < SGL_PROF_MAXHARTS) {
        sgl_prof_hart_busy[worker]  += sgl_prof_now() - busy0;
        sgl_prof_hart_tiles[worker] += (uint64_t)mytiles;
    }
#else
    (void)j;
#endif
}

int sg_mt_prog_dispatch(const sg_draw_packet *draw, GLenum mode, GLsizei count,
                        sgl_pvert *pv, int fbw, int fbh, int enabled)
{
    SG_NSZ_SCOPE(mt_dispatch);
#if defined(SGL_BAREMETAL)
    if (!enabled || !draw || !pv || count < 3 || fbh < 2 * SGL_MT_MAXHARTS)
        return 0;

    int cover_admit = 0;
    if (count < SGL_MT_MIN_VERTS) {
        float minx = pv[0].x, maxx = pv[0].x, miny = pv[0].y, maxy = pv[0].y;
        for (GLsizei i = 1; i < count; ++i) {
            float x = pv[i].x, y = pv[i].y;
            if (x < minx) minx = x; else if (x > maxx) maxx = x;
            if (y < miny) miny = y; else if (y > maxy) maxy = y;
        }
        float cw = maxx - minx, ch = maxy - miny;
        if (cw < 0.f) cw = 0.f;
        if (ch < 0.f) ch = 0.f;
        if ((long)cw * (long)ch < SGL_MT_MIN_COVER_PX)
            return mt_reject(MTR_SMALL, (int)(count / 3));
        cover_admit = 1;
    }

    uint64_t pf_bin0 = sgl_prof_now();
    int maxprim = (mode == GL_TRIANGLES) ? (int)(count / 3) :
                  (mode == GL_TRIANGLE_STRIP || mode == GL_TRIANGLE_FAN) ? (int)(count - 2) : 0;
    const size_t mark = sg_frame_mark();
    int rendered = 0;
    sg_prim_desc *prims = maxprim > 0 ? sg_frame_alloc_array((size_t)maxprim, sizeof(*prims)) : NULL;
    int *tile_offsets = 0, *tile_refs = 0;
    int nprim = prims ? sg_mt_prim_build(mode, count, prims) : 0;
    if (!prims || nprim <= 0) {
        sgl_dbg_mt_reject[MTR_NOPRIM]++;
        goto done;
    }

    sg_mt_layout_policy policy = sg_mt_layout_policy_default();
    sg_mt_tile_layout layout = sg_mt_layout_choose(nprim, fbw, fbh, &policy);
    int tiles_x = (fbw + layout.w - 1) / layout.w;
    int tiles_y = (fbh + layout.h - 1) / layout.h;
    if (tiles_x < 1) tiles_x = 1;
    if (tiles_y < 1) tiles_y = 1;
    int bin_refs = sg_mt_tiles_build(
        pv, prims, nprim, &draw->state, fbw, fbh,
        tiles_x, tiles_y, &layout, draw->cull_face, draw->cull_mode, draw->front_ccw,
        &tile_offsets, &tile_refs
    );

    if (bin_refs < 0) {
        sgl_dbg_mt_reject[MTR_NOREFS]++;
        goto done;
    }
    SGL_DIAG_ADD(sgl_dbg_tile_refs, (unsigned long)bin_refs);

    if (bin_refs == 0) {
        rendered = 1;
        goto done;
    }

    int ntiles = tiles_x * tiles_y;
    int *active_tiles = sg_frame_alloc_array((size_t)ntiles, sizeof(*active_tiles));
    int active_count = ntiles;
    if (active_tiles) {
        active_count = 0;
        for (int t = 0; t < ntiles; ++t) {
            if (tile_offsets[t] < tile_offsets[t + 1])
                active_tiles[active_count++] = t;
        }
        /* Dispatch heaviest tiles first (descending ref count) so heavy tiles
         * start immediately instead of trailing on one hart as a straggler. */
        for (int k = 1; k < active_count; ++k) {
            int kt = active_tiles[k];
            int kc = tile_offsets[kt + 1] - tile_offsets[kt];
            int m = k - 1;
            while (m >= 0) {
                int mt = active_tiles[m];
                if (tile_offsets[mt + 1] - tile_offsets[mt] >= kc) break;
                active_tiles[m + 1] = mt;
                --m;
            }
            active_tiles[m + 1] = kt;
        }
    }

    if (!sg_mt_sched_should_mt(nprim, bin_refs, active_count, draw->fs_cost, draw->fs_simt_ok, &draw->state,
                               layout.w * layout.h)) {
        goto done;
    }

    sg_prog_job job = {
        draw, pv, prims, nprim, tile_offsets, tile_refs,
        active_tiles, active_count, tiles_x, tiles_y, fbh, fbw, layout
    };
    if (!sg_mt_validate_job(&job, ntiles, bin_refs))
        goto done;

    sgl_dbg_mt_engaged++;
    if (cover_admit) sgl_dbg_mt_cover_admit++;
    if (sgl_prof_enabled) sgl_prof_mt_bin += sgl_prof_now() - pf_bin0;

    {
        sgl_framebuffer *fb = (sgl_framebuffer *)draw->fb;
        uint16_t *saved_stiles = NULL;
        if (fb && fb->stencil_tiles &&
            (layout.w != SGL_STILE_W || layout.h != SGL_STILE_H)) {
            saved_stiles = fb->stencil_tiles;
            fb->stencil_tiles = NULL;
        }
        float *saved_ztiles = NULL;
        if (fb && fb->depth_tiles &&
            (layout.w != SGL_ZTILE_W || layout.h != SGL_ZTILE_H)) {
            saved_ztiles = fb->depth_tiles;
            fb->depth_tiles = NULL;
        }
        sg_mt_sched_ctx sctx = { &job, 0 };
        sg_mt_sched_run(sg_mt_sched_tiles, &sctx);
        if (saved_stiles) {
            fb->stencil_tiles = saved_stiles;
            if (draw->state.stencil_test) sgl_stile_dirty_all(fb);
        }
        if (saved_ztiles) {
            fb->depth_tiles = saved_ztiles;
            if (draw->state.depth_test && draw->state.depth_write) sgl_ztile_dirty_all(fb);
        }
    }

    rendered = 1;
done:
    sg_frame_rewind(mark);
    return rendered;
#else
    (void)draw; (void)mode; (void)count; (void)pv;
    (void)fbw; (void)fbh; (void)enabled;
    return 0;
#endif
}

/* ---- Deferred framebuffer replay ---- */
#if defined(__riscv_vector) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
#  include <riscv_vector.h>
#  define FB_RVV 1
#  if defined(__riscv_v_fixed_vlen)
#    define FB_VLMAX_E32M2 ((size_t)(__riscv_v_fixed_vlen / 16))
#  else
#    define FB_VLMAX_E32M2 (__riscv_vsetvlmax_e32m2())
#  endif
#  if defined(__GNUC__) && !defined(__clang__)
#    define FB_NO_SLP __attribute__((optimize("no-tree-slp-vectorize", "no-tree-loop-vectorize")))
#  else
#    define FB_NO_SLP
#  endif
#else
#  define FB_RVV 0
#  define FB_NO_SLP
#endif

/* Deferred frame replay was previously unsafe for Doom's interaction pipeline
 * because mid-frame texture mutation and framebuffer reads are order-sensitive
 * and the snapshot only deep-copies uniforms, not texture contents. Those are
 * now handled by sg_framebin_barrier(), which the texture-mutating and
 * framebuffer-reading GL entry points call before doing anything observable, so
 * the record is drained rather than silently replayed against changed state.
 *
 * This matters a lot: with per-draw dispatch, a measured lit frame had 765 of
 * 795 draws fall below the MT admission thresholds and rasterise on ONE hart
 * (~10% hart utilisation, ~87% of frame time serial). Doom 3 averages ~122
 * verts/draw, so that is structural, not a tuning miss -- frame-level binning is
 * the only way a many-small-draws workload fans out.
 *
 * Set SGL_FRAMEBIN_DEFAULT=0 at build time to fall back to immediate mode. */
#ifndef SGL_FRAMEBIN_DEFAULT
#define SGL_FRAMEBIN_DEFAULT 1
#endif
#if defined(SGL_BAREMETAL)
int sgl_framebin_enabled = SGL_FRAMEBIN_DEFAULT;
#else
int sgl_framebin_enabled = 0;
#endif
/* Large claims strand the final expensive tiles on one hart, especially when
 * the render crop occupies only a small part of the display. */
int sgl_framebin_grab = 1;
int sgl_framebin_lpt = 1;         /* longest-expected-first tile claim order (see sg_framebin_flush) */
int sgl_framebin_min_tiles = 2;   /* tiled-replay admission gate (see sg_framebin_flush) */
int sgl_framebin_min_refs = 8;
int sgl_framebin_facing_cache = 1;  /* diagnostic: recompute facing per tile at 0 */
/* Exact-output validated, but mixed deferred-scene timings do not establish a
 * gain. Keep optional until a full-frame workload repays serial preparation. */
int sgl_framebin_setup_cache = 0;
int sgl_framebin_setup_min_refs = 2;
/* Experimental worker-local reuse avoids serial preparation and frame-arena
 * allocations. Keys are reset for every job, so draw snapshots cannot leak
 * across flushes. Admission excludes triangles referenced by only one tile. */
int sgl_framebin_worker_cache = 0;
int sgl_framebin_worker_cache_min_refs = 2;
int sgl_framebin_state_reuse = 0;
int sgl_framebin_vec_bin = 1;      /* 1 = RVV e32m2 batched triangle setup/binning */
int sgl_framebin_par_bin_min = 1024; /* parallelize fb_bin across harts when nitem >= threshold */
int sgl_framebin_par_bin_sim = 0;  /* test-only: >1 exercises N-worker parallel bin on SMP=1 */
volatile unsigned long sgl_setup_cache_hits, sgl_setup_cache_misses;
volatile unsigned long sgl_dbg_fb_rect_flushes, sgl_dbg_fb_rect_tiles;

#if defined(SGL_BAREMETAL)

/* One recorded command: a programmable draw or a clear. fc/state/ustore are
 * copied by value so workers shade with this command's own state at flush. */
typedef struct {
    unsigned char    is_clear;
    sgl_framebuffer *fb;
    /* draw */
    const sgl_pvert *pv;
    int              nvary, front_ccw, cull_face;
    GLenum           cull_mode;
    sgl_drawstate    state;
    sg_frag_ctx      fc;            /* fc.ustore -> snapshot below */
    sgl_frag_fn      fs_scalar;
    sgl_frag_simt_fn fs_simt;
    /* clear */
    sg_clear_state   clear;
} fb_cmd;

/* One bin item: a clear (a<0, covers its scissor) or a triangle of a draw's pv.
 * tx0..ty1 is the inclusive tile span this item touches (tx0>tx1 == culled). */
typedef struct {
    int16_t      tx0, ty0, tx1, ty1;
    int          cmd;
    int          a, b, c;
    unsigned     setup_state;   /* lazy shared cache: 0 empty, 1 building, 2 ready, 3 invalid */
    int          front;         /* facing resolved once while binning */
    const sgl_tri_setup *setup;
} fb_item;

/* Per-batch uniform snapshot cache: avoids copying all 4096 bytes of ustore on
 * every draw when a program uses <=84 floats or uniforms have not changed. */
#define FB_USNAP_CACHE_SIZE 16
typedef struct {
    const glsl_program *gp;
    int                 nfloats;
    const float        *last_snap;
} fb_usnap_entry;

static fb_cmd  *g_cmds;  static int g_ncmd,  g_capcmd;
static fb_item *g_items; static int g_nitem, g_capitem;
static int     *g_tile_done;        /* [ntiles] item watermark already flushed per tile */
static int      g_binned_items;     /* items [0..g_binned_items) already have range/front */
static int      g_cover_admit;
static sgl_framebuffer  *g_partial_fb;
static sg_mt_tile_layout g_partial_layout;
static int      g_partial_tiles_x, g_partial_tiles_y;
static fb_usnap_entry g_usnap_cache[FB_USNAP_CACHE_SIZE];
static int      g_usnap_cache_n;

static inline int fb_ifloor(float x)
{
#if defined(__riscv) && defined(__riscv_flen) && __riscv_flen >= 32
    int i;
    __asm__("fcvt.w.s %0, %1, rdn" : "=r"(i) : "f"(x));
    return i;
#else
    int i = (int)x;
    return (x < (float)i) ? i - 1 : i;
#endif
}

static int fb_gltype_floats(int gltype)
{
    switch (gltype) {
    case 0x1406: /* GL_FLOAT */
    case 0x1404: /* GL_INT */
    case 0x8B56: /* GL_BOOL */       return 1;
    case 0x8B50: /* GL_FLOAT_VEC2 */
    case 0x8B53: /* GL_INT_VEC2 */
    case 0x8B57: /* GL_BOOL_VEC2 */  return 2;
    case 0x8B51: /* GL_FLOAT_VEC3 */
    case 0x8B54: /* GL_INT_VEC3 */
    case 0x8B58: /* GL_BOOL_VEC3 */  return 3;
    case 0x8B52: /* GL_FLOAT_VEC4 */
    case 0x8B55: /* GL_INT_VEC4 */
    case 0x8B59: /* GL_BOOL_VEC4 */
    case 0x8B5A: /* GL_FLOAT_MAT2 */ return 4;
    case 0x8B5B: /* GL_FLOAT_MAT3 */ return 9;
    case 0x8B5C: /* GL_FLOAT_MAT4 */ return 16;
    case 0x8B5E: /* GL_SAMPLER_2D */
    case 0x8B60: /* GL_SAMPLER_CUBE */ return 0;
    default:                         return -1;
    }
}

static int fb_prog_ustore_floats(const glsl_program *gp)
{
    int nuni = glsl_num_uniforms(gp);
    int total = 0;
    for (int i = 0; i < nuni; ++i) {
        int size = 0, gltype = 0;
        if (!glsl_get_uniform(gp, i, NULL, 0, &size, &gltype))
            return GLSL_USTORE_FLOATS;
        int comp = fb_gltype_floats(gltype);
        if (comp < 0) return GLSL_USTORE_FLOATS;
        total += comp * (size > 0 ? size : 1);
    }
    if (total > GLSL_USTORE_FLOATS) total = GLSL_USTORE_FLOATS;
    return total;
}

static __attribute__((noinline)) FB_NO_SLP const float *fb_snapshot_ustore(const glsl_program *gp, int *ok_out)
{
    *ok_out = 1;
    if (!gp) return NULL;
    fb_usnap_entry *ent = NULL;
    for (int i = 0; i < g_usnap_cache_n; ++i) {
        if (g_usnap_cache[i].gp == gp) { ent = &g_usnap_cache[i]; break; }
    }
    int nfloats;
    if (ent) {
        nfloats = ent->nfloats;
    } else {
        nfloats = fb_prog_ustore_floats(gp);
        if (g_usnap_cache_n < FB_USNAP_CACHE_SIZE) {
            ent = &g_usnap_cache[g_usnap_cache_n++];
            ent->gp = gp;
            ent->nfloats = nfloats;
            ent->last_snap = NULL;
        }
    }
    if (nfloats <= 0) return NULL;
    const float *cur = glsl_ustore(gp);
    size_t nbytes = (size_t)nfloats * sizeof(float);
    if (ent && ent->last_snap && memcmp(ent->last_snap, cur, nbytes) == 0)
        return ent->last_snap;
    int alloc_floats = (nfloats + 3) & ~3;
    if (alloc_floats > GLSL_USTORE_FLOATS) alloc_floats = GLSL_USTORE_FLOATS;
    float *snap = (float *)sg_frame_alloc((size_t)alloc_floats * sizeof(float));
    if (!snap) { *ok_out = 0; return NULL; }
    memcpy(snap, cur, nbytes);
    if (ent) ent->last_snap = snap;
    return snap;
}

static void *fb_grow(void *old, int *cap, int count, int extra, size_t elem)
{
    if (extra > INT_MAX - count) return NULL;
    const int need = count + extra;
    if (need <= *cap) return old;
    int nc = *cap ? *cap : 256;
    while (nc < need) {
        if (nc > INT_MAX / 2) { nc = need; break; }
        nc *= 2;
    }
    if ((size_t)nc > (SIZE_MAX - 15u) / elem) return NULL;
    void *p = sg_frame_alloc_array((size_t)nc, elem);
    if (!p) return NULL;
    if (count) memcpy(p, old, (size_t)count * elem);
    *cap = nc;
    return p;
}

static void fb_record_reset(void)
{
    /* Arena memory is reclaimed at present; drop stale pointers/caps so the next
     * frame re-allocates fresh after sg_frame_reset(). */
    g_cmds = 0; g_ncmd = 0; g_capcmd = 0;
    g_items = 0; g_nitem = 0; g_capitem = 0;
    g_tile_done = 0; g_binned_items = 0; g_cover_admit = 0;
    g_partial_fb = 0; g_partial_tiles_x = 0; g_partial_tiles_y = 0;
    g_usnap_cache_n = 0;
}

static void fb_maybe_kick(void);   /* overlapped partial flush, see sg_framebin_wait */

/* Reserve both arrays without publishing any part of the command. */
static __attribute__((noinline)) int fb_reserve_slow(int nitems)
{
    fb_cmd *cmds = fb_grow(g_cmds, &g_capcmd, g_ncmd, 1, sizeof(*cmds));
    if (!cmds) return 0;
    g_cmds = cmds;
    fb_item *items = fb_grow(g_items, &g_capitem, g_nitem, nitems, sizeof(*items));
    if (!items) return 0;
    g_items = items;
    return 1;
}

static inline int fb_reserve(int nitems)
{
    if (__builtin_expect(g_ncmd < g_capcmd && nitems <= g_capitem - g_nitem, 1))
        return 1;
    return fb_reserve_slow(nitems);
}

static __attribute__((noinline)) FB_NO_SLP int fb_record_items_strip_fan(
        fb_item *dst, int ci, GLenum mode, GLsizei count)
{
    int nprim = 0;
    if (mode == GL_TRIANGLE_STRIP) {
        for (GLsizei i = 0; i + 2 < count; ++i) {
            fb_item *it = &dst[nprim++];
            it->tx0 = 0; it->ty0 = 0; it->tx1 = -1; it->ty1 = 0;
            it->cmd = ci;
            if (i & 1) { it->a = i + 1; it->b = i; it->c = i + 2; }
            else       { it->a = i; it->b = i + 1; it->c = i + 2; }
            it->setup_state = 0; it->front = 0; it->setup = 0;
        }
    } else if (mode == GL_TRIANGLE_FAN) {
        for (GLsizei i = 1; i + 1 < count; ++i) {
            fb_item *it = &dst[nprim++];
            it->tx0 = 0; it->ty0 = 0; it->tx1 = -1; it->ty1 = 0;
            it->cmd = ci;
            it->a = 0; it->b = i; it->c = i + 1;
            it->setup_state = 0; it->front = 0; it->setup = 0;
        }
    }
    return nprim;
}

static __attribute__((noinline)) FB_NO_SLP void fb_init_cmd(
        fb_cmd *c, const sg_draw_packet *draw, const sgl_pvert *pv, const float *snap)
{
    c->is_clear  = 0;
    c->fb        = (sgl_framebuffer *)draw->fb;
    c->pv        = pv;
    c->nvary     = draw->nvary;
    c->front_ccw = draw->front_ccw;
    c->cull_face = draw->cull_face;
    c->cull_mode = draw->cull_mode;
    c->state     = draw->state;
    c->fc        = *(const sg_frag_ctx *)draw->frag_ctx;   /* value copy */
    if (snap) c->fc.ustore = snap;
    if (!c->state.skip_derivatives && c->fc.gp) {
        const float *us = c->fc.ustore ? c->fc.ustore : glsl_ustore(c->fc.gp);
        int cm = (c->fb && c->fb->color) ? c->state.color_mask : 0;
        c->state.derivative_mask = glsl_fs_draw_derivative_mask(c->fc.gp, c->fc.samplers, us, cm);
        if (c->state.derivative_mask == 0)
            c->state.skip_derivatives = 1;
    }
    c->fs_scalar = draw->fs_scalar;
    c->fs_simt   = draw->fs_simt;
}

FB_NO_SLP int sg_framebin_record_draw(const sg_draw_packet *draw, GLenum mode, GLsizei count,
                            const sgl_pvert *pv, glsl_program *gp)
{
    if (count < 3) return 1;
    int maxprim = mode == GL_TRIANGLES ? count / 3 :
                  mode == GL_TRIANGLE_STRIP || mode == GL_TRIANGLE_FAN ? count - 2 : 0;
    if (!maxprim) return 1;
    if (__builtin_expect(g_tile_done != NULL && (sgl_framebuffer *)draw->fb != g_partial_fb, 0))
        sg_framebin_flush();
    if (__builtin_expect(!fb_reserve(maxprim), 0)) return 0;

    int snap_ok = 1;
    const float *snap = fb_snapshot_ustore(gp, &snap_ok);
    if (__builtin_expect(!snap_ok, 0)) return 0;

    int ci = g_ncmd++;
    fb_init_cmd(&g_cmds[ci], draw, pv, snap);

    /* Populate g_items directly (eliminates temp sg_prim_desc alloc + copy). */
    fb_item *dst = &g_items[g_nitem];
    int nprim;
    if (__builtin_expect(mode == GL_TRIANGLES, 1)) {
        nprim = 0;
        for (GLsizei i = 0; i + 2 < count; i += 3) {
            fb_item *it = &dst[nprim++];
            it->tx0 = 0; it->ty0 = 0; it->tx1 = -1; it->ty1 = 0;
            it->cmd = ci;
            it->a = i; it->b = i + 1; it->c = i + 2;
            it->setup_state = 0; it->front = 0; it->setup = 0;
        }
    } else {
        nprim = fb_record_items_strip_fan(dst, ci, mode, count);
    }
    g_nitem += nprim;
    fb_maybe_kick();
    return 1;
}

int sg_framebin_record_clear(sgl_framebuffer *fb, const sg_clear_state *clear)
{
    if (g_tile_done && fb != g_partial_fb)
        sg_framebin_flush();
    if (!fb_reserve(1)) return 0;
    int ci = g_ncmd++;
    fb_cmd *c = &g_cmds[ci];
    c->is_clear      = 1;
    c->fb            = fb;
    c->clear = *clear;
    fb_item *it = &g_items[g_nitem++];
    it->cmd = ci;
    it->a = -1;   /* clear marker; range is set from its snapshot at flush */
    return 1;
}

/* ---- flush: bin once, drain across harts ---- */

typedef struct {
    const fb_cmd  *cmds;
    fb_item       *items;
    const int     *offsets;     /* [ntiles+1] */
    const int     *refs;        /* item indices, submission order within a tile */
    const int     *active;      /* compact active-tile list */
    int            active_count;
    int            tiles_x, tiles_y, fbw, fbh;
    sg_mt_tile_layout layout;
    int worker_cache, worker_cache_min_refs, cross_rows, lazy_setup, reuse_state, stile_ok, ztile_ok;
} fb_job;

typedef struct {
    const fb_job *job;
    alignas(64) volatile int tile_next;
#if defined(SGL_TILE_TRACE)
    struct fb_tile_trace *trace;
#endif
} fb_sched_ctx;

#if defined(SGL_TILE_TRACE)
/* Diagnostic ELF only. rdtime uses the common platform timebase on all harts. */
typedef struct {
    alignas(64) uint64_t entered, finished, last_end, last_cost;
    int last_tile, tiles;
} fb_trace_hart;
typedef struct fb_tile_trace {
    fb_trace_hart harts[SGL_MT_MAXHARTS];
} fb_tile_trace;

static inline uint64_t fb_trace_stamp(void)
{
    uint64_t stamp;
    __asm__ volatile("rdtime %0" : "=r"(stamp) :: "memory");
    return stamp;
}
#endif

#define FB_SETUP_SLOTS 256
typedef struct {
    alignas(SG_RVV_ALIGN) unsigned keys[FB_SETUP_SLOTS];
    sgl_tri_setup setup[FB_SETUP_SLOTS];
    unsigned long hits, misses;
} fb_setup_cache;
/* The scheduler gives each concurrent worker a unique slot. */
static fb_setup_cache worker_setup_cache[SGL_MT_MAXHARTS];

static void fb_clear_rect(const fb_cmd *c, int x0, int y0, int x1, int y1)
{
    sg_clear_rect(c->fb, &c->clear, x0, y0, x1, y1);
}

static void fb_tile_emit(const fb_job *j, int tile, int worker, fb_setup_cache *cache)
{
    int tx = tile % j->tiles_x, ty = tile / j->tiles_x;
    int cx0 = tx * j->layout.w, cy0 = ty * j->layout.h;
    int cx1 = cx0 + j->layout.w, cy1 = cy0 + j->layout.h;
    if (cx1 > j->fbw) cx1 = j->fbw;
    if (cy1 > j->fbh) cy1 = j->fbh;
    int begin = j->offsets[tile], end = j->offsets[tile + 1];
    int active_cmd=-1;
    int state_cmd=-1;
    int rows_active = 0;
    int cmd_stencil_cached = 0, cmd_stile_front = 2, cmd_stile_back = 2;
    int cmd_ztile_cached = 0, cmd_ztile_valid = 0;
    float cmd_tzmin = 0.f, cmd_tzmax = 1.f;
    int cmd_tb_need = 0;
    int tb_loaded = 0;
    sgl_drawstate st;
    sgl_framebuffer *tile_fb = (begin < end) ? j->cmds[j->items[j->refs[begin]].cmd].fb : NULL;
    const int nrefs = end - begin;
    const int first_clear = (nrefs > 0 && j->cmds[j->items[j->refs[begin]].cmd].is_clear);
    const int use_tb = (tile_fb != NULL && sgl_tilebuf_enabled &&
                        (cx1 - cx0) <= 64 && (cy1 - cy0) <= 16 &&
                        (nrefs >= 6 || (first_clear && nrefs >= 2)));
    if (use_tb) sgl_tilebuf_begin(tile_fb, worker, cx0, cy0, cx1, cy1);
    if (tile_fb) sgl_subhi_tile_begin(tile_fb, cx0, cy0, cx1, cy1);
    for (int r = begin; r < end; ++r) {
        fb_item *it = &j->items[j->refs[r]];
        const fb_cmd  *c  = &j->cmds[it->cmd];
        if (c->is_clear) {
            if (rows_active) { sgl_raster_rows_end(); rows_active = 0; }
            active_cmd = it->cmd;
            state_cmd = -1;
            if (use_tb) {
                sgl_tilebuf_clear(c->clear.mask,
                                  c->clear.x0, c->clear.y0, c->clear.x1, c->clear.y1,
                                  c->clear.color, c->clear.color_write,
                                  c->clear.depth, c->clear.stencil, c->clear.stencil_write);
                if (c->clear.x0 < cx1 && c->clear.x1 > cx0 &&
                    c->clear.y0 < cy1 && c->clear.y1 > cy0) {
                    if (c->clear.mask & GL_COLOR_BUFFER_BIT)   tb_loaded |= 1;
                    if (c->clear.mask & GL_DEPTH_BUFFER_BIT)   tb_loaded |= 2;
                    if (c->clear.mask & GL_STENCIL_BUFFER_BIT) tb_loaded |= 4;
                }
            } else {
                fb_clear_rect(c, cx0, cy0, cx1, cy1);
                sgl_subhi_on_clear(c->fb, c->clear.mask,
                                   c->clear.x0, c->clear.y0, c->clear.x1, c->clear.y1,
                                   c->clear.depth, c->clear.stencil, c->clear.stencil_write);
            }
            continue;
        }
        /* A tile's references preserve draw order. Hoist draw-invariant state
         * and tile-level early-outs once per contiguous cmd run. */
        if (!j->reuse_state || state_cmd != it->cmd) {
            st = c->state;
            state_cmd = it->cmd;
            st.clip_x0 = cx0; st.clip_y0 = cy0; st.clip_x1 = cx1; st.clip_y1 = cy1;
            cmd_tb_need = (c->state.color_mask ? 1 : 0) |
                          ((c->state.depth_test || c->state.depth_bounds_on) ? 2 : 0) |
                          (c->state.stencil_test ? 4 : 0);
            cmd_stencil_cached = 0;
            cmd_stile_front = 2;
            cmd_stile_back = 2;
            if (j->stile_ok && sgl_stencil_tiles_enabled && c->state.stencil_test &&
                c->fb->stencil && c->fb->stencil_tiles) {
                const sgl_stencil_face *sff = &c->state.stencil_front;
                const sgl_stencil_face *sfb = &c->state.stencil_back;
                int ro_f = !sff->write_mask || (sff->sfail == SGL_STENCIL_KEEP &&
                    sff->zfail == SGL_STENCIL_KEEP && sff->zpass == SGL_STENCIL_KEEP);
                int ro_b = !sfb->write_mask || (sfb->sfail == SGL_STENCIL_KEEP &&
                    sfb->zfail == SGL_STENCIL_KEEP && sfb->zpass == SGL_STENCIL_KEEP);
                if (ro_f && ro_b) {
                    cmd_stile_front = (sff->func == SGL_DEPTH_ALWAYS)
                        ? 1 : sgl_stile_check_tile(c->fb, tx, ty, sff);
                    if (sff->func == sfb->func && sff->ref == sfb->ref &&
                        sff->read_mask == sfb->read_mask) {
                        cmd_stile_back = cmd_stile_front;
                    } else {
                        cmd_stile_back = (sfb->func == SGL_DEPTH_ALWAYS)
                            ? 1 : sgl_stile_check_tile(c->fb, tx, ty, sfb);
                    }
                    cmd_stencil_cached = 1;
                    if (cmd_stile_front == 0 && cmd_stile_back == 0) {
                        while (r + 1 < end && j->items[j->refs[r + 1]].cmd == it->cmd) ++r;
                        continue;
                    }
                }
            }
            cmd_ztile_cached = 0;
            cmd_ztile_valid = 0;
            if (j->ztile_ok && sgl_depth_tiles_enabled && c->fb->depth &&
                c->fb->depth_tiles && !c->state.depth_write) {
                cmd_ztile_valid = sgl_ztile_get_tile(c->fb, tx, ty, &cmd_tzmin, &cmd_tzmax);
                cmd_ztile_cached = 1;
                if (cmd_ztile_valid && c->state.depth_bounds_on &&
                    (cmd_tzmax < c->state.depth_bounds_min || cmd_tzmin > c->state.depth_bounds_max)) {
                    while (r + 1 < end && j->items[j->refs[r + 1]].cmd == it->cmd) ++r;
                    continue;
                }
            }
        }
        if (j->cross_rows && active_cmd != it->cmd) {
            if (rows_active) { sgl_raster_rows_end(); rows_active = 0; }
            active_cmd = it->cmd;
            if (c->fs_simt && (c->state.color_mask || c->state.has_discard)) {
                sgl_raster_rows_begin(c->fb, c->nvary, &c->state,
                    c->fs_simt, (void *)&c->fc, cx0, cy0, cx1 - cx0, cy1 - cy0);
                rows_active = 1;
            }
        }
        const sgl_pvert *a = &c->pv[it->a], *b = &c->pv[it->b], *cc = &c->pv[it->c];
        /* Only visible primitives were scattered into the bins. Reuse their
         * facing for two-sided stencil instead of recomputing/culling per tile. */
        int front = it->front;
        if (!sgl_framebin_facing_cache) {
            float area = (b->x - a->x) * (cc->y - a->y) - (b->y - a->y) * (cc->x - a->x);
            front = c->front_ccw ? (area < 0.f) : (area > 0.f);
            if (c->cull_face) {
                int cull = c->cull_mode == GL_FRONT_AND_BACK ? 1 :
                           c->cull_mode == GL_BACK ? !front : front;
                if (cull) continue;
            }
        }
        /* O(1) per-tile stencil early reject: skip fully-shadowed tiles before
         * triangle setup or raster dispatch (only when sfail cannot mutate stencil). */
        int stile_res = 2;
        if (cmd_stencil_cached) {
            stile_res = front ? cmd_stile_front : cmd_stile_back;
            if (stile_res == 0) continue;
        } else if (j->stile_ok && sgl_stencil_tiles_enabled && c->state.stencil_test &&
            c->fb->stencil && c->fb->stencil_tiles) {
            const sgl_stencil_face *sf = front ? &c->state.stencil_front : &c->state.stencil_back;
            if (sf->func == SGL_DEPTH_ALWAYS) {
                stile_res = 1;
            } else {
                stile_res = sgl_stile_check_tile(c->fb, tx, ty, sf);
                if (stile_res == 0 && (!sf->write_mask || sf->sfail == SGL_STENCIL_KEEP))
                    continue;
            }
        }
        /* O(1) per-tile depth [zmin, zmax] early reject:
         *  - GL_EXT_depth_bounds_test: tile outside [db_min, db_max] -> skip
         *  - LESS/LEQUAL/EQUAL (when !poly_off_on): all-fail (EQUAL lights, depth
         *    prepass, shadow volumes) and no-op all-pass (Z-fail shadow volumes in
         *    front of the scene) -> skip before triangle setup or raster dispatch. */
        if (j->ztile_ok && sgl_depth_tiles_enabled && c->fb->depth && c->fb->depth_tiles) {
            const int stest = c->state.stencil_test && c->fb->stencil;
            const sgl_stencil_face *sf = front ? &c->state.stencil_front : &c->state.stencil_back;
            const int sfail_noop = !stest || !sf->write_mask ||
                                   sf->sfail == SGL_STENCIL_KEEP ||
                                   sf->func == SGL_DEPTH_ALWAYS || stile_res == 1;
            const int zfail_skip = sfail_noop && (!stest || !sf->write_mask || sf->zfail == SGL_STENCIL_KEEP);
            const int cmask = c->fb->color ? c->state.color_mask : 0;
            const int zpass_skip = !cmask && !c->state.depth_write && sfail_noop &&
                                   (!stest || !sf->write_mask || sf->zpass == SGL_STENCIL_KEEP);
            const int check_z = c->state.depth_test && !c->state.poly_off_on &&
                                c->state.depth_func != SGL_DEPTH_ALWAYS &&
                                (zfail_skip || zpass_skip);
            if (c->state.depth_bounds_on || check_z) {
                float tzmin, tzmax;
                int zvalid;
                if (cmd_ztile_cached) {
                    zvalid = cmd_ztile_valid;
                    tzmin = cmd_tzmin;
                    tzmax = cmd_tzmax;
                } else {
                    zvalid = sgl_ztile_get_tile(c->fb, tx, ty, &tzmin, &tzmax);
                }
                if (zvalid) {
                    if (c->state.depth_bounds_on &&
                        (tzmax < c->state.depth_bounds_min || tzmin > c->state.depth_bounds_max))
                        continue;
                    if (check_z) {
                        float tri_zmin = a->z < b->z ? a->z : b->z;
                        if (cc->z < tri_zmin) tri_zmin = cc->z;
                        float tri_zmax = a->z > b->z ? a->z : b->z;
                        if (cc->z > tri_zmax) tri_zmax = cc->z;
                        int zres = sgl_ztile_classify_tri(c->state.depth_func,
                                                          tri_zmin, tri_zmax,
                                                          tzmin, tzmax, sgl_depth_plane_stable);
                        if ((zres == 0 && zfail_skip) || (zres == 1 && zpass_skip))
                            continue;
                    }
                }
            }
        }
        st.stencil_frontface = front;
        const sgl_tri_setup *setup=it->setup;
        if(setup && j->lazy_setup) {
            unsigned state=__atomic_load_n(&it->setup_state,__ATOMIC_ACQUIRE);
            if(state!=2) {
                unsigned empty=0;
                if(state==0 && __atomic_compare_exchange_n(&it->setup_state,&empty,1,0,
                        __ATOMIC_ACQ_REL,__ATOMIC_ACQUIRE)) {
                    int ok=sgl_tri_setup_init((sgl_tri_setup *)setup,a,b,cc,c->nvary,&c->state);
                    __atomic_store_n(&it->setup_state,ok?2u:3u,__ATOMIC_RELEASE);
                    if(!ok)setup=0;
                } else setup=0; /* never wait on another tile worker */
            }
        }
        if(!setup && cache && c->fs_simt) {
            int refs=(it->tx1-it->tx0+1)*(it->ty1-it->ty0+1);
            if(refs>=j->worker_cache_min_refs && refs>1) {
                unsigned key=(unsigned)j->refs[r]+1;
                unsigned slot=(key*2654435761u)>>(32-8);
                if(cache->keys[slot]==key) {
                    ++cache->hits;setup=&cache->setup[slot];
                } else {
                    ++cache->misses;
                    if(sgl_tri_setup_init(&cache->setup[slot],a,b,cc,c->nvary,&c->state)) {
                        cache->keys[slot]=key;setup=&cache->setup[slot];
                    } else cache->keys[slot]=0;
                }
            }
        }
        if (use_tb && (cmd_tb_need & ~tb_loaded) != 0) {
            sgl_tilebuf_prepare(&c->state);
            tb_loaded |= cmd_tb_need;
        }
        if(setup)
            sgl_raster_tri_prepared(c->fb,setup,c->nvary,&st,c->fs_scalar,c->fs_simt,(void *)&c->fc);
        else
            sgl_raster_tri_prog(c->fb, a, b, cc, c->nvary, &st,
                                c->fs_scalar, c->fs_simt, (void *)&c->fc);
    }
    if (rows_active) sgl_raster_rows_end();
    sgl_subhi_tile_end();
    if (use_tb) sgl_tilebuf_end();
}

static void fb_work(void *vctx, int worker, int nworkers)
{
    /* Hart-scaling A/B (BAREMETAL_TILE_AB=3): odd frames use only the first
     * half of the harts; the rest return at once (the join still counts them).
     * Same tiles, same per-tile order, so the output is identical. */
    {
        extern int sgl_mt_tile_ab, sgl_mt_tile_ab_phase;
        if (sgl_mt_tile_ab == 3 && (sgl_mt_tile_ab_phase & 1) && nworkers > 1 &&
            worker >= (nworkers + 1) / 2)
            return;
    }
    fb_sched_ctx *sc = (fb_sched_ctx *)vctx;
    const fb_job *j = sc->job;
    fb_setup_cache *cache = j->worker_cache && worker >= 0 && worker < SGL_MT_MAXHARTS
        ? &worker_setup_cache[worker] : NULL;
    if(cache) {
        memset(cache->keys,0,sizeof cache->keys);
        cache->hits=cache->misses=0;
    }
#if defined(SGL_TILE_TRACE)
    fb_trace_hart *trace = sc->trace ? &sc->trace->harts[worker] : NULL;
    if (trace) trace->entered = fb_trace_stamp();
#endif
    uint64_t busy0 = sgl_prof_now();
    int mytiles = 0;
    int grab = sgl_framebin_grab > 0 ? sgl_framebin_grab : 1;
    /* RELAXED claims are sufficient: tiles are disjoint and each tile retains
     * submission order. Small claims let idle workers take remaining work. */
    for (;;) {
        int base = __atomic_fetch_add(&sc->tile_next, grab, __ATOMIC_RELAXED);
        if (base >= j->active_count) break;
        int end = base + grab; if (end > j->active_count) end = j->active_count;
        for (int t = base; t < end; ++t) {
#if defined(SGL_TILE_TRACE)
            uint64_t tile_start = trace ? fb_trace_stamp() : 0;
#endif
            { SG_NSZ_SCOPE(fb_tile); fb_tile_emit(j, j->active[t], worker, cache); }
#if defined(SGL_TILE_TRACE)
            if (trace) {
                trace->last_end = fb_trace_stamp();
                trace->last_cost = trace->last_end - tile_start;
                trace->last_tile = j->active[t];
            }
#endif
            ++mytiles;
        }
    }
#if defined(SGL_TILE_TRACE)
    if (trace) {
        trace->finished = fb_trace_stamp();
        trace->tiles = mytiles;
    }
#endif
    if(cache) {
        __atomic_fetch_add(&sgl_setup_cache_hits,cache->hits,__ATOMIC_RELAXED);
        __atomic_fetch_add(&sgl_setup_cache_misses,cache->misses,__ATOMIC_RELAXED);
    }
    if (sgl_prof_enabled && worker >= 0 && worker < SGL_PROF_MAXHARTS) {
        sgl_prof_hart_busy[worker] += sgl_prof_now() - busy0;
        sgl_prof_hart_tiles[worker] += (uint64_t)mytiles;
    }
}

/* Fallback when commands span multiple framebuffers (e.g. mid-frame FBO use):
 * replay items in submission order on the main hart, full-screen (no tile clip),
 * which is exactly immediate mode. Correct, just not parallel. */
static void fb_replay_inorder(void)
{
    for (int i = 0; i < g_nitem; ++i) {
        const fb_item *it = &g_items[i];
        const fb_cmd  *c  = &g_cmds[it->cmd];
        if (c->is_clear) { fb_clear_rect(c, 0, 0, c->fb ? c->fb->w : 0, c->fb ? c->fb->h : 0); continue; }
        const sgl_pvert *a = &c->pv[it->a], *b = &c->pv[it->b], *cc = &c->pv[it->c];
        float area = (b->x - a->x) * (cc->y - a->y) - (b->y - a->y) * (cc->x - a->x);
        int front = c->front_ccw ? (area < 0.f) : (area > 0.f);
        if (c->cull_face) { int cull = (c->cull_mode == GL_FRONT_AND_BACK) ? 1 : (c->cull_mode == GL_BACK) ? !front : front; if (cull) continue; }
        sgl_drawstate st = c->state;
        st.stencil_frontface = front;
        st.clip_x0 = st.clip_y0 = st.clip_x1 = st.clip_y1 = 0;  /* no tile clip */
        sgl_raster_tri_prog(c->fb, a, b, cc, c->nvary, &st, c->fs_scalar, c->fs_simt, (void *)&c->fc);
    }
}

/* Zero-allocation fallback when frame-arena allocation fails after a partial
 * flush has already executed some tiles: replay only unexecuted items per tile
 * in [rtx0..rtx1] x [rty0..rty1] so no tile is ever replayed twice. */
static void fb_replay_tiles_noalloc(sgl_framebuffer *fb, sg_mt_tile_layout layout,
                                    int tiles_x, int rtx0, int rty0, int rtx1, int rty1)
{
    int fbw = fb->w, fbh = fb->h;
    for (int ty = rty0; ty <= rty1; ++ty) {
        int cy0 = ty * layout.h;
        int cy1 = cy0 + layout.h;
        if (cy1 > fbh) cy1 = fbh;
        for (int tx = rtx0; tx <= rtx1; ++tx) {
            int cx0 = tx * layout.w;
            int cx1 = cx0 + layout.w;
            if (cx1 > fbw) cx1 = fbw;
            int t = ty * tiles_x + tx;
            int start = g_tile_done ? g_tile_done[t] : 0;
            for (int i = start; i < g_nitem; ++i) {
                const fb_item *it = &g_items[i];
                if (it->tx0 > it->tx1) continue;
                if (tx < it->tx0 || tx > it->tx1 ||
                    ty < it->ty0 || ty > it->ty1) continue;
                const fb_cmd *c = &g_cmds[it->cmd];
                if (c->is_clear) { fb_clear_rect(c, cx0, cy0, cx1, cy1); continue; }
                const sgl_pvert *a = &c->pv[it->a], *b = &c->pv[it->b], *cc = &c->pv[it->c];
                sgl_drawstate st = c->state;
                st.clip_x0 = cx0; st.clip_y0 = cy0; st.clip_x1 = cx1; st.clip_y1 = cy1;
                st.stencil_frontface = it->front;
                sgl_raster_tri_prog(c->fb, a, b, cc, c->nvary, &st,
                                    c->fs_scalar, c->fs_simt, (void *)&c->fc);
            }
            if (g_tile_done) g_tile_done[t] = g_nitem;
        }
    }
}

static void fb_mark_tiles_done(int tiles_x, int rtx0, int rty0, int rtx1, int rty1)
{
    if (!g_tile_done) return;
    for (int ty = rty0; ty <= rty1; ++ty)
        for (int tx = rtx0; tx <= rtx1; ++tx)
            g_tile_done[ty * tiles_x + tx] = g_nitem;
}

int sg_framebin_has_tex(const sgl_tex *tex)
{
    if (!tex || g_nitem <= 0) return 0;
    for (int i = 0; i < g_ncmd; ++i) {
        const fb_cmd *c = &g_cmds[i];
        if (c->is_clear) continue;
        for (int u = 0; u < GLSL_MAX_SAMPLERS; ++u)
            if (c->fc.samplers[u] == tex) return 1;
    }
    return 0;
}

void sg_framebin_barrier(void)
{
    sg_framebin_flush();
}

/* ---- overlapped (asynchronous) partial flushes ------------------------------
 * While the main hart records draws (draw prep, vertex shading, clipping: ~10%
 * of wall time at 8 harts) the worker harts used to sit idle until the next
 * synchronous flush. Once sgl_framebin_async_items triangles are recorded and
 * no batch is in flight, the recorded part is binned and handed to the worker
 * harts (sg_mt_sched_kick) while the main hart keeps recording into fresh
 * arrays. The in-flight batch owns its cmd/item arrays (frame-arena memory, not
 * reclaimed until present). Every flush/barrier joins it first, so each tile
 * still replays all its refs in submission order: pixel-identical output.
 * BAREMETAL_TILE_AB=7 alternates async on/off per frame. */
/* OFF: measured 4% SLOWER at VLEN 128 / 8 harts (TILE_AB=7, 198 frame pairs,
 * IQR 0.952-0.970). The kicked batch finishes almost at once (fb_wait ~1 us),
 * the main hart takes no tiles in it, and while it is in flight the vertex and
 * clip stages fall back to one hart. Kept switchable and bit-exact for other
 * workloads (framebin_validate -DFBV_ASYNC_ITEMS=8 passes). */
int sgl_framebin_async = 0;
int sgl_framebin_async_items = 4096;
static volatile int g_fb_async_busy;

void sg_framebin_wait(void)
{
    if (!g_fb_async_busy) return;
    SG_NSZ_SCOPE(fb_wait);
    sg_mt_sched_wait();
    g_fb_async_busy = 0;
}

#if FB_RVV
/* Compact 1-pointer batch descriptor for RVV e32m2 triangle binning (avoids
 * pushing 16 stack arguments on every 8/16-triangle batch; 0 vector spills). */
typedef struct {
    alignas(SG_RVV_ALIGN) float   ax[SGL_SIMT_LANES], ay[SGL_SIMT_LANES];
    alignas(SG_RVV_ALIGN) float   bx[SGL_SIMT_LANES], by[SGL_SIMT_LANES];
    alignas(SG_RVV_ALIGN) float   cx[SGL_SIMT_LANES], cy[SGL_SIMT_LANES];
    alignas(SG_RVV_ALIGN) int32_t tx0[SGL_SIMT_LANES], ty0[SGL_SIMT_LANES];
    alignas(SG_RVV_ALIGN) int32_t tx1[SGL_SIMT_LANES], ty1[SGL_SIMT_LANES];
    float    cl_x0_f, cl_y0_f, cl_x1_f, cl_y1_f, cl_x1p1_f, cl_y1p1_f;
    int      cull_face, front_ccw, tw_shift, th_shift, max_tx, max_ty;
    GLenum   cull_mode;
    uint64_t front_bits;
} fb_bin_batch_io;

/* RVV e32m2 batched triangle setup + backface cull + bbox clip + tile shift.
 * Peak live vector registers: <= 4 m2 groups (0 spills). Instantiated once
 * with __riscv_vsetvlmax_e32m2() (QEMU vl_eq_vlmax=true inline AVX2 gvec)
 * and once for < vlmax tails. Returns bitmask of surviving lanes in [0..vl). */
static __attribute__((always_inline)) inline uint64_t fb_bin_tri_batch_core(
        fb_bin_batch_io *bio, size_t vl)
{
    vfloat32m2_t ax = __riscv_vle32_v_f32m2(bio->ax, vl);
    vfloat32m2_t bx = __riscv_vle32_v_f32m2(bio->bx, vl);
    vfloat32m2_t dbx = __riscv_vfsub_vv_f32m2(bx, ax, vl);
    vfloat32m2_t ay = __riscv_vle32_v_f32m2(bio->ay, vl);
    vfloat32m2_t cy = __riscv_vle32_v_f32m2(bio->cy, vl);
    vfloat32m2_t area = __riscv_vfmul_vv_f32m2(dbx, __riscv_vfsub_vv_f32m2(cy, ay, vl), vl);
    vfloat32m2_t by = __riscv_vle32_v_f32m2(bio->by, vl);
    vfloat32m2_t cx = __riscv_vle32_v_f32m2(bio->cx, vl);
    area = __riscv_vfnmsac_vv_f32m2(area, __riscv_vfsub_vv_f32m2(by, ay, vl),
                                    __riscv_vfsub_vv_f32m2(cx, ax, vl), vl);

    vbool16_t nz = __riscv_vmfne_vf_f32m2_b16(area, 0.f, vl);
    vbool16_t front_m = bio->front_ccw ? __riscv_vmflt_vf_f32m2_b16(area, 0.f, vl)
                                       : __riscv_vmfgt_vf_f32m2_b16(area, 0.f, vl);
    vbool16_t keep = nz;
    if (bio->cull_face) {
        if (bio->cull_mode == GL_FRONT_AND_BACK) keep = __riscv_vmclr_m_b16(vl);
        else if (bio->cull_mode == GL_BACK)      keep = __riscv_vmand_mm_b16(nz, front_m, vl);
        else                                     keep = __riscv_vmandn_mm_b16(nz, front_m, vl);
    }
    const uint64_t vl_mask = (vl == 64) ? ~0ULL : ((1ULL << vl) - 1ULL);
    uint64_t keep_bits = 0ULL;
    __riscv_vsm_v_b16((uint8_t *)&keep_bits, keep, vl);
    keep_bits &= vl_mask;
    if (!keep_bits) return 0ULL;

    uint64_t front_bits = 0ULL;
    __riscv_vsm_v_b16((uint8_t *)&front_bits, front_m, vl);
    bio->front_bits = front_bits & vl_mask;

    /* X bbox -> clip -> exact floor (cl_x0 >= 0 => clamped values >= 0 => rtz == floor). */
    vfloat32m2_t minxf = __riscv_vfmin_vv_f32m2(__riscv_vfmin_vv_f32m2(ax, bx, vl), cx, vl);
    vfloat32m2_t maxxf = __riscv_vfmax_vv_f32m2(__riscv_vfmax_vv_f32m2(ax, bx, vl), cx, vl);
    keep = __riscv_vmand_mm_b16(keep,
               __riscv_vmand_mm_b16(__riscv_vmfge_vf_f32m2_b16(maxxf, bio->cl_x0_f, vl),
                                    __riscv_vmflt_vf_f32m2_b16(minxf, bio->cl_x1p1_f, vl), vl), vl);
    vint32m2_t vminx = __riscv_vfcvt_rtz_x_f_v_i32m2(__riscv_vfmax_vf_f32m2(minxf, bio->cl_x0_f, vl), vl);
    vint32m2_t vmaxx = __riscv_vfcvt_rtz_x_f_v_i32m2(__riscv_vfmin_vf_f32m2(maxxf, bio->cl_x1_f, vl), vl);
    vint32m2_t vtx0 = __riscv_vsra_vx_i32m2(vminx, (size_t)bio->tw_shift, vl);
    vint32m2_t vtx1 = __riscv_vmin_vx_i32m2(__riscv_vsra_vx_i32m2(vmaxx, (size_t)bio->tw_shift, vl), bio->max_tx, vl);
    __riscv_vse32_v_i32m2(bio->tx0, vtx0, vl);
    __riscv_vse32_v_i32m2(bio->tx1, vtx1, vl);

    /* Y bbox -> clip -> exact floor -> tile row range. */
    vfloat32m2_t minyf = __riscv_vfmin_vv_f32m2(__riscv_vfmin_vv_f32m2(ay, by, vl), cy, vl);
    vfloat32m2_t maxyf = __riscv_vfmax_vv_f32m2(__riscv_vfmax_vv_f32m2(ay, by, vl), cy, vl);
    keep = __riscv_vmand_mm_b16(keep,
               __riscv_vmand_mm_b16(__riscv_vmfge_vf_f32m2_b16(maxyf, bio->cl_y0_f, vl),
                                    __riscv_vmflt_vf_f32m2_b16(minyf, bio->cl_y1p1_f, vl), vl), vl);
    vint32m2_t vminy = __riscv_vfcvt_rtz_x_f_v_i32m2(__riscv_vfmax_vf_f32m2(minyf, bio->cl_y0_f, vl), vl);
    vint32m2_t vmaxy = __riscv_vfcvt_rtz_x_f_v_i32m2(__riscv_vfmin_vf_f32m2(maxyf, bio->cl_y1_f, vl), vl);
    vint32m2_t vty0 = __riscv_vsra_vx_i32m2(vminy, (size_t)bio->th_shift, vl);
    vint32m2_t vty1 = __riscv_vmin_vx_i32m2(__riscv_vsra_vx_i32m2(vmaxy, (size_t)bio->th_shift, vl), bio->max_ty, vl);
    __riscv_vse32_v_i32m2(bio->ty0, vty0, vl);
    __riscv_vse32_v_i32m2(bio->ty1, vty1, vl);

    keep_bits = 0ULL;
    __riscv_vsm_v_b16((uint8_t *)&keep_bits, keep, vl);
    return keep_bits & vl_mask;
}

static __attribute__((noinline)) uint64_t fb_bin_tri_batch_vlmax(fb_bin_batch_io *bio)
{
    return fb_bin_tri_batch_core(bio, FB_VLMAX_E32M2);
}

static __attribute__((noinline)) uint64_t fb_bin_tri_batch_tail(fb_bin_batch_io *bio, size_t vl)
{
    return fb_bin_tri_batch_core(bio, vl);
}
#endif

static __attribute__((noinline)) void fb_bin_items_pass(
        fb_item *items, const fb_cmd *cmds, int start, int end,
        int fbw, int fbh, int tiles_x, int tiles_y, int tile_w, int tile_h,
        int fused_full, int *counts, uint32_t *tile_cost, int *cover_admit_io)
{
    const int tw_pow2 = (tile_w & (tile_w - 1)) == 0;
    const int th_pow2 = (tile_h & (tile_h - 1)) == 0;
    const int tw_shift = tw_pow2 ? __builtin_ctz((unsigned)tile_w) : 0;
    const int th_shift = th_pow2 ? __builtin_ctz((unsigned)tile_h) : 0;
    const long tile_area = (long)tile_w * (long)tile_h;
    const long cover_min_tiles = (SGL_MT_MIN_COVER_PX + tile_area - 1L) / tile_area;
    const int max_tx = tiles_x - 1, max_ty = tiles_y - 1;
    const int fbw1 = fbw - 1, fbh1 = fbh - 1;
#if FB_RVV
    const int vec_ok = sgl_framebin_vec_bin && tw_pow2 && th_pow2;
    const size_t vlmax = FB_VLMAX_E32M2;
    const int max_batch = (int)(vlmax < (size_t)SGL_SIMT_LANES ? vlmax : (size_t)SGL_SIMT_LANES);
    fb_bin_batch_io bio;
    bio.tw_shift = tw_shift; bio.th_shift = th_shift;
    bio.max_tx = max_tx;     bio.max_ty = max_ty;
#endif

    int cur_cmd = -1;
    const sgl_pvert *pv = NULL;
    int cull_face = 0, front_ccw = 0, cmd_empty = 0;
    GLenum cull_mode = GL_BACK;
    int cl_x0 = 0, cl_y0 = 0, cl_x1 = fbw1, cl_y1 = fbh1;
    uint32_t cmd_weight = 1u;
    int cover_admit_loc = *cover_admit_io;

    for (int i = start; i < end; ++i) {
        fb_item *it = &items[i];
        if (it->cmd != cur_cmd) {
            cur_cmd = it->cmd;
            const fb_cmd *c = &cmds[cur_cmd];
            if (!c->is_clear) {
                pv = c->pv;
                cull_face = c->cull_face;
                cull_mode = c->cull_mode;
                front_ccw = c->front_ccw;
                cl_x0 = 0; cl_y0 = 0; cl_x1 = fbw1; cl_y1 = fbh1;
                if (c->state.scissor_on) {
                    if (c->state.sx0 > cl_x0) cl_x0 = c->state.sx0;
                    if (c->state.sy0 > cl_y0) cl_y0 = c->state.sy0;
                    if (c->state.sx1 < cl_x1) cl_x1 = c->state.sx1;
                    if (c->state.sy1 < cl_y1) cl_y1 = c->state.sy1;
                }
                cmd_empty = (cl_x0 > cl_x1 || cl_y0 > cl_y1);
                cmd_weight = (c->state.color_mask || c->state.has_discard)
                    ? (c->nvary >= 16 ? 12u : 4u) : 1u;
#if FB_RVV
                bio.cull_face = cull_face; bio.cull_mode = cull_mode; bio.front_ccw = front_ccw;
                bio.cl_x0_f = (float)cl_x0; bio.cl_y0_f = (float)cl_y0;
                bio.cl_x1_f = (float)cl_x1; bio.cl_y1_f = (float)cl_y1;
                bio.cl_x1p1_f = (float)(cl_x1 + 1); bio.cl_y1p1_f = (float)(cl_y1 + 1);
#endif
            } else {
                cmd_weight = 1u;
            }
        }
        if (it->a < 0) {
            const fb_cmd *c = &cmds[cur_cmd];
            if (c->clear.x0 >= c->clear.x1 || c->clear.y0 >= c->clear.y1) {
                it->tx0 = 1; it->tx1 = 0; it->ty0 = 0; it->ty1 = 0;
            } else {
                int tx0 = tw_pow2 ? (c->clear.x0 >> tw_shift) : (c->clear.x0 / tile_w);
                int ty0 = th_pow2 ? (c->clear.y0 >> th_shift) : (c->clear.y0 / tile_h);
                int tx1 = tw_pow2 ? ((c->clear.x1 - 1) >> tw_shift) : ((c->clear.x1 - 1) / tile_w);
                int ty1 = th_pow2 ? ((c->clear.y1 - 1) >> th_shift) : ((c->clear.y1 - 1) / tile_h);
                it->tx0 = (int16_t)tx0; it->ty0 = (int16_t)ty0;
                it->tx1 = (int16_t)tx1; it->ty1 = (int16_t)ty1;
                if (fused_full) {
                    for (int ty = ty0; ty <= ty1; ++ty) {
                        int row = ty * tiles_x;
                        for (int tx = tx0; tx <= tx1; ++tx) {
                            int t = row + tx;
                            counts[t]++;
                            if (tile_cost) tile_cost[t] += 1u;
                        }
                    }
                }
            }
            continue;
        }
        if (cmd_empty) {
            it->tx0 = 1; it->tx1 = 0; it->ty0 = 0; it->ty1 = 0;
            continue;
        }
#if FB_RVV
        /* Vectorized batch path for contiguous triangles of the same draw. */
        if (vec_ok && i + 3 < end) {
            int run_limit = i + max_batch;
            if (run_limit > end) run_limit = end;
            int run_end = i + 1;
            while (run_end < run_limit && items[run_end].cmd == cur_cmd && items[run_end].a >= 0)
                ++run_end;
            int batch_n = run_end - i;
            if (batch_n >= 4) {
                const fb_item *bk = &items[i];
                for (int k = 0; k < batch_n; ++k, ++bk) {
                    const sgl_pvert *pa = &pv[bk->a], *pb = &pv[bk->b], *pc = &pv[bk->c];
                    bio.ax[k] = pa->x; bio.ay[k] = pa->y;
                    bio.bx[k] = pb->x; bio.by[k] = pb->y;
                    bio.cx[k] = pc->x; bio.cy[k] = pc->y;
                }
                uint64_t keep_bits = ((size_t)batch_n == vlmax)
                    ? fb_bin_tri_batch_vlmax(&bio)
                    : fb_bin_tri_batch_tail(&bio, (size_t)batch_n);
                /* Fresh items in record_draw already start culled (tx0=0, tx1=-1),
                 * so only surviving lanes need writes + tile ref accumulation. */
                const uint64_t front_bits = bio.front_bits;
                while (keep_bits) {
                    int k = __builtin_ctzll(keep_bits);
                    keep_bits &= keep_bits - 1ULL;
                    fb_item *dst_it = &items[i + k];
                    int tx0 = bio.tx0[k], ty0 = bio.ty0[k];
                    int tx1 = bio.tx1[k], ty1 = bio.ty1[k];
                    dst_it->front = (int)((front_bits >> k) & 1ULL);
                    dst_it->tx0 = (int16_t)tx0; dst_it->ty0 = (int16_t)ty0;
                    dst_it->tx1 = (int16_t)tx1; dst_it->ty1 = (int16_t)ty1;
                    if (!cover_admit_loc) {
                        long nt = (long)(tx1 - tx0 + 1) * (long)(ty1 - ty0 + 1);
                        if (nt >= cover_min_tiles) cover_admit_loc = 1;
                    }
                    if (fused_full) {
                        if (tx0 == tx1 && ty0 == ty1) {
                            int t = ty0 * tiles_x + tx0;
                            counts[t]++;
                            if (tile_cost) tile_cost[t] += cmd_weight;
                        } else {
                            for (int ty = ty0; ty <= ty1; ++ty) {
                                int row = ty * tiles_x;
                                for (int tx = tx0; tx <= tx1; ++tx) {
                                    int t = row + tx;
                                    counts[t]++;
                                    if (tile_cost) tile_cost[t] += cmd_weight;
                                }
                            }
                        }
                    }
                }
                i = run_end - 1;
                continue;
            }
        }
#endif
        const sgl_pvert *a = &pv[it->a], *b = &pv[it->b], *cc = &pv[it->c];
        float ax = a->x, ay = a->y, bx = b->x, by = b->y, cx = cc->x, cy = cc->y;
        float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (area == 0.f) {
            it->tx0 = 1; it->tx1 = 0; it->ty0 = 0; it->ty1 = 0;
            continue;
        }
        int front = front_ccw ? (area < 0.f) : (area > 0.f);
        it->front = front;
        if (cull_face) {
            int cull = (cull_mode == GL_FRONT_AND_BACK) ? 1 : (cull_mode == GL_BACK) ? !front : front;
            if (cull) {
                it->tx0 = 1; it->tx1 = 0; it->ty0 = 0; it->ty1 = 0;
                continue;
            }
        }
        float minxf = ax < bx ? ax : bx; if (cx < minxf) minxf = cx;
        float maxxf = ax > bx ? ax : bx; if (cx > maxxf) maxxf = cx;
        float minyf = ay < by ? ay : by; if (cy < minyf) minyf = cy;
        float maxyf = ay > by ? ay : by; if (cy > maxyf) maxyf = cy;
        int minx = fb_ifloor(minxf), maxx = fb_ifloor(maxxf);
        int miny = fb_ifloor(minyf), maxy = fb_ifloor(maxyf);
        if (minx < cl_x0) minx = cl_x0;
        if (miny < cl_y0) miny = cl_y0;
        if (maxx > cl_x1) maxx = cl_x1;
        if (maxy > cl_y1) maxy = cl_y1;
        if (minx > maxx || miny > maxy) {
            it->tx0 = 1; it->tx1 = 0; it->ty0 = 0; it->ty1 = 0;
            continue;
        }
        int tx0, tx1, ty0, ty1;
        if (tw_pow2) { tx0 = minx >> tw_shift; tx1 = maxx >> tw_shift; }
        else         { tx0 = minx / tile_w;    tx1 = maxx / tile_w; }
        if (th_pow2) { ty0 = miny >> th_shift; ty1 = maxy >> th_shift; }
        else         { ty0 = miny / tile_h;    ty1 = maxy / tile_h; }
        if (tx1 > max_tx) tx1 = max_tx;
        if (ty1 > max_ty) ty1 = max_ty;
        it->tx0 = (int16_t)tx0; it->ty0 = (int16_t)ty0;
        it->tx1 = (int16_t)tx1; it->ty1 = (int16_t)ty1;
        if (!cover_admit_loc) {
            long nt = (long)(tx1 - tx0 + 1) * (long)(ty1 - ty0 + 1);
            if (nt >= cover_min_tiles) cover_admit_loc = 1;
        }
        if (fused_full) {
            if (tx0 == tx1 && ty0 == ty1) {
                int t = ty0 * tiles_x + tx0;
                counts[t]++;
                if (tile_cost) tile_cost[t] += cmd_weight;
            } else {
                for (int ty = ty0; ty <= ty1; ++ty) {
                    int row = ty * tiles_x;
                    for (int tx = tx0; tx <= tx1; ++tx) {
                        int t = row + tx;
                        counts[t]++;
                        if (tile_cost) tile_cost[t] += cmd_weight;
                    }
                }
            }
        }
    }
    *cover_admit_io = cover_admit_loc;
}

static __attribute__((noinline)) void fb_scatter_slice(
        const fb_item *items, int start, int end, int tiles_x, int *write, int *refs)
{
    for (int i = start; i < end; ++i) {
        const fb_item *it = &items[i];
        int tx0 = it->tx0, tx1 = it->tx1;
        if (tx0 > tx1) continue;
        int ty0 = it->ty0, ty1 = it->ty1;
        if (tx0 == tx1 && ty0 == ty1) {
            int t = ty0 * tiles_x + tx0;
            refs[write[t]++] = i;
        } else {
            for (int ty = ty0; ty <= ty1; ++ty) {
                int row = ty * tiles_x;
                for (int tx = tx0; tx <= tx1; ++tx) {
                    int t = row + tx;
                    refs[write[t]++] = i;
                }
            }
        }
    }
}

typedef struct {
    fb_item       *items;
    const fb_cmd  *cmds;
    int            nitem;
    int            fbw, fbh, tiles_x, tiles_y, tile_w, tile_h, ntiles;
    int           *w_counts;     /* [nworkers * ntiles] */
    uint32_t      *w_cost;       /* [nworkers * ntiles] or NULL */
    int           *w_write;      /* [nworkers * ntiles] */
    int           *refs;
    int            cover_admit[SGL_MT_MAXHARTS];
} fb_par_bin_ctx;

static void fb_par_bin_work(void *vctx, int worker, int nworkers)
{
    fb_par_bin_ctx *ctx = (fb_par_bin_ctx *)vctx;
    if (worker < 0 || worker >= nworkers || worker >= SGL_MT_MAXHARTS) return;
    int start = (int)(((int64_t)ctx->nitem * (int64_t)worker) / (int64_t)nworkers);
    int end   = (int)(((int64_t)ctx->nitem * (int64_t)(worker + 1)) / (int64_t)nworkers);
    int *my_counts = ctx->w_counts + (size_t)worker * (size_t)ctx->ntiles;
    memset(my_counts, 0, sizeof(int) * (size_t)ctx->ntiles);
    uint32_t *my_cost = ctx->w_cost ? (ctx->w_cost + (size_t)worker * (size_t)ctx->ntiles) : NULL;
    if (my_cost) memset(my_cost, 0, sizeof(uint32_t) * (size_t)ctx->ntiles);
    int ca = 0;
    if (start < end) {
        fb_bin_items_pass(ctx->items, ctx->cmds, start, end,
                          ctx->fbw, ctx->fbh, ctx->tiles_x, ctx->tiles_y,
                          ctx->tile_w, ctx->tile_h, 1, my_counts, my_cost, &ca);
    }
    ctx->cover_admit[worker] = ca;
}

static void fb_par_scatter_work(void *vctx, int worker, int nworkers)
{
    fb_par_bin_ctx *ctx = (fb_par_bin_ctx *)vctx;
    if (worker < 0 || worker >= nworkers || worker >= SGL_MT_MAXHARTS) return;
    int start = (int)(((int64_t)ctx->nitem * (int64_t)worker) / (int64_t)nworkers);
    int end   = (int)(((int64_t)ctx->nitem * (int64_t)(worker + 1)) / (int64_t)nworkers);
    if (start < end) {
        int *my_write = ctx->w_write + (size_t)worker * (size_t)ctx->ntiles;
        fb_scatter_slice(ctx->items, start, end, ctx->tiles_x, my_write, ctx->refs);
    }
}

static void fb_flush_impl(int async, int has_rect, int rx, int ry, int rw, int rh);

void sg_framebin_flush(void)
{
    sg_framebin_wait();
    fb_flush_impl(0, 0, 0, 0, 0, 0);
}

void sg_framebin_flush_rect(int x, int y, int w, int h)
{
    sg_framebin_wait();
    if (w <= 0 || h <= 0 || g_nitem <= 0) return;
    fb_flush_impl(0, 1, x, y, w, h);
}

static void fb_maybe_kick(void)
{
    extern int sgl_mt_tile_ab, sgl_mt_tile_ab_phase;
    int on = sgl_framebin_async;
    if (sgl_mt_tile_ab == 7) on = !(sgl_mt_tile_ab_phase & 1);
    if (!on || g_fb_async_busy || g_nitem < sgl_framebin_async_items || sg_mt_sched_busy()) return;
    fb_flush_impl(1, 0, 0, 0, 0, 0);
}

/* Factored OOM fallback (replaces 6 stamped macro copies in fb_flush_impl). */
static __attribute__((noinline)) void fb_flush_oom_fallback(
        sgl_framebuffer *fb, sg_mt_tile_layout layout, int tiles_x,
        int rtx0, int rty0, int rtx1, int rty1, int partial, size_t scratch_mark)
{
    if (g_tile_done) {
        fb_replay_tiles_noalloc(fb, layout, tiles_x, rtx0, rty0, rtx1, rty1);
        if (partial) { ++sgl_dbg_fb_rect_flushes; sg_frame_rewind(scratch_mark); }
        else fb_record_reset();
    } else {
        fb_replay_inorder();
        fb_record_reset();
    }
}

/* Parallel multi-hart binning + prefix sum + scatter (returns: 1=done, 0=skip
 * to serial, -1=OOM, -2=empty total==0). Factored out of fb_flush_impl. */
static __attribute__((noinline)) FB_NO_SLP int fb_flush_par_bin(
        int fbw, int fbh, int tiles_x, int tiles_y, int tile_w, int tile_h,
        int ntiles, int **out_offsets, int **out_refs,
        uint32_t **out_tile_cost, int *out_total)
{
    if (sg_mt_sched_busy()) return 0;
    int real_nh = sg_mt_sched_nharts();
    int sim_nh  = (sgl_framebin_par_bin_sim > 1) ? sgl_framebin_par_bin_sim : 0;
    int par_nw  = (real_nh > 1) ? real_nh : sim_nh;
    if (par_nw > SGL_MT_MAXHARTS) par_nw = SGL_MT_MAXHARTS;
    if (!(par_nw > 1 && (sim_nh > 1 || g_nitem >= sgl_framebin_par_bin_min)))
        return 0;

    size_t wn = (size_t)par_nw * (size_t)ntiles;
    int *offsets  = (int *)sg_frame_alloc(sizeof(int) * (size_t)(ntiles + 1));
    int *w_counts = (int *)sg_frame_alloc(sizeof(int) * wn);
    int *w_write  = (int *)sg_frame_alloc(sizeof(int) * wn);
    if (!offsets || !w_counts || !w_write) return 0;

    uint32_t *tile_cost = (uint32_t *)sg_frame_alloc(sizeof(uint32_t) * (size_t)ntiles);
    uint32_t *w_cost = tile_cost ? (uint32_t *)sg_frame_alloc(sizeof(uint32_t) * wn) : NULL;
    if (!w_cost) tile_cost = NULL;

    fb_par_bin_ctx pctx;
    pctx.items = g_items; pctx.cmds = g_cmds; pctx.nitem = g_nitem;
    pctx.fbw = fbw; pctx.fbh = fbh;
    pctx.tiles_x = tiles_x; pctx.tiles_y = tiles_y;
    pctx.tile_w = tile_w; pctx.tile_h = tile_h; pctx.ntiles = ntiles;
    pctx.w_counts = w_counts; pctx.w_cost = w_cost; pctx.w_write = w_write;
    pctx.refs = NULL;
    for (int w = 0; w < SGL_MT_MAXHARTS; ++w) pctx.cover_admit[w] = 0;

    if (real_nh > 1) {
        sg_mt_sched_run(fb_par_bin_work, &pctx);
    } else {
        for (int w = 0; w < par_nw; ++w) fb_par_bin_work(&pctx, w, par_nw);
    }
    g_binned_items = g_nitem;
    for (int w = 0; w < par_nw; ++w)
        if (pctx.cover_admit[w]) g_cover_admit = 1;

    int total = 0;
    for (int t = 0; t < ntiles; ++t) {
        offsets[t] = total;
        uint32_t csum = 0u;
        for (int w = 0; w < par_nw; ++w) {
            size_t idx = (size_t)w * (size_t)ntiles + (size_t)t;
            int cnt = w_counts[idx];
            if (cnt > INT_MAX - total) return -1;
            w_write[idx] = total;
            total += cnt;
            if (w_cost) csum += w_cost[idx];
        }
        if (tile_cost) tile_cost[t] = csum;
    }
    offsets[ntiles] = total;
    if (total == 0) return -2;

    int *refs = (int *)sg_frame_alloc(sizeof(int) * (size_t)total);
    if (!refs) return -1;
    pctx.refs = refs;
    if (real_nh > 1) {
        sg_mt_sched_run(fb_par_scatter_work, &pctx);
    } else {
        for (int w = 0; w < par_nw; ++w) fb_par_scatter_work(&pctx, w, par_nw);
    }
    *out_offsets = offsets;
    *out_refs = refs;
    *out_tile_cost = tile_cost;
    *out_total = total;
    return 1;
}

/* Serial binning + prefix sum + scatter (returns: 1=done, -1=OOM, -2=empty). */
static __attribute__((noinline)) FB_NO_SLP int fb_flush_serial_bin(
        int fbw, int fbh, int tiles_x, int tiles_y, int tile_w, int tile_h,
        int ntiles, int fused_full, int partial, int start_item,
        int rtx0, int rty0, int rtx1, int rty1,
        int **out_offsets, int **out_refs,
        uint32_t **out_tile_cost, int *out_total)
{
    int *counts = NULL;
    int *offsets = NULL;
    uint32_t *tile_cost = NULL;

    if (fused_full) {
        counts  = (int *)sg_frame_alloc(sizeof(int) * (size_t)ntiles);
        offsets = (int *)sg_frame_alloc(sizeof(int) * (size_t)(ntiles + 1));
        if (!counts || !offsets) return -1;
        memset(counts, 0, sizeof(int) * (size_t)ntiles);
        tile_cost = (uint32_t *)sg_frame_alloc(sizeof(uint32_t) * (size_t)ntiles);
        if (tile_cost) memset(tile_cost, 0, sizeof(uint32_t) * (size_t)ntiles);
    }

    if (g_binned_items < g_nitem) {
        fb_bin_items_pass(g_items, g_cmds, g_binned_items, g_nitem,
                          fbw, fbh, tiles_x, tiles_y, tile_w, tile_h,
                          fused_full, counts, tile_cost, &g_cover_admit);
        g_binned_items = g_nitem;
    }

    if (!fused_full) {
        counts  = (int *)sg_frame_alloc(sizeof(int) * (size_t)ntiles);
        offsets = (int *)sg_frame_alloc(sizeof(int) * (size_t)(ntiles + 1));
        if (!counts || !offsets) return -1;
        memset(counts, 0, sizeof(int) * (size_t)ntiles);
        for (int i = start_item; i < g_nitem; ++i) {
            const fb_item *it = &g_items[i];
            int r_tx0 = it->tx0, r_tx1 = it->tx1;
            if (r_tx0 > r_tx1) continue;
            int tx0 = r_tx0 > rtx0 ? r_tx0 : rtx0;
            int ty0 = it->ty0 > rty0 ? it->ty0 : rty0;
            int tx1 = r_tx1 < rtx1 ? r_tx1 : rtx1;
            int ty1 = it->ty1 < rty1 ? it->ty1 : rty1;
            if (tx0 > tx1 || ty0 > ty1) continue;
            for (int ty = ty0; ty <= ty1; ++ty) {
                int row = ty * tiles_x;
                for (int tx = tx0; tx <= tx1; ++tx) {
                    int t = row + tx;
                    if (!g_tile_done || i >= g_tile_done[t]) counts[t]++;
                }
            }
        }
    }

    int total = 0;
    for (int t = 0; t < ntiles; ++t) {
        if (counts[t] > INT_MAX - total) return -1;
        offsets[t] = total;
        total += counts[t];
    }
    offsets[ntiles] = total;
    if (total == 0) return -2;

    int *refs  = (int *)sg_frame_alloc(sizeof(int) * (size_t)total);
    int *write = (int *)sg_frame_alloc(sizeof(int) * (size_t)ntiles);
    if (!refs || !write) return -1;
    memcpy(write, offsets, sizeof(int) * (size_t)ntiles);

    if (!g_tile_done && !partial) {
        fb_scatter_slice(g_items, 0, g_nitem, tiles_x, write, refs);
    } else {
        for (int i = start_item; i < g_nitem; ++i) {
            const fb_item *it = &g_items[i];
            int r_tx0 = it->tx0, r_tx1 = it->tx1;
            if (r_tx0 > r_tx1) continue;
            int tx0 = r_tx0 > rtx0 ? r_tx0 : rtx0;
            int ty0 = it->ty0 > rty0 ? it->ty0 : rty0;
            int tx1 = r_tx1 < rtx1 ? r_tx1 : rtx1;
            int ty1 = it->ty1 < rty1 ? it->ty1 : rty1;
            if (tx0 > tx1 || ty0 > ty1) continue;
            for (int ty = ty0; ty <= ty1; ++ty) {
                int row = ty * tiles_x;
                for (int tx = tx0; tx <= tx1; ++tx) {
                    int t = row + tx;
                    if (!g_tile_done || i >= g_tile_done[t]) refs[write[t]++] = i;
                }
            }
        }
    }
    *out_offsets = offsets;
    *out_refs = refs;
    *out_tile_cost = tile_cost;
    *out_total = total;
    return 1;
}

/* LPT descending cost sort of active[] (factored out of fb_flush_impl). */
static __attribute__((noinline)) FB_NO_SLP void fb_lpt_sort_active(
        int *active, int active_count, const int *offsets, const int *refs,
        const uint32_t *tile_cost)
{
    uint32_t *key = (uint32_t *)sg_frame_alloc(sizeof(uint32_t) * (size_t)active_count);
    if (!key) return;
    if (tile_cost) {
        for (int k = 0; k < active_count; ++k)
            key[k] = tile_cost[active[k]];
    } else {
        for (int k = 0; k < active_count; ++k) {
            int t = active[k];
            uint32_t cost = 0;
            for (int r = offsets[t]; r < offsets[t + 1]; ++r) {
                const fb_item *it = &g_items[refs[r]];
                const fb_cmd *c = &g_cmds[it->cmd];
                cost += (it->a >= 0 && (c->state.color_mask || c->state.has_discard))
                    ? (c->nvary >= 16 ? 12u : 4u) : 1u;
            }
            key[k] = cost;
        }
    }
    for (int k = 1; k < active_count; ++k) {
        uint32_t kc = key[k]; int kt = active[k]; int m = k - 1;
        while (m >= 0 && key[m] < kc) { key[m + 1] = key[m]; active[m + 1] = active[m]; --m; }
        key[m + 1] = kc; active[m + 1] = kt;
    }
}

/* Small-flush serial replay (factored out of fb_flush_impl). */
static __attribute__((noinline)) void fb_flush_serial_fallback(
        int *offsets, int *refs, int *active, int active_count,
        int tiles_x, int tiles_y, int fbw, int fbh, sg_mt_tile_layout layout,
        int partial, int rtx0, int rty0, int rtx1, int rty1, size_t scratch_mark)
{
    SG_NSZ_SCOPE(fb_serial);
    if (!g_tile_done && !partial) {
        fb_replay_inorder();
        fb_record_reset();
        return;
    }
    extern int sgl_fragment_cross_triangles;
    const int stile_aligned = (layout.w == SGL_STILE_W && layout.h == SGL_STILE_H);
    const int ztile_aligned = (layout.w == SGL_ZTILE_W && layout.h == SGL_ZTILE_H);
    fb_job job_local = { g_cmds, g_items, offsets, refs, active, active_count,
                         tiles_x, tiles_y, fbw, fbh, layout,
                         0, sgl_framebin_worker_cache_min_refs,
                         (sgl_fragment_cross_triangles || sgl_fragment_sample_groups),
                         0, sgl_framebin_state_reuse, stile_aligned, ztile_aligned };
    for (int k = 0; k < active_count; ++k)
        fb_tile_emit(&job_local, active[k], 0, NULL);
    if (partial) {
        ++sgl_dbg_fb_rect_flushes;
        sgl_dbg_fb_rect_tiles += (unsigned long)active_count;
        fb_mark_tiles_done(tiles_x, rtx0, rty0, rtx1, rty1);
        sg_frame_rewind(scratch_mark);
    } else {
        fb_record_reset();
    }
}

/* Cold shared triangle setup cache builder (setup_mode != 0). */
static __attribute__((noinline)) FB_NO_SLP void fb_build_setup_cache(
        int start_item, int setup_mode, int setup_min_refs)
{
    size_t setup_bytes = 0;
    for (int i = start_item; i < g_nitem; ++i) {
        fb_item *it = &g_items[i]; const fb_cmd *c = &g_cmds[it->cmd];
        int r_tx0 = it->tx0, r_ty0 = it->ty0, r_tx1 = it->tx1, r_ty1 = it->ty1;
        if (it->a < 0 || !c->fs_simt || r_tx0 > r_tx1 ||
            (r_tx0 == r_tx1 && r_ty0 == r_ty1)) continue;
        if (setup_mode == 2 && (!(c->state.color_mask || c->state.has_discard) ||
            (r_tx1 - r_tx0 + 1) * (r_ty1 - r_ty0 + 1) < setup_min_refs)) continue;
        if (setup_bytes + sizeof(sgl_tri_setup) > 16u * 1024u * 1024u) break;
        sgl_tri_setup *s = (sgl_tri_setup *)sg_frame_alloc(sizeof(*s));
        if (!s) break;
        setup_bytes += sizeof(*s);
        if (setup_mode == 2) it->setup = s;
        else if (sgl_tri_setup_init(s, &c->pv[it->a], &c->pv[it->b], &c->pv[it->c], c->nvary, &c->state))
            it->setup = s;
    }
}

typedef struct {
    sgl_framebuffer  *fb;
    sg_mt_tile_layout layout;
    int               fbw, fbh, tiles_x, tiles_y, ntiles, tile_w, tile_h;
    int               rtx0, rty0, rtx1, rty1;
    int               partial, async, start_item;
    size_t            scratch_mark;
    int              *offsets, *refs, *active;
    uint32_t         *tile_cost;
    int               total, active_count;
} fb_flush_plan;

/* Stage 1 of fb_flush_impl: resolve single-FB target, tile grid, rect bounds,
 * and partial-flush watermarks. Returns 1 to continue, 0 if completed/empty. */
static __attribute__((noinline)) FB_NO_SLP int fb_flush_prepare(
        fb_flush_plan *p, int async, int has_rect, int rx, int ry, int rw, int rh)
{
    sgl_framebuffer *fb = 0;
    if (g_tile_done) {
        fb = g_partial_fb;
    } else {
        int mixed = 0;
        for (int i = 0; i < g_ncmd; ++i) {
            if (!g_cmds[i].fb) continue;
            if (!fb) fb = g_cmds[i].fb;
            else if (g_cmds[i].fb != fb) { mixed = 1; break; }
        }
        if (mixed || !fb) { fb_replay_inorder(); fb_record_reset(); return 0; }
    }

    int fbw = fb->w, fbh = fb->h;
    sg_mt_tile_layout layout = g_tile_done ? g_partial_layout : sg_mt_base_layout();
    int tiles_x = g_tile_done ? g_partial_tiles_x : (fbw + layout.w - 1) / layout.w;
    int tiles_y = g_tile_done ? g_partial_tiles_y : (fbh + layout.h - 1) / layout.h;
    if (tiles_x < 1) tiles_x = 1;
    if (tiles_y < 1) tiles_y = 1;
    int ntiles = tiles_x * tiles_y;

    int rtx0 = 0, rty0 = 0, rtx1 = tiles_x - 1, rty1 = tiles_y - 1;
    int partial = 0;
    if (has_rect) {
        int64_t x0 = rx, y0 = ry, x1 = x0 + rw, y1 = y0 + rh;
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        if (x1 > fbw) x1 = fbw;
        if (y1 > fbh) y1 = fbh;
        if (x0 >= x1 || y0 >= y1) return 0;
        rtx0 = (int)(x0 / layout.w);
        rty0 = (int)(y0 / layout.h);
        rtx1 = (int)((x1 - 1) / layout.w);
        rty1 = (int)((y1 - 1) / layout.h);
        partial = !(rtx0 == 0 && rty0 == 0 && rtx1 == tiles_x - 1 && rty1 == tiles_y - 1);
    }
    if (partial) async = 0;

    if (partial && !g_tile_done) {
        g_tile_done = (int *)sg_frame_alloc(sizeof(int) * (size_t)ntiles);
        if (!g_tile_done) { fb_replay_inorder(); fb_record_reset(); return 0; }
        memset(g_tile_done, 0, sizeof(int) * (size_t)ntiles);
        g_partial_fb = fb;
        g_partial_layout = layout;
        g_partial_tiles_x = tiles_x;
        g_partial_tiles_y = tiles_y;
    }

    size_t scratch_mark = sg_frame_mark();
    int start_item = 0;
    if (g_tile_done) {
        start_item = g_nitem;
        for (int ty = rty0; ty <= rty1; ++ty)
            for (int tx = rtx0; tx <= rtx1; ++tx) {
                int d = g_tile_done[ty * tiles_x + tx];
                if (d < start_item) start_item = d;
            }
        if (start_item >= g_nitem) {
            if (partial) { ++sgl_dbg_fb_rect_flushes; sg_frame_rewind(scratch_mark); }
            else fb_record_reset();
            return 0;
        }
    }

    p->fb = fb; p->layout = layout;
    p->fbw = fbw; p->fbh = fbh;
    p->tiles_x = tiles_x; p->tiles_y = tiles_y; p->ntiles = ntiles;
    p->tile_w = layout.w > 0 ? layout.w : SGL_MT_TILE_W;
    p->tile_h = layout.h > 0 ? layout.h : SGL_MT_TILE_H;
    p->rtx0 = rtx0; p->rty0 = rty0; p->rtx1 = rtx1; p->rty1 = rty1;
    p->partial = partial; p->async = async; p->start_item = start_item;
    p->scratch_mark = scratch_mark;
    p->offsets = NULL; p->refs = NULL; p->active = NULL; p->tile_cost = NULL;
    p->total = 0; p->active_count = 0;
    return 1;
}

/* Stage 2 of fb_flush_impl: bin primitives, compact active tiles, LPT sort,
 * and serial-fallback admission gate. Returns 1 for parallel execution, 0 if done. */
static __attribute__((noinline)) FB_NO_SLP int fb_flush_bin_tiles(fb_flush_plan *p)
{
    const int fused_full = (!g_tile_done && !p->partial && g_binned_items == 0);
    int bin_rc = 0;
    if (fused_full) {
        bin_rc = fb_flush_par_bin(p->fbw, p->fbh, p->tiles_x, p->tiles_y,
                                  p->tile_w, p->tile_h, p->ntiles,
                                  &p->offsets, &p->refs, &p->tile_cost, &p->total);
    }
    if (bin_rc == 0) {
        bin_rc = fb_flush_serial_bin(p->fbw, p->fbh, p->tiles_x, p->tiles_y,
                                     p->tile_w, p->tile_h, p->ntiles,
                                     fused_full, p->partial, p->start_item,
                                     p->rtx0, p->rty0, p->rtx1, p->rty1,
                                     &p->offsets, &p->refs, &p->tile_cost, &p->total);
    }
    if (bin_rc == -1) {
        fb_flush_oom_fallback(p->fb, p->layout, p->tiles_x,
                              p->rtx0, p->rty0, p->rtx1, p->rty1,
                              p->partial, p->scratch_mark);
        return 0;
    }
    if (bin_rc == -2) {
        if (p->partial) {
            ++sgl_dbg_fb_rect_flushes;
            fb_mark_tiles_done(p->tiles_x, p->rtx0, p->rty0, p->rtx1, p->rty1);
            sg_frame_rewind(p->scratch_mark);
        } else {
            fb_record_reset();
        }
        return 0;
    }

    int *active = (int *)sg_frame_alloc(sizeof(int) * (size_t)p->ntiles);
    if (!active) {
        fb_flush_oom_fallback(p->fb, p->layout, p->tiles_x,
                              p->rtx0, p->rty0, p->rtx1, p->rty1,
                              p->partial, p->scratch_mark);
        return 0;
    }
    const int *offsets = p->offsets;
    int active_count = 0;
    for (int t = 0; t < p->ntiles; ++t)
        if (offsets[t] < offsets[t + 1]) active[active_count++] = t;
    p->active = active;
    p->active_count = active_count;

    {
        extern int sgl_mt_tile_ab, sgl_mt_tile_ab_phase;
        int lpt = sgl_framebin_lpt;
        if (sgl_mt_tile_ab == 2) lpt = !(sgl_mt_tile_ab_phase & 1);
        if (lpt && active_count > 1)
            fb_lpt_sort_active(active, active_count, offsets, p->refs, p->tile_cost);
        int min_tiles = sgl_framebin_min_tiles, min_refs = sgl_framebin_min_refs;
        if (sgl_mt_tile_ab == 4 && (sgl_mt_tile_ab_phase & 1)) { min_tiles = 24; min_refs = 512; }
        if (active_count < min_tiles || p->total < min_refs) {
            fb_flush_serial_fallback(p->offsets, p->refs, active, active_count,
                                     p->tiles_x, p->tiles_y, p->fbw, p->fbh, p->layout,
                                     p->partial, p->rtx0, p->rty0, p->rtx1, p->rty1,
                                     p->scratch_mark);
            return 0;
        }
    }
    return 1;
}

/* Cold async kick helper (sgl_framebin_async is OFF by default). */
static __attribute__((noinline, cold)) int fb_flush_kick_async(const fb_job *job_src)
{
    fb_job *jobp = (fb_job *)sg_frame_alloc(sizeof(fb_job));
    fb_sched_ctx *ctxp = (fb_sched_ctx *)sg_frame_alloc(sizeof(fb_sched_ctx));
    if (!jobp || !ctxp) return 0;
    *jobp = *job_src;
#if defined(SGL_TILE_TRACE)
    ctxp->trace = NULL;
#endif
    ctxp->job = jobp;
    ctxp->tile_next = 0;
    if (sg_mt_sched_kick(fb_work, ctxp)) {
        g_fb_async_busy = 1;
        fb_record_reset();
        return 1;
    }
    return 0;
}

/* Stage 3 of fb_flush_impl: construct job, run across harts, and reset/rewind. */
static __attribute__((noinline)) FB_NO_SLP void fb_flush_execute(
        const fb_flush_plan *p, uint64_t bin_start)
{
    const int setup_mode = p->partial ? 0 : sgl_framebin_setup_cache;
    if (__builtin_expect(setup_mode != 0, 0))
        fb_build_setup_cache(p->start_item, setup_mode, sgl_framebin_setup_min_refs);

    extern int sgl_fragment_cross_triangles;
    const int stile_aligned = (p->layout.w == SGL_STILE_W && p->layout.h == SGL_STILE_H);
    const int ztile_aligned = (p->layout.w == SGL_ZTILE_W && p->layout.h == SGL_ZTILE_H);
    fb_job job_local = { g_cmds, g_items, p->offsets, p->refs, p->active, p->active_count,
                         p->tiles_x, p->tiles_y, p->fbw, p->fbh, p->layout,
                         sgl_framebin_worker_cache && setup_mode != 2, sgl_framebin_worker_cache_min_refs,
                         (sgl_fragment_cross_triangles || sgl_fragment_sample_groups), setup_mode == 2,
                         sgl_framebin_state_reuse, stile_aligned, ztile_aligned };

    int async = p->async;
    sgl_framebuffer *fb = p->fb;
    uint16_t *saved_stiles = NULL;
    if (__builtin_expect(!stile_aligned && fb->stencil_tiles != NULL, 0)) {
        async = 0;
        saved_stiles = fb->stencil_tiles;
        fb->stencil_tiles = NULL;
    }
    float *saved_ztiles = NULL;
    if (__builtin_expect(!ztile_aligned && fb->depth_tiles != NULL, 0)) {
        async = 0;
        saved_ztiles = fb->depth_tiles;
        fb->depth_tiles = NULL;
    }

    extern volatile unsigned long sgl_dbg_mt_engaged, sgl_dbg_mt_cover_admit;
    ++sgl_dbg_mt_engaged;
    if (g_cover_admit) ++sgl_dbg_mt_cover_admit;
    if (sgl_prof_enabled) sgl_prof_mt_bin += sgl_prof_now() - bin_start;

    if (__builtin_expect(async != 0, 0) && fb_flush_kick_async(&job_local))
        return;

    fb_sched_ctx ctx_local = { .job = &job_local };
#if defined(SGL_TILE_TRACE)
    static unsigned full_flushes;
    fb_tile_trace tile_trace;
    uint64_t dispatch = 0;
    if (p->active_count >= 64 && ++full_flushes % 25 == 0) {
        memset(&tile_trace, 0, sizeof tile_trace);
        ctx_local.trace = &tile_trace;
        dispatch = fb_trace_stamp();
    }
#endif
    {
        SG_NSZ_SCOPE(fb_par);
        sg_mt_sched_run(fb_work, &ctx_local);
#if defined(SGL_TILE_TRACE)
        if (ctx_local.trace) {
            uint64_t joined = fb_trace_stamp();
            for (int h = 0; h < SGL_MT_MAXHARTS; ++h) {
                const fb_trace_hart *r = &tile_trace.harts[h];
                if (r->finished) {
                    printf("[tile-trace] flush=%u active=%d hart=%d tiles=%d "
                           "start=%llu finish=%llu last_tile=%d last_end=%llu last_cost=%llu joined=%llu\n",
                           full_flushes, p->active_count, h, r->tiles,
                           (unsigned long long)(r->entered-dispatch),
                           (unsigned long long)(r->finished-dispatch),
                           r->tiles ? r->last_tile : -1,
                           (unsigned long long)(r->tiles ? r->last_end-dispatch : 0),
                           (unsigned long long)r->last_cost,
                           (unsigned long long)(joined-dispatch));
                }
            }
        }
#endif
    }
    if (__builtin_expect(saved_stiles != NULL, 0)) {
        fb->stencil_tiles = saved_stiles;
        sgl_stile_dirty_all(fb);
    }
    if (__builtin_expect(saved_ztiles != NULL, 0)) {
        fb->depth_tiles = saved_ztiles;
        sgl_ztile_dirty_all(fb);
    }
    if (__builtin_expect(p->partial != 0, 0)) {
        ++sgl_dbg_fb_rect_flushes;
        sgl_dbg_fb_rect_tiles += (unsigned long)p->active_count;
        fb_mark_tiles_done(p->tiles_x, p->rtx0, p->rty0, p->rtx1, p->rty1);
        sg_frame_rewind(p->scratch_mark);
    } else {
        fb_record_reset();
    }
}

static FB_NO_SLP void fb_flush_impl(int async, int has_rect, int rx, int ry, int rw, int rh)
{
    if (g_nitem <= 0) {
        if (!has_rect) fb_record_reset();
        return;
    }
    SG_NSZ_SCOPE(framebin_flush);
    SG_NSZ_BEGIN(fb_bin);   /* ended just before the parallel run; fallbacks leave it unrecorded */
    uint64_t bin_start = sgl_prof_now();

    fb_flush_plan plan;
    if (!fb_flush_prepare(&plan, async, has_rect, rx, ry, rw, rh))
        return;
    if (!fb_flush_bin_tiles(&plan))
        return;
    SG_NSZ_END(fb_bin);
    fb_flush_execute(&plan, bin_start);
}

#else  /* host build: deferral disabled, immediate path only */
int  sg_framebin_record_draw(const sg_draw_packet *draw, GLenum mode, GLsizei count,
                             const sgl_pvert *pv, glsl_program *gp)
{ (void)draw;(void)mode;(void)count;(void)pv;(void)gp; return 0; }
int sg_framebin_record_clear(sgl_framebuffer *fb,const sg_clear_state *clear)
{ (void)fb;(void)clear; return 0; }
void sg_framebin_flush(void) {}
void sg_framebin_flush_rect(int x, int y, int w, int h) { (void)x;(void)y;(void)w;(void)h; }
int  sg_framebin_has_tex(const sgl_tex *tex) { (void)tex; return 0; }
void sg_framebin_barrier(void) {}
void sg_framebin_wait(void) {}
#endif
