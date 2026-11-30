/* Per-stage render profiler (see header). */
#if defined(SGL_BAREMETAL)
#  include "dos/runtime/libc/libc.h"
#else
#  include <stdio.h>
#  include <string.h>
#endif
#include "sg_core.h"
#include "sgl_overlay.h"
#include "glsl.h"

extern uint64_t timer_ticks(void);

/* Ticks -> nanoseconds against the REAL timebase (dos/boot/runtime.c reads
 * `timebase-frequency` from the device tree). This used to be a hardcoded
 * `ticks / 10000`, which bakes in QEMU virt's 10 MHz mtime: on real RVA23
 * silicon clocking mtime at 1 MHz or 24 MHz every number printed below would
 * have been wrong by that ratio, silently and with nothing to flag it.
 *
 * Note this buys no extra PRECISION -- the counter is 100 ns granular at 10 MHz
 * either way, and the accumulators were always uint64. What it buys is
 * portability and a self-describing unit. Printed to microseconds (%03lu) rather
 * than tenths of a millisecond, which matters for the sub-millisecond buckets
 * (bin, wait, release) where 0.1 ms resolution was quantising badly. */
#if defined(SGL_BAREMETAL)
extern uint64_t timer_ns_from_ticks(uint64_t ticks);
#else
static inline uint64_t timer_ns_from_ticks(uint64_t ticks) { (void)ticks; return 0; }
#endif
#define PF_MSA(t) (unsigned long)(timer_ns_from_ticks(t) / 1000000ull)
#define PF_MSB(t) (unsigned long)((timer_ns_from_ticks(t) / 1000ull) % 1000ull)

#if !defined(SGL_BAREMETAL)
/* Host builds have no rdtime cycle counter (it lives in dos/boot/runtime on bare
 * metal). Profiling timings are 0 on host; the RVV target measures real cycles
 * on QEMU. Provided here so GLCORE links cleanly for host tests. */
uint64_t timer_ticks(void) { return 0; }
#endif

int      sgl_prof_enabled = 0;
int      sgl_prof_quiet = 0;
uint64_t sgl_prof_last_present, sgl_prof_last_total;
uint64_t sgl_prof_vertex, sgl_prof_dispatch, sgl_prof_raster, sgl_prof_present;
uint64_t sgl_prof_clip;
uint64_t sgl_prof_present_copy, sgl_prof_present_xfer, sgl_prof_present_flush;
uint64_t sgl_prof_draws, sgl_prof_tris, sgl_prof_frags;
uint64_t sgl_prof_mt_bin, sgl_prof_mt_release, sgl_prof_mt_mainbusy, sgl_prof_mt_wait;
uint64_t sgl_prof_hart_busy[SGL_PROF_MAXHARTS];
uint64_t sgl_prof_hart_tiles[SGL_PROF_MAXHARTS];
uint64_t sgl_prof_shade;
uint64_t sgl_prof_frag_lanes;
uint64_t sgl_prof_vs_gather;
uint64_t sgl_prof_vs_index, sgl_prof_vs_simt, sgl_prof_vs_scalar, sgl_prof_vs_cache;

void sgl_prof_enable(int on) {
    sgl_prof_enabled = on;
    /* State the timebase every measurement below is divided by. A wrong timebase
     * scales every reported time by a constant and is otherwise invisible, so it
     * should never be an unstated assumption in a log someone reads later. */
#if defined(SGL_BAREMETAL)
    if (on) {
        extern unsigned long timer_hz(void);
        extern int timer_hz_is_from_dtb(void);
        /* "dtb" vs "COMPILE-TIME FALLBACK" is the part that matters: QEMU virt
         * clocks mtime at exactly TIMEBASE_HZ, so a broken FDT walk reports the
         * identical frequency a working one does and cannot be told apart from
         * the number alone. */
        printf("[rprof-timebase] %lu Hz (%lu ns/tick) source=%s\n",
               timer_hz(), timer_hz() ? 1000000000ul / timer_hz() : 0ul,
               timer_hz_is_from_dtb() ? "dtb" : "COMPILE-TIME FALLBACK");
    }
#endif
}

uint64_t sgl_prof_now(void) { return sgl_prof_enabled ? timer_ticks() : 0; }

void sgl_prof_frame_report(void)
{
    if (!sgl_prof_enabled) return;
    /* `mt` MUST be in the total.
     *
     * This is the second time this profiler has mis-attributed the frame's
     * dominant cost. Handover 10 §2 found that `raster` only accumulates when MT
     * dispatch DECLINED a draw, so it was pure single-hart time being read as
     * total raster cost. Under FrameBin the mistake inverts: the raster work all
     * moves into the deferred flush, `raster` goes to 0.000ms in every frame, and
     * a total of vertex+dispatch+raster+present silently omits the entire
     * parallel section.
     *
     * Measured: the engine's own backend wall clock said 3458-3949ms/frame while
     * this line reported total=604-843ms, with mainbusy=2163-2588ms unaccounted.
     * `total + mtsum` reconciles with the engine. Anyone diffing the old `total`
     * across FrameBin on/off would have read a ~10x speedup that does not exist.
     *
     * mtsum is the SUBMITTER's view of the parallel section (bin + release +
     * its own share + straggler wait), so it is wall time and belongs in a wall
     * time total. The per-hart busy figures below are NOT added -- summing those
     * would count the same wall time once per hart. */
    uint64_t mtsum_total = sgl_prof_mt_bin + sgl_prof_mt_release +
                           sgl_prof_mt_mainbusy + sgl_prof_mt_wait;
    uint64_t total = sgl_prof_vertex + sgl_prof_clip + sgl_prof_dispatch + sgl_prof_raster +
                     sgl_prof_present + mtsum_total;
    extern volatile unsigned long sgl_dbg_mt_engaged, sgl_dbg_mt_cover_admit;
    extern volatile unsigned long sgl_dbg_draw_skipped_transparent;
    /* Print-suppression only. Every RESET below stays unconditional: skipping a
     * reset would turn these into cumulative counters for whoever is reading
     * them instead (the overlay), which is a subtler failure than silence. */
    const int quiet = sgl_prof_quiet;
    {
        extern unsigned long sgl_prof_batch_vl[4][SGL_SIMT_LANES + 1];
        static const char *stage[4] = {"vs-kernel", "vs-vm", "fs-kernel", "fs-vm"};
        for (int s = 0; s < 4; ++s) {
            unsigned long batches = 0, lanes = 0, bins[6] = {0};
            for (int vl = 1; vl <= SGL_SIMT_LANES; ++vl) {
                unsigned long n = sgl_prof_batch_vl[s][vl];
                batches += n; lanes += n * (unsigned long)vl;
                int bin = vl <= 4 ? 0 : vl <= 8 ? 1 : vl <= 16 ? 2 : vl <= 32 ? 3 : vl <= 64 ? 4 : 5;
                bins[bin] += n;
                sgl_prof_batch_vl[s][vl] = 0;
            }
            if (batches && !quiet)
                printf("[rprof-vl] %s batches=%lu lanes=%lu capacity=%d width=%lu%% | 1-4=%lu 5-8=%lu 9-16=%lu 17-32=%lu 33-64=%lu >64=%lu\n",
                       stage[s], batches, lanes, SGL_SIMT_LANES, lanes * 100 / (batches * SGL_SIMT_LANES),
                       bins[0], bins[1], bins[2], bins[3], bins[4], bins[5]);
        }
    }
    if (!quiet) printf("[rprof-clip] clip=%lu.%03lums\n", PF_MSA(sgl_prof_clip), PF_MSB(sgl_prof_clip));
    sgl_prof_clip = 0;
    if (!quiet)
    printf("[rprof] draws=%lu tris=%lu frags=%lu skipxp=%lu mt_engaged=%lu mt_blits=%lu | vertex=%lu.%03lums dispatch=%lu.%03lums "
           "raster=%lu.%03lums mt=%lu.%03lums present=%lu.%03lums total=%lu.%03lums | present copy_gamma=%lu.%03lums xfer=%lu.%03lums flush=%lu.%03lums\n",
           (unsigned long)sgl_prof_draws, (unsigned long)sgl_prof_tris, (unsigned long)sgl_prof_frags,
           (unsigned long)sgl_dbg_draw_skipped_transparent,
           (unsigned long)sgl_dbg_mt_engaged, (unsigned long)sgl_dbg_mt_cover_admit,
           PF_MSA(sgl_prof_vertex), PF_MSB(sgl_prof_vertex),
           PF_MSA(sgl_prof_dispatch), PF_MSB(sgl_prof_dispatch),
           PF_MSA(sgl_prof_raster), PF_MSB(sgl_prof_raster),
           PF_MSA(mtsum_total), PF_MSB(mtsum_total),
           PF_MSA(sgl_prof_present), PF_MSB(sgl_prof_present),
           PF_MSA(total), PF_MSB(total),
           PF_MSA(sgl_prof_present_copy), PF_MSB(sgl_prof_present_copy),
           PF_MSA(sgl_prof_present_xfer), PF_MSB(sgl_prof_present_xfer),
           PF_MSA(sgl_prof_present_flush), PF_MSB(sgl_prof_present_flush));
    /* Guest instructions retired per frame, and instructions per fragment.
     *
     * Every other number on these lines is derived from rdtime, i.e. HOST wall
     * time, which moves when the host gets busy and cannot tell "the guest did
     * less work" from "the machine was quieter". instret counts guest work only.
     * For comparing two builds -- which is what optimisation actually needs --
     * this is the trustworthy figure and the ms columns are not.
     * Prints only when firmware left the counter readable from S-mode. */
#if defined(SGL_BAREMETAL)
    { extern uint64_t bm_rdinstret(void) __attribute__((weak));
      static uint64_t last_instret;
      if (bm_rdinstret) {
          uint64_t now = bm_rdinstret();
          if (now) {
              uint64_t d = now - last_instret;
              last_instret = now;
              if (!quiet)
              printf("[rprof-instret] frame=%lu.%03lu Minsn  %lu insn/frag\n",
                     (unsigned long)(d / 1000000ull),
                     (unsigned long)((d / 1000ull) % 1000ull),
                     (unsigned long)(sgl_prof_frags ? d / sgl_prof_frags : 0));
          }
      } }
#endif
    { extern unsigned long dos_heap_committed_bytes(void) __attribute__((weak));
      extern unsigned long dos_heap_capacity_bytes(void) __attribute__((weak));
      if (dos_heap_committed_bytes && dos_heap_capacity_bytes && !quiet) {
          unsigned long u=dos_heap_committed_bytes(), c=dos_heap_capacity_bytes();
          printf("[rprof-heap] committed=%luMB capacity=%luMB (%lu%%)\n",
                 u>>20, c>>20, c ? u*100/c : 0);
      } }
    { extern volatile unsigned long sgl_prof_vs_simt_draws, sgl_prof_vs_simt_verts;
      extern volatile unsigned long sgl_prof_vs_scalar_draws, sgl_prof_vs_scalar_verts;
      extern volatile unsigned long sgl_prof_vs_kernel_batches, sgl_prof_vs_kernel_verts;
      if (!quiet)
      printf("[rprof-vs] simt=%lu draws/%lu verts kernel=%lu batches/%lu verts scalar=%lu draws/%lu transformed-verts\n",
             sgl_prof_vs_simt_draws, sgl_prof_vs_simt_verts,
             sgl_prof_vs_kernel_batches, sgl_prof_vs_kernel_verts,
             sgl_prof_vs_scalar_draws, sgl_prof_vs_scalar_verts);
      sgl_prof_vs_simt_draws=sgl_prof_vs_simt_verts=0;
      sgl_prof_vs_scalar_draws=sgl_prof_vs_scalar_verts=0;
      sgl_prof_vs_kernel_batches=sgl_prof_vs_kernel_verts=0; }
    /* Vertex-stage draw-size distribution. The vertex transform is the last
     * serial stage in the frame, and how to parallelise it depends on whether
     * the vertices live in a few big draws (cheap: dispatch those to the hart
     * pool) or are spread thin across many small ones (needs the deferred
     * transform). `big%` is the share of all vertices in draws >= 256 verts,
     * which is the fraction a per-draw MT threshold could reach. */
    { extern volatile unsigned long sgl_prof_vs_hist_draws[], sgl_prof_vs_hist_verts[];
      static const char *lbl[8] = { "<64", "64", "128", "256", "512", "1k", "2k", ">=4k" };
      unsigned long tot = 0, big = 0;
      for (int b = 0; b < 8; ++b) { tot += sgl_prof_vs_hist_verts[b]; if (b >= 3) big += sgl_prof_vs_hist_verts[b]; }
      if (!quiet) {
      printf("[rprof-vshist]");
      for (int b = 0; b < 8; ++b)
          printf(" %s=%lu/%lu", lbl[b], sgl_prof_vs_hist_draws[b], sgl_prof_vs_hist_verts[b]);
      printf(" | big(>=256)=%lu%% of %lu verts\n", tot ? big * 100 / tot : 0, tot); }
      for (int b = 0; b < 8; ++b) { sgl_prof_vs_hist_draws[b] = 0; sgl_prof_vs_hist_verts[b] = 0; } }
    if (!quiet)
    printf("[rprof-vstime] index=%lu.%03lums gather=%lu.%03lums simt=%lu.%03lums scalar=%lu.%03lums cache=%lu.%03lums\n",
           PF_MSA(sgl_prof_vs_index), PF_MSB(sgl_prof_vs_index),
           PF_MSA(sgl_prof_vs_gather), PF_MSB(sgl_prof_vs_gather),
           PF_MSA(sgl_prof_vs_simt), PF_MSB(sgl_prof_vs_simt),
           PF_MSA(sgl_prof_vs_scalar), PF_MSB(sgl_prof_vs_scalar),
           PF_MSA(sgl_prof_vs_cache), PF_MSB(sgl_prof_vs_cache));
    /* dispatch sub-attribution + per-hart utilisation (Lever 1 measurement) */
    uint64_t mtsum = sgl_prof_mt_bin + sgl_prof_mt_release + sgl_prof_mt_mainbusy + sgl_prof_mt_wait;
    if (mtsum && !quiet) {
        printf("[rprof-mt] bin=%lu.%03lums release=%lu.%03lums mainbusy=%lu.%03lums wait=%lu.%03lums | frags=%lu",
               PF_MSA(sgl_prof_mt_bin), PF_MSB(sgl_prof_mt_bin),
               PF_MSA(sgl_prof_mt_release), PF_MSB(sgl_prof_mt_release),
               PF_MSA(sgl_prof_mt_mainbusy), PF_MSB(sgl_prof_mt_mainbusy),
               PF_MSA(sgl_prof_mt_wait), PF_MSB(sgl_prof_mt_wait),
               (unsigned long)sgl_prof_frags);
        printf(" | hart busy/tiles");
        uint64_t hartsum = 0;
        for (int h = 0; h < SGL_PROF_MAXHARTS; ++h) {
            hartsum += sgl_prof_hart_busy[h];
            if (sgl_prof_hart_tiles[h])
                printf(" h%d=%lu.%03lums/%lu", h,
                       PF_MSA(sgl_prof_hart_busy[h]), PF_MSB(sgl_prof_hart_busy[h]),
                       (unsigned long)sgl_prof_hart_tiles[h]);
        }
        /* shade = total time in frag_simt across harts; wrapper = the rest of the
         * per-batch raster work (coverage/early-Z/interp/blend/quantise/store). */
        uint64_t wrapper = hartsum > sgl_prof_shade ? hartsum - sgl_prof_shade : 0;
        unsigned long shpct = hartsum ? (unsigned long)(sgl_prof_shade * 100 / hartsum) : 0;
        unsigned long occ = sgl_prof_frag_lanes ? (unsigned long)(sgl_prof_frags * 100 / sgl_prof_frag_lanes) : 100;
        printf(" | shade=%lu.%03lums (%lu%%) wrapper=%lu.%03lums lanes=%lu occ=%lu%%\n",
               PF_MSA(sgl_prof_shade), PF_MSB(sgl_prof_shade), shpct,
               PF_MSA(wrapper), PF_MSB(wrapper),
               (unsigned long)sgl_prof_frag_lanes, occ);
    }

    /* Why draws were declined to the single-hart path. Printed unconditionally,
     * NOT inside the `if (mtsum)` above: a frame where every draw is rejected has
     * no MT time at all, and that is exactly the frame we most need to see.
     * prims= is the triangle count that went single-hart for each reason, which
     * is what ranks the gates — a gate rejecting one huge draw matters more than
     * one rejecting many trivial draws. */
    {
        static const char *mtr_name[MTR_N] = {
            "small", "noprim", "norefs", "active", "binrefs", "span", "score"
        };
        unsigned long rejtot = 0;
        for (int r = 0; r < MTR_N; ++r) rejtot += sgl_dbg_mt_reject[r];
        if (rejtot && !quiet) {
            printf("[rprof-mtrej] total=%lu", rejtot);
            for (int r = 0; r < MTR_N; ++r)
                if (sgl_dbg_mt_reject[r])
                    printf(" %s=%lu/prims=%lu", mtr_name[r],
                           (unsigned long)sgl_dbg_mt_reject[r],
                           (unsigned long)sgl_dbg_mt_reject_prims[r]);
            printf("\n");
        }
        for (int r = 0; r < MTR_N; ++r)
            sgl_dbg_mt_reject[r] = sgl_dbg_mt_reject_prims[r] = 0;
    }

    /* Phase 0: every 120 frames, dump the shader-workload ranking (which programs
     * shade the most fragments, kernel vs VM) — the archetype-specialisation
     * work-list. No-op unless glsl_link_dump populated the registry. */
    { extern void glsl_dbg_workload_report(void); static unsigned _fswork_fr = 0;
      ++_fswork_fr;
      if (!quiet && (_fswork_fr == 2u || (_fswork_fr % 10u) == 0u)) glsl_dbg_workload_report(); }

    /* Mip pyramid census, once every 10 frames. Without this a run in which the
     * application uploads no levels and calls no glGenerateMipmap is
     * indistinguishable from a working one -- both just look like "no speedup". */
    { extern unsigned long sgl_dbg_mip_levels_stored, sgl_dbg_mip_generated;
      static unsigned _mip_fr = 0;
      if (!quiet && (++_mip_fr % 10u) == 0u)
          printf("[mip] app-uploaded levels=%lu generated-pyramids=%lu\n",
                 sgl_dbg_mip_levels_stored, sgl_dbg_mip_generated); }

    { extern void sgl_light_probe_report_reset(void); sgl_light_probe_report_reset(); }

    {
        extern unsigned long sgl_batch_admit[9];
        extern unsigned long sgl_batch_sampler_seen[];
        extern int sgl_diag_enabled,sgl_fragment_rows,sgl_lod_deriv_enabled;
        if(!quiet)printf("[rprof-pool] independent=%lu mip=%lu gated=%lu layout=%lu cube=%lu projected=%lu aniso=%lu other=%lu groups=%lu | rows=%d deriv=%d diag=%d\n",
            sgl_batch_admit[0],sgl_batch_admit[1],sgl_batch_admit[2],sgl_batch_admit[3],
            sgl_batch_admit[4],sgl_batch_admit[5],sgl_batch_admit[6],sgl_batch_admit[7],sgl_batch_admit[8],
            sgl_fragment_rows,sgl_lod_deriv_enabled,sgl_diag_enabled);
        for(int i=0;i<9;++i)sgl_batch_admit[i]=0;
        for(int i=0;i<GLSL_MAX_SAMPLERS;++i)sgl_batch_sampler_seen[i]=0;
    }

    /* Latch before zeroing, for in-frame consumers that cannot see these until
     * the frame is over (see sg_prof.h). */
    sgl_prof_last_present = sgl_prof_present;
    sgl_prof_last_total = total;

    sgl_prof_vertex = sgl_prof_dispatch = sgl_prof_raster = sgl_prof_present = 0;
    sgl_prof_present_copy = sgl_prof_present_xfer = sgl_prof_present_flush = 0;
    sgl_prof_draws = sgl_prof_tris = sgl_prof_frags = 0;
    sgl_dbg_mt_engaged = sgl_dbg_mt_cover_admit = 0;   /* per-frame engagement */
    { extern volatile unsigned long sgl_dbg_draw_skipped_transparent;
      sgl_dbg_draw_skipped_transparent = 0; }   /* per-frame transparent-layer skips */
    sgl_prof_mt_bin = sgl_prof_mt_release = sgl_prof_mt_mainbusy = sgl_prof_mt_wait = 0;
    sgl_prof_shade = 0;
    sgl_prof_frag_lanes = 0;
    sgl_prof_vs_gather = sgl_prof_vs_index = sgl_prof_vs_simt = sgl_prof_vs_scalar = sgl_prof_vs_cache = 0;
    for (int h = 0; h < SGL_PROF_MAXHARTS; ++h) { sgl_prof_hart_busy[h] = 0; sgl_prof_hart_tiles[h] = 0; }
}

/* Sample 1/64 raster batches and pooled flushes using high LCG bits,
 * independently on each worker. A pooled flush contributes shader/output
 * stages separately from its source rows' coverage/interpolation stages.
 * Each worker owns its slot; frame presentation runs after the worker join.
 * Timings are worker wall ticks, not additive frame latency or CPU cycles.
 * Triangle/row setup and profiler selection are outside these intervals.
 */
#if SGL_PARETO && defined(__riscv)
int sgl_pareto_enabled = 1;   /* compiled in only for BAREMETAL_RASTER_PARETO=ON diagnostic builds */
static struct { uint64_t bins[16][6]; } pareto_slots[16] __attribute__((aligned(64)));
static unsigned pareto_next;
static __thread unsigned pareto_slot, pareto_rng;
uint64_t *sgl_pareto_select(unsigned mask) {
    if (!pareto_slot) {
        pareto_slot = __atomic_fetch_add(&pareto_next,1,__ATOMIC_RELAXED)+1;
        pareto_rng = pareto_slot * 2654435761u;
    }
    pareto_rng = pareto_rng * 1664525u + 1013904223u;
    if ((pareto_rng >> 26) || pareto_slot > 16) return 0;
    uint64_t *p=pareto_slots[pareto_slot-1].bins[mask&15]; ++p[5]; return p;
}
void sgl_pareto_report(void) {
    if (!sgl_pareto_enabled) return;
    for (unsigned m=0;m<16;++m) {
        uint64_t sum[6]={0};
        for(unsigned h=0;h<16;++h) for(unsigned k=0;k<6;++k) {
            sum[k]+=pareto_slots[h].bins[m][k]; pareto_slots[h].bins[m][k]=0;
        }
        if(sum[5]) printf("[pareto] mask=%u samples=%lu coverage_us=%lu interp_us=%lu deriv_us=%lu shader_us=%lu output_us=%lu\n",
            m,(unsigned long)sum[5],(unsigned long)(timer_ns_from_ticks(sum[0])/1000),
            (unsigned long)(timer_ns_from_ticks(sum[1])/1000),(unsigned long)(timer_ns_from_ticks(sum[2])/1000),
            (unsigned long)(timer_ns_from_ticks(sum[3])/1000),(unsigned long)(timer_ns_from_ticks(sum[4])/1000));
    }
}
#else
void sgl_pareto_report(void) {}
#endif

/* ---- Frame/draw diagnostics (consolidated from sg_diag.c) ---- */
int sgl_diag_enabled = 0;
volatile unsigned long sgl_dbg_tile_refs = 0;
volatile unsigned long sgl_dbg_frame_no = 0;
volatile unsigned long sgl_dbg_draw_no = 0;
int sgl_dbg_draw_filter_enabled = 0;
int sgl_dbg_draw_frame_first = -1;
int sgl_dbg_draw_frame_last = -1;
int sgl_dbg_draw_first = -1;
int sgl_dbg_draw_last = -1;
int sgl_dbg_draw_detail = 0;

extern volatile unsigned long sgl_dbg_tris;
extern volatile unsigned long sgl_dbg_tris_onscreen;
extern volatile unsigned long sgl_dbg_frag_zpass;
extern volatile unsigned long sgl_dbg_frag_cmask0;
extern volatile unsigned long sgl_dbg_frag_shaded;
extern volatile unsigned long sgl_dbg_frag_shader_nonzero;
extern volatile unsigned long sgl_dbg_frag_store;
extern volatile unsigned long sgl_dbg_frag_store_nonzero;
extern volatile unsigned long sgl_dbg_frag_ow;
extern volatile unsigned long sgl_dbg_frag_ow_black;
extern volatile unsigned long sgl_dbg_shader_link_glsl;
extern volatile unsigned long sgl_dbg_shader_link_builtin;
extern volatile unsigned long sgl_dbg_shader_link_fail;
extern volatile unsigned long sgl_dbg_vs_simt;
extern volatile unsigned long sgl_dbg_vs_scalar;
extern volatile unsigned long sgl_dbg_vs_cache_hit;
extern volatile unsigned long sgl_dbg_vs_cache_miss;
extern volatile unsigned long sgl_dbg_tex2d_rvv;
extern volatile unsigned long sgl_dbg_tex2d_scalar;

static unsigned long sgl_diag_count_nonzero_rgb(const sgl_framebuffer *fb)
{
    unsigned long nonzero = 0;
    if (fb && fb->color) {
        long n = (long)fb->w * fb->h;
        for (long i = 0; i < n; i++)
            if (fb->color[i] & 0x00FFFFFFu) nonzero++;
    }
    return nonzero;
}

static void sgl_diag_reset_frame_counters(void)
{
    sgl_dbg_tris = 0;
    sgl_dbg_tris_onscreen = 0;
    sgl_dbg_frag_zpass = 0;
    sgl_dbg_frag_cmask0 = 0;
    sgl_dbg_frag_shaded = 0;
    sgl_dbg_frag_shader_nonzero = 0;
    sgl_dbg_frag_store = 0;
    sgl_dbg_frag_store_nonzero = 0;
    sgl_dbg_frag_ow = 0;
    sgl_dbg_frag_ow_black = 0;
    sgl_dbg_shader_link_glsl = 0;
    sgl_dbg_shader_link_builtin = 0;
    sgl_dbg_shader_link_fail = 0;
    sgl_dbg_draw_glsl = 0;
    sgl_dbg_draw_builtin = 0;
    sgl_dbg_draw_simt = 0;
    sgl_dbg_draw_scalar = 0;
    sgl_dbg_draw_fbo = 0;
    sgl_dbg_draw_default = 0;
    sgl_dbg_vs_simt = 0;
    sgl_dbg_vs_scalar = 0;
    sgl_dbg_vs_cache_hit = 0;
    sgl_dbg_vs_cache_miss = 0;
    sgl_dbg_tile_refs = 0;
    sgl_dbg_tex2d_rvv = 0;
    sgl_dbg_tex2d_scalar = 0;
    sgl_dbg_draw_no = 0;
}

void sgl_diag_draw_filter_set(int enabled, int frame_first, int frame_last,
                              int draw_first, int draw_last, int detail)
{
    sgl_dbg_draw_filter_enabled = enabled ? 1 : 0;
    sgl_dbg_draw_frame_first = frame_first;
    sgl_dbg_draw_frame_last = frame_last;
    sgl_dbg_draw_first = draw_first;
    sgl_dbg_draw_last = draw_last;
    sgl_dbg_draw_detail = detail;
    if (enabled) {
        sgl_diag_enabled = 1;
    }
}

unsigned long sgl_diag_note_draw(void)
{
    if (!sgl_diag_enabled && !sgl_dbg_draw_filter_enabled) {
        return 0;
    }
    return ++sgl_dbg_draw_no;
}

int sgl_diag_draw_selected(unsigned long draw_no)
{
    if (!sgl_dbg_draw_filter_enabled) return 0;
    if (sgl_dbg_draw_frame_first >= 0 && (long)sgl_dbg_frame_no < sgl_dbg_draw_frame_first) return 0;
    if (sgl_dbg_draw_frame_last >= 0 && (long)sgl_dbg_frame_no > sgl_dbg_draw_frame_last) return 0;
    if (sgl_dbg_draw_first >= 0 && (long)draw_no < sgl_dbg_draw_first) return 0;
    if (sgl_dbg_draw_last >= 0 && (long)draw_no > sgl_dbg_draw_last) return 0;
    return 1;
}

int sgl_diag_present_report(const sgl_framebuffer *fb, int capture_armed)
{
    if (!sgl_diag_enabled || !fb) {
        return 0;
    }

    unsigned long nonzero = sgl_diag_count_nonzero_rgb(fb);
    int auto_dump = capture_armed && sgl_dbg_tris_onscreen > 12000;

    printf("[diag] gl present %dx%d  tris=%lu  onscreen=%lu  nonblack_px=%lu%s\n",
           fb->w, fb->h, sgl_dbg_tris, sgl_dbg_tris_onscreen, nonzero,
           capture_armed ? "  (ARMED: dumping)" : "");
    if (sgl_dbg_frag_zpass || sgl_dbg_frag_shaded || sgl_dbg_frag_cmask0) {
        printf("[diag] frag zpass=%lu cmask0=%lu shaded=%lu shader_nz=%lu store=%lu store_nz=%lu  ow=%lu ow_black=%lu\n",
               sgl_dbg_frag_zpass, sgl_dbg_frag_cmask0, sgl_dbg_frag_shaded,
               sgl_dbg_frag_shader_nonzero, sgl_dbg_frag_store, sgl_dbg_frag_store_nonzero,
               sgl_dbg_frag_ow, sgl_dbg_frag_ow_black);
    }
    if (sgl_dbg_shader_link_glsl || sgl_dbg_shader_link_builtin || sgl_dbg_shader_link_fail ||
        sgl_dbg_draw_glsl || sgl_dbg_draw_builtin) {
        printf("[diag] shader link_glsl=%lu link_builtin=%lu link_fail=%lu draw_glsl=%lu draw_builtin=%lu simt=%lu scalar=%lu  draw_fbo=%lu draw_default=%lu\n",
               sgl_dbg_shader_link_glsl, sgl_dbg_shader_link_builtin, sgl_dbg_shader_link_fail,
               sgl_dbg_draw_glsl, sgl_dbg_draw_builtin, sgl_dbg_draw_simt, sgl_dbg_draw_scalar,
               sgl_dbg_draw_fbo, sgl_dbg_draw_default);
    }
    if (sgl_dbg_vs_simt || sgl_dbg_vs_scalar || sgl_dbg_vs_cache_hit || sgl_dbg_vs_cache_miss ||
        sgl_dbg_tile_refs || sgl_dbg_tex2d_rvv || sgl_dbg_tex2d_scalar) {
        printf("[diag] pipe vs_simt=%lu vs_scalar=%lu vs_cache_hit=%lu vs_cache_miss=%lu tile_refs=%lu tex2d_rvv=%lu tex2d_scalar=%lu\n",
               sgl_dbg_vs_simt, sgl_dbg_vs_scalar, sgl_dbg_vs_cache_hit, sgl_dbg_vs_cache_miss,
               sgl_dbg_tile_refs, sgl_dbg_tex2d_rvv, sgl_dbg_tex2d_scalar);
    }
    if (auto_dump) {
        printf("[diag] auto-dumping first world frame (onscreen=%lu nonblack=%lu)\n",
               sgl_dbg_tris_onscreen, nonzero);
    }
    sgl_diag_reset_frame_counters();
    sgl_dbg_frame_no++;
    return auto_dump;
}

/* ---- Nanosecond zone profiler (consolidated from sg_nsprof.c) ---- */
#if SGL_NSPROF

#if defined(SGL_BAREMETAL)
#  include "dos/boot/runtime.h"
#endif

#ifndef SGL_NSPROF_INTERVAL
#define SGL_NSPROF_INTERVAL 60
#endif
#define NSP_SLOTS   16          /* harts that can record; extras share the last */
#define NSP_BUCKETS 48          /* log2 histogram of raw counter deltas */

typedef struct {
    uint64_t calls, total, min, max;
    uint32_t hist[NSP_BUCKETS];
} nsp_zone;

typedef struct {
    nsp_zone z[SGZ_COUNT];
} __attribute__((aligned(64))) nsp_slot;   /* own cache lines per hart */

volatile int sg_nsprof_on = 0;
int sg_nsprof_use_cycle = 0;

static nsp_slot g_slot[NSP_SLOTS];
static int g_nslots;
static __thread int t_slot = -1;

static uint64_t g_clk_hz;        /* counter frequency used for ns conversion */
static int g_clk_calibrated;     /* 1: rdcycle rate measured against rdtime  */
static uint64_t g_ovh_ns;        /* measured cost of one empty zone          */
static int g_interval = SGL_NSPROF_INTERVAL;
static int g_frames;
static uint64_t g_wall0;
static int g_inited, g_legend_done;

static const char *const g_name[SGZ_COUNT] = {
#define SG_NSPROF_NAME(name, desc) #name,
    SG_NSPROF_ZONES(SG_NSPROF_NAME)
#undef SG_NSPROF_NAME
};
static const char *const g_desc[SGZ_COUNT] = {
#define SG_NSPROF_DESC(name, desc) desc,
    SG_NSPROF_ZONES(SG_NSPROF_DESC)
#undef SG_NSPROF_DESC
};

static inline int nsp_log2(uint64_t v)
{
    return v ? 63 - __builtin_clzll(v) : 0;
}

static uint64_t to_ns(uint64_t units)
{
    if (!g_clk_hz) return 0;
    return (uint64_t)(((unsigned __int128)units * 1000000000ull) / g_clk_hz);
}

void sg_nsprof_add(int zone, uint64_t delta)
{
    int s = t_slot;
    if (s < 0) {
        s = __atomic_fetch_add(&g_nslots, 1, __ATOMIC_RELAXED);
        if (s >= NSP_SLOTS) s = NSP_SLOTS - 1;
        t_slot = s;
    }
    nsp_zone *z = &g_slot[s].z[zone];
    if (!z->calls || delta < z->min) z->min = delta;
    if (delta > z->max) z->max = delta;
    z->calls++;
    z->total += delta;
    int b = nsp_log2(delta);
    z->hist[b < NSP_BUCKETS ? b : NSP_BUCKETS - 1]++;
}

#if defined(__riscv) && defined(SGL_BAREMETAL)
static inline uint64_t rd_time(void) { uint64_t v; __asm__ __volatile__("rdtime %0" : "=r"(v)); return v; }
static inline uint64_t rd_cycle(void) { uint64_t v; __asm__ __volatile__("rdcycle %0" : "=r"(v)); return v; }
#endif

static void nsp_calibrate(void)
{
#if defined(__riscv) && defined(SGL_BAREMETAL)
    uint64_t tb = timer_hz();
    sg_nsprof_use_cycle = boot_rv_isa.cycle;
    g_clk_hz = tb;
    if (sg_nsprof_use_cycle && tb) {
        /* 5 ms against the DTB timebase: long enough that the +-1 tick edge
         * error is <0.1% at 10 MHz, short enough not to matter at boot. */
        uint64_t win = tb / 200 ? tb / 200 : 1;
        uint64_t t0 = rd_time();
        while (rd_time() == t0) { }           /* align to a tick edge */
        t0 = rd_time();
        uint64_t c0 = rd_cycle();
        uint64_t t1;
        do { t1 = rd_time(); } while (t1 - t0 < win);
        uint64_t c1 = rd_cycle();
        uint64_t hz = (uint64_t)(((unsigned __int128)(c1 - c0) * tb) / (t1 - t0));
        if (hz > tb) { g_clk_hz = hz; g_clk_calibrated = 1; }
        else sg_nsprof_use_cycle = 0;   /* counter frozen/slow: rdtime is better */
    }
#else
    g_clk_hz = 1000000000ull;           /* host clock_gettime is already ns */
#endif
    /* Cost of one empty zone, recorded into a scratch zone then discarded. */
    sg_nsprof_on = 1;
    enum { N = 2000 };
    uint64_t a = sg_nsprof_stamp();
    for (int i = 0; i < N; i++) { SG_NSZ_SCOPE(draw); }
    uint64_t b = sg_nsprof_stamp();
    g_ovh_ns = to_ns((b - a) / N);
    for (int s = 0; s < NSP_SLOTS; s++)
        for (int z = 0; z < SGZ_COUNT; z++) {
            nsp_zone *p = &g_slot[s].z[z];
            p->calls = p->total = p->min = p->max = 0;
            for (int k = 0; k < NSP_BUCKETS; k++) p->hist[k] = 0;
        }
}

void sg_nsprof_set_interval(int frames) { g_interval = frames > 0 ? frames : 1; }

static const char *nsp_isa(void)
{
#if defined(__riscv_zicond) && defined(__riscv_zba) && defined(__riscv_vector)
    return "rva23s64";
#elif defined(__riscv_vector)
    return "rv64gcv";
#elif defined(__riscv)
    return "rv64gc";
#else
    return "host";
#endif
}

static unsigned long nsp_vlen(void)
{
#if defined(SGL_BAREMETAL)
    return rv_get_platform_caps()->vlenb * 8ul;
#elif defined(__riscv_v_min_vlen)
    return __riscv_v_min_vlen;
#else
    return 0;
#endif
}

static uint64_t hist_pct_ns(const uint32_t *h, uint64_t calls, unsigned pct)
{
    uint64_t want = (calls * pct + 99) / 100, acc = 0;
    for (int b = 0; b < NSP_BUCKETS; b++) {
        acc += h[b];
        if (acc >= want) return to_ns(b >= 63 ? ~0ull : (2ull << b) - 1);  /* bucket upper bound */
    }
    return 0;
}

/* In-process tile A/B (sg_mt.h). Weak so test payloads that link
 * the profiler without the MT scheduler still build. */
extern int sgl_mt_tile_ab __attribute__((weak));
extern int sgl_mt_tile_ab_phase __attribute__((weak));
static uint64_t g_last_present;

static void nsp_report(void)
{
    uint64_t now = sg_nsprof_stamp();
    uint64_t wall_ns = to_ns(now - g_wall0);
    nsp_zone sum[SGZ_COUNT];
    int nslots = g_nslots < NSP_SLOTS ? g_nslots : NSP_SLOTS;
    for (int z = 0; z < SGZ_COUNT; z++) {
        nsp_zone *o = &sum[z];
        o->calls = o->total = o->max = 0; o->min = ~0ull;
        for (int k = 0; k < NSP_BUCKETS; k++) o->hist[k] = 0;
        for (int s = 0; s < nslots; s++) {
            nsp_zone *p = &g_slot[s].z[z];
            if (!p->calls) continue;
            o->calls += p->calls; o->total += p->total;
            if (p->min < o->min) o->min = p->min;
            if (p->max > o->max) o->max = p->max;
            for (int k = 0; k < NSP_BUCKETS; k++) o->hist[k] += p->hist[k];
            p->calls = p->total = p->min = p->max = 0;
            for (int k = 0; k < NSP_BUCKETS; k++) p->hist[k] = 0;
        }
    }
    if (!g_legend_done) {
        g_legend_done = 1;
        for (int z = 0; z < SGZ_COUNT; z++)
            printf("[nsprof-zone] %s: %s\n", g_name[z], g_desc[z]);
    }
    printf("[nsprof] frames=%d wall_us=%lu vlen=%lu lanes=%d isa=%s harts=%d "
           "clock=%s@%lu.%03luMHz%s ovh_ns=%lu\n",
           g_frames, (unsigned long)(wall_ns / 1000), nsp_vlen(), (int)SGL_SIMT_LANES,
           nsp_isa(), nslots, sg_nsprof_use_cycle ? "cycle" : "time",
           (unsigned long)(g_clk_hz / 1000000ull), (unsigned long)((g_clk_hz / 1000ull) % 1000ull),
           g_clk_calibrated ? "(cal)" : "", (unsigned long)g_ovh_ns);
#if defined(SGL_SIMT_LANES)
    if (&sgl_mt_tile_ab && sgl_mt_tile_ab == 1)
        printf("[nsprof-tileab] base=%dx%d alt=%dx%d (alternating per frame)\n",
               (int)SGL_MT_TILE_W, (int)SGL_MT_TILE_H, (int)SGL_MT_TILE_AB_W, (int)SGL_MT_TILE_AB_H);
    else if (&sgl_mt_tile_ab && sgl_mt_tile_ab == 2)
        printf("[nsprof-tileab] base=LPT-claim-order alt=row-major-claim-order (alternating per frame)\n");
    else if (&sgl_mt_tile_ab && sgl_mt_tile_ab == 3)
        printf("[nsprof-tileab] base=all-harts alt=half-harts (alternating per frame)\n");
    else if (&sgl_mt_tile_ab && sgl_mt_tile_ab == 4)
        printf("[nsprof-tileab] base=fb-gate-2tiles/8refs alt=fb-gate-24tiles/512refs (alternating per frame)\n");
    else if (&sgl_mt_tile_ab && sgl_mt_tile_ab == 5)
        printf("[nsprof-tileab] base=vs-mt-64verts alt=vs-mt-256verts (alternating per frame)\n");
    else if (&sgl_mt_tile_ab && sgl_mt_tile_ab == 6)
        printf("[nsprof-tileab] base=clip-across-harts alt=clip-one-hart (alternating per frame)\n");
    else if (&sgl_mt_tile_ab && sgl_mt_tile_ab == 7)
        printf("[nsprof-tileab] base=async-overlapped-flush alt=sync-flush-only (alternating per frame)\n");
    else if (&sgl_mt_tile_ab && sgl_mt_tile_ab == 9)
        printf("[nsprof-tileab] base=depth-stencil-m8 alt=depth-stencil-m2 (alternating per frame)\n");
#endif
    /* Largest total first: the top lines are where the time went. */
    int order[SGZ_COUNT];
    for (int z = 0; z < SGZ_COUNT; z++) order[z] = z;
    for (int i = 1; i < SGZ_COUNT; i++)
        for (int j = i; j > 0 && sum[order[j]].total > sum[order[j - 1]].total; j--) {
            int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t;
        }
    for (int i = 0; i < SGZ_COUNT; i++) {
        nsp_zone *o = &sum[order[i]];
        if (!o->calls) continue;
        uint64_t tot = to_ns(o->total);
        unsigned long pct10 = wall_ns ? (unsigned long)((tot * 1000ull) / wall_ns) : 0;
        printf("[nsprof] zone=%s calls=%lu total_us=%lu avg_ns=%lu min_ns=%lu "
               "p50_ns<=%lu p99_ns<=%lu max_ns=%lu pct_wall=%lu.%lu\n",
               g_name[order[i]], (unsigned long)o->calls, (unsigned long)(tot / 1000),
               (unsigned long)(tot / o->calls), (unsigned long)to_ns(o->min),
               (unsigned long)hist_pct_ns(o->hist, o->calls, 50),
               (unsigned long)hist_pct_ns(o->hist, o->calls, 99),
               (unsigned long)to_ns(o->max), pct10 / 10, pct10 % 10);
    }
    g_wall0 = sg_nsprof_stamp();
}


void sg_nsprof_frame(void)
{
    if (!g_inited) {
        g_inited = 1;
        nsp_calibrate();          /* leaves sg_nsprof_on = 1 */
        g_wall0 = sg_nsprof_stamp();
        g_last_present = g_wall0;
        g_frames = 0;
        return;                   /* first frame was untimed: start clean */
    }
    if (&sgl_mt_tile_ab && sgl_mt_tile_ab && &sgl_mt_tile_ab_phase) {
        /* The frame that just presented was rendered under the current phase:
         * charge its present-to-present time there, then flip for the next. */
        uint64_t now = sg_nsprof_stamp();
        sg_nsprof_add((sgl_mt_tile_ab_phase & 1) ? SGZ_ab_frame_alt : SGZ_ab_frame_base,
                      now - g_last_present);
        /* One line per frame so the analysis can pair each frame with its
         * neighbour (other phase) and take the median ratio: host-load drift
         * slower than two frames cancels. */
        printf("[nsprof-ab] f=%d phase=%d us=%lu\n", sgl_mt_tile_ab_phase,
               sgl_mt_tile_ab_phase & 1, (unsigned long)(to_ns(now - g_last_present) / 1000));
        g_last_present = now;
        sgl_mt_tile_ab_phase++;
    }
    if (++g_frames >= g_interval) {
        nsp_report();
        g_frames = 0;
    }
}

#endif /* SGL_NSPROF */

/* ---- On-screen HUD overlay (consolidated from sg_overlay.c) ---- */
/* 7x14 monospace bitmap font (consolidated from sg_overlay_font.h). */
#define SGL_FONT_W     7
#define SGL_FONT_H     14
#define SGL_FONT_FIRST 32
#define SGL_FONT_LAST  126

static const unsigned char sgl_font_bits[95][14] = {
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* 'space' */
    { 0x00, 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x00, 0x10, 0x18, 0x00, 0x00, 0x00 },  /* '!' */
    { 0x00, 0x28, 0x28, 0x28, 0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* '\"' */
    { 0x00, 0x00, 0x34, 0x34, 0xfe, 0x6c, 0x2c, 0x6c, 0xfe, 0x48, 0x48, 0x00, 0x00, 0x00 },  /* '#' */
    { 0x00, 0x10, 0x3c, 0x7c, 0x40, 0x60, 0x38, 0x0c, 0x06, 0x4c, 0x78, 0x10, 0x10, 0x00 },  /* '$' */
    { 0x00, 0x00, 0xe6, 0xb4, 0xbc, 0xf8, 0x10, 0x3e, 0x2a, 0x6a, 0x4e, 0x00, 0x00, 0x00 },  /* '%' */
    { 0x00, 0x00, 0x78, 0x48, 0x48, 0x78, 0x74, 0x5c, 0xcc, 0xcc, 0x7e, 0x00, 0x00, 0x00 },  /* '&' */
    { 0x00, 0x10, 0x10, 0x10, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* ''' */
    { 0x00, 0x08, 0x18, 0x30, 0x30, 0x20, 0x20, 0x20, 0x20, 0x20, 0x30, 0x18, 0x08, 0x00 },  /* '(' */
    { 0x00, 0x20, 0x30, 0x18, 0x08, 0x0c, 0x0c, 0x0c, 0x0c, 0x08, 0x18, 0x10, 0x30, 0x00 },  /* ')' */
    { 0x00, 0x00, 0x10, 0x54, 0x7c, 0x38, 0x2c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* '*' */
    { 0x00, 0x00, 0x00, 0x00, 0x10, 0x10, 0x7c, 0x7e, 0x10, 0x10, 0x00, 0x00, 0x00, 0x00 },  /* '+' */
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x30, 0x00 },  /* ',' */
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x38, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* '-' */
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00 },  /* '.' */
    { 0x00, 0x04, 0x0c, 0x0c, 0x08, 0x18, 0x18, 0x10, 0x30, 0x30, 0x20, 0x60, 0x60, 0x40 },  /* '/' */
    { 0x00, 0x00, 0x3c, 0x64, 0x46, 0x56, 0x5e, 0x46, 0x46, 0x64, 0x3c, 0x00, 0x00, 0x00 },  /* '0' */
    { 0x00, 0x00, 0x18, 0x38, 0x58, 0x18, 0x18, 0x18, 0x18, 0x18, 0x7c, 0x00, 0x00, 0x00 },  /* '1' */
    { 0x00, 0x00, 0x7c, 0x44, 0x04, 0x0c, 0x08, 0x10, 0x20, 0x60, 0x7e, 0x00, 0x00, 0x00 },  /* '2' */
    { 0x00, 0x00, 0x7c, 0x04, 0x04, 0x1c, 0x1c, 0x04, 0x06, 0x04, 0x7c, 0x00, 0x00, 0x00 },  /* '3' */
    { 0x00, 0x00, 0x0c, 0x1c, 0x3c, 0x2c, 0x4c, 0x4c, 0xfe, 0x0c, 0x0c, 0x00, 0x00, 0x00 },  /* '4' */
    { 0x00, 0x00, 0x3c, 0x20, 0x20, 0x70, 0x3c, 0x04, 0x06, 0x04, 0x7c, 0x00, 0x00, 0x00 },  /* '5' */
    { 0x00, 0x00, 0x1c, 0x30, 0x60, 0x78, 0x7c, 0x46, 0x46, 0x64, 0x3c, 0x00, 0x00, 0x00 },  /* '6' */
    { 0x00, 0x00, 0x7e, 0x04, 0x0c, 0x08, 0x18, 0x10, 0x10, 0x30, 0x30, 0x00, 0x00, 0x00 },  /* '7' */
    { 0x00, 0x00, 0x3c, 0x44, 0x44, 0x6c, 0x3c, 0x44, 0x46, 0x46, 0x7c, 0x00, 0x00, 0x00 },  /* '8' */
    { 0x00, 0x00, 0x7c, 0x44, 0x46, 0x46, 0x7e, 0x14, 0x04, 0x1c, 0x70, 0x00, 0x00, 0x00 },  /* '9' */
    { 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00 },  /* ':' */
    { 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x30, 0x00 },  /* ';' */
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x1c, 0x70, 0x60, 0x38, 0x0e, 0x00, 0x00, 0x00, 0x00 },  /* '<' */
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x7e, 0x00, 0x00, 0x7e, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* '=' */
    { 0x00, 0x00, 0x00, 0x00, 0x40, 0x70, 0x1c, 0x0e, 0x38, 0x60, 0x00, 0x00, 0x00, 0x00 },  /* '>' */
    { 0x00, 0x00, 0x7c, 0x0c, 0x0c, 0x08, 0x10, 0x10, 0x00, 0x10, 0x30, 0x00, 0x00, 0x00 },  /* '?' */
    { 0x00, 0x00, 0x3c, 0x66, 0x46, 0x5e, 0x52, 0xd2, 0x52, 0x5e, 0x64, 0x30, 0x1c, 0x00 },  /* '@' */
    { 0x00, 0x00, 0x18, 0x38, 0x28, 0x6c, 0x64, 0x7c, 0x7e, 0xc6, 0x82, 0x00, 0x00, 0x00 },  /* 'A' */
    { 0x00, 0x00, 0x78, 0x4c, 0x44, 0x4c, 0x7c, 0x44, 0x46, 0x44, 0x7c, 0x00, 0x00, 0x00 },  /* 'B' */
    { 0x00, 0x00, 0x3e, 0x60, 0x40, 0x40, 0x40, 0x40, 0x40, 0x60, 0x3e, 0x00, 0x00, 0x00 },  /* 'C' */
    { 0x00, 0x00, 0x78, 0x4c, 0x46, 0x46, 0x46, 0x46, 0x46, 0x4c, 0x78, 0x00, 0x00, 0x00 },  /* 'D' */
    { 0x00, 0x00, 0x7e, 0x60, 0x60, 0x60, 0x7c, 0x60, 0x60, 0x60, 0x7e, 0x00, 0x00, 0x00 },  /* 'E' */
    { 0x00, 0x00, 0x7e, 0x60, 0x60, 0x60, 0x7c, 0x60, 0x60, 0x60, 0x60, 0x00, 0x00, 0x00 },  /* 'F' */
    { 0x00, 0x00, 0x3e, 0x60, 0x40, 0x40, 0x40, 0x46, 0x46, 0x66, 0x3e, 0x00, 0x00, 0x00 },  /* 'G' */
    { 0x00, 0x00, 0xc6, 0xc6, 0xc6, 0xc6, 0xfe, 0xc6, 0xc6, 0xc6, 0xc6, 0x00, 0x00, 0x00 },  /* 'H' */
    { 0x00, 0x00, 0x7c, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x7c, 0x00, 0x00, 0x00 },  /* 'I' */
    { 0x00, 0x00, 0x3c, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0c, 0x78, 0x00, 0x00, 0x00 },  /* 'J' */
    { 0x00, 0x00, 0x46, 0x4c, 0x58, 0x70, 0x70, 0x58, 0x4c, 0x46, 0x46, 0x00, 0x00, 0x00 },  /* 'K' */
    { 0x00, 0x00, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7e, 0x00, 0x00, 0x00 },  /* 'L' */
    { 0x00, 0x00, 0x64, 0x6c, 0x6e, 0x7e, 0x5e, 0xd6, 0xc6, 0xc6, 0xc2, 0x00, 0x00, 0x00 },  /* 'M' */
    { 0x00, 0x00, 0x46, 0x66, 0x76, 0x56, 0x5e, 0x4e, 0x4e, 0x4e, 0x46, 0x00, 0x00, 0x00 },  /* 'N' */
    { 0x00, 0x00, 0x7c, 0x44, 0xc6, 0xc2, 0xc2, 0xc2, 0xc6, 0x44, 0x3c, 0x00, 0x00, 0x00 },  /* 'O' */
    { 0x00, 0x00, 0x7c, 0x46, 0x46, 0x46, 0x7c, 0x78, 0x40, 0x40, 0x40, 0x00, 0x00, 0x00 },  /* 'P' */
    { 0x00, 0x00, 0x7c, 0x44, 0xc6, 0xc2, 0xc2, 0xc2, 0xc6, 0x46, 0x3c, 0x18, 0x0c, 0x00 },  /* 'Q' */
    { 0x00, 0x00, 0x78, 0x44, 0x44, 0x44, 0x7c, 0x78, 0x4c, 0x44, 0x46, 0x00, 0x00, 0x00 },  /* 'R' */
    { 0x00, 0x00, 0x3c, 0x60, 0x40, 0x60, 0x38, 0x0c, 0x06, 0x04, 0x7c, 0x00, 0x00, 0x00 },  /* 'S' */
    { 0x00, 0x00, 0xfe, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x00, 0x00, 0x00 },  /* 'T' */
    { 0x00, 0x00, 0x46, 0x46, 0x46, 0x46, 0x46, 0x46, 0x46, 0x44, 0x7c, 0x00, 0x00, 0x00 },  /* 'U' */
    { 0x00, 0x00, 0xc2, 0xc6, 0x46, 0x44, 0x64, 0x2c, 0x28, 0x38, 0x18, 0x00, 0x00, 0x00 },  /* 'V' */
    { 0x00, 0x00, 0xc2, 0xc6, 0xc6, 0xd6, 0x5e, 0x7e, 0x6e, 0x6c, 0x64, 0x00, 0x00, 0x00 },  /* 'W' */
    { 0x00, 0x00, 0x46, 0x64, 0x28, 0x38, 0x18, 0x38, 0x6c, 0x44, 0xc6, 0x00, 0x00, 0x00 },  /* 'X' */
    { 0x00, 0x00, 0xc2, 0x46, 0x64, 0x2c, 0x38, 0x10, 0x10, 0x10, 0x10, 0x00, 0x00, 0x00 },  /* 'Y' */
    { 0x00, 0x00, 0x7e, 0x04, 0x0c, 0x18, 0x10, 0x30, 0x20, 0x60, 0x7e, 0x00, 0x00, 0x00 },  /* 'Z' */
    { 0x00, 0x3c, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x38, 0x38 },  /* '[' */
    { 0x00, 0x60, 0x60, 0x20, 0x30, 0x30, 0x10, 0x10, 0x18, 0x08, 0x08, 0x0c, 0x04, 0x04 },  /* '\\' */
    { 0x00, 0x38, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x38, 0x38 },  /* ']' */
    { 0x00, 0x00, 0x18, 0x38, 0x2c, 0x44, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* '^' */
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfe, 0xfe },  /* '_' */
    { 0x00, 0x30, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* '`' */
    { 0x00, 0x00, 0x00, 0x00, 0x3c, 0x04, 0x04, 0x7c, 0x44, 0x44, 0x7c, 0x00, 0x00, 0x00 },  /* 'a' */
    { 0x00, 0x40, 0x40, 0x40, 0x78, 0x6c, 0x46, 0x46, 0x46, 0x44, 0x7c, 0x00, 0x00, 0x00 },  /* 'b' */
    { 0x00, 0x00, 0x00, 0x00, 0x3c, 0x60, 0x40, 0x40, 0x40, 0x60, 0x3e, 0x00, 0x00, 0x00 },  /* 'c' */
    { 0x00, 0x04, 0x04, 0x04, 0x3c, 0x64, 0x44, 0xc4, 0x44, 0x64, 0x3c, 0x00, 0x00, 0x00 },  /* 'd' */
    { 0x00, 0x00, 0x00, 0x00, 0x3c, 0x64, 0x46, 0xfe, 0x40, 0x60, 0x3c, 0x00, 0x00, 0x00 },  /* 'e' */
    { 0x00, 0x1e, 0x30, 0x30, 0x7c, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x00, 0x00, 0x00 },  /* 'f' */
    { 0x00, 0x00, 0x00, 0x00, 0x3c, 0x64, 0x44, 0xc4, 0x44, 0x6c, 0x3c, 0x04, 0x7c, 0x30 },  /* 'g' */
    { 0x00, 0x40, 0x40, 0x40, 0x78, 0x4c, 0x44, 0x44, 0x44, 0x44, 0x44, 0x00, 0x00, 0x00 },  /* 'h' */
    { 0x00, 0x30, 0x30, 0x00, 0x70, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1e, 0x00, 0x00, 0x00 },  /* 'i' */
    { 0x00, 0x08, 0x18, 0x00, 0x3c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x78, 0x30 },  /* 'j' */
    { 0x00, 0x40, 0x40, 0x40, 0x44, 0x4c, 0x78, 0x70, 0x58, 0x4c, 0x46, 0x00, 0x00, 0x00 },  /* 'k' */
    { 0x00, 0x70, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1e, 0x00, 0x00, 0x00 },  /* 'l' */
    { 0x00, 0x00, 0x00, 0x00, 0x7c, 0xd6, 0xd2, 0xd2, 0xd2, 0xc2, 0xc2, 0x00, 0x00, 0x00 },  /* 'm' */
    { 0x00, 0x00, 0x00, 0x00, 0x78, 0x4c, 0x44, 0x44, 0x44, 0x44, 0x44, 0x00, 0x00, 0x00 },  /* 'n' */
    { 0x00, 0x00, 0x00, 0x00, 0x38, 0x6c, 0x46, 0xc6, 0x46, 0x64, 0x3c, 0x00, 0x00, 0x00 },  /* 'o' */
    { 0x00, 0x00, 0x00, 0x00, 0x78, 0x4c, 0x46, 0x46, 0x46, 0x44, 0x7c, 0x40, 0x40, 0x40 },  /* 'p' */
    { 0x00, 0x00, 0x00, 0x00, 0x3c, 0x64, 0x44, 0xc4, 0x44, 0x64, 0x3c, 0x04, 0x04, 0x04 },  /* 'q' */
    { 0x00, 0x00, 0x00, 0x00, 0x3c, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x00, 0x00, 0x00 },  /* 'r' */
    { 0x00, 0x00, 0x00, 0x00, 0x3c, 0x60, 0x60, 0x38, 0x0c, 0x04, 0x7c, 0x00, 0x00, 0x00 },  /* 's' */
    { 0x00, 0x00, 0x30, 0x30, 0x7c, 0x30, 0x30, 0x30, 0x30, 0x30, 0x1e, 0x00, 0x00, 0x00 },  /* 't' */
    { 0x00, 0x00, 0x00, 0x00, 0x44, 0x44, 0x44, 0x44, 0x44, 0x64, 0x3c, 0x00, 0x00, 0x00 },  /* 'u' */
    { 0x00, 0x00, 0x00, 0x00, 0xc6, 0x46, 0x64, 0x6c, 0x28, 0x38, 0x18, 0x00, 0x00, 0x00 },  /* 'v' */
    { 0x00, 0x00, 0x00, 0x00, 0x82, 0xc2, 0xd2, 0x5e, 0x6e, 0x6c, 0x64, 0x00, 0x00, 0x00 },  /* 'w' */
    { 0x00, 0x00, 0x00, 0x00, 0x44, 0x6c, 0x38, 0x18, 0x38, 0x6c, 0x46, 0x00, 0x00, 0x00 },  /* 'x' */
    { 0x00, 0x00, 0x00, 0x00, 0x46, 0x46, 0x64, 0x24, 0x3c, 0x18, 0x18, 0x10, 0x70, 0x40 },  /* 'y' */
    { 0x00, 0x00, 0x00, 0x00, 0x7c, 0x0c, 0x18, 0x10, 0x30, 0x60, 0x7c, 0x00, 0x00, 0x00 },  /* 'z' */
    { 0x00, 0x1c, 0x10, 0x10, 0x10, 0x10, 0x30, 0x70, 0x10, 0x10, 0x10, 0x10, 0x1c, 0x0c },  /* '{' */
    { 0x00, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10 },  /* '|' */
    { 0x00, 0x70, 0x18, 0x18, 0x18, 0x18, 0x0c, 0x0c, 0x18, 0x18, 0x18, 0x18, 0x70, 0x60 },  /* '}' */
    { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x72, 0x5c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },  /* '~' */
};

/* ---- state --------------------------------------------------------------- */

static int g_enabled;
static int g_scale = 1;
static int g_corner = SGL_OVERLAY_TOP_LEFT;
static int g_prof_was_enabled;   /* restored on disable */

static uint64_t g_last_ticks;
static uint64_t g_frame_ns;      /* EMA-smoothed frame time */
static uint64_t g_min_ns, g_max_ns;
static unsigned g_window;        /* frames since min/max were reset */
static uint64_t g_hud_ns;        /* cost of drawing the overlay itself */

static struct { const char *name; long value; } g_stats[SGL_OVERLAY_MAX_STATS];
static int g_nstats;

/* Shader-program registry totals, owned by glsl.c (populated when
 * glsl_link_dump is on, which sgl_overlay_enable turns on). */
extern void glsl_dbg_workload_totals(int *nprogs, int *nkernel,
                                     unsigned long *frags_kernel,
                                     unsigned long *frags_vm);
extern int glsl_link_dump;

/* Vertex-stage per-path vertex counts (reset each frame by sg_prof). */
extern volatile unsigned long sgl_prof_vs_simt_verts;
extern volatile unsigned long sgl_prof_vs_kernel_verts;
extern volatile unsigned long sgl_prof_vs_scalar_verts;

extern unsigned long dos_heap_committed_bytes(void) __attribute__((weak));
extern unsigned long dos_heap_capacity_bytes(void) __attribute__((weak));

void sgl_overlay_enable(int on)
{
    on = on ? 1 : 0;
    if (on == g_enabled) return;
    if (on) {
        /* Every count the overlay shows is accumulated under sgl_prof_enabled,
         * so the overlay is useless without it. Quiet, because the serial
         * [rprof] block is ~8 lines a frame and would drown the console the
         * moment anyone turned on a *visual* readout. */
        g_prof_was_enabled = sgl_prof_enabled;
        sgl_prof_enabled = 1;
        sgl_prof_quiet = 1;
        glsl_link_dump = 1;      /* per-program kernel/VM fragment attribution */
        g_last_ticks = 0;
        g_min_ns = 0; g_max_ns = 0; g_window = 0;
    } else {
        sgl_prof_enabled = g_prof_was_enabled;
        sgl_prof_quiet = 0;
    }
    g_enabled = on;
}

int sgl_overlay_enabled(void) { return g_enabled; }

void sgl_overlay_set_scale(int scale)
{
    if (scale < 1) scale = 1;
    if (scale > 4) scale = 4;
    g_scale = scale;
}

void sgl_overlay_set_corner(int corner)
{
    if (corner < 0 || corner > SGL_OVERLAY_BOTTOM_RIGHT) corner = SGL_OVERLAY_TOP_LEFT;
    g_corner = corner;
}

void sgl_overlay_set_stat(const char *name, long value)
{
    if (!name) return;
    for (int i = 0; i < g_nstats; ++i) {
        if (g_stats[i].name == name || !strcmp(g_stats[i].name, name)) {
            g_stats[i].value = value;
            return;
        }
    }
    if (g_nstats >= SGL_OVERLAY_MAX_STATS) return;
    g_stats[g_nstats].name = name;
    g_stats[g_nstats].value = value;
    ++g_nstats;
}

/* ---- pixel plumbing ------------------------------------------------------ */

/* Colour buffer is RGBA8 stored little-endian as 0xAABBGGRR. */
#define RGB(r, g, b) ((uint32_t)0xff000000u | ((uint32_t)(b) << 16) | \
                      ((uint32_t)(g) << 8) | (uint32_t)(r))

/* Darken a block so light-on-dark text stays readable over any scene. Cheap
 * shift-based 25% keep, no blend unit involved. */
static void panel(sgl_framebuffer *fb, int x0, int y0, int w, int h)
{
    if (x0 < 0) { w += x0; x0 = 0; }
    if (y0 < 0) { h += y0; y0 = 0; }
    if (x0 + w > fb->w) w = fb->w - x0;
    if (y0 + h > fb->h) h = fb->h - y0;
    for (int y = 0; y < h; ++y) {
        uint32_t *row = fb->color + (size_t)(y0 + y) * fb->w + x0;
        for (int x = 0; x < w; ++x) {
            uint32_t c = row[x];
            row[x] = 0xff000000u | (((c >> 2) & 0x003f3f3fu));
        }
    }
}

static void glyph(sgl_framebuffer *fb, int px, int py, unsigned char ch, uint32_t col)
{
    if (ch < SGL_FONT_FIRST || ch > SGL_FONT_LAST) ch = '?';
    const unsigned char *bits = sgl_font_bits[ch - SGL_FONT_FIRST];
    const int s = g_scale;
    for (int y = 0; y < SGL_FONT_H; ++y) {
        unsigned b = bits[y];
        if (!b) continue;
        for (int x = 0; x < SGL_FONT_W; ++x) {
            if (!(b & (0x80u >> x))) continue;
            for (int sy = 0; sy < s; ++sy) {
                int fy = py + y * s + sy;
                if (fy < 0 || fy >= fb->h) continue;
                uint32_t *row = fb->color + (size_t)fy * fb->w;
                for (int sx = 0; sx < s; ++sx) {
                    int fx = px + x * s + sx;
                    if (fx >= 0 && fx < fb->w) row[fx] = col;
                }
            }
        }
    }
}

static void text(sgl_framebuffer *fb, int px, int py, const char *s, uint32_t col)
{
    for (; *s; ++s) {
        glyph(fb, px, py, (unsigned char)*s, col);
        px += SGL_FONT_W * g_scale;
    }
}

/* ---- formatting ----------------------------------------------------------
 * The bare-metal printf has no %f, and the profiler's convention is to split
 * fixed-point into two integers rather than pretend otherwise. Same here. */

#define NS_MS_A(ns) (unsigned long)((ns) / 1000000ull)
#define NS_MS_B(ns) (unsigned long)(((ns) / 1000ull) % 1000ull)

/* Thousands/millions with one decimal, so 5-million-fragment frames stay
 * readable in a fixed-width column. */
static void count_str(char *buf, int n, unsigned long v)
{
    if (v >= 1000000ul)
        snprintf(buf, n, "%lu.%luM", v / 1000000ul, (v / 100000ul) % 10ul);
    else if (v >= 10000ul)
        snprintf(buf, n, "%lu.%luk", v / 1000ul, (v / 100ul) % 10ul);
    else
        snprintf(buf, n, "%lu", v);
}

static unsigned long pct(uint64_t part, uint64_t whole)
{
    return whole ? (unsigned long)(part * 100ull / whole) : 0ul;
}

/* ---- the HUD ------------------------------------------------------------- */

#define MAXLINE 72
#define MAXROWS 14

void sgl_overlay_draw(sgl_framebuffer *fb)
{
    if (!g_enabled || !fb || !fb->color) return;

    uint64_t t_begin = timer_ticks();

    /* Frame pacing. Measured present-to-present, which is what "fps" means to
     * anyone reading it -- not the sum of the stage timers, which excludes
     * whatever the application did between frames. */
    if (g_last_ticks) {
        uint64_t dns = timer_ns_from_ticks(t_begin - g_last_ticks);
        /* EMA (7/8 old + 1/8 new) so the number is readable rather than
         * flickering, but min/max below preserve the spikes it hides. */
        g_frame_ns = g_frame_ns ? (g_frame_ns * 7 + dns) / 8 : dns;
        if (!g_min_ns || dns < g_min_ns) g_min_ns = dns;
        if (dns > g_max_ns) g_max_ns = dns;
        if (++g_window >= 120) { g_min_ns = 0; g_max_ns = 0; g_window = 0; }
    }
    g_last_ticks = t_begin;

    char rows[MAXROWS][MAXLINE];
    int  n = 0;
    char a[16], b[16], c[16];

    /* --- frame pacing --- */
    {
        /* Two decimals, not one. Under TCG a frame takes seconds, so fps is well
         * below 1 and a single decimal truncates every real reading to "0.0".
         * 100*1e9/ns keeps 0.01 fps resolution and still cannot overflow: at
         * 1us/frame it is 1e8, far inside unsigned long. */
        unsigned long fps100 = g_frame_ns ? (unsigned long)(100000000000ull / g_frame_ns) : 0;
        snprintf(rows[n++], MAXLINE, "softgles2 %dx%d  hud %lu.%03lums",
                 fb->w, fb->h, NS_MS_A(g_hud_ns), NS_MS_B(g_hud_ns));
        snprintf(rows[n++], MAXLINE, "fps %lu.%02lu  frame %lu.%03lums",
                 fps100 / 100, fps100 % 100, NS_MS_A(g_frame_ns), NS_MS_B(g_frame_ns));
        snprintf(rows[n++], MAXLINE, "  min %lu.%03lu  max %lu.%03lums",
                 NS_MS_A(g_min_ns), NS_MS_B(g_min_ns),
                 NS_MS_A(g_max_ns), NS_MS_B(g_max_ns));
    }

    /* --- geometry --- */
    {
        unsigned long verts = (unsigned long)(sgl_prof_vs_simt_verts +
                                              sgl_prof_vs_kernel_verts +
                                              sgl_prof_vs_scalar_verts);
        count_str(a, sizeof a, (unsigned long)sgl_prof_draws);
        count_str(b, sizeof b, (unsigned long)sgl_prof_tris);
        count_str(c, sizeof c, verts);
        snprintf(rows[n++], MAXLINE, "draws %s  tris %s  verts %s", a, b, c);
    }

    /* --- fragments --- */
    {
        count_str(a, sizeof a, (unsigned long)sgl_prof_frags);
        count_str(b, sizeof b, (unsigned long)sgl_prof_frag_lanes);
        /* occupancy = useful lanes / executed lanes. A low number means the
         * SIMT batches are running mostly-masked-off and the width is wasted. */
        snprintf(rows[n++], MAXLINE, "frags %s lanes %s occ %lu%%",
                 a, b, sgl_prof_frag_lanes ? pct(sgl_prof_frags, sgl_prof_frag_lanes) : 100ul);
    }

    /* --- stage breakdown ---
     * mt is the submitter's view of the parallel section and MUST be in the
     * total; see the long note in sg_prof.c about this exact total being wrong
     * twice before. */
    {
        uint64_t vtx = timer_ns_from_ticks(sgl_prof_vertex);
        uint64_t bin = timer_ns_from_ticks(sgl_prof_mt_bin);
        uint64_t ras = timer_ns_from_ticks(sgl_prof_mt_mainbusy + sgl_prof_raster);
        /* present/total are latched from the PREVIOUS frame: present is not
         * accumulated until after this overlay has drawn, so reading the live
         * accumulator here would always print 0.000. */
        uint64_t pre = timer_ns_from_ticks(sgl_prof_last_present);
        uint64_t tot = timer_ns_from_ticks(sgl_prof_last_total);
        snprintf(rows[n++], MAXLINE, "vtx %lu.%03lu bin %lu.%03lu ras %lu.%03lums",
                 NS_MS_A(vtx), NS_MS_B(vtx), NS_MS_A(bin), NS_MS_B(bin),
                 NS_MS_A(ras), NS_MS_B(ras));
        snprintf(rows[n++], MAXLINE, "present %lu.%03lu  sgl-total %lu.%03lums",
                 NS_MS_A(pre), NS_MS_B(pre), NS_MS_A(tot), NS_MS_B(tot));
    }

    /* --- parallelism --- */
    {
        uint64_t hartsum = 0, hartmax = 0, hartmin = (uint64_t)-1;
        int harts = 0;
        for (int h = 0; h < SGL_PROF_MAXHARTS; ++h) {
            if (!sgl_prof_hart_tiles[h]) continue;
            uint64_t busy = sgl_prof_hart_busy[h];
            hartsum += busy;
            if (busy > hartmax) hartmax = busy;
            if (busy < hartmin) hartmin = busy;
            ++harts;
        }
        if (!harts) hartmin = 0;
        uint64_t wait = timer_ns_from_ticks(sgl_prof_mt_wait);
        /* balance = slowest vs fastest worker. 100% is perfect; a low number
         * means tiles are unevenly sized and harts are idling at the join. */
        snprintf(rows[n++], MAXLINE, "harts %d  bal %lu%%  wait %lu.%03lums",
                 harts, hartmax ? pct(hartmin, hartmax) : 100ul,
                 NS_MS_A(wait), NS_MS_B(wait));

        /* shade = time inside the fragment shader; wrapper = coverage, early-Z,
         * varying interp, blend, store. Which one dominates decides whether
         * shader work or raster overhead is worth optimising. */
        uint64_t shade = sgl_prof_shade;
        snprintf(rows[n++], MAXLINE, "shade %lu%%  wrapper %lu%%",
                 hartsum ? pct(shade, hartsum) : 0ul,
                 hartsum ? 100ul - pct(shade, hartsum) : 0ul);
    }

    /* --- shaders --- */
    {
        int nprogs = 0, nkernel = 0;
        unsigned long fk = 0, fv = 0;
        glsl_dbg_workload_totals(&nprogs, &nkernel, &fk, &fv);
        snprintf(rows[n++], MAXLINE, "programs %d  kernel %d  vm-frags %lu%%",
                 nprogs, nkernel, (fk + fv) ? (unsigned long)(fv * 100ul / (fk + fv)) : 0ul);
    }

    /* --- heap (weak: absent in the standalone softgles2 tests) --- */
    if (dos_heap_committed_bytes && dos_heap_capacity_bytes) {
        unsigned long u = dos_heap_committed_bytes() >> 20;
        unsigned long cap = dos_heap_capacity_bytes() >> 20;
        snprintf(rows[n++], MAXLINE, "heap %luMB / %luMB", u, cap);
    }

    /* --- application-supplied counters --- */
    for (int i = 0; i < g_nstats && n < MAXROWS; ) {
        int used = snprintf(rows[n], MAXLINE, "%s %ld", g_stats[i].name, g_stats[i].value);
        ++i;
        /* pack a second stat onto the line when it fits */
        if (i < g_nstats && used > 0 && used < MAXLINE - 18)
            snprintf(rows[n] + used, MAXLINE - used, "  %s %ld",
                     g_stats[i].name, g_stats[i].value), ++i;
        ++n;
    }

    /* --- blit --- */
    const int pad = 4 * g_scale;
    int cols = 0;
    for (int i = 0; i < n; ++i) {
        int len = (int)strlen(rows[i]);
        if (len > cols) cols = len;
    }
    int bw = cols * SGL_FONT_W * g_scale + pad * 2;
    int bh = n * SGL_FONT_H * g_scale + pad * 2;
    int bx = (g_corner == SGL_OVERLAY_TOP_RIGHT || g_corner == SGL_OVERLAY_BOTTOM_RIGHT)
             ? fb->w - bw - pad : pad;
    int by = (g_corner == SGL_OVERLAY_BOTTOM_LEFT || g_corner == SGL_OVERLAY_BOTTOM_RIGHT)
             ? fb->h - bh - pad : pad;
    if (bx < 0) bx = 0;
    if (by < 0) by = 0;

    panel(fb, bx, by, bw, bh);
    for (int i = 0; i < n; ++i) {
        /* first line is the title, rest are data */
        uint32_t col = (i == 0) ? RGB(255, 208, 64) : RGB(190, 255, 190);
        text(fb, bx + pad, by + pad + i * SGL_FONT_H * g_scale, rows[i], col);
    }

    /* Self-cost, shown on the title line next frame. The overlay runs inside
     * the window sg_prof attributes to `present`, so without this its cost
     * would silently inflate a stage timing it is supposed to be reporting. */
    g_hud_ns = timer_ns_from_ticks(timer_ticks() - t_begin);
}
