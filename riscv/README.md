# dOS on RISC-V64

dOS boots dhewm3 directly on a RISC-V64 machine through OpenSBI. It provides
the runtime, drivers, filesystems, and threading required by the game. The
current system links the game into its bootable executable; it is not a
general-purpose application-loading operating system.

The graphics path is dhewm3 → gl4es → softgles2 → virtio-gpu. SDL3 uses the
downstream dOS backend for video and input. QEMU's `virt` machine is the
development platform; firmware/disk boot in QEMU does not establish physical
SD-controller or board-ROM support.

## Source ownership

| Directory | Responsibility |
| --- | --- |
| `dos/boot/` | Startup assembly, SBI, traps, interrupts, device-tree discovery, timers and RAM initialization. |
| `dos/runtime/` | Production newlib/POSIX syscalls and hart-backed threads. `libc/` is the small freestanding library used by isolated test payloads. |
| `dos/drivers/` | Virtio block, GPU, input and sound drivers. |
| `dos/fs/` | Read-only DOSFS, RAM files, persistent save journal, and shared disk formats. |
| `dos/sdl/` | SDL platform backend and graphics presentation adapter. |
| `dos/audio/` | Miniaudio configuration, mixer integration and OpenAL compatibility. |
| `dos/engine/` | The adapter that runs dhewm3 on dOS: game entry, `Sys_*`, GL binding and texture jobs. Doom itself remains in `../neo/`. |
| `dos/engine/legacy/` | Earlier compile-oriented platform skeleton, not linked into the production engine. |
| `dos/tests/` | Boot, SMP, SDL, storage and audio smoke payloads. `support/syscalls.c` is test-only; the game uses `dos/runtime/dos_syscalls.c`. |
| `softgles2/` | Software GLES2 renderer, shaders and renderer-local tests. |
| `gl4es-bridge/` | Desktop GL translation integration, namespacing and maintained vendor patches. |
| `third_party/` | Ignored downloaded SDL3, gl4es and miniaudio sources. Project adaptations live outside these downloads. |
| `tools/` | Host-side build, image, run, capture, debug, benchmark, analysis and experiment commands. |
| `toolchain/` | Cross-build configurations and custom compiler setup/validation. |
| `build/` | Ignored validation payloads, logs, captures and reports. |

## Build and run

For Ubuntu/WSL, install `build-essential binutils-riscv64-unknown-elf texinfo
libgmp-dev libmpfr-dev libmpc-dev zlib1g-dev curl xz-utils cmake ninja-build`
and use the following commands from the repository root:

```sh
bash riscv/toolchain/build-toolchain.sh
bash riscv/toolchain/validate-toolchain.sh
bash riscv/dos/audio/fetch.sh
bash riscv/dos/sdl/build-sdl3.sh
BUILD="$PWD/build-rv-wsl" bash riscv/tools/build/build.sh
```

Windows and Linux compilers
share the configured install location; use the compiler built for your current
host. CMake build directories must not be shared between Windows and WSL.
`TOOLCHAIN_WORK_ROOT` can select a Linux filesystem mounted beneath the repository
for faster compiler setup; downloads and the installed compiler stay in `build/toolchain/`.
Use `BUILD="$PWD/build-rv-wsl"` when keeping both environments.


Run these commands from the repository root. Windows commands use an MSYS2
UCRT64 shell rooted at `C:/msys64`.

```sh
# One-time dependency setup (requires a suitable cross compiler).
riscv/dos/audio/fetch.sh
riscv/dos/sdl/build-sdl3.sh

# Full engine. The compiler's C/C++ runtime libraries must be medany.
riscv/tools/build/build.sh
cp doom.img build-rv/doom-scratch.img
DISK="$PWD/build-rv/doom-scratch.img" VIDEO=gpu riscv/tools/run/run-win.sh

# Firmware-only disk boot, after building the firmware and disk image.
python riscv/tools/run/sdcard_boot.py --check

# Isolated boot and renderer validation.
make -C riscv boot
make -C riscv run
python riscv/softgles2/test/rvv_doom_matrix.py --help
```

`toolchain/build-toolchain.sh` (Linux/WSL) or `toolchain/build-toolchain-win.sh`
(MSYS2) builds the medany compiler under
`build/toolchain/install`; `toolchain/validate-toolchain.sh` verifies it.
The engine defaults to `build-rv/`; `BM_VECTOR=0` selects the separate
`build-rv-scalar/` tree. Keep C++ exceptions enabled: the game requires them.

The shipping configuration uses four harts, VLEN=1024, 768×432 and 4 GiB RAM.
The scalar reference uses `rv64imafdc`. Match the compiler ISA and vector
length to the emulator; benchmark profiles intentionally use other values.

Disk construction lives in `tools/image/`. `mksdcard.py` packages the executable
and DOSFS/save area; `build-boot-firmware.sh` builds the OpenSBI/U-Boot firmware.
`sdcard_boot.py` uses disposable writes unless `--persist` is selected.
The direct ELF launchers can write to their disk, so use a scratch copy.

Build the canonical fixed-width RV64GCBV image matrix with
`bash riscv/tools/image/build-rvv-images.sh`. Pass widths as arguments to
select a subset, such as `512 1024`. Each image's manifest records its ISA
and VLEN. Use the matching `--isa rv64gcbv --vlen` value with
`sdcard_boot.py` and set `QEMU_L` to the patched emulator's `pc-bios` directory
when running an uninstalled QEMU.

For tuning experiments, use a separate `BUILD` directory and set
`RV_TUNE=spacemit-x60`, `RV_TUNE=generic-ooo`, or `RV_TUNE=sifive-p670`.
The build passes the selected model to the engine, softgles2, and gl4es.
Tuned builds use explicit strict alignment by default. Use
`RV_ALIGN=unaligned` only for a target that supports both scalar and RVV
misaligned accesses. `RV_MAX_LMUL=m4` is available for separate GCC
auto-vectorization experiments.

The VLEN microbenchmark and full-frame comparison default to 128, 256, 512,
and 1024 bits. The `[nsprof]` comparison reports framebin flush share,
triangle and fragment batch counts per frame, and kernel worker time per
batch. Use matched scenes and host-load samples when interpreting a change
in wall time. Keep same-width image checks with each candidate so a change
in rendering work remains visible.

On Linux, use `MACHINE_SPEC=3 FB=768x432 TIMEOUT=180` with
`riscv/tools/bench/vlen_ab_fullframe.sh` to compare all four widths at the
Ultra preset. The comparison defaults to four guest harts and records the
preset in the output filenames. Keep mip filtering enabled (`bm_mip=1`) and
check effective anisotropy, shadows, and soft-particle depth capture before
using the results to qualify a renderer change. Prebuilt runs are labeled
`prebuilt` because their preset is baked into the payload.

### QEMU performance controls

The Windows and Linux launchers and the SD-card boot tool default to four
guest harts. They limit the whole QEMU process to one logical CPU from each
of up to four allowed physical cores. Windows prefers performance cores and
accepts `HOST_AFFINITY=performance:N`, `HOST_AFFINITY=all`, or an explicit hex
mask. On a Windows host with multiple processor groups, supply an explicit
mask. On Linux, use `HOST_CPUS=all` or a comma-separated list such as
`HOST_CPUS=0,2,4,6` to override automatic selection. Set `PYTHON` if native
Windows Python is unavailable as `python` in the MSYS2 shell.

`HOST_PRIORITY=above-normal` gives this QEMU process a scheduling preference
when the host is busy; the default is `normal`.

To launch with a visible window:

```sh
DISPLAY_BACKEND=gtk PYTHON=C:/Python314/python.exe \
  DISK="$PWD/build-rv/doom-scratch.img" riscv/tools/run/run-win.sh
```

The console command `r_screenFraction 50` renders at half width and height;
`25` renders at quarter width and height. On dOS the complete image, including
the game HUD, expands to the full display using nearest-neighbour scaling.
This reduces software shading cost but makes the image visibly coarser.
`r_screenFraction 100` restores native resolution, and remains the default.
Shadows, lighting, mipmaps and gamma remain enabled. A reduced crop uses the
scaling path instead of the SSAA box resolve; native-resolution SSAA is
unchanged. The optional renderer statistics overlay is drawn at display size.

FrameBin claims one tile per worker so a small render crop does not strand a
group of expensive tiles on one hart. Near-plane clipping caches recovered
clip-space positions within each draw; shared indexed vertices reuse the exact
scalar shader result, and the cache is discarded before uniforms or vertex
arrays can change. Diagnostic switches `sgl_framebin_grab` (1; former value 4)
and `sgl_clip_cache_enabled` (1) allow same-session comparisons. The profiler's
`[rprof-clip]` line reports clipping separately, and `[rprof-mt] bin` includes
FrameBin's serial binning work.

Interaction shading passes active texture-coordinate/color lanes through a
scalar-pointer sampler interface, avoiding the vector ABI's full-register
save/restore overhead. `sgl_sampler_rows_enabled` selects the vector-argument
reference (0), active-lane m2 transfers (1, default), or m1 sampling for batches
that already fit m1 (2, experimental). Both widths instantiate the same sampler
body in `softgles2/src/sg_sample_rvv.inc`; batches are never split to change LMUL.
Filtered fetches share the two row and two column offsets across all four
bilinear corners, including one combined check for contiguous loads. Analytic
isotropic sampling skips footprint calculations when mipmapping is inactive,
and takes one square root of the larger squared footprint when selecting mips.
Anisotropic sampling retains both axis lengths. These paths preserve filtering
and are checked against the previous sampler, including mip boundaries and
inactive output lanes.
The vertex dispatcher keeps its large interpreter register file in a separate
fallback function, so specialized kernels use a small stack frame.

Cubemap face dispatch stays unrolled, with the interpreter using a row interface
and specialized kernels inlining it: both the compact loop and a shared kernel
call regressed mixed-face QEMU batches. Bump, diffuse and specular-map sampling
consume existing varying rows directly, avoiding UV load/store staging. Moving
diagnostics and half-vector work shortened vector lifetimes in the assembly but
also regressed the measured workload, so the existing scheduling is retained.

Immediate and deferred clears share a clipped, masked implementation. FrameBin
snapshots scissor, color/depth/stencil write masks and clear values at submission,
and bins only tiles touched by the clear rectangle.

Short texture spans can pool live fragments from several rows of the
same triangle and tile into one shader call (`sgl_fragment_rows=1`). Interpolation
writes directly into reusable worker-local storage; output retains each pixel's
coordinates, dither phase and discard/depth handling. Admission requires at least
eight varying floats and a clipped bounding-box width of at most 16 pixels.
Thin diagonal triangles also qualify when twice their area is at most 15 times
their height: this bounds every horizontal cross-section without a division.
`sgl_fragment_thin_rows=0` restores bounding-box-only admission. Rows still stay
within the same triangle and tile.
Nearest sampling qualifies, as does bilinear sampling when mip selection,
anisotropy and the optional magnification downgrade are inactive. Other sampling
retains its original batches because filter/LOD choices can depend on their
endpoints or representative derivatives.
The ordinary and pooled raster paths are compiled separately from one body to
keep queue-related register lifetimes out of the ordinary path.

Additional pooling experiments are independently switchable and default off:
`sgl_fragment_cross_triangles` keeps a queue across consecutive triangles of one
draw in a 64x16 tile. A conservative pending-pixel mask flushes it before an
overlapping primitive performs depth/stencil tests; draw changes, clears and
tile boundaries also flush. `sgl_fragment_fill_rows` splits independent source
rows at remaining queue capacity, provided stable edge evaluation is enabled.
`sgl_fragment_mip_rows` admits known interaction/modulate kernels with analytic,
isotropic mip sampling. It groups only source batches with identical mip levels
and effective trilinear weights, retaining their original representative pixel.
Anisotropic, projected mip and magnification-downgrade sampling fall back.
When filling spare capacity, every piece of a mip-dependent source batch keeps
that original batch's derivative representative and boundary, preserving its
sampling parameters. `sgl_fragment_all_rows` removes the narrow-triangle
admission heuristic for otherwise eligible draws; wide triangles can also leave
tiny batches after coverage and depth rejection. It defaults off for A/B tests.

`sgl_fragment_stage_rows` targets batch-dependent sampling without merging its
batches. It preserves the original lane packing, dead lanes, derivative sample
point and shader call widths, then performs shader/output work in a separate
function after storing the live raster data. Contiguous source batches retain
contiguous framebuffer stores. This avoids keeping vector registers live across
the shader call. It remains off: repeated whole-engine windows did not establish
a reliable gain, despite fewer whole-register operations in its raster function.

`sgl_fragment_sample_groups` combines batches for the recognized gl4es lighting
kernel while preserving each original sampling group. It retains original lane
packing (including dead lanes), group endpoints and analytic derivatives. Cube,
projected, dependent and anisotropic samples execute separately for each source
group; surrounding lighting arithmetic and framebuffer output use the combined
lanes. Original groups are never split to fill capacity. Cross-triangle queues
flush before overlapping source spans, draw changes and tile boundaries. Unknown
kernels and invalid sampler bindings retain the existing path. This defaults on
for the recognized lighting kernel and requires `sgl_fragment_rows`; set
`sgl_fragment_sample_groups=0` for A/B comparisons. Single-source flushes use the
ordinary kernel to avoid segmented-sampling overhead when nothing was combined.

In a four-hart VLEN1024 QEMU frozen game view, this reduced fragment-kernel calls
from 46,315 to 15,920 with the same 639,679 lanes and byte-identical captures.
Capacity use increased from 21.6% to 62.8%. Four paired whole-engine windows,
including reversed order, all improved; pooled medians across 40 samples per
mode showed 9.2% lower wall time and 4.6% lower QEMU process CPU time. Host load
varied substantially, so these results do not establish a portable FPS gain.
Raw results and disassembly are under `build/sample-groups/`.

`sgl_fragment_fetch_groups` separately experiments with sharing the texture
fetches inside these combined lighting calls: 0 keeps the original source-group
sampler, 1 shares 2D and cube fetches, and 2 shares only 2D fetches. Planning still
uses each original group's endpoints and analytic derivatives. Compatible
adjacent plans can share a fetch without changing LOD, filtering, projected-q
branches or anisotropic tap order. `sgl_fragment_fetch_weights=1` also permits
different isotropic trilinear fractions at the same lower mip, retaining each
lane's original weight. Anisotropic groups require an identical complete plan.
Cube face masks select the final result; this version may fetch inactive groups
for a face, so combining calls does not necessarily reduce texel reads.

`sgl_fragment_fetch_lanes=64` uses M2 fetches; 32 selects M1 fetches (32 lanes at
VLEN1024, 16 at VLEN512). This changes only fetch execution width, preserving
source-group decisions and shader queue capacity. The initial three controlled
whole-engine comparisons found 32-lane full fetches used 4.2–8.9% more process
CPU time, despite zero whole-register memory sites in the M1 helper versus 35
in M2. These measurements do not support reducing the lighting queue to 32.

Both widths passed 3,072 direct bit-exact comparisons and 1,024 framebuffer
comparisons at each of VLEN1024 and VLEN512, including exact-zero/positive
trilinear weights sharing a mip level. Worker TLS remains 15,128 bytes. Fetch
sharing and per-lane weights default off pending repeatable whole-engine gains.
In three rotated-order whole-engine pairs, weighted 64-lane fetches reduced
process CPU time by 4.2%, 12.5% and 2.9%; wall time changed by +3.3%, -3.4% and
-1.4%. Pooled medians across 24 intervals per configuration were 5.6% lower wall
time and 9.2% lower process CPU time, but host variation and the inconsistent
paired wall results prevent a dependable full-frame speedup claim. All nine
captures were byte-identical. These are one frozen QEMU view, not native hardware
or multi-scene results. Raw comparisons, assembly and capture hashes are under
`build/fetch-groups/` and `build/fetch-weights/`.

`sgl_fragment_cube_active` separately selects compact RGB cube fetches inside
combined lighting calls. Face selection and coordinate arithmetic are unchanged.
Each face's original source-group endpoints and lengths still determine LOD and
filtering, including endpoints on other faces. Only selected face lanes are
fetched; groups with no selected lanes are skipped. Compatible plans share the
RGB fetch while retaining each lane's trilinear weight. Masked indexed loads
restore the selected results. Cube alpha is not decoded, interpolated or stored;
packed texture loads still read the complete RGBA texel word. This path uses M2
at the configured shader capacity and can be tested independently of 2D sharing.
Coordinate divisions are masked to selected lanes plus original endpoints of
groups needing batch-dependent mip/filter decisions. Builds wider than 64 lanes
retain full coordinate work rather than overflow this endpoint-mask fast path.
It remains off after the whole-engine comparison in `build/cube-active/`.
Four rotated rounds (32 intervals per configuration) gave cube-only pooled wall
time 5.0% lower but process CPU time 0.3% higher, with inconsistent paired results.
Adding the cube path to the prior weighted fetch implementation used 1.45% more
pooled CPU and was CPU-slower in three of four paired rounds. All 16 captures
were byte-identical. This does not establish an incremental whole-engine gain;
the full results retain the slower windows rather than quoting only pooled wall
improvements. See `build/cube-active/findings.txt` and `game-masked/`.

`sgl_fragment_direct_inputs` tests removal of intermediate coordinate copies in
the combined lighting kernel. Bit 0 passes the original cube XYZ rows directly
to the sampler. Bit 1 passes original UV rows for projected samples whose
guarded q values are all one; otherwise it projects each original group into
one shared UV buffer. It retains each group's original divide branch, including
the zero-to-one q guard, endpoints, mip/filter decisions and sampling order.
These bits can be tested independently; value 3 enables both.

`sgl_fragment_cube_active=2` adds a register-only path to mode 1 for face samples
whose mip/filter decision does not depend on source-group endpoints. It uses
vector compression and masked register gathers instead of temporary UV/RGB rows.
Dependent samples still use their original plans and the existing row path.
Inlining this path increases code size and register traffic elsewhere, so fewer
explicit buffers alone do not establish a speedup. Both experiments remain off.
Four rotated whole-engine rounds (32 intervals per mode) measured direct inputs
at 0.9% higher pooled wall time and 1.9% higher process CPU time than the existing
path. Direct inputs plus packed cube fetches were 3.5%/3.6% higher; direct inputs
plus register-only cube fetches were 3.8%/4.5% higher. Direct inputs were CPU-slower
in three of four paired rounds; both cube combinations were CPU-slower in all
four. All 16 captures were byte-identical. These results do not establish a
whole-engine speedup, despite removing the intended copies. The projected-row
helper is 266 bytes with no whole-register memory instructions, but the cube
dispatcher grows from 50,494 to 64,870 bytes when the register-only option is
included. Results and actual-library assembly are in `build/direct-inputs/`,
including the paired results and measurement limits in `findings.txt`.

`sgl_fragment_late_vectors=1` selects a separately compiled lighting schedule that
normalizes the specular half-vector immediately before N.H, inside the existing
nonzero-specular branch. It also records intermediate light-probe counters near
their use sites instead of retaining those vectors until the end of the shader.
Texture call order, original sampling groups, projected-q branches, mip/filter
decisions and floating-point operation order within each expression are retained.
This remains the default. The reference schedule remains available with value 0 for
controlled comparisons.
The grouped kernel's stack frame falls from 9,424 to 5,328 bytes; whole-register
memory instruction sites fall from 144 to 88. These are static compiler results,
not executed spill counts. Actual-library assembly and full-engine comparisons
are kept under `build/late-vectors/`.

Four alternating-order whole-engine QEMU pairs improved in both wall and process
CPU time. Pooled medians over 32 intervals per mode fell from 3,162.34 to
3,009.07 ms wall time (4.85% lower), and from 10,218.75 to 9,773.44 ms summed
process CPU time (4.36% lower). Paired wall reductions ranged from 2.87% to
11.27%; paired CPU reductions ranged from 1.45% to 10.49%. All eight captures were
byte-identical. This is one frozen four-hart VLEN1024 view at 768x432, not a
native-hardware or multi-scene FPS claim. The prior direct-input, compact-cube
and fetch-sharing experiments were off throughout. Retaining both schedules
adds 58,216 bytes of executable text for A/B testing. Full results, configuration,
hashes and compiler evidence are recorded in `build/late-vectors/findings.txt`.

`sgl_fragment_late_vectors=2` is an opt-in diagnostic-free lighting schedule.
It computes the unchanged specular N.H after the bump/N.L work and keeps that
single result, instead of three normal vectors, across the projected/diffuse
sampler calls. Half-vector normalization remains conditional on nonzero specular
color. The dependent LUT and all other samples retain their original order,
coordinates, source groups, derivatives and mip/filter decisions. When light
probes or the light-unity debug mode are enabled, dispatch automatically selects
the existing instrumented late schedule instead.

In the actual library, grouped lighting falls from 8,144 to 5,580 code bytes,
2,176 to 1,490 instructions and 88 to 67 whole-register memory sites. Ordinary
lighting falls from 50,096 to 47,032 bytes and 1,031 to 998 such memory sites.
These are static sites, not dynamic spill counts. The grouped stack remains
5,328 bytes and TLS remains 15,128 bytes. The hot kernels contain no light-probe,
light-unity or counter-symbol references and no atomic instructions. Keeping all
three schedules adds another 52,656 executable text bytes.

Four alternating-order full-engine QEMU pairs against mode 1 did not establish
a repeatable whole-game gain: pooled medians over 32 intervals per mode were
4,077.04 -> 4,044.62 ms wall (-0.80%) and 11,648.44 -> 11,695.31 ms summed
process CPU (+0.40%). Paired wall changes were +6.44%, -2.93%, -6.56%, -2.30%;
CPU changes were +0.13%, +3.05%, -5.91%, -0.68%. All eight captures matched the
previous reference byte-for-byte. Mode 1 therefore stays enabled by default.
This uses one frozen four-hart VLEN1024 view at 768x432 with the other fetch/cube
experiments disabled; it is not a native-hardware or multi-scene result.
Assembly, build/test logs, configurations, captures and measurements are under
`build/hot-lighting/`, with the full record in `build/hot-lighting/findings.txt`.

Modes 3 and 4 separate those changes: `sgl_fragment_late_vectors=3` removes
lighting diagnostics while retaining the late N.H calculation; mode 4 moves N.H
earlier while keeping diagnostics compiled in. Mode 3 falls back to the existing
instrumented schedule when probes or light-unity are enabled; mode 4 handles
those diagnostics directly. The shader template and sampling implementations are
unchanged in this separation.

The actual-library grouped kernels have the following static instruction counts:

| Schedule | Code bytes | Instructions | Whole-vector memory sites | Stack bytes |
| --- | ---: | ---: | ---: | ---: |
| Mode 1: current default | 8,144 | 2,176 | 88 | 5,328 |
| Mode 3: diagnostics removed | 5,638 | 1,505 | 71 | 5,328 |
| Mode 4: earlier N.H | 8,302 | 2,220 | 81 | 5,360 |
| Mode 2: both | 5,580 | 1,490 | 67 | 5,328 |

These counts include inactive diagnostic branches and are not executed spill
counts. Modes 2/3 have no probe/unity/counter symbol references or atomic
instructions in their lighting bodies. Retaining the two independent experiments
adds 110,824 executable text bytes; TLS remains 15,128 bytes.

A fresh full-engine four-way comparison used four balanced-order blocks, putting
each mode once in each position, with 32 measured intervals per mode. Pooled
medians against mode 1 were:

| Schedule | Wall ms | Wall change | Summed process CPU ms | CPU change |
| --- | ---: | ---: | ---: | ---: |
| Mode 1 | 3,091.11 | baseline | 9,757.81 | baseline |
| Mode 3 | 3,100.06 | +0.29% | 9,757.81 | 0.00% |
| Mode 4 | 3,120.45 | +0.95% | 9,820.31 | +0.64% |
| Mode 2 | 3,133.43 | +1.37% | 9,835.94 | +0.80% |

Lower is better. Diagnostic-only block wall changes ranged from -0.81% to
+0.87%, with two faster and two slower blocks. Earlier-N.H changes ranged from
-9.91% to +7.18%, also two faster and two slower. No mode established a repeatable
whole-game improvement, so mode 1 remains the default. All 16 captures matched
the reference byte-for-byte. All intervals were retained, with no concurrent
build or owned QEMU during timing. This remains one frozen four-hart VLEN1024
QEMU view at 768x432, not a native-hardware or multi-scene FPS result. Full build,
assembly, correctness, configuration and measurement records are under
`build/lighting-factorial/`, including `findings.txt` and
`measurement-summary.json`.

`sgl_fragment_sampler_reuse=1` is now enabled by default for the grouped
late-vector lighting kernel. Bit 0 directly samples queued vectors only when
mip/filter/anisotropy decisions are independent of source-group boundaries. This
avoids the RGBA row write/read and, for vector UV inputs, the UV row write/read.
The admission guard retains analytic-derivative presence, endpoint magnification
behavior and all original projection decisions; dependent cases use the original
sampler. A separately compiled kernel leaves the baseline body unchanged.

Bit 1 (`=2`, or `=3` with bit 0) is an opt-in setup-reuse experiment. It reuses
bit-identical analytic derivative plans and prepared mip views within one sampler
call, including across anisotropic taps. Endpoint-dependent groups still plan
from their own endpoints. Missing-level fallback and the different isotropic and
anisotropic level-zero blend behavior are preserved. This cache is local to the
call, so draw/texture changes cannot leave stale state. It remains off by default.

Four balanced-order full-engine QEMU blocks, with 32 intervals per mode, gave:

| Sampler reuse | Median wall ms | Wall change | Process CPU ms | CPU change |
| --- | ---: | ---: | ---: | ---: |
| 0: baseline | 3,208.88 | baseline | 9,984.38 | baseline |
| 1: buffer reduction | 3,154.54 | -1.69% | 9,703.13 | -2.82% |
| 2: setup reuse | 3,417.92 | +6.51% | 10,476.56 | +4.93% |
| 3: both | 3,481.10 | +8.48% | 10,234.38 | +2.50% |

Lower is better. Buffer reduction lowered CPU time in all four baseline comparisons
(0.16%-9.92%) and all four comparisons against setup-only (2.39%-4.32%). Its wall
comparisons were mixed (-24.34% to +3.18%, two faster and two slower), so the result
supports a modest CPU-efficiency gain, not a uniform frame-rate improvement.
Setup reuse raised CPU time in every baseline comparison and stays disabled.
All 16 captures matched the prior reference byte-for-byte. This is one frozen
four-hart VLEN1024 QEMU view at 768x432, with all intervals retained and no concurrent
build/test workload during measurement; it is not a native-hardware FPS claim.

Actual-library assembly preserves the baseline grouped kernel at 8,144 bytes,
2,176 instructions and 88 whole-register memory sites. The direct kernel includes
its fast and fallback paths in 21,414 bytes / 5,621 instructions / 154 such sites;
its stack is 5,872 bytes versus 5,328 for baseline. The setup helper is 4,362 bytes /
1,134 instructions / 33 sites, versus 14,836 / 3,839 / 38 for the general grouped
helper plus dispatch. Static counts include inactive paths and do not measure
executed spills. The setup helper retains an out-of-line 16-byte `memcmp`; smaller
code and reused descriptors did not outweigh its costs in this scene. Retaining
these experiments adds 25,776 executable text bytes, with TLS unchanged.

The fixture adds 3,072 setup/direct shader comparisons per width, repeated
derivative tuples and missing mip levels. Its 3,072 framebuffer comparisons,
48 probe-counter pairs and 96 light-unity checks now cover the three sampler-reuse
modes. The older lighting-schedule shader comparisons remain. Artifacts are under
`build/sampler-setup/`: `findings.txt`, `measurement-summary.json`, the actual library
assembly, captures and logs. The project RVV scan and ranked instruction candidates
are recorded in `rvv-inventory.json` and `rvv-review.txt`: try boolean `vfirst.m`
checks, segmented vertex/audio accesses, then narrow gather indices. These are
candidates for measurement, not claimed instruction speedups.

The boolean-mask candidate has now been tested. `sg_mask.h` provides a compile-time
`SGL_RVV_MASK_FIRST` switch (default **0**) for 27 source predicates that only need
any/none; counts, packed lengths, all-lanes comparisons and counters retain
`vcpop.m`. Setting it to 1 selects `vfirst.m`, with lane zero treated as success
and an empty mask, including VL=0, as failure. `make -C softgles2 maskanyrun`
validates both predicate forms against scalar expectations, including live tail
bits, at the selected `RVV_VLEN` (5,608 cases at 1024; 1,528 at 512).

Separate full-engine binaries were measured in A/B/B/A order, two boots per
binary and two eight-interval windows per boot. Buffer reduction and late-vector
lighting were enabled in both. Pooled medians changed from 2,849.18 to 2,787.08 ms
wall (-2.18%) and 9,125.00 to 8,914.06 ms process CPU (-2.31%). However, the paired
boot changes disagreed: wall -11.28% / +7.88%, CPU -10.08% / +4.55%. This does not
establish a repeatable gain, so the switch stays off. All eight captures matched
the reference, with unchanged geometry, and the renderer fixtures passed at both
widths. The candidate adds 6,172 text bytes and does not reduce whole-register
memory sites in the tested lighting kernels. Logs, binaries, assembly and the
measurement summary are under `build/mask-first/`. This is the same frozen QEMU
view used above; physical RVV performance remains unmeasured. Segmented vertex
access is the next instruction candidate, rather than enabling this mixed result.
The final disabled build matches the measured baseline's allocated code/data
sections and memory layout exactly (`final-verification.json`). Its reference
helpers are macro aliases: even always-inlined wrappers changed GCC's function
placement, so they were removed from the disabled configuration.

The expanded `samplegroupsrun` fixture checks 39,936 direct shader comparisons and
3,072 framebuffer comparisons at each VLEN, including mixed/single/sparse faces,
axis ties, zero vectors, per-face filter/wrap/mip differences and varied unused
alpha, as well as direct-input combinations and zero/negative-zero/unit q.
The lighting schedule checks compare all four revised schedules against the original,
with 9,388 ordinary source-group comparisons at VLEN1024 and 5,360 at VLEN512,
including zero, tiny and large half-vectors on matte and specular cases. Another
96 comparisons check light-unity diagnostics in ordinary and grouped calls.
To verify the 48 pairs of diagnostic counter reports, capture the
fixture log and run `python3 softgles2/test/check_lighting_probes.py <log>` from
this directory. The checker also requires complete shader/framebuffer passes.
The active-face row helper avoids vector-ABI preservation around ordinary
function calls. Assembly and timing must both be checked: the RGB helper has no
whole-register memory operations, but inlining the packing code grows the cube
dispatcher and changes its register traffic.

Derivative input pruning checks the current draw's sampler bindings. Nearest,
depth and unmipped isotropic linear textures need no analytic derivative planes;
mip selection, anisotropy and the optional magnification downgrade retain them.
The legacy interaction kernel also retains its falloff texture derivatives when
needed. This uses the existing `sgl_batch_inputs_prune` switch and does not cache
decisions across sampler changes.

`sgl_framebin_setup_cache` can share orientation, reciprocal area, bounds,
premultiplied varyings and derivative planes across a triangle's tile references.
The immutable cache uses at most 16 MiB per flush and falls back per triangle.
It defaults to 0: exact-output tests pass, but mixed deferred-scene timings do not
establish a gain, so a full-frame win is still required to enable it.
Mode 1 prepares eagerly; experimental mode 2 prepares shaded triangles on the
first worker that needs them and publishes immutable data without making other
workers wait. `sgl_framebin_setup_min_refs` controls tile-reference admission.
The separate `sgl_framebin_worker_cache` experiment uses a worker-owned heap
cache, reset at every job, with `sgl_framebin_worker_cache_min_refs` admission.
It also defaults off. Full setup records consume enough memory and preparation
time that successful reuse alone does not establish a speedup.
`sgl_framebin_state_reuse` separately reuses the draw-state copy across consecutive
triangles of a draw in one tile, updating facing per triangle. It defaults off
because the measured whole-engine windows did not establish a gain.

With profiling enabled, `[rprof-vl]` reports kernel/VM batch widths separately
for vertex and fragment stages. Its `width` percentage measures executed lanes
against the configured batch capacity; `[rprof-mt] occ` instead measures live
coverage within executed lanes. Shared vertex and shader counters use atomic
updates. The stage timings still include nested work and must not be treated
as a disjoint accounting of the complete engine frame.
`[rprof-pool]` counts draw eligibility and rejection reasons, including unsupported
kernel layouts, cube/projected sampling and anisotropy. With mip pooling enabled,
`[rprof-pool-sampler]` prints the first examined descriptor per sampler unit in
each profiled frame. These diagnostics distinguish an ineffective switch from
an optimization that reduces batches but loses time elsewhere.

With experimental `sgl_vary_setup_lazy=1`, programmable rasterization prepares
perspective-weighted varying inputs only
after a span survives coverage, depth/stencil rejection and the color-mask gate.
It prepares the union of shader-live and derivative inputs once per triangle/tile
call; completely rejected calls skip that work. Eager full-varying setup remains
the default (`sgl_vary_setup_lazy=0`): isolated rejected-work timings improve,
but shaded-span timings are mixed, and no whole-frame gain is established.
FrameBin retains the
facing computed during binning for two-sided stencil, avoiding a repeated
facing/culling calculation in every tile (`sgl_framebin_facing_cache=0` restores
the per-tile calculation). These setup optimizations do not themselves change
fragment batch width; row pooling is controlled separately.

```sh
make -C riscv/softgles2 samplerwidthrun   # m1/m2 filtering, mip, depth and tail equivalence
make -C riscv/softgles2 samplerreuserun # shared bilinear corners / isotropic LOD vs prior sampler
make -C riscv/softgles2 iakgl4esrun      # real interaction shader, mapped vertices, short batches
make -C riscv/softgles2 varysetuprun    # eager/lazy inputs, derivatives, attachments and timings
make -C riscv/softgles2 framebinrun    # immediate/tiled replay, culling and two-sided stencil
make -C riscv/softgles2 cubereuserun   # shared cube sampler vs pre-sharing oracle, including tails
make -C riscv/softgles2 geometryreuserun # cached setup / pooled rows vs original batches
make -C riscv/softgles2 derivativeprunerun # sampler-state masks, exact outputs and raster timings
make -C riscv/softgles2 batchgrouprun  # row/triangle pooling, overlap, blend, depth/stencil
make -C riscv/softgles2 mipgrouprun    # exact interaction mip choices and pooling fallbacks
make -C riscv/softgles2 stagegrouprun  # preserve cube/projected mip and anisotropic batches
make -C riscv/softgles2 samplegroupsrun # original sampling decisions, shared fetches and per-lane mip weights
make -C riscv/softgles2 clearrun       # independent scissor/write-mask/snapshot oracle
python riscv/tools/analyze/elf_pipeline_audit.py --elf build-rv-wsl/dhewm3 \
  --out riscv/build/pipeline-audit --prefix riscv64-unknown-elf-
python riscv/tools/analyze/elf_pipeline_audit.py --archive build-rv-wsl/libbm_sgl.a \
  --out riscv/build/library-audit --prefix riscv64-unknown-elf-
```

On Windows, `riscv/tools/bench/softgles_reuse_ab.py` measures sequential
whole-engine phases in one frozen scene. Pass `--elf`, a new `--out` directory,
`--affinity`, and `--phases` pointing to a JSON list of objects containing `name`
and an `ints` mapping of renderer globals to integer settings. It records raw
frame intervals, guest frame times, QEMU process CPU time, geometry counts and
capture hashes. Debugger changes and captures are outside timing, with warmup
frames discarded after every pause. Keep profiling phases separate from speed
comparisons. `--live-phases` permits appending phases between windows; retain
the already-executed prefix in its original order. `--priority above-normal`
sets the owned QEMU process priority at launch and records it in the run metadata;
use the same affinity and priority for every compared configuration.

Virtio-GPU commands use a two-second deadline from the DTB timer frequency.
After a failed command, presentation resets and recreates the scanout following
a one-second cooldown, rather than leaving QEMU's display permanently inactive.
The host fault-injection test covers timeout, cooldown, malformed completions,
reinitialization and 16-bit queue-index wraparound:

```sh
cc -O2 -Iriscv -Iriscv/softgles2/src riscv/dos/tests/gpu_recovery_validate.c \
  -o riscv/build/gpu-recovery-test
riscv/build/gpu-recovery-test
make -C riscv/softgles2 nearclipglhost
```

Host-side checks for the scaling and Windows topology helpers:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror riscv/dos/tests/scale_validate.c \
  -o riscv/build/scale_validate
riscv/build/scale_validate
python -m unittest discover -s riscv/tools/run -p test_win_affinity.py
```

`cmake --build build-rv --target dist` stamps the engine into `riscv/build/dist/`
with a revision, dirty-state indicator, size and SHA-256 manifest. Additional
payloads can be explicitly passed to `tools/build/stamp_dist.py`.

## Host tools

All commands previously in `scripts/` now have a purpose-specific home:

| Location | Commands |
| --- | --- |
| `tools/run/` | `run.sh`, `run-win.sh`, `demorun.sh`, `sdcard_boot.py` |
| `tools/capture/` | `capture_screendump_win.py`, `capture_gameplay_mp4.sh` |
| `tools/debug/` | `visual_probe.py`, `texture_startup_probe.py` |
| `tools/bench/` | `framebin_ab.sh`, `perf_ab.sh`, `raster_ab.py`, `scenic_ab.sh`, `texture_boot_ab.py`, `tcg_vlen_bench.sh`, `vlen_ab_fullframe.sh` |
| `tools/analyze/` | `boot_timing.py`, `first_frame_samples.py`, `rprof_stats.py`, `pareto_analyze.py`, `fbhash_cmp.py`, `perf_cmp.py`, `vlen_workload_analyze.py` |
| `tools/experiments/` | `dds_decode_ab.py`, `dds_decode_pair.py` (run the generator first) |
| `softgles2/test/` | `rvv_doom_matrix.py`, `dds_texture_validate.py`, `texture_upload_validate.py`, plus the renderer's existing tests |
| `tools/common/` | Importable QEMU/debugger, tool-discovery and PNG helpers. No processes start on import. |

Benchmark output belongs in `riscv/build/`, not in source documentation.
Run measured QEMU workloads sequentially; capture/debug sampling perturbs
timings and must not be reported as ordinary benchmark performance.
