#!/usr/bin/env python3
"""Build fixed or scalable RVV renderer tests and run QEMU serially.

Compilation can run concurrently; measured QEMU runs never overlap. Logs and
ELFs remain under riscv/build/doom-matrix. Run with the compiler DLLs on PATH.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from common.qemu import qemu_run, cpu_profile, find_qemu
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[3]
RV = ROOT / "riscv"
SG = RV / "softgles2"
RT = [RV / p for p in ("dos/boot/start.S", "dos/boot/runtime.c", "dos/boot/sbi.c", "dos/boot/trap.c",
                       "dos/boot/fdt.c", "dos/runtime/libc/string.c", "dos/runtime/libc/printf.c", "dos/runtime/libc/malloc.c")]
CORE = [SG / "src" / (p + ".c") for p in
        ("glsl", "glsl_simt", "sg_kernels", "sg_state", "sg_raster", "sg_prof", "sg_texture")]
CORE += [SG / "src" / "sg_asm_bilinear.S"]
MANIFEST = SG / "sources.mk"
PIPELINE = [SG / path for path in re.findall(
    r"src/[A-Za-z0-9_]+\.[cS]", MANIFEST.read_text())]
PIPELINE_TESTS = ("clear", "framebin", "api", "fbo", "glsl-packing")
TESTS = {"interaction": "iakern_gl4es_validate", "bindings": "kernel_bindings_validate",
         "resolve": "resolve_validate", "stencil": "stencil_compare_validate", "copy": "copy_texture_validate",
         "alpha": "alpha_store_validate", "setup": "raster_setup_validate",
         "overlay": "overlay_validate", "dither": "dither_bias_validate",
         "derivative": "derivative_planes_validate", "depthplane": "depth_plane_validate",
         "clear": "clear_validate", "framebin": "framebin_validate",
         "api": "api_surface_host", "fbo": "fbo_caps_host", "glsl-packing": "glsl_test",
         "sampler-width": "sampler_width_validate"}
SCALABLE_TESTS = ("interaction", "bindings", "copy", "sampler-width", "clear",
                  "framebin", "api", "fbo", "glsl-packing")


def command(args, log):
    with log.open("w") as stream:
        result = subprocess.run([str(x) for x in args], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed; see {log}")


def core_for_test(test):
    if test in PIPELINE_TESTS:
        return PIPELINE
    if test in ("dither", "derivative", "sampler-width"):
        return []
    keep_raster = test in ("stencil", "alpha", "setup", "depthplane", "bindings")
    return [p for p in CORE
            if (p.stem != "sg_texture" or test == "copy")
            and (keep_raster or p.stem not in ("sg_raster", "sg_prof"))]


def build(vlen, args, pool):
    folder = args.out / ("scalable" if args.scalable else str(vlen))
    folder.mkdir(parents=True, exist_ok=True)
    flags = [f"-march=rva23s64_zbc_zbkb_zbkc_zbkx_zfh_zvfh_zvfbfwma_zvbc_zvkng_zvksg_zvl{vlen}b",
             "-mabi=lp64d", "-mcmodel=medany", "-mrvv-vector-bits=zvl", "-O2", "-g",
             "-ffreestanding", "-fno-pic", "-fno-common", "-fno-math-errno",
             "-ffunction-sections", "-fdata-sections",
             "-DSGL_BAREMETAL", "-DSGL_GATHER_RUNTIME_TOGGLE", f"-DSGL_SIMT_LANES={vlen // 16}",
             "-I" + str(RV), "-I" + str(SG / "src"), "-I" + str(SG / "include"), "-I" + str(SG / "test")]
    if args.scalable:
        flags[0] = "-march=rv64gcbv"
        flags[3:5] = ["-mrvv-vector-bits=scalable", "-O3"]
        flags[flags.index(f"-DSGL_SIMT_LANES={vlen // 16}")] = "-DSGL_SIMT_LANES=64"
    clang = Path(args.cc).name.lower().startswith("clang")
    if clang:
        flags = ["--target=riscv64-unknown-elf", "-fno-emulated-tls", *flags]
        if not args.scalable:
            flags[flags.index("-mrvv-vector-bits=zvl")] = f"-mrvv-vector-bits={vlen}"
        if args.sysroot:
            flags.extend(["-isystem", str(args.sysroot / "include")])
        linker = args.ld or shutil.which("riscv64-unknown-elf-ld")
        link_tool = [f"--ld-path={linker}"] if linker else ["-fuse-ld=lld"]
        runtime_libs = []
    else:
        flags.append("-fno-tree-loop-distribute-patterns")
        link_tool = []
        runtime_libs = ["-lgcc"]
    tests = {test: TESTS[test] for test in args.tests}
    core_sources = {p for test in tests for p in core_for_test(test)}
    sources = RT + sorted(core_sources) + [SG / "test" / (name + ".c") for name in tests.values()]
    digest = hashlib.sha256((str(args.cc) + repr(flags) + repr(link_tool) + repr(tests)).encode())
    digest.update(MANIFEST.read_bytes())
    digest.update((RV / 'dos/boot/linker.ld').read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(str(getattr(args, "setup_focused", False)).encode())
    for path in sorted(set(sources + list((SG / "src").glob("*.h")) +
                           list((SG / "src").glob("*.inc")) + list((SG / "test").glob("*.inc")) +
                           list((SG / "include").glob("*.h")) + list((SG / "test").glob("*.h")) +
                           list((RV / "dos/boot").glob("*.h")) + list((RV / "dos/runtime/libc").glob("*.h")))):
        digest.update(str(path).encode()); digest.update(path.read_bytes())
    stamp = folder / "build.sha256"
    key = digest.hexdigest()
    if not args.link_only and stamp.exists() and stamp.read_text() == key and all((folder / (t + ".elf")).exists() for t in tests):
        return []
    jobs = []
    objects = {}
    for source in sources:
        obj = folder / (source.name + ".o")
        objects[source] = obj
        if args.link_only:
            if not obj.exists():
                raise RuntimeError(f"Missing object for --link-only: {obj}")
        else:
            extra = []
            if source.name == "raster_setup_validate.c" and args.setup_focused:
                extra.append(f"-DSGL_SETUP_BENCH_FOCUSED={args.setup_focused}")
            if source.name == "framebin_validate.c":
                extra.append("-DSGL_VALIDATE_ONLY")
            if source.name == "glsl_test.c":
                extra.append("-Dmain=kmain")
            jobs.append(pool.submit(command, [args.cc, *flags, *extra, "-c", source, "-o", obj],
                                    folder / (source.name + ".build.log")))

    def link_all():
        for job in jobs:
            job.result()
        for test, name in tests.items():
            core = core_for_test(test)
            command([args.cc, *flags, *link_tool, "-nostdlib", "-Wl,--gc-sections",
                     "-Wl,-T" + str(RV / "dos/boot/linker.ld"),
                     *[objects[p] for p in RT + core], objects[SG / "test" / (name + ".c")],
                     *runtime_libs, "-o", folder / (test + ".elf")], folder / (test + ".link.log"))
        stamp.write_text(key)
        print(f"{folder.name}: {len(tests)} test payloads built", flush=True)
    return [link_all]



def run(vlen, test, args, repetition):
    folder = args.out / str(vlen)
    folder.mkdir(parents=True, exist_ok=True)
    elf_dir = args.out / "scalable" if args.scalable else folder
    elf = elf_dir / (test + ".elf")
    log = folder / f"{test}-{repetition}.log"
    cpu = (f"rv64,v=true,vlen={vlen},elen=64,vext_spec=v1.0,zba=true,zbb=true,zbs=true"
           if args.scalable else cpu_profile(vlen))
    command = [str(args.qemu), "-machine", "virt,acpi=off", "-cpu", cpu,
               "-smp", "1", "-m", "1G", "-display", "none", "-monitor", "none",
               "-bios", "default", "-serial", "file:" + log.as_posix(), "-kernel", str(elf)]
    try:
        returncode = qemu_run(command, args.timeout, args.cpu).returncode
    except subprocess.TimeoutExpired:
        with log.open("a") as stream:
            stream.write(f"\nQEMU timed out after {args.timeout}s\n")
        returncode = -1
    data = log.read_text(errors="replace") if log.exists() else ""
    passed = returncode == 0 and not any(
        token in data for token in ("PANIC", "FATAL", "FAIL", "MISMATCH"))
    if test == "interaction":
        passed &= "[gik] done." in data and "[gik-vs] kernel=YES maxdiff=0 e-6 bitmiss=0 OK" in data
        passed &= "bitmiss=0  OK(bit-exact)" in data
        values = re.findall(r"\[gik\] kernel (\d+) ns/frag", data)
        metrics = {"kernel_ns_per_fragment": int(values[-1])} if values else {}
    elif test == "bindings":
        passed &= "[bindings] PASS" in data
        metrics = {}
    elif test == "overlay":
        passed &= "[ovk] ALL PASS" in data
        metrics = {}
    elif test == "derivative":
        passed &= "[derivative-planes] PASS checked=256000 failures=0" in data
        metrics = {}
    elif test == "framebin":
        passed &= "[framebin] ALL PASS" in data
        metrics = {}
    elif test in ("api", "fbo"):
        passed &= f"{TESTS[test]}: ok" in data
        metrics = {}
    elif test == "glsl-packing":
        passed &= "RESULT: all checks passed" in data
        metrics = {}
    elif test == "sampler-width":
        passed &= re.search(r"\[sampler-width\] cases=\d+ failures=0 PASS", data) is not None
        metrics = {}
    elif test in ("stencil", "copy", "alpha", "setup", "dither", "depthplane", "clear"):
        passed &= f"[{test}] PASS" in data
        metrics = {}
    else:
        passed &= "[resolve] PASS 56" in data
        pairs = [(int(a), int(b)) for a, b in re.findall(r"legacy_ticks=(\d+) rvv_ticks=(\d+)", data)]
        metrics = {"legacy_ticks": statistics.median(a for a, _ in pairs),
                   "rvv_ticks": statistics.median(b for _, b in pairs),
                   "speedup": statistics.median(a / b for a, b in pairs)} if pairs else {}
    row = {"vlen": vlen, "test": test, "repetition": repetition, "cpu": getattr(args, "cpu", None), "passed": bool(passed),
           "elf_sha256": hashlib.sha256(elf.read_bytes()).hexdigest(),
           "log": str(log), **metrics}
    print(json.dumps(row), flush=True)
    return row


def main():
    local_cc = ROOT / "build/toolchain/install/bin" / ("riscv64-unknown-elf-gcc.exe" if os.name == "nt" else "riscv64-unknown-elf-gcc")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", type=Path, default=local_cc if local_cc.is_file() else shutil.which("riscv64-unknown-elf-gcc"))
    parser.add_argument("--sysroot", type=Path, help="RISC-V header sysroot for Clang")
    parser.add_argument("--ld", type=Path, help="Linker for Clang (defaults to RISC-V GNU ld when available)")
    parser.add_argument("--qemu", type=Path, default=find_qemu())
    parser.add_argument("--out", type=Path, default=RV / "build/doom-matrix")
    parser.add_argument("--vlens", nargs="+", type=int, choices=[128, 256, 512, 1024])
    parser.add_argument("--scalable", action="store_true", help="Run one rv64gcbv ELF per test at every VLEN")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--setup-focused", nargs="?", const=32, default=0, type=int, choices=[4,8,12,32], help="Long balanced tiny-triangle benchmark for this varying count (default 32); ignore its first two rounds")
    parser.add_argument("--cpu", type=int, help="Pin each single-hart QEMU benchmark to this logical CPU")
    parser.add_argument("--tests", nargs="+", choices=list(TESTS),
                        help="Payloads to build and run (scalable default: " + ", ".join(SCALABLE_TESTS) + ")")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--run-only", action="store_true")
    parser.add_argument("--link-only", action="store_true", help="Reuse already compiled matching objects after a link failure")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.tests is None:
        args.tests = SCALABLE_TESTS if args.scalable else tuple(TESTS)
    if args.vlens is None:
        args.vlens = [128, 256, 512] if args.scalable else [128, 256, 512, 1024]
    if not args.run_only and args.cc is None:
        parser.error("provide --cc or install riscv64-unknown-elf-gcc")
    if not args.run_only:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            widths = [128] if args.scalable else args.vlens
            finish = [fn for vlen in widths for fn in build(vlen, args, pool)]
            for fn in finish:
                fn()
    if not args.build_only:
        rows = [run(vlen, test, args, rep) for rep in range(args.repetitions)
                for vlen in args.vlens for test in args.tests]
        (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        if not all(row["passed"] for row in rows):
            raise SystemExit("Validation failed; inspect results.json and per-test logs")


if __name__ == "__main__":
    main()
