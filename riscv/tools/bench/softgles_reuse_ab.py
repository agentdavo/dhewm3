#!/usr/bin/env python3
"""Sequential whole-engine A/B phases in one frozen scene (Windows QEMU).

Debugger changes and captures occur outside measured windows. Discard complete
warmup frames after every stop. Report host frame intervals and guest frame time;
never compare profiling-enabled phases with ordinary timing phases.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'riscv/tools'))
from common.qemu import Debugger, cpu_profile, find_qemu


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--elf', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--phases', type=Path, required=True, help='JSON list of name/ints phases')
    ap.add_argument('--live-phases', action='store_true', help='Reload the phase list between windows, allowing additional experiments without reboot')
    ap.add_argument('--samples', type=int, default=10)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--affinity', type=lambda v: int(v, 0), default=0x40141)
    ap.add_argument('--priority', choices=['normal', 'above-normal'], default='normal')
    ap.add_argument('--yaw', type=int, default=174)
    ap.add_argument('--startup-timeout', type=int, default=360,
                    help='Seconds to wait for the initial rendered frame before the fixed-camera command; excluded from timing')
    a = ap.parse_args()
    if a.samples < 2 or a.warmup < 2:
        ap.error('Use at least two samples and two warmup frames')
    a.elf = a.elf.resolve(); a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    nm = 'C:/msys64/ucrt64/bin/riscv64-unknown-elf-nm.exe'
    symbols = {}
    for line in subprocess.check_output([nm, str(a.elf)], text=True).splitlines():
        f = line.split()
        if len(f) == 3: symbols[f[2]] = int(f[0], 16)
    phases = json.loads(a.phases.read_text())
    for phase in phases:
        for symbol in phase.get('ints', {}):
            if symbol not in symbols: raise ValueError('Missing symbol: ' + symbol)
    serial = a.out / 'serial.log'
    cmd = [str(find_qemu()), '-machine', 'virt,acpi=off', '-accel', 'tcg,thread=multi,tb-size=256',
           '-cpu', cpu_profile(1024), '-smp', '4', '-m', '4G', '-bios', 'default',
           '-kernel', str(a.elf), '-display', 'none', '-serial', 'file:' + str(serial),
           '-monitor', 'tcp:127.0.0.1:45509,server,nowait', '-gdb', 'tcp:127.0.0.1:45510',
           '-global', 'virtio-mmio.force-legacy=false', '-drive',
           'file=' + (ROOT / 'riscv/build/layout/doom-smoke.img').as_posix() + ',format=raw,id=hd0,if=none',
           '-device', 'virtio-blk-device,drive=hd0', '-device', 'virtio-gpu-device',
           '-device', 'virtio-keyboard-device', '-device', 'virtio-tablet-device', '-snapshot']
    metadata = dict(elf=str(a.elf), sha256=hashlib.sha256(a.elf.read_bytes()).hexdigest(),
                    affinity=hex(a.affinity), priority=a.priority, command=cmd, phases=phases,
                    samples=a.samples, warmup=a.warmup, yaw=a.yaw)
    (a.out / 'run.json').write_text(json.dumps(metadata, indent=2))
    with (a.out / 'stderr.log').open('w') as err:
        proc = subprocess.Popen(cmd, stdout=err, stderr=err,
                                env=dict(os.environ,TEMP=str(a.out),TMP=str(a.out)),
                                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP |
                                (subprocess.ABOVE_NORMAL_PRIORITY_CLASS if a.priority == 'above-normal' else subprocess.NORMAL_PRIORITY_CLASS))
    affinity = ctypes.WinDLL('kernel32', use_last_error=True).SetProcessAffinityMask
    affinity.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; affinity.restype = ctypes.c_int
    get_times = ctypes.WinDLL('kernel32', use_last_error=True).GetProcessTimes
    get_times.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
    get_times.restype = ctypes.c_int
    results = []

    def cpu_ms():
        times = [ctypes.c_ulonglong() for _ in range(4)]
        if not get_times(int(proc._handle), *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        return (times[2].value + times[3].value) / 10000.0

    def log():
        if proc.poll() is not None: raise RuntimeError('QEMU exited early')
        return serial.read_text(errors='replace') if serial.exists() else ''

    def wait_for(predicate, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            s = log()
            if predicate(s): return s
            time.sleep(.1)
        raise TimeoutError('Engine did not reach the required frame boundary')

    try:
        if not affinity(int(proc._handle), a.affinity): raise ctypes.WinError(ctypes.get_last_error())
        print('Started', proc.pid, a.out, flush=True)
        wait_for(lambda s: 'stage=map-ready' in s, 480)
        d = Debugger(45510, 45509)
        try:
            command = (f'bm_scenicWarp 0; bm_benchVantage 0; in_scriptedMove 0; '
                       f'in_scriptedYawPerTic 0; g_stopTime 1; g_skipViewEffects 1; '
                       f'setviewpos -700 -1380 176 {a.yaw}; r_glprof 0; com_showFPS 0; r_screenFraction 100; '
                       f'image_anisotropy; image_filter; bm_mip; bm_sglDbgDraws\n\0')
            data = command.encode()
            if len(data) > 512: raise ValueError('Mailbox overflow')
            sequence = struct.unpack('<I', d.read(symbols['bm_debug_sequence'], 4))[0] + 1
            d.write(symbols['bm_debug_command'], data)
            d.write(symbols['bm_debug_sequence'], struct.pack('<I', sequence))
        finally: d.close()
        wait_for(lambda s: f'[debug-command] completed={sequence}' in s, a.startup_timeout)
        phase_index = 0
        while True:
            if a.live_phases:
                phases = json.loads(a.phases.read_text())
                metadata['phases'] = phases
                (a.out/'run.json').write_text(json.dumps(metadata, indent=2))
            if phase_index >= len(phases): break
            phase = phases[phase_index]
            for symbol in phase.get('ints', {}):
                if symbol not in symbols: raise ValueError('Missing symbol: ' + symbol)
            d = Debugger(45510, 45509)
            try:
                counters = ['sgl_setup_cache_hits','sgl_setup_cache_misses']
                before = {k:struct.unpack('<Q',d.read(symbols[k],8))[0] for k in counters if k in symbols}
                for symbol, value in phase.get('ints', {}).items():
                    d.write(symbols[symbol], struct.pack('<i', value))
                observed = {k:struct.unpack('<i',d.read(symbols[k],4))[0] for k in
                            ['sgl_diag_enabled','sgl_fragment_rows','sgl_fragment_sample_groups','sgl_lod_deriv_enabled',
                             'sgl_fragment_fetch_groups','sgl_fragment_fetch_lanes','sgl_fragment_fetch_weights',
                             'sgl_fragment_cube_active',
                             'sgl_fragment_direct_inputs',
                             'sgl_fragment_late_vectors', 'sgl_fragment_sampler_reuse',
                             'sgl_light_probe_enabled','sgl_dbg_iak_light_unity',
                             'sgl_mip_enabled','sgl_mip_trilinear_enabled',
                             'sgl_rvv_mag_downgrade_enabled','sgl_vary_setup_lazy'] if k in symbols}
            finally: d.close()
            # The in-flight frame may straddle a switch. Three full frame ends
            # plus one interval anchor are discarded before measured intervals.
            offset = len(log()); pending = ''; events = []; geometry = None
            deadline = time.monotonic() + 300
            while len(events) < a.warmup + a.samples + 1:
                if time.monotonic() > deadline: raise TimeoutError('Phase timed out')
                s = log(); pending += s[offset:]; offset = len(s)
                lines = pending.split('\n'); pending = lines.pop()
                now = time.monotonic()
                for line in lines:
                    m = re.search(r'views:(\d+) draws:(\d+) tris:(\d+) \(shdw:(\d+)\)', line)
                    if m: geometry = tuple(map(int, m.groups()))
                    m = re.search(r'frame:(\d+) all:(\d+) gfr:\s*(\d+) rf:\s*(\d+) bk:\s*(\d+)', line)
                    if m: events.append(dict(host=now, cpu_ms=cpu_ms(), frame=int(m[1]), guest_ms=int(m[2]), geometry=geometry))
                time.sleep(.02)
            measured = events[a.warmup:]
            wall = [1000*(b['host']-c['host']) for c,b in zip(measured, measured[1:])]
            cpu = [b['cpu_ms']-c['cpu_ms'] for c,b in zip(measured, measured[1:])]
            if any(x <= 0 for x in wall): raise RuntimeError('Polling missed individual frame boundaries')
            row = dict(name=phase['name'], ints=phase.get('ints', {}), observed_ints=observed,
                       frame_ids=[x['frame'] for x in measured[1:]],
                       profiling=bool(phase.get('ints', {}).get('sgl_prof_enabled',0)),
                       wall_ms=wall, guest_ms=[x['guest_ms'] for x in measured[1:]],
                       geometry=[x['geometry'] for x in measured[1:]],
                       wall_median_ms=statistics.median(wall),
                       process_cpu_ms=cpu, process_cpu_median_ms=statistics.median(cpu))
            if before:
                d = Debugger(45510, 45509)
                try:
                    row['cache_counters_including_warmup']={k:struct.unpack('<Q',d.read(symbols[k],8))[0]-v for k,v in before.items()}
                finally: d.close()
            capture = a.out / (phase['name'] + '.png')
            subprocess.run([sys.executable, str(ROOT/'riscv/tools/debug/visual_probe.py'),
                            '--elf', str(a.elf), '--nm', nm, '--gdb-port', '45510',
                            '--monitor-port', '45509', '--capture', str(capture)], check=True)
            row['capture_sha256'] = hashlib.sha256(capture.read_bytes()).hexdigest()
            results.append(row)
            (a.out/'results.json').write_text(json.dumps(results, indent=2))
            print(json.dumps({k:row[k] for k in (
                'name','profiling','wall_median_ms','process_cpu_median_ms','capture_sha256')}), flush=True)
            phase_index += 1
    finally:
        if proc.poll() is None: proc.terminate()
        proc.wait(timeout=15)


if __name__ == '__main__': main()
