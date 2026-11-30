#!/usr/bin/env python3
"""nsprof_stats.py -- compare softgles2 [nsprof] zone timings across runs.

Feed it one serial log per configuration (typically one per VLEN, or per ISA):

    python riscv/tools/analyze/nsprof_stats.py run-v128.log run-v256.log run-v1024.log
    python riscv/tools/analyze/nsprof_stats.py --skip 1 --md riscv/build/nsprof-vlen.md *.log

Each log may hold several reports (one every NSPROF_INTERVAL frames). Reports
are summed per log after dropping the first --skip of them (default 1: the
first window contains level load / shader link / first-touch faults).

Output, per zone: ns per frame, calls per frame, mean ns per call and p99 bound,
then for every run after the first the per-frame ratio against the first run --
so with logs ordered by VLEN the ratio column reads directly as "how much this
zone gained or lost from the wider vector". Zones are inclusive (see
softgles2/src/sg_nsprof.h), so columns do not add up to wall time.

Caveat that applies to every number: the `clock=` field of the header says which
counter was used. Under QEMU the cycle counter is the HOST TSC, i.e. emulation
cost, which tracks real silicon only loosely; compare configurations under the
same QEMU build, sequentially, with pinned harts (riscv/AGENTS.md).
"""
import argparse
import collections
import re
import sys

HDR = re.compile(r'\[nsprof\] frames=(\d+) wall_us=(\d+) vlen=(\d+) lanes=(\d+) isa=(\S+) harts=(\d+) clock=(\S+) ovh_ns=(\d+)')
ZONE = re.compile(r'\[nsprof\] zone=(\S+) calls=(\d+) total_us=(\d+) avg_ns=(\d+) min_ns=(\d+) '
                  r'p50_ns<=(\d+) p99_ns<=(\d+) max_ns=(\d+)')


def parse(path, skip):
    reports = []
    cur = None
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = HDR.search(line)
            if m:
                cur = {'frames': int(m.group(1)), 'wall_us': int(m.group(2)), 'vlen': int(m.group(3)),
                       'lanes': int(m.group(4)), 'isa': m.group(5), 'harts': int(m.group(6)),
                       'clock': m.group(7), 'ovh': int(m.group(8)), 'zones': {}}
                reports.append(cur)
                continue
            m = ZONE.search(line)
            if m and cur is not None:
                cur['zones'][m.group(1)] = {'calls': int(m.group(2)), 'total_us': int(m.group(3)),
                                            'p99': int(m.group(7)), 'max': int(m.group(8))}
    used = reports[skip:] if len(reports) > skip else reports[-1:]
    if not used:
        sys.exit(f'{path}: no [nsprof] reports (build with NSPROF=1)')
    agg = {'path': path, 'reports': len(used), 'dropped': len(reports) - len(used),
           'frames': sum(r['frames'] for r in used), 'wall_us': sum(r['wall_us'] for r in used),
           'zones': collections.defaultdict(lambda: {'calls': 0, 'total_us': 0, 'p99': 0, 'max': 0})}
    for k in ('vlen', 'lanes', 'isa', 'harts', 'clock', 'ovh'):
        agg[k] = used[-1][k]
    for r in used:
        for z, v in r['zones'].items():
            a = agg['zones'][z]
            a['calls'] += v['calls']; a['total_us'] += v['total_us']
            a['p99'] = max(a['p99'], v['p99']); a['max'] = max(a['max'], v['max'])
    return agg


def label(r):
    return f"{r['isa']}/v{r['vlen']}"


def table(runs):
    base = runs[0]
    zones = sorted({z for r in runs for z in r['zones']},
                   key=lambda z: -base['zones'].get(z, {'total_us': 0})['total_us'])
    out = []
    out.append('| run | frames | ms/frame | lanes | harts | clock | zone ovh |')
    out.append('|---|---:|---:|---:|---:|---|---:|')
    for r in runs:
        out.append(f"| `{label(r)}` ({r['path']}) | {r['frames']} | {r['wall_us'] / max(r['frames'], 1) / 1000:.2f} | "
                   f"{r['lanes']} | {r['harts']} | {r['clock']} | {r['ovh']} ns |")
    out.append('')
    if any('framebin_flush' in r['zones'] for r in runs):
        out.append('| run | flush ms/frame | flush share of wall | raster calls/frame | fragment batches/frame | kernel worker µs/batch |')
        out.append('|---|---:|---:|---:|---:|---:|')
        for r in runs:
            frames = r['frames']
            flush = r['zones'].get('framebin_flush', {}).get('total_us')
            triangles = r['zones'].get('tri_raster', {}).get('calls')
            batches = r['zones'].get('fs_batch', {}).get('calls')
            kernel = r['zones'].get('fs_kernel', {})
            values = (
                flush / frames / 1000 if flush is not None and frames else None,
                100 * flush / r['wall_us'] if flush is not None and r['wall_us'] else None,
                triangles / frames if triangles is not None and frames else None,
                batches / frames if batches is not None and frames else None,
                kernel['total_us'] / kernel['calls'] if kernel.get('calls') else None,
            )
            columns = ' | '.join(f'{value:,.2f}' if value is not None else '—' for value in values)
            out.append(f"| `{label(r)}` | {columns} |")
        out.append('')
        out.append('Flush share is a percentage. Kernel worker time sums overlapping measurements across harts.')
        out.append('')
    head = '| zone |' + ''.join(f" {label(r)} us/frame | calls/frame | ns/call | p99<=ns |" for r in runs)
    head += ''.join(f' vs {label(base)} |' for r in runs[1:])
    out.append(head)
    out.append('|---|' + '---:|' * (4 * len(runs) + len(runs) - 1))
    for z in zones:
        row = f'| `{z}` |'
        per = []
        for r in runs:
            v = r['zones'].get(z)
            fr = max(r['frames'], 1)
            if not v or not v['calls']:
                row += ' - | - | - | - |'; per.append(None); continue
            us = v['total_us'] / fr
            per.append(us)
            row += f" {us:,.1f} | {v['calls'] / fr:,.1f} | {v['total_us'] * 1000 / v['calls']:,.0f} | {v['p99']:,} |"
        for p in per[1:]:
            row += f' {p / per[0]:.2f}x |' if (p is not None and per[0]) else ' - |'
        out.append(row)
    return '\n'.join(out)


AB = re.compile(r'\[nsprof-ab\] f=(\d+) phase=(\d) us=(\d+)')


def tile_ab(path, skip_frames):
    """Paired in-process A/B from [nsprof-ab] lines (BAREMETAL_TILE_AB=1).

    Each frame is paired with the next one, which ran under the other phase;
    the per-pair ratio alt/base cancels host-load drift slower than two frames.
    Reports the median and interquartile range of those ratios."""
    frames = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = AB.search(line)
            if m:
                frames.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    frames = frames[skip_frames:]
    if len(frames) < 4:
        return None
    ratios = []
    for (f0, p0, u0), (f1, p1, u1) in zip(frames, frames[1:]):
        if f1 != f0 + 1 or p0 == p1 or not u0 or not u1:
            continue
        base, alt = (u0, u1) if p0 == 0 else (u1, u0)
        ratios.append(alt / base)
    if not ratios:
        return None
    ratios.sort()
    q = lambda p: ratios[min(len(ratios) - 1, int(p * (len(ratios) - 1) + 0.5))]
    base_us = sorted(u for _, p, u in frames if p == 0)
    alt_us = sorted(u for _, p, u in frames if p == 1)
    med = lambda v: v[len(v) // 2] if v else 0
    return (f"[tile-ab] {path}: {len(frames)} frames, {len(ratios)} adjacent pairs. "
            f"median frame base {med(base_us) / 1000:.1f} ms, alt {med(alt_us) / 1000:.1f} ms. "
            f"alt/base per pair: median {q(0.5):.3f} (IQR {q(0.25):.3f}-{q(0.75):.3f}) "
            f"-> base is {q(0.5):.2f}x faster than alt" if q(0.5) >= 1 else
            f"[tile-ab] {path}: {len(frames)} frames, {len(ratios)} pairs; alt/base median {q(0.5):.3f} "
            f"(IQR {q(0.25):.3f}-{q(0.75):.3f}) -> alt is {1 / q(0.5):.2f}x faster than base")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--skip', type=int, default=1, help='leading reports to drop per log (default 1)')
    ap.add_argument('--skip-ab-frames', type=int, default=30,
                    help='leading [nsprof-ab] frames to drop (level start, BENCH camera settle)')
    ap.add_argument('--md', help='also write the table to this Markdown file')
    a = ap.parse_args()
    runs = [parse(p, a.skip) for p in a.logs]
    t = table(runs)
    print(t)
    for p in a.logs:
        s = tile_ab(p, a.skip_ab_frames)
        if s:
            print(s)
            t += '\n\n' + s
    if a.md:
        with open(a.md, 'w', encoding='utf-8', newline='\n') as f:
            f.write('# softgles2 nsprof comparison\n\n' + t + '\n')


if __name__ == '__main__':
    main()
