#!/usr/bin/env python3
"""rvv_mix.py -- static RVV instruction mix per function, for comparing compilers.

    python rvv_mix.py [--top N] [--match substr] A.o [B.o ...]

Disassembles each object with riscv64 objdump and prints, per function, the
counts that matter under QEMU TCG (see memory/softgles2-asm-tcg-goal):
  vfp    vector FP / FP-compare ops (softfloat helper each)
  vint   other vector ALU ops (inline host SIMD only when unmasked and vl==VLMAX)
  vld/vst unit-stride vector loads/stores
  vidx   indexed/strided vector loads/stores (helper, per-element)
  spill  whole-register stores/loads (vs<n>r / vl<n>re*) = register spills
  vset   vsetvli/vsetivli/vsetvl (ends the TB under TCG)
  csr    frm/fflags/CSR writes (also end the TB)
  sld/sst scalar loads/stores
When two or more objects are given, functions are matched by name and shown
side by side (first object = reference).
"""
import argparse
import collections
import re
import shutil
import subprocess

OBJDUMP = shutil.which('riscv64-unknown-elf-objdump') or \
    'C:/projects/dhewm3/build/toolchain/install/bin/riscv64-unknown-elf-objdump.exe'
KEYS = ('insn', 'vfp', 'vint', 'vld', 'vst', 'vidx', 'spill', 'vset', 'csr', 'sld', 'sst')


def classify(op, c):
    c['insn'] += 1
    if re.match(r'vs[1248]r\.v$|vl[1248]re\d+\.v$|vl[1248]r\.v$', op):
        c['spill'] += 1
    elif op.startswith(('vsetvl', 'vsetivli')):
        c['vset'] += 1
    elif re.match(r'v(l|s)(ux|ox|s)(e|ei|seg)', op) or re.match(r'vl(s|ux|ox)e', op):
        c['vidx'] += 1
    elif re.match(r'vle\d+(ff)?\.v$|vlm\.v$|vlseg', op):
        c['vld'] += 1
    elif re.match(r'vse\d+\.v$|vsm\.v$|vsseg', op):
        c['vst'] += 1
    elif op.startswith(('vf', 'vmf')):
        c['vfp'] += 1
    elif op.startswith('v'):
        c['vint'] += 1
    elif op in ('frrm', 'fsrm', 'fsrmi', 'fsflags', 'fsflagsi', 'fscsr', 'frflags', 'frcsr') or op.startswith('csr'):
        c['csr'] += 1
    elif re.match(r'(c\.)?(l[bhwd]u?|fl[wd]|c\.[lf][wd]sp?)$', op):
        c['sld'] += 1
    elif re.match(r'(c\.)?(s[bhwd]|fs[wd]|c\.[sf][wd]sp?)$', op):
        c['sst'] += 1


LLVM_OBJDUMP = shutil.which('llvm-objdump') or 'C:/Program Files/LLVM/bin/llvm-objdump.exe'


def mix(obj):
    # GNU objdump prints nothing for some clang objects (attribute mismatch);
    # llvm-objdump reads both.
    out = subprocess.run([LLVM_OBJDUMP, '-d', '--no-show-raw-insn', '-M', 'no-aliases', obj],
                         capture_output=True, text=True).stdout
    funcs = collections.defaultdict(collections.Counter)
    fn = None
    for line in out.splitlines():
        m = re.match(r'^[0-9a-f]+ <(.+)>:$', line)
        if m and not m.group(1).startswith('.L'):
            fn = re.sub(r'\.(constprop|isra|part|cold|lto_priv)\.\d+', '', m.group(1))
            continue
        if m:
            continue
        m = re.match(r'^\s+[0-9a-f]+:\s+(\S+)', line)
        if m and fn:
            classify(m.group(1), funcs[fn])
    return funcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('objs', nargs='+')
    ap.add_argument('--top', type=int, default=25)
    ap.add_argument('--match', default='')
    a = ap.parse_args()
    data = [mix(o) for o in a.objs]
    ref = data[0]
    names = [n for n in ref if a.match in n]
    names.sort(key=lambda n: -(ref[n]['vfp'] + ref[n]['vint'] + ref[n]['spill']))
    hdr = '%-44s ' % 'function' + ' '.join('%6s' % k for k in KEYS)
    print(hdr)
    tot = [collections.Counter() for _ in data]
    for n in names[:a.top]:
        for i, d in enumerate(data):
            c = d.get(n)
            tag = ('%-44s' % n[:44]) if i == 0 else ('%-44s' % ('  ' + a.objs[i].replace(chr(92), '/').split('/')[-1]))
            if c is None:
                print(tag + ' (missing: inlined or renamed)')
                continue
            tot[i].update(c)
            print(tag + ' ' + ' '.join('%6d' % c[k] for k in KEYS))
    print('-' * len(hdr))
    for i, t in enumerate(tot):
        print('%-44s ' % ('TOTAL ' + a.objs[i]) + ' '.join('%6d' % t[k] for k in KEYS))


if __name__ == '__main__':
    main()
