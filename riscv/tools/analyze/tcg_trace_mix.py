#!/usr/bin/env python3
"""tcg_trace_mix.py -- dynamic instruction mix per function from a QEMU log.

Run QEMU with  -d in_asm,exec,nochain -D <log>  (nochain makes every TB
execution appear as an exec line). This joins the two:
  * in_asm blocks give each translation block's guest instructions;
  * exec lines ("Trace N: ... [<cs_base>/<pc>/<flags>/<cflags>]") count runs.
Instructions are attributed to functions by address range taken from the ELF's
symbol table (riscv64 nm), so you get, per function: TB executions (= TB
exits/lookups, which cost real time under TCG), executed guest instructions by
mnemonic, and how many were vector / FP-vector / vsetvl / CSR.

    python riscv/tools/analyze/tcg_trace_mix.py qemu.log app.elf run_c sgl_asm_bilinear_rows_m2
"""
import collections
import re
import shutil
import subprocess
import sys


def symbols(elf):
    nm = shutil.which('riscv64-unknown-elf-nm') or 'C:/projects/dhewm3/build/toolchain/install/bin/riscv64-unknown-elf-nm.exe'
    out = subprocess.run([nm, '-S', '--defined-only', elf], capture_output=True, text=True).stdout
    syms = []
    for line in out.splitlines():
        p = line.split()
        if len(p) == 4 and p[2] in 'tTwW':
            syms.append((int(p[0], 16), int(p[1], 16), p[3]))
    return syms


def main():
    log, elf, *wanted = sys.argv[1:]
    syms = [s for s in symbols(elf) if any(s[2].startswith(w) for w in wanted)]
    ranges = [(a, a + n, name) for a, n, name in syms]

    def owner(pc):
        for a, b, name in ranges:
            if a <= pc < b:
                return name
        return None

    blocks = {}             # tb pc -> list of mnemonics
    execs = collections.Counter()
    cur = None
    ins_re = re.compile(r'^0x([0-9a-f]+):\s+[0-9a-f]+\s+(\S+)')
    exec_re = re.compile(r'Trace \d+: \S+ \[[0-9a-f]+/([0-9a-f]+)/')
    with open(log, encoding='utf-8', errors='replace') as f:
        for line in f:
            if line.startswith('IN:'):
                cur = []
                continue
            m = ins_re.match(line)
            if m and cur is not None:
                if not cur:
                    blocks[int(m.group(1), 16)] = cur
                cur.append(m.group(2))
                continue
            if not line.strip():
                cur = None
                continue
            m = exec_re.search(line)
            if m:
                execs[int(m.group(1), 16)] += 1
    per = collections.defaultdict(collections.Counter)
    tbs = collections.Counter()
    for pc, n in execs.items():
        name = owner(pc)
        if not name or pc not in blocks:
            continue
        tbs[name] += n
        for op in blocks[pc]:
            per[name][op] += n
    for name in sorted(per):
        c = per[name]
        tot = sum(c.values())
        vec = sum(v for k, v in c.items() if k.startswith('v'))
        vfp = sum(v for k, v in c.items() if k.startswith(('vf', 'vmf')))
        vset = sum(v for k, v in c.items() if k.startswith('vsetvl') or k == 'vsetivli')
        csr = sum(v for k, v in c.items() if k.startswith(('csr', 'fsrm', 'frrm', 'fscsr', 'frcsr', 'fsflags')))
        print(f'== {name}: TB executions {tbs[name]}, guest insns {tot}, vector {vec} '
              f'(FP {vfp}), vsetvl {vset}, CSR {csr}')
        print('   ' + ', '.join(f'{k}x{v}' for k, v in c.most_common()))


if __name__ == '__main__':
    main()
