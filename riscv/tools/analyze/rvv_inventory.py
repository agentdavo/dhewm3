#!/usr/bin/env python3
"""rvv_inventory.py -- list every RVV operation the dOS/softgles2 stack uses.

Two views, both written as one Markdown report:

  source  every __riscv_v* intrinsic in the C/C++ sources, normalised to the
          instruction it selects (vfmacc.vv, vle32.v, ...) with the element
          types/LMULs it is used at, the files it appears in and a count.
  elf     (with --elf) the vector mnemonics actually present in a linked image,
          which also catches compiler auto-vectorisation and libc/memcpy code
          that no intrinsic names.

Anything outside base RVV 1.0 (Zve64d/V) is flagged, because the plain
rv64gcv build (ISA=rv64gcv) cannot use it: Zvfh/Zvfhmin (f16 element types),
Zvfbf*, Zvbb/Zvkb (bit-manip), Zvbc, Zvk* crypto.

    python riscv/tools/analyze/rvv_inventory.py                 # sources only
    python riscv/tools/analyze/rvv_inventory.py --elf build-rv-gcv128/dhewm3
    python riscv/tools/analyze/rvv_inventory.py --out riscv/build/rvv-inventory.md

Static counts include code behind #if branches that a given build may not
compile; the --elf view is the ground truth for one specific image.
"""
import argparse
import collections
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
DEFAULT_ROOTS = ['riscv/softgles2/src', 'riscv/dos', 'riscv/gl4es-bridge',
                 'neo/idlib/math/Simd_RVV.cpp']
EXTS = ('.c', '.h', '.inc', '.cpp', '.cc', '.hpp')
SKIP_DIRS = {'tests', 'test', '__pycache__', 'third_party', 'build'}

INTRIN_RE = re.compile(r'__riscv_(v[a-z0-9_]+)')
NOT_INTRINSICS = {'v_intrinsic', 'vector', 'v_min_vlen', 'v_elen', 'v_elen_fp',
                  'v', 'v_fixed_vlen'}
TYPE_RE = re.compile(r'^(?:(?:i|u|f|bf)(?:8|16|32|64)(?:mf[248]|m[1248])(?:x[2-8])?|b(?:1|2|4|8|16|32|64))$')
SEW_LMUL_RE = re.compile(r'^e(8|16|32|64)(mf[248]|m[1248])$')
POLICY = {'m', 'tu', 'mu', 'tum', 'tumu', 'rm'}

# Ops that need an extension beyond base V / Zve64d.
ZVBB = {'vandn', 'vbrev', 'vbrev8', 'vrev8', 'vclz', 'vctz', 'vcpop_v', 'vrol',
        'vror', 'vwsll'}
ZVBC = {'vclmul', 'vclmulh'}
ZVK = re.compile(r'^v(aes|sha2|sm3|sm4|ghsh|gmul)')
ZVFBF = {'vfncvtbf16', 'vfwcvtbf16', 'vfwmaccbf16'}

CATEGORIES = [
    ('Configuration', re.compile(r'^vsetvl')),
    ('Unit-stride / segment loads', re.compile(r'^vl(e|seg)\d+|^vlm$|^vle\d+ff')),
    ('Strided / indexed loads', re.compile(r'^vl(s|ux|ox)(e|seg)')),
    ('Unit-stride / segment stores', re.compile(r'^vs(e|seg)\d+|^vsm$')),
    ('Strided / indexed stores', re.compile(r'^vs(s|ux|ox)(e|seg)')),
    ('FP conversion', re.compile(r'^vf(w|n)?cvt')),
    ('FP widening / narrowing arithmetic', re.compile(r'^vfw')),
    ('FP reductions', re.compile(r'^vfred|^vfwred')),
    ('FP compares', re.compile(r'^vmf')),
    ('FP arithmetic', re.compile(r'^vf')),
    ('Integer compares', re.compile(r'^vms(eq|ne|lt|le|gt|ge)')),
    ('Mask logic and queries', re.compile(r'^vm(and|nand|andn|or|nor|orn|xor|xnor|not|set|clr|mv_m|sbf|sif|sof)|^vcpop_m|^vfirst|^viota|^vid')),
    ('Integer reductions', re.compile(r'^vred|^vwred')),
    ('Integer widening / narrowing', re.compile(r'^v(w|n)(add|sub|mul|macc|sra|srl|clip|cvt)|^v(s|z)ext')),
    ('Permutation / moves', re.compile(r'^v(rgather|slide|compress|mv|merge)')),
    ('Fixed-point', re.compile(r'^v(s?add|s?sub)u?_|^vsmul|^vssr|^vnclip|^vaaddu?|^vasubu?')),
    ('Bit-manip / crypto (non-base)', re.compile(r'^v(andn|brev|rev8|clz|ctz|rol|ror|wsll|clmul|aes|sha|sm3|sm4|gh)')),
    ('Type / register-group utilities', re.compile(r'^v(reinterpret|lmul|undefined|set|get|create)')),
    ('Integer arithmetic / logic', re.compile(r'^v')),
]


def parse_intrinsic(name):
    """'vfmacc_vf_f32m2_tu' -> (op, form, [types], policy)."""
    parts = name.split('_')
    op = parts[0]
    rest = parts[1:]
    policy = ''
    if rest and rest[-1] in POLICY:
        policy = rest.pop()
    types, form = [], []
    for p in rest:
        m = SEW_LMUL_RE.match(p)
        if TYPE_RE.match(p):
            types.append(p)
        elif m:
            types.append(f'e{m.group(1)}{m.group(2)}')
        else:
            form.append(p)
    # vcpop_m / vcpop_v are different instructions; keep the form for them.
    key = op
    if op in ('vcpop',) and form:
        key = f'{op}_{form[0]}'
    return key, '.'.join(form), types, policy


def mnemonic(op, form):
    if op.startswith('vsetvl'):
        return op
    if op in ('vreinterpret', 'vlmul', 'vundefined', 'vset', 'vget', 'vcreate'):
        return f'{op} (no instruction)'
    if op.startswith('vcpop_'):
        return op.replace('_', '.')
    return f'{op}.{form}' if form else op


def extension_of(op, types):
    if op in ZVBB or op.startswith('vcpop_v'):
        return 'Zvbb'
    if op in ZVBC:
        return 'Zvbc'
    if ZVK.match(op):
        return 'Zvk*'
    if op in ZVFBF or any(t.startswith('bf16') for t in types):
        return 'Zvfbf*'
    if any(t.startswith('f16') for t in types):
        return 'Zvfh/Zvfhmin'
    return ''


def category(op):
    for name, rx in CATEGORIES:
        if rx.search(op):
            return name
    return 'Other'


def iter_files(roots):
    for root in roots:
        path = os.path.join(PROJ, root)
        if os.path.isfile(path):
            yield path
            continue
        for dirpath, dirnames, filenames in os.walk(path):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                if fn.endswith(EXTS):
                    yield os.path.join(dirpath, fn)


def scan_sources(roots):
    ops = {}
    for path in iter_files(roots):
        rel = os.path.relpath(path, PROJ).replace('\\', '/')
        with open(path, encoding='utf-8', errors='replace') as f:
            text = f.read()
        for m in INTRIN_RE.finditer(text):
            name = m.group(1)
            if name in NOT_INTRINSICS or name.startswith('v_'):
                continue
            op, form, types, policy = parse_intrinsic(name)
            mn = mnemonic(op, form)
            e = ops.setdefault(mn, {'op': op, 'count': 0, 'types': collections.Counter(),
                                    'files': collections.Counter(), 'policies': set(),
                                    'spellings': set(), 'nonbase': {}})
            e['count'] += 1
            ext = extension_of(op, types)
            if ext:
                nb = e['nonbase'].setdefault('__riscv_' + name, [ext, 0, collections.Counter()])
                nb[1] += 1
                line = text.count('\n', 0, m.start()) + 1
                nb[2][f'{rel}:{line}'] += 1
            for t in types:
                e['types'][t] += 1
            e['files'][rel] += 1
            if policy:
                e['policies'].add(policy)
            e['spellings'].add('__riscv_' + name)
    return ops


def find_objdump(explicit):
    if explicit:
        return explicit
    for cand in (os.path.join(PROJ, 'build/toolchain/install/bin/riscv64-unknown-elf-objdump'),
                 'riscv64-unknown-elf-objdump', '/c/msys64/ucrt64/bin/riscv64-unknown-elf-objdump',
                 'C:/msys64/ucrt64/bin/riscv64-unknown-elf-objdump.exe'):
        p = shutil.which(cand) or (cand if os.path.isfile(cand) else None)
        if p:
            return p
    sys.exit('error: riscv64-unknown-elf-objdump not found (pass --objdump)')


def scan_elf(elf, objdump):
    out = subprocess.run([objdump, '-d', '--no-show-raw-insn', elf],
                         capture_output=True, text=True, errors='replace', check=True).stdout
    insn = collections.Counter()
    funcs = collections.defaultdict(collections.Counter)
    cur = '?'
    fn_re = re.compile(r'^[0-9a-f]+ <(.+)>:$')
    ln_re = re.compile(r'^\s+[0-9a-f]+:\s+(v[a-z0-9.]+)\s')
    for line in out.splitlines():
        m = fn_re.match(line)
        if m:
            cur = m.group(1)
            continue
        m = ln_re.match(line)
        if m:
            insn[m.group(1)] += 1
            funcs[cur][m.group(1)] += 1
    return insn, funcs


def fmt_counter(c, limit=None):
    items = c.most_common(limit)
    return ', '.join(f'`{k}`×{v}' if v > 1 else f'`{k}`' for k, v in items)


def report(ops, elf_info, roots):
    lines = ['# RVV usage inventory', '',
             'Generated by `riscv/tools/analyze/rvv_inventory.py`. Scanned: '
             + ', '.join(f'`{r}`' for r in roots) + ' (test directories excluded).', '']
    total = sum(e['count'] for e in ops.values())
    spell = sum(len(e['spellings']) for e in ops.values())
    nonbase = {sp: v for e in ops.values() for sp, v in e['nonbase'].items()}
    lines += [f'- **{len(ops)}** distinct instructions/operations, from **{spell}** distinct intrinsic spellings, '
              f'**{total}** call sites.',
              f'- Intrinsic spellings outside base RVV 1.0: **{len(nonbase)}** '
              '(an `ISA=rv64gcv` build compiles them only if their `#if __riscv_<ext>` guard is true).', '']
    if nonbase:
        lines += ['## Outside base RVV 1.0', '', '| Intrinsic | Needs | Uses | Where |', '|---|---|---:|---|']
        for sp, (ext, n, where) in sorted(nonbase.items()):
            lines.append(f'| `{sp}` | {ext} | {n} | {fmt_counter(where, 6)} |')
        lines.append('')
    bycat = collections.defaultdict(list)
    for mn, e in ops.items():
        bycat[category(e['op'])].append((mn, e))
    order = [c for c, _ in CATEGORIES] + ['Other']
    lines += ['## By category (source intrinsics)', '']
    for cat in order:
        rows = bycat.get(cat)
        if not rows:
            continue
        lines += [f'### {cat} ({len(rows)})', '', '| Instruction | Uses | Element type / LMUL | Policies | Files |',
                  '|---|---:|---|---|---|']
        for mn, e in sorted(rows, key=lambda r: (-r[1]['count'], r[0])):
            lines.append(f"| `{mn}` | {e['count']} | {fmt_counter(e['types']) or '-'} | "
                         f"{', '.join(sorted(e['policies'])) or '-'} | {fmt_counter(e['files'], 4)}"
                         f"{' …' if len(e['files']) > 4 else ''} |")
        lines.append('')
    lmul = collections.Counter()
    for e in ops.values():
        for t, n in e['types'].items():
            m = re.search(r'(mf[248]|m[1248])', t)
            if m:
                lmul[m.group(1)] += n
    lines += ['## LMUL distribution (type mentions)', '', fmt_counter(lmul), '']
    if elf_info:
        elf, insn, funcs = elf_info
        lines += [f'## Vector instructions in `{elf}`', '',
                  f'**{len(insn)}** distinct vector mnemonics, **{sum(insn.values())}** static instructions.', '',
                  '| Mnemonic | Static count |', '|---|---:|']
        for k, v in insn.most_common():
            lines.append(f'| `{k}` | {v} |')
        lines += ['', '### Functions with the most vector instructions', '',
                  '| Function | Vector insns | Top mnemonics |', '|---|---:|---|']
        top = sorted(funcs.items(), key=lambda kv: -sum(kv[1].values()))[:40]
        for fn, c in top:
            lines.append(f'| `{fn}` | {sum(c.values())} | {fmt_counter(c, 6)} |')
        lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roots', nargs='*', default=DEFAULT_ROOTS, help='paths relative to the repo root')
    ap.add_argument('--elf', help='linked image to disassemble as well')
    ap.add_argument('--objdump', help='riscv64 objdump to use for --elf')
    ap.add_argument('--out', default=os.path.join(PROJ, 'riscv/build/rvv-inventory.md'))
    a = ap.parse_args()
    ops = scan_sources(a.roots)
    elf_info = None
    if a.elf:
        insn, funcs = scan_elf(a.elf, find_objdump(a.objdump))
        elf_info = (a.elf, insn, funcs)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
        f.write(report(ops, elf_info, a.roots))
    print(f'[rvv-inventory] {len(ops)} operations -> {a.out}')


if __name__ == '__main__':
    main()
