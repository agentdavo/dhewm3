#!/usr/bin/env python3
"""Extract reproducible static RVV evidence from a dOS ELF or library archive.

Instruction counts describe the binary, not executed counts or CPU time.
Whole-register traffic is flagged for manual spill review, not called a spill
automatically. Run from any host with matching RISC-V binutils.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess

DEFAULT = (r'^(sgl_raster_tri_prog|raster_tri_.*|sgl_raster_tri_prepared|sgl_tri_setup_init|flush_rows|sg_vertex_prog_.*|sg_clip_.*|clip_space_for_vertex|'
           r'fb_work|fb_tile_emit|sg_framebin_flush|sg_mt_.*|glsl_run_vertex.*|'
           r'glsl_run_fragment.*|simt_run_ir|glsl_[fv]s_kernel_.*|'
           r'glsl_fs_(sampler_)?derivative_mask|sampler_needs_derivatives|bound_sampler_needs_derivatives|'
           r'sg_frag_batch_.*|glsl_fs_batch_sampler_layout|sgl_raster_rows_.*|flush_row_group|'
           r'iak_(group|fetch|plan|cube_fetch|cube_active)_.*|iak_sample2d_.*|sgl_sample_cube_rows|cube_sample_face_rows|sgl_rvv_sample.*|sgl_rvv_tex_gather.*|'
           r'sgl_rvv_(exp2|log2).*|draw_prog|dvgpu_present_rgba_gamma|dos_gl_present)'
           r'(?:\.(?:isra|constprop|part)\.\d+)*$')


def run(*args):
    return subprocess.check_output(args, text=True, errors='replace')


def audit(elf, out, prefix, pattern, *, relocatable=False, quiet=False):
    out.mkdir(parents=True, exist_ok=True)
    suffix = '.exe' if Path(prefix + 'nm.exe').is_file() else ''
    nm, objdump, readelf = [prefix + n + suffix for n in ('nm', 'objdump', 'readelf')]
    symbols = []
    for line in run(nm, '-S', '-n', '--defined-only', str(elf)).splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[2] in ('t', 'T') and re.search(pattern, parts[3]):
            symbols.append((int(parts[0], 16), int(parts[1], 16), parts[3]))
    report = dict(elf=str(elf.resolve()), sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),
                  caveat='Static instruction sites, not dynamic frequency. Whole-register memory operations need manual spill analysis.',
                  binutils=run(objdump, '--version').splitlines()[0], functions=[])
    (out / 'elf-metadata.txt').write_text(run(readelf, '-h', '-A', '-p', '.comment', str(elf)), encoding='utf-8')
    for address, size, name in symbols:
        # Function sections in relocatable objects can all start at zero.
        # Address ranges alone would accidentally include unrelated sections.
        selection = [f'--disassemble={name}', '-r'] if relocatable else [
            f'--start-address={address}', f'--stop-address={address+size}']
        asm = run(objdump, '-d', '--no-show-raw-insn', '-M', 'no-aliases', *selection, str(elf))
        instructions = []
        for line in asm.splitlines():
            m = re.match(r'^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$', line)
            if m and not m[2].startswith('R_'):
                instructions.append((m[1], m[2], m[3]))
        ops = collections.Counter(i[1] for i in instructions)
        vector = sum(n for op, n in ops.items() if op.startswith('v'))
        whole = [dict(address=a, op=o, operands=x) for a,o,x in instructions
                 if re.match(r'v(s[1248]r|l[1248]re\d+)\.v$', o)]
        calls = [dict(address=a, op=o, operands=x) for a,o,x in instructions
                 if (o in ('jal', 'jalr', 'c.jalr') and (o=='c.jalr' or x.startswith('ra,')))]
        vtypes = collections.Counter(x for _,o,x in instructions if o in ('vsetvli','vsetivli','vsetvl'))
        file = re.sub(r'[^a-zA-Z0-9_.-]', '_', name)+'.asm'
        (out / file).write_text(asm, encoding='utf-8')
        row = dict(name=name,address=hex(address),bytes=size,instructions=len(instructions),vector_sites=vector,
                   vset_sites=sum(n for op,n in ops.items() if op.startswith('vset')),
                   whole_register_memory_sites=len(whole),whole_register_memory=whole,
                   calls=calls,vtypes=dict(vtypes),opcodes=dict(ops),assembly=file)
        report['functions'].append(row)
    (out / 'elf-audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if not quiet:
        print(json.dumps(dict(sha256=report['sha256'],functions=len(symbols),out=str(out)),indent=2))
    return report


def audit_archive(archive, out, prefix, pattern):
    out.mkdir(parents=True, exist_ok=True)
    objects = out / 'objects'
    objects.mkdir(exist_ok=True)
    suffix = '.exe' if Path(prefix + 'ar.exe').is_file() else ''
    ar = prefix + 'ar' + suffix
    members = run(ar, 't', str(archive)).splitlines()
    report = dict(archive=str(archive.resolve()), sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  caveat='Static instruction sites, not dynamic frequency. Whole-register memory operations require manual review.',
                  functions=[])
    for index, member in enumerate(members):
        safe_name = f'{index:03d}-' + re.sub(r'[^a-zA-Z0-9_.-]', '_', member)
        obj = objects / safe_name
        obj.write_bytes(subprocess.check_output([ar, 'p', str(archive), member]))
        sub = audit(obj, out / safe_name, prefix, pattern, relocatable=True, quiet=True)
        for row in sub['functions']:
            row['member'] = member
            row['assembly'] = safe_name + '/' + row['assembly']
            report['functions'].append(row)
    (out / 'elf-audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(dict(sha256=report['sha256'],members=len(members),functions=len(report['functions']),out=str(out)),indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--elf', type=Path)
    source.add_argument('--archive', type=Path, help='Audit each object in the actual static library')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prefix', default='riscv64-unknown-elf-')
    p.add_argument('--symbols', default=DEFAULT)
    args = p.parse_args()
    if args.archive:
        audit_archive(args.archive,args.out,args.prefix,args.symbols)
    else:
        audit(args.elf,args.out,args.prefix,args.symbols)
