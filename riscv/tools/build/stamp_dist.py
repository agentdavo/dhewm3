#!/usr/bin/env python3
"""Copy explicitly selected RISC-V ELF payloads into an identifiable distribution."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('payloads', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'riscv/build/dist')
    args = parser.parse_args()
    entries = []
    names = set()
    # Validate the entire selection before writing anything.
    for path in args.payloads:
        data = path.read_bytes()
        if (len(data) < 64 or data[:7] != b'\x7fELF\x02\x01\x01'
                or struct.unpack_from('<HH', data, 16) != (2, 243)):
            parser.error(f'{path}: expected a little-endian RISC-V ELF64 executable')
        if path.name in names:
            parser.error(f'Duplicate output filename: {path.name}')
        names.add(path.name)
        entries.append({'file': path.name, 'bytes': len(data),
                        'sha256': hashlib.sha256(data).hexdigest(),
                        'entry': hex(struct.unpack_from('<Q', data, 24)[0])})
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.payloads:
        destination = args.output / path.name
        if path.resolve() != destination.resolve():
            shutil.copy2(path, destination)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT))
    manifest = {'revision': revision, 'dirty': dirty, 'payloads': entries}
    (args.output / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Stamped {len(entries)} payload(s): {args.output}')


if __name__ == '__main__':
    main()
