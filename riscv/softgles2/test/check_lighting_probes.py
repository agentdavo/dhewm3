#!/usr/bin/env python3
"""Check reference/revised lighting probe counters in a samplegroupsrun log."""
import argparse
from pathlib import Path
import re


def check_log(data):
    if any(word in data for word in ('FAIL', 'MISMATCH', 'FATAL')):
        raise ValueError('Renderer validation reported a failure')
    factorial = '[sample-groups-direct] PASS cases=39936' in data
    markers = ['[late-vectors-ordinary] PASS', '[sample-groups] PASS cases=' + ('3072' if factorial else '1024')]
    if factorial:
        markers.append('[hot-lighting-unity] PASS cases=96')
    if '[sample-groups-direct] PASS cases=19968' in data:
        markers.append('[hot-lighting-unity] PASS cases=32')
    elif not factorial and '[sample-groups-direct] PASS cases=9984' not in data:
        raise ValueError('Incomplete combined-batch validation')
    for marker in markers:
        if marker not in data:
            raise ValueError('Incomplete validation: missing ' + marker)
    reports = re.findall(r'^\[late-probe\] case=(\d+) arm=([01])\r?\n(\[lprobe\][^\r\n]*)', data, re.M)
    expected = 96 if factorial else 32
    if len(reports) != expected:
        raise ValueError(f'Expected {expected // 2} probe pairs; found {len(reports)} reports')
    for reference, revised in zip(reports[::2], reports[1::2]):
        if reference[0] != revised[0] or (reference[1], revised[1]) != ('0', '1'):
            raise ValueError('Unpaired probe reports')
        if reference[2] != revised[2]:
            raise ValueError('Probe counter mismatch in case ' + reference[0])
    return len(reports) // 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    pairs = check_log(args.log.read_text(encoding='utf-8', errors='replace'))
    print(f'Lighting probe counters: PASS pairs={pairs}')
