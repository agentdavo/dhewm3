#!/usr/bin/env python3
"""Resolve a Linux QEMU host CPU list within the launcher's affinity."""
import argparse
import os
from pathlib import Path


def host_cpus(policy='auto', topology=Path('/sys/devices/system/cpu')):
    allowed = os.sched_getaffinity(0)
    if policy != 'auto':
        cpus = sorted(allowed) if policy == 'all' else [int(cpu) for cpu in policy.split(',')]
        if not set(cpus) <= allowed:
            raise ValueError('Requested host CPUs are outside the launcher affinity')
        return cpus

    cores = {}
    for cpu in sorted(allowed):
        siblings = topology / f'cpu{cpu}' / 'topology/thread_siblings_list'
        try:
            core = siblings.read_text().strip()
        except FileNotFoundError:
            continue
        cores.setdefault(core, cpu)
        if len(cores) == 4:
            break
    if not cores:
        raise ValueError('No Linux CPU topology is available; supply HOST_CPUS explicitly')
    return list(cores.values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', nargs='?', default='auto')
    args = parser.parse_args()
    try:
        print(','.join(map(str, host_cpus(args.policy))))
    except ValueError as error:
        parser.error(str(error))
