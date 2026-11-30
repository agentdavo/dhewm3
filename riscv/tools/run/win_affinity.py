#!/usr/bin/env python3
"""Run native Windows QEMU on performance cores, with an explicit override."""
import argparse
import ctypes
from ctypes import wintypes
import os
import struct
import subprocess


DEFAULT_AFFINITY = 'performance:4'


def performance_mask(data, allowed, core_limit=None):
    """Select performance CPUs in group zero, optionally one per physical core.

    CPU-set records are variable length; logical CPU numbering on hybrid CPUs
    is not guaranteed to put the performance cores first.
    """
    cpus = []
    offset = 0
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from('<II', data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError('Invalid Windows CPU-set record')
        if kind == 0 and size >= 20:
            group = struct.unpack_from('<H', data, offset + 12)[0]
            cpu, core, efficiency = data[offset + 14], data[offset + 15], data[offset + 18]
            if group == 0 and allowed & (1 << cpu):
                cpus.append((-efficiency, cpu, core))
        offset += size
    if core_limit is not None:
        if not cpus:
            raise ValueError('No Windows CPU topology is available for the allowed CPUs')
        selected = {}
        for _, cpu, core in sorted(cpus):
            selected.setdefault(core, cpu)
            if len(selected) == core_limit:
                break
        return sum(1 << cpu for cpu in selected.values())
    if not cpus:
        return allowed
    best = min(rank for rank, _, _ in cpus)
    return sum(1 << cpu for rank, cpu, _ in cpus if rank == best)


def windows_mask(policy):
    if os.name != 'nt':
        raise RuntimeError('Use native Windows Python for this launcher')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(),
                                        ctypes.byref(allowed), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    if policy == 'all':
        return allowed.value
    core_limit = None
    if policy.startswith('performance:'):
        core_limit = int(policy.split(':', 1)[1])
        if core_limit < 1:
            raise ValueError('The requested physical core count must be positive')
    elif policy != 'performance':
        mask = int(policy, 0)
        if not mask or mask & ~allowed.value:
            raise ValueError('Requested affinity is outside the allowed CPUs')
        return mask
    # Process affinity masks address one group. Leave multi-group hosts alone;
    # choosing group zero silently would exclude CPUs from the other groups.
    if kernel.GetActiveProcessorGroupCount() != 1:
        if core_limit is not None:
            raise ValueError('Automatic core selection needs a single Windows processor group; '
                             'supply an explicit HOST_AFFINITY mask')
        print('Multiple processor groups: retaining current CPU affinity', flush=True)
        return allowed.value
    query = kernel.GetSystemCpuSetInformation
    query.argtypes = [ctypes.c_void_p, wintypes.ULONG,
                      ctypes.POINTER(wintypes.ULONG), wintypes.HANDLE, wintypes.ULONG]
    needed = wintypes.ULONG()
    query(None, 0, ctypes.byref(needed), None, 0)
    if not needed.value:
        raise ctypes.WinError(ctypes.get_last_error())
    data = ctypes.create_string_buffer(needed.value)
    if not query(data, len(data), ctypes.byref(needed), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return performance_mask(data.raw[:needed.value], allowed.value, core_limit)


def set_windows_affinity(policy):
    mask = windows_mask(policy)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    # Apply before launch so all QEMU threads inherit the mask.
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
        raise ctypes.WinError(ctypes.get_last_error())
    print(f'QEMU host CPU mask: {mask:#x} ({mask.bit_count()} logical CPUs)', flush=True)
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--affinity', default=DEFAULT_AFFINITY,
                        help='performance:N (default: %(default)s), performance, all, or a hex mask')
    parser.add_argument('--timeout', type=float, default=1800)
    priorities = {
        'below-normal': subprocess.BELOW_NORMAL_PRIORITY_CLASS,
        'normal': subprocess.NORMAL_PRIORITY_CLASS,
        'above-normal': subprocess.ABOVE_NORMAL_PRIORITY_CLASS,
    }
    parser.add_argument('--priority', choices=priorities, default='normal',
                        help='Windows scheduling priority for the child process')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('Supply the QEMU executable and arguments after --')
    try:
        set_windows_affinity(args.affinity)
    except ValueError as error:
        parser.error(str(error))
    with subprocess.Popen(command, creationflags=priorities[args.priority]) as process:
        try:
            return process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return 124
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            return 130


if __name__ == '__main__':
    raise SystemExit(main())
