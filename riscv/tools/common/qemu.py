"""Shared QEMU configuration and debugger transport (no process starts on import)."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]

def find_qemu():
    return os.environ.get('QEMU') or shutil.which('qemu-system-riscv64') or 'C:/msys64/ucrt64/bin/qemu-system-riscv64.exe'

def find_tool(name):
    executable = 'riscv64-unknown-elf-' + name + ('.exe' if os.name == 'nt' else '')
    local = ROOT / 'build/toolchain/install/bin' / executable
    return str(local) if local.is_file() else shutil.which(executable) or str(local)

def cpu_profile(vlen=256, isa='rv64gcbv'):
    if isa in ('rv64gcbv', 'rv64gcvb'):
        return (f'rv64,v=true,vlen={vlen},elen=64,vext_spec=v1.0,zba=true,zbb=true,zbc=false,zbs=true,'
                'zfa=false,zicond=false,zfh=false,zfhmin=false,zvfh=false,zvfhmin=false,'
                'zkr=false,zbkb=false,zbkc=false,zbkx=false,zknd=false,zkne=false,zknh=false,'
                'zksed=false,zksh=false,zkt=false,zcb=false,zcmop=false,zimop=false,zawrs=false,zacas=false')
    if isa == 'rv64gcv':
        return (f'rv64,v=true,vlen={vlen},elen=64,vext_spec=v1.0,zba=false,zbb=false,zbc=false,zbs=false,'
                'zfa=false,zicond=false,zfh=false,zfhmin=false,zvfh=false,zvfhmin=false,'
                'zkr=false,zbkb=false,zbkc=false,zbkx=false,zknd=false,zkne=false,zknh=false,'
                'zksed=false,zksh=false,zkt=false,zcb=false,zcmop=false,zimop=false,zawrs=false,zacas=false')
    if isa == 'rva23noh':
        return f'rva23s64,h=false,vlen={vlen}'
    return (f'rva23s64,vlen={vlen},v=true,vext_spec=v1.0,elen=64,zbc=true,zbkb=true,'
            'zbkc=true,zbkx=true,zfh=true,zvfh=true,zvfbfmin=true,zvfbfwma=true,'
            'zvbc=true,zvkng=true,zvksg=true')

class Debugger:
    def __init__(self, port, monitor_port):
        self.monitor_port = monitor_port
        with socket.create_connection(('127.0.0.1', monitor_port), timeout=10) as monitor:
            monitor.recv(8192)
            monitor.sendall(b'stop\n')
            time.sleep(.1)
        self.s = socket.create_connection(('127.0.0.1', port), timeout=10)
        self.packet('?')

    def receive(self):
        while True:
            marker = self.s.recv(1)
            if not marker:
                raise RuntimeError('Debugger disconnected')
            if marker == b'$':
                break
        data = bytearray()
        while True:
            b = self.s.recv(1)
            if not b:
                raise RuntimeError('Debugger disconnected')
            if b == b'#':
                break
            data.extend(b)
        checksum = self.s.recv(2)
        if int(checksum, 16) != sum(data) % 256:
            raise RuntimeError('Debugger checksum mismatch')
        self.s.sendall(b'+')
        return data.decode()

    def packet(self, text):
        data = text.encode()
        self.s.sendall(b'$' + data + b'#' + ('%02x' % (sum(data) % 256)).encode())
        return self.receive()

    def read(self, addr, size):
        return bytes.fromhex(self.packet(f'm{addr:x},{size:x}'))

    def write(self, addr, data):
        if self.packet(f'M{addr:x},{len(data):x}:{data.hex()}') != 'OK':
            raise RuntimeError('Debugger write failed')

    def close(self):
        self.packet('D')
        self.s.close()
        with socket.create_connection(('127.0.0.1', self.monitor_port), timeout=10) as monitor:
            monitor.recv(8192)
            monitor.sendall(b'cont\n')
            time.sleep(.1)


def qemu_run(command, timeout, cpu):
    if cpu is None:
        return subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout)
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
            kernel.SetProcessAffinityMask.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            if not 0 <= cpu < min(os.cpu_count() or 1, ctypes.sizeof(ctypes.c_size_t)*8):
                raise ValueError("CPU must fit this process's Windows affinity mask")
            handle = kernel.OpenProcess(0x0200, False, process.pid)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not kernel.SetProcessAffinityMask(handle, 1 << cpu):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                kernel.CloseHandle(handle)
        else:
            os.sched_setaffinity(process.pid, {cpu})
        output, _ = process.communicate(timeout=timeout)
        return subprocess.CompletedProcess(command, process.returncode, output)
    except BaseException:
        process.kill()
        process.communicate()
        raise
