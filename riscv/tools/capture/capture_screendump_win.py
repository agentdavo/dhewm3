#!/usr/bin/env python3
"""Windows visual-capture helper for the bare-metal dhewm3 runs.

run-win.sh exposes the QEMU HMP monitor on tcp:127.0.0.1:<MONITOR_PORT> (set
MONITOR_PORT and VIDEO=gpu). This connects to it, issues `screendump <ppm>`
against the live virtio-gpu scanout (a STOPPED scanout screendumps all-zero, so
the guest must be running), waits for the PPM to settle, and converts it to PNG
so the image tools can view it. The Linux path (capture_gameplay_mp4.sh) uses a
unix socket + nc, which does not exist on Windows; this is the TCP equivalent.

  python capture_screendump_win.py --port 4455 --out shot.png [--ppm shot.ppm]

Pure stdlib (socket + zlib + struct): no PIL, no nc, no ImageMagick.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.image import read_ppm, write_png
import argparse, os, socket, struct, sys, time, zlib


def send_screendump(port, ppm_path, settle=2.5, connect_timeout=10.0):
    # HMP greets with a banner ending in "(qemu) "; drain it, send the command,
    # give QEMU a moment to write the file, then confirm it stopped growing.
    deadline = time.time() + connect_timeout
    last_err = None
    while time.time() < deadline:
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            break
        except OSError as e:
            last_err = e
            time.sleep(0.3)
    else:
        raise SystemExit(f"could not reach monitor on 127.0.0.1:{port}: {last_err}")
    with s:
        s.settimeout(2.0)
        try:
            s.recv(4096)  # banner
        except OSError:
            pass
        # forward slashes are fine for QEMU on Windows; avoid backslash escaping
        cmd = "screendump %s\n" % ppm_path.replace("\\", "/")
        s.sendall(cmd.encode())
        time.sleep(settle)
        try:
            s.sendall(b"\n")
            s.recv(4096)
        except OSError:
            pass
    # wait for the PPM to exist and stop growing (QEMU writes it asynchronously)
    stable, last = 0, -1
    for _ in range(40):
        if os.path.exists(ppm_path):
            sz = os.path.getsize(ppm_path)
            stable = stable + 1 if sz == last and sz > 0 else 0
            last = sz
            if stable >= 3:
                return
        time.sleep(0.25)
    if not os.path.exists(ppm_path) or os.path.getsize(ppm_path) == 0:
        raise SystemExit(f"screendump produced no data at {ppm_path}")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("MONITOR_PORT", "4455")))
    ap.add_argument("--out", required=True, help="output PNG path")
    ap.add_argument("--ppm", default=None, help="intermediate PPM (default: <out>.ppm)")
    ap.add_argument("--settle", type=float, default=2.5)
    ap.add_argument("--keep-ppm", action="store_true")
    a = ap.parse_args()
    ppm = a.ppm or (os.path.splitext(a.out)[0] + ".ppm")
    send_screendump(a.port, ppm, settle=a.settle)
    w, h, rgb = read_ppm(ppm)
    write_png(a.out, w, h, rgb)
    if not a.keep_ppm and not a.ppm:
        try:
            os.remove(ppm)
        except OSError:
            pass
    print(f"captured {w}x{h} -> {a.out}")


if __name__ == "__main__":
    main()
