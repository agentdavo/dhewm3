#!/usr/bin/env python3
"""Windows/MSYS2: validate production uploads at all supported VLENs.

Uses the repo-local bare-metal toolchain; outputs stay in build-rv.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from common.qemu import find_qemu, find_tool
import os,subprocess,sys
root=Path(__file__).resolve().parents[3]
scalar='--scalar' in sys.argv
out=root/'riscv/build'/('texture-upload-scalar' if scalar else 'texture-upload-validation');out.mkdir(parents=True,exist_ok=True)
os.environ['PATH']=str(root/'build/toolchain/install/bin')+os.pathsep+'C:/msys64/ucrt64/bin'+os.pathsep+os.environ['PATH']
cc=find_tool('gcc')
rt=['dos/boot/start.S','dos/boot/runtime.c','dos/boot/sbi.c','dos/boot/trap.c','dos/boot/fdt.c','dos/runtime/libc/string.c','dos/runtime/libc/printf.c','dos/runtime/libc/malloc.c','softgles2/src/sg_texture.c','softgles2/test/copy_texture_validate.c']
for v in [128,256,512,1024]:
 elf=out/f'upload-{v}.elf'
 cmd=[str(cc),f'-march=rva23s64_zvl{v}b','-mabi=lp64d','-mcmodel=medany','-O2','-ffreestanding','-fno-pic','-ffunction-sections','-fdata-sections','-DSGL_BAREMETAL','-I'+str(root/'riscv'),'-I'+str(root/'riscv/softgles2/src'),'-I'+str(root/'riscv/softgles2/include'),'-nostdlib','-Wl,--gc-sections','-Wl,-T'+str(root/'riscv/dos/boot/linker.ld')]+[str(root/'riscv'/x) for x in rt]+['-lgcc','-o',str(elf)]
 if scalar: cmd.insert(1,'-DSGL_UPLOAD_RVV=0')
 r=subprocess.run(cmd,capture_output=True,text=True);(out/f'build-{v}.log').write_text(r.stdout+r.stderr)
 if r.returncode: raise RuntimeError(r.stderr[-1500:])
 r=subprocess.run([find_qemu(),'-M','virt','-cpu',f'rva23s64,vlen={v}','-m','256M','-nographic','-bios','default','-kernel',str(elf)],capture_output=True,text=True,timeout=60)
 (out/f'run-{v}.log').write_text(r.stdout+r.stderr)
 print(v,[l for l in r.stdout.splitlines() if '[copy]' in l or '[upload-bench]' in l],flush=True)
 if '[copy] PASS' not in r.stdout: raise RuntimeError('validation failed')
