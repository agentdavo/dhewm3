# dhewm3 RISC-V64 bare-metal payload.
#
#   make            build build/payload.elf
#   make run        build and boot it on QEMU (run.sh)
#   make clean
#
# Uses the bare-metal (newlib) cross toolchain by default.

include ../../../toolchain/toolchain.mk
CC      := $(CROSS)gcc
SIZE    := $(CROSS)size
OBJDUMP := $(CROSS)objdump

# Default ISA: rv64gcbv + zvl$(RVV_VLEN)b, matched by run.sh / run-win.sh.
# Override RVV_VLEN (or ARCH) for a matching test payload.
RVV_VLEN ?= 256
ARCH    ?= rv64gcbv_zvl$(RVV_VLEN)b
ABI     ?= lp64d

CFLAGS  := -march=$(ARCH) -mabi=$(ABI) -mcmodel=medany \
           -ffreestanding -nostdlib -fno-pic -fno-common \
           -fno-tree-loop-distribute-patterns \
           -O2 -g -Wall -Wextra \
           -ffunction-sections -fdata-sections -I../../..

LDFLAGS := -nostdlib -Wl,--gc-sections -Wl,-T../../boot/linker.ld -lgcc

# ../../boot/fdt.c is required by runtime.c (timer_probe_sstc / ram_init_from_dtb).
# It was missing here and only ever linked when --gc-sections happened to drop
# those paths; any build that keeps them fails with undefined fdt_* references.
SRCS := ../../boot/start.S ../../boot/runtime.c ../../boot/sbi.c ../../boot/trap.c ../../boot/irq.c ../../boot/fdt.c \
        ../../runtime/libc/string.c ../../runtime/libc/printf.c ../../runtime/libc/malloc.c \
        kmain.c

BUILD := ../../../build/boot
ELF   := $(BUILD)/payload.elf

.PHONY: all run demorun clean disasm
all: $(ELF)

$(ELF): $(SRCS) ../../boot/linker.ld | $(BUILD)
	$(CC) $(CFLAGS) $(LDFLAGS) $(filter %.S %.c,$^) -o $@
	@echo "---- size ----"
	@$(SIZE) $@

$(BUILD):
	mkdir -p $(BUILD)

disasm: $(ELF)
	$(OBJDUMP) -d $(ELF) | less

run: $(ELF)
	../../../tools/run/run.sh $(ELF)

# build + boot demo_mars_city1 on QEMU, capture instrumented serial log + frame PNG
# (engine ELF is built by the build-rv CMake tree, not this stage-1 Makefile).
demorun:
	../../../tools/run/demorun.sh

clean:
	rm -rf $(BUILD)
