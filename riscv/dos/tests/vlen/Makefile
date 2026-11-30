# RVV width conformance payloads, one per VLEN (runtime.c rejects a vlenb that
# differs from the image's zvl<N>b, so one binary cannot cover every width).
#
#   make                      build build/vlen/vlen_<N>.elf for every VLEN
#   make run                  boot each under QEMU at the matching vlen=, plain rv64gcv
#   make run QEMU=<exe>       e.g. the patched riscv/third_party/qemu/build-win build
#   make VLENS="128 2048"
#
# VLEN 2048 needs a QEMU with RV_VLEN_MAX >= 2048 (riscv/tools/qemu/*.patch).

include ../../../toolchain/toolchain.mk
CC   := $(CROSS)gcc
VLENS ?= 128 256 512 1024 2048
ABI  ?= lp64d
BUILD := ../../../build/vlen
QEMU ?= qemu-system-riscv64
QEMU_L ?=

CFLAGS := -mabi=$(ABI) -mcmodel=medany -ffreestanding -nostdlib -fno-pic -fno-common \
          -fno-tree-loop-distribute-patterns -O2 -g -Wall -Wextra \
          -ffunction-sections -fdata-sections -I../../..
LDFLAGS := -nostdlib -Wl,--gc-sections -Wl,-T../../boot/linker.ld -lgcc
SRCS := ../../boot/start.S ../../boot/runtime.c ../../boot/sbi.c ../../boot/trap.c \
        ../../boot/irq.c ../../boot/fdt.c \
        ../../runtime/libc/string.c ../../runtime/libc/printf.c ../../runtime/libc/malloc.c \
        vlen_test.c

ELFS := $(foreach v,$(VLENS),$(BUILD)/vlen_$(v).elf)
CPU = rv64,v=true,vlen=$(1),elen=64,vext_spec=v1.0,zba=false,zbb=false,zbc=false,zbs=false,zfa=false,zicond=false,zfh=false,zfhmin=false,zvfh=false,zvfhmin=false

.PHONY: all run clean
all: $(ELFS)

$(BUILD)/vlen_%.elf: $(SRCS) | $(BUILD)
	$(CC) -march=rv64gcv_zvl$*b -DEXPECT_VLEN=$* $(CFLAGS) $(LDFLAGS) $(filter %.S %.c,$^) -o $@

$(BUILD):
	mkdir -p $(BUILD)

run: $(ELFS)
	@for v in $(VLENS); do \
	  echo "==== VLEN=$$v ===="; \
	  timeout 60 $(QEMU) $(if $(QEMU_L),-L $(QEMU_L)) -M virt,acpi=off -m 256M -smp 1 -nographic \
	    -cpu "$(call CPU,$$v)" -bios default -kernel $(BUILD)/vlen_$$v.elf 2>&1 \
	    | grep -aE '^\[vlen\]|PANIC|error' ; \
	done

clean:
	rm -rf $(BUILD)
