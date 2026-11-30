# Shared compiler discovery for standalone dOS and renderer payloads.
# CROSS or RVCROSS on the make command line overrides this default.
BM_TOOLCHAIN_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BM_LOCAL_PREFIX := $(abspath $(BM_TOOLCHAIN_DIR)/../../build/toolchain/install/bin)/riscv64-unknown-elf-
ifneq ($(wildcard $(BM_LOCAL_PREFIX)gcc $(BM_LOCAL_PREFIX)gcc.exe),)
CROSS ?= $(BM_LOCAL_PREFIX)
else
CROSS ?= riscv64-unknown-elf-
endif
RVCROSS ?= $(CROSS)
